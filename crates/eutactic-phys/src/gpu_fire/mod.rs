//! Shared-device WGSL compute solver (`wgpu 31`) for zero-scatter CSR bonded + LJ forces
//! and FIRE energy minimization, verified against the `f64` CPU reference oracle.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eutactic_core::Element;
use glam::DVec3;

use crate::delta_mlp::{DeltaAceMlpPotential, InterPartPairPotential};

/// Borrowed GPU storage/uniform buffers bound to the UFF compute bind-group layout (`@group(0)`).
pub(super) struct UffBindGroupBuffers<'a> {
    pub(super) u_buf: &'a wgpu::Buffer,
    pub(super) pos_buf: &'a wgpu::Buffer,
    pub(super) vel_buf: &'a wgpu::Buffer,
    pub(super) force_buf: &'a wgpu::Buffer,
    pub(super) param_buf: &'a wgpu::Buffer,
    pub(super) be_buf: &'a wgpu::Buffer,
    pub(super) ae_buf: &'a wgpu::Buffer,
    pub(super) pool_buf: &'a wgpu::Buffer,
    pub(super) reduce_buf: &'a wgpu::Buffer,
}

/// Borrowed per-atom host arrays passed when constructing or encoding GPU Δ-NN stages.
#[derive(Clone, Copy)]
pub(super) struct DeltaAtomInputs<'a> {
    pub(super) positions: &'a [DVec3],
    pub(super) elements: &'a [Element],
    pub(super) part_ids: &'a [u16],
    pub(super) frozen: &'a [bool],
}

/// Descriptor for one GPU Δ-NN compute stage (intra-part ACE+pair or inter-part many-body ACE).
#[derive(Clone, Copy)]
pub(super) struct DeltaStageSpec<'a> {
    pub(super) ace: &'a DeltaAceMlpPotential,
    pub(super) scope_mode: u32,
    pub(super) inter_pair: Option<&'a InterPartPairPotential>,
}

#[cfg(not(target_arch = "wasm32"))]
mod delta;
mod md;
mod session;
mod uff;

const FIRE_COMPUTE_WGSL: &str = include_str!("../fire_compute.wgsl");
const DELTA_COMPUTE_WGSL: &str = include_str!("../delta_compute.wgsl");

const MAX_WGSL_SB1: usize = 48;
const MAX_WGSL_SB2: usize = 48;
const MAX_WGSL_DESC: usize = 384;
const MAX_WGSL_HIDDEN: usize = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DeltaUniforms {
    dims_a: [u32; 4],
    dims_b: [u32; 4],
    dims_c: [u32; 4],
    ace_grid: [u32; 4],
    pair_grid: [u32; 4],
    cell_bases: [u32; 4],
    w_bases_a: [u32; 4],
    w_bases_b: [u32; 4],
    ace_origin: [f32; 4],
    pair_origin: [f32; 4],
    ace_params: [f32; 4],
    pair_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SimUniforms {
    counts: [u32; 4],
    grid_origin: [f32; 4],
    sim_params: [f32; 4],
    fire_params: [f32; 4],
    pool_bases_a: [u32; 4],
    pool_bases_b: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuCsrBond {
    other: u32,
    r0: f32,
    k: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuCsrAngle {
    i: u32,
    j: u32,
    k: u32,
    role: u32,
    cos_theta0: f32,
    k_ev: f32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<DeltaUniforms>() == 192);
const _: () = assert!(std::mem::size_of::<SimUniforms>() == 96);
const _: () = assert!(std::mem::size_of::<GpuCsrBond>() == 16);
const _: () = assert!(std::mem::size_of::<GpuCsrAngle>() == 32);

/// Shared-device WGSL compute force, two-scale Δ-NN, & FIRE solver (`wgpu 31`).
pub struct GpuFireSolver {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    force_pipeline: wgpu::ComputePipeline,
    step_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    delta_bgl: wgpu::BindGroupLayout,
    delta_ace_forward_pipeline: wgpu::ComputePipeline,
    delta_ace_gather_pipeline: wgpu::ComputePipeline,
    delta_inter_pair_pipeline: wgpu::ComputePipeline,
}

impl GpuFireSolver {
    /// Compiles the WGSL compute pipelines on an existing `wgpu 31` device.
    #[must_use]
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-fire-compute-wgsl"),
            source: wgpu::ShaderSource::Wgsl(FIRE_COMPUTE_WGSL.into()),
        });
        let delta_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-delta-compute-wgsl"),
            source: wgpu::ShaderSource::Wgsl(DELTA_COMPUTE_WGSL.into()),
        });

        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let mut entries = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        for binding in 1..=8u32 {
            let ty = if binding <= 3 || binding == 8 { rw } else { ro };
            entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-fire-bgl"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-fire-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let force_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-compute-forces"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("compute_forces"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let step_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-fire-step"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("fire_step"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-fire-reduce"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("fire_reduce"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Two-scale Δ-potential layout: 1 uniform + 6 storage buffers (<= 8 WebGPU limit).
        let delta_entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: ro,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: rw,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: ro,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: ro,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: ro,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: rw,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let delta_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-delta-bgl"),
            entries: &delta_entries,
        });
        let delta_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-delta-pl"),
            bind_group_layouts: &[Some(&delta_bgl)],
            immediate_size: 0,
        });
        let delta_ace_forward_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("eutactic-delta-ace-forward"),
                layout: Some(&delta_pl),
                module: &delta_shader,
                entry_point: Some("delta_ace_forward"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let delta_ace_gather_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("eutactic-delta-ace-gather"),
                layout: Some(&delta_pl),
                module: &delta_shader,
                entry_point: Some("delta_ace_gather"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let delta_inter_pair_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("eutactic-delta-inter-pair"),
                layout: Some(&delta_pl),
                module: &delta_shader,
                entry_point: Some("delta_inter_pair"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        Self {
            device,
            queue,
            bgl,
            force_pipeline,
            step_pipeline,
            reduce_pipeline,
            delta_bgl,
            delta_ace_forward_pipeline,
            delta_ace_gather_pipeline,
            delta_inter_pair_pipeline,
        }
    }

    /// Returns the shared `wgpu` device handle.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the shared `wgpu` command queue handle.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns the compute bind-group layout shared by both force and FIRE kernels.
    #[must_use]
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bgl
    }

    /// Returns the compiled `compute_forces` WGSL pipeline.
    #[must_use]
    pub fn force_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.force_pipeline
    }

    /// Returns the compiled `fire_step` WGSL pipeline.
    #[must_use]
    pub fn step_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.step_pipeline
    }

    /// Returns the compiled `fire_reduce` WGSL workgroup reduction pipeline.
    #[must_use]
    pub fn reduce_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.reduce_pipeline
    }

    /// Returns the compute bind-group layout for the two-scale Δ-potential kernels.
    #[must_use]
    pub fn delta_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.delta_bgl
    }

    /// Returns the compiled `delta_ace_forward` WGSL pipeline.
    #[must_use]
    pub fn delta_ace_forward_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.delta_ace_forward_pipeline
    }

    /// Returns the compiled `delta_ace_gather` WGSL pipeline.
    #[must_use]
    pub fn delta_ace_gather_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.delta_ace_gather_pipeline
    }

    /// Returns the compiled `delta_inter_pair` WGSL pipeline.
    #[must_use]
    pub fn delta_inter_pair_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.delta_inter_pair_pipeline
    }
}

fn eval_species_mlp_zero_f64(mlp: &crate::delta_mlp::SpeciesMlp, d: usize, h: usize) -> f64 {
    let mut x0 = vec![0.0_f64; d];
    for (k, slot) in x0.iter_mut().enumerate() {
        let mean = mlp.feat_mean.get(k).copied().unwrap_or(0.0);
        let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
        *slot = -mean * inv_std;
    }
    let mut h1 = vec![0.0_f64; h];
    for (r, h1_slot) in h1.iter_mut().enumerate() {
        let mut acc = mlp.b1.get(r).copied().unwrap_or(0.0);
        let row = r * d;
        for (k, &xk) in x0.iter().enumerate() {
            acc += mlp.w1.get(row + k).copied().unwrap_or(0.0) * xk;
        }
        *h1_slot = acc.tanh();
    }
    let mut e = mlp.b_out;
    for r in 0..h {
        let mut acc = mlp.b2.get(r).copied().unwrap_or(0.0);
        let row = r * h;
        for (c, &hc) in h1.iter().enumerate() {
            acc += mlp.w2.get(row + c).copied().unwrap_or(0.0) * hc;
        }
        e += mlp.w_out.get(r).copied().unwrap_or(0.0) * acc.tanh();
    }
    e
}

fn make_buf(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).next_multiple_of(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

fn dispatch_2d(pass: &mut wgpu::ComputePass<'_>, n: usize, wg_size: u32) {
    let total_wg = (n as u32).div_ceil(wg_size).max(1);
    const MAX_DIM: u32 = 32_768;
    let gx = total_wg.min(MAX_DIM);
    let gy = total_wg.div_ceil(gx);
    pass.dispatch_workgroups(gx, gy, 1);
}

fn build_uniform_cell_list(
    positions: &[DVec3],
    cell_size: f64,
) -> (DVec3, [u32; 3], f64, Vec<u32>, Vec<u32>) {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for &p in positions {
        min = min.min(p);
        max = max.max(p);
    }
    let origin = min - DVec3::splat(0.1);
    let span = (max - origin).max(DVec3::splat(cell_size));
    // Guarantee `nx, ny, nz <= 128` while ensuring `eff_cell_size >= cell_size` so every neighbor
    // within `r_cut <= cell_size` lies strictly inside the 27-cell stencil.
    let eff_cell_size = cell_size.max(span.max_element() / 127.0);
    let nx = ((span.x / eff_cell_size).ceil() as usize).clamp(1, 128);
    let ny = ((span.y / eff_cell_size).ceil() as usize).clamp(1, 128);
    let nz = ((span.z / eff_cell_size).ceil() as usize).clamp(1, 128);
    let total = nx * ny * nz;
    let inv_cell = 1.0 / eff_cell_size;

    // Two-pass flat counting sort: zero per-cell Vec allocations even at 128^3 cells.
    let mut atom_cells = Vec::with_capacity(positions.len());
    let mut counts = vec![0u32; total];
    for &p in positions {
        let rel = (p - origin) * inv_cell;
        let cx = (rel.x.floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let cy = (rel.y.floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let cz = (rel.z.floor() as isize).clamp(0, (nz - 1) as isize) as usize;
        let cell_id = (cx * ny + cy) * nz + cz;
        atom_cells.push(cell_id);
        counts[cell_id] += 1;
    }

    let mut offsets = Vec::with_capacity(total + 1);
    let mut running = 0u32;
    offsets.push(0);
    for &c in &counts {
        running = running.saturating_add(c);
        offsets.push(running);
    }

    let mut cursor = offsets[..total].to_vec();
    let mut atoms = vec![0u32; positions.len()];
    for (idx, &cell_id) in atom_cells.iter().enumerate() {
        let dst = cursor[cell_id] as usize;
        cursor[cell_id] += 1;
        if let Ok(u) = u32::try_from(idx) {
            atoms[dst] = u;
        }
    }

    (
        origin,
        [nx as u32, ny as u32, nz as u32],
        eff_cell_size,
        offsets,
        atoms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta_mlp::TwoScaleDeltaPotential;
    use crate::dynamics::LangevinConfig;
    use crate::fire::FireConfig;
    use crate::forcefield::ForceFieldTopology;

    #[test]
    fn wgsl_fire_compute_shader_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(FIRE_COMPUTE_WGSL)
            .expect("fire_compute.wgsl failed WGSL parsing");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("fire_compute.wgsl failed naga validation");
    }

    #[test]
    fn wgsl_delta_compute_shader_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(DELTA_COMPUTE_WGSL)
            .expect("delta_compute.wgsl failed WGSL parsing");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("delta_compute.wgsl failed naga validation");
    }

    #[test]
    fn wgsl_delta_compute_constants_match_rust() {
        for (name, expected) in [
            ("MAX_SB1", MAX_WGSL_SB1),
            ("MAX_SB2", MAX_WGSL_SB2),
            ("MAX_DESC", MAX_WGSL_DESC),
            ("MAX_HIDDEN", MAX_WGSL_HIDDEN),
        ] {
            let needle = format!("const {name}: u32 = {expected}u;");
            assert!(
                DELTA_COMPUTE_WGSL.contains(&needle),
                "delta_compute.wgsl missing expected constant declaration '{needle}'"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(not(target_arch = "wasm32"))]
    fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        loop {
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(out) => return out,
                std::task::Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_forces_match_cpu_f64_oracle() {
        use eutactic_core::{
            Assembly, Atom, AtomFlags, BondOrder, Element, Hybridization, PartMeta,
        };

        // Build two strained tetrahedral CH4 clusters separated by ~3.1 Å so bonds,
        // angles, 1-2/1-3 exclusions, frozen flags, and inter-cluster shifted-force LJ all execute.
        let mut asm = Assembly::new("dual-strained-ch4");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Clusters".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: false,
        });

        let offsets = [DVec3::ZERO, DVec3::new(3.15, 0.25, -0.15)];
        let mut next_uid = 1u32;
        for (cluster_idx, shift) in offsets.iter().enumerate() {
            let c_pos = *shift + DVec3::new(0.08, -0.04, 0.03);
            let mut c = Atom::new(
                [c_pos.x, c_pos.y, c_pos.z],
                Element::C,
                Hybridization::Sp3,
                0,
                next_uid,
            );
            next_uid += 1;
            if cluster_idx == 1 {
                c.flags = AtomFlags::FROZEN;
            }
            let c_idx = asm.atoms.len();
            asm.atoms.push(c);

            let dirs = [
                DVec3::new(1.0, 1.0, 1.0).normalize() * 1.18,
                DVec3::new(1.0, -1.0, -1.0).normalize() * 1.01,
                DVec3::new(-1.0, 1.0, -1.0).normalize() * 1.13,
                DVec3::new(-1.0, -1.0, 1.0).normalize() * 1.06,
            ];
            for d in dirs {
                let h_pos = *shift + d;
                let mut h = Atom::new(
                    [h_pos.x, h_pos.y, h_pos.z],
                    Element::H,
                    Hybridization::Terminal,
                    0,
                    next_uid,
                );
                next_uid += 1;
                let h_idx = asm.atoms.len();
                h.add_bond(c_idx, BondOrder::Single);
                asm.atoms[c_idx].add_bond(h_idx, BondOrder::Single);
                asm.atoms.push(h);
            }
        }

        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let positions = asm.posed_positions();
        let cpu = crate::fire::evaluate_forces(&topo, &positions);

        let _gpu_guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            // Headless environments without a GPU adapter still validate WGSL via naga above.
            eprintln!("gpu_forces_match_cpu_f64_oracle: no GPU adapter available; skipped");
            return;
        };
        let adapter_name = adapter.get_info().name;
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let solver = GpuFireSolver::new(Arc::new(device), Arc::new(queue));
        let (gpu_forces, gpu_strain) = solver.evaluate_forces_sync(&topo, &positions);
        assert_eq!(gpu_forces.len(), cpu.forces.len());
        assert_eq!(gpu_strain.len(), cpu.per_atom_strain_ev.len());

        let mut max_force_err = 0.0_f64;
        for (cf, gf_raw) in cpu.forces.iter().zip(&gpu_forces) {
            let gf = DVec3::new(
                f64::from(gf_raw[0]),
                f64::from(gf_raw[1]),
                f64::from(gf_raw[2]),
            );
            max_force_err = max_force_err.max((*cf - gf).length());
        }
        let gpu_e_tot: f64 = gpu_strain.iter().map(|&v| f64::from(v)).sum();
        let total_e_err = (gpu_e_tot - cpu.energy.total_ev).abs();

        eprintln!(
            "gpu_forces_match_cpu_f64_oracle ({adapter_name}): max |ΔF| = {max_force_err:.3e} eV/Å, |ΔE_tot| = {total_e_err:.3e} eV"
        );
        assert!(
            max_force_err < 1e-3,
            "GPU vs CPU f64 force mismatch: max |ΔF| = {max_force_err:.6e} eV/Å"
        );
        assert!(
            total_e_err < 1e-3,
            "GPU vs CPU f64 total energy mismatch: |ΔE_tot| = {total_e_err:.6e} eV (gpu={gpu_e_tot:.6}, cpu={:.6})",
            cpu.energy.total_ev
        );
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "bundled-airebo"))]
    #[test]
    fn gpu_two_scale_delta_forces_match_cpu_f64_oracle() {
        use eutactic_core::{
            Assembly, Atom, AtomFlags, BondOrder, Element, Hybridization, PartMeta,
        };

        // Two strained C2H6 / CH4 diamondoid clusters on DIFFERENT parts (`part_id = 0, 1`)
        // separated by ~3.1 Å so both `intra` ACE-MLP (r_cut=3.2 Å) and `inter_pair` (r_cut=10.5 Å)
        // plus frozen-atom handling execute simultaneously.
        let mut asm = Assembly::new("dual-part-strained-ch");
        asm.parts.push(PartMeta {
            id: 0,
            name: "PartA".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "PartB".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });

        let offsets = [DVec3::ZERO, DVec3::new(3.05, 0.35, -0.20)];
        let mut next_uid = 1u32;
        for (part_idx, shift) in offsets.iter().enumerate() {
            let pid = part_idx as u16;
            let c0_pos = *shift + DVec3::new(0.06, -0.05, 0.04);
            let mut c0 = Atom::new(
                [c0_pos.x, c0_pos.y, c0_pos.z],
                Element::C,
                Hybridization::Sp3,
                pid,
                next_uid,
            );
            next_uid += 1;
            if part_idx == 1 {
                c0.flags = AtomFlags::FROZEN;
            }
            let c0_idx = asm.atoms.len();
            asm.atoms.push(c0);

            let c1_pos = *shift + DVec3::new(1.56, 0.12, -0.09);
            let mut c1 = Atom::new(
                [c1_pos.x, c1_pos.y, c1_pos.z],
                Element::C,
                Hybridization::Sp3,
                pid,
                next_uid,
            );
            next_uid += 1;
            let c1_idx = asm.atoms.len();
            c1.add_bond(c0_idx, BondOrder::Single);
            asm.atoms[c0_idx].add_bond(c1_idx, BondOrder::Single);
            asm.atoms.push(c1);

            let h_offsets = [
                (c0_idx, DVec3::new(-0.45, 0.96, 0.25)),
                (c0_idx, DVec3::new(-0.38, -0.78, 0.68)),
                (c0_idx, DVec3::new(-0.32, -0.26, -0.99)),
                (c1_idx, DVec3::new(0.42, 0.92, -0.34)),
                (c1_idx, DVec3::new(0.49, -0.76, -0.61)),
                (c1_idx, DVec3::new(0.36, -0.18, 1.02)),
            ];
            for (parent_idx, rel) in h_offsets {
                let p = asm.atoms[parent_idx].position() + rel;
                let mut h = Atom::new(
                    [p.x, p.y, p.z],
                    Element::H,
                    Hybridization::Terminal,
                    pid,
                    next_uid,
                );
                next_uid += 1;
                let h_idx = asm.atoms.len();
                h.add_bond(parent_idx, BondOrder::Single);
                asm.atoms[parent_idx].add_bond(h_idx, BondOrder::Single);
                asm.atoms.push(h);
            }
        }

        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let positions = asm.posed_positions();
        let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
        let mut delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1()
            .expect("bundled two-scale delta potential must load");
        // Also attach an `inter_manybody` clone (with scaled weights) in a second check below.
        let cpu_delta = delta
            .evaluate(&positions, &elements, &part_ids)
            .expect("CPU delta eval");
        let cpu_fused = crate::delta_mlp::evaluate_forces_with_two_scale_delta(
            &topo, &positions, &elements, &part_ids, &delta,
        )
        .expect("CPU UFF+delta eval");

        let _gpu_guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            eprintln!("gpu_two_scale_delta_forces_match_cpu_f64_oracle: no GPU adapter; skipped");
            return;
        };
        let adapter_name = adapter.get_info().name;
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let solver = GpuFireSolver::new(Arc::new(device), Arc::new(queue));

        // 1. Delta-only parity check (mobile atoms only for delta-only with frozen=false).
        let no_frozen = vec![false; positions.len()];
        let (gpu_df, gpu_de) = solver
            .evaluate_delta_only_sync(&positions, &elements, &part_ids, &no_frozen, &delta)
            .expect("GPU delta-only eval");
        let mut max_df_err = 0.0_f64;
        for (cf, gf_raw) in cpu_delta.forces.iter().zip(&gpu_df) {
            let gf = DVec3::new(
                f64::from(gf_raw[0]),
                f64::from(gf_raw[1]),
                f64::from(gf_raw[2]),
            );
            max_df_err = max_df_err.max((*cf - gf).length());
        }
        let gpu_de_tot: f64 = gpu_de.iter().map(|&v| f64::from(v)).sum();
        let de_err = (gpu_de_tot - cpu_delta.total_energy_ev).abs();
        eprintln!(
            "gpu_two_scale_delta_only ({adapter_name}): max |ΔF| = {max_df_err:.3e} eV/Å, |ΔE_tot| = {de_err:.3e} eV"
        );
        assert!(
            max_df_err < 1e-4,
            "GPU vs CPU f64 delta-only force mismatch: max |ΔF| = {max_df_err:.6e} eV/Å"
        );
        assert!(
            de_err < 1e-3,
            "GPU vs CPU f64 delta-only energy mismatch: |ΔE| = {de_err:.6e} eV"
        );

        // 2. Fused UFF + TwoScaleDelta parity check (including frozen atom zeroing).
        let (gpu_f, gpu_e) = solver
            .evaluate_forces_with_delta_sync(&topo, &positions, &elements, &part_ids, &delta)
            .expect("GPU fused UFF+delta eval");
        let mut max_fused_f_err = 0.0_f64;
        for (cf, gf_raw) in cpu_fused.forces.iter().zip(&gpu_f) {
            let gf = DVec3::new(
                f64::from(gf_raw[0]),
                f64::from(gf_raw[1]),
                f64::from(gf_raw[2]),
            );
            max_fused_f_err = max_fused_f_err.max((*cf - gf).length());
        }
        let gpu_e_tot: f64 = gpu_e.iter().map(|&v| f64::from(v)).sum();
        let fused_e_err = (gpu_e_tot - cpu_fused.energy.total_ev).abs();
        eprintln!(
            "gpu_fused_uff_plus_delta ({adapter_name}): max |ΔF| = {max_fused_f_err:.3e} eV/Å, |ΔE_tot| = {fused_e_err:.3e} eV"
        );
        assert!(
            max_fused_f_err < 1e-3,
            "GPU vs CPU f64 fused UFF+delta force mismatch: max |ΔF| = {max_fused_f_err:.6e} eV/Å"
        );
        assert!(
            fused_e_err < 1e-3,
            "GPU vs CPU f64 fused UFF+delta energy mismatch: |ΔE| = {fused_e_err:.6e} eV"
        );

        // 3. Optional `inter_manybody` (InterPartZeroAnchored) parity check.
        delta.inter_manybody = Some(delta.intra.clone());
        let cpu_mb = delta
            .evaluate(&positions, &elements, &part_ids)
            .expect("CPU delta+inter_manybody eval");
        let (gpu_mb_f, gpu_mb_e) = solver
            .evaluate_delta_only_sync(&positions, &elements, &part_ids, &no_frozen, &delta)
            .expect("GPU delta+inter_manybody eval");
        let mut max_mb_f_err = 0.0_f64;
        for (cf, gf_raw) in cpu_mb.forces.iter().zip(&gpu_mb_f) {
            let gf = DVec3::new(
                f64::from(gf_raw[0]),
                f64::from(gf_raw[1]),
                f64::from(gf_raw[2]),
            );
            max_mb_f_err = max_mb_f_err.max((*cf - gf).length());
        }
        let gpu_mb_e_tot: f64 = gpu_mb_e.iter().map(|&v| f64::from(v)).sum();
        let mb_e_err = (gpu_mb_e_tot - cpu_mb.total_energy_ev).abs();
        eprintln!(
            "gpu_delta_with_inter_manybody ({adapter_name}): max |ΔF| = {max_mb_f_err:.3e} eV/Å, |ΔE_tot| = {mb_e_err:.3e} eV"
        );
        assert!(
            max_mb_f_err < 2e-4,
            "GPU vs CPU f64 inter_manybody force mismatch: max |ΔF| = {max_mb_f_err:.6e} eV/Å"
        );
        assert!(
            mb_e_err < 2e-3,
            "GPU vs CPU f64 inter_manybody energy mismatch: |ΔE| = {mb_e_err:.6e} eV"
        );

        // 4. Persistent GPU session: multi-step FIRE relaxation + 300 K BAOAB Langevin MD.
        let mut delta_clean = delta;
        delta_clean.inter_manybody = None;
        let (gpu_fire_res, gpu_fire_traj) = solver
            .relax_fire_gpu_recorded(
                &topo,
                &positions,
                &elements,
                &part_ids,
                Some(&delta_clean),
                &FireConfig {
                    max_steps: 40,
                    ..FireConfig::default()
                },
                10,
            )
            .expect("GPU FIRE with delta");
        assert!(
            gpu_fire_res.final_energy.total_ev < gpu_fire_res.initial_energy.total_ev,
            "GPU FIRE must strictly reduce total energy: {:.3} -> {:.3}",
            gpu_fire_res.initial_energy.total_ev,
            gpu_fire_res.final_energy.total_ev
        );
        assert!(gpu_fire_traj.frames.len() >= 2);

        let md_res = solver
            .run_langevin_md_gpu(
                &topo,
                &gpu_fire_res.positions,
                None,
                &elements,
                &part_ids,
                Some(&delta_clean),
                &LangevinConfig {
                    temp_k: 300.0,
                    dt_fs: 0.5,
                    damp_fs: 50.0,
                    steps: 60,
                    max_frames: 12,
                    seed: 99,
                    thermostat_mask: None,
                    drives: Vec::new(),
                },
            )
            .expect("GPU 300 K Langevin MD with delta");
        assert_eq!(md_res.steps_taken, 60);
        assert!(md_res.mean_temperature_k.is_finite());
        assert!(md_res.trajectory.frames.len() >= 8);
    }

    #[test]
    #[cfg(all(not(target_arch = "wasm32"), feature = "bundled-dft-hetero"))]
    fn gpu_heteroatomic_9_species_delta_matches_cpu_f64_oracle() {
        let delta = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
            .expect("bundled 9-species DFT two-scale delta model must load");
        assert_eq!(delta.intra.species.len(), 9);
        assert!(delta.intra.descriptor_dim() > 192);
        assert!(delta.intra.descriptor_dim() <= MAX_WGSL_DESC);

        // Two-part 18-atom cluster exercising every one of the 9 elements
        // (C, H, Si, Ge, N, O, F, S, Cl) across both intra-part and inter-part cutoffs.
        let elements = vec![
            Element::C,
            Element::H,
            Element::Si,
            Element::Ge,
            Element::N,
            Element::O,
            Element::F,
            Element::S,
            Element::Cl,
            Element::C,
            Element::H,
            Element::Si,
            Element::Ge,
            Element::N,
            Element::O,
            Element::F,
            Element::S,
            Element::Cl,
        ];
        let part_ids = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        let positions = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.09, 0.0, 0.0),
            DVec3::new(0.0, 1.88, 0.0),
            DVec3::new(0.0, 0.0, 1.98),
            DVec3::new(-1.45, 0.2, 0.1),
            DVec3::new(0.3, -1.42, 0.1),
            DVec3::new(-0.8, -0.9, 1.2),
            DVec3::new(1.4, 1.2, -0.6),
            DVec3::new(-1.6, 1.2, -0.5),
            DVec3::new(0.2, 0.1, 4.4),
            DVec3::new(1.25, 0.2, 4.3),
            DVec3::new(0.1, 1.95, 4.6),
            DVec3::new(0.2, 0.1, 6.4),
            DVec3::new(-1.3, 0.3, 4.5),
            DVec3::new(0.4, -1.35, 4.4),
            DVec3::new(-0.7, -0.8, 5.5),
            DVec3::new(1.5, 1.1, 3.9),
            DVec3::new(-1.5, 1.3, 4.2),
        ];
        let no_frozen = vec![false; positions.len()];

        let cpu = delta
            .evaluate(&positions, &elements, &part_ids)
            .expect("CPU 9-species delta eval");

        let _gpu_guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            eprintln!(
                "gpu_heteroatomic_9_species_delta_matches_cpu_f64_oracle: no GPU adapter; skipped"
            );
            return;
        };
        let adapter_name = adapter.get_info().name;
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let solver = GpuFireSolver::new(Arc::new(device), Arc::new(queue));
        let (gpu_f, gpu_e) = solver
            .evaluate_delta_only_sync(&positions, &elements, &part_ids, &no_frozen, &delta)
            .expect("GPU 9-species delta eval");
        let mut max_f_err = 0.0_f64;
        for (cf, gf_raw) in cpu.forces.iter().zip(&gpu_f) {
            let gf = DVec3::new(
                f64::from(gf_raw[0]),
                f64::from(gf_raw[1]),
                f64::from(gf_raw[2]),
            );
            max_f_err = max_f_err.max((*cf - gf).length());
        }
        let gpu_e_tot: f64 = gpu_e.iter().map(|&v| f64::from(v)).sum();
        let e_err = (gpu_e_tot - cpu.total_energy_ev).abs();
        eprintln!(
            "gpu_heteroatomic_9_species ({adapter_name}, D={}): max |ΔF| = {max_f_err:.3e} eV/Å, |ΔE_tot| = {e_err:.3e} eV",
            delta.intra.descriptor_dim()
        );
        assert!(
            max_f_err < 1e-4,
            "GPU vs CPU f64 9-species force mismatch: max |ΔF| = {max_f_err:.6e} eV/Å"
        );
        assert!(
            e_err < 1e-3,
            "GPU vs CPU f64 9-species energy mismatch: |ΔE| = {e_err:.6e} eV"
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn uniform_cell_list_counting_sort_preserves_all_atoms() {
        let (_, dims, _, offsets, atoms) = build_uniform_cell_list(&[], 4.0);
        assert_eq!(dims, [1, 1, 1]);
        assert_eq!(offsets, vec![0, 0]);
        assert!(atoms.is_empty());

        let pts = vec![
            DVec3::new(-10.0, 2.5, 0.0),
            DVec3::new(-9.5, 2.7, 0.1),
            DVec3::new(15.2, -4.1, 8.3),
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(15.1, -4.0, 8.4),
        ];
        let (_origin, _dims, _cs, offsets, mut atoms) = build_uniform_cell_list(&pts, 4.0);
        assert_eq!(*offsets.last().unwrap_or(&0) as usize, pts.len());
        atoms.sort_unstable();
        assert_eq!(atoms, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn gpu_resident_fire_uff_matches_cpu_relaxation() {
        use eutactic_core::{
            Assembly, BuildBudget, CrystalFrame, Element, Motif, PartMeta, Passivant,
            PassivationOptions, RigidTransform, VolumeExpr, infer_part_bonds, materialize_crystal,
            passivate_part,
        };
        let mut asm = Assembly::new("gpu_fire_test");
        let budget = BuildBudget::default();
        let frame = CrystalFrame {
            motif: Motif::cubic_diamond(3.567),
            transform: RigidTransform::IDENTITY,
        };
        let mut atoms = materialize_crystal(
            &frame,
            &VolumeExpr::Sphere {
                center: DVec3::ZERO,
                radius: 3.1,
            },
            0,
            1,
            &budget,
        )
        .expect("materialize diamond cluster");
        infer_part_bonds(&mut atoms, 0);
        let mut next_uid = atoms.len() as u32 + 1;
        passivate_part(
            &mut atoms,
            0,
            &PassivationOptions {
                default_passivant: Passivant::Hydrogen,
                ..PassivationOptions::default()
            },
            &mut next_uid,
            &budget,
        )
        .expect("passivate cluster");
        asm.parts.push(PartMeta {
            id: 0,
            name: "cluster".to_string(),
            material_summary: "Diamond".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);

        // Perturb mobile atoms deterministically so FIRE has real strain to relax.
        let positions: Vec<DVec3> = asm
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let s = (i as f64 * 1.13).sin() * 0.12;
                let c = (i as f64 * 0.77).cos() * 0.12;
                a.position() + DVec3::new(s, c, -0.5 * s)
            })
            .collect();
        let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
        let cfg = FireConfig {
            max_steps: 120,
            force_tol_ev_a: 1e-2,
            ..FireConfig::default()
        };

        let cpu_res = crate::fire::relax_fire_cpu(&topo, &positions, &cfg);

        let _gpu_guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            eprintln!("gpu_resident_fire_uff_matches_cpu_relaxation: no GPU adapter; skipped");
            return;
        };
        let adapter_name = adapter.get_info().name;
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let solver = GpuFireSolver::new(Arc::new(device), Arc::new(queue));
        let (gpu_res, traj) = solver
            .relax_fire_gpu_recorded(&topo, &positions, &elements, &part_ids, None, &cfg, 12)
            .expect("GPU-resident FIRE relaxation");

        let e_diff = (gpu_res.final_energy.total_ev - cpu_res.final_energy.total_ev).abs();
        eprintln!(
            "gpu_resident_fire_uff ({adapter_name}): steps={}, E_init={:.3} -> E_gpu={:.4} vs E_cpu={:.4} (|ΔE|={e_diff:.3e} eV), max|F|={:.4}",
            gpu_res.steps_taken,
            gpu_res.initial_energy.total_ev,
            gpu_res.final_energy.total_ev,
            cpu_res.final_energy.total_ev,
            gpu_res.final_energy.max_force_ev_a
        );
        assert!(
            gpu_res.final_energy.total_ev < gpu_res.initial_energy.total_ev,
            "GPU-resident FIRE must reduce total energy"
        );
        assert!(
            e_diff < 5e-2,
            "GPU-resident FIRE final energy drifted from CPU: gpu={:.4} vs cpu={:.4}",
            gpu_res.final_energy.total_ev,
            cpu_res.final_energy.total_ev
        );
        assert!(traj.frames.len() >= 2);

        // Verify the non-blocking async WebGPU readback path matches sync GPU-resident FIRE.
        let (async_res, async_traj) = block_on_simple(solver.relax_fire_gpu_recorded_async(
            &topo, &positions, &elements, &part_ids, None, &cfg, 12, None,
        ))
        .expect("async GPU-resident FIRE relaxation");
        let async_diff = (async_res.final_energy.total_ev - gpu_res.final_energy.total_ev).abs();
        assert!(
            async_diff < 1e-4,
            "async GPU FIRE must match sync GPU FIRE (|ΔE|={async_diff:.3e} eV)"
        );
        assert_eq!(async_traj.frames.len(), traj.frames.len());

        // Verify async GPU Langevin MD runs cleanly and matches sync GPU NVE/Langevin energy.
        let md_cfg = LangevinConfig {
            steps: 12,
            dt_fs: 0.5,
            temp_k: 300.0,
            damp_fs: 25.0,
            seed: 42,
            max_frames: 6,
            ..LangevinConfig::default()
        };
        let sync_md = solver
            .run_langevin_md_gpu(&topo, &positions, None, &elements, &part_ids, None, &md_cfg)
            .expect("sync GPU MD");
        let async_md = block_on_simple(solver.run_langevin_md_gpu_async(
            &topo, &positions, None, &elements, &part_ids, None, &md_cfg, None,
        ))
        .expect("async GPU MD");
        assert_eq!(async_md.steps_taken, sync_md.steps_taken);
        assert!(
            (async_md.mean_potential_ev - sync_md.mean_potential_ev).abs() < 1e-3,
            "async GPU MD potential drifted from sync GPU MD"
        );
    }
}

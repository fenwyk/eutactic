//! Shared-device WGSL compute solver (`wgpu 31`) for zero-scatter CSR bonded + LJ forces
//! and FIRE energy minimization, verified against the `f64` CPU reference oracle.

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use bytemuck::{Pod, Zeroable};
#[cfg(not(target_arch = "wasm32"))]
use glam::DVec3;

#[cfg(not(target_arch = "wasm32"))]
use crate::forcefield::ForceFieldTopology;

const FIRE_COMPUTE_WGSL: &str = include_str!("fire_compute.wgsl");

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuCsrBond {
    other: u32,
    r0: f32,
    k: f32,
    _pad: u32,
}

#[cfg(not(target_arch = "wasm32"))]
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

/// Shared-device WGSL compute force & FIRE solver (`wgpu 31`).
pub struct GpuFireSolver {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    force_pipeline: wgpu::ComputePipeline,
    step_pipeline: wgpu::ComputePipeline,
}

impl GpuFireSolver {
    /// Compiles the WGSL compute pipelines on an existing `wgpu 31` device.
    #[must_use]
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-fire-compute-wgsl"),
            source: wgpu::ShaderSource::Wgsl(FIRE_COMPUTE_WGSL.into()),
        });

        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let mut entries = Vec::with_capacity(8);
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
        for binding in 1..=7u32 {
            let ty = if binding <= 3 { rw } else { ro };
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

        Self {
            device,
            queue,
            bgl,
            force_pipeline,
            step_pipeline,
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

    /// Evaluates forces & per-atom strain on the GPU and reads back `(forces, per_atom_strain_ev)`.
    ///
    /// Used both for GPU-vs-CPU `f64` parity verification in CI and native GPU force evaluation.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn evaluate_forces_sync(
        &self,
        topo: &ForceFieldTopology,
        positions: &[DVec3],
    ) -> (Vec<[f32; 3]>, Vec<f32>) {
        let n = topo.atom_count.min(positions.len());
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        let (grid_origin, grid_dims, cell_offsets, cell_atoms) =
            build_uniform_cell_list(&positions[..n], topo.lj_cutoff);

        let pos_data: Vec<[f32; 4]> = positions[..n]
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
            .collect();
        let vel_data = vec![[0.0_f32; 4]; n];
        let force_data = vec![[0.0_f32; 4]; n];
        let atom_params: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                [
                    topo.lj_sigma[i] as f32,
                    topo.lj_epsilon[i] as f32,
                    topo.inv_mass[i] as f32,
                    if topo.frozen[i] { 1.0 } else { 0.0 },
                ]
            })
            .collect();

        let gpu_bonds: Vec<GpuCsrBond> = if topo.bond_csr_entries.is_empty() {
            vec![GpuCsrBond::zeroed()]
        } else {
            topo.bond_csr_entries
                .iter()
                .map(|b| GpuCsrBond {
                    other: b.other,
                    r0: b.r0 as f32,
                    k: b.k as f32,
                    _pad: 0,
                })
                .collect()
        };

        let gpu_angles: Vec<GpuCsrAngle> = if topo.angle_csr_entries.is_empty() {
            vec![GpuCsrAngle::zeroed()]
        } else {
            topo.angle_csr_entries
                .iter()
                .map(|a| GpuCsrAngle {
                    i: a.i,
                    j: a.j,
                    k: a.k,
                    role: a.role as u32,
                    cos_theta0: a.cos_theta0 as f32,
                    k_ev: a.k_ev as f32,
                    _pad0: 0,
                    _pad1: 0,
                })
                .collect()
        };

        // Pack all 6 u32 CSR/cell index arrays into one contiguous storage buffer
        // so total compute storage bindings stay at 7 (<= WebGPU default limit of 8).
        let mut index_pool: Vec<u32> = Vec::with_capacity(
            topo.bond_csr_offsets.len()
                + topo.angle_csr_offsets.len()
                + topo.excl_offsets.len()
                + topo.excl_entries.len().max(1)
                + cell_offsets.len()
                + cell_atoms.len().max(1),
        );
        let bond_off_base = index_pool.len() as u32;
        index_pool.extend_from_slice(&topo.bond_csr_offsets);
        let angle_off_base = index_pool.len() as u32;
        index_pool.extend_from_slice(&topo.angle_csr_offsets);
        let excl_off_base = index_pool.len() as u32;
        index_pool.extend_from_slice(&topo.excl_offsets);
        let excl_ent_base = index_pool.len() as u32;
        if topo.excl_entries.is_empty() {
            index_pool.push(0);
        } else {
            index_pool.extend_from_slice(&topo.excl_entries);
        }
        let cell_off_base = index_pool.len() as u32;
        index_pool.extend_from_slice(&cell_offsets);
        let cell_atm_base = index_pool.len() as u32;
        if cell_atoms.is_empty() {
            index_pool.push(0);
        } else {
            index_pool.extend_from_slice(&cell_atoms);
        }

        let uniforms = SimUniforms {
            counts: [n as u32, grid_dims[0], grid_dims[1], grid_dims[2]],
            grid_origin: [
                grid_origin.x as f32,
                grid_origin.y as f32,
                grid_origin.z as f32,
                (1.0 / topo.lj_cutoff) as f32,
            ],
            sim_params: [topo.lj_cutoff as f32, 0.08, 0.1, 0.12],
            fire_params: [0.0, 0.0, 0.0, 0.0],
            pool_bases_a: [bond_off_base, angle_off_base, excl_off_base, excl_ent_base],
            pool_bases_b: [cell_off_base, cell_atm_base, 0, 0],
        };

        let u_buf = make_buf(
            &self.device,
            &self.queue,
            "u",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let pos_buf = make_buf(
            &self.device,
            &self.queue,
            "pos",
            bytemuck::cast_slice(&pos_data),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let vel_buf = make_buf(
            &self.device,
            &self.queue,
            "vel",
            bytemuck::cast_slice(&vel_data),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let force_buf = make_buf(
            &self.device,
            &self.queue,
            "force",
            bytemuck::cast_slice(&force_data),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let param_buf = make_buf(
            &self.device,
            &self.queue,
            "params",
            bytemuck::cast_slice(&atom_params),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let be_buf = make_buf(
            &self.device,
            &self.queue,
            "be",
            bytemuck::cast_slice(&gpu_bonds),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let ae_buf = make_buf(
            &self.device,
            &self.queue,
            "ae",
            bytemuck::cast_slice(&gpu_angles),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let pool_buf = make_buf(
            &self.device,
            &self.queue,
            "index_pool",
            bytemuck::cast_slice(&index_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-fire-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: force_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: be_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ae_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: pool_buf.as_entire_binding(),
                },
            ],
        });

        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-fire-readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-fire-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-force-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.force_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let groups = (n as u32).div_ceil(128);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&force_buf, 0, &readback, 0, byte_size);
        let _ = self.step_pipeline;
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let (forces, strain) = if let Ok(mapped) = slice.get_mapped_range() {
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let f: Vec<[f32; 3]> = raw.iter().map(|v| [v[0], v[1], v[2]]).collect();
            let s: Vec<f32> = raw.iter().map(|v| v[3]).collect();
            drop(mapped);
            (f, s)
        } else {
            (vec![[0.0; 3]; n], vec![0.0; n])
        };
        readback.unmap();
        (forces, strain)
    }
}

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(not(target_arch = "wasm32"))]
fn build_uniform_cell_list(
    positions: &[DVec3],
    cell_size: f64,
) -> (DVec3, [u32; 3], Vec<u32>, Vec<u32>) {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for &p in positions {
        min = min.min(p);
        max = max.max(p);
    }
    let origin = min - DVec3::splat(0.1);
    let span = (max - origin).max(DVec3::splat(cell_size));
    let nx = ((span.x / cell_size).ceil() as usize).clamp(1, 128);
    let ny = ((span.y / cell_size).ceil() as usize).clamp(1, 128);
    let nz = ((span.z / cell_size).ceil() as usize).clamp(1, 128);
    let total = nx * ny * nz;

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); total];
    for (idx, &p) in positions.iter().enumerate() {
        let rel = (p - origin) / cell_size;
        let cx = (rel.x.floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let cy = (rel.y.floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let cz = (rel.z.floor() as isize).clamp(0, (nz - 1) as isize) as usize;
        let cell_id = (cx * ny + cy) * nz + cz;
        if let Some(b) = buckets.get_mut(cell_id)
            && let Ok(u) = u32::try_from(idx)
        {
            b.push(u);
        }
    }

    let mut offsets = Vec::with_capacity(total + 1);
    let mut atoms = Vec::with_capacity(positions.len());
    offsets.push(0);
    for b in buckets {
        atoms.extend(b);
        offsets.push(u32::try_from(atoms.len()).unwrap_or(u32::MAX));
    }

    (origin, [nx as u32, ny as u32, nz as u32], offsets, atoms)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut max_strain_err = 0.0_f64;
        for i in 0..cpu.forces.len() {
            let cf = cpu.forces[i];
            let gf = DVec3::new(
                f64::from(gpu_forces[i][0]),
                f64::from(gpu_forces[i][1]),
                f64::from(gpu_forces[i][2]),
            );
            max_force_err = max_force_err.max((cf - gf).length());
            let cs = f64::from(cpu.per_atom_strain_ev[i]);
            let gs = f64::from(gpu_strain[i]);
            max_strain_err = max_strain_err.max((cs - gs).abs());
        }

        eprintln!(
            "gpu_forces_match_cpu_f64_oracle ({adapter_name}): max |ΔF| = {max_force_err:.3e} eV/Å, max |ΔE| = {max_strain_err:.3e} eV"
        );
        assert!(
            max_force_err < 1e-3,
            "GPU vs CPU f64 force mismatch: max |ΔF| = {max_force_err:.6e} eV/Å"
        );
        assert!(
            max_strain_err < 1e-3,
            "GPU vs CPU f64 strain mismatch: max |ΔE| = {max_strain_err:.6e} eV"
        );
    }
}

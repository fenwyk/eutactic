//! Shared-device WGSL compute solver (`wgpu 31`) for zero-scatter CSR bonded + LJ forces
//! and FIRE energy minimization, verified against the `f64` CPU reference oracle.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use eutactic_core::Element;
use glam::DVec3;

use crate::delta_mlp::{DeltaAceMlpPotential, DeltaPotentialError, TwoScaleDeltaPotential};
#[cfg(not(target_arch = "wasm32"))]
use crate::dynamics::run_langevin_md_generic;
use crate::dynamics::{LangevinConfig, LangevinResult, run_langevin_md_generic_async};
use crate::fire::{EnergyBreakdown, FireConfig, ForceEvaluation, RelaxationResult};
use crate::fire_warmstart::{FirePreconditionerOperator, FireWarmStartModel};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::Trajectory;

const FIRE_COMPUTE_WGSL: &str = include_str!("fire_compute.wgsl");
const DELTA_COMPUTE_WGSL: &str = include_str!("delta_compute.wgsl");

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

        let (grid_origin, grid_dims, eff_cell_size, cell_offsets, cell_atoms) =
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
                (1.0 / eff_cell_size) as f32,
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

        let reduce_buf = make_buf(
            &self.device,
            &self.queue,
            "reduce_out",
            bytemuck::cast_slice(&[[0.0_f32; 4]; 2]),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let bg = self.make_uff_bind_group(
            "eutactic-fire-bg",
            &u_buf,
            &pos_buf,
            &vel_buf,
            &force_buf,
            &param_buf,
            &be_buf,
            &ae_buf,
            &pool_buf,
            &reduce_buf,
        );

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
            dispatch_2d(&mut pass, n, 128);
        }
        encoder.copy_buffer_to_buffer(&force_buf, 0, &readback, 0, byte_size);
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

    /// Evaluates only the conservative [`TwoScaleDeltaPotential`] residual on the GPU and reads
    /// back `(delta_forces_ev_a, per_atom_delta_energy_ev)` (whose sum equals `total_energy_ev`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate_delta_only_sync(
        &self,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        frozen: &[bool],
        delta: &TwoScaleDeltaPotential,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), DeltaPotentialError> {
        let n = positions.len();
        if elements.len() != n {
            return Err(DeltaPotentialError::LengthMismatch {
                positions: n,
                elements: elements.len(),
            });
        }
        if part_ids.len() != n {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "part_ids length ({}) != positions length ({n})",
                part_ids.len()
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let pos_data: Vec<[f32; 4]> = positions
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
            .collect();
        let force_data = vec![[0.0_f32; 4]; n];

        let pos_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-pos",
            bytemuck::cast_slice(&pos_data),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let force_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-force",
            bytemuck::cast_slice(&force_data),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-delta-only-enc"),
            });
        self.encode_two_scale_delta(
            &mut encoder,
            &pos_buf,
            &force_buf,
            positions,
            elements,
            part_ids,
            frozen,
            delta,
        )?;
        Ok(self.submit_and_readback_forces(encoder, &force_buf, n))
    }

    /// Evaluates fused UFF + conservative [`TwoScaleDeltaPotential`] forces and per-atom energies
    /// in a single GPU command submission, reading back `(total_forces_ev_a, per_atom_strain_plus_delta_ev)`.
    ///
    /// Frozen atoms in `topo` receive zero net force while still contributing to energy, matching
    /// [`crate::evaluate_forces_with_two_scale_delta`]. The returned per-atom energy channel sums
    /// UFF per-atom strain (`fire_compute.wgsl`, repulsive LJ only) plus the exact per-atom Δ-NN
    /// residual energy (`delta_compute.wgsl`), so its sum matches
    /// `cpu_uff.per_atom_strain_ev.sum() + cpu_delta.total_energy_ev`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate_forces_with_delta_sync(
        &self,
        topo: &ForceFieldTopology,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: &TwoScaleDeltaPotential,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), DeltaPotentialError> {
        let n = topo.atom_count.min(positions.len());
        if elements.len() != n {
            return Err(DeltaPotentialError::LengthMismatch {
                positions: n,
                elements: elements.len(),
            });
        }
        if part_ids.len() != n {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "part_ids length ({}) != positions length ({n})",
                part_ids.len()
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let (grid_origin, grid_dims, eff_cell_size, cell_offsets, cell_atoms) =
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
                (1.0 / eff_cell_size) as f32,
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

        let reduce_buf = make_buf(
            &self.device,
            &self.queue,
            "reduce_out",
            bytemuck::cast_slice(&[[0.0_f32; 4]; 2]),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let bg = self.make_uff_bind_group(
            "eutactic-fire-bg",
            &u_buf,
            &pos_buf,
            &vel_buf,
            &force_buf,
            &param_buf,
            &be_buf,
            &ae_buf,
            &pool_buf,
            &reduce_buf,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-uff-plus-delta-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-uff-force-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.force_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            dispatch_2d(&mut pass, n, 128);
        }

        self.encode_two_scale_delta(
            &mut encoder,
            &pos_buf,
            &force_buf,
            &positions[..n],
            elements,
            part_ids,
            &topo.frozen[..n],
            delta,
        )?;

        Ok(self.submit_and_readback_forces(encoder, &force_buf, n))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn encode_two_scale_delta(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        frozen: &[bool],
        delta: &TwoScaleDeltaPotential,
    ) -> Result<(), DeltaPotentialError> {
        // Stage 1: Intra-part ACE-MLP + inter-part pair residual in one bind group.
        self.encode_delta_stage(
            encoder,
            pos_buf,
            force_buf,
            positions,
            elements,
            part_ids,
            frozen,
            &delta.intra,
            1, // IntraPart
            Some(&delta.inter_pair),
        )?;

        // Stage 2 (optional): zero-anchored inter-part many-body ACE-MLP.
        if let Some(mb) = &delta.inter_manybody {
            self.encode_delta_stage(
                encoder, pos_buf, force_buf, positions, elements, part_ids, frozen, mb,
                2, // InterPartZeroAnchored
                None,
            )?;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn encode_delta_stage(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        frozen: &[bool],
        ace: &DeltaAceMlpPotential,
        scope_mode: u32,
        inter_pair: Option<&crate::delta_mlp::InterPartPairPotential>,
    ) -> Result<(), DeltaPotentialError> {
        let n = positions.len();
        let s = ace.species.len();
        let b0 = ace.rbf0_centers.len();
        let b1 = ace.rbf1_centers.len();
        let b2 = ace.rbf2_centers.len();
        let d = ace.descriptor_dim();
        let h = ace.hidden_dim;

        if s * b1 > MAX_WGSL_SB1
            || s * b2 > MAX_WGSL_SB2
            || d > MAX_WGSL_DESC
            || h > MAX_WGSL_HIDDEN
        {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "delta ACE-MLP dimensions exceed WGSL limits (S*b1={}<=48, S*b2={}<=48, D={d}<=384, H={h}<=128)",
                s * b1,
                s * b2
            )));
        }

        let mut atom_meta = Vec::with_capacity(n);
        for i in 0..n {
            let el = elements[i];
            let Some(ace_sp) = ace.species.iter().position(|&x| x == el) else {
                return Err(DeltaPotentialError::UnsupportedElement(el.symbol()));
            };
            let pair_sp = if let Some(ip) = inter_pair {
                let Some(idx) = ip.species.iter().position(|&x| x == el) else {
                    return Err(DeltaPotentialError::UnsupportedElement(el.symbol()));
                };
                idx as u32
            } else {
                0
            };
            let flags = u32::from(frozen.get(i).copied().unwrap_or(false));
            atom_meta.push([ace_sp as u32, pair_sp, u32::from(part_ids[i]), flags]);
        }

        // Pack uniform spatial cell lists into one `cell_pool`.
        let (ace_origin, ace_dims, ace_cell_size, ace_offsets, ace_atoms) =
            build_uniform_cell_list(positions, ace.r_cut);
        let mut cell_pool = Vec::new();
        let ace_cell_off_base = cell_pool.len() as u32;
        cell_pool.extend_from_slice(&ace_offsets);
        let ace_cell_atm_base = cell_pool.len() as u32;
        if ace_atoms.is_empty() {
            cell_pool.push(0);
        } else {
            cell_pool.extend_from_slice(&ace_atoms);
        }

        let (pair_origin, pair_dims, pair_cell_size, pair_cell_off_base, pair_cell_atm_base) =
            if let Some(ip) = inter_pair
                && !ip.rbf_centers.is_empty()
            {
                let (po, pd, pcs, poff, patm) = build_uniform_cell_list(positions, ip.r_cut);
                let off_base = cell_pool.len() as u32;
                cell_pool.extend_from_slice(&poff);
                let atm_base = cell_pool.len() as u32;
                if patm.is_empty() {
                    cell_pool.push(0);
                } else {
                    cell_pool.extend_from_slice(&patm);
                }
                (po, pd, pcs, off_base, atm_base)
            } else {
                (DVec3::ZERO, [1, 1, 1], 1.0, 0, 0)
            };

        // Pack `weights_pool` in `f32`.
        let mlp_stride = 2 * d + h * d + h + h * h + h + h + 1;
        let mut weights_pool: Vec<f32> =
            Vec::with_capacity(b0 + b1 + b2 + s * mlp_stride + s + 128);
        let rbf0_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf0_centers.iter().map(|&v| v as f32));
        let rbf1_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf1_centers.iter().map(|&v| v as f32));
        let rbf2_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf2_centers.iter().map(|&v| v as f32));

        let mlp_base = weights_pool.len() as u32;
        for mlp in &ace.species_mlps {
            weights_pool.extend(mlp.feat_mean.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.feat_inv_std.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w1.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.b1.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w2.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.b2.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w_out.iter().map(|&v| v as f32));
            weights_pool.push(mlp.b_out as f32);
        }

        let e_zero_base = weights_pool.len() as u32;
        for mlp in &ace.species_mlps {
            if scope_mode == 2 {
                weights_pool.push(eval_species_mlp_zero_f64(mlp, d, h) as f32);
            } else {
                weights_pool.push(0.0);
            }
        }

        let (s_pair, k_pair, pair_rbf_base, pair_w_base, pair_rcut, pair_inv_sig2) = if let Some(ip) =
            inter_pair
            && !ip.rbf_centers.is_empty()
        {
            let rbf_base = weights_pool.len() as u32;
            weights_pool.extend(ip.rbf_centers.iter().map(|&v| v as f32));
            let w_base = weights_pool.len() as u32;
            weights_pool.extend(ip.weights.iter().map(|&v| v as f32));
            (
                ip.species.len() as u32,
                ip.rbf_centers.len() as u32,
                rbf_base,
                w_base,
                ip.r_cut as f32,
                (1.0 / (ip.rbf_sigma * ip.rbf_sigma)) as f32,
            )
        } else {
            (0, 0, 0, 0, 0.0, 0.0)
        };

        let adj_stride = s * b0 + s * b1 * 3 + s * b2 * 6;
        let adj_byte_size = ((n * adj_stride).max(4) * std::mem::size_of::<f32>()) as u64;

        let uniforms = DeltaUniforms {
            dims_a: [n as u32, s as u32, b0 as u32, b1 as u32],
            dims_b: [b2 as u32, d as u32, h as u32, scope_mode],
            dims_c: [s_pair, k_pair, adj_stride as u32, mlp_stride as u32],
            ace_grid: [ace_dims[0], ace_dims[1], ace_dims[2], ace_cell_off_base],
            pair_grid: [ace_cell_atm_base, pair_dims[0], pair_dims[1], pair_dims[2]],
            cell_bases: [pair_cell_off_base, pair_cell_atm_base, 0, 0],
            w_bases_a: [rbf0_base, rbf1_base, rbf2_base, mlp_base],
            w_bases_b: [e_zero_base, pair_rbf_base, pair_w_base, 0],
            ace_origin: [
                ace_origin.x as f32,
                ace_origin.y as f32,
                ace_origin.z as f32,
                (1.0 / ace_cell_size) as f32,
            ],
            pair_origin: [
                pair_origin.x as f32,
                pair_origin.y as f32,
                pair_origin.z as f32,
                (1.0 / pair_cell_size) as f32,
            ],
            ace_params: [
                ace.r_cut as f32,
                (1.0 / (ace.rbf0_sigma * ace.rbf0_sigma)) as f32,
                (1.0 / (ace.rbf1_sigma * ace.rbf1_sigma)) as f32,
                (1.0 / (ace.rbf2_sigma * ace.rbf2_sigma)) as f32,
            ],
            pair_params: [pair_rcut, pair_inv_sig2, 0.0, 0.0],
        };

        let u_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-u",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let meta_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-meta",
            bytemuck::cast_slice(&atom_meta),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let cell_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-cells",
            bytemuck::cast_slice(&cell_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let weights_buf = make_buf(
            &self.device,
            &self.queue,
            "delta-weights",
            bytemuck::cast_slice(&weights_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let adj_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("delta-adj-scratch"),
            size: adj_byte_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-delta-bg"),
            layout: &self.delta_bgl,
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
                    resource: force_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: adj_buf.as_entire_binding(),
                },
            ],
        });

        // Separate compute passes guarantee memory visibility between `adj_scratch` write and read.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-delta-ace-forward-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.delta_ace_forward_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            dispatch_2d(&mut pass, n, 64);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-delta-ace-gather-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.delta_ace_gather_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            dispatch_2d(&mut pass, n, 64);
        }
        if k_pair > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-delta-inter-pair-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.delta_inter_pair_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            dispatch_2d(&mut pass, n, 64);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn make_uff_bind_group(
        &self,
        label: &str,
        u_buf: &wgpu::Buffer,
        pos_buf: &wgpu::Buffer,
        vel_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        param_buf: &wgpu::Buffer,
        be_buf: &wgpu::Buffer,
        ae_buf: &wgpu::Buffer,
        pool_buf: &wgpu::Buffer,
        reduce_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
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
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: reduce_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn submit_and_readback_forces(
        &self,
        mut encoder: wgpu::CommandEncoder,
        force_buf: &wgpu::Buffer,
        n: usize,
    ) -> (Vec<[f32; 3]>, Vec<f32>) {
        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-force-readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(force_buf, 0, &readback, 0, byte_size);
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

    /// Runs GPU-accelerated FIRE energy minimization with persistent GPU buffers and Verlet
    /// skin-margin cell-list caching (`skin = 0.6 Å`), supporting both pure UFF and fused
    /// UFF + [`TwoScaleDeltaPotential`], and records a playback [`Trajectory`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn relax_fire_gpu_recorded(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        config: &FireConfig,
        max_frames: usize,
    ) -> Result<(RelaxationResult, Trajectory), DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let cap = max_frames.clamp(2, 64);
        let stride = (config.max_steps / (cap - 1)).max(1);
        let source = match delta {
            Some(d) => format!("GPU FIRE Relaxation ({})", d.metadata.name),
            None => "GPU FIRE Relaxation (UFF)".to_string(),
        };
        let mut start_pos = initial_positions.to_vec();
        let mut warm_steps_used = 0usize;
        let mut true_initial_energy: Option<EnergyBreakdown> = None;
        if config.use_neural_warmstart && config.max_steps >= 4 && !start_pos.is_empty() {
            let model = FireWarmStartModel::default_active();
            let op = FirePreconditionerOperator::build(&model, topo, &start_pos, &[]);
            let mut p_dir = vec![DVec3::ZERO; start_pos.len()];
            let mut tmp_hx = vec![DVec3::ZERO; start_pos.len()];
            let mut cur_eval = session.evaluate(&start_pos);
            true_initial_energy = Some(cur_eval.energy);
            let step_cap = config.max_disp_angstrom.max(0.02);
            for _ in 0..model.warm_steps.min(config.max_steps / 2) {
                if cur_eval.energy.max_force_ev_a <= config.force_tol_ev_a {
                    break;
                }
                op.solve_damped_jacobi_into(&cur_eval.forces, 5, &mut p_dir, &mut tmp_hx);
                let max_p = p_dir.iter().map(|v| v.length()).fold(0.0_f64, f64::max);
                if max_p <= 1e-12 {
                    break;
                }
                let scale = if max_p > step_cap {
                    step_cap / max_p
                } else {
                    1.0
                };
                let cand: Vec<DVec3> = start_pos
                    .iter()
                    .zip(p_dir.iter())
                    .enumerate()
                    .map(|(i, (&p, &dp))| {
                        if topo.frozen.get(i).copied().unwrap_or(false) {
                            p
                        } else {
                            p + dp * scale
                        }
                    })
                    .collect();
                warm_steps_used += 1;
                let cand_eval = session.evaluate(&cand);
                if cand_eval.energy.total_ev.is_finite()
                    && cand_eval.energy.total_ev < cur_eval.energy.total_ev
                {
                    start_pos = cand;
                    cur_eval = cand_eval;
                } else {
                    let _ = session.evaluate(&start_pos);
                    break;
                }
            }
        }
        let rem_cfg = FireConfig {
            max_steps: config.max_steps.saturating_sub(warm_steps_used),
            ..*config
        };
        let (mut res, trajectory) =
            session.run_fire_gpu_resident(&start_pos, &rem_cfg, stride, &source);
        if let Some(init_e) = true_initial_energy {
            res.initial_energy = init_e;
        }
        res.steps_taken += warm_steps_used;
        Ok((res, trajectory))
    }

    /// Runs GPU-accelerated BAOAB Langevin (or NVE) molecular dynamics with persistent GPU
    /// buffers and Verlet skin-margin cell-list caching, supporting both UFF and fused
    /// UFF + [`TwoScaleDeltaPotential`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn run_langevin_md_gpu(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        initial_velocities: Option<&[DVec3]>,
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        cfg: &LangevinConfig,
    ) -> Result<LangevinResult, DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let source = match delta {
            Some(d) => format!("GPU 300 K Langevin MD ({})", d.metadata.name),
            None => "GPU 300 K Langevin MD (UFF)".to_string(),
        };
        run_langevin_md_generic(
            topo,
            initial_positions,
            initial_velocities,
            cfg,
            &source,
            |pos| Ok(session.evaluate(pos)),
        )
    }
    /// Async GPU-accelerated FIRE energy minimization with non-blocking WebGPU `map_async`
    /// readbacks (`wasm32` and native) and optional cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub async fn relax_fire_gpu_recorded_async(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        config: &FireConfig,
        max_frames: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(RelaxationResult, Trajectory), DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let cap = max_frames.clamp(2, 64);
        let stride = (config.max_steps / (cap - 1)).max(1);
        let source = match delta {
            Some(d) => format!("GPU FIRE Relaxation ({})", d.metadata.name),
            None => "GPU FIRE Relaxation (UFF)".to_string(),
        };
        let mut start_pos = initial_positions.to_vec();
        let mut warm_steps_used = 0usize;
        let mut true_initial_energy: Option<EnergyBreakdown> = None;
        if config.use_neural_warmstart && config.max_steps >= 4 && !start_pos.is_empty() {
            let model = FireWarmStartModel::default_active();
            let op = FirePreconditionerOperator::build(&model, topo, &start_pos, &[]);
            let mut p_dir = vec![DVec3::ZERO; start_pos.len()];
            let mut tmp_hx = vec![DVec3::ZERO; start_pos.len()];
            let byte_size0 = session.submit_eval_pass(&start_pos);
            let mapped0 = if byte_size0 > 0 {
                map_read_buffer_async(&self.device, &session.readback_buf, byte_size0).await
            } else {
                false
            };
            let mut cur_eval = session.finish_eval_readback(byte_size0, mapped0);
            true_initial_energy = Some(cur_eval.energy);
            let step_cap = config.max_disp_angstrom.max(0.02);
            for _ in 0..model.warm_steps.min(config.max_steps / 2) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    || cur_eval.energy.max_force_ev_a <= config.force_tol_ev_a
                {
                    break;
                }
                op.solve_damped_jacobi_into(&cur_eval.forces, 5, &mut p_dir, &mut tmp_hx);
                let max_p = p_dir.iter().map(|v| v.length()).fold(0.0_f64, f64::max);
                if max_p <= 1e-12 {
                    break;
                }
                let scale = if max_p > step_cap {
                    step_cap / max_p
                } else {
                    1.0
                };
                let cand: Vec<DVec3> = start_pos
                    .iter()
                    .zip(p_dir.iter())
                    .enumerate()
                    .map(|(i, (&p, &dp))| {
                        if topo.frozen.get(i).copied().unwrap_or(false) {
                            p
                        } else {
                            p + dp * scale
                        }
                    })
                    .collect();
                warm_steps_used += 1;
                let bsz = session.submit_eval_pass(&cand);
                let mapped = if bsz > 0 {
                    map_read_buffer_async(&self.device, &session.readback_buf, bsz).await
                } else {
                    false
                };
                let cand_eval = session.finish_eval_readback(bsz, mapped);
                if cand_eval.energy.total_ev.is_finite()
                    && cand_eval.energy.total_ev < cur_eval.energy.total_ev
                {
                    start_pos = cand;
                    cur_eval = cand_eval;
                } else {
                    let bsz_r = session.submit_eval_pass(&start_pos);
                    if bsz_r > 0 {
                        let mapped_r =
                            map_read_buffer_async(&self.device, &session.readback_buf, bsz_r).await;
                        let _ = session.finish_eval_readback(bsz_r, mapped_r);
                    }
                    break;
                }
            }
        }
        let rem_cfg = FireConfig {
            max_steps: config.max_steps.saturating_sub(warm_steps_used),
            ..*config
        };
        let (mut res, trajectory) = session
            .run_fire_gpu_resident_async(&start_pos, &rem_cfg, stride, &source, cancel)
            .await;
        if let Some(init_e) = true_initial_energy {
            res.initial_energy = init_e;
        }
        res.steps_taken += warm_steps_used;
        Ok((res, trajectory))
    }

    /// Async GPU-accelerated BAOAB Langevin (or NVE) molecular dynamics using non-blocking WebGPU
    /// `map_async` readbacks (`wasm32` and native) and optional cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_langevin_md_gpu_async(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        initial_velocities: Option<&[DVec3]>,
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        cfg: &LangevinConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<LangevinResult, DeltaPotentialError> {
        let session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let source = match delta {
            Some(d) => format!("GPU 300 K Langevin MD ({})", d.metadata.name),
            None => "GPU 300 K Langevin MD (UFF)".to_string(),
        };
        let session_cell = std::cell::RefCell::new(session);
        run_langevin_md_generic_async(
            topo,
            initial_positions,
            initial_velocities,
            cfg,
            &source,
            |pos| {
                let pos_owned = pos.to_vec();
                let session_ref = &session_cell;
                async move {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(DeltaPotentialError::InvalidModel("Cancelled".to_string()));
                    }
                    let byte_size = session_ref.borrow_mut().submit_eval_pass(&pos_owned);
                    let readback_buf = session_ref.borrow().readback_buf.clone();
                    let mapped_ok = if byte_size > 0 {
                        map_read_buffer_async(&self.device, &readback_buf, byte_size).await
                    } else {
                        false
                    };
                    let eval = session_ref
                        .borrow()
                        .finish_eval_readback(byte_size, mapped_ok);
                    Ok(eval)
                }
            },
        )
        .await
    }
}

struct GpuDeltaStageState {
    ace_rcut: f64,
    pair_rcut: Option<f64>,
    k_pair: u32,
    uniforms_template: DeltaUniforms,
    u_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    adj_buf: wgpu::Buffer,
    cell_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct GpuEvalSession<'a> {
    solver: &'a GpuFireSolver,
    n: usize,
    lj_cutoff: f64,
    frozen: Vec<bool>,
    static_index_prefix: Vec<u32>,
    bond_off_base: u32,
    angle_off_base: u32,
    excl_off_base: u32,
    excl_ent_base: u32,
    u_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    vel_buf: wgpu::Buffer,
    force_buf: wgpu::Buffer,
    param_buf: wgpu::Buffer,
    be_buf: wgpu::Buffer,
    ae_buf: wgpu::Buffer,
    pool_buf: wgpu::Buffer,
    reduce_buf: wgpu::Buffer,
    reduce_readback_buf: wgpu::Buffer,
    reduce_wg_count: usize,
    readback_buf: wgpu::Buffer,
    uff_uniforms: SimUniforms,
    uff_bg: wgpu::BindGroup,
    delta_stages: Vec<GpuDeltaStageState>,
    pos_staging: Vec<[f32; 4]>,
    last_cell_pos: Vec<DVec3>,
}

impl<'a> GpuEvalSession<'a> {
    const VERLET_SKIN_A: f64 = 0.6;
    const REBUILD_THRESH_A: f64 = 0.28;

    fn new(
        solver: &'a GpuFireSolver,
        topo: &ForceFieldTopology,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
    ) -> Result<Self, DeltaPotentialError> {
        let n = topo.atom_count.min(positions.len());
        if delta.is_some() {
            if elements.len() != n {
                return Err(DeltaPotentialError::LengthMismatch {
                    positions: n,
                    elements: elements.len(),
                });
            }
            if part_ids.len() != n {
                return Err(DeltaPotentialError::InvalidModel(format!(
                    "part_ids length ({}) != positions length ({n})",
                    part_ids.len()
                )));
            }
        }

        let pos_staging: Vec<[f32; 4]> = positions[..n]
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
            .collect();
        let vel_data = vec![[0.0_f32; 4]; n.max(1)];
        let force_data = vec![[0.0_f32; 4]; n.max(1)];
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

        let mut static_index_prefix = Vec::with_capacity(
            topo.bond_csr_offsets.len()
                + topo.angle_csr_offsets.len()
                + topo.excl_offsets.len()
                + topo.excl_entries.len().max(1),
        );
        let bond_off_base = static_index_prefix.len() as u32;
        static_index_prefix.extend_from_slice(&topo.bond_csr_offsets);
        let angle_off_base = static_index_prefix.len() as u32;
        static_index_prefix.extend_from_slice(&topo.angle_csr_offsets);
        let excl_off_base = static_index_prefix.len() as u32;
        static_index_prefix.extend_from_slice(&topo.excl_offsets);
        let excl_ent_base = static_index_prefix.len() as u32;
        if topo.excl_entries.is_empty() {
            static_index_prefix.push(0);
        } else {
            static_index_prefix.extend_from_slice(&topo.excl_entries);
        }

        let u_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-u",
            bytemuck::bytes_of(&SimUniforms::zeroed()),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let pos_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-pos",
            bytemuck::cast_slice(&pos_staging),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let vel_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-vel",
            bytemuck::cast_slice(&vel_data),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let force_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-force",
            bytemuck::cast_slice(&force_data),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let param_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-params",
            bytemuck::cast_slice(&atom_params),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let be_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-be",
            bytemuck::cast_slice(&gpu_bonds),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let ae_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-ae",
            bytemuck::cast_slice(&gpu_angles),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let byte_size = (n.max(1) * std::mem::size_of::<[f32; 4]>()) as u64;
        let readback_buf = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sess-readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let reduce_wg_count = n.max(1).div_ceil(128);
        let reduce_bytes = (reduce_wg_count * 2 * std::mem::size_of::<[f32; 4]>()) as u64;
        let reduce_buf = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sess-reduce-out"),
            size: reduce_bytes.max(32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let reduce_readback_buf = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sess-reduce-readback"),
            size: reduce_bytes.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (pool_buf, uff_uniforms, uff_bg) = Self::build_uff_cells_and_bg(
            solver,
            &positions[..n],
            topo.lj_cutoff,
            &static_index_prefix,
            bond_off_base,
            angle_off_base,
            excl_off_base,
            excl_ent_base,
            &u_buf,
            &pos_buf,
            &vel_buf,
            &force_buf,
            &param_buf,
            &be_buf,
            &ae_buf,
            &reduce_buf,
        );

        let mut delta_stages = Vec::new();
        if let Some(d) = delta {
            delta_stages.push(Self::build_delta_stage_state(
                solver,
                &pos_buf,
                &force_buf,
                &positions[..n],
                elements,
                part_ids,
                &topo.frozen[..n],
                &d.intra,
                1,
                Some(&d.inter_pair),
            )?);
            if let Some(mb) = &d.inter_manybody {
                delta_stages.push(Self::build_delta_stage_state(
                    solver,
                    &pos_buf,
                    &force_buf,
                    &positions[..n],
                    elements,
                    part_ids,
                    &topo.frozen[..n],
                    mb,
                    2,
                    None,
                )?);
            }
        }

        Ok(Self {
            solver,
            n,
            lj_cutoff: topo.lj_cutoff,
            frozen: topo.frozen[..n].to_vec(),
            static_index_prefix,
            bond_off_base,
            angle_off_base,
            excl_off_base,
            excl_ent_base,
            u_buf,
            pos_buf,
            vel_buf,
            force_buf,
            param_buf,
            be_buf,
            ae_buf,
            pool_buf,
            reduce_buf,
            reduce_readback_buf,
            reduce_wg_count,
            readback_buf,
            uff_uniforms,
            uff_bg,
            delta_stages,
            pos_staging,
            last_cell_pos: positions[..n].to_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_uff_cells_and_bg(
        solver: &GpuFireSolver,
        positions: &[DVec3],
        lj_cutoff: f64,
        static_prefix: &[u32],
        bond_off_base: u32,
        angle_off_base: u32,
        excl_off_base: u32,
        excl_ent_base: u32,
        u_buf: &wgpu::Buffer,
        pos_buf: &wgpu::Buffer,
        vel_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        param_buf: &wgpu::Buffer,
        be_buf: &wgpu::Buffer,
        ae_buf: &wgpu::Buffer,
        reduce_buf: &wgpu::Buffer,
    ) -> (wgpu::Buffer, SimUniforms, wgpu::BindGroup) {
        let n = positions.len();
        let (grid_origin, grid_dims, eff_cell_size, cell_offsets, cell_atoms) =
            build_uniform_cell_list(positions, lj_cutoff + Self::VERLET_SKIN_A);
        let mut index_pool =
            Vec::with_capacity(static_prefix.len() + cell_offsets.len() + cell_atoms.len().max(1));
        index_pool.extend_from_slice(static_prefix);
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
                (1.0 / eff_cell_size) as f32,
            ],
            sim_params: [lj_cutoff as f32, 0.08, 0.1, 0.12],
            fire_params: [0.0, 0.0, 0.0, 0.0],
            pool_bases_a: [bond_off_base, angle_off_base, excl_off_base, excl_ent_base],
            pool_bases_b: [cell_off_base, cell_atm_base, 0, 0],
        };
        solver
            .queue
            .write_buffer(u_buf, 0, bytemuck::bytes_of(&uniforms));
        let pool_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-pool",
            bytemuck::cast_slice(&index_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let bg = solver.make_uff_bind_group(
            "sess-uff-bg",
            u_buf,
            pos_buf,
            vel_buf,
            force_buf,
            param_buf,
            be_buf,
            ae_buf,
            &pool_buf,
            reduce_buf,
        );
        (pool_buf, uniforms, bg)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_delta_stage_state(
        solver: &GpuFireSolver,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        frozen: &[bool],
        ace: &DeltaAceMlpPotential,
        scope_mode: u32,
        inter_pair: Option<&crate::delta_mlp::InterPartPairPotential>,
    ) -> Result<GpuDeltaStageState, DeltaPotentialError> {
        let n = positions.len();
        let s = ace.species.len();
        let b0 = ace.rbf0_centers.len();
        let b1 = ace.rbf1_centers.len();
        let b2 = ace.rbf2_centers.len();
        let d = ace.descriptor_dim();
        let h = ace.hidden_dim;
        if s * b1 > MAX_WGSL_SB1
            || s * b2 > MAX_WGSL_SB2
            || d > MAX_WGSL_DESC
            || h > MAX_WGSL_HIDDEN
        {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "delta ACE-MLP dimensions exceed WGSL limits (S*b1={}<=48, S*b2={}<=48, D={d}<=384, H={h}<=128)",
                s * b1,
                s * b2
            )));
        }

        let mut atom_meta = Vec::with_capacity(n);
        for i in 0..n {
            let el = elements[i];
            let Some(ace_sp) = ace.species.iter().position(|&x| x == el) else {
                return Err(DeltaPotentialError::UnsupportedElement(el.symbol()));
            };
            let pair_sp = if let Some(ip) = inter_pair {
                let Some(idx) = ip.species.iter().position(|&x| x == el) else {
                    return Err(DeltaPotentialError::UnsupportedElement(el.symbol()));
                };
                idx as u32
            } else {
                0
            };
            atom_meta.push([
                ace_sp as u32,
                pair_sp,
                u32::from(part_ids[i]),
                u32::from(frozen.get(i).copied().unwrap_or(false)),
            ]);
        }

        let mlp_stride = 2 * d + h * d + h + h * h + h + h + 1;
        let mut weights_pool = Vec::with_capacity(b0 + b1 + b2 + s * mlp_stride + s + 128);
        let rbf0_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf0_centers.iter().map(|&v| v as f32));
        let rbf1_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf1_centers.iter().map(|&v| v as f32));
        let rbf2_base = weights_pool.len() as u32;
        weights_pool.extend(ace.rbf2_centers.iter().map(|&v| v as f32));
        let mlp_base = weights_pool.len() as u32;
        for mlp in &ace.species_mlps {
            weights_pool.extend(mlp.feat_mean.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.feat_inv_std.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w1.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.b1.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w2.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.b2.iter().map(|&v| v as f32));
            weights_pool.extend(mlp.w_out.iter().map(|&v| v as f32));
            weights_pool.push(mlp.b_out as f32);
        }
        let e_zero_base = weights_pool.len() as u32;
        for mlp in &ace.species_mlps {
            weights_pool.push(if scope_mode == 2 {
                eval_species_mlp_zero_f64(mlp, d, h) as f32
            } else {
                0.0
            });
        }
        let (s_pair, k_pair, pair_rbf_base, pair_w_base, pair_rcut, pair_inv_sig2) = if let Some(ip) =
            inter_pair
            && !ip.rbf_centers.is_empty()
        {
            let rb = weights_pool.len() as u32;
            weights_pool.extend(ip.rbf_centers.iter().map(|&v| v as f32));
            let wb = weights_pool.len() as u32;
            weights_pool.extend(ip.weights.iter().map(|&v| v as f32));
            (
                ip.species.len() as u32,
                ip.rbf_centers.len() as u32,
                rb,
                wb,
                Some(ip.r_cut),
                (1.0 / (ip.rbf_sigma * ip.rbf_sigma)) as f32,
            )
        } else {
            (0, 0, 0, 0, None, 0.0)
        };

        let adj_stride = s * b0 + s * b1 * 3 + s * b2 * 6;
        let adj_byte_size = ((n * adj_stride).max(4) * std::mem::size_of::<f32>()) as u64;
        let uniforms_template = DeltaUniforms {
            dims_a: [n as u32, s as u32, b0 as u32, b1 as u32],
            dims_b: [b2 as u32, d as u32, h as u32, scope_mode],
            dims_c: [s_pair, k_pair, adj_stride as u32, mlp_stride as u32],
            ace_grid: [1, 1, 1, 0],
            pair_grid: [0, 1, 1, 1],
            cell_bases: [0, 0, 0, 0],
            w_bases_a: [rbf0_base, rbf1_base, rbf2_base, mlp_base],
            w_bases_b: [e_zero_base, pair_rbf_base, pair_w_base, 0],
            ace_origin: [0.0; 4],
            pair_origin: [0.0; 4],
            ace_params: [
                ace.r_cut as f32,
                (1.0 / (ace.rbf0_sigma * ace.rbf0_sigma)) as f32,
                (1.0 / (ace.rbf1_sigma * ace.rbf1_sigma)) as f32,
                (1.0 / (ace.rbf2_sigma * ace.rbf2_sigma)) as f32,
            ],
            pair_params: [pair_rcut.unwrap_or(0.0) as f32, pair_inv_sig2, 0.0, 0.0],
        };

        let u_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-delta-u",
            bytemuck::bytes_of(&uniforms_template),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let meta_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-delta-meta",
            bytemuck::cast_slice(&atom_meta),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let weights_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-delta-weights",
            bytemuck::cast_slice(&weights_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let adj_buf = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sess-delta-adj"),
            size: adj_byte_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (cell_buf, bg) = Self::rebuild_delta_stage_cells(
            solver,
            positions,
            ace.r_cut,
            pair_rcut,
            &uniforms_template,
            &u_buf,
            pos_buf,
            force_buf,
            &meta_buf,
            &weights_buf,
            &adj_buf,
        );

        Ok(GpuDeltaStageState {
            ace_rcut: ace.r_cut,
            pair_rcut,
            k_pair,
            uniforms_template,
            u_buf,
            meta_buf,
            weights_buf,
            adj_buf,
            cell_buf,
            bg,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_delta_stage_cells(
        solver: &GpuFireSolver,
        positions: &[DVec3],
        ace_rcut: f64,
        pair_rcut: Option<f64>,
        template: &DeltaUniforms,
        u_buf: &wgpu::Buffer,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        meta_buf: &wgpu::Buffer,
        weights_buf: &wgpu::Buffer,
        adj_buf: &wgpu::Buffer,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let (ace_origin, ace_dims, ace_cell_size, ace_offsets, ace_atoms) =
            build_uniform_cell_list(positions, ace_rcut + Self::VERLET_SKIN_A);
        let mut cell_pool = Vec::new();
        let ace_cell_off_base = cell_pool.len() as u32;
        cell_pool.extend_from_slice(&ace_offsets);
        let ace_cell_atm_base = cell_pool.len() as u32;
        if ace_atoms.is_empty() {
            cell_pool.push(0);
        } else {
            cell_pool.extend_from_slice(&ace_atoms);
        }
        let (pair_origin, pair_dims, pair_cell_size, pair_cell_off_base, pair_cell_atm_base) =
            if let Some(prc) = pair_rcut {
                let (po, pd, pcs, poff, patm) =
                    build_uniform_cell_list(positions, prc + Self::VERLET_SKIN_A);
                let ob = cell_pool.len() as u32;
                cell_pool.extend_from_slice(&poff);
                let ab = cell_pool.len() as u32;
                if patm.is_empty() {
                    cell_pool.push(0);
                } else {
                    cell_pool.extend_from_slice(&patm);
                }
                (po, pd, pcs, ob, ab)
            } else {
                (DVec3::ZERO, [1, 1, 1], 1.0, 0, 0)
            };

        let mut uniforms = *template;
        uniforms.ace_grid = [ace_dims[0], ace_dims[1], ace_dims[2], ace_cell_off_base];
        uniforms.pair_grid = [ace_cell_atm_base, pair_dims[0], pair_dims[1], pair_dims[2]];
        uniforms.cell_bases = [pair_cell_off_base, pair_cell_atm_base, 0, 0];
        uniforms.ace_origin = [
            ace_origin.x as f32,
            ace_origin.y as f32,
            ace_origin.z as f32,
            (1.0 / ace_cell_size) as f32,
        ];
        uniforms.pair_origin = [
            pair_origin.x as f32,
            pair_origin.y as f32,
            pair_origin.z as f32,
            (1.0 / pair_cell_size) as f32,
        ];
        solver
            .queue
            .write_buffer(u_buf, 0, bytemuck::bytes_of(&uniforms));

        let cell_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-delta-cells",
            bytemuck::cast_slice(&cell_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let bg = solver.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sess-delta-bg"),
            layout: &solver.delta_bgl,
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
                    resource: force_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: adj_buf.as_entire_binding(),
                },
            ],
        });
        (cell_buf, bg)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn evaluate(&mut self, positions: &[DVec3]) -> ForceEvaluation {
        let n = self.n.min(positions.len());
        if n == 0 {
            return ForceEvaluation {
                forces: Vec::new(),
                per_atom_strain_ev: Vec::new(),
                per_atom_force_mag: Vec::new(),
                energy: EnergyBreakdown::default(),
            };
        }

        // Check Verlet skin margin before deciding whether to rebuild spatial cell lists.
        let mut max_disp2 = 0.0_f64;
        for (cur, prev) in positions[..n].iter().zip(self.last_cell_pos.iter()) {
            max_disp2 = max_disp2.max((*cur - *prev).length_squared());
        }
        if max_disp2 > Self::REBUILD_THRESH_A * Self::REBUILD_THRESH_A {
            self.rebuild_all_cells(&positions[..n]);
        }

        for (dst, src) in self.pos_staging[..n].iter_mut().zip(positions[..n].iter()) {
            *dst = [src.x as f32, src.y as f32, src.z as f32, 0.0];
        }
        self.solver.queue.write_buffer(
            &self.pos_buf,
            0,
            bytemuck::cast_slice(&self.pos_staging[..n]),
        );

        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-eval-enc"),
                });
        self.encode_force_passes(&mut encoder);

        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        encoder.copy_buffer_to_buffer(&self.force_buf, 0, &self.readback_buf, 0, byte_size);
        self.solver.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..byte_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.solver.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let mut forces = vec![DVec3::ZERO; n];
        let mut per_atom_strain_ev = vec![0.0_f32; n];
        let mut per_atom_force_mag = vec![0.0_f32; n];
        let mut total_ev = 0.0_f64;
        let mut max_f = 0.0_f64;
        let mut sum_f2 = 0.0_f64;
        let mut mobile = 0usize;

        if let Ok(mapped) = slice.get_mapped_range() {
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            for i in 0..n {
                let v = raw[i];
                let e_i = f64::from(v[3]);
                total_ev += e_i;
                per_atom_strain_ev[i] = v[3].max(0.0);
                if self.frozen[i] {
                    forces[i] = DVec3::ZERO;
                    per_atom_force_mag[i] = 0.0;
                } else {
                    let f = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                    let mag2 = f.length_squared();
                    let mag = mag2.sqrt();
                    forces[i] = f;
                    per_atom_force_mag[i] = mag as f32;
                    max_f = max_f.max(mag);
                    sum_f2 += mag2;
                    mobile += 1;
                }
            }
            drop(mapped);
        }
        self.readback_buf.unmap();

        let rms_f = if mobile > 0 {
            (sum_f2 / mobile as f64).sqrt()
        } else {
            0.0
        };
        ForceEvaluation {
            forces,
            per_atom_strain_ev,
            per_atom_force_mag,
            energy: EnergyBreakdown {
                total_ev,
                bond_ev: 0.0,
                angle_ev: 0.0,
                vdw_ev: 0.0,
                max_force_ev_a: max_f,
                rms_force_ev_a: rms_f,
            },
        }
    }

    fn rebuild_all_cells(&mut self, positions: &[DVec3]) {
        let n = self.n.min(positions.len());
        let (pool_buf, uff_uniforms, uff_bg) = Self::build_uff_cells_and_bg(
            self.solver,
            &positions[..n],
            self.lj_cutoff,
            &self.static_index_prefix,
            self.bond_off_base,
            self.angle_off_base,
            self.excl_off_base,
            self.excl_ent_base,
            &self.u_buf,
            &self.pos_buf,
            &self.vel_buf,
            &self.force_buf,
            &self.param_buf,
            &self.be_buf,
            &self.ae_buf,
            &self.reduce_buf,
        );
        self.pool_buf = pool_buf;
        self.uff_uniforms = uff_uniforms;
        self.uff_bg = uff_bg;
        for stage in &mut self.delta_stages {
            let (cell_buf, bg) = Self::rebuild_delta_stage_cells(
                self.solver,
                &positions[..n],
                stage.ace_rcut,
                stage.pair_rcut,
                &stage.uniforms_template,
                &stage.u_buf,
                &self.pos_buf,
                &self.force_buf,
                &stage.meta_buf,
                &stage.weights_buf,
                &stage.adj_buf,
            );
            stage.cell_buf = cell_buf;
            stage.bg = bg;
        }
        self.last_cell_pos[..n].copy_from_slice(&positions[..n]);
    }

    fn encode_force_passes(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.n;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sess-uff-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.solver.force_pipeline);
            pass.set_bind_group(0, &self.uff_bg, &[]);
            dispatch_2d(&mut pass, n, 128);
        }
        for stage in &self.delta_stages {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sess-delta-fwd"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.solver.delta_ace_forward_pipeline);
                pass.set_bind_group(0, &stage.bg, &[]);
                dispatch_2d(&mut pass, n, 64);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sess-delta-gather"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.solver.delta_ace_gather_pipeline);
                pass.set_bind_group(0, &stage.bg, &[]);
                dispatch_2d(&mut pass, n, 64);
            }
            if stage.k_pair > 0 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sess-delta-pair"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.solver.delta_inter_pair_pipeline);
                pass.set_bind_group(0, &stage.bg, &[]);
                dispatch_2d(&mut pass, n, 64);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_vec4_buffer(&self, src: &wgpu::Buffer) -> Vec<[f32; 4]> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-vec4-readback-enc"),
                });
        encoder.copy_buffer_to_buffer(src, 0, &self.readback_buf, 0, byte_size);
        self.solver.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..byte_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.solver.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let out = if let Ok(mapped) = slice.get_mapped_range() {
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let v = raw.to_vec();
            drop(mapped);
            v
        } else {
            vec![[0.0; 4]; n]
        };
        self.readback_buf.unmap();
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn evaluate_and_reduce_gpu(&self) -> (f64, f64, f64, f64, f64, f64) {
        let n = self.n;
        if n == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-fire-eval-reduce-enc"),
                });
        self.encode_force_passes(&mut encoder);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sess-fire-reduce-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.solver.reduce_pipeline);
            pass.set_bind_group(0, &self.uff_bg, &[]);
            dispatch_2d(&mut pass, n, 128);
        }
        let reduce_bytes = (self.reduce_wg_count * 2 * std::mem::size_of::<[f32; 4]>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.reduce_buf,
            0,
            &self.reduce_readback_buf,
            0,
            reduce_bytes,
        );
        self.solver.queue.submit(Some(encoder.finish()));

        let slice = self.reduce_readback_buf.slice(..reduce_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.solver.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let mut sum_p = 0.0_f64;
        let mut sum_v2 = 0.0_f64;
        let mut sum_f2 = 0.0_f64;
        let mut max_f = 0.0_f64;
        let mut sum_e = 0.0_f64;
        let mut mobile = 0.0_f64;

        if let Ok(mapped) = slice.get_mapped_range() {
            let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            for pair in raw.as_chunks::<2>().0 {
                sum_p += f64::from(pair[0][0]);
                sum_v2 += f64::from(pair[0][1]);
                sum_f2 += f64::from(pair[0][2]);
                max_f = max_f.max(f64::from(pair[0][3]));
                sum_e += f64::from(pair[1][0]);
                mobile += f64::from(pair[1][1]);
            }
            drop(mapped);
        }
        self.reduce_readback_buf.unmap();
        (sum_p, sum_v2, sum_f2, max_f, sum_e, mobile)
    }

    /// Runs GPU-resident FIRE relaxation using the WGSL `fire_step` integrator and workgroup
    /// `fire_reduce` scalar readback (only 32 bytes per 128 atoms per step; zero per-step
    /// position uploads from CPU).
    #[cfg(not(target_arch = "wasm32"))]
    fn run_fire_gpu_resident(
        &mut self,
        initial_positions: &[DVec3],
        config: &FireConfig,
        record_stride: usize,
        source: &str,
    ) -> (RelaxationResult, Trajectory) {
        let n = self.n.min(initial_positions.len());
        let (_p0, _v2_0, f2_0, max_f0, e0, mob0) = self.evaluate_and_reduce_gpu();
        let initial_energy = EnergyBreakdown {
            total_ev: e0,
            bond_ev: 0.0,
            angle_ev: 0.0,
            vdw_ev: 0.0,
            max_force_ev_a: max_f0,
            rms_force_ev_a: if mob0 > 0.0 {
                (f2_0 / mob0).sqrt()
            } else {
                0.0
            },
        };

        let mut recorded: Vec<(u64, Option<f64>, Vec<DVec3>)> = vec![(
            0,
            Some(initial_energy.total_ev),
            initial_positions[..n].to_vec(),
        )];

        let mut dt = config.dt_init;
        let mut alpha = 0.1_f64;
        let mut n_pos = 0usize;
        let mut steps_taken = 0usize;
        let mut last_max_f = max_f0;
        let mut last_e = e0;
        let mut last_rms_f = initial_energy.rms_force_ev_a;
        let mut cum_disp_bound = 0.0_f64;

        let mut next_fire_mix = 0.0_f32;
        let mut next_reset_vel = 1.0_f32; // Step 1 starts from v = 0

        if last_max_f > config.force_tol_ev_a && config.max_steps > 0 {
            for step in 1..=config.max_steps {
                steps_taken = step;
                self.uff_uniforms.sim_params = [
                    self.lj_cutoff as f32,
                    dt as f32,
                    alpha as f32,
                    config.max_disp_angstrom as f32,
                ];
                self.uff_uniforms.fire_params = [next_fire_mix, next_reset_vel, 0.0, 0.0];
                self.solver.queue.write_buffer(
                    &self.u_buf,
                    0,
                    bytemuck::bytes_of(&self.uff_uniforms),
                );

                let mut encoder =
                    self.solver
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sess-fire-step-enc"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sess-fire-step-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.solver.step_pipeline);
                    pass.set_bind_group(0, &self.uff_bg, &[]);
                    dispatch_2d(&mut pass, n, 128);
                }
                self.solver.queue.submit(Some(encoder.finish()));

                cum_disp_bound += config.max_disp_angstrom;
                let need_snapshot = step.is_multiple_of(record_stride);
                let mut snapshot_pos: Option<Vec<DVec3>> = None;

                if cum_disp_bound >= Self::REBUILD_THRESH_A || need_snapshot {
                    let raw_pos = self.readback_vec4_buffer(&self.pos_buf);
                    let cur_pos: Vec<DVec3> = raw_pos
                        .iter()
                        .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                        .collect();
                    let mut max_disp2 = 0.0_f64;
                    for (cur, prev) in cur_pos.iter().zip(self.last_cell_pos.iter()) {
                        max_disp2 = max_disp2.max((*cur - *prev).length_squared());
                    }
                    if max_disp2 > Self::REBUILD_THRESH_A * Self::REBUILD_THRESH_A {
                        self.rebuild_all_cells(&cur_pos);
                        cum_disp_bound = 0.0;
                    } else {
                        cum_disp_bound = max_disp2.sqrt();
                    }
                    if need_snapshot {
                        snapshot_pos = Some(cur_pos);
                    }
                }

                let (power, v2, f2, max_f, e_tot, mob) = self.evaluate_and_reduce_gpu();
                last_max_f = max_f;
                last_e = e_tot;
                last_rms_f = if mob > 0.0 { (f2 / mob).sqrt() } else { 0.0 };

                if let Some(pos_snap) = snapshot_pos {
                    recorded.push((step as u64, Some(e_tot), pos_snap));
                }
                if max_f <= config.force_tol_ev_a {
                    break;
                }

                if power > 0.0 && f2 > 1e-24 {
                    n_pos += 1;
                    if n_pos > 5 {
                        dt = (dt * 1.1).min(config.dt_max);
                        alpha *= 0.99;
                    }
                    next_fire_mix = (alpha * (v2 / f2).sqrt()) as f32;
                    next_reset_vel = 0.0;
                } else {
                    n_pos = 0;
                    dt = (dt * 0.5).max(config.dt_init * 0.1);
                    alpha = 0.1;
                    next_fire_mix = 0.0;
                    next_reset_vel = 1.0;
                }
            }
        }

        // Single final readback of positions and per-atom forces/strain.
        let final_raw_pos = self.readback_vec4_buffer(&self.pos_buf);
        let final_positions: Vec<DVec3> = final_raw_pos
            .iter()
            .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
            .collect();
        let final_raw_force = self.readback_vec4_buffer(&self.force_buf);
        let mut per_atom_strain_ev = vec![0.0_f32; n];
        let mut per_atom_force_mag = vec![0.0_f32; n];
        for i in 0..n {
            let v = final_raw_force[i];
            per_atom_strain_ev[i] = v[3].max(0.0);
            if !self.frozen[i] {
                per_atom_force_mag[i] = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            }
        }

        if recorded.last().map(|f| f.0) != Some(steps_taken as u64) {
            recorded.push((steps_taken as u64, Some(last_e), final_positions.clone()));
        }

        let trajectory =
            Trajectory::from_frames(source.to_string(), recorded).unwrap_or_else(|_| Trajectory {
                source: source.to_string(),
                frames: Vec::new(),
                per_atom_rms_jitter_angstrom: Vec::new(),
                max_atom_jitter_angstrom: 0.0,
                mean_atom_jitter_angstrom: 0.0,
            });

        let result = RelaxationResult {
            positions: final_positions,
            initial_energy,
            final_energy: EnergyBreakdown {
                total_ev: last_e,
                bond_ev: 0.0,
                angle_ev: 0.0,
                vdw_ev: 0.0,
                max_force_ev_a: last_max_f,
                rms_force_ev_a: last_rms_f,
            },
            per_atom_strain_ev,
            per_atom_force_mag,
            steps_taken,
            converged: last_max_f <= config.force_tol_ev_a,
        };
        (result, trajectory)
    }

    fn submit_eval_pass(&mut self, positions: &[DVec3]) -> u64 {
        let n = self.n.min(positions.len());
        if n == 0 {
            return 0;
        }

        let mut max_disp2 = 0.0_f64;
        for (cur, prev) in positions[..n].iter().zip(self.last_cell_pos.iter()) {
            max_disp2 = max_disp2.max((*cur - *prev).length_squared());
        }
        if max_disp2 > Self::REBUILD_THRESH_A * Self::REBUILD_THRESH_A {
            self.rebuild_all_cells(&positions[..n]);
        }

        for (dst, src) in self.pos_staging[..n].iter_mut().zip(positions[..n].iter()) {
            *dst = [src.x as f32, src.y as f32, src.z as f32, 0.0];
        }
        self.solver.queue.write_buffer(
            &self.pos_buf,
            0,
            bytemuck::cast_slice(&self.pos_staging[..n]),
        );

        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-eval-enc-async"),
                });
        self.encode_force_passes(&mut encoder);

        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        encoder.copy_buffer_to_buffer(&self.force_buf, 0, &self.readback_buf, 0, byte_size);
        self.solver.queue.submit(Some(encoder.finish()));
        byte_size
    }

    fn finish_eval_readback(&self, byte_size: u64, mapped_ok: bool) -> ForceEvaluation {
        let n = self.n;
        if n == 0 || byte_size == 0 {
            return ForceEvaluation {
                forces: Vec::new(),
                per_atom_strain_ev: Vec::new(),
                per_atom_force_mag: Vec::new(),
                energy: EnergyBreakdown::default(),
            };
        }

        let mut forces = vec![DVec3::ZERO; n];
        let mut per_atom_strain_ev = vec![0.0_f32; n];
        let mut per_atom_force_mag = vec![0.0_f32; n];
        let mut total_ev = 0.0_f64;
        let mut max_f = 0.0_f64;
        let mut sum_f2 = 0.0_f64;
        let mut mobile = 0usize;

        if mapped_ok {
            let slice = self.readback_buf.slice(..byte_size);
            if let Ok(mapped) = slice.get_mapped_range() {
                let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                for i in 0..n {
                    let v = raw[i];
                    let e_i = f64::from(v[3]);
                    total_ev += e_i;
                    per_atom_strain_ev[i] = v[3].max(0.0);
                    if self.frozen[i] {
                        forces[i] = DVec3::ZERO;
                        per_atom_force_mag[i] = 0.0;
                    } else {
                        let f = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                        let mag2 = f.length_squared();
                        let mag = mag2.sqrt();
                        forces[i] = f;
                        per_atom_force_mag[i] = mag as f32;
                        max_f = max_f.max(mag);
                        sum_f2 += mag2;
                        mobile += 1;
                    }
                }
                drop(mapped);
            }
            self.readback_buf.unmap();
        }

        let rms_f = if mobile > 0 {
            (sum_f2 / mobile as f64).sqrt()
        } else {
            0.0
        };
        ForceEvaluation {
            forces,
            per_atom_strain_ev,
            per_atom_force_mag,
            energy: EnergyBreakdown {
                total_ev,
                bond_ev: 0.0,
                angle_ev: 0.0,
                vdw_ev: 0.0,
                max_force_ev_a: max_f,
                rms_force_ev_a: rms_f,
            },
        }
    }

    async fn readback_vec4_buffer_async(&self, src: &wgpu::Buffer) -> Vec<[f32; 4]> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-vec4-readback-enc-async"),
                });
        encoder.copy_buffer_to_buffer(src, 0, &self.readback_buf, 0, byte_size);
        self.solver.queue.submit(Some(encoder.finish()));

        if map_read_buffer_async(&self.solver.device, &self.readback_buf, byte_size).await {
            let slice = self.readback_buf.slice(..byte_size);
            let out = if let Ok(mapped) = slice.get_mapped_range() {
                let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                let v = raw.to_vec();
                drop(mapped);
                v
            } else {
                vec![[0.0; 4]; n]
            };
            self.readback_buf.unmap();
            out
        } else {
            vec![[0.0; 4]; n]
        }
    }

    async fn evaluate_and_reduce_gpu_async(&self) -> (f64, f64, f64, f64, f64, f64) {
        let n = self.n;
        if n == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mut encoder =
            self.solver
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sess-fire-eval-reduce-enc-async"),
                });
        self.encode_force_passes(&mut encoder);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sess-fire-reduce-pass-async"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.solver.reduce_pipeline);
            pass.set_bind_group(0, &self.uff_bg, &[]);
            dispatch_2d(&mut pass, n, 128);
        }
        let reduce_bytes = (self.reduce_wg_count * 2 * std::mem::size_of::<[f32; 4]>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.reduce_buf,
            0,
            &self.reduce_readback_buf,
            0,
            reduce_bytes,
        );
        self.solver.queue.submit(Some(encoder.finish()));

        let mut sum_p = 0.0_f64;
        let mut sum_v2 = 0.0_f64;
        let mut sum_f2 = 0.0_f64;
        let mut max_f = 0.0_f64;
        let mut sum_e = 0.0_f64;
        let mut mobile = 0.0_f64;

        if map_read_buffer_async(&self.solver.device, &self.reduce_readback_buf, reduce_bytes).await
        {
            let slice = self.reduce_readback_buf.slice(..reduce_bytes);
            if let Ok(mapped) = slice.get_mapped_range() {
                let raw: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                for pair in raw.as_chunks::<2>().0 {
                    sum_p += f64::from(pair[0][0]);
                    sum_v2 += f64::from(pair[0][1]);
                    sum_f2 += f64::from(pair[0][2]);
                    max_f = max_f.max(f64::from(pair[0][3]));
                    sum_e += f64::from(pair[1][0]);
                    mobile += f64::from(pair[1][1]);
                }
                drop(mapped);
            }
            self.reduce_readback_buf.unmap();
        }
        (sum_p, sum_v2, sum_f2, max_f, sum_e, mobile)
    }

    async fn run_fire_gpu_resident_async(
        &mut self,
        initial_positions: &[DVec3],
        config: &FireConfig,
        record_stride: usize,
        source: &str,
        cancel: Option<&AtomicBool>,
    ) -> (RelaxationResult, Trajectory) {
        let n = self.n.min(initial_positions.len());
        let (_p0, _v2_0, f2_0, max_f0, e0, mob0) = self.evaluate_and_reduce_gpu_async().await;
        let initial_energy = EnergyBreakdown {
            total_ev: e0,
            bond_ev: 0.0,
            angle_ev: 0.0,
            vdw_ev: 0.0,
            max_force_ev_a: max_f0,
            rms_force_ev_a: if mob0 > 0.0 {
                (f2_0 / mob0).sqrt()
            } else {
                0.0
            },
        };

        let mut recorded: Vec<(u64, Option<f64>, Vec<DVec3>)> = vec![(
            0,
            Some(initial_energy.total_ev),
            initial_positions[..n].to_vec(),
        )];

        let mut dt = config.dt_init;
        let mut alpha = 0.1_f64;
        let mut n_pos = 0usize;
        let mut steps_taken = 0usize;
        let mut last_max_f = max_f0;
        let mut last_e = e0;
        let mut last_rms_f = initial_energy.rms_force_ev_a;
        let mut cum_disp_bound = 0.0_f64;

        let mut next_fire_mix = 0.0_f32;
        let mut next_reset_vel = 1.0_f32;

        if last_max_f > config.force_tol_ev_a && config.max_steps > 0 {
            for step in 1..=config.max_steps {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                steps_taken = step;
                self.uff_uniforms.sim_params = [
                    self.lj_cutoff as f32,
                    dt as f32,
                    alpha as f32,
                    config.max_disp_angstrom as f32,
                ];
                self.uff_uniforms.fire_params = [next_fire_mix, next_reset_vel, 0.0, 0.0];
                self.solver.queue.write_buffer(
                    &self.u_buf,
                    0,
                    bytemuck::bytes_of(&self.uff_uniforms),
                );

                let mut encoder =
                    self.solver
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sess-fire-step-enc-async"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sess-fire-step-pass-async"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.solver.step_pipeline);
                    pass.set_bind_group(0, &self.uff_bg, &[]);
                    dispatch_2d(&mut pass, n, 128);
                }
                self.solver.queue.submit(Some(encoder.finish()));

                cum_disp_bound += config.max_disp_angstrom;
                let need_snapshot = step.is_multiple_of(record_stride);
                let mut snapshot_pos: Option<Vec<DVec3>> = None;

                if cum_disp_bound >= Self::REBUILD_THRESH_A || need_snapshot {
                    let raw_pos = self.readback_vec4_buffer_async(&self.pos_buf).await;
                    let cur_pos: Vec<DVec3> = raw_pos
                        .iter()
                        .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                        .collect();
                    let mut max_disp2 = 0.0_f64;
                    for (cur, prev) in cur_pos.iter().zip(self.last_cell_pos.iter()) {
                        max_disp2 = max_disp2.max((*cur - *prev).length_squared());
                    }
                    if max_disp2 > Self::REBUILD_THRESH_A * Self::REBUILD_THRESH_A {
                        self.rebuild_all_cells(&cur_pos);
                        cum_disp_bound = 0.0;
                    } else {
                        cum_disp_bound = max_disp2.sqrt();
                    }
                    if need_snapshot {
                        snapshot_pos = Some(cur_pos);
                    }
                }

                let (power, v2, f2, max_f, e_tot, mob) = self.evaluate_and_reduce_gpu_async().await;
                last_max_f = max_f;
                last_e = e_tot;
                last_rms_f = if mob > 0.0 { (f2 / mob).sqrt() } else { 0.0 };

                if let Some(pos_snap) = snapshot_pos {
                    recorded.push((step as u64, Some(e_tot), pos_snap));
                }
                if max_f <= config.force_tol_ev_a {
                    break;
                }

                if power > 0.0 && f2 > 1e-24 {
                    n_pos += 1;
                    if n_pos > 5 {
                        dt = (dt * 1.1).min(config.dt_max);
                        alpha *= 0.99;
                    }
                    next_fire_mix = (alpha * (v2 / f2).sqrt()) as f32;
                    next_reset_vel = 0.0;
                } else {
                    n_pos = 0;
                    dt = (dt * 0.5).max(config.dt_init * 0.1);
                    alpha = 0.1;
                    next_fire_mix = 0.0;
                    next_reset_vel = 1.0;
                }
            }
        }

        let final_raw_pos = self.readback_vec4_buffer_async(&self.pos_buf).await;
        let final_positions: Vec<DVec3> = final_raw_pos
            .iter()
            .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
            .collect();
        let final_raw_force = self.readback_vec4_buffer_async(&self.force_buf).await;
        let mut per_atom_strain_ev = vec![0.0_f32; n];
        let mut per_atom_force_mag = vec![0.0_f32; n];
        for i in 0..n {
            let v = final_raw_force[i];
            per_atom_strain_ev[i] = v[3].max(0.0);
            if !self.frozen[i] {
                per_atom_force_mag[i] = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            }
        }

        if recorded.last().map(|f| f.0) != Some(steps_taken as u64) {
            recorded.push((steps_taken as u64, Some(last_e), final_positions.clone()));
        }

        let trajectory =
            Trajectory::from_frames(source.to_string(), recorded).unwrap_or_else(|_| Trajectory {
                source: source.to_string(),
                frames: Vec::new(),
                per_atom_rms_jitter_angstrom: Vec::new(),
                max_atom_jitter_angstrom: 0.0,
                mean_atom_jitter_angstrom: 0.0,
            });

        let result = RelaxationResult {
            positions: final_positions,
            initial_energy,
            final_energy: EnergyBreakdown {
                total_ev: last_e,
                bond_ev: 0.0,
                angle_ev: 0.0,
                vdw_ev: 0.0,
                max_force_ev_a: last_max_f,
                rms_force_ev_a: last_rms_f,
            },
            per_atom_strain_ev,
            per_atom_force_mag,
            steps_taken,
            converged: last_max_f <= config.force_tol_ev_a,
        };
        (result, trajectory)
    }
}

async fn map_read_buffer_async(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_size: u64,
) -> bool {
    let slice = buffer.slice(..byte_size);
    let (tx, rx) = futures_channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    #[cfg(not(target_arch = "wasm32"))]
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    matches!(rx.await, Ok(Ok(())))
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

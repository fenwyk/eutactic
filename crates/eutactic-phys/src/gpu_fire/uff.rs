//! Synchronous UFF force evaluation, bind-group construction, and GPU force readback.

#[cfg(not(target_arch = "wasm32"))]
use bytemuck::Zeroable;
#[cfg(not(target_arch = "wasm32"))]
use glam::DVec3;

#[cfg(not(target_arch = "wasm32"))]
use crate::forcefield::ForceFieldTopology;

#[cfg(not(target_arch = "wasm32"))]
use super::{GpuCsrAngle, GpuCsrBond, SimUniforms, build_uniform_cell_list, dispatch_2d, make_buf};
use super::{GpuFireSolver, UffBindGroupBuffers};

impl GpuFireSolver {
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
            UffBindGroupBuffers {
                u_buf: &u_buf,
                pos_buf: &pos_buf,
                vel_buf: &vel_buf,
                force_buf: &force_buf,
                param_buf: &param_buf,
                be_buf: &be_buf,
                ae_buf: &ae_buf,
                pool_buf: &pool_buf,
                reduce_buf: &reduce_buf,
            },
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

    pub(super) fn make_uff_bind_group(
        &self,
        label: &str,
        bufs: UffBindGroupBuffers<'_>,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bufs.u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bufs.pos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bufs.vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs.force_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bufs.param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bufs.be_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bufs.ae_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bufs.pool_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: bufs.reduce_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn submit_and_readback_forces(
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
}

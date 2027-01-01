//! Two-scale ACE-MLP + inter-part pair residual GPU compute encoding and synchronous evaluation.

use bytemuck::Zeroable;
use eutactic_core::Element;
use glam::DVec3;

use crate::delta_mlp::{DeltaPotentialError, TwoScaleDeltaPotential};
use crate::forcefield::ForceFieldTopology;

use super::{
    DeltaAtomInputs, DeltaStageSpec, DeltaUniforms, GpuCsrAngle, GpuCsrBond, GpuFireSolver,
    MAX_WGSL_DESC, MAX_WGSL_HIDDEN, MAX_WGSL_SB1, MAX_WGSL_SB2, SimUniforms, UffBindGroupBuffers,
    build_uniform_cell_list, dispatch_2d, eval_species_mlp_zero_f64, make_buf,
};

impl GpuFireSolver {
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
            DeltaAtomInputs {
                positions,
                elements,
                part_ids,
                frozen,
            },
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
            DeltaAtomInputs {
                positions: &positions[..n],
                elements,
                part_ids,
                frozen: &topo.frozen[..n],
            },
            delta,
        )?;

        Ok(self.submit_and_readback_forces(encoder, &force_buf, n))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_two_scale_delta(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        atoms: DeltaAtomInputs<'_>,
        delta: &TwoScaleDeltaPotential,
    ) -> Result<(), DeltaPotentialError> {
        // Stage 1: Intra-part ACE-MLP + inter-part pair residual in one bind group.
        self.encode_delta_stage(
            encoder,
            pos_buf,
            force_buf,
            atoms,
            DeltaStageSpec {
                ace: &delta.intra,
                scope_mode: 1, // IntraPart
                inter_pair: Some(&delta.inter_pair),
            },
        )?;

        // Stage 2 (optional): zero-anchored inter-part many-body ACE-MLP.
        if let Some(mb) = &delta.inter_manybody {
            self.encode_delta_stage(
                encoder,
                pos_buf,
                force_buf,
                atoms,
                DeltaStageSpec {
                    ace: mb,
                    scope_mode: 2, // InterPartZeroAnchored
                    inter_pair: None,
                },
            )?;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_delta_stage(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        atoms: DeltaAtomInputs<'_>,
        spec: DeltaStageSpec<'_>,
    ) -> Result<(), DeltaPotentialError> {
        let DeltaAtomInputs {
            positions,
            elements,
            part_ids,
            frozen,
        } = atoms;
        let DeltaStageSpec {
            ace,
            scope_mode,
            inter_pair,
        } = spec;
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
}

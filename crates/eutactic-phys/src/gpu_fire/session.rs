//! Persistent GPU evaluation session (`GpuEvalSession`) with Verlet skin-margin cell caching
//! and GPU-resident FIRE relaxation loops (sync and async).

use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::Zeroable;
use eutactic_core::Element;
use glam::DVec3;

use crate::delta_mlp::{DeltaPotentialError, TwoScaleDeltaPotential};
use crate::fire::{EnergyBreakdown, FireConfig, ForceEvaluation, RelaxationResult};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::Trajectory;

use super::{
    DeltaAtomInputs, DeltaStageSpec, DeltaUniforms, GpuCsrAngle, GpuCsrBond, GpuFireSolver,
    MAX_WGSL_DESC, MAX_WGSL_HIDDEN, MAX_WGSL_SB1, MAX_WGSL_SB2, SimUniforms, UffBindGroupBuffers,
    build_uniform_cell_list, dispatch_2d, eval_species_mlp_zero_f64, make_buf,
};

struct UffPoolLayout<'a> {
    lj_cutoff: f64,
    static_prefix: &'a [u32],
    bond_off_base: u32,
    angle_off_base: u32,
    excl_off_base: u32,
    excl_ent_base: u32,
}

struct UffSessionBuffers<'a> {
    u_buf: &'a wgpu::Buffer,
    pos_buf: &'a wgpu::Buffer,
    vel_buf: &'a wgpu::Buffer,
    force_buf: &'a wgpu::Buffer,
    param_buf: &'a wgpu::Buffer,
    be_buf: &'a wgpu::Buffer,
    ae_buf: &'a wgpu::Buffer,
    reduce_buf: &'a wgpu::Buffer,
}

struct DeltaStageBuffers<'a> {
    u_buf: &'a wgpu::Buffer,
    pos_buf: &'a wgpu::Buffer,
    force_buf: &'a wgpu::Buffer,
    meta_buf: &'a wgpu::Buffer,
    weights_buf: &'a wgpu::Buffer,
    adj_buf: &'a wgpu::Buffer,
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

pub(super) struct GpuEvalSession<'a> {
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
    pub(super) readback_buf: wgpu::Buffer,
    uff_uniforms: SimUniforms,
    uff_bg: wgpu::BindGroup,
    delta_stages: Vec<GpuDeltaStageState>,
    pos_staging: Vec<[f32; 4]>,
    last_cell_pos: Vec<DVec3>,
}

impl<'a> GpuEvalSession<'a> {
    const VERLET_SKIN_A: f64 = 0.6;
    const REBUILD_THRESH_A: f64 = 0.28;

    pub(super) fn new(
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
            UffPoolLayout {
                lj_cutoff: topo.lj_cutoff,
                static_prefix: &static_index_prefix,
                bond_off_base,
                angle_off_base,
                excl_off_base,
                excl_ent_base,
            },
            UffSessionBuffers {
                u_buf: &u_buf,
                pos_buf: &pos_buf,
                vel_buf: &vel_buf,
                force_buf: &force_buf,
                param_buf: &param_buf,
                be_buf: &be_buf,
                ae_buf: &ae_buf,
                reduce_buf: &reduce_buf,
            },
        );

        let mut delta_stages = Vec::new();
        if let Some(d) = delta {
            let atoms = DeltaAtomInputs {
                positions: &positions[..n],
                elements,
                part_ids,
                frozen: &topo.frozen[..n],
            };
            delta_stages.push(Self::build_delta_stage_state(
                solver,
                &pos_buf,
                &force_buf,
                atoms,
                DeltaStageSpec {
                    ace: &d.intra,
                    scope_mode: 1,
                    inter_pair: Some(&d.inter_pair),
                },
            )?);
            if let Some(mb) = &d.inter_manybody {
                delta_stages.push(Self::build_delta_stage_state(
                    solver,
                    &pos_buf,
                    &force_buf,
                    atoms,
                    DeltaStageSpec {
                        ace: mb,
                        scope_mode: 2,
                        inter_pair: None,
                    },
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

    fn build_uff_cells_and_bg(
        solver: &GpuFireSolver,
        positions: &[DVec3],
        layout: UffPoolLayout<'_>,
        bufs: UffSessionBuffers<'_>,
    ) -> (wgpu::Buffer, SimUniforms, wgpu::BindGroup) {
        let n = positions.len();
        let (grid_origin, grid_dims, eff_cell_size, cell_offsets, cell_atoms) =
            build_uniform_cell_list(positions, layout.lj_cutoff + Self::VERLET_SKIN_A);
        let mut index_pool = Vec::with_capacity(
            layout.static_prefix.len() + cell_offsets.len() + cell_atoms.len().max(1),
        );
        index_pool.extend_from_slice(layout.static_prefix);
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
            sim_params: [layout.lj_cutoff as f32, 0.08, 0.1, 0.12],
            fire_params: [0.0, 0.0, 0.0, 0.0],
            pool_bases_a: [
                layout.bond_off_base,
                layout.angle_off_base,
                layout.excl_off_base,
                layout.excl_ent_base,
            ],
            pool_bases_b: [cell_off_base, cell_atm_base, 0, 0],
        };
        solver
            .queue
            .write_buffer(bufs.u_buf, 0, bytemuck::bytes_of(&uniforms));
        let pool_buf = make_buf(
            &solver.device,
            &solver.queue,
            "sess-pool",
            bytemuck::cast_slice(&index_pool),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let bg = solver.make_uff_bind_group(
            "sess-uff-bg",
            UffBindGroupBuffers {
                u_buf: bufs.u_buf,
                pos_buf: bufs.pos_buf,
                vel_buf: bufs.vel_buf,
                force_buf: bufs.force_buf,
                param_buf: bufs.param_buf,
                be_buf: bufs.be_buf,
                ae_buf: bufs.ae_buf,
                pool_buf: &pool_buf,
                reduce_buf: bufs.reduce_buf,
            },
        );
        (pool_buf, uniforms, bg)
    }

    fn build_delta_stage_state(
        solver: &GpuFireSolver,
        pos_buf: &wgpu::Buffer,
        force_buf: &wgpu::Buffer,
        atoms: DeltaAtomInputs<'_>,
        spec: DeltaStageSpec<'_>,
    ) -> Result<GpuDeltaStageState, DeltaPotentialError> {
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
            DeltaStageBuffers {
                u_buf: &u_buf,
                pos_buf,
                force_buf,
                meta_buf: &meta_buf,
                weights_buf: &weights_buf,
                adj_buf: &adj_buf,
            },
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

    fn rebuild_delta_stage_cells(
        solver: &GpuFireSolver,
        positions: &[DVec3],
        ace_rcut: f64,
        pair_rcut: Option<f64>,
        template: &DeltaUniforms,
        bufs: DeltaStageBuffers<'_>,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let DeltaStageBuffers {
            u_buf,
            pos_buf,
            force_buf,
            meta_buf,
            weights_buf,
            adj_buf,
        } = bufs;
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
    pub(super) fn evaluate(&mut self, positions: &[DVec3]) -> ForceEvaluation {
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
            UffPoolLayout {
                lj_cutoff: self.lj_cutoff,
                static_prefix: &self.static_index_prefix,
                bond_off_base: self.bond_off_base,
                angle_off_base: self.angle_off_base,
                excl_off_base: self.excl_off_base,
                excl_ent_base: self.excl_ent_base,
            },
            UffSessionBuffers {
                u_buf: &self.u_buf,
                pos_buf: &self.pos_buf,
                vel_buf: &self.vel_buf,
                force_buf: &self.force_buf,
                param_buf: &self.param_buf,
                be_buf: &self.be_buf,
                ae_buf: &self.ae_buf,
                reduce_buf: &self.reduce_buf,
            },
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
                DeltaStageBuffers {
                    u_buf: &stage.u_buf,
                    pos_buf: &self.pos_buf,
                    force_buf: &self.force_buf,
                    meta_buf: &stage.meta_buf,
                    weights_buf: &stage.weights_buf,
                    adj_buf: &stage.adj_buf,
                },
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
    pub(super) fn run_fire_gpu_resident(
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

    pub(super) fn submit_eval_pass(&mut self, positions: &[DVec3]) -> u64 {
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

    pub(super) fn finish_eval_readback(&self, byte_size: u64, mapped_ok: bool) -> ForceEvaluation {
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

    pub(super) async fn run_fire_gpu_resident_async(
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

pub(super) async fn map_read_buffer_async(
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

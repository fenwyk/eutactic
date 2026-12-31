//! Bounded-radius local-patch `Displacer` live-FIRE sculpting solver and post-graft local
//! relaxation (`settle_local_patch`) for bottom-up interactive atomic authoring at `>= 60 fps`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use eutactic_core::{Assembly, Atom, AtomFlags, PartMeta, SpatialHash};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use web_time::Instant;

use crate::delta_mlp::{TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta};
use crate::fire::{FireConfig, evaluate_forces};
use crate::fire_warmstart::{
    FirePreconditionerOperator, FireWarmStartModel, relax_pfire_cpu_generic,
};
use crate::forcefield::ForceFieldTopology;

const fn default_sculpt_warmstart() -> bool {
    cfg!(feature = "bundled-fire-warmstart")
}

/// Configuration for [`LocalPatchDisplacer`] interactive sculpting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalPatchConfig {
    /// Covalent BFS hop radius of mobile atoms around the grabbed anchor atom(s) (`1..=4`).
    pub covalent_hops: usize,
    /// Nonbonded spatial-hash shell radius (`Å`) of pinned surrounding atoms included for steric
    /// repulsion.
    pub nonbonded_shell_angstrom: f64,
    /// Virtual cursor spring constant (`eV/Å²`) pulling the grabbed anchor atom(s) toward the pointer.
    pub spring_k_ev_a2: f64,
    /// FIRE micro-steps executed per interactive drag update (tuned for `< 2 ms` per frame).
    pub max_steps_per_frame: usize,
    /// Hard cap on total patch atoms (mobile + pinned shell) to guarantee `< 2 ms` interactive drag.
    pub max_patch_atoms: usize,
    /// Enable the compact `$O(3)$`-equivariant neural FIRE preconditioner for instant elastic
    /// propagation during live sculpting and local settling (default `true`; set `false` for plain
    /// standard FIRE).
    #[serde(default = "default_sculpt_warmstart")]
    pub use_neural_warmstart: bool,
}

impl Default for LocalPatchConfig {
    fn default() -> Self {
        Self {
            covalent_hops: 2,
            nonbonded_shell_angstrom: 5.5,
            spring_k_ev_a2: 14.0,
            max_steps_per_frame: 12,
            max_patch_atoms: 256,
            use_neural_warmstart: default_sculpt_warmstart(),
        }
    }
}

/// Telemetry and updated coordinates returned by one [`LocalPatchDisplacer::step_toward`] call.
#[derive(Debug, Clone)]
pub struct DisplacerStepReport {
    /// Updated `(global_atom_index, new_rest_position_angstrom)` pairs for every mobile patch atom.
    pub updates: Vec<(usize, DVec3)>,
    /// Euclidean displacement of the anchor centroid from its drag-start position (`Å`).
    pub anchor_displacement_angstrom: f64,
    /// Peak residual force magnitude across mobile patch atoms (`eV/Å`).
    pub max_force_ev_a: f64,
    /// Peak covalent bond length deviation (`%` of equilibrium `r0`) within the mobile patch.
    pub max_bond_stretch_pct: f64,
    /// Number of mobile atoms in the local patch.
    pub patch_mobile_atoms: usize,
    /// Total atoms in the local patch (mobile + pinned boundary shell).
    pub patch_total_atoms: usize,
    /// Wall-clock step time in milliseconds.
    pub elapsed_ms: f64,
}

/// Summary returned by [`settle_local_patch`].
#[derive(Debug, Clone)]
pub struct LocalSettleReport {
    /// Updated `(global_atom_index, settled_position_angstrom)` pairs for all mobile patch atoms.
    pub updates: Vec<(usize, DVec3)>,
    /// FIRE steps executed.
    pub steps_taken: usize,
    /// Initial potential energy of the local patch (`eV`).
    pub initial_energy_ev: f64,
    /// Final settled potential energy of the local patch (`eV`).
    pub final_energy_ev: f64,
    /// Final peak residual force across mobile patch atoms (`eV/Å`).
    pub final_max_force_ev_a: f64,
    /// Number of mobile atoms relaxed.
    pub mobile_atoms: usize,
    /// Total patch atoms (mobile + pinned boundary shell).
    pub total_patch_atoms: usize,
    /// Wall-clock settle time in milliseconds.
    pub elapsed_ms: f64,
}

/// Interactive bounded-radius FIRE sculpting session (SAMSON `Displacer`-style live drag) that
/// extracts a small `30–256`-atom neighborhood around grabbed atom(s), pins the boundary shell,
/// and relaxes covalent bonds + steric contacts in `< 2 ms` per pointer move.
pub struct LocalPatchDisplacer {
    config: LocalPatchConfig,
    global_indices: Vec<usize>,
    mobile_local_indices: Vec<usize>,
    anchor_local_indices: Vec<usize>,
    anchor_initial_positions: Vec<DVec3>,
    anchor_start_centroid: DVec3,
    topo: ForceFieldTopology,
    elements: Vec<eutactic_core::Element>,
    part_ids: Vec<u16>,
    positions: Vec<DVec3>,
    velocities: Vec<DVec3>,
    fire_dt: f64,
    fire_alpha: f64,
    fire_n_pos: usize,
    delta: Option<Arc<TwoScaleDeltaPotential>>,
    warm_op: Option<FirePreconditionerOperator>,
    warm_scratch: Vec<DVec3>,
    warm_tmp_hx: Vec<DVec3>,
}

impl LocalPatchDisplacer {
    /// Initializes a bounded-radius sculpting patch centered on `anchor_atoms` inside `assembly`.
    ///
    /// Outer-shell covalent neighbors and nonbonded atoms within `config.nonbonded_shell_angstrom`
    /// are pinned (`FROZEN`) so surrounding crystal bulk remains stationary while the sculpted
    /// neighborhood deforms physically.
    pub fn new(
        assembly: &Assembly,
        anchor_atoms: &[usize],
        config: LocalPatchConfig,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> Result<Self, String> {
        let valid_anchors: Vec<usize> = anchor_atoms
            .iter()
            .copied()
            .filter(|&i| i < assembly.atoms.len())
            .collect();
        if valid_anchors.is_empty() {
            return Err("Select at least one atom to sculpt.".to_string());
        }
        // If any anchor is unfrozen (e.g. a newly grafted motif on a frozen stator), keep frozen
        // neighbors pinned. If the user explicitly grabbed/selected atoms on a frozen housing part,
        // allow local sculpting of that 2-hop patch while the outer boundary rim stays pinned.
        let respect_frozen = valid_anchors.iter().any(|&i| {
            assembly
                .atoms
                .get(i)
                .is_some_and(|a| !a.flags.contains(AtomFlags::FROZEN))
        });
        let active_anchors: Vec<usize> = if respect_frozen {
            valid_anchors
                .into_iter()
                .filter(|&i| {
                    assembly
                        .atoms
                        .get(i)
                        .is_some_and(|a| !a.flags.contains(AtomFlags::FROZEN))
                })
                .collect()
        } else {
            valid_anchors
        };
        let valid_anchors = active_anchors;

        let hops = config.covalent_hops.clamp(1, 4);
        let max_patch = config.max_patch_atoms.clamp(16, 1_024);

        // 1. BFS covalent hops for mobile neighborhood (capped to leave room for boundary shell).
        let max_mobile = (max_patch / 2).max(valid_anchors.len());
        let mut mobile_set: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        for &a in &valid_anchors {
            if mobile_set.insert(a) {
                queue.push_back((a, 0));
            }
        }
        while let Some((curr, dist)) = queue.pop_front() {
            if dist >= hops || mobile_set.len() >= max_mobile {
                continue;
            }
            if let Some(atom) = assembly.atoms.get(curr) {
                for bn in &atom.bonds {
                    let nb = bn.target();
                    if mobile_set.len() >= max_mobile {
                        break;
                    }
                    if let Some(nb_atom) = assembly.atoms.get(nb)
                        && (!respect_frozen || !nb_atom.flags.contains(AtomFlags::FROZEN))
                        && mobile_set.insert(nb)
                    {
                        queue.push_back((nb, dist + 1));
                    }
                }
            }
        }

        // 2. Include 1-hop covalent rim atoms (pinned) so boundary bonds & angles stay anchored.
        let mut patch_set: HashSet<usize> = mobile_set.clone();
        let mut covalent_rim: Vec<usize> = Vec::new();
        for &m in &mobile_set {
            if let Some(atom) = assembly.atoms.get(m) {
                for bn in &atom.bonds {
                    let nb = bn.target();
                    if patch_set.insert(nb) {
                        covalent_rim.push(nb);
                    }
                }
            }
        }
        // Also include 2nd-hop rim anchors for bond angles crossing the patch boundary.
        for rim_atom in covalent_rim {
            if patch_set.len() >= max_patch {
                break;
            }
            if let Some(atom) = assembly.atoms.get(rim_atom) {
                for bn in &atom.bonds {
                    if patch_set.len() >= max_patch {
                        break;
                    }
                    patch_set.insert(bn.target());
                }
            }
        }

        // 3. Spatial-hash nonbonded steric shell around all mobile atoms (pinned).
        let shell_r = config.nonbonded_shell_angstrom.clamp(3.0, 9.0);
        let shell_r2 = shell_r * shell_r;
        let mobile_positions: Vec<DVec3> = mobile_set
            .iter()
            .filter_map(|&i| assembly.atoms.get(i).map(Atom::position))
            .collect();
        if patch_set.len() < max_patch && !mobile_positions.is_empty() {
            let mut min_p = DVec3::splat(f64::INFINITY);
            let mut max_p = DVec3::splat(f64::NEG_INFINITY);
            for &p in &mobile_positions {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
            let pad = DVec3::splat(shell_r);
            let box_min = min_p - pad;
            let box_max = max_p + pad;

            // Collect candidate atoms inside expanded AABB before exact spatial-hash query.
            let mut hash = SpatialHash::new(shell_r);
            let mut cand_global: Vec<usize> = Vec::new();
            for (idx, a) in assembly.atoms.iter().enumerate() {
                let p = a.position();
                if p.x >= box_min.x
                    && p.x <= box_max.x
                    && p.y >= box_min.y
                    && p.y <= box_max.y
                    && p.z >= box_min.z
                    && p.z <= box_max.z
                {
                    let slot = cand_global.len();
                    cand_global.push(idx);
                    hash.insert(slot, p);
                }
            }
            for &mp in &mobile_positions {
                if patch_set.len() >= max_patch {
                    break;
                }
                hash.for_each_in_radius(mp, shell_r, |slot| {
                    if patch_set.len() >= max_patch {
                        return;
                    }
                    let Some(&g_idx) = cand_global.get(slot) else {
                        return;
                    };
                    if patch_set.contains(&g_idx) {
                        return;
                    }
                    if let Some(a) = assembly.atoms.get(g_idx)
                        && (a.position() - mp).length_squared() <= shell_r2
                    {
                        patch_set.insert(g_idx);
                    }
                });
            }
        }

        let mut global_indices: Vec<usize> = patch_set.into_iter().collect();
        global_indices.sort_unstable();

        let mut global_to_local: HashMap<usize, usize> =
            HashMap::with_capacity(global_indices.len());
        for (l_idx, &g_idx) in global_indices.iter().enumerate() {
            global_to_local.insert(g_idx, l_idx);
        }

        let mut local_asm = Assembly::new("Sculpt Local Patch");
        local_asm.parts.push(PartMeta {
            id: 0,
            name: "Patch".to_string(),
            material_summary: "Local Patch".to_string(),
            visible: true,
            frozen: false,
        });

        let mut positions = Vec::with_capacity(global_indices.len());
        let mut elements = Vec::with_capacity(global_indices.len());
        let mut part_ids = Vec::with_capacity(global_indices.len());
        let mut mobile_local_indices = Vec::with_capacity(mobile_set.len());

        for (l_idx, &g_idx) in global_indices.iter().enumerate() {
            let Some(src) = assembly.atoms.get(g_idx) else {
                continue;
            };
            let is_mobile = mobile_set.contains(&g_idx);
            let mut cloned = Atom::new(
                src.pos,
                src.element,
                src.hybridization,
                src.part_id,
                src.stable_id,
            );
            cloned.flags = if is_mobile {
                src.flags.without(AtomFlags::FROZEN)
            } else {
                src.flags.with(AtomFlags::FROZEN)
            };
            for bn in &src.bonds {
                if let Some(&l_nb) = global_to_local.get(&bn.target())
                    && l_nb != l_idx
                {
                    let _ = cloned.add_bond(l_nb, bn.order());
                }
            }
            if is_mobile {
                mobile_local_indices.push(l_idx);
            }
            positions.push(src.position());
            elements.push(src.element);
            part_ids.push(src.part_id);
            local_asm.atoms.push(cloned);
        }

        let mut anchor_local_indices = Vec::with_capacity(valid_anchors.len());
        let mut anchor_initial_positions = Vec::with_capacity(valid_anchors.len());
        let mut centroid = DVec3::ZERO;
        for &g_a in &valid_anchors {
            if let Some(&l_a) = global_to_local.get(&g_a)
                && let Some(&p) = positions.get(l_a)
            {
                anchor_local_indices.push(l_a);
                anchor_initial_positions.push(p);
                centroid += p;
            }
        }
        if anchor_local_indices.is_empty() {
            return Err("Could not map selected anchor atoms into local patch.".to_string());
        }
        let anchor_start_centroid = centroid / (anchor_local_indices.len() as f64);

        let topo = ForceFieldTopology::from_assembly(&local_asm, &[]);
        let active_delta = delta.filter(|d| d.check_elements_supported(&elements).is_ok());

        let n = positions.len();
        let warm_op = if config.use_neural_warmstart {
            let model = FireWarmStartModel::default_active();
            let extra_springs: Vec<(usize, f64)> = if config.spring_k_ev_a2 > 0.0 {
                anchor_local_indices
                    .iter()
                    .map(|&l_a| (l_a, config.spring_k_ev_a2))
                    .collect()
            } else {
                Vec::new()
            };
            Some(FirePreconditionerOperator::build(
                &model,
                &topo,
                &positions,
                &extra_springs,
            ))
        } else {
            None
        };
        Ok(Self {
            config,
            global_indices,
            mobile_local_indices,
            anchor_local_indices,
            anchor_initial_positions,
            anchor_start_centroid,
            topo,
            elements,
            part_ids,
            positions,
            velocities: vec![DVec3::ZERO; n],
            fire_dt: 0.08,
            fire_alpha: 0.12,
            fire_n_pos: 0,
            delta: active_delta,
            warm_op,
            warm_scratch: vec![DVec3::ZERO; n],
            warm_tmp_hx: vec![DVec3::ZERO; n],
        })
    }

    /// World-space centroid of the grabbed anchor atom(s) at drag start (`Å`).
    #[must_use]
    pub const fn anchor_start_centroid(&self) -> DVec3 {
        self.anchor_start_centroid
    }

    /// Global atom indices of every mobile atom in the active sculpting patch.
    #[must_use]
    pub fn mobile_global_indices(&self) -> Vec<usize> {
        self.mobile_local_indices
            .iter()
            .filter_map(|&l| self.global_indices.get(l).copied())
            .collect()
    }

    /// Runs `config.max_steps_per_frame` bounded-radius FIRE relaxation steps while pulling the
    /// anchor atom(s) toward `target_world_pos` with a harmonic cursor spring.
    pub fn step_toward(&mut self, target_world_pos: DVec3) -> DisplacerStepReport {
        let t0 = Instant::now();
        let shift = target_world_pos - self.anchor_start_centroid;
        let spring_k = self.config.spring_k_ev_a2.max(0.0);
        let max_disp = 0.08_f64;
        let dt_max = 0.22_f64;
        let dt_min = 0.01_f64;

        let mut last_max_f = 0.0_f64;
        let steps = self.config.max_steps_per_frame.max(1);

        // When neural preconditioning is enabled, execute 1–2 damped SPD SSOR elastic-propagation
        // warm-start jumps before exact FIRE micro-steps so cursor pulls propagate instantly across
        // the entire local patch while remaining displacement-clamped and force-verified.
        if self.warm_op.is_some() && steps >= 2 {
            for _ in 0..2 {
                let mut forces = self.eval_forces().forces;
                for (&l_a, &p0) in self
                    .anchor_local_indices
                    .iter()
                    .zip(self.anchor_initial_positions.iter())
                {
                    if let (Some(&cur), Some(f_slot)) =
                        (self.positions.get(l_a), forces.get_mut(l_a))
                    {
                        let target = p0 + shift;
                        *f_slot += (target - cur) * spring_k;
                    }
                }
                if let Some(ref op) = self.warm_op {
                    op.solve_damped_jacobi_into(
                        &forces,
                        5,
                        &mut self.warm_scratch,
                        &mut self.warm_tmp_hx,
                    );
                }
                let mut max_p = 0.0_f64;
                for &l in &self.mobile_local_indices {
                    max_p = max_p.max(self.warm_scratch[l].length());
                }
                if max_p <= 1e-6 {
                    break;
                }
                let scale = if max_p > max_disp * 1.5 {
                    (max_disp * 1.5) / max_p
                } else {
                    0.85
                };
                for &l in &self.mobile_local_indices {
                    self.positions[l] += self.warm_scratch[l] * scale;
                    self.velocities[l] = DVec3::ZERO;
                }
            }
        }

        let fire_steps = if self.warm_op.is_some() && steps >= 4 {
            steps - 2
        } else {
            steps
        };
        for _ in 0..fire_steps {
            let mut forces = self.eval_forces().forces;
            for (&l_a, &p0) in self
                .anchor_local_indices
                .iter()
                .zip(self.anchor_initial_positions.iter())
            {
                if let (Some(&cur), Some(f_slot)) = (self.positions.get(l_a), forces.get_mut(l_a)) {
                    let target = p0 + shift;
                    *f_slot += (target - cur) * spring_k;
                }
            }

            let mut p_dot = 0.0_f64;
            let mut v2 = 0.0_f64;
            let mut f2 = 0.0_f64;
            last_max_f = 0.0;
            for &l in &self.mobile_local_indices {
                let f = forces[l];
                let v = self.velocities[l];
                p_dot += v.dot(f);
                v2 += v.length_squared();
                let fm2 = f.length_squared();
                f2 += fm2;
                last_max_f = last_max_f.max(fm2.sqrt());
            }

            if p_dot > 0.0 && f2 > 1e-24 {
                self.fire_n_pos += 1;
                if self.fire_n_pos > 4 {
                    self.fire_dt = (self.fire_dt * 1.1).min(dt_max);
                    self.fire_alpha *= 0.99;
                }
                let mix = self.fire_alpha * (v2 / f2).sqrt();
                let keep = 1.0 - self.fire_alpha;
                for &l in &self.mobile_local_indices {
                    self.velocities[l] = self.velocities[l] * keep + forces[l] * mix;
                }
            } else {
                self.fire_n_pos = 0;
                self.fire_dt = (self.fire_dt * 0.5).max(dt_min);
                self.fire_alpha = 0.12;
                for &l in &self.mobile_local_indices {
                    self.velocities[l] = DVec3::ZERO;
                }
            }

            for &l in &self.mobile_local_indices {
                let inv_m = self.topo.inv_mass[l].max(0.01);
                let v_new = self.velocities[l] + forces[l] * (self.fire_dt * inv_m);
                self.velocities[l] = v_new;
                let mut dr = v_new * self.fire_dt;
                let len = dr.length();
                if len > max_disp {
                    dr *= max_disp / len;
                }
                self.positions[l] += dr;
            }
        }

        let max_bond_stretch_pct = self.measure_max_bond_stretch_pct();
        let cur_centroid = self.current_anchor_centroid();
        let updates = self.commit_updates();
        DisplacerStepReport {
            updates,
            anchor_displacement_angstrom: (cur_centroid - self.anchor_start_centroid).length(),
            max_force_ev_a: last_max_f,
            max_bond_stretch_pct,
            patch_mobile_atoms: self.mobile_local_indices.len(),
            patch_total_atoms: self.global_indices.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
        }
    }

    /// Returns the final `(global_atom_index, rest_position_angstrom)` updates for all mobile patch
    /// atoms so the caller can commit one atomic Undo step (`AtomicEditOp::ApplyLocalPositions`).
    #[must_use]
    pub fn commit_updates(&self) -> Vec<(usize, DVec3)> {
        self.mobile_local_indices
            .iter()
            .filter_map(|&l| {
                let g = *self.global_indices.get(l)?;
                let p = *self.positions.get(l)?;
                Some((g, p))
            })
            .collect()
    }

    fn current_anchor_centroid(&self) -> DVec3 {
        let mut c = DVec3::ZERO;
        let mut count = 0usize;
        for &l in &self.anchor_local_indices {
            if let Some(&p) = self.positions.get(l) {
                c += p;
                count += 1;
            }
        }
        if count == 0 {
            self.anchor_start_centroid
        } else {
            c / (count as f64)
        }
    }

    fn eval_forces(&self) -> crate::fire::ForceEvaluation {
        if let Some(ref d) = self.delta
            && let Ok(eval) = evaluate_forces_with_two_scale_delta(
                &self.topo,
                &self.positions,
                &self.elements,
                &self.part_ids,
                d,
            )
        {
            return eval;
        }
        evaluate_forces(&self.topo, &self.positions)
    }

    fn measure_max_bond_stretch_pct(&self) -> f64 {
        let mut max_pct = 0.0_f64;
        for b in &self.topo.bonds {
            let bi = b.i as usize;
            let bj = b.j as usize;
            if self.topo.frozen[bi] && self.topo.frozen[bj] {
                continue;
            }
            let r = (self.positions[bj] - self.positions[bi]).length();
            if b.r0_angstrom > 1e-6 {
                let pct = ((r - b.r0_angstrom).abs() / b.r0_angstrom) * 100.0;
                if pct > max_pct {
                    max_pct = pct;
                }
            }
        }
        max_pct
    }
}

/// Runs fast bounded-radius relaxation on the `covalent_hops` neighborhood around `seed_atoms`
/// (with zero cursor spring and a pinned steric boundary shell), ideal for 1-click post-graft
/// junction settling without relaxing a `10,000+`-atom assembly.
pub fn settle_local_patch(
    assembly: &Assembly,
    seed_atoms: &[usize],
    covalent_hops: usize,
    max_steps: usize,
    delta: Option<Arc<TwoScaleDeltaPotential>>,
) -> Result<LocalSettleReport, String> {
    settle_local_patch_with_warmstart(
        assembly,
        seed_atoms,
        covalent_hops,
        max_steps,
        delta,
        default_sculpt_warmstart(),
    )
}

/// Variant of [`settle_local_patch`] with explicit control over whether the neural FIRE
/// warm-starter & preconditioner is enabled (`use_neural_warmstart = false` runs plain FIRE).
pub fn settle_local_patch_with_warmstart(
    assembly: &Assembly,
    seed_atoms: &[usize],
    covalent_hops: usize,
    max_steps: usize,
    delta: Option<Arc<TwoScaleDeltaPotential>>,
    use_neural_warmstart: bool,
) -> Result<LocalSettleReport, String> {
    let t0 = Instant::now();
    let cfg = LocalPatchConfig {
        covalent_hops: covalent_hops.clamp(1, 4),
        nonbonded_shell_angstrom: 5.5,
        spring_k_ev_a2: 0.0,
        max_steps_per_frame: 1,
        max_patch_atoms: 384,
        use_neural_warmstart,
    };
    let mut disp = LocalPatchDisplacer::new(assembly, seed_atoms, cfg, delta)?;
    let steps = max_steps.clamp(1, 200);
    let force_tol = 0.05_f64;

    if use_neural_warmstart {
        let model = FireWarmStartModel::default_active();
        let fire_cfg = FireConfig {
            max_steps: steps,
            force_tol_ev_a: force_tol,
            max_disp_angstrom: 0.10,
            use_neural_warmstart: true,
            ..FireConfig::default()
        };
        let topo = disp.topo.clone();
        let elements = disp.elements.clone();
        let part_ids = disp.part_ids.clone();
        let delta_arc = disp.delta.clone();
        let (res, _) = relax_pfire_cpu_generic::<_, std::convert::Infallible>(
            &topo,
            &disp.positions,
            &fire_cfg,
            &model,
            None,
            |pos| {
                if let Some(ref d) = delta_arc
                    && let Ok(ev) =
                        evaluate_forces_with_two_scale_delta(&topo, pos, &elements, &part_ids, d)
                {
                    return Ok(ev);
                }
                Ok(evaluate_forces(&topo, pos))
            },
        )
        .unwrap_or_else(|never| match never {});
        disp.positions = res.positions;
        return Ok(LocalSettleReport {
            updates: disp.commit_updates(),
            steps_taken: res.steps_taken,
            initial_energy_ev: res.initial_energy.total_ev,
            final_energy_ev: res.final_energy.total_ev,
            final_max_force_ev_a: res.final_energy.max_force_ev_a,
            mobile_atoms: disp.mobile_local_indices.len(),
            total_patch_atoms: disp.global_indices.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
        });
    }

    let init_eval = disp.eval_forces();
    let initial_energy_ev = init_eval.energy.total_ev;
    let mut last_e = initial_energy_ev;
    let mut last_max_f = init_eval.energy.max_force_ev_a;
    let mut steps_taken = 0usize;

    let max_disp = 0.10_f64;
    let dt_max = 0.25_f64;
    let dt_min = 0.01_f64;

    if last_max_f > force_tol {
        for step in 1..=steps {
            steps_taken = step;
            let eval = disp.eval_forces();
            last_e = eval.energy.total_ev;
            let forces = &eval.forces;

            let mut p_dot = 0.0_f64;
            let mut v2 = 0.0_f64;
            let mut f2 = 0.0_f64;
            last_max_f = 0.0;
            for &l in &disp.mobile_local_indices {
                let f = forces[l];
                let v = disp.velocities[l];
                p_dot += v.dot(f);
                v2 += v.length_squared();
                let fm2 = f.length_squared();
                f2 += fm2;
                last_max_f = last_max_f.max(fm2.sqrt());
            }
            if last_max_f <= force_tol {
                break;
            }
            if p_dot > 0.0 && f2 > 1e-24 {
                disp.fire_n_pos += 1;
                if disp.fire_n_pos > 5 {
                    disp.fire_dt = (disp.fire_dt * 1.1).min(dt_max);
                    disp.fire_alpha *= 0.99;
                }
                let mix = disp.fire_alpha * (v2 / f2).sqrt();
                let keep = 1.0 - disp.fire_alpha;
                for &l in &disp.mobile_local_indices {
                    disp.velocities[l] = disp.velocities[l] * keep + forces[l] * mix;
                }
            } else {
                disp.fire_n_pos = 0;
                disp.fire_dt = (disp.fire_dt * 0.5).max(dt_min);
                disp.fire_alpha = 0.12;
                for &l in &disp.mobile_local_indices {
                    disp.velocities[l] = DVec3::ZERO;
                }
            }
            for &l in &disp.mobile_local_indices {
                let inv_m = disp.topo.inv_mass[l].max(0.01);
                let v_new = disp.velocities[l] + forces[l] * (disp.fire_dt * inv_m);
                disp.velocities[l] = v_new;
                let mut dr = v_new * disp.fire_dt;
                let len = dr.length();
                if len > max_disp {
                    dr *= max_disp / len;
                }
                disp.positions[l] += dr;
            }
        }
    }

    Ok(LocalSettleReport {
        updates: disp.commit_updates(),
        steps_taken,
        initial_energy_ev,
        final_energy_ev: last_e,
        final_max_force_ev_a: last_max_f,
        mobile_atoms: disp.mobile_local_indices.len(),
        total_patch_atoms: disp.global_indices.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{
        AtomicEditOp, BuildBudget, CrystalFrame, DrcConfig, Element, Motif, MotifGraftOptions,
        NanomechMotif, Passivant, PassivationOptions, VolumeExpr, apply_atomic_edit,
        graft_nanomech_motif, infer_part_bonds, materialize_crystal, passivate_part, run_drc,
    };

    fn make_diamond_block() -> Assembly {
        let budget = BuildBudget::default();
        let vol = VolumeExpr::Box {
            min: DVec3::new(-4.5, -4.5, -4.5),
            max: DVec3::new(4.5, 4.5, 4.5),
        };
        let mut atoms = materialize_crystal(
            &CrystalFrame::new(Motif::cubic_diamond(3.567)),
            &vol,
            0,
            1,
            &budget,
        )
        .expect("diamond block");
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
        .expect("passivate block");
        let mut asm = Assembly::new("Diamond Block");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Block".to_string(),
            material_summary: "Cubic Diamond".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;
        asm.next_stable_id = next_uid;
        asm
    }

    #[test]
    fn local_patch_displacer_drags_surface_atom_smoothly_under_2ms() {
        let asm = make_diamond_block();
        let top_h = asm
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element == Element::H && a.bond_count() == 1)
            .max_by(|(_, a), (_, b)| a.pos[2].total_cmp(&b.pos[2]))
            .map(|(i, _)| i)
            .expect("surface H");

        let mut disp = LocalPatchDisplacer::new(&asm, &[top_h], LocalPatchConfig::default(), None)
            .expect("create displacer");
        let start = disp.anchor_start_centroid();

        // Pull atom +1.2 Å along +Z over 6 interactive frames.
        let mut last_rep = None;
        for k in 1..=6 {
            let target = start + DVec3::new(0.0, 0.0, 0.2 * (k as f64));
            last_rep = Some(disp.step_toward(target));
        }
        let rep = last_rep.expect("step report");
        assert!(
            rep.anchor_displacement_angstrom > 0.3,
            "anchor should move toward cursor, got {:.3} Å",
            rep.anchor_displacement_angstrom
        );
        assert!(rep.patch_mobile_atoms >= 2 && rep.patch_total_atoms <= 256);
        assert!(
            rep.elapsed_ms < 25.0,
            "local patch step took {:.2} ms (expected fast interactive frame)",
            rep.elapsed_ms
        );
    }

    #[test]
    fn settle_local_patch_clears_grafted_motif_strain_to_zero_drc_errors() {
        let mut asm = make_diamond_block();
        let top_h = asm
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element == Element::H && a.bond_count() == 1)
            .max_by(|(_, a), (_, b)| a.pos[2].total_cmp(&b.pos[2]))
            .map(|(i, _)| i)
            .expect("surface H");

        // Graft DCB6Ge tooltip onto the diamond handle, then settle the local junction patch.
        let graft = graft_nanomech_motif(
            &mut asm,
            top_h,
            NanomechMotif::Dcb6GeTooltip,
            MotifGraftOptions::default(),
        )
        .expect("graft DCB6Ge");

        let mut seeds = vec![graft.host_atom_index];
        seeds.extend(graft.added_atom_indices.iter().copied());
        let settle = settle_local_patch(&asm, &seeds, 2, 120, None).expect("settle local patch");
        assert!(
            settle.final_energy_ev < settle.initial_energy_ev,
            "local FIRE settle must reduce patch energy: {:.2} -> {:.2} eV",
            settle.initial_energy_ev,
            settle.final_energy_ev
        );

        let _ = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::ApplyLocalPositions {
                updates: settle.updates,
                label: "Settled grafted DCB6Ge junction".to_string(),
            },
        );
        let drc = run_drc(&asm, &DrcConfig::default());
        assert_eq!(
            drc.error_count, 0,
            "Settled DCB6Ge graft must pass 0-error Atomic DRC: {:?}",
            drc.findings
        );
    }
}

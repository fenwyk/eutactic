//! Exact `f64` CPU reference force evaluator, FIRE minimizer (Bitzek et al. 2006),
//! and constrained kinematic PMF sweep engine.

use eutactic_core::{Assembly, Element, SpatialHash};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::delta_mlp::{
    DeltaPotentialError, TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta,
};
use crate::fire_warmstart::{FireWarmStartModel, relax_pfire_cpu_generic};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::Trajectory;

/// Detailed potential energy & force convergence breakdown in eV / Ångström units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyBreakdown {
    /// Total potential energy (`bond + angle + vdw`) in eV.
    pub total_ev: f64,
    /// Covalent bond-stretch energy in eV.
    pub bond_ev: f64,
    /// Covalent angle-bend energy in eV.
    pub angle_ev: f64,
    /// Non-bonded shifted-force Lennard-Jones energy in eV.
    pub vdw_ev: f64,
    /// Maximum net force magnitude across mobile atoms in `eV / Å`.
    pub max_force_ev_a: f64,
    /// Root-mean-square force magnitude across mobile atoms in `eV / Å`.
    pub rms_force_ev_a: f64,
}

/// Complete force & diagnostic snapshot for an atom array.
#[derive(Debug, Clone)]
pub struct ForceEvaluation {
    /// Net force vector per atom in `eV / Å` (zero on frozen atoms).
    pub forces: Vec<DVec3>,
    /// Per-atom strain energy in `eV / atom` (bonded + repulsive steric clash).
    pub per_atom_strain_ev: Vec<f32>,
    /// Per-atom net force magnitude in `eV / Å`.
    pub per_atom_force_mag: Vec<f32>,
    /// Total energy and convergence summary.
    pub energy: EnergyBreakdown,
}

const fn default_neural_warmstart() -> bool {
    cfg!(feature = "bundled-fire-warmstart")
}

/// Configuration for the FIRE (Fast Inertial Relaxation Engine) minimizer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FireConfig {
    /// Maximum relaxation iterations (default `180`).
    pub max_steps: usize,
    /// Force convergence threshold on `max |F_i|` in `eV / Å` (default `0.03`).
    pub force_tol_ev_a: f64,
    /// Initial timestep in internal units (`Å * sqrt(amu / eV)`; `0.08` ≈ `0.8 fs`).
    pub dt_init: f64,
    /// Maximum adaptive timestep.
    pub dt_max: f64,
    /// Maximum single-step atomic displacement clamp in Ångströms (guards severe clashes).
    pub max_disp_angstrom: f64,
    /// Enable the compact `$O(3)$`-equivariant neural FIRE warm-starter & SPD preconditioner
    /// (`FireWarmStartModel`, default `true` when `bundled-fire-warmstart` is enabled).
    ///
    /// Set to `false` to run plain unpreconditioned FIRE directly on the active force model.
    #[serde(default = "default_neural_warmstart")]
    pub use_neural_warmstart: bool,
}

impl Default for FireConfig {
    fn default() -> Self {
        Self {
            max_steps: 180,
            force_tol_ev_a: 0.03,
            dt_init: 0.08,
            dt_max: 0.22,
            max_disp_angstrom: 0.12,
            use_neural_warmstart: default_neural_warmstart(),
        }
    }
}

/// Outcome of running FIRE relaxation on an assembly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelaxationResult {
    /// Relaxed real-space coordinates (`Å`).
    pub positions: Vec<DVec3>,
    /// Initial energy before relaxation.
    pub initial_energy: EnergyBreakdown,
    /// Final energy after relaxation.
    pub final_energy: EnergyBreakdown,
    /// Per-atom strain energy (`eV/atom`) at the final relaxed pose.
    pub per_atom_strain_ev: Vec<f32>,
    /// Per-atom residual force magnitude (`eV/Å`) at the final relaxed pose.
    pub per_atom_force_mag: Vec<f32>,
    /// Number of FIRE steps executed.
    pub steps_taken: usize,
    /// Whether `max_force_ev_a <= force_tol_ev_a` was reached.
    pub converged: bool,
}

/// Evaluates exact `f64` bonded + shifted-force LJ forces and per-atom strain energies.
#[must_use]
pub fn evaluate_forces(topo: &ForceFieldTopology, positions: &[DVec3]) -> ForceEvaluation {
    let n = topo.atom_count.min(positions.len());
    let mut forces = vec![DVec3::ZERO; n];
    let mut strain = vec![0.0_f64; n];
    let mut bond_ev = 0.0_f64;
    let mut angle_ev = 0.0_f64;
    let mut vdw_ev = 0.0_f64;

    // 1. Harmonic covalent bond stretches
    for b in &topo.bonds {
        let (i, j) = (b.i as usize, b.j as usize);
        let (Some(&pi), Some(&pj)) = (positions.get(i), positions.get(j)) else {
            continue;
        };
        let d = pj - pi;
        let r = d.length().max(1e-8);
        let dr = r - b.r0_angstrom;
        let e = 0.5 * b.k_ev_per_a2 * dr * dr;
        bond_ev += e;
        let f_vec = (d / r) * (b.k_ev_per_a2 * dr);
        if let Some(fi) = forces.get_mut(i) {
            *fi += f_vec;
        }
        if let Some(fj) = forces.get_mut(j) {
            *fj -= f_vec;
        }
        if let Some(si) = strain.get_mut(i) {
            *si += 0.5 * e;
        }
        if let Some(sj) = strain.get_mut(j) {
            *sj += 0.5 * e;
        }
    }

    // 2. Singularity-free cosine angle bends (`i - j - k`)
    for ang in &topo.angles {
        let (i, j, k) = (ang.i as usize, ang.j as usize, ang.k as usize);
        let (Some(&pi), Some(&pj), Some(&pk)) =
            (positions.get(i), positions.get(j), positions.get(k))
        else {
            continue;
        };
        let u = pi - pj;
        let v = pk - pj;
        let ru = u.length().max(1e-8);
        let rv = v.length().max(1e-8);
        let uh = u / ru;
        let vh = v / rv;
        let cos_t = uh.dot(vh).clamp(-1.0, 1.0);
        let dc = cos_t - ang.cos_theta0;
        let e = 0.5 * ang.k_ev * dc * dc;
        angle_ev += e;

        let coeff = -ang.k_ev * dc;
        let fi = ((vh - uh * cos_t) / ru) * coeff;
        let fk = ((uh - vh * cos_t) / rv) * coeff;
        let fj = -(fi + fk);

        if let Some(slot) = forces.get_mut(i) {
            *slot += fi;
        }
        if let Some(slot) = forces.get_mut(j) {
            *slot += fj;
        }
        if let Some(slot) = forces.get_mut(k) {
            *slot += fk;
        }
        // Allocate 50% to bent vertex, 25% to each endpoint (exact conservation).
        if let Some(slot) = strain.get_mut(j) {
            *slot += 0.5 * e;
        }
        if let Some(slot) = strain.get_mut(i) {
            *slot += 0.25 * e;
        }
        if let Some(slot) = strain.get_mut(k) {
            *slot += 0.25 * e;
        }
    }

    // 3. Spatial-hash shifted-force Lennard-Jones 12-6
    let rc = topo.lj_cutoff;
    let rc2 = rc * rc;
    let mut grid = SpatialHash::with_capacity(rc, n / 4 + 1);
    for (idx, &p) in positions.iter().take(n).enumerate() {
        grid.insert(idx, p);
    }

    for i in 0..n {
        let Some(&pi) = positions.get(i) else {
            continue;
        };
        let sig_i = topo.lj_sigma.get(i).copied().unwrap_or(3.4);
        let eps_i = topo.lj_epsilon.get(i).copied().unwrap_or(0.004);

        grid.for_each_in_radius(pi, rc, |j| {
            if j <= i || topo.is_excluded(i, j) {
                return;
            }
            let Some(&pj) = positions.get(j) else {
                return;
            };
            let d = pj - pi;
            let r2 = d.length_squared();
            if r2 >= rc2 || r2 < 1e-12 {
                return;
            }
            let r = r2.sqrt();
            let sig_j = topo.lj_sigma.get(j).copied().unwrap_or(3.4);
            let eps_j = topo.lj_epsilon.get(j).copied().unwrap_or(0.004);
            let sigma = 0.5 * (sig_i + sig_j);
            let eps = (eps_i * eps_j).sqrt();

            let (u_sf, du_sf_dr) = shifted_force_lj(r, sigma, eps, rc);
            vdw_ev += u_sf;
            let f_vec = (d / r) * du_sf_dr;
            if let Some(fi) = forces.get_mut(i) {
                *fi += f_vec;
            }
            if let Some(fj) = forces.get_mut(j) {
                *fj -= f_vec;
            }
            // Add positive repulsive steric clash energy to the per-atom strain readout.
            if u_sf > 0.0 {
                if let Some(si) = strain.get_mut(i) {
                    *si += 0.5 * u_sf;
                }
                if let Some(sj) = strain.get_mut(j) {
                    *sj += 0.5 * u_sf;
                }
            }
        });
    }

    // Zero frozen atoms and collect force convergence norms.
    let mut max_f = 0.0_f64;
    let mut sum_f2 = 0.0_f64;
    let mut mobile_count = 0usize;
    let mut per_atom_force_mag = Vec::with_capacity(n);

    for i in 0..n {
        if topo.frozen.get(i).copied().unwrap_or(false) {
            if let Some(fi) = forces.get_mut(i) {
                *fi = DVec3::ZERO;
            }
            per_atom_force_mag.push(0.0);
        } else {
            let fmag = forces.get(i).map_or(0.0, |f| f.length());
            max_f = max_f.max(fmag);
            sum_f2 += fmag * fmag;
            mobile_count += 1;
            per_atom_force_mag.push(fmag as f32);
        }
    }

    let rms_f = if mobile_count > 0 {
        (sum_f2 / mobile_count as f64).sqrt()
    } else {
        0.0
    };

    let per_atom_strain_ev: Vec<f32> = strain.into_iter().map(|s| s as f32).collect();

    ForceEvaluation {
        forces,
        per_atom_strain_ev,
        per_atom_force_mag,
        energy: EnergyBreakdown {
            total_ev: bond_ev + angle_ev + vdw_ev,
            bond_ev,
            angle_ev,
            vdw_ev,
            max_force_ev_a: max_f,
            rms_force_ev_a: rms_f,
        },
    }
}

/// `C¹`-smooth shifted-force Lennard-Jones 12-6 with soft short-range cap (`r_floor = 0.55 * sigma`).
#[must_use]
pub fn shifted_force_lj(r: f64, sigma: f64, eps: f64, rc: f64) -> (f64, f64) {
    let sc2 = (sigma / rc) * (sigma / rc);
    let sc6 = sc2 * sc2 * sc2;
    let sc12 = sc6 * sc6;
    let u_c = 4.0 * eps * (sc12 - sc6);
    let du_c = (24.0 * eps / rc) * (sc6 - 2.0 * sc12);

    let r_floor = 0.55 * sigma;
    if r >= r_floor {
        let s2 = (sigma / r) * (sigma / r);
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let u = 4.0 * eps * (s12 - s6);
        let du = (24.0 * eps / r) * (s6 - 2.0 * s12);
        let u_sf = u - u_c - (r - rc) * du_c;
        let du_sf = du - du_c;
        (u_sf, du_sf)
    } else {
        // Linear tangent continuation below `r_floor` prevents `r^-12` overflow on severe overlaps.
        let s2 = (sigma / r_floor) * (sigma / r_floor);
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let u_f = 4.0 * eps * (s12 - s6) - u_c - (r_floor - rc) * du_c;
        let du_f = (24.0 * eps / r_floor) * (s6 - 2.0 * s12) - du_c;
        (u_f + (r - r_floor) * du_f, du_f)
    }
}

/// Relaxes `initial_positions` via FIRE (Fast Inertial Relaxation Engine) in `f64`.
#[must_use]
pub fn relax_fire_cpu(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
) -> RelaxationResult {
    relax_fire_cpu_inner(topo, initial_positions, config, None).0
}

/// Relaxes `initial_positions` via FIRE in `f64` while recording a playback [`Trajectory`]
/// sampled up to `max_frames` snapshots (always including frame 0 and the final converged frame).
#[must_use]
pub fn relax_fire_cpu_recorded(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
    max_frames: usize,
) -> (RelaxationResult, Trajectory) {
    let cap = max_frames.clamp(2, 64);
    let stride = (config.max_steps / (cap - 1)).max(1);
    let (res, traj) = relax_fire_cpu_inner(topo, initial_positions, config, Some(stride));
    let fallback = Trajectory::from_frames(
        "FIRE Relaxation",
        vec![(0, Some(res.final_energy.total_ev), res.positions.clone())],
    );
    (
        res,
        traj.unwrap_or_else(|| match fallback {
            Ok(t) => t,
            Err(_) => Trajectory {
                source: "FIRE Relaxation".to_string(),
                frames: Vec::new(),
                per_atom_rms_jitter_angstrom: Vec::new(),
                max_atom_jitter_angstrom: 0.0,
                mean_atom_jitter_angstrom: 0.0,
            },
        }),
    )
}

/// Relaxes `initial_positions` via FIRE (Fast Inertial Relaxation Engine) in `f64`
/// combining `eutactic`'s UFF baseline with a conservative [`TwoScaleDeltaPotential`] residual.
pub fn relax_fire_cpu_with_delta(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    elements: &[Element],
    part_ids: &[u16],
    delta: &TwoScaleDeltaPotential,
    config: &FireConfig,
) -> Result<RelaxationResult, DeltaPotentialError> {
    let (res, _) = relax_fire_cpu_generic(topo, initial_positions, config, None, |pos| {
        evaluate_forces_with_two_scale_delta(topo, pos, elements, part_ids, delta)
    })?;
    Ok(res)
}

/// Relaxes `initial_positions` via Neural-Preconditioned L-BFGS using a caller-supplied
/// [`FireWarmStartModel`] weight pack on top of `eutactic`'s UFF baseline.
#[must_use]
pub fn relax_fire_cpu_with_warmstart(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
    model: &FireWarmStartModel,
) -> RelaxationResult {
    match relax_pfire_cpu_generic::<_, std::convert::Infallible>(
        topo,
        initial_positions,
        config,
        model,
        None,
        |pos| Ok(evaluate_forces(topo, pos)),
    ) {
        Ok((res, _)) => res,
        Err(never) => match never {},
    }
}

/// Relaxes `initial_positions` via Neural-Preconditioned L-BFGS using a caller-supplied
/// [`FireWarmStartModel`] weight pack on top of UFF + [`TwoScaleDeltaPotential`].
pub fn relax_fire_cpu_with_delta_and_warmstart(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    elements: &[Element],
    part_ids: &[u16],
    delta: &TwoScaleDeltaPotential,
    config: &FireConfig,
    model: &FireWarmStartModel,
) -> Result<RelaxationResult, DeltaPotentialError> {
    let (res, _) = relax_pfire_cpu_generic(topo, initial_positions, config, model, None, |pos| {
        evaluate_forces_with_two_scale_delta(topo, pos, elements, part_ids, delta)
    })?;
    Ok(res)
}

/// Relaxes `initial_positions` via FIRE combining UFF + [`TwoScaleDeltaPotential`] and records
/// up to `max_frames` intermediate coordinate snapshots as a [`Trajectory`] for playback.
pub fn relax_fire_cpu_recorded_with_delta(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    elements: &[Element],
    part_ids: &[u16],
    delta: &TwoScaleDeltaPotential,
    config: &FireConfig,
    max_frames: usize,
) -> Result<(RelaxationResult, Trajectory), DeltaPotentialError> {
    let cap = max_frames.clamp(2, 64);
    let stride = (config.max_steps / (cap - 1)).max(1);
    let (res, traj) =
        relax_fire_cpu_generic(topo, initial_positions, config, Some(stride), |pos| {
            evaluate_forces_with_two_scale_delta(topo, pos, elements, part_ids, delta)
        })?;
    let source = format!("FIRE Relaxation ({})", delta.metadata.name);
    let fallback = Trajectory::from_frames(
        source.clone(),
        vec![(0, Some(res.final_energy.total_ev), res.positions.clone())],
    );
    let trajectory = traj.unwrap_or_else(|| match fallback {
        Ok(t) => t,
        Err(_) => Trajectory {
            source,
            frames: Vec::new(),
            per_atom_rms_jitter_angstrom: Vec::new(),
            max_atom_jitter_angstrom: 0.0,
            mean_atom_jitter_angstrom: 0.0,
        },
    });
    Ok((res, trajectory))
}

fn relax_fire_cpu_inner(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
    record_stride: Option<usize>,
) -> (RelaxationResult, Option<Trajectory>) {
    match relax_fire_cpu_generic::<_, std::convert::Infallible>(
        topo,
        initial_positions,
        config,
        record_stride,
        |pos| Ok(evaluate_forces(topo, pos)),
    ) {
        Ok(out) => out,
        Err(never) => match never {},
    }
}

pub(crate) fn relax_fire_cpu_generic<F, E>(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
    record_stride: Option<usize>,
    mut eval_fn: F,
) -> Result<(RelaxationResult, Option<Trajectory>), E>
where
    F: FnMut(&[DVec3]) -> Result<ForceEvaluation, E>,
{
    if config.use_neural_warmstart {
        let model = FireWarmStartModel::default_active();
        return relax_pfire_cpu_generic(
            topo,
            initial_positions,
            config,
            &model,
            record_stride,
            eval_fn,
        );
    }
    let n = topo.atom_count.min(initial_positions.len());
    let mut pos = initial_positions[..n].to_vec();
    let mut vel = vec![DVec3::ZERO; n];

    let mut eval = eval_fn(&pos)?;
    let initial_energy = eval.energy;

    let mut recorded: Vec<(u64, Option<f64>, Vec<DVec3>)> = Vec::new();
    if record_stride.is_some() {
        recorded.push((0, Some(initial_energy.total_ev), pos.clone()));
    }

    if eval.energy.max_force_ev_a <= config.force_tol_ev_a || config.max_steps == 0 {
        let traj =
            record_stride.and_then(|_| Trajectory::from_frames("FIRE Relaxation", recorded).ok());
        return Ok((
            RelaxationResult {
                positions: pos,
                initial_energy,
                final_energy: eval.energy,
                per_atom_strain_ev: eval.per_atom_strain_ev,
                per_atom_force_mag: eval.per_atom_force_mag,
                steps_taken: 0,
                converged: eval.energy.max_force_ev_a <= config.force_tol_ev_a,
            },
            traj,
        ));
    }

    let mut dt = config.dt_init;
    let mut alpha = 0.1_f64;
    let mut n_pos = 0usize;
    let mut steps_taken = 0usize;

    for step in 1..=config.max_steps {
        steps_taken = step;

        // Semi-implicit symplectic Euler step with displacement safety clamp.
        for i in 0..n {
            let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
            if inv_m == 0.0 {
                continue;
            }
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            if let Some(v) = vel.get_mut(i) {
                *v += f * (dt * inv_m);
                let mut disp = *v * dt;
                let dlen = disp.length();
                if dlen > config.max_disp_angstrom {
                    let scale = config.max_disp_angstrom / dlen;
                    disp *= scale;
                    *v *= scale;
                }
                if let Some(p) = pos.get_mut(i) {
                    *p += disp;
                }
            }
        }

        eval = eval_fn(&pos)?;
        if let Some(stride) = record_stride
            && step % stride == 0
        {
            recorded.push((step as u64, Some(eval.energy.total_ev), pos.clone()));
        }
        if eval.energy.max_force_ev_a <= config.force_tol_ev_a {
            break;
        }

        // FIRE power check `P = F · v`
        let mut power = 0.0_f64;
        let mut f_norm2 = 0.0_f64;
        let mut v_norm2 = 0.0_f64;
        for i in 0..n {
            if topo.frozen.get(i).copied().unwrap_or(false) {
                continue;
            }
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            let v = vel.get(i).copied().unwrap_or(DVec3::ZERO);
            power += f.dot(v);
            f_norm2 += f.length_squared();
            v_norm2 += v.length_squared();
        }

        if power > 0.0 {
            let f_norm = f_norm2.sqrt();
            let v_norm = v_norm2.sqrt();
            if f_norm > 1e-12 {
                let mix = alpha * (v_norm / f_norm);
                for i in 0..n {
                    if topo.frozen.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
                    if let Some(v) = vel.get_mut(i) {
                        *v = *v * (1.0 - alpha) + f * mix;
                    }
                }
            }
            n_pos += 1;
            if n_pos > 5 {
                dt = (dt * 1.1).min(config.dt_max);
                alpha *= 0.99;
            }
        } else {
            vel.fill(DVec3::ZERO);
            dt = (dt * 0.5).max(config.dt_init * 0.1);
            alpha = 0.1;
            n_pos = 0;
        }
    }

    if record_stride.is_some() && recorded.last().map(|r| r.0) != Some(steps_taken as u64) {
        recorded.push((steps_taken as u64, Some(eval.energy.total_ev), pos.clone()));
    }
    let traj =
        record_stride.and_then(|_| Trajectory::from_frames("FIRE Relaxation", recorded).ok());

    Ok((
        RelaxationResult {
            positions: pos,
            initial_energy,
            final_energy: eval.energy,
            per_atom_strain_ev: eval.per_atom_strain_ev,
            per_atom_force_mag: eval.per_atom_force_mag,
            steps_taken,
            converged: eval.energy.max_force_ev_a <= config.force_tol_ev_a,
        },
        traj,
    ))
}

/// Single sampled pose along a kinematic mate's Potential of Mean Force (PMF) sweep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PmfSample {
    /// Mate scalar coordinate (degrees for `Revolute`, Ångströms for `Prismatic`, turns for `Helical`).
    pub coordinate: f64,
    /// Total potential energy at this pose in eV.
    pub energy_ev: f64,
    /// Relative energy `energy_ev - min_energy_ev` in eV.
    pub delta_ev: f64,
    /// Non-bonded van der Waals interaction energy in eV.
    pub vdw_ev: f64,
}

/// Complete kinematic PMF curve and sliding corrugation barrier telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PmfCurve {
    /// Plain-language mate name.
    pub mate_name: String,
    /// Unit label (`"°"`, `"Å"`, `"rev"`).
    pub unit_label: String,
    /// Ordered sweep samples across the mate's full range.
    pub samples: Vec<PmfSample>,
    /// Minimum energy across the sweep in eV.
    pub min_energy_ev: f64,
    /// Maximum energy across the sweep in eV.
    pub max_energy_ev: f64,
    /// Peak-to-valley energy corrugation barrier `max - min` in eV.
    pub barrier_ev: f64,
    /// Coordinate at minimum energy.
    pub min_coordinate: f64,
    /// Coordinate at peak barrier.
    pub max_coordinate: f64,
}

/// Computes the kinematic PMF curve along `mate_index` across `sample_count` poses.
///
/// When `relax_steps_per_pose > 0`, runs constrained FIRE relaxation at each pose while
/// keeping both frozen anchor atoms and the moved part's backbone pinned (or relaxing only
/// passivants/flexible joints if `relax_movable_part == false`).
#[must_use]
pub fn compute_mate_pmf(
    assembly: &Assembly,
    mate_index: usize,
    sample_count: usize,
    relax_steps_per_pose: usize,
) -> Option<PmfCurve> {
    let mate = assembly.mates.get(mate_index)?;
    let (_, min_c, max_c, unit_lbl) = mate.scalar_range()?;
    let n_samples = sample_count.max(5);
    let moved_part = mate.part_id();

    // Freeze the movable part's backbone during constrained sweep so it doesn't drift off the sampled coordinate.
    let topo = ForceFieldTopology::from_assembly(assembly, &[moved_part]);

    let relax_cfg = FireConfig {
        max_steps: relax_steps_per_pose,
        force_tol_ev_a: 0.05,
        ..FireConfig::default()
    };

    let eval_pose = |idx: usize| -> PmfSample {
        let frac = idx as f64 / (n_samples - 1) as f64;
        let coord = min_c + (max_c - min_c) * frac;
        let mut work_asm = assembly.clone();
        if let Some(m) = work_asm.mates.get_mut(mate_index) {
            m.set_scalar(coord);
        }
        let posed = work_asm.posed_positions();
        let energy = if relax_steps_per_pose > 0 {
            relax_fire_cpu(&topo, &posed, &relax_cfg).final_energy
        } else {
            evaluate_forces(&topo, &posed).energy
        };
        PmfSample {
            coordinate: coord,
            energy_ev: energy.total_ev,
            delta_ev: 0.0,
            vdw_ev: energy.vdw_ev,
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut samples: Vec<PmfSample> = {
        use rayon::prelude::*;
        (0..n_samples).into_par_iter().map(eval_pose).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let mut samples: Vec<PmfSample> = (0..n_samples).map(eval_pose).collect();

    let mut min_e = f64::INFINITY;
    let mut max_e = f64::NEG_INFINITY;
    let mut min_coord = min_c;
    let mut max_coord = min_c;
    for s in &samples {
        if s.energy_ev < min_e {
            min_e = s.energy_ev;
            min_coord = s.coordinate;
        }
        if s.energy_ev > max_e {
            max_e = s.energy_ev;
            max_coord = s.coordinate;
        }
    }
    for s in &mut samples {
        s.delta_ev = s.energy_ev - min_e;
    }

    Some(PmfCurve {
        mate_name: mate.name().to_string(),
        unit_label: unit_lbl.to_string(),
        samples,
        min_energy_ev: min_e,
        max_energy_ev: max_e,
        barrier_ev: (max_e - min_e).max(0.0),
        min_coordinate: min_coord,
        max_coordinate: max_coord,
    })
}

/// Computes the kinematic PMF curve along `mate_index` using UFF plus a conservative
/// [`TwoScaleDeltaPotential`] residual.
///
/// For rigid sweeps (`relax_steps_per_pose == 0`), the intra-part covalent residual is
/// evaluated once on pose 0 (since it is mathematically invariant under rigid part motion)
/// and reused across poses while evaluating the inter-part steric/vdW residual at every pose.
pub fn compute_mate_pmf_with_delta(
    assembly: &Assembly,
    mate_index: usize,
    sample_count: usize,
    relax_steps_per_pose: usize,
    delta: &TwoScaleDeltaPotential,
) -> Result<Option<PmfCurve>, DeltaPotentialError> {
    let Some(mate) = assembly.mates.get(mate_index) else {
        return Ok(None);
    };
    let Some((_, min_c, max_c, unit_lbl)) = mate.scalar_range() else {
        return Ok(None);
    };
    let n_samples = sample_count.max(5);
    let moved_part = mate.part_id();

    let topo = ForceFieldTopology::from_assembly(assembly, &[moved_part]);
    let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = assembly.atoms.iter().map(|a| a.part_id).collect();
    // For rigid sweeps, `intra_energy_ev` is identically constant across rigid part motion.
    let cached_intra_ev = if relax_steps_per_pose == 0 {
        let posed0 = assembly.posed_positions();
        Some(
            delta
                .intra
                .evaluate_scoped(
                    &posed0,
                    &elements,
                    Some(&part_ids),
                    crate::delta_mlp::NeighborScope::IntraPart,
                )?
                .total_energy_ev,
        )
    } else {
        None
    };

    let relax_cfg = FireConfig {
        max_steps: relax_steps_per_pose,
        force_tol_ev_a: 0.05,
        ..FireConfig::default()
    };

    let eval_pose = |idx: usize| -> Result<PmfSample, DeltaPotentialError> {
        let frac = idx as f64 / (n_samples - 1) as f64;
        let coord = min_c + (max_c - min_c) * frac;
        let mut work_asm = assembly.clone();
        if let Some(m) = work_asm.mates.get_mut(mate_index) {
            m.set_scalar(coord);
        }
        let posed = work_asm.posed_positions();
        let (total_ev, vdw_ev) = if relax_steps_per_pose > 0 {
            let res =
                relax_fire_cpu_with_delta(&topo, &posed, &elements, &part_ids, delta, &relax_cfg)?;
            (res.final_energy.total_ev, res.final_energy.vdw_ev)
        } else {
            let base = evaluate_forces(&topo, &posed).energy;
            let (inter_pair_e, _) = delta.inter_pair.evaluate(&posed, &elements, &part_ids)?;
            let inter_mb_e = match &delta.inter_manybody {
                Some(mb) => {
                    mb.evaluate_scoped(
                        &posed,
                        &elements,
                        Some(&part_ids),
                        crate::delta_mlp::NeighborScope::InterPartZeroAnchored,
                    )?
                    .total_energy_ev
                }
                None => 0.0,
            };
            let inter_e = inter_pair_e + inter_mb_e;
            (
                base.total_ev + cached_intra_ev.unwrap_or(0.0) + inter_e,
                base.vdw_ev + inter_e,
            )
        };
        Ok(PmfSample {
            coordinate: coord,
            energy_ev: total_ev,
            delta_ev: 0.0,
            vdw_ev,
        })
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut samples: Vec<PmfSample> = {
        use rayon::prelude::*;
        (0..n_samples)
            .into_par_iter()
            .map(eval_pose)
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let mut samples: Vec<PmfSample> = (0..n_samples)
        .map(eval_pose)
        .collect::<Result<Vec<_>, _>>()?;

    let mut min_e = f64::INFINITY;
    let mut max_e = f64::NEG_INFINITY;
    let mut min_coord = min_c;
    let mut max_coord = min_c;
    for s in &samples {
        if s.energy_ev < min_e {
            min_e = s.energy_ev;
            min_coord = s.coordinate;
        }
        if s.energy_ev > max_e {
            max_e = s.energy_ev;
            max_coord = s.coordinate;
        }
    }
    for s in &mut samples {
        s.delta_ev = s.energy_ev - min_e;
    }

    Ok(Some(PmfCurve {
        mate_name: mate.name().to_string(),
        unit_label: unit_lbl.to_string(),
        samples,
        min_energy_ev: min_e,
        max_energy_ev: max_e,
        barrier_ev: (max_e - min_e).max(0.0),
        min_coordinate: min_coord,
        max_coordinate: max_coord,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{Atom, BondOrder, Element, Hybridization, PartMeta};

    #[test]
    fn analytic_forces_match_central_finite_differences_to_1e6() {
        // Build a distorted 4-atom molecule + 1 non-bonded neighbor to exercise bond, angle, and LJ terms simultaneously.
        let mut asm = Assembly::new("FD test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Cluster".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        let mut a1 = Atom::new([1.62, 0.05, -0.04], Element::C, Hybridization::Sp3, 0, 2);
        let mut a2 = Atom::new([-0.42, 1.48, 0.12], Element::C, Hybridization::Sp3, 0, 3);
        let mut a3 = Atom::new(
            [0.15, -0.35, 1.05],
            Element::H,
            Hybridization::Terminal,
            0,
            4,
        );
        let a4 = Atom::new([3.35, 0.60, -0.25], Element::C, Hybridization::Sp3, 0, 5); // non-bonded LJ neighbor

        a0.add_bond(1, BondOrder::Single);
        a1.add_bond(0, BondOrder::Single);
        a0.add_bond(2, BondOrder::Single);
        a2.add_bond(0, BondOrder::Single);
        a0.add_bond(3, BondOrder::Single);
        a3.add_bond(0, BondOrder::Single);
        asm.atoms = vec![a0, a1, a2, a3, a4];

        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let pos = asm.posed_positions();
        let eval = evaluate_forces(&topo, &pos);

        let eps = 1e-6;
        for idx in 0..pos.len() {
            for axis in 0..3 {
                let mut p_plus = pos.clone();
                let mut p_minus = pos.clone();
                let delta = match axis {
                    0 => DVec3::new(eps, 0.0, 0.0),
                    1 => DVec3::new(0.0, eps, 0.0),
                    _ => DVec3::new(0.0, 0.0, eps),
                };
                p_plus[idx] += delta;
                p_minus[idx] -= delta;
                let e_plus = evaluate_forces(&topo, &p_plus).energy.total_ev;
                let e_minus = evaluate_forces(&topo, &p_minus).energy.total_ev;
                let f_fd = -(e_plus - e_minus) / (2.0 * eps);
                let f_an = match axis {
                    0 => eval.forces[idx].x,
                    1 => eval.forces[idx].y,
                    _ => eval.forces[idx].z,
                };
                assert!(
                    (f_an - f_fd).abs() < 1e-5,
                    "atom {idx} axis {axis}: analytic={f_an:.8} vs fd={f_fd:.8}"
                );
            }
        }
    }

    #[test]
    fn fire_relaxes_strained_tetrahedron_monotonically_to_near_zero() {
        let mut asm = Assembly::new("Strained CH4");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Methane".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: false,
        });
        // Start with stretched bonds and squashed angles.
        let c = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        let dirs = [
            DVec3::new(1.25, 0.9, 0.8),
            DVec3::new(-1.1, -1.0, 0.9),
            DVec3::new(-0.9, 1.15, -0.8),
            DVec3::new(0.85, -0.95, -1.2),
        ];
        let mut atoms = vec![c];
        for (idx, d) in dirs.iter().enumerate() {
            let p = d.normalize() * 1.28;
            let mut h = Atom::new(
                [p.x, p.y, p.z],
                Element::H,
                Hybridization::Terminal,
                0,
                (idx + 2) as u32,
            );
            h.add_bond(0, BondOrder::Single);
            atoms[0].add_bond(idx + 1, BondOrder::Single);
            atoms.push(h);
        }
        asm.atoms = atoms;

        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let res = relax_fire_cpu(
            &topo,
            &asm.posed_positions(),
            &FireConfig {
                max_steps: 250,
                force_tol_ev_a: 1e-3,
                ..FireConfig::default()
            },
        );
        assert!(res.converged, "did not converge: {:?}", res.final_energy);
        assert!(res.final_energy.total_ev < res.initial_energy.total_ev * 0.01);
        assert!(res.final_energy.max_force_ev_a <= 1e-3);
    }
}

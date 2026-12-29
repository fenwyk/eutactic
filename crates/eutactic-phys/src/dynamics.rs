//! Real-time 300 K BAOAB Langevin & NVE velocity-Verlet molecular dynamics (`f64` CPU & generic
//! force-oracle driver) supporting both UFF baseline and [`TwoScaleDeltaPotential`].
//!
//! All internal units are consistent across `eutactic-phys`:
//! - Length: Ångström (`Å = 10⁻¹⁰ m`)
//! - Energy: electron-volt (`eV = 1.602176634×10⁻¹⁹ J`)
//! - Mass: atomic mass unit (`amu / Da = 1.66053906660×10⁻²⁷ kg`)
//! - Time: femtosecond (`fs = 10⁻¹⁵ s`)
//! - Velocity: `Å / fs` (`1 Å/fs = 10⁵ m/s`)

use eutactic_core::{Assembly, Element, KinematicMate};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::delta_mlp::{
    DeltaPotentialError, TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta,
};
use crate::fire::{ForceEvaluation, evaluate_forces};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::{Trajectory, TrajectoryFrame};

/// Exact acceleration conversion: `(eV / Å) / amu` → `Å / fs²`.
pub const ACCEL_CONV_A_FS2: f64 = 0.009_648_533_212_331_002;

/// Exact kinetic energy conversion: `amu · (Å / fs)²` → `eV` (`= 1 / ACCEL_CONV_A_FS2`).
pub const KE_CONV_EV: f64 = 103.642_696_562_621_74;

/// Exact 2019 SI Boltzmann constant in `eV / K`.
pub const BOLTZMANN_EV_PER_K: f64 = 8.617_333_262_145_179e-5;

/// Actuator law applied to a selected part (or inner hub region) during full-atomistic MD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MdDriveKind {
    /// Rigidly rotates target atoms about `(axis_origin_a, axis_dir)` up to constant angular speed
    /// (`rad / ps`), optionally ramping smoothly from rest via a `C²` raised-cosine profile over
    /// `ramp_ps` picoseconds to eliminate supersonic impact shockwaves on meshing teeth.
    KinematicRotate {
        /// Rotation axis origin in Ångströms.
        axis_origin_a: [f64; 3],
        /// Rotation axis direction vector (normalized internally).
        axis_dir: [f64; 3],
        /// Target angular velocity in `rad / ps` (`2π / 30 ps ≈ 0.2094 rad/ps` = `12°/ps`).
        angular_velocity_rad_ps: f64,
        /// Optional smooth `C²` acceleration ramp time in picoseconds (`0.0` = instant step).
        #[serde(default)]
        ramp_ps: f64,
    },
    /// Applies a pure zero-net-force external torque (`eV` = `eV/rad`, `1 eV ≈ 0.1602 nN·nm`)
    /// about `(axis_origin_a, axis_dir)` distributed mass-proportionally across mobile target atoms.
    ApplyTorque {
        /// Torque axis origin in Ångströms.
        axis_origin_a: [f64; 3],
        /// Torque axis direction vector (normalized internally).
        axis_dir: [f64; 3],
        /// Applied torque in `eV` (`eV/rad`).
        torque_ev: f64,
    },
    /// Rigidly translates target atoms at constant linear velocity (`Å / ps`).
    KinematicTranslate {
        /// Constant velocity vector in `Å / ps` (`1 Å/ps = 100 m/s`).
        velocity_a_ps: [f64; 3],
    },
}

/// Active mechanical actuator targeting one assembly part (or radial hub subset) during MD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdDrive {
    /// Plain-language actuator label.
    pub name: String,
    /// Target [`eutactic_core::Atom::part_id`].
    pub part_id: u16,
    /// Optional radial cutoff (`Å`) perpendicular to the drive axis selecting only an inner drive
    /// hub (leaving outer teeth/rim fully elastic). `None` targets all atoms in `part_id`.
    #[serde(default)]
    pub max_radius_from_axis_a: Option<f64>,
    /// Actuator law.
    pub kind: MdDriveKind,
}

/// Computes an inner radial drive-hub cutoff (`Å` perpendicular to `axis_dir`) for `part_id` so
/// full-atomistic driven MD can rotate an inner core or inner bearing ring while leaving the outer
/// rim, teeth, or sliding raceway free to deform elastically under real interatomic forces.
///
/// Works uniformly on solid rotors (`r_min ≈ 0`) and hollow bearing rings (`r_min > 0`) via
/// `r_cut = r_min + radial_fraction * (r_max - r_min)`. Returns `None` when the part is too thin
/// radially (`r_max - r_min < 2.0 Å`, e.g. a single-wall CNT) or when the cutoff would select
/// fewer than 8 atoms or more than 70% of the part.
#[must_use]
pub fn compute_elastic_drive_hub_radius_a(
    assembly: &Assembly,
    part_id: u16,
    axis_origin: DVec3,
    axis_dir: DVec3,
    radial_fraction: f64,
) -> Option<f64> {
    let u = axis_dir.normalize_or(DVec3::Z);
    let posed = assembly.posed_positions();
    let mut r_min = f64::INFINITY;
    let mut r_max = f64::NEG_INFINITY;
    let mut total = 0usize;
    for (atom, &p) in assembly.atoms.iter().zip(posed.iter()) {
        if atom.part_id != part_id {
            continue;
        }
        let rel = p - axis_origin;
        let r_perp = (rel - u * rel.dot(u)).length();
        r_min = r_min.min(r_perp);
        r_max = r_max.max(r_perp);
        total += 1;
    }
    if total < 16 || !r_min.is_finite() || !r_max.is_finite() || (r_max - r_min) < 2.0 {
        return None;
    }
    let frac = radial_fraction.clamp(0.15, 0.70);
    let r_cut = r_min + frac * (r_max - r_min);
    let mut selected = 0usize;
    for (atom, &p) in assembly.atoms.iter().zip(posed.iter()) {
        if atom.part_id != part_id {
            continue;
        }
        let rel = p - axis_origin;
        let r_perp = (rel - u * rel.dot(u)).length();
        if r_perp <= r_cut {
            selected += 1;
        }
    }
    (selected >= 8 && selected * 10 <= total * 7).then_some(r_cut)
}

/// Builds full-atomistic [`MdDrive`] actuators from primary (non-follower) authored mates.
///
/// Any mate listed as `follower_mate_idx` in [`Assembly::mate_couplings`] is intentionally left
/// unactuated so meshing followers rotate solely from interatomic contact forces.
#[must_use]
pub fn md_drives_from_assembly_mates(
    assembly: &Assembly,
    angular_velocity_rad_ps: f64,
    linear_velocity_a_ps: f64,
) -> Vec<MdDrive> {
    md_drives_from_assembly_mates_with_options(
        assembly,
        angular_velocity_rad_ps,
        linear_velocity_a_ps,
        None,
    )
}

/// Builds full-atomistic [`MdDrive`] actuators from primary (non-follower) authored mates,
/// optionally restricting rotary drives to an inner elastic hub (`elastic_hub_fraction`, e.g.
/// `Some(0.35)`) so the remaining bearing raceway or gear teeth respond elastically to forces.
#[must_use]
pub fn md_drives_from_assembly_mates_with_options(
    assembly: &Assembly,
    angular_velocity_rad_ps: f64,
    linear_velocity_a_ps: f64,
    elastic_hub_fraction: Option<f64>,
) -> Vec<MdDrive> {
    let follower_indices: Vec<usize> = assembly
        .mate_couplings
        .iter()
        .map(|c| c.follower_mate_idx)
        .collect();
    let mut drives = Vec::new();
    for (idx, mate) in assembly.mates.iter().enumerate() {
        if follower_indices.contains(&idx) {
            continue;
        }
        match mate {
            KinematicMate::Revolute {
                name,
                part_id,
                axis_origin,
                axis_dir,
                ..
            } => {
                let u = axis_dir.normalize_or(DVec3::Z);
                let hub_r = elastic_hub_fraction.and_then(|frac| {
                    compute_elastic_drive_hub_radius_a(assembly, *part_id, *axis_origin, u, frac)
                });
                drives.push(MdDrive {
                    name: name.clone(),
                    part_id: *part_id,
                    max_radius_from_axis_a: hub_r,
                    kind: MdDriveKind::KinematicRotate {
                        axis_origin_a: axis_origin.to_array(),
                        axis_dir: u.to_array(),
                        angular_velocity_rad_ps,
                        ramp_ps: 1.2,
                    },
                });
            }
            KinematicMate::Prismatic {
                name,
                part_id,
                axis_dir,
                ..
            } => {
                let v = axis_dir.normalize_or(DVec3::Z) * linear_velocity_a_ps;
                drives.push(MdDrive {
                    name: name.clone(),
                    part_id: *part_id,
                    max_radius_from_axis_a: None,
                    kind: MdDriveKind::KinematicTranslate {
                        velocity_a_ps: v.to_array(),
                    },
                });
            }
            KinematicMate::Helical {
                name,
                part_id,
                axis_origin,
                axis_dir,
                ..
            } => {
                let u = axis_dir.normalize_or(DVec3::Z);
                let hub_r = elastic_hub_fraction.and_then(|frac| {
                    compute_elastic_drive_hub_radius_a(assembly, *part_id, *axis_origin, u, frac)
                });
                drives.push(MdDrive {
                    name: name.clone(),
                    part_id: *part_id,
                    max_radius_from_axis_a: hub_r,
                    kind: MdDriveKind::KinematicRotate {
                        axis_origin_a: axis_origin.to_array(),
                        axis_dir: u.to_array(),
                        angular_velocity_rad_ps,
                        ramp_ps: 1.2,
                    },
                });
            }
            KinematicMate::Fixed { .. } => {}
        }
    }
    drives
}

/// Measures the exact unwrapped cumulative rotation angle (degrees) of `part_id` about
/// `(axis_origin_a, axis_dir)` across a sequence of trajectory frames.
#[must_use]
pub fn measure_part_rotation_deg(
    frames: &[TrajectoryFrame],
    part_ids: &[u16],
    part_id: u16,
    axis_origin_a: [f64; 3],
    axis_dir: [f64; 3],
) -> f64 {
    if frames.len() < 2 {
        return 0.0;
    }
    let origin = DVec3::from_array(axis_origin_a);
    let u = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
    let indices: Vec<usize> = part_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &pid)| (pid == part_id).then_some(i))
        .collect();
    if indices.is_empty() {
        return 0.0;
    }

    let mut total_rad = 0.0_f64;
    for pair in frames.windows(2) {
        let prev = &pair[0].positions;
        let curr = &pair[1].positions;
        let mut sin_sum = 0.0_f64;
        let mut cos_sum = 0.0_f64;
        for &idx in &indices {
            let (Some(&p0), Some(&p1)) = (prev.get(idx), curr.get(idx)) else {
                continue;
            };
            let r0 = p0 - origin;
            let r1 = p1 - origin;
            let r0_perp = r0 - u * r0.dot(u);
            let r1_perp = r1 - u * r1.dot(u);
            if r0_perp.length_squared() < 1e-8 || r1_perp.length_squared() < 1e-8 {
                continue;
            }
            sin_sum += u.dot(r0_perp.cross(r1_perp));
            cos_sum += r0_perp.dot(r1_perp);
        }
        if sin_sum.abs() > 0.0 || cos_sum.abs() > 0.0 {
            total_rad += sin_sum.atan2(cos_sum);
        }
    }
    total_rad.to_degrees()
}

/// Measures the maximum geometric center-of-mass drift (Ångströms) of `part_id` relative to
/// frame `0` across `frames` (useful for verifying radial & axial bearing retention).
#[must_use]
pub fn measure_part_com_drift_a(frames: &[TrajectoryFrame], part_ids: &[u16], part_id: u16) -> f64 {
    if frames.len() < 2 {
        return 0.0;
    }
    let indices: Vec<usize> = part_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &pid)| (pid == part_id).then_some(i))
        .collect();
    if indices.is_empty() {
        return 0.0;
    }
    let com_of = |pos: &[DVec3]| -> DVec3 {
        let mut sum = DVec3::ZERO;
        let mut count = 0usize;
        for &idx in &indices {
            if let Some(&p) = pos.get(idx) {
                sum += p;
                count += 1;
            }
        }
        if count == 0 {
            DVec3::ZERO
        } else {
            sum / (count as f64)
        }
    };
    let c0 = com_of(&frames[0].positions);
    frames
        .iter()
        .skip(1)
        .map(|f| (com_of(&f.positions) - c0).length())
        .fold(0.0_f64, f64::max)
}

/// Measures the exact positive driver rotation angle (`°`) required for the primary coupled
/// revolute gear mate in `assembly` to reach physical van der Waals flank contact
/// (`contact_dist_a`, typically `2.60–2.75 Å`) against its coupled follower gear.
///
/// Returns `Some((driver_mate_idx, contact_lead_deg))` when `assembly` has at least one coupled
/// revolute mate pair that physically meshes, or `None` otherwise.
#[must_use]
pub fn compute_coupled_mate_contact_lead_deg(
    assembly: &Assembly,
    contact_dist_a: f64,
) -> Option<(usize, f64)> {
    let coupling = assembly.mate_couplings.first()?;
    let drv_mate = assembly.mates.get(coupling.driver_mate_idx)?;
    let fol_mate = assembly.mates.get(coupling.follower_mate_idx)?;
    let (
        KinematicMate::Revolute {
            part_id: drv_pid,
            axis_origin: drv_orig,
            axis_dir: drv_dir,
            angle_deg: cur_drv_deg,
            ..
        },
        KinematicMate::Revolute {
            part_id: fol_pid,
            axis_origin: fol_orig,
            axis_dir: fol_dir,
            ..
        },
    ) = (drv_mate, fol_mate)
    else {
        return None;
    };
    let (delta_neg, delta_pos, _min0, min_any) = crate::multibody::scan_rotational_mesh_contact(
        assembly,
        crate::multibody::RevoluteAxisRef {
            part_id: *drv_pid,
            origin: *drv_orig,
            axis: drv_dir.normalize_or(DVec3::Z),
        },
        crate::multibody::RevoluteAxisRef {
            part_id: *fol_pid,
            origin: *fol_orig,
            axis: fol_dir.normalize_or(DVec3::Z),
        },
        coupling.ratio,
        contact_dist_a,
        1,
    )?;
    if min_any > 3.50 {
        return None;
    }
    // Positive driver rotation corresponds to negative `delta = q_driven - ratio * q_driver`
    // when `ratio > 0`, and positive `delta` when `ratio < 0`.
    let lead_rad = if coupling.ratio >= 0.0 {
        (-delta_neg) / coupling.ratio.abs().max(1e-6)
    } else {
        delta_pos / coupling.ratio.abs().max(1e-6)
    };
    let remaining_deg = (lead_rad.to_degrees() - *cur_drv_deg).max(0.0);
    Some((coupling.driver_mate_idx, remaining_deg))
}

/// Measures the exact minimum Euclidean distance (`Å`) between atoms of `part_a` and `part_b`
/// in a single trajectory frame (fast spatial-hashed scan for live `Trajectory` contact badges).
#[must_use]
pub fn measure_frame_min_inter_part_gap_a(
    positions: &[DVec3],
    part_ids: &[u16],
    part_a: u16,
    part_b: u16,
) -> Option<f64> {
    let mut a_pts: Vec<DVec3> = Vec::new();
    let mut b_pts: Vec<DVec3> = Vec::new();
    for (&p, &pid) in positions.iter().zip(part_ids.iter()) {
        if pid == part_a {
            a_pts.push(p);
        } else if pid == part_b {
            b_pts.push(p);
        }
    }
    if a_pts.is_empty() || b_pts.is_empty() {
        return None;
    }
    let mut grid = eutactic_core::SpatialHash::new(4.5);
    for (idx, &p) in b_pts.iter().enumerate() {
        grid.insert(idx, p);
    }
    let mut best_d2 = f64::INFINITY;
    for &pa in &a_pts {
        let r = best_d2.sqrt().min(8.0);
        grid.for_each_in_radius(pa, r, |j| {
            let d2 = pa.distance_squared(b_pts[j]);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        });
    }
    if best_d2.is_finite() {
        Some(best_d2.sqrt())
    } else {
        for &pa in &a_pts {
            for &pb in &b_pts {
                let d2 = pa.distance_squared(pb);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        best_d2.is_finite().then(|| best_d2.sqrt())
    }
}

/// Configuration for BAOAB Langevin or NVE velocity-Verlet molecular dynamics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LangevinConfig {
    /// Target bath temperature in Kelvin (default `300.0`).
    pub temp_k: f64,
    /// Integration timestep `Δt` in femtoseconds (default `0.5 fs`, safe for C–H vibrations).
    pub dt_fs: f64,
    /// Langevin damping time `τ_damp = 1 / γ` in femtoseconds (`<= 0.0` runs pure NVE velocity-Verlet; default `100.0 fs`).
    pub damp_fs: f64,
    /// Total MD steps to integrate (default `400` = `0.2 ps`).
    pub steps: usize,
    /// Maximum coordinate frames recorded into the output [`Trajectory`] (default `40`).
    pub max_frames: usize,
    /// Deterministic PRNG seed for reproducible thermal trajectories.
    pub seed: u64,
    /// Optional per-atom thermostat mask (`true` = apply Langevin bath, `false` = pure NVE).
    /// When `None`, every mobile atom couples to the Langevin bath.
    #[serde(default)]
    pub thermostat_mask: Option<Vec<bool>>,
    /// Optional active mechanical drives (kinematic shaft rotation, pure torque, or linear stroke)
    /// applied to selected parts during full-atomistic MD.
    #[serde(default)]
    pub drives: Vec<MdDrive>,
}

impl Default for LangevinConfig {
    fn default() -> Self {
        Self {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: 100.0,
            steps: 400,
            max_frames: 40,
            seed: 0xE07A_C71C_0300_0001,
            thermostat_mask: None,
            drives: Vec::new(),
        }
    }
}

/// Thermodynamic telemetry recorded at a sampled MD step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MdStepSample {
    /// Integration step index (`0..=steps`).
    pub step: usize,
    /// Elapsed simulation time in femtoseconds.
    pub time_fs: f64,
    /// Potential energy in eV.
    pub potential_ev: f64,
    /// Kinetic energy in eV.
    pub kinetic_ev: f64,
    /// Total mechanical energy (`potential + kinetic`) in eV.
    pub total_ev: f64,
    /// Instantaneous equipartition temperature in Kelvin.
    pub temperature_k: f64,
}

/// Complete output of a BAOAB Langevin or NVE molecular dynamics run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LangevinResult {
    /// Final atomic coordinates in Ångströms.
    pub positions: Vec<DVec3>,
    /// Final atomic velocities in `Å / fs`.
    pub velocities_a_fs: Vec<DVec3>,
    /// Sampled thermodynamic trace.
    pub samples: Vec<MdStepSample>,
    /// Playback-ready [`Trajectory`] with per-atom RMS thermal jitter computed across frames.
    pub trajectory: Trajectory,
    /// Time-averaged kinetic temperature over the second half of the run (Kelvin).
    pub mean_temperature_k: f64,
    /// Time-averaged potential energy over the second half of the run (eV).
    pub mean_potential_ev: f64,
    /// Time-averaged kinetic energy over the second half of the run (eV).
    pub mean_kinetic_ev: f64,
    /// Fractional total-energy drift `|E_end - E_0| / max(|E_0|, 1.0) * 100` (percent, meaningful for NVE).
    pub energy_drift_pct: f64,
    /// Maximum per-atom RMS thermal jitter across recorded frames (Ångströms).
    pub max_atom_jitter_angstrom: f64,
    /// Mean per-atom RMS thermal jitter across recorded frames (Ångströms).
    pub mean_atom_jitter_angstrom: f64,
    /// Number of integration steps executed.
    pub steps_taken: usize,
}

/// Deterministic xorshift64* + Box-Muller Gaussian PRNG (zero external dependencies, `wasm32`-safe).
struct MdRng {
    state: u64,
    spare: Option<f64>,
}

impl MdRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            spare: None,
        }
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        // Strictly in `(0, 1)` for safe `ln`.
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u1 = self.next_u01().max(1e-30);
        let u2 = self.next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }

    #[inline]
    fn next_normal_vec3(&mut self) -> DVec3 {
        DVec3::new(self.next_normal(), self.next_normal(), self.next_normal())
    }
}

/// Computes `(kinetic_energy_ev, temperature_k)` for all mobile atoms in `topo`.
#[must_use]
pub fn kinetic_energy_and_temp(topo: &ForceFieldTopology, velocities_a_fs: &[DVec3]) -> (f64, f64) {
    let n = topo.atom_count.min(velocities_a_fs.len());
    let mut ke_ev = 0.0_f64;
    let mut mobile = 0usize;
    for i in 0..n {
        let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
        if inv_m <= 0.0 || topo.frozen.get(i).copied().unwrap_or(false) {
            continue;
        }
        let m = 1.0 / inv_m;
        let v2 = velocities_a_fs
            .get(i)
            .copied()
            .map_or(0.0, DVec3::length_squared);
        ke_ev += 0.5 * m * v2 * KE_CONV_EV;
        mobile += 1;
    }
    let dof = (3 * mobile).max(1) as f64;
    let temp_k = (2.0 * ke_ev) / (dof * BOLTZMANN_EV_PER_K);
    (ke_ev, temp_k)
}

/// Samples exact Maxwell-Boltzmann thermal velocities (`Å / fs`) at `temp_k` for mobile atoms.
#[must_use]
pub fn sample_maxwell_boltzmann_velocities(
    topo: &ForceFieldTopology,
    temp_k: f64,
    seed: u64,
) -> Vec<DVec3> {
    let n = topo.atom_count;
    let mut rng = MdRng::new(seed);
    let mut vel = vec![DVec3::ZERO; n];
    if temp_k <= 0.0 {
        return vel;
    }
    let kbt_accel = BOLTZMANN_EV_PER_K * temp_k * ACCEL_CONV_A_FS2;
    let mut has_frozen = false;
    let mut sum_mv = DVec3::ZERO;
    let mut sum_m = 0.0_f64;

    for (i, slot) in vel.iter_mut().enumerate() {
        let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
        let frozen = topo.frozen.get(i).copied().unwrap_or(false);
        if inv_m <= 0.0 || frozen {
            has_frozen = true;
            continue;
        }
        let sigma = (kbt_accel * inv_m).sqrt();
        let v = rng.next_normal_vec3() * sigma;
        *slot = v;
        let m = 1.0 / inv_m;
        sum_mv += v * m;
        sum_m += m;
    }

    // Remove net center-of-mass drift only when the entire system is unconstrained.
    if !has_frozen && sum_m > 0.0 {
        let v_com = sum_mv / sum_m;
        for (i, slot) in vel.iter_mut().enumerate() {
            if topo.inv_mass.get(i).copied().unwrap_or(0.0) > 0.0 {
                *slot -= v_com;
            }
        }
    }

    vel
}

/// Runs BAOAB Langevin (or NVE when `cfg.damp_fs <= 0.0`) molecular dynamics in `f64` using UFF.
#[must_use]
pub fn run_langevin_md_cpu(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    initial_velocities: Option<&[DVec3]>,
    cfg: &LangevinConfig,
) -> LangevinResult {
    match run_langevin_md_generic::<_, std::convert::Infallible>(
        topo,
        initial_positions,
        initial_velocities,
        cfg,
        "BAOAB Langevin MD (UFF)",
        |pos| Ok(evaluate_forces(topo, pos)),
    ) {
        Ok(res) => res,
        Err(never) => match never {},
    }
}

/// Runs BAOAB Langevin (or NVE) molecular dynamics combining UFF with [`TwoScaleDeltaPotential`].
pub fn run_langevin_md_cpu_with_delta(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    initial_velocities: Option<&[DVec3]>,
    elements: &[Element],
    part_ids: &[u16],
    delta: &TwoScaleDeltaPotential,
    cfg: &LangevinConfig,
) -> Result<LangevinResult, DeltaPotentialError> {
    let source = format!("BAOAB Langevin MD ({})", delta.metadata.name);
    run_langevin_md_generic(
        topo,
        initial_positions,
        initial_velocities,
        cfg,
        &source,
        |pos| evaluate_forces_with_two_scale_delta(topo, pos, elements, part_ids, delta),
    )
}

/// Generic BAOAB Langevin / NVE integrator driven by any conservative force oracle `eval_fn`.
///
/// Works identically with CPU `f64` UFF, CPU `f64` UFF + Two-Scale Δ-NN, or GPU-resident
/// `GpuFireSolver` force callbacks.
pub fn run_langevin_md_generic<F, E>(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    initial_velocities: Option<&[DVec3]>,
    cfg: &LangevinConfig,
    source_label: &str,
    mut eval_fn: F,
) -> Result<LangevinResult, E>
where
    F: FnMut(&[DVec3]) -> Result<ForceEvaluation, E>,
{
    let mut stepper = BaoabMdStepper::new(topo, initial_positions, initial_velocities, cfg);
    let mut eval = eval_fn(stepper.positions())?;
    stepper.record_initial(&mut eval);

    for step in 1..=cfg.steps {
        stepper.step_pre_force(step, &eval);
        eval = eval_fn(stepper.positions())?;
        stepper.step_post_force(step, &mut eval);
    }

    Ok(stepper.finish(source_label))
}

/// Async BAOAB Langevin / NVE integrator driven by an async force oracle (powers non-blocking
/// WebGPU `GpuFireSolver` readbacks on `wasm32` and async native runtimes).
pub async fn run_langevin_md_generic_async<F, Fut, E>(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    initial_velocities: Option<&[DVec3]>,
    cfg: &LangevinConfig,
    source_label: &str,
    mut eval_fn: F,
) -> Result<LangevinResult, E>
where
    F: FnMut(&[DVec3]) -> Fut,
    Fut: std::future::Future<Output = Result<ForceEvaluation, E>>,
{
    let mut stepper = BaoabMdStepper::new(topo, initial_positions, initial_velocities, cfg);
    let mut eval = eval_fn(stepper.positions()).await?;
    stepper.record_initial(&mut eval);

    for step in 1..=cfg.steps {
        stepper.step_pre_force(step, &eval);
        eval = eval_fn(stepper.positions()).await?;
        stepper.step_post_force(step, &mut eval);
    }

    Ok(stepper.finish(source_label))
}

struct BaoabMdStepper<'a> {
    topo: &'a ForceFieldTopology,
    cfg: &'a LangevinConfig,
    n: usize,
    init_pos: Vec<DVec3>,
    pos: Vec<DVec3>,
    vel: Vec<DVec3>,
    kinematic_mask: Vec<bool>,
    drive_atoms: Vec<Vec<usize>>,
    dt: f64,
    half_dt: f64,
    use_thermostat: bool,
    c1: f64,
    c2: f64,
    kbt_accel: f64,
    rng: MdRng,
    frame_stride: usize,
    sample_stride: usize,
    frames: Vec<(u64, Option<f64>, Vec<DVec3>)>,
    samples: Vec<MdStepSample>,
}

impl<'a> BaoabMdStepper<'a> {
    fn new(
        topo: &'a ForceFieldTopology,
        initial_positions: &[DVec3],
        initial_velocities: Option<&[DVec3]>,
        cfg: &'a LangevinConfig,
    ) -> Self {
        let n = topo.atom_count.min(initial_positions.len());
        let init_pos = initial_positions[..n].to_vec();
        let pos = init_pos.clone();

        let mut kinematic_mask = vec![false; n];
        let mut drive_atoms: Vec<Vec<usize>> = Vec::with_capacity(cfg.drives.len());
        for drive in &cfg.drives {
            let mut selected = Vec::new();
            let is_kinematic = matches!(
                drive.kind,
                MdDriveKind::KinematicRotate { .. } | MdDriveKind::KinematicTranslate { .. }
            );
            for i in 0..n {
                if topo.part_ids.get(i).copied() != Some(drive.part_id) {
                    continue;
                }
                if !is_kinematic
                    && (topo.frozen.get(i).copied().unwrap_or(false)
                        || topo.inv_mass.get(i).copied().unwrap_or(0.0) <= 0.0)
                {
                    continue;
                }
                if let Some(max_r) = drive.max_radius_from_axis_a {
                    let (origin, u) = match drive.kind {
                        MdDriveKind::KinematicRotate {
                            axis_origin_a,
                            axis_dir,
                            ..
                        }
                        | MdDriveKind::ApplyTorque {
                            axis_origin_a,
                            axis_dir,
                            ..
                        } => (
                            DVec3::from_array(axis_origin_a),
                            DVec3::from_array(axis_dir).normalize_or(DVec3::Z),
                        ),
                        MdDriveKind::KinematicTranslate { velocity_a_ps } => (
                            DVec3::ZERO,
                            DVec3::from_array(velocity_a_ps).normalize_or(DVec3::Z),
                        ),
                    };
                    let r = init_pos[i] - origin;
                    let r_perp = (r - u * r.dot(u)).length();
                    if r_perp > max_r {
                        continue;
                    }
                }
                if is_kinematic {
                    kinematic_mask[i] = true;
                }
                selected.push(i);
            }
            drive_atoms.push(selected);
        }

        let mut vel = match initial_velocities {
            Some(v) if v.len() >= n => v[..n].to_vec(),
            _ => sample_maxwell_boltzmann_velocities(topo, cfg.temp_k, cfg.seed),
        };
        for (i, v) in vel.iter_mut().enumerate().take(n) {
            let free = !kinematic_mask.get(i).copied().unwrap_or(false)
                && !topo.frozen.get(i).copied().unwrap_or(false)
                && topo.inv_mass.get(i).copied().unwrap_or(0.0) > 0.0;
            if !free {
                *v = DVec3::ZERO;
            }
        }

        let dt = cfg.dt_fs.clamp(0.05, 2.0);
        let half_dt = 0.5 * dt;
        let use_thermostat = cfg.damp_fs > 0.0 && cfg.temp_k >= 0.0;
        let (c1, c2) = if use_thermostat {
            let c1 = (-dt / cfg.damp_fs).exp();
            let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
            (c1, c2)
        } else {
            (1.0, 0.0)
        };
        let kbt_accel = BOLTZMANN_EV_PER_K * cfg.temp_k.max(0.0) * ACCEL_CONV_A_FS2;
        let rng = MdRng::new(cfg.seed ^ 0xA5A5_5A5A_1234_5678);

        let cap = cfg.max_frames.clamp(2, 256);
        let frame_stride = (cfg.steps / (cap - 1)).max(1);
        let sample_stride = (cfg.steps / 100).max(1);

        let mut stepper = Self {
            topo,
            cfg,
            n,
            init_pos,
            pos,
            vel,
            kinematic_mask,
            drive_atoms,
            dt,
            half_dt,
            use_thermostat,
            c1,
            c2,
            kbt_accel,
            rng,
            frame_stride,
            sample_stride,
            frames: Vec::with_capacity(cap + 1),
            samples: Vec::with_capacity(102),
        };
        stepper.apply_kinematic_drives(0.0);
        stepper
    }

    fn positions(&self) -> &[DVec3] {
        &self.pos
    }

    fn is_free_mobile(&self, i: usize) -> bool {
        !self.kinematic_mask.get(i).copied().unwrap_or(false)
            && !self.topo.frozen.get(i).copied().unwrap_or(false)
            && self.topo.inv_mass.get(i).copied().unwrap_or(0.0) > 0.0
    }

    fn ke_and_temp_free(&self) -> (f64, f64) {
        let mut ke_ev = 0.0_f64;
        let mut mobile = 0usize;
        for (i, &inv_m) in self.topo.inv_mass.iter().enumerate().take(self.n) {
            if !self.is_free_mobile(i) {
                continue;
            }
            let m = 1.0 / inv_m;
            let v2 = self.vel.get(i).copied().map_or(0.0, DVec3::length_squared);
            ke_ev += 0.5 * m * v2 * KE_CONV_EV;
            mobile += 1;
        }
        let dof = (3 * mobile).max(1) as f64;
        let temp_k = (2.0 * ke_ev) / (dof * BOLTZMANN_EV_PER_K);
        (ke_ev, temp_k)
    }

    fn apply_kinematic_drives(&mut self, time_fs: f64) {
        for (drive, atoms) in self.cfg.drives.iter().zip(self.drive_atoms.iter()) {
            match drive.kind {
                MdDriveKind::KinematicRotate {
                    axis_origin_a,
                    axis_dir,
                    angular_velocity_rad_ps,
                    ramp_ps,
                } => {
                    let origin = DVec3::from_array(axis_origin_a);
                    let u = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
                    let omega_fs = angular_velocity_rad_ps * 1.0e-3;
                    let t_ramp_fs = ramp_ps.max(0.0) * 1.0e3;
                    let (theta, inst_omega_fs) = if t_ramp_fs <= 1e-9 {
                        (omega_fs * time_fs, omega_fs)
                    } else if time_fs <= t_ramp_fs {
                        let phase = std::f64::consts::PI * time_fs / t_ramp_fs;
                        let th = 0.5
                            * omega_fs
                            * (time_fs - (t_ramp_fs / std::f64::consts::PI) * phase.sin());
                        let om = 0.5 * omega_fs * (1.0 - phase.cos());
                        (th, om)
                    } else {
                        let th = 0.5 * omega_fs * t_ramp_fs + omega_fs * (time_fs - t_ramp_fs);
                        (th, omega_fs)
                    };
                    let q = DQuat::from_axis_angle(u, theta);
                    for &idx in atoms {
                        let rel = q * (self.init_pos[idx] - origin);
                        self.pos[idx] = origin + rel;
                        self.vel[idx] = u.cross(rel) * inst_omega_fs;
                    }
                }
                MdDriveKind::KinematicTranslate { velocity_a_ps } => {
                    let v_fs = DVec3::from_array(velocity_a_ps) * 1.0e-3;
                    let disp = v_fs * time_fs;
                    for &idx in atoms {
                        self.pos[idx] = self.init_pos[idx] + disp;
                        self.vel[idx] = v_fs;
                    }
                }
                MdDriveKind::ApplyTorque { .. } => {}
            }
        }
    }

    fn add_torque_forces(&self, forces: &mut [DVec3]) {
        for (drive, atoms) in self.cfg.drives.iter().zip(self.drive_atoms.iter()) {
            let MdDriveKind::ApplyTorque {
                axis_origin_a,
                axis_dir,
                torque_ev,
            } = drive.kind
            else {
                continue;
            };
            if atoms.is_empty() || torque_ev.abs() < 1e-30 {
                continue;
            }
            let origin = DVec3::from_array(axis_origin_a);
            let u = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);

            let mut sum_m = 0.0_f64;
            let mut sum_g = DVec3::ZERO;
            for &idx in atoms {
                let inv_m = self.topo.inv_mass.get(idx).copied().unwrap_or(0.0);
                if inv_m <= 0.0 {
                    continue;
                }
                let m = 1.0 / inv_m;
                let r = self.pos[idx] - origin;
                let r_perp = r - u * r.dot(u);
                sum_m += m;
                sum_g += u.cross(r_perp) * m;
            }
            if sum_m <= 0.0 {
                continue;
            }
            let mean_g = sum_g / sum_m;
            let mut s_torque = 0.0_f64;
            for &idx in atoms {
                let inv_m = self.topo.inv_mass.get(idx).copied().unwrap_or(0.0);
                if inv_m <= 0.0 {
                    continue;
                }
                let m = 1.0 / inv_m;
                let r = self.pos[idx] - origin;
                let r_perp = r - u * r.dot(u);
                let g_tilde = (u.cross(r_perp) - mean_g) * m;
                s_torque += r.cross(g_tilde).dot(u);
            }
            if s_torque.abs() < 1e-20 {
                continue;
            }
            let scale = torque_ev / s_torque;
            for &idx in atoms {
                let inv_m = self.topo.inv_mass.get(idx).copied().unwrap_or(0.0);
                if inv_m <= 0.0 {
                    continue;
                }
                let m = 1.0 / inv_m;
                let r = self.pos[idx] - origin;
                let r_perp = r - u * r.dot(u);
                let g_tilde = (u.cross(r_perp) - mean_g) * m;
                if let Some(slot) = forces.get_mut(idx) {
                    *slot += g_tilde * scale;
                }
            }
        }
    }

    fn record_initial(&mut self, eval: &mut ForceEvaluation) {
        self.add_torque_forces(&mut eval.forces);
        let (ke0, t0) = self.ke_and_temp_free();
        let pe0 = eval.energy.total_ev;
        self.frames.push((0, Some(pe0), self.pos.clone()));
        self.samples.push(MdStepSample {
            step: 0,
            time_fs: 0.0,
            potential_ev: pe0,
            kinetic_ev: ke0,
            total_ev: pe0 + ke0,
            temperature_k: t0,
        });
    }

    fn step_pre_force(&mut self, step: usize, eval: &ForceEvaluation) {
        for i in 0..self.n {
            if !self.is_free_mobile(i) {
                continue;
            }
            let inv_m = self.topo.inv_mass[i];
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            self.vel[i] += f * (self.half_dt * ACCEL_CONV_A_FS2 * inv_m);
        }

        for i in 0..self.n {
            if !self.is_free_mobile(i) {
                continue;
            }
            self.pos[i] += self.vel[i] * self.half_dt;
        }

        if self.use_thermostat {
            for i in 0..self.n {
                if !self.is_free_mobile(i) {
                    continue;
                }
                let inv_m = self.topo.inv_mass[i];
                let couple = self
                    .cfg
                    .thermostat_mask
                    .as_ref()
                    .is_none_or(|mask| mask.get(i).copied().unwrap_or(true));
                if couple {
                    let sigma = (self.kbt_accel * inv_m).sqrt();
                    self.vel[i] =
                        self.vel[i] * self.c1 + self.rng.next_normal_vec3() * (self.c2 * sigma);
                }
            }
        }

        for i in 0..self.n {
            if !self.is_free_mobile(i) {
                continue;
            }
            self.pos[i] += self.vel[i] * self.half_dt;
        }

        let time_fs = (step as f64) * self.dt;
        self.apply_kinematic_drives(time_fs);
    }

    fn step_post_force(&mut self, step: usize, eval: &mut ForceEvaluation) {
        self.add_torque_forces(&mut eval.forces);

        for i in 0..self.n {
            if !self.is_free_mobile(i) {
                continue;
            }
            let inv_m = self.topo.inv_mass[i];
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            self.vel[i] += f * (self.half_dt * ACCEL_CONV_A_FS2 * inv_m);
        }

        let time_fs = (step as f64) * self.dt;
        if step.is_multiple_of(self.sample_stride) || step == self.cfg.steps {
            let (ke, temp_k) = self.ke_and_temp_free();
            let pe = eval.energy.total_ev;
            self.samples.push(MdStepSample {
                step,
                time_fs,
                potential_ev: pe,
                kinetic_ev: ke,
                total_ev: pe + ke,
                temperature_k: temp_k,
            });
        }
        if step.is_multiple_of(self.frame_stride) || step == self.cfg.steps {
            self.frames
                .push((step as u64, Some(eval.energy.total_ev), self.pos.clone()));
        }
    }

    fn finish(self, source_label: &str) -> LangevinResult {
        let trajectory =
            Trajectory::from_frames(source_label, self.frames).unwrap_or_else(|_| Trajectory {
                source: source_label.to_string(),
                frames: Vec::new(),
                per_atom_rms_jitter_angstrom: Vec::new(),
                max_atom_jitter_angstrom: 0.0,
                mean_atom_jitter_angstrom: 0.0,
            });

        let half_idx = self.samples.len() / 2;
        let tail = self.samples.get(half_idx..).unwrap_or(&self.samples);
        let denom = tail.len().max(1) as f64;
        let mean_temperature_k = tail.iter().map(|s| s.temperature_k).sum::<f64>() / denom;
        let mean_potential_ev = tail.iter().map(|s| s.potential_ev).sum::<f64>() / denom;
        let mean_kinetic_ev = tail.iter().map(|s| s.kinetic_ev).sum::<f64>() / denom;

        let e_start = self.samples.first().map_or(0.0, |s| s.total_ev);
        let e_end = self.samples.last().map_or(0.0, |s| s.total_ev);
        let energy_drift_pct = ((e_end - e_start).abs() / e_start.abs().max(1.0)) * 100.0;

        let max_atom_jitter_angstrom = trajectory.max_atom_jitter_angstrom;
        let mean_atom_jitter_angstrom = trajectory.mean_atom_jitter_angstrom;

        LangevinResult {
            positions: self.pos,
            velocities_a_fs: self.vel,
            samples: self.samples,
            trajectory,
            mean_temperature_k,
            mean_potential_ev,
            mean_kinetic_ev,
            energy_drift_pct,
            max_atom_jitter_angstrom,
            mean_atom_jitter_angstrom,
            steps_taken: self.cfg.steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{Assembly, Atom, BondOrder, Hybridization, PartMeta};

    fn make_strained_ch4() -> Assembly {
        let mut asm = Assembly::new("ch4-md");
        asm.parts.push(PartMeta {
            id: 0,
            name: "CH4".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: false,
        });
        let mut c = Atom::new([0.04, -0.02, 0.01], Element::C, Hybridization::Sp3, 0, 1);
        let dirs = [
            DVec3::new(1.0, 1.0, 1.0).normalize() * 1.13,
            DVec3::new(1.0, -1.0, -1.0).normalize() * 1.06,
            DVec3::new(-1.0, 1.0, -1.0).normalize() * 1.11,
            DVec3::new(-1.0, -1.0, 1.0).normalize() * 1.08,
        ];
        asm.atoms.push(c.clone());
        for (k, d) in dirs.iter().enumerate() {
            let mut h = Atom::new(
                [d.x, d.y, d.z],
                Element::H,
                Hybridization::Terminal,
                0,
                (k + 2) as u32,
            );
            let h_idx = asm.atoms.len();
            h.add_bond(0, BondOrder::Single);
            asm.atoms[0].add_bond(h_idx, BondOrder::Single);
            c.add_bond(h_idx, BondOrder::Single);
            asm.atoms.push(h);
        }
        asm
    }

    #[test]
    fn nve_velocity_verlet_conserves_total_energy_on_strained_ch4() {
        let asm = make_strained_ch4();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let pos = asm.posed_positions();
        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.25,
            damp_fs: 0.0, // pure NVE velocity-Verlet
            steps: 400,
            max_frames: 20,
            seed: 42,
            thermostat_mask: None,
            drives: Vec::new(),
        };
        let res = run_langevin_md_cpu(&topo, &pos, None, &cfg);
        assert_eq!(res.steps_taken, 400);
        assert!(
            res.energy_drift_pct < 0.1,
            "NVE total energy drifted too much: {:.4}%",
            res.energy_drift_pct
        );
        assert!(res.trajectory.frames.len() >= 10);
    }

    #[test]
    fn baoab_langevin_300k_samples_thermal_bath_and_supports_delta() {
        let asm = make_strained_ch4();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let pos = asm.posed_positions();
        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: 25.0,
            steps: 1_200,
            max_frames: 32,
            seed: 1337,
            thermostat_mask: None,
            drives: Vec::new(),
        };
        let res = run_langevin_md_cpu(&topo, &pos, None, &cfg);
        assert!(
            res.mean_temperature_k > 150.0 && res.mean_temperature_k < 480.0,
            "300 K Langevin mean temp out of thermal range: {:.1} K",
            res.mean_temperature_k
        );
        assert!(res.max_atom_jitter_angstrom > 0.01);

        #[cfg(feature = "bundled-airebo")]
        {
            let delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1()
                .expect("bundled two-scale delta potential");
            let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
            let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
            let short_cfg = LangevinConfig {
                steps: 60,
                max_frames: 10,
                ..cfg
            };
            let res_delta = run_langevin_md_cpu_with_delta(
                &topo, &pos, None, &elements, &part_ids, &delta, &short_cfg,
            )
            .expect("delta Langevin MD");
            assert_eq!(res_delta.steps_taken, 60);
            assert!(res_delta.mean_temperature_k.is_finite());
        }
    }

    #[test]
    fn kinematic_rotate_and_apply_torque_spin_part_cleanly_with_unwrapped_telemetry() {
        let asm = make_strained_ch4();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let pos = asm.posed_positions();

        // 1. KinematicRotate: 2*pi rad/ps over 0.6 ps = 216 degrees exact unwrapped rotation.
        let cfg_kin = LangevinConfig {
            temp_k: 0.0,
            dt_fs: 0.5,
            damp_fs: 0.0,
            steps: 1_200,
            max_frames: 48,
            seed: 7,
            thermostat_mask: None,
            drives: vec![MdDrive {
                name: "Kinematic spin".to_string(),
                part_id: 0,
                max_radius_from_axis_a: None,
                kind: MdDriveKind::KinematicRotate {
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    angular_velocity_rad_ps: std::f64::consts::TAU,
                    ramp_ps: 0.0,
                },
            }],
        };
        let res_kin = run_langevin_md_cpu(&topo, &pos, None, &cfg_kin);
        let deg_kin = measure_part_rotation_deg(
            &res_kin.trajectory.frames,
            &topo.part_ids,
            0,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        assert!(
            (deg_kin - 216.0).abs() < 0.25,
            "expected ~216° unwrapped kinematic rotation, got {deg_kin:.3}°"
        );

        // 2. ApplyTorque: pure external torque accelerates CH4 rotation with near-zero COM drift.
        let cfg_tq = LangevinConfig {
            temp_k: 0.0,
            dt_fs: 0.25,
            damp_fs: 0.0,
            steps: 800,
            max_frames: 40,
            seed: 9,
            thermostat_mask: None,
            drives: vec![MdDrive {
                name: "Pure torque".to_string(),
                part_id: 0,
                max_radius_from_axis_a: None,
                kind: MdDriveKind::ApplyTorque {
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    torque_ev: 0.15,
                },
            }],
        };
        let res_tq = run_langevin_md_cpu(&topo, &pos, None, &cfg_tq);
        let deg_tq = measure_part_rotation_deg(
            &res_tq.trajectory.frames,
            &topo.part_ids,
            0,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let drift_geom = measure_part_com_drift_a(&res_tq.trajectory.frames, &topo.part_ids, 0);
        // True mass-weighted COM must be conserved to machine precision under a pure zero-net-force torque.
        let mass_com = |pos: &[DVec3]| -> DVec3 {
            let mut sum_mp = DVec3::ZERO;
            let mut sum_m = 0.0_f64;
            for (i, &p) in pos.iter().enumerate() {
                let m = 1.0 / topo.inv_mass[i];
                sum_mp += p * m;
                sum_m += m;
            }
            sum_mp / sum_m
        };
        let mc0 = mass_com(&res_tq.trajectory.frames[0].positions);
        let mc_end = mass_com(
            &res_tq
                .trajectory
                .frames
                .last()
                .expect("last frame")
                .positions,
        );
        let mass_drift = (mc_end - mc0).length();
        assert!(
            deg_tq > 10.0,
            "expected substantial torque-driven rotation, got {deg_tq:.3}°"
        );
        assert!(
            mass_drift < 1e-10,
            "pure torque must conserve mass-weighted COM identically, got drift {mass_drift:.3e} Å (geom={drift_geom:.4} Å)"
        );
    }

    #[test]
    fn elastic_drive_hub_selects_inner_ring_and_leaves_outer_raceway_mobile() {
        let mut asm = Assembly::new("Hollow Bearing Ring");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Inner Ring".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let ox = -2.968_f64;
        let oy = -0.498_f64;
        let mut sid = 1u32;
        for &(r, n) in &[(11.2_f64, 16usize), (14.0, 16), (16.7, 16)] {
            for k in 0..n {
                let th = std::f64::consts::TAU * (k as f64) / (n as f64);
                asm.atoms.push(Atom::new(
                    [ox + r * th.cos(), oy + r * th.sin(), 0.0],
                    Element::C,
                    Hybridization::Sp3,
                    0,
                    sid,
                ));
                sid += 1;
            }
        }
        asm.mates.push(KinematicMate::Revolute {
            name: "Inner Ring".to_string(),
            part_id: 0,
            axis_origin: DVec3::new(ox, oy, 0.0),
            axis_dir: DVec3::Z,
            angle_deg: 0.0,
            min_deg: -180.0,
            max_deg: 180.0,
        });
        let r_hub =
            compute_elastic_drive_hub_radius_a(&asm, 0, DVec3::new(ox, oy, 0.0), DVec3::Z, 0.35)
                .expect("hollow ring should yield an inner elastic drive hub");
        assert!(
            r_hub > 11.2 && r_hub < 14.0,
            "expected hub cutoff between inner 11.2 Å and middle 14.0 Å rings, got {r_hub:.3} Å"
        );
        let drives = md_drives_from_assembly_mates_with_options(
            &asm,
            std::f64::consts::TAU / 1000.0,
            0.5,
            Some(0.35),
        );
        assert_eq!(drives.len(), 1);
        assert_eq!(drives[0].max_radius_from_axis_a, Some(r_hub));
    }
}

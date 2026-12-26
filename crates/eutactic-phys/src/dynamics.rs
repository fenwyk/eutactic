//! Real-time 300 K BAOAB Langevin & NVE velocity-Verlet molecular dynamics (`f64` CPU & generic
//! force-oracle driver) supporting both UFF baseline and [`TwoScaleDeltaPotential`].
//!
//! All internal units are consistent across `eutactic-phys`:
//! - Length: Ångström (`Å = 10⁻¹⁰ m`)
//! - Energy: electron-volt (`eV = 1.602176634×10⁻¹⁹ J`)
//! - Mass: atomic mass unit (`amu / Da = 1.66053906660×10⁻²⁷ kg`)
//! - Time: femtosecond (`fs = 10⁻¹⁵ s`)
//! - Velocity: `Å / fs` (`1 Å/fs = 10⁵ m/s`)

use eutactic_core::Element;
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::delta_mlp::{
    DeltaPotentialError, TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta,
};
use crate::fire::{ForceEvaluation, evaluate_forces};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::Trajectory;

/// Exact acceleration conversion: `(eV / Å) / amu` → `Å / fs²`.
pub const ACCEL_CONV_A_FS2: f64 = 0.009_648_533_212_331_002;

/// Exact kinetic energy conversion: `amu · (Å / fs)²` → `eV` (`= 1 / ACCEL_CONV_A_FS2`).
pub const KE_CONV_EV: f64 = 103.642_696_562_621_74;

/// Exact 2019 SI Boltzmann constant in `eV / K`.
pub const BOLTZMANN_EV_PER_K: f64 = 8.617_333_262_145_179e-5;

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
#[derive(Debug, Clone)]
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
    let n = topo.atom_count.min(initial_positions.len());
    let mut pos = initial_positions[..n].to_vec();
    let mut vel = match initial_velocities {
        Some(v) if v.len() >= n => v[..n].to_vec(),
        _ => sample_maxwell_boltzmann_velocities(topo, cfg.temp_k, cfg.seed),
    };
    for (i, v) in vel.iter_mut().enumerate().take(n) {
        if topo.frozen.get(i).copied().unwrap_or(false)
            || topo.inv_mass.get(i).copied().unwrap_or(0.0) <= 0.0
        {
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
    let mut rng = MdRng::new(cfg.seed ^ 0xA5A5_5A5A_1234_5678);

    let mut eval = eval_fn(&pos)?;
    let (ke0, t0) = kinetic_energy_and_temp(topo, &vel);
    let pe0 = eval.energy.total_ev;

    let cap = cfg.max_frames.clamp(2, 128);
    let frame_stride = (cfg.steps / (cap - 1)).max(1);
    let sample_stride = (cfg.steps / 100).max(1);

    let mut frames: Vec<(u64, Option<f64>, Vec<DVec3>)> = Vec::with_capacity(cap + 1);
    frames.push((0, Some(pe0), pos.clone()));
    let mut samples: Vec<MdStepSample> = Vec::with_capacity(102);
    samples.push(MdStepSample {
        step: 0,
        time_fs: 0.0,
        potential_ev: pe0,
        kinetic_ev: ke0,
        total_ev: pe0 + ke0,
        temperature_k: t0,
    });

    for step in 1..=cfg.steps {
        // B: half-step velocity kick
        for (i, v) in vel.iter_mut().enumerate().take(n) {
            let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
            if inv_m <= 0.0 || topo.frozen.get(i).copied().unwrap_or(false) {
                continue;
            }
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            *v += f * (half_dt * ACCEL_CONV_A_FS2 * inv_m);
        }

        // A: half-step position drift
        for i in 0..n {
            if topo.inv_mass.get(i).copied().unwrap_or(0.0) <= 0.0
                || topo.frozen.get(i).copied().unwrap_or(false)
            {
                continue;
            }
            pos[i] += vel[i] * half_dt;
        }

        // O: exact Ornstein-Uhlenbeck velocity thermostat
        if use_thermostat {
            for (i, v) in vel.iter_mut().enumerate().take(n) {
                let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
                if inv_m <= 0.0 || topo.frozen.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let couple = cfg
                    .thermostat_mask
                    .as_ref()
                    .is_none_or(|mask| mask.get(i).copied().unwrap_or(true));
                if couple {
                    let sigma = (kbt_accel * inv_m).sqrt();
                    *v = *v * c1 + rng.next_normal_vec3() * (c2 * sigma);
                }
            }
        }

        // A: second half-step position drift
        for i in 0..n {
            if topo.inv_mass.get(i).copied().unwrap_or(0.0) <= 0.0
                || topo.frozen.get(i).copied().unwrap_or(false)
            {
                continue;
            }
            pos[i] += vel[i] * half_dt;
        }

        // Re-evaluate conservative forces at updated coordinates
        eval = eval_fn(&pos)?;

        // B: second half-step velocity kick
        for (i, v) in vel.iter_mut().enumerate().take(n) {
            let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
            if inv_m <= 0.0 || topo.frozen.get(i).copied().unwrap_or(false) {
                continue;
            }
            let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
            *v += f * (half_dt * ACCEL_CONV_A_FS2 * inv_m);
        }

        if step % sample_stride == 0 || step == cfg.steps {
            let (ke, temp_k) = kinetic_energy_and_temp(topo, &vel);
            let pe = eval.energy.total_ev;
            samples.push(MdStepSample {
                step,
                time_fs: (step as f64) * dt,
                potential_ev: pe,
                kinetic_ev: ke,
                total_ev: pe + ke,
                temperature_k: temp_k,
            });
        }
        if step % frame_stride == 0 || step == cfg.steps {
            frames.push((step as u64, Some(eval.energy.total_ev), pos.clone()));
        }
    }

    let trajectory = Trajectory::from_frames(source_label, frames).unwrap_or_else(|_| Trajectory {
        source: source_label.to_string(),
        frames: Vec::new(),
        per_atom_rms_jitter_angstrom: Vec::new(),
        max_atom_jitter_angstrom: 0.0,
        mean_atom_jitter_angstrom: 0.0,
    });

    // Average thermodynamic observables over the second half of the trajectory (post-equilibration).
    let half_idx = samples.len() / 2;
    let tail = samples.get(half_idx..).unwrap_or(&samples);
    let denom = tail.len().max(1) as f64;
    let mean_temperature_k = tail.iter().map(|s| s.temperature_k).sum::<f64>() / denom;
    let mean_potential_ev = tail.iter().map(|s| s.potential_ev).sum::<f64>() / denom;
    let mean_kinetic_ev = tail.iter().map(|s| s.kinetic_ev).sum::<f64>() / denom;

    let e_start = samples.first().map_or(0.0, |s| s.total_ev);
    let e_end = samples.last().map_or(0.0, |s| s.total_ev);
    let energy_drift_pct = ((e_end - e_start).abs() / e_start.abs().max(1.0)) * 100.0;

    let max_atom_jitter_angstrom = trajectory.max_atom_jitter_angstrom;
    let mean_atom_jitter_angstrom = trajectory.mean_atom_jitter_angstrom;

    Ok(LangevinResult {
        positions: pos,
        velocities_a_fs: vel,
        samples,
        trajectory,
        mean_temperature_k,
        mean_potential_ev,
        mean_kinetic_ev,
        energy_drift_pct,
        max_atom_jitter_angstrom,
        mean_atom_jitter_angstrom,
        steps_taken: cfg.steps,
    })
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
}

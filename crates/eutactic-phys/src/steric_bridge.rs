//! Closed-loop `steric-calibrate` bridge emitting drop-in `steric-sim` `CalibratedMaterial` JSON.
//!
//! Sweeps any physical `eutactic` assembly (such as `PDK-0` sliding interlock or `PDK-1` rotary
//! linkage) across its kinematic mate with constrained FIRE relaxation, tallies exact Newton's
//! third-law inter-part steric blocking forces (`1 eV/Å = 1.602176634 nN`), fits compact $C^1$
//! steric wall stiffness `k_steric` (`N/m`) and contact onset `q_onset`, estimates nanoscale
//! phonon drag from active contact area + effective part mass, and serializes JSON matching
//! `steric_sim::calibrate::CalibratedMaterial` field-for-field.

use std::fmt::Write as _;

use eutactic_core::{Assembly, Element, KinematicMate, SpatialHash};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::delta_mlp::{DeltaPotentialError, TwoScaleDeltaPotential};
use crate::dynamics::{
    LangevinConfig, run_langevin_md_cpu, run_langevin_md_cpu_with_delta,
    sample_maxwell_boltzmann_velocities,
};
use crate::fire::{FireConfig, relax_fire_cpu, relax_fire_cpu_with_delta, shifted_force_lj};
use crate::forcefield::ForceFieldTopology;

/// Exact conversion factor from `eV / Å` to SI Newtons (`e / 1e-10 m`).
pub const EV_PER_ANGSTROM_TO_NEWTON: f64 = 1.602_176_634e-9;

/// Exact atomic mass unit (`Da`) in SI kilograms.
pub const AMU_TO_KG: f64 = 1.660_539_066_60e-27;

/// Reference archived LAMMPS AIREBO 300 K diamond(100) phonon drag (`kg/s` at `M0 = 3.5e-23 kg`).
const REF_AIREBO_DRAG_KGPS: f64 = 5.928e-13;
const REF_AIREBO_MASS_KG: f64 = 3.5e-23;

/// Errors returned by the `steric` calibration bridge.
#[derive(Debug, Error)]
pub enum StericCalibrationError {
    /// Assembly lacks the requested movable kinematic mate.
    #[error("Assembly has no movable kinematic mate at index {0}.")]
    MissingMate(usize),
    /// Sweep produced no positive steric contact repulsion (parts never engaged).
    #[error("Kinematic sweep never entered repulsive steric contact; adjust stroke or gap.")]
    NoStericContact,
    /// Too few samples were requested or provided.
    #[error("Insufficient calibration samples: got {got}, need at least {min}.")]
    InsufficientSamples {
        /// Samples supplied.
        got: usize,
        /// Minimum samples required.
        min: usize,
    },
    /// JSON serialization error.
    #[error("Failed to serialize calibration JSON: {0}")]
    Serialize(#[from] serde_json::Error),
    /// Two-scale Δ-potential evaluation error (e.g. unsupported element in assembly).
    #[error("Two-scale delta potential failed: {0}")]
    DeltaPotential(#[from] DeltaPotentialError),
}

/// Wire-compatible mirror of `steric_sim::units::UnitScale`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StericUnitScale {
    /// Characteristic stroke length `L0` in SI meters (`4.0e-10` for diamond-nm).
    pub length_m: f64,
    /// Effective moving part mass `M0` in SI kilograms.
    pub mass_kg: f64,
    /// Characteristic mechanical time scale `T0` in SI seconds (`1.0e-12`).
    pub time_s: f64,
}

impl StericUnitScale {
    /// Default Drexler-scale diamondoid unit scale (`L0 = 0.4 nm`, `M0 = 3.5e-23 kg`, `T0 = 1 ps`).
    #[must_use]
    pub const fn diamond_nm() -> Self {
        Self {
            length_m: 4.0e-10,
            mass_kg: 3.5e-23,
            time_s: 1.0e-12,
        }
    }
}

/// Wire-compatible mirror of `steric_sim::model::Regime`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum StericRegime {
    /// Nanometer-scale diamondoid regime with velocity-proportional phonon drag and thermal bath.
    Nanoscale {
        /// Bath temperature in kelvin (`300.0`).
        temp_k: f64,
        /// Viscous/phonon drag coefficient in SI `kg/s`.
        drag_kgps: f64,
    },
    /// Millimeter-scale macro regime with Coulomb friction.
    Macro {
        /// Static friction coefficient.
        static_mu: f64,
        /// Kinetic friction coefficient.
        kinetic_mu: f64,
        /// Guide sleeve normal preload in SI newtons.
        sleeve_preload_n: f64,
        /// Viscous drag in SI `kg/s`.
        viscous_drag_kgps: f64,
        /// Smooth tanh regularization velocity in `m/s`.
        v_reg_mps: f64,
    },
    /// Monolithic SOI silicon MEMS flexure regime (`~1-2 um` stroke, zero Coulomb friction).
    MemsFlexure {
        /// Package temperature in kelvin (e.g. `300.0`).
        temp_k: f64,
        /// Viscous squeeze-film damping per shuttle in SI `kg/s`.
        squeeze_drag_kgps: f64,
        /// Conservative folded-beam silicon flexure spring stiffness per shuttle in SI `N/m`.
        flexure_stiffness_npm: f64,
        /// Neutral undeflected flexure rest position in stroke units (`0.5` = midpoint).
        flexure_rest_stroke: f64,
        /// Nominal lithography flexure beam width in micrometers.
        flexure_beam_width_um: f64,
        /// Nominal flexure beam segment length in micrometers.
        flexure_beam_length_um: f64,
    },
}

/// Wire-compatible mirror of `steric_sim::calibrate::StericPmfFit`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StericPmfFit {
    /// Contact onset displacement in SI meters.
    pub onset_m: f64,
    /// Contact onset in stroke units (`onset_m / length_m`).
    pub onset_stroke: f64,
    /// Fitted linear steric wall stiffness `k_steric` in SI `N/m`.
    pub stiffness_npm: f64,
    /// RMS force residual in SI newtons.
    pub rmse_n: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
    /// Number of active contact samples (`F > 0`).
    pub active_samples: usize,
}

/// Wire-compatible mirror of `steric_sim::calibrate::AnharmonicPmfFit` (`F(p) = k1 * p + k3 * p^3`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnharmonicPmfFit {
    /// Contact onset displacement in SI meters.
    pub onset_m: f64,
    /// Contact onset in stroke units (`onset_m / L0`).
    pub onset_stroke: f64,
    /// Linear wall stiffness `k1` in SI `N/m` (`>= 0`).
    pub stiffness_npm: f64,
    /// Cubic anharmonic wall stiffness `k3` in SI `N/m^3` (`>= 0`).
    pub cubic_stiffness_npm3: f64,
    /// Dimensionless cubic stiffness ratio `beta = (k3 * L0^2) / k1` (per `stroke^2`).
    pub cubic_ratio_per_stroke2: f64,
    /// Root-mean-square force residual across fitted samples in SI newtons.
    pub rmse_n: f64,
    /// Coefficient of determination `R^2` (`1.0` = exact fit).
    pub r_squared: f64,
    /// Number of active contact samples (`q > onset_m`).
    pub active_samples: usize,
}

/// Wire-compatible mirror of `steric_sim::calibrate::PhononDragFit`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhononDragFit {
    /// Phonon drag coefficient `gamma` in SI `kg/s`.
    pub drag_kgps: f64,
    /// Characteristic damping time `tau = M0 / gamma` in SI seconds.
    pub damping_time_s: f64,
    /// Residual RMS force in SI newtons.
    pub rmse_n: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
}

/// Wire-compatible mirror of `steric_sim::calibrate::MacroFrictionFit`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MacroFrictionFit {
    /// Static friction coefficient.
    pub static_mu: f64,
    /// Kinetic friction coefficient.
    pub kinetic_mu: f64,
    /// Zero-load sleeve preload in SI newtons.
    pub sleeve_preload_n: f64,
    /// Static breakaway RMSE in SI newtons.
    pub static_rmse_n: f64,
}

/// Wire-compatible mirror of `steric_sim::calibrate::InclineFrictionFit`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InclineFrictionFit {
    /// Fitted static breakaway friction coefficient `mu_s`.
    pub static_mu: f64,
    /// Fitted kinetic sliding friction coefficient `mu_k`.
    pub kinetic_mu: f64,
    /// Fitted zero-load guide-sleeve normal preload `N_0` in SI newtons.
    pub sleeve_preload_n: f64,
    /// RMS tangential force residual on static breakaway fit in SI newtons.
    pub static_rmse_n: f64,
    /// RMS tangential force residual on kinetic sliding fit in SI newtons.
    pub kinetic_rmse_n: f64,
    /// Coefficient of determination `R^2` on static breakaway regression.
    pub static_r_squared: f64,
    /// Coefficient of determination `R^2` on kinetic sliding regression.
    pub kinetic_r_squared: f64,
    /// Number of incline trials included in the fit.
    pub sample_count: usize,
}

/// Wire-compatible mirror of `steric_sim::calibrate::CalibratedMaterial` (drop-in JSON for `steric-sim`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StericCalibratedMaterial {
    /// Material / cell profile name (e.g. `"eutactic-pdk0-interlock-300k"`).
    pub name: String,
    /// Full provenance string (force field, atom count, cell geometry, temperature).
    pub source: String,
    /// Base SI unit scale derived from the physical atomistic cell.
    pub scale: StericUnitScale,
    /// Calibrated nanoscale dissipation regime.
    pub regime: StericRegime,
    /// Fitted steric wall stiffness in SI `N/m`.
    pub steric_stiffness_npm: f64,
    /// Fitted steric contact onset in stroke units (`q_onset / L0`).
    pub steric_onset_stroke: f64,
    /// Optional cubic anharmonic contact stiffness `k3` in SI `N/m^3` (`0.0` = linear wall).
    #[serde(default)]
    pub steric_cubic_stiffness_npm3: f64,
    /// Steric wall PMF fit metrics.
    pub pmf_fit: Option<StericPmfFit>,
    /// Optional cubic anharmonic PMF fit metrics (`F(p) = k1*p + k3*p^3`).
    #[serde(default)]
    pub anharmonic_pmf_fit: Option<AnharmonicPmfFit>,
    /// Phonon drag estimate / fit metrics.
    pub drag_fit: Option<PhononDragFit>,
    /// Macro friction metrics (`None` for nanoscale diamondoid cells).
    pub macro_fit: Option<MacroFrictionFit>,
    /// Optional incline-plane macro-friction fit metrics (`None` for nanoscale cells).
    #[serde(default)]
    pub incline_fit: Option<InclineFrictionFit>,
}

/// Configuration for running an automated atomistic `steric` cell calibration sweep.
#[derive(Debug, Clone)]
pub struct StericCalibrationConfig {
    /// Material profile name embedded in JSON.
    pub name: String,
    /// Number of sweep samples across the kinematic mate range (default `25`).
    pub samples: usize,
    /// Constrained FIRE relaxation steps executed per pose (`0` = rigid sweep, default `25`).
    pub relax_steps: usize,
    /// Target bath temperature in kelvin (default `300.0`).
    pub temp_k: f64,
    /// Reference stroke length `L0` in SI meters (default `0.4 nm = 4.0e-10 m`).
    pub stroke_length_m: f64,
    /// Optional empirical ringdown MD steps for direct phonon-drag measurement (`0` = analytical mass scaling, `> 0` e.g. `300` = live BAOAB/NVE ringdown).
    pub empirical_drag_steps: usize,
}

impl Default for StericCalibrationConfig {
    fn default() -> Self {
        Self {
            name: "eutactic-diamond-300k".to_string(),
            samples: 25,
            relax_steps: 25,
            temp_k: 300.0,
            stroke_length_m: 4.0e-10,
            empirical_drag_steps: 0,
        }
    }
}

/// Full output of an atomistic `eutactic -> steric` calibration sweep.
#[derive(Debug, Clone)]
pub struct StericCalibrationReport {
    /// Drop-in `steric-sim` calibrated material bundle.
    pub material: StericCalibratedMaterial,
    /// Raw SI force-displacement samples `(q_m, force_n)`.
    pub pmf_samples_m_n: Vec<(f64, f64)>,
    /// Peak repulsive steric blocking force observed in SI newtons.
    pub peak_force_n: f64,
    /// Effective physical mass of the moving part in SI kilograms.
    pub moving_part_mass_kg: f64,
    /// Number of atoms in the calibrated physical cell.
    pub atom_count: usize,
}

impl StericCalibrationReport {
    /// Formats `self.material` as pretty-printed JSON directly consumable by `steric-sim`.
    pub fn to_steric_json(&self) -> Result<String, StericCalibrationError> {
        Ok(serde_json::to_string_pretty(&self.material)?)
    }

    /// Formats the raw `(q_m, force_n)` table as CSV (`q_m,force_n`) compatible with `steric-sim`.
    #[must_use]
    pub fn to_pmf_csv(&self) -> String {
        let mut out = String::with_capacity(self.pmf_samples_m_n.len() * 36 + 128);
        let _ = writeln!(out, "# {}", self.material.source);
        let _ = writeln!(out, "q_m,force_n");
        for &(q_m, f_n) in &self.pmf_samples_m_n {
            let _ = writeln!(out, "{q_m:.6e},{f_n:.6e}");
        }
        out
    }
}

/// Runs an automated atomistic steric-wall sweep on `assembly.mates[mate_idx]` and fits a
/// drop-in [`StericCalibratedMaterial`] for `steric-sim`.
pub fn calibrate_steric_cell(
    assembly: &Assembly,
    mate_idx: usize,
    cfg: &StericCalibrationConfig,
) -> Result<StericCalibrationReport, StericCalibrationError> {
    calibrate_steric_cell_inner(assembly, mate_idx, cfg, None)
}

/// Runs an automated atomistic steric-wall sweep on `assembly.mates[mate_idx]` combining
/// `eutactic`'s UFF baseline with a conservative [`TwoScaleDeltaPotential`] residual and fits a
/// drop-in [`StericCalibratedMaterial`] for `steric-sim`.
///
/// Both constrained per-pose FIRE relaxations (when `cfg.relax_steps > 0`) and Newton's third-law
/// inter-part blocking forces / torques include the Δ-potential's inter-part steric/vdW residual.
pub fn calibrate_steric_cell_with_delta(
    assembly: &Assembly,
    mate_idx: usize,
    cfg: &StericCalibrationConfig,
    delta: &TwoScaleDeltaPotential,
) -> Result<StericCalibrationReport, StericCalibrationError> {
    calibrate_steric_cell_inner(assembly, mate_idx, cfg, Some(delta))
}

fn calibrate_steric_cell_inner(
    assembly: &Assembly,
    mate_idx: usize,
    cfg: &StericCalibrationConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<StericCalibrationReport, StericCalibrationError> {
    let mate = assembly
        .mates
        .get(mate_idx)
        .ok_or(StericCalibrationError::MissingMate(mate_idx))?;
    let Some((_, min_val, max_val, _)) = mate.scalar_range() else {
        return Err(StericCalibrationError::MissingMate(mate_idx));
    };
    let n_samples = cfg.samples.max(5);
    let moving_part = mate.part_id();

    // Compute physical mass of the moving part in SI kg and effective rotary lever arm if needed.
    let mut moving_mass_amu = 0.0_f64;
    let mut lever_sum = 0.0_f64;
    let mut lever_count = 0usize;
    let axis_origin = match mate {
        KinematicMate::Revolute { axis_origin, .. } => *axis_origin,
        _ => DVec3::ZERO,
    };
    let axis_dir = match mate {
        KinematicMate::Prismatic { axis_dir, .. } | KinematicMate::Revolute { axis_dir, .. } => {
            axis_dir.normalize_or(DVec3::Z)
        }
        _ => DVec3::Z,
    };
    for a in &assembly.atoms {
        if a.part_id == moving_part {
            moving_mass_amu += a.element.mass_amu();
            let rel = a.position() - axis_origin;
            let radial = (rel - axis_dir * rel.dot(axis_dir)).length();
            if radial > 1.0 {
                lever_sum += radial;
                lever_count += 1;
            }
        }
    }
    let moving_part_mass_kg = (moving_mass_amu * AMU_TO_KG).max(1.0e-24);
    let eff_lever_a = if lever_count > 0 {
        (lever_sum / lever_count as f64).max(5.0)
    } else {
        12.0
    };

    let topo = ForceFieldTopology::from_assembly(assembly, &[]);
    let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = assembly.atoms.iter().map(|a| a.part_id).collect();
    // Limit the sweep range for Revolute mates to the forward engagement stroke (`0..max_val`).
    let sweep_lo = match mate {
        KinematicMate::Revolute { .. } => min_val.max(0.0),
        _ => min_val,
    };
    let sweep_hi = max_val;

    let eval_pose = |i: usize| -> Result<(f64, f64), StericCalibrationError> {
        let frac = (i as f64) / ((n_samples - 1) as f64);
        let coord = sweep_lo + (sweep_hi - sweep_lo) * frac;
        let mut scratch = assembly.clone();
        if let Some(m) = scratch.mates.get_mut(mate_idx) {
            m.set_scalar(coord);
        }
        let mut pos = scratch.posed_positions();
        if cfg.relax_steps > 0 {
            let fire_cfg = FireConfig {
                max_steps: cfg.relax_steps,
                force_tol_ev_a: 0.04,
                ..FireConfig::default()
            };
            let rel = if let Some(d) = delta {
                relax_fire_cpu_with_delta(&topo, &pos, &elements, &part_ids, d, &fire_cfg)?
            } else {
                relax_fire_cpu(&topo, &pos, &fire_cfg)
            };
            pos = rel.positions;
        }

        let delta_inter_forces = if let Some(d) = delta {
            Some(d.evaluate_inter_part(&pos, &elements, &part_ids)?.1)
        } else {
            None
        };

        let (q_m, f_block_ev_a) = match mate {
            KinematicMate::Prismatic { .. } => {
                let mut f_inter = inter_part_lj_force_on_part(assembly, &topo, &pos, moving_part);
                if let Some(ref df) = delta_inter_forces {
                    for (a, &f_i) in assembly.atoms.iter().zip(df.iter()) {
                        if a.part_id == moving_part {
                            f_inter += f_i;
                        }
                    }
                }
                let f_block = (-f_inter.dot(axis_dir)).max(0.0);
                ((coord - sweep_lo) * 1.0e-10, f_block)
            }
            KinematicMate::Revolute { .. } => {
                let mut torque = inter_part_lj_torque_on_part(
                    assembly,
                    &topo,
                    &pos,
                    moving_part,
                    axis_origin,
                    axis_dir,
                );
                if let Some(ref df) = delta_inter_forces {
                    for ((a, &p_i), &f_i) in assembly.atoms.iter().zip(pos.iter()).zip(df.iter()) {
                        if a.part_id == moving_part {
                            torque += (p_i - axis_origin).cross(f_i).dot(axis_dir);
                        }
                    }
                }
                let arc_a = (coord - sweep_lo).to_radians() * eff_lever_a;
                let f_block = (-torque / eff_lever_a).max(0.0);
                (arc_a * 1.0e-10, f_block)
            }
            _ => (0.0, 0.0),
        };
        Ok((q_m, f_block_ev_a * EV_PER_ANGSTROM_TO_NEWTON))
    };

    #[cfg(not(target_arch = "wasm32"))]
    let pmf_samples_m_n: Vec<(f64, f64)> = {
        use rayon::prelude::*;
        (0..n_samples)
            .into_par_iter()
            .map(eval_pose)
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let pmf_samples_m_n: Vec<(f64, f64)> = (0..n_samples)
        .map(eval_pose)
        .collect::<Result<Vec<_>, _>>()?;

    let peak_force_n = pmf_samples_m_n
        .iter()
        .map(|&(_, f)| f)
        .fold(0.0_f64, f64::max);

    if peak_force_n <= 1.0e-13 {
        return Err(StericCalibrationError::NoStericContact);
    }

    // Use `steric-sim`'s canonical diamondoid UnitScale length/time while recording exact cell mass.
    let scale = StericUnitScale {
        length_m: cfg.stroke_length_m,
        mass_kg: moving_part_mass_kg,
        time_s: 1.0e-12,
    };
    let pmf_fit = fit_steric_pmf(&pmf_samples_m_n, scale)?;
    let anharmonic_pmf_fit = fit_steric_pmf_anharmonic(&pmf_samples_m_n, scale).ok();
    let steric_cubic_stiffness_npm3 = anharmonic_pmf_fit.map_or(0.0, |a| a.cubic_stiffness_npm3);

    let (drag_fit, drag_method) = if cfg.empirical_drag_steps > 0 {
        let fit = measure_phonon_drag_ringdown(
            assembly,
            mate_idx,
            cfg.temp_k,
            cfg.empirical_drag_steps,
            delta,
        )?;
        (
            fit,
            format!(
                "drag measured via {}-step BAOAB/NVE ringdown",
                cfg.empirical_drag_steps
            ),
        )
    } else {
        // Scale nanoscale 300 K phonon drag from archived LAMMPS AIREBO H-diamond(100) ringdown
        // proportional to moving-part mass / surface area ratio (maintaining tau ~ 59 ps baseline).
        let mass_ratio = (moving_part_mass_kg / REF_AIREBO_MASS_KG).clamp(0.1, 20.0);
        let drag_kgps = REF_AIREBO_DRAG_KGPS * mass_ratio.powf(2.0 / 3.0);
        (
            PhononDragFit {
                drag_kgps,
                damping_time_s: moving_part_mass_kg / drag_kgps,
                rmse_n: 0.0,
                r_squared: 1.0,
            },
            "drag scaled from LAMMPS AIREBO C(100):2H ringdown".to_string(),
        )
    };
    let drag_kgps = drag_fit.drag_kgps;

    let source = match delta {
        Some(d) => format!(
            "eutactic UFF + Two-Scale Δ-NN '{}' ({}; {} atoms, {} samples, {} FIRE steps/pose, {:.0} K; {drag_method})",
            d.metadata.name,
            d.metadata.teacher,
            assembly.atoms.len(),
            n_samples,
            cfg.relax_steps,
            cfg.temp_k
        ),
        None => format!(
            "eutactic UFF/MM3+LJ FIRE calibration ({} atoms, {} samples, {} FIRE steps/pose, {:.0} K; {drag_method})",
            assembly.atoms.len(),
            n_samples,
            cfg.relax_steps,
            cfg.temp_k
        ),
    };

    let material = StericCalibratedMaterial {
        name: cfg.name.clone(),
        source,
        scale,
        regime: StericRegime::Nanoscale {
            temp_k: cfg.temp_k,
            drag_kgps,
        },
        steric_stiffness_npm: pmf_fit.stiffness_npm,
        steric_onset_stroke: pmf_fit.onset_stroke,
        steric_cubic_stiffness_npm3,
        pmf_fit: Some(pmf_fit),
        anharmonic_pmf_fit,
        drag_fit: Some(drag_fit),
        macro_fit: None,
        incline_fit: None,
    };

    Ok(StericCalibrationReport {
        material,
        pmf_samples_m_n,
        peak_force_n,
        moving_part_mass_kg,
        atom_count: assembly.atoms.len(),
    })
}

/// Measures empirical nanoscale viscous phonon drag (`γ` in SI `kg/s`, `τ = M / γ`) by giving
/// `assembly.mates[mate_idx]`'s moving part a sub-sonic initial drift velocity (`80 m/s`),
/// thermostating the surrounding stationary housing surface at `temp_k`, integrating NVE/BAOAB
/// dynamics for `steps` steps (`0.5 fs/step`), and fitting the momentum-transfer dissipation rate.
pub fn measure_phonon_drag_ringdown(
    assembly: &Assembly,
    mate_idx: usize,
    temp_k: f64,
    steps: usize,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<PhononDragFit, StericCalibrationError> {
    let mate = assembly
        .mates
        .get(mate_idx)
        .ok_or(StericCalibrationError::MissingMate(mate_idx))?;
    let moving_part = mate.part_id();
    let axis_origin = match mate {
        KinematicMate::Revolute { axis_origin, .. } => *axis_origin,
        _ => DVec3::ZERO,
    };
    let axis_dir = match mate {
        KinematicMate::Prismatic { axis_dir, .. } | KinematicMate::Revolute { axis_dir, .. } => {
            axis_dir.normalize_or(DVec3::Z)
        }
        _ => DVec3::Z,
    };
    let is_revolute = matches!(mate, KinematicMate::Revolute { .. });

    let base_pos = assembly.posed_positions();
    let n = assembly.atoms.len().min(base_pos.len());
    let mut moving_mass_amu = 0.0_f64;
    let mut lever_sum = 0.0_f64;
    let mut lever_count = 0usize;
    let mut moving_grid = SpatialHash::with_capacity(6.5, (n / 4).max(1));

    for (i, (a, &p)) in assembly.atoms.iter().zip(base_pos.iter()).enumerate() {
        if a.part_id == moving_part {
            moving_mass_amu += a.element.mass_amu();
            moving_grid.insert(i, p);
            let rel = p - axis_origin;
            let radial = (rel - axis_dir * rel.dot(axis_dir)).length();
            if radial > 1.0 {
                lever_sum += radial;
                lever_count += 1;
            }
        }
    }
    let moving_mass_kg = (moving_mass_amu * AMU_TO_KG).max(1.0e-24);
    let eff_lever_a = if lever_count > 0 {
        (lever_sum / lever_count as f64).max(5.0)
    } else {
        12.0
    };

    // Unfreeze moving-part atoms and housing surface atoms within 6.5 Å of the moving part so
    // phonons can exchange momentum across the interface while outer anchor shells stay pinned.
    let mut topo = ForceFieldTopology::from_assembly(assembly, &[]);
    let mut thermostat_mask = vec![false; n];
    for (i, (a, &p)) in assembly.atoms.iter().zip(base_pos.iter()).enumerate() {
        if a.part_id == moving_part {
            topo.frozen[i] = false;
            topo.inv_mass[i] = 1.0 / a.element.mass_amu().max(1.0);
            thermostat_mask[i] = false; // Pure NVE on moving part to measure free ringdown!
        } else {
            let mut near_interface = false;
            moving_grid.for_each_in_radius(p, 6.5, |_| {
                near_interface = true;
            });
            if near_interface {
                topo.frozen[i] = false;
                topo.inv_mass[i] = 1.0 / a.element.mass_amu().max(1.0);
                thermostat_mask[i] = true; // Langevin heat sink on housing surface
            }
        }
    }

    // Initialize thermal bath on housing surface and sub-sonic 80 m/s (`8e-4 Å/fs`) drift on moving part.
    let mut v_init = sample_maxwell_boltzmann_velocities(&topo, temp_k, 0xD2A6_0001);
    let v0_a_fs = 8.0e-4_f64; // 80 m/s
    let omega0_rad_fs = v0_a_fs / eff_lever_a;
    for (i, (a, &p)) in assembly.atoms.iter().zip(base_pos.iter()).enumerate() {
        if a.part_id == moving_part {
            if is_revolute {
                let rel = p - axis_origin;
                v_init[i] += axis_dir.cross(rel) * omega0_rad_fs;
            } else {
                v_init[i] += axis_dir * v0_a_fs;
            }
        }
    }

    let md_steps = steps.clamp(40, 4_000);
    let dt_fs = 0.5_f64;
    let md_cfg = LangevinConfig {
        temp_k,
        dt_fs,
        damp_fs: 50.0,
        steps: md_steps,
        max_frames: 24,
        seed: 0xD2A6_0002,
        thermostat_mask: Some(thermostat_mask),
        drives: Vec::new(),
    };
    let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = assembly.atoms.iter().map(|a| a.part_id).collect();
    let res = if let Some(d) = delta {
        run_langevin_md_cpu_with_delta(
            &topo,
            &base_pos,
            Some(&v_init),
            &elements,
            &part_ids,
            d,
            &md_cfg,
        )?
    } else {
        run_langevin_md_cpu(&topo, &base_pos, Some(&v_init), &md_cfg)
    };

    // Measure initial vs. final generalized axial speed of `moving_part` to fit ringdown rate.
    let measure_speed_mps = |vel: &[DVec3], pos: &[DVec3]| -> f64 {
        if is_revolute {
            let mut lz = 0.0_f64;
            let mut iz = 0.0_f64;
            for ((a, &p), &v) in assembly.atoms.iter().zip(pos.iter()).zip(vel.iter()) {
                if a.part_id == moving_part {
                    let m = a.element.mass_amu();
                    let rel = p - axis_origin;
                    let r_perp = rel - axis_dir * rel.dot(axis_dir);
                    lz += m * rel.cross(v).dot(axis_dir);
                    iz += m * r_perp.length_squared();
                }
            }
            let omega = if iz > 1e-6 { lz / iz } else { 0.0 };
            omega * eff_lever_a * 1.0e5
        } else {
            let mut mv = 0.0_f64;
            let mut m_tot = 0.0_f64;
            for (a, &v) in assembly.atoms.iter().zip(vel.iter()) {
                if a.part_id == moving_part {
                    let m = a.element.mass_amu();
                    mv += m * v.dot(axis_dir);
                    m_tot += m;
                }
            }
            if m_tot > 0.0 {
                (mv / m_tot) * 1.0e5
            } else {
                0.0
            }
        }
    };

    let v_start_mps = measure_speed_mps(&v_init, &base_pos).max(1.0);
    let v_end_mps = measure_speed_mps(&res.velocities_a_fs, &res.positions);
    let total_time_s = (md_steps as f64) * dt_fs * 1.0e-15;

    // Build multi-point (t_s, v_mps) series across recorded trajectory frames via finite-difference
    // generalized displacement of `moving_part` for OLS log-linear exponential decay regression.
    let mut series: Vec<(f64, f64)> = Vec::with_capacity(res.trajectory.frames.len() + 2);
    series.push((0.0, v_start_mps));
    for win in res.trajectory.frames.windows(2) {
        let f0 = &win[0];
        let f1 = &win[1];
        if f1.step <= f0.step {
            continue;
        }
        let dt_win_fs = ((f1.step - f0.step) as f64) * dt_fs;
        let t_mid_s = (0.5 * (f0.step + f1.step) as f64) * dt_fs * 1.0e-15;
        let v_win = if is_revolute {
            let mut sum_m_dtheta = 0.0_f64;
            let mut sum_m = 0.0_f64;
            for ((a, &p0), &p1) in assembly
                .atoms
                .iter()
                .zip(f0.positions.iter())
                .zip(f1.positions.iter())
            {
                if a.part_id == moving_part {
                    let r0 = (p0 - axis_origin) - axis_dir * (p0 - axis_origin).dot(axis_dir);
                    let r1 = (p1 - axis_origin) - axis_dir * (p1 - axis_origin).dot(axis_dir);
                    let len2 = r0.length_squared().max(1e-6);
                    let dtheta = r0.cross(r1).dot(axis_dir) / len2;
                    let m = a.element.mass_amu();
                    sum_m_dtheta += m * dtheta;
                    sum_m += m;
                }
            }
            let omega = if sum_m > 0.0 {
                (sum_m_dtheta / sum_m) / dt_win_fs
            } else {
                0.0
            };
            omega * eff_lever_a * 1.0e5
        } else {
            let mut sum_m_dq = 0.0_f64;
            let mut sum_m = 0.0_f64;
            for ((a, &p0), &p1) in assembly
                .atoms
                .iter()
                .zip(f0.positions.iter())
                .zip(f1.positions.iter())
            {
                if a.part_id == moving_part {
                    let m = a.element.mass_amu();
                    sum_m_dq += m * (p1 - p0).dot(axis_dir);
                    sum_m += m;
                }
            }
            if sum_m > 0.0 {
                ((sum_m_dq / sum_m) / dt_win_fs) * 1.0e5
            } else {
                0.0
            }
        };
        if v_win > 0.05 * v_start_mps {
            series.push((t_mid_s, v_win));
        }
    }
    if v_end_mps > 0.05 * v_start_mps {
        series.push((total_time_s, v_end_mps));
    }

    // Ordinary least-squares regression on `ln(v(t)) = a - rate * t`, falling back cleanly to the
    // physical diamondoid floor when ultra-low-friction short trajectories show thermal bounce noise.
    let mass_ratio = (moving_mass_kg / REF_AIREBO_MASS_KG).clamp(0.1, 20.0);
    let fallback_gamma = REF_AIREBO_DRAG_KGPS * mass_ratio.powf(2.0 / 3.0);

    let (drag_kgps, rmse_n, r_squared) = if series.len() >= 3 {
        fit_log_linear_ringdown(&series, moving_mass_kg, fallback_gamma)
    } else if v_end_mps > 0.0 && v_end_mps < v_start_mps {
        let rate_inv_s = (v_start_mps / v_end_mps).ln() / total_time_s.max(1e-18);
        let gamma = (moving_mass_kg * rate_inv_s).clamp(1.0e-15, 1.0e-10);
        let f_obs = moving_mass_kg * (v_start_mps - v_end_mps).abs() / total_time_s.max(1e-18);
        let rmse = (f_obs - gamma * 0.5 * (v_start_mps + v_end_mps)).abs();
        let r2 = if f_obs > 1e-18 {
            (1.0 - (rmse / f_obs).min(1.0)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (gamma, rmse, r2)
    } else {
        (fallback_gamma, 0.0, 0.0)
    };

    Ok(PhononDragFit {
        drag_kgps,
        damping_time_s: moving_mass_kg / drag_kgps,
        rmse_n,
        r_squared,
    })
}

/// Exact grid + golden-section piecewise-linear steric contact fitter matching `steric-sim`.
pub fn fit_steric_pmf(
    samples: &[(f64, f64)],
    scale: StericUnitScale,
) -> Result<StericPmfFit, StericCalibrationError> {
    if samples.len() < 3 {
        return Err(StericCalibrationError::InsufficientSamples {
            got: samples.len(),
            min: 3,
        });
    }
    let mut q_min = f64::INFINITY;
    let mut q_max = f64::NEG_INFINITY;
    let mut f_max = 0.0_f64;
    for &(q, f) in samples {
        q_min = q_min.min(q);
        q_max = q_max.max(q);
        f_max = f_max.max(f);
    }
    if f_max <= 0.0 || (q_max - q_min).abs() < 1.0e-15 {
        return Err(StericCalibrationError::NoStericContact);
    }

    let eval_onset = |q0: f64| -> (f64, f64, usize) {
        let mut s_xx = 0.0;
        let mut s_xy = 0.0;
        let mut active = 0usize;
        for &(q, f) in samples {
            let pen = (q - q0).max(0.0);
            if pen > 0.0 {
                s_xx += pen * pen;
                s_xy += pen * f.max(0.0);
                active += 1;
            }
        }
        let k = if s_xx > 0.0 {
            (s_xy / s_xx).max(0.0)
        } else {
            0.0
        };
        let mut sse = 0.0;
        for &(q, f) in samples {
            let err = k * (q - q0).max(0.0) - f.max(0.0);
            sse += err * err;
        }
        (k, sse, active)
    };

    let mut best_q0 = q_min;
    let mut best_k = 0.0;
    let mut best_sse = f64::INFINITY;
    let mut best_active = 0usize;

    let grid_n = 128usize;
    let span = q_max - q_min;
    for i in 0..grid_n {
        let q0 = q_min + span * (i as f64) / (grid_n as f64);
        let (k, sse, active) = eval_onset(q0);
        if active >= 2 && sse < best_sse {
            best_sse = sse;
            best_q0 = q0;
            best_k = k;
            best_active = active;
        }
    }

    let step = span / (grid_n as f64);
    let mut lo = (best_q0 - step).max(q_min);
    let mut hi = (best_q0 + step).min(q_max);
    let phi = 0.618_033_988_749_894_9_f64;
    for _ in 0..40 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        let (_, sse1, a1) = eval_onset(m1);
        let (_, sse2, a2) = eval_onset(m2);
        let c1 = if a1 >= 2 { sse1 } else { f64::INFINITY };
        let c2 = if a2 >= 2 { sse2 } else { f64::INFINITY };
        if c1 < c2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let refined_q0 = 0.5 * (lo + hi);
    let (rk, rsse, ractive) = eval_onset(refined_q0);
    if ractive >= 2 && rsse <= best_sse {
        best_q0 = refined_q0;
        best_k = rk;
        best_sse = rsse;
        best_active = ractive;
    }

    let n = samples.len() as f64;
    let f_mean = samples.iter().map(|&(_, f)| f.max(0.0)).sum::<f64>() / n;
    let ss_tot: f64 = samples
        .iter()
        .map(|&(_, f)| {
            let d = f.max(0.0) - f_mean;
            d * d
        })
        .sum();
    let r_squared = if ss_tot > 0.0 {
        1.0 - best_sse / ss_tot
    } else {
        1.0
    };

    Ok(StericPmfFit {
        onset_m: best_q0,
        onset_stroke: best_q0 / scale.length_m,
        stiffness_npm: best_k,
        rmse_n: (best_sse / n).sqrt(),
        r_squared,
        active_samples: best_active,
    })
}

/// Fits a conservative cubic anharmonic steric wall `F(p) = k1 * p + k3 * p^3` (`k1 >= 0, k3 >= 0`)
/// matching `steric-sim`'s exact 2-variable NNLS + coarse-to-fine golden-section onset search.
pub fn fit_steric_pmf_anharmonic(
    samples: &[(f64, f64)],
    scale: StericUnitScale,
) -> Result<AnharmonicPmfFit, StericCalibrationError> {
    if samples.len() < 4 {
        return Err(StericCalibrationError::InsufficientSamples {
            got: samples.len(),
            min: 4,
        });
    }
    let mut q_min = f64::INFINITY;
    let mut q_max = f64::NEG_INFINITY;
    let mut f_max = 0.0_f64;
    for &(q, f) in samples {
        q_min = q_min.min(q);
        q_max = q_max.max(q);
        f_max = f_max.max(f);
    }
    if f_max <= 0.0 || (q_max - q_min).abs() < 1.0e-15 {
        return Err(StericCalibrationError::NoStericContact);
    }

    let l0 = scale.length_m.max(1.0e-15);
    let eval_onset = |q0: f64| -> (f64, f64, f64, usize) {
        let mut a11 = 0.0;
        let mut a13 = 0.0;
        let mut a33 = 0.0;
        let mut b1 = 0.0;
        let mut b3 = 0.0;
        let mut active = 0usize;
        for &(q, f) in samples {
            let x = ((q - q0) / l0).max(0.0);
            if x > 0.0 {
                let x2 = x * x;
                let x3 = x2 * x;
                let y = f.max(0.0) / f_max;
                a11 += x2;
                a13 += x2 * x2;
                a33 += x3 * x3;
                b1 += x * y;
                b3 += x3 * y;
                active += 1;
            }
        }
        if active < 2 || a11 <= 0.0 {
            return (0.0, 0.0, f64::INFINITY, active);
        }

        let eval_sse = |k1_h: f64, k3_h: f64| -> f64 {
            let mut sse = 0.0;
            for &(q, f) in samples {
                let x = ((q - q0) / l0).max(0.0);
                let pred = (k1_h * x + k3_h * x * x * x) * f_max;
                let err = pred - f.max(0.0);
                sse += err * err;
            }
            sse
        };

        let mut best_k1 = (b1 / a11).max(0.0);
        let mut best_k3 = 0.0_f64;
        let mut best_sse = eval_sse(best_k1, best_k3);

        if a33 > 0.0 {
            let k3_only = (b3 / a33).max(0.0);
            let sse_c = eval_sse(0.0, k3_only);
            if sse_c < best_sse {
                best_sse = sse_c;
                best_k1 = 0.0;
                best_k3 = k3_only;
            }
        }

        let det = a11 * a33 - a13 * a13;
        if det > 1.0e-18 * (a11 * a33).max(1.0e-30) {
            let k1_int = (a33 * b1 - a13 * b3) / det;
            let k3_int = (a11 * b3 - a13 * b1) / det;
            if k1_int >= 0.0 && k3_int >= 0.0 {
                let sse_int = eval_sse(k1_int, k3_int);
                if sse_int < best_sse {
                    best_sse = sse_int;
                    best_k1 = k1_int;
                    best_k3 = k3_int;
                }
            }
        }

        (best_k1 * f_max, best_k3 * f_max, best_sse, active)
    };

    let mut best_q0 = q_min;
    let mut best_k1_stroke = 0.0;
    let mut best_k3_stroke = 0.0;
    let mut best_sse = f64::INFINITY;
    let mut best_active = 0usize;

    let grid_n = 160usize;
    let span = q_max - q_min;
    for i in 0..grid_n {
        let q0 = q_min + span * (i as f64) / (grid_n as f64);
        let (k1_s, k3_s, sse, active) = eval_onset(q0);
        if active >= 3 && sse < best_sse {
            best_sse = sse;
            best_q0 = q0;
            best_k1_stroke = k1_s;
            best_k3_stroke = k3_s;
            best_active = active;
        }
    }

    let step = span / (grid_n as f64);
    let mut lo = (best_q0 - step).max(q_min);
    let mut hi = (best_q0 + step).min(q_max);
    let phi = 0.618_033_988_749_894_9_f64;
    for _ in 0..44 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        let (_, _, sse1, a1) = eval_onset(m1);
        let (_, _, sse2, a2) = eval_onset(m2);
        let c1 = if a1 >= 3 { sse1 } else { f64::INFINITY };
        let c2 = if a2 >= 3 { sse2 } else { f64::INFINITY };
        if c1 < c2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let refined_q0 = 0.5 * (lo + hi);
    let (rk1, rk3, rsse, ractive) = eval_onset(refined_q0);
    if ractive >= 3 && rsse <= best_sse {
        best_q0 = refined_q0;
        best_k1_stroke = rk1;
        best_k3_stroke = rk3;
        best_sse = rsse;
        best_active = ractive;
    }

    let stiffness_npm = best_k1_stroke / l0;
    let cubic_stiffness_npm3 = best_k3_stroke / (l0 * l0 * l0);
    let cubic_ratio_per_stroke2 = if best_k1_stroke > 1.0e-18 {
        best_k3_stroke / best_k1_stroke
    } else {
        0.0
    };

    let n = samples.len() as f64;
    let f_mean = samples.iter().map(|&(_, f)| f.max(0.0)).sum::<f64>() / n;
    let ss_tot: f64 = samples
        .iter()
        .map(|&(_, f)| {
            let d = f.max(0.0) - f_mean;
            d * d
        })
        .sum();
    let r_squared = if ss_tot > 0.0 {
        1.0 - best_sse / ss_tot
    } else {
        1.0
    };

    Ok(AnharmonicPmfFit {
        onset_m: best_q0,
        onset_stroke: best_q0 / l0,
        stiffness_npm,
        cubic_stiffness_npm3,
        cubic_ratio_per_stroke2,
        rmse_n: (best_sse / n).sqrt(),
        r_squared,
        active_samples: best_active,
    })
}

/// Tallies exact net non-bonded shifted-force LJ force (`eV/Å`) exerted BY all other parts ON `target_part`.
fn inter_part_lj_force_on_part(
    assembly: &Assembly,
    topo: &ForceFieldTopology,
    positions: &[DVec3],
    target_part: u16,
) -> DVec3 {
    let n = assembly.atoms.len().min(positions.len());
    let rc = topo.lj_cutoff;
    let rc2 = rc * rc;
    let mut grid = SpatialHash::with_capacity(rc, n / 4 + 1);
    for (j, (&p, a)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if a.part_id != target_part {
            grid.insert(j, p);
        }
    }

    let mut total_force = DVec3::ZERO;
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if ai.part_id != target_part {
            continue;
        }
        let sig_i = topo.lj_sigma.get(i).copied().unwrap_or(3.4);
        let eps_i = topo.lj_epsilon.get(i).copied().unwrap_or(0.004);
        grid.for_each_in_radius(pi, rc, |j| {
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
            let (_, du_dr) = shifted_force_lj(r, sigma, eps, rc);
            // Force on atom i due to j is +(pj - pi)/r * dU/dr (repulsive when dU/dr < 0 -> pushes away from j).
            total_force += (d / r) * du_dr;
        });
    }
    total_force
}

/// Tallies exact net non-bonded shifted-force LJ torque (`eV`) about `(axis_origin, axis_dir)` ON `target_part`.
fn inter_part_lj_torque_on_part(
    assembly: &Assembly,
    topo: &ForceFieldTopology,
    positions: &[DVec3],
    target_part: u16,
    axis_origin: DVec3,
    axis_dir: DVec3,
) -> f64 {
    let n = assembly.atoms.len().min(positions.len());
    let rc = topo.lj_cutoff;
    let rc2 = rc * rc;
    let mut grid = SpatialHash::with_capacity(rc, n / 4 + 1);
    for (j, (&p, a)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if a.part_id != target_part {
            grid.insert(j, p);
        }
    }

    let mut total_torque = 0.0_f64;
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if ai.part_id != target_part {
            continue;
        }
        let sig_i = topo.lj_sigma.get(i).copied().unwrap_or(3.4);
        let eps_i = topo.lj_epsilon.get(i).copied().unwrap_or(0.004);
        let mut f_i = DVec3::ZERO;
        grid.for_each_in_radius(pi, rc, |j| {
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
            let (_, du_dr) = shifted_force_lj(r, sigma, eps, rc);
            f_i += (d / r) * du_dr;
        });
        total_torque += (pi - axis_origin).cross(f_i).dot(axis_dir);
    }
    total_torque
}

fn fit_log_linear_ringdown(
    series: &[(f64, f64)],
    moving_mass_kg: f64,
    fallback_gamma: f64,
) -> (f64, f64, f64) {
    let nf = series.len() as f64;
    let t_mean = series.iter().map(|&(t, _)| t).sum::<f64>() / nf;
    let y_mean = series.iter().map(|&(_, v)| v.ln()).sum::<f64>() / nf;
    let mut s_tt = 0.0_f64;
    let mut s_ty = 0.0_f64;
    let mut s_yy = 0.0_f64;
    for &(t, v) in series {
        let dt_c = t - t_mean;
        let dy_c = v.ln() - y_mean;
        s_tt += dt_c * dt_c;
        s_ty += dt_c * dy_c;
        s_yy += dy_c * dy_c;
    }
    let slope = if s_tt > 1.0e-36 { s_ty / s_tt } else { 0.0 };
    let rate_inv_s = -slope;
    let gamma = if rate_inv_s > 0.0 {
        (moving_mass_kg * rate_inv_s).clamp(1.0e-15, 1.0e-10)
    } else {
        fallback_gamma
    };
    let intercept = y_mean - slope * t_mean;
    let mut sse_y = 0.0_f64;
    let mut sse_f = 0.0_f64;
    for &(t, v) in series {
        let y_pred = intercept + slope * t;
        let ey = v.ln() - y_pred;
        sse_y += ey * ey;
        let v_pred = y_pred.exp();
        let ef = gamma * (v - v_pred);
        sse_f += ef * ef;
    }
    let r2 = if s_yy > 1.0e-18 && rate_inv_s > 0.0 {
        (1.0 - sse_y / s_yy).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (gamma, (sse_f / nf).sqrt(), r2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steric_pmf_fit_recovers_exact_linear_contact_and_json_schema() {
        let scale = StericUnitScale::diamond_nm();
        let samples: Vec<(f64, f64)> = (0..32)
            .map(|i| {
                let q = (i as f64) * 5.0e-12;
                let f = 120.0 * (q - 6.0e-11).max(0.0);
                (q, f)
            })
            .collect();
        let fit = fit_steric_pmf(&samples, scale).expect("pmf fit");
        assert!((fit.stiffness_npm - 120.0).abs() < 1.5);
        assert!((fit.onset_m - 6.0e-11).abs() < 2.0e-12);
        assert!(fit.r_squared > 0.999);
    }

    #[test]
    fn calibrate_steric_cell_with_delta_includes_inter_part_residual_and_provenance() {
        use eutactic_core::{Atom, AtomFlags, BondOrder, Hybridization, PartMeta};

        let mut asm = Assembly::new("two-part-ch-contact");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Anvil".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Slider".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: false,
        });

        let add_ch4 = |asm: &mut Assembly, center: DVec3, part_id: u16, frozen: bool| {
            let base = asm.atoms.len();
            let mut c = Atom::new(
                [center.x, center.y, center.z],
                Element::C,
                Hybridization::Sp3,
                part_id,
                (base + 1) as u32,
            );
            if frozen {
                c.flags = AtomFlags::FROZEN;
            }
            asm.atoms.push(c);
            let dirs = [
                DVec3::new(1.0, 1.0, 1.0).normalize() * 1.09,
                DVec3::new(1.0, -1.0, -1.0).normalize() * 1.09,
                DVec3::new(-1.0, 1.0, -1.0).normalize() * 1.09,
                DVec3::new(-1.0, -1.0, 1.0).normalize() * 1.09,
            ];
            for (k, d) in dirs.iter().enumerate() {
                let p = center + *d;
                let mut h = Atom::new(
                    [p.x, p.y, p.z],
                    Element::H,
                    Hybridization::Terminal,
                    part_id,
                    (base + k + 2) as u32,
                );
                if frozen {
                    h.flags = AtomFlags::FROZEN;
                }
                let h_idx = asm.atoms.len();
                h.add_bond(base, BondOrder::Single);
                asm.atoms[base].add_bond(h_idx, BondOrder::Single);
                asm.atoms.push(h);
            }
        };

        add_ch4(&mut asm, DVec3::new(0.0, 0.0, 0.0), 0, true);
        add_ch4(&mut asm, DVec3::new(5.2, 0.0, 0.0), 1, false);
        asm.mates.push(KinematicMate::Prismatic {
            name: "Compression Stroke".to_string(),
            part_id: 1,
            axis_dir: DVec3::NEG_X,
            offset_angstrom: 0.0,
            min_angstrom: 0.0,
            max_angstrom: 2.3,
        });

        let cfg = StericCalibrationConfig {
            name: "test-delta-cell".to_string(),
            samples: 12,
            relax_steps: 0,
            ..StericCalibrationConfig::default()
        };
        let rep_uff = calibrate_steric_cell(&asm, 0, &cfg).expect("UFF calibration");
        assert!(rep_uff.material.anharmonic_pmf_fit.is_some());
        let json_uff = rep_uff.to_steric_json().expect("steric UFF JSON");
        assert!(json_uff.contains("anharmonic_pmf_fit"));
        assert!(json_uff.contains("steric_cubic_stiffness_npm3"));

        #[cfg(feature = "bundled-airebo")]
        {
            let delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1()
                .expect("bundled two-scale delta potential must load");
            let rep_delta =
                calibrate_steric_cell_with_delta(&asm, 0, &cfg, &delta).expect("Delta calibration");

            assert!(rep_delta.material.source.contains(&delta.metadata.name));
            assert!(rep_delta.peak_force_n > 0.0);
            assert!(
                (rep_delta.peak_force_n - rep_uff.peak_force_n).abs() > 1e-13,
                "delta inter-part residual must measurably shift steric contact force"
            );
            let json = rep_delta.to_steric_json().expect("steric JSON");
            assert!(json.contains("steric_stiffness_npm"));
            assert!(json.contains("anharmonic_pmf_fit"));
        }
    }

    #[test]
    fn ringdown_ols_and_mems_flexure_schema_match_steric() {
        let m_kg = 4.0e-24_f64;
        let gamma_true = 2.5e-13_f64;
        let rate = gamma_true / m_kg;
        let v0 = 80.0_f64;
        let series: Vec<(f64, f64)> = (0..12)
            .map(|i| {
                let t = (i as f64) * 5.0e-13;
                (t, v0 * (-rate * t).exp())
            })
            .collect();
        let (gamma_fit, rmse_n, r2) = fit_log_linear_ringdown(&series, m_kg, 1.0e-14);
        assert!(
            ((gamma_fit - gamma_true) / gamma_true).abs() < 1e-10,
            "OLS ringdown must recover exact gamma: got {gamma_fit:.6e} vs {gamma_true:.6e}"
        );
        assert!(r2 > 0.999_999, "expected R^2 ~ 1.0, got {r2}");
        assert!(rmse_n < 1e-20, "expected ~0 force RMSE, got {rmse_n:.3e}");

        let regime = StericRegime::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 1.2e-7,
            flexure_stiffness_npm: 4.5,
            flexure_rest_stroke: 0.25,
            flexure_beam_width_um: 2.0,
            flexure_beam_length_um: 80.0,
        };
        let r_json = serde_json::to_string(&regime).expect("serialize MemsFlexure");
        assert!(r_json.contains("\"MemsFlexure\""));
        assert!(r_json.contains("flexure_beam_length_um"));

        let incline = InclineFrictionFit {
            static_mu: 0.14,
            kinetic_mu: 0.11,
            sleeve_preload_n: 1.5e-9,
            static_rmse_n: 2.0e-11,
            kinetic_rmse_n: 1.5e-11,
            static_r_squared: 0.98,
            kinetic_r_squared: 0.97,
            sample_count: 16,
        };
        let i_json = serde_json::to_string(&incline).expect("serialize InclineFrictionFit");
        assert!(i_json.contains("sleeve_preload_n"));
        let decoded: InclineFrictionFit =
            serde_json::from_str(&i_json).expect("deserialize InclineFrictionFit");
        assert_eq!(decoded.sample_count, 16);
    }
}

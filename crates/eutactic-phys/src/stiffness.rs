//! General numerical `6×6` Cartesian stiffness/compliance tensor and 300 K equipartition
//! thermal positional & angular jitter probe for any [`Assembly`] or declarative recipe.
//!
//! Uses central-difference 6-DOF rigid perturbations (`±δx, ±δy, ±δz, ±δθx, ±δθy, ±δθz`) on a
//! target part about its center of mass with constrained FIRE relaxation of all remaining mobile
//! atoms, returning SI tensors directly compatible with
//! [`crate::BoundarySpringCalibration::from_stiffness_6x6`].

use eutactic_core::{Assembly, AtomFlags, Element};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::delta_mlp::{
    DeltaPotentialError, TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta,
};
use crate::fire::{FireConfig, evaluate_forces, relax_fire_cpu, relax_fire_cpu_with_delta};
use crate::forcefield::ForceFieldTopology;
use crate::steric_bridge::{AMU_TO_KG, EV_PER_ANGSTROM_TO_NEWTON};
use crate::stewart_ik::BOLTZMANN_J_PER_K;

/// Conversion from `eV / Å²` to SI `N / m` (`e / 1e-20`).
const EV_PER_A2_TO_NPM: f64 = 16.021_766_34;
/// Conversion from `eV` (torque) to SI `N·m`.
const EV_TO_NM: f64 = 1.602_176_634e-19;
/// Threshold below which a translational stiffness diagonal is treated as an unconstrained free DOF (`N/m`).
const FREE_TRANS_STIFFNESS_FLOOR_NPM: f64 = 1.0e-3;
/// Threshold below which a rotational stiffness diagonal is treated as an unconstrained free DOF (`N·m/rad`).
const FREE_ROT_STIFFNESS_FLOOR_NM_PER_RAD: f64 = 1.0e-22;

/// Errors returned by the general `6×6` part stiffness probe.
#[derive(Debug, Error)]
pub enum StiffnessProbeError {
    /// Requested part ID has no atoms in the assembly.
    #[error("Assembly contains no atoms belonging to part ID {0}.")]
    MissingPart(u16),
    /// Two-scale Δ-potential evaluation error.
    #[error("Delta potential evaluation failed during stiffness probe: {0}")]
    DeltaPotential(#[from] DeltaPotentialError),
}

/// Configuration for central-difference `6×6` tangent stiffness extraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StiffnessProbeConfig {
    /// Translational finite-difference step `δx, δy, δz` in Ångströms (default `0.02 Å`).
    pub disp_angstrom: f64,
    /// Rotational finite-difference step `δθx, δθy, δθz` in radians (default `0.004 rad`).
    pub rot_rad: f64,
    /// Constrained FIRE relaxation steps on non-target mobile atoms per perturbation (`0` = rigid; default `35`).
    pub relax_steps: usize,
    /// Bath temperature in Kelvin for 300 K equipartition RMS jitter (default `300.0`).
    pub temp_k: f64,
}

impl Default for StiffnessProbeConfig {
    fn default() -> Self {
        Self {
            disp_angstrom: 0.02,
            rot_rad: 0.004,
            relax_steps: 35,
            temp_k: 300.0,
        }
    }
}

/// Empirically measured `6×6` Cartesian stiffness/compliance tensor and thermal jitter for a part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartStiffnessReport {
    /// Target subassembly ID.
    pub part_id: u16,
    /// Plain-language subassembly name.
    pub part_name: String,
    /// Center-of-mass pivot in Ångströms about which rotations & torques are evaluated.
    pub pivot_angstrom: [f64; 3],
    /// Bath temperature in Kelvin used for equipartition thermal jitter.
    pub temp_k: f64,
    /// Force model label (`"UFF Baseline"` or Δ-NN name).
    pub model_label: String,
    /// Symmetrized `6×6` SI stiffness tensor (`[Fx, Fy, Fz, τx, τy, τz]` per `[m, m, m, rad, rad, rad]`).
    pub stiffness_6x6: [[f64; 6]; 6],
    /// `6×6` compliance tensor over constrained DOFs (`C = K_constrained⁻¹`, `0` on free DOFs).
    pub compliance_6x6: [[f64; 6]; 6],
    /// Relative asymmetry `||K - K^T||_F / max(||K||_F, 1e-30)` diagnosing convergence quality.
    pub asymmetry_ratio: f64,
    /// Diagonal translational stiffness `[Kxx, Kyy, Kzz]` in SI `N/m`.
    pub translational_stiffness_npm: [f64; 3],
    /// Diagonal rotational stiffness `[Krx, Kry, Krz]` in SI `N·m/rad`.
    pub rotational_stiffness_nm_per_rad: [f64; 3],
    /// Flags marking unconstrained kinematic free DOFs (e.g. a bearing's spin axis).
    pub free_dofs: [bool; 6],
    /// Flags marking constrained DOFs with non-positive compliance diagonal (unstable/saddle mode).
    #[serde(default)]
    pub unstable_dofs: [bool; 6],
    /// Number of constrained elastic DOFs (`0..=6`).
    pub constrained_dof_count: usize,
    /// Per-axis 300 K equipartition positional RMS jitter `[σx, σy, σz]` in `nm` (`0.0` for free DOFs).
    pub rms_jitter_xyz_nm: [f64; 3],
    /// Combined 3D positional RMS thermal jitter across constrained axes in `nm`.
    pub rms_jitter_3d_nm: f64,
    /// Per-axis 300 K equipartition angular RMS jitter `[σθx, σθy, σθz]` in milliradians (`mrad`).
    pub rms_angular_jitter_mrad: [f64; 3],
}

/// Measures the `6×6` Cartesian stiffness tensor and 300 K thermal jitter of `target_part` using UFF.
pub fn compute_part_stiffness_6x6(
    assembly: &Assembly,
    target_part: u16,
    cfg: &StiffnessProbeConfig,
) -> Result<PartStiffnessReport, StiffnessProbeError> {
    compute_part_stiffness_inner(assembly, target_part, cfg, None)
}

/// Measures the `6×6` Cartesian stiffness tensor and 300 K thermal jitter of `target_part`
/// combining UFF with [`TwoScaleDeltaPotential`].
pub fn compute_part_stiffness_6x6_with_delta(
    assembly: &Assembly,
    target_part: u16,
    cfg: &StiffnessProbeConfig,
    delta: &TwoScaleDeltaPotential,
) -> Result<PartStiffnessReport, StiffnessProbeError> {
    compute_part_stiffness_inner(assembly, target_part, cfg, Some(delta))
}

fn compute_part_stiffness_inner(
    assembly: &Assembly,
    target_part: u16,
    cfg: &StiffnessProbeConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<PartStiffnessReport, StiffnessProbeError> {
    let base_pos = assembly.posed_positions();
    let mut target_indices = Vec::new();
    let mut mass_sum = 0.0_f64;
    let mut com_sum = DVec3::ZERO;

    for (idx, (atom, &p)) in assembly.atoms.iter().zip(base_pos.iter()).enumerate() {
        if atom.part_id == target_part {
            let m = atom.element.mass_amu();
            mass_sum += m;
            com_sum += p * m;
            target_indices.push(idx);
        }
    }
    if target_indices.is_empty() || mass_sum <= 0.0 {
        return Err(StiffnessProbeError::MissingPart(target_part));
    }
    let pivot = com_sum / mass_sum;

    // Topology for constrained relaxation (target_part pinned as a rigid handle).
    let relax_topo = ForceFieldTopology::from_assembly(assembly, &[target_part]);
    // Topology for exact external-wrench readout (target_part unfrozen so forces are not zeroed).
    let mut eval_topo = ForceFieldTopology::from_assembly(assembly, &[]);
    for &idx in &target_indices {
        if let Some(f) = eval_topo.frozen.get_mut(idx) {
            *f = false;
        }
    }

    let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = assembly.atoms.iter().map(|a| a.part_id).collect();
    let fire_cfg = FireConfig {
        max_steps: cfg.relax_steps,
        force_tol_ev_a: 0.01,
        ..FireConfig::default()
    };

    // Optional baseline relaxation of surrounding flexible structure at zero perturbation.
    let eq_pos = if cfg.relax_steps > 0 {
        if let Some(d) = delta {
            relax_fire_cpu_with_delta(&relax_topo, &base_pos, &elements, &part_ids, d, &fire_cfg)?
                .positions
        } else {
            relax_fire_cpu(&relax_topo, &base_pos, &fire_cfg).positions
        }
    } else {
        base_pos
    };

    let dx = cfg.disp_angstrom.clamp(1e-4, 0.25);
    let dtheta = cfg.rot_rad.clamp(1e-5, 0.05);

    let eval_wrench = |dof: usize, sign: f64| -> Result<[f64; 6], StiffnessProbeError> {
        let mut pos = eq_pos.clone();
        let mut shifted_pivot = pivot;
        match dof {
            0 => {
                let shift = DVec3::new(sign * dx, 0.0, 0.0);
                shifted_pivot += shift;
                for &idx in &target_indices {
                    pos[idx] += shift;
                }
            }
            1 => {
                let shift = DVec3::new(0.0, sign * dx, 0.0);
                shifted_pivot += shift;
                for &idx in &target_indices {
                    pos[idx] += shift;
                }
            }
            2 => {
                let shift = DVec3::new(0.0, 0.0, sign * dx);
                shifted_pivot += shift;
                for &idx in &target_indices {
                    pos[idx] += shift;
                }
            }
            3 => {
                let q = DQuat::from_rotation_x(sign * dtheta);
                for &idx in &target_indices {
                    pos[idx] = pivot + q * (pos[idx] - pivot);
                }
            }
            4 => {
                let q = DQuat::from_rotation_y(sign * dtheta);
                for &idx in &target_indices {
                    pos[idx] = pivot + q * (pos[idx] - pivot);
                }
            }
            _ => {
                let q = DQuat::from_rotation_z(sign * dtheta);
                for &idx in &target_indices {
                    pos[idx] = pivot + q * (pos[idx] - pivot);
                }
            }
        }

        if cfg.relax_steps > 0 {
            pos = if let Some(d) = delta {
                relax_fire_cpu_with_delta(&relax_topo, &pos, &elements, &part_ids, d, &fire_cfg)?
                    .positions
            } else {
                relax_fire_cpu(&relax_topo, &pos, &fire_cfg).positions
            };
        }

        let forces = if let Some(d) = delta {
            evaluate_forces_with_two_scale_delta(&eval_topo, &pos, &elements, &part_ids, d)?.forces
        } else {
            evaluate_forces(&eval_topo, &pos).forces
        };

        // Internal forces within rigid `target_part` cancel identically by Newton's 3rd law,
        // leaving the exact external net force (`eV/Å`) and net torque (`eV`) about `pivot`.
        let mut f_net = DVec3::ZERO;
        let mut t_net = DVec3::ZERO;
        for &idx in &target_indices {
            let fi = forces.get(idx).copied().unwrap_or(DVec3::ZERO);
            let rel = pos[idx] - shifted_pivot;
            f_net += fi;
            t_net += rel.cross(fi);
        }
        Ok([f_net.x, f_net.y, f_net.z, t_net.x, t_net.y, t_net.z])
    };

    // Evaluate all 12 independent ±DOF perturbations in parallel on native multi-core CPUs.
    let jobs: [(usize, f64); 12] = [
        (0, 1.0),
        (0, -1.0),
        (1, 1.0),
        (1, -1.0),
        (2, 1.0),
        (2, -1.0),
        (3, 1.0),
        (3, -1.0),
        (4, 1.0),
        (4, -1.0),
        (5, 1.0),
        (5, -1.0),
    ];
    #[cfg(not(target_arch = "wasm32"))]
    let wrenches: Vec<[f64; 6]> = {
        use rayon::prelude::*;
        jobs.par_iter()
            .map(|&(dof, sign)| eval_wrench(dof, sign))
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let wrenches: Vec<[f64; 6]> = jobs
        .iter()
        .map(|&(dof, sign)| eval_wrench(dof, sign))
        .collect::<Result<Vec<_>, _>>()?;

    let mut k_raw = [[0.0_f64; 6]; 6];
    for col in 0..6 {
        let w_plus = wrenches[col * 2];
        let w_minus = wrenches[col * 2 + 1];
        let step = if col < 3 { dx } else { dtheta };
        for (row, k_row) in k_raw.iter_mut().enumerate() {
            let deriv = -(w_plus[row] - w_minus[row]) / (2.0 * step);
            // Convert raw `(eV/Å, eV)` per `(Å, rad)` into SI `(N, N·m)` per `(m, rad)`.
            let si_val = match (row < 3, col < 3) {
                (true, true) => deriv * EV_PER_A2_TO_NPM,
                (true, false) | (false, true) => deriv * EV_PER_ANGSTROM_TO_NEWTON,
                (false, false) => deriv * EV_TO_NM,
            };
            k_row[col] = si_val;
        }
    }

    // Measure asymmetry diagnostic in dimensionless normalized coordinates before symmetrizing.
    let mut k_sym = [[0.0_f64; 6]; 6];
    let mut asym_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;
    let scale_w = [1.0, 1.0, 1.0, 1.0e9, 1.0e9, 1.0e9];
    for r in 0..6 {
        for c in 0..6 {
            k_sym[r][c] = 0.5 * (k_raw[r][c] + k_raw[c][r]);
            let d = (k_raw[r][c] - k_raw[c][r]) * scale_w[r] * scale_w[c];
            let s = k_sym[r][c] * scale_w[r] * scale_w[c];
            asym_sq += d * d;
            norm_sq += s * s;
        }
    }
    let asymmetry_ratio = if norm_sq > 0.0 {
        (asym_sq / norm_sq).sqrt()
    } else {
        0.0
    };

    // Identify constrained vs. unconstrained (free-sliding/spinning) DOFs.
    let mut free_dofs = [false; 6];
    let mut constrained_indices = Vec::with_capacity(6);
    for dof in 0..6 {
        let floor = if dof < 3 {
            FREE_TRANS_STIFFNESS_FLOOR_NPM
        } else {
            FREE_ROT_STIFFNESS_FLOOR_NM_PER_RAD
        };
        if k_sym[dof][dof] < floor {
            free_dofs[dof] = true;
        } else {
            constrained_indices.push(dof);
        }
    }

    let compliance_6x6 = invert_constrained_submatrix(&k_sym, &constrained_indices);
    let kbt = BOLTZMANN_J_PER_K * cfg.temp_k.max(0.0);

    let mut rms_jitter_xyz_nm = [0.0_f64; 3];
    let mut unstable_dofs = [false; 6];
    let mut var_3d_m2 = 0.0_f64;
    for i in 0..3 {
        if !free_dofs[i] {
            if compliance_6x6[i][i] > 0.0 {
                let var = kbt * compliance_6x6[i][i];
                rms_jitter_xyz_nm[i] = var.sqrt() * 1.0e9;
                var_3d_m2 += var;
            } else {
                unstable_dofs[i] = true;
            }
        }
    }
    let rms_jitter_3d_nm = var_3d_m2.sqrt() * 1.0e9;

    let mut rms_angular_jitter_mrad = [0.0_f64; 3];
    for (i, slot) in rms_angular_jitter_mrad.iter_mut().enumerate() {
        let dof = i + 3;
        if !free_dofs[dof] {
            if compliance_6x6[dof][dof] > 0.0 {
                *slot = (kbt * compliance_6x6[dof][dof]).sqrt() * 1.0e3;
            } else {
                unstable_dofs[dof] = true;
            }
        }
    }

    let model_label = match delta {
        Some(d) => format!("Two-Scale Δ-NN ({})", d.metadata.name),
        None => "UFF Baseline".to_string(),
    };

    Ok(PartStiffnessReport {
        part_id: target_part,
        part_name: assembly.part_name(target_part).to_string(),
        pivot_angstrom: [pivot.x, pivot.y, pivot.z],
        temp_k: cfg.temp_k,
        model_label,
        stiffness_6x6: k_sym,
        compliance_6x6,
        asymmetry_ratio,
        translational_stiffness_npm: [k_sym[0][0], k_sym[1][1], k_sym[2][2]],
        rotational_stiffness_nm_per_rad: [k_sym[3][3], k_sym[4][4], k_sym[5][5]],
        free_dofs,
        unstable_dofs,
        constrained_dof_count: constrained_indices.len(),
        rms_jitter_xyz_nm,
        rms_jitter_3d_nm,
        rms_angular_jitter_mrad,
    })
}

/// Inverts the principal submatrix indexed by `active` via diagonally-equilibrated Gauss-Jordan
/// elimination, leaving unconstrained rows/columns as `0.0`.
fn invert_constrained_submatrix(k: &[[f64; 6]; 6], active: &[usize]) -> [[f64; 6]; 6] {
    let m = active.len();
    let mut out = [[0.0_f64; 6]; 6];
    if m == 0 {
        return out;
    }

    // Symmetrically equilibrate by `1 / sqrt(diag)` so translational (`N/m`) and rotational
    // (`N·m/rad ~ 1e-18`) blocks are both O(1) during pivoting.
    let mut d_inv_sqrt = vec![1.0_f64; m];
    for (a, &idx) in active.iter().enumerate() {
        d_inv_sqrt[a] = 1.0 / k[idx][idx].abs().max(1.0e-30).sqrt();
    }

    let mut aug = vec![vec![0.0_f64; 2 * m]; m];
    for (r, &ir) in active.iter().enumerate() {
        for (c, &ic) in active.iter().enumerate() {
            aug[r][c] = k[ir][ic] * d_inv_sqrt[r] * d_inv_sqrt[c];
        }
        aug[r][m + r] = 1.0;
    }

    for col in 0..m {
        let mut piv_row = col;
        let mut piv_val = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val < 1.0e-10 {
            // Singular or near-singular coupled mode: fall back to diagonal inverse.
            for &idx in active {
                if k[idx][idx] > 0.0 {
                    out[idx][idx] = 1.0 / k[idx][idx];
                }
            }
            return out;
        }
        if piv_row != col {
            aug.swap(piv_row, col);
        }
        let diag = aug[col][col];
        for v in &mut aug[col] {
            *v /= diag;
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor == 0.0 {
                continue;
            }
            let piv_snapshot = aug[col].clone();
            for (dst, &src) in aug[r].iter_mut().zip(piv_snapshot.iter()) {
                *dst -= factor * src;
            }
        }
    }

    for (r, &ir) in active.iter().enumerate() {
        for (c, &ic) in active.iter().enumerate() {
            out[ir][ic] = aug[r][m + c] * d_inv_sqrt[r] * d_inv_sqrt[c];
        }
    }
    out
}

/// Maximum number of covalent elastic normal modes retained per deformable part.
pub const MAX_MODAL_MODES: usize = 6;

/// Provenance tracking for elastic compliance parameters (`CompliantFlexure` and `ModalPartBasis`),
/// distinguishing atomistically verified values from hand-typed placeholders.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplianceCalibrationSource {
    /// Authored manually in a recipe or preset without atomistic FIRE verification.
    #[default]
    HandTyped,
    /// Auto-calibrated directly from real atomic coordinates via constrained FIRE probe (`UFF`).
    CalibratedUff,
    /// Auto-calibrated directly from real atomic coordinates via constrained FIRE probe (`Two-Scale Δ-NN`).
    CalibratedDeltaNn {
        /// Human-readable Δ-NN model name (e.g. `"AIREBO C/H"` or `"ORB3-D3 Hetero-9"`).
        model_label: String,
    },
}

impl ComplianceCalibrationSource {
    /// Returns `true` when calibrated from real atomic coordinates (UFF or Δ-NN).
    #[must_use]
    pub const fn is_calibrated(&self) -> bool {
        !matches!(self, Self::HandTyped)
    }

    /// Plain-language badge label for `Machine Sim` and CLI reports.
    #[must_use]
    pub fn badge_label(&self) -> String {
        match self {
            Self::HandTyped => "Hand-Typed".to_string(),
            Self::CalibratedUff => "Calibrated (UFF)".to_string(),
            Self::CalibratedDeltaNn { model_label } => {
                let lower = model_label.to_ascii_lowercase();
                if lower.contains("airebo") {
                    "Calibrated (AIREBO Δ-NN)".to_string()
                } else if lower.contains("orb3") || lower.contains("orb") {
                    "Calibrated (ORB3-D3 Δ-NN)".to_string()
                } else {
                    "Calibrated (Δ-NN)".to_string()
                }
            }
        }
    }
}

/// Automatically selects the bundled [`TwoScaleDeltaPotential`] covering every chemical element in
/// `assembly` (`AIREBO C/H` for pure hydrocarbon assemblies, `ORB3-D3 Hetero-9` for heteroatomic
/// `C/H/Si/Ge/N/O/F/S/Cl` assemblies, or `None` for UFF fallback).
#[must_use]
pub fn select_bundled_delta_for_assembly(assembly: &Assembly) -> Option<TwoScaleDeltaPotential> {
    let mut only_ch = true;
    let mut all_hetero9 = true;
    for atom in &assembly.atoms {
        match atom.element {
            Element::C | Element::H => {}
            Element::Si
            | Element::Ge
            | Element::N
            | Element::O
            | Element::F
            | Element::S
            | Element::Cl => {
                only_ch = false;
            }
            _ => {
                only_ch = false;
                all_hetero9 = false;
            }
        }
    }
    if only_ch {
        #[cfg(feature = "bundled-airebo")]
        if let Ok(d) = TwoScaleDeltaPotential::bundled_airebo_ch_v1() {
            return Some(d);
        }
    }
    if all_hetero9 {
        #[cfg(feature = "bundled-dft-hetero")]
        if let Ok(d) = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2() {
            return Some(d);
        }
    }
    None
}

/// Configuration for the 4-point symmetric FIRE axis compliance probe (`U = ½ k₂ q² + ¼ k₄ q⁴`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlexureProbeConfig {
    /// Small linear probe deflection `q₁` (`Å`, default `0.06 Å`).
    pub small_disp_a: f64,
    /// Large linear probe deflection `q₂` (`Å`, default `0.45 Å`) for anharmonic cubic `k₄`.
    pub large_disp_a: f64,
    /// Small angular probe deflection `θ₁` (`rad`, default `0.005 rad`).
    pub small_rot_rad: f64,
    /// Large angular probe deflection `θ₂` (`rad`, default `0.045 rad`).
    pub large_rot_rad: f64,
    /// Constrained FIRE relaxation steps on non-handle mobile atoms per probe (default `90`).
    pub relax_steps: usize,
    /// Light nanomechanical phonon damping ratio `ζ` used to derive recommended drag (default `0.025`).
    pub damping_ratio: f64,
    /// Bath temperature (`K`) for 300 K equipartition RMS deflection readout (default `300.0`).
    pub temp_k: f64,
}

impl Default for FlexureProbeConfig {
    fn default() -> Self {
        Self {
            small_disp_a: 0.12,
            large_disp_a: 0.45,
            small_rot_rad: 0.008,
            large_rot_rad: 0.045,
            relax_steps: 220,
            damping_ratio: 0.025,
            temp_k: 300.0,
        }
    }
}

/// Auto-calibrated linear + quartic compliance report along a flexure's physical motion axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlexureAxisCalibration {
    /// Target part ID calibrated.
    pub part_id: u16,
    /// `true` for angular flexure (`N·m/rad`, `N·m/rad³`), `false` for linear (`N/m`, `N/m³`).
    pub is_rotational: bool,
    /// Fitted harmonic stiffness `k₂` (`N·m/rad` or `N/m`).
    pub stiffness_si: f64,
    /// Fitted anharmonic quartic stiffening `k₄` (`N·m/rad³` or `N/m³`, `>= 0.0`).
    pub cubic_stiffness_si: f64,
    /// Recommended light phonon viscous drag `c = 2 ζ √(k₂ m_eff)` (`N·m·s/rad` or `N·s/m`).
    pub recommended_drag_si: f64,
    /// Effective handle inertia (`kg·m²` if rotational, `kg` if linear).
    pub effective_inertia_si: f64,
    /// Natural small-amplitude resonant frequency `f₀ = √(k₂ / m_eff) / (2π)` (`GHz`).
    pub resonant_freq_ghz: f64,
    /// 300 K equipartition RMS deflection (`rad` if rotational, `m` if linear).
    pub thermal_rms_si: f64,
    /// Number of handle atoms driven during the probe.
    pub handle_atom_count: usize,
    /// Provenance source (`CalibratedUff` or `CalibratedDeltaNn`).
    pub calibration_source: ComplianceCalibrationSource,
}

/// Measures exact linear (`k₂`) and anharmonic cubic (`k₄`) restoring stiffness along a flexure's
/// physical axis using UFF (`±q₁, ±q₂` symmetric constrained FIRE relaxation).
pub fn probe_flexure_axis_compliance(
    assembly: &Assembly,
    part_id: u16,
    axis_origin_a: [f64; 3],
    axis_dir: [f64; 3],
    is_rotational: bool,
    cfg: &FlexureProbeConfig,
) -> Result<FlexureAxisCalibration, StiffnessProbeError> {
    probe_flexure_axis_inner(
        assembly,
        part_id,
        axis_origin_a,
        axis_dir,
        is_rotational,
        cfg,
        None,
    )
}

/// Measures exact linear (`k₂`) and anharmonic cubic (`k₄`) restoring stiffness along a flexure's
/// physical axis using UFF + [`TwoScaleDeltaPotential`].
pub fn probe_flexure_axis_compliance_with_delta(
    assembly: &Assembly,
    part_id: u16,
    axis_origin_a: [f64; 3],
    axis_dir: [f64; 3],
    is_rotational: bool,
    cfg: &FlexureProbeConfig,
    delta: &TwoScaleDeltaPotential,
) -> Result<FlexureAxisCalibration, StiffnessProbeError> {
    probe_flexure_axis_inner(
        assembly,
        part_id,
        axis_origin_a,
        axis_dir,
        is_rotational,
        cfg,
        Some(delta),
    )
}

fn probe_flexure_axis_inner(
    assembly: &Assembly,
    part_id: u16,
    axis_origin_a: [f64; 3],
    axis_dir: [f64; 3],
    is_rotational: bool,
    cfg: &FlexureProbeConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<FlexureAxisCalibration, StiffnessProbeError> {
    let base_pos = assembly.posed_positions();
    let mut frozen_in_part = Vec::new();
    let mut mobile_in_part = Vec::new();
    for (idx, atom) in assembly.atoms.iter().enumerate() {
        if atom.part_id != part_id {
            continue;
        }
        if atom.flags.contains(AtomFlags::FROZEN) {
            frozen_in_part.push(idx);
        } else {
            mobile_in_part.push(idx);
        }
    }
    if mobile_in_part.is_empty() && frozen_in_part.is_empty() {
        return Err(StiffnessProbeError::MissingPart(part_id));
    }

    let mut s_anc_max = f64::NEG_INFINITY;
    let mut s_handle_min = f64::INFINITY;
    let mut warm_span: Option<(DVec3, DVec3, f64, f64)> = None;
    let mut is_handle = vec![false; assembly.atoms.len()];

    // Automatic handle partitioning:
    // - Multi-part flexure (`frozen_in_part` empty): all atoms of `part_id` act as the rigid handle.
    // - Monolithic single-part flexure (contains both frozen anchor & mobile compliant blade):
    //   select the end-effector tip block (outermost 22% of span away from the frozen anchor)
    //   as the driven handle while the intermediate leaf blade relaxes freely under FIRE.
    let handle_indices: Vec<usize> = if frozen_in_part.is_empty() {
        mobile_in_part
    } else if mobile_in_part.is_empty() {
        return Err(StiffnessProbeError::MissingPart(part_id));
    } else {
        let mut c_anchor = DVec3::ZERO;
        for &i in &frozen_in_part {
            c_anchor += base_pos[i];
        }
        c_anchor /= frozen_in_part.len() as f64;
        let mut far_p = c_anchor;
        let mut far_d2 = -1.0_f64;
        for &i in &mobile_in_part {
            let d2 = base_pos[i].distance_squared(c_anchor);
            if d2 > far_d2 {
                far_d2 = d2;
                far_p = base_pos[i];
            }
        }
        let span_hat = (far_p - c_anchor).normalize_or(DVec3::X);
        for &i in &frozen_in_part {
            s_anc_max = s_anc_max.max((base_pos[i] - c_anchor).dot(span_hat));
        }
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for &i in &mobile_in_part {
            let s = (base_pos[i] - c_anchor).dot(span_hat);
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
        let cutoff = s_min + 0.78 * (s_max - s_min);
        let mut tip: Vec<usize> = mobile_in_part
            .iter()
            .copied()
            .filter(|&i| (base_pos[i] - c_anchor).dot(span_hat) >= cutoff)
            .collect();
        if tip.is_empty() {
            tip.push(mobile_in_part[mobile_in_part.len() - 1]);
        }
        for &i in &tip {
            s_handle_min = s_handle_min.min((base_pos[i] - c_anchor).dot(span_hat));
        }
        if s_handle_min > s_anc_max + 0.5 {
            warm_span = Some((c_anchor, span_hat, s_anc_max, s_handle_min));
        }
        tip
    };
    for &i in &handle_indices {
        is_handle[i] = true;
    }

    let axis = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
    let origin = DVec3::from_array(axis_origin_a);
    let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = assembly.atoms.iter().map(|a| a.part_id).collect();

    // Constrained relaxation topology: pin handle atoms + existing frozen anchors, relax compliant web.
    // Use uniform effective mass (`12.0 amu`, standard Bitzek/Guénolé static FIRE preconditioning)
    // so light H passivants do not choke or destabilize the timestep relative to C/Si/Ge backbones.
    let mut relax_topo = ForceFieldTopology::from_assembly(assembly, &[]);
    for i in 0..relax_topo.atom_count {
        if let Some(im) = relax_topo.inv_mass.get_mut(i)
            && !relax_topo.frozen.get(i).copied().unwrap_or(false)
        {
            *im = 1.0 / 12.0;
        }
    }
    for &idx in &handle_indices {
        if let Some(f) = relax_topo.frozen.get_mut(idx) {
            *f = true;
        }
        if let Some(im) = relax_topo.inv_mass.get_mut(idx) {
            *im = 0.0;
        }
    }
    // Evaluation topology: unfreeze handle atoms so exact restoring forces are not zeroed.
    let mut eval_topo = ForceFieldTopology::from_assembly(assembly, &[]);
    for &idx in &handle_indices {
        if let Some(f) = eval_topo.frozen.get_mut(idx) {
            *f = false;
        }
        if let Some(im) = eval_topo.inv_mass.get_mut(idx) {
            *im = 1.0 / elements[idx].mass_amu().max(1.0);
        }
    }

    let fire_cfg = FireConfig {
        max_steps: cfg.relax_steps.max(60),
        force_tol_ev_a: 1.0e-4,
        dt_init: 0.10,
        dt_max: 0.25,
        max_disp_angstrom: 0.08,
        use_neural_warmstart: false,
    };

    // Relax baseline web at zero deflection directly under the active potential (`UFF` or
    // `UFF + Two-Scale Δ-NN`). Starting directly from the canted passivation geometry avoids
    // UFF-only LJ pre-crushing geminal `H–C–H` angles or bonded-only FIRE undoing `(100):2H`
    // steric canting before Δ-NN evaluation. Converge `eq_pos` cleanly before displacing `±q`
    // so residual surface relaxation cannot bias `+q` vs. `-q` into different basins.
    let eq_fire_cfg = FireConfig {
        max_steps: (cfg.relax_steps * 2 + 120).max(260),
        force_tol_ev_a: 5.0e-3,
        dt_init: 0.10,
        dt_max: 0.25,
        max_disp_angstrom: 0.08,
        use_neural_warmstart: false,
    };
    let (eq_pos, eq_energy_ev) = if cfg.relax_steps > 0 {
        let mut p0 = base_pos;
        // Precondition any pinched geminal `H–C–H` passivants into a clean coherent `(100):2H`
        // canted-dihydride geometry before active-potential FIRE so no H–H pair enters a
        // short-range Δ-NN extrapolation regime.
        precondition_flexure_passivants(assembly, part_id, &mut p0);
        if let Some(d) = delta {
            let res =
                relax_fire_cpu_with_delta(&relax_topo, &p0, &elements, &part_ids, d, &eq_fire_cfg)?;
            (res.positions, res.final_energy.total_ev)
        } else {
            let res = relax_fire_cpu(&relax_topo, &p0, &eq_fire_cfg);
            (res.positions, res.final_energy.total_ev)
        }
    } else {
        let e0 = if let Some(d) = delta {
            evaluate_forces_with_two_scale_delta(&eval_topo, &base_pos, &elements, &part_ids, d)?
                .energy
                .total_ev
        } else {
            evaluate_forces(&eval_topo, &base_pos).energy.total_ev
        };
        (base_pos, e0)
    };

    // Effective inertia of the driven handle along the motion axis.
    let mut m_eff = 0.0_f64;
    for &idx in &handle_indices {
        let m_kg = assembly.atoms[idx].element.mass_amu() * AMU_TO_KG;
        if is_rotational {
            let r_a = eq_pos[idx] - origin;
            let r_perp_m = (r_a - axis * r_a.dot(axis)).length() * 1.0e-10;
            m_eff += m_kg * r_perp_m * r_perp_m;
        } else {
            m_eff += m_kg;
        }
    }
    let m_eff = m_eff.max(if is_rotational { 1.0e-44 } else { 1.0e-26 });

    let (q1_raw, q2_raw) = if is_rotational {
        let a1 = cfg.small_rot_rad.clamp(1.0e-4, 0.05);
        let a2 = cfg.large_rot_rad.clamp(a1 * 2.5, 0.20);
        (a1, a2)
    } else {
        let d1 = cfg.small_disp_a.clamp(0.005, 0.25);
        let d2 = cfg.large_disp_a.clamp(d1 * 2.5, 1.50);
        (d1, d2)
    };

    let web_neutral_y = if let Some((c_anc, span_hat, s0, s1)) = warm_span {
        let mut sum_y = 0.0_f64;
        let mut count = 0usize;
        for (idx, &p) in eq_pos.iter().enumerate() {
            if assembly.atoms[idx].part_id != part_id
                || assembly.atoms[idx].flags.contains(AtomFlags::FROZEN)
                || is_handle[idx]
            {
                continue;
            }
            let s = (p - c_anc).dot(span_hat);
            if s >= s0 && s <= s1 {
                sum_y += (p - c_anc).dot(axis);
                count += 1;
            }
        }
        if count > 0 {
            sum_y / (count as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let eval_restoring = |q_raw: f64| -> Result<(f64, f64), StiffnessProbeError> {
        let mut pos = eq_pos.clone();
        if let Some((c_anc, span_hat, s0, s1)) = warm_span {
            // Exact zero-shear Euler-Bernoulli Hermite warm-start:
            // transverse `w(u) = 3u² - 2u³`, cross-section rotation `Δx_bend = -y_local * dw/dx`,
            // and second-order uniform-tension axial shortening remove both shear and acoustic lag.
            let span_len = (s1 - s0).max(1.0e-6);
            let inv_span = 1.0 / span_len;
            for (idx, p) in pos.iter_mut().enumerate() {
                if assembly.atoms[idx].part_id != part_id
                    || assembly.atoms[idx].flags.contains(AtomFlags::FROZEN)
                {
                    continue;
                }
                if is_handle[idx] {
                    if is_rotational {
                        let rot = DQuat::from_axis_angle(axis, q_raw);
                        *p = origin + rot * (*p - origin);
                    } else {
                        *p += axis * q_raw;
                    }
                    continue;
                }
                let rel = *p - c_anc;
                let u = ((rel.dot(span_hat) - s0) * inv_span).clamp(0.0, 1.0);
                let w = u * u * (3.0 - 2.0 * u);
                if w > 0.0 {
                    if is_rotational {
                        let rot = DQuat::from_axis_angle(axis, q_raw * w);
                        *p = origin + rot * (*p - origin);
                    } else {
                        let u2 = u * u;
                        let u3 = u2 * u;
                        let y_local = rel.dot(axis) - web_neutral_y;
                        let slope = (q_raw * inv_span) * 6.0 * u * (1.0 - u);
                        let bend_x = -y_local * slope;
                        let ax_shift = -(18.0 * q_raw * q_raw * inv_span)
                            * (u3 / 3.0 - 0.5 * u2 * u2 + 0.2 * u3 * u2 - u / 30.0);
                        *p += axis * (q_raw * w) + span_hat * (bend_x + ax_shift);
                    }
                }
            }
        } else if is_rotational {
            let rot = DQuat::from_axis_angle(axis, q_raw);
            for &idx in &handle_indices {
                pos[idx] = origin + rot * (pos[idx] - origin);
            }
        } else {
            let shift = axis * q_raw;
            for &idx in &handle_indices {
                pos[idx] += shift;
            }
        }
        if cfg.relax_steps > 0 {
            // Relax directly from the Hermite-warm-started `eq_pos` under the active potential
            // (avoiding any UFF <-> Δ-NN equilibrium bond-length ping-pong).
            pos = if let Some(d) = delta {
                relax_fire_cpu_with_delta(&relax_topo, &pos, &elements, &part_ids, d, &fire_cfg)?
                    .positions
            } else {
                relax_fire_cpu(&relax_topo, &pos, &fire_cfg).positions
            };
        }
        let eval = if let Some(d) = delta {
            evaluate_forces_with_two_scale_delta(&eval_topo, &pos, &elements, &part_ids, d)?
        } else {
            evaluate_forces(&eval_topo, &pos)
        };
        let total_ev = eval.energy.total_ev;
        let restoring = if is_rotational {
            let mut tau_ev = 0.0_f64;
            for &idx in &handle_indices {
                let f = eval.forces.get(idx).copied().unwrap_or(DVec3::ZERO);
                tau_ev += (pos[idx] - origin).cross(f).dot(axis);
            }
            // Restoring torque is `-tau_internal`.
            -tau_ev * EV_TO_NM
        } else {
            let mut f_ev_a = 0.0_f64;
            for &idx in &handle_indices {
                let f = eval.forces.get(idx).copied().unwrap_or(DVec3::ZERO);
                f_ev_a += f.dot(axis);
            }
            -f_ev_a * EV_PER_ANGSTROM_TO_NEWTON
        };
        Ok((restoring, total_ev))
    };

    let probes = [q1_raw, -q1_raw, q2_raw, -q2_raw];
    #[cfg(not(target_arch = "wasm32"))]
    let rest_vals: Vec<(f64, f64)> = {
        use rayon::prelude::*;
        probes
            .par_iter()
            .map(|&q| eval_restoring(q))
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let rest_vals: Vec<(f64, f64)> = probes
        .iter()
        .map(|&q| eval_restoring(q))
        .collect::<Result<Vec<_>, _>>()?;

    // Odd antisymmetric restoring force `f(q) = k₂ q + k₄ q³` cancels baseline offset to O(q⁴).
    let f1 = 0.5 * (rest_vals[0].0 - rest_vals[1].0);
    let e_ref = eq_energy_ev.min(rest_vals[0].1).min(rest_vals[1].1);

    // Guard against inelastic surface-passivant conformational slips at large deflection `±q₂`:
    // reversible elastic deformation from equilibrium satisfies `E(±q₂) >= E_ref`. If `±q₂` drops
    // below `E_ref`, step `q₂` back once into the elastic regime; if still inelastic, fit pure `k₂`.
    let (mut q2_eff_raw, mut f2, mut q2_elastic) = (
        q2_raw,
        0.5 * (rest_vals[2].0 - rest_vals[3].0),
        rest_vals[2].1 >= e_ref - 0.02 && rest_vals[3].1 >= e_ref - 0.02,
    );
    if !q2_elastic && q2_raw > q1_raw * 2.25 {
        let q2_retry = (0.75 * q2_raw).max(q1_raw * 2.2);
        let retry_probes = [q2_retry, -q2_retry];
        #[cfg(not(target_arch = "wasm32"))]
        let retry_vals: Vec<(f64, f64)> = {
            use rayon::prelude::*;
            retry_probes
                .par_iter()
                .map(|&q| eval_restoring(q))
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let retry_vals: Vec<(f64, f64)> = retry_probes
            .iter()
            .map(|&q| eval_restoring(q))
            .collect::<Result<Vec<_>, _>>()?;
        q2_elastic = retry_vals[0].1 >= e_ref - 0.02 && retry_vals[1].1 >= e_ref - 0.02;
        if q2_elastic {
            q2_eff_raw = q2_retry;
            f2 = 0.5 * (retry_vals[0].0 - retry_vals[1].0);
        }
    }

    let (q1_si, q2_si) = if is_rotational {
        (q1_raw, q2_eff_raw)
    } else {
        (q1_raw * 1.0e-10, q2_eff_raw * 1.0e-10)
    };
    let s1 = f1 / q1_si;
    let s2 = f2 / q2_si;
    let denom = (q2_si * q2_si - q1_si * q1_si).max(1.0e-40);
    let k4_raw = if q2_elastic { (s2 - s1) / denom } else { 0.0 };
    let (stiffness_si, cubic_stiffness_si) = if s1 <= 0.0 {
        (s2.max(0.0), 0.0)
    } else if !q2_elastic {
        (s1, 0.0)
    } else if k4_raw >= 0.0 {
        let k2 = (s1 - k4_raw * q1_si * q1_si).max(0.25 * s1);
        let k4 = ((s2 - k2) / (q2_si * q2_si).max(1.0e-40)).max(0.0);
        (k2, k4)
    } else {
        (s1, 0.0)
    };

    let omega0 = (stiffness_si / m_eff).max(0.0).sqrt();
    let resonant_freq_ghz = omega0 / (std::f64::consts::TAU * 1.0e9);
    let zeta = cfg.damping_ratio.clamp(0.0, 0.5);
    let recommended_drag_si = 2.0 * zeta * (stiffness_si * m_eff).max(0.0).sqrt();
    let kbt = BOLTZMANN_J_PER_K * cfg.temp_k.max(0.0);
    let thermal_rms_si = if stiffness_si > 1.0e-30 {
        (kbt / stiffness_si).sqrt()
    } else {
        0.0
    };
    let calibration_source = match delta {
        Some(d) => ComplianceCalibrationSource::CalibratedDeltaNn {
            model_label: d.metadata.name.clone(),
        },
        None => ComplianceCalibrationSource::CalibratedUff,
    };

    Ok(FlexureAxisCalibration {
        part_id,
        is_rotational,
        stiffness_si,
        cubic_stiffness_si,
        recommended_drag_si,
        effective_inertia_si: m_eff,
        resonant_freq_ghz,
        thermal_rms_si,
        handle_atom_count: handle_indices.len(),
        calibration_source,
    })
}

/// Configuration for Craig–Bampton FIRE-relaxed covalent modal elasticity extraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModalElasticConfig {
    /// Maximum number of lowest-frequency covalent elastic modes to retain (`1..=6`, default `4`).
    pub max_modes: usize,
    /// Constrained FIRE relaxation steps per static compliance load case (default `55`).
    pub relax_steps: usize,
    /// Finite-difference modal perturbation peak amplitude (`Å`, default `0.02 Å`).
    pub fd_step_a: f64,
    /// Internal covalent phonon damping ratio `ζ` per elastic mode (default `0.04`).
    pub damping_ratio: f64,
    /// Optional nominal spin/symmetry axis for rotating parts (if `None`, uses largest principal axis).
    pub reference_axis: Option<[f64; 3]>,
}

impl Default for ModalElasticConfig {
    fn default() -> Self {
        Self {
            max_modes: 4,
            relax_steps: 55,
            fd_step_a: 0.02,
            damping_ratio: 0.04,
            reference_axis: None,
        }
    }
}

/// One extracted covalent elastic normal mode for a deformable sub-part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticMode {
    /// Plain-language mode summary (e.g. `"Mode 1 (245 GHz)"`).
    pub label: String,
    /// Unit-peak-normalized rest-frame displacement vector per atom of the owning part
    /// (`max_i ||shape[i]|| == 1.0`, dimensionless; modal amplitude `u` in meters equals peak
    /// atomic elastic deflection in meters).
    pub shape: Vec<[f64; 3]>,
    /// Exact generalized modal mass `M_m = Σ m_i ||shape[i]||²` (`kg`).
    pub modal_mass_kg: f64,
    /// Exact covalent modal stiffness `K_m` (`N/m`) measured directly from `UFF` or `Two-Scale Δ-NN`.
    pub modal_stiffness_npm: f64,
    /// Natural harmonic modal frequency `f_m = √(K_m / M_m) / (2π)` (`GHz`).
    pub freq_ghz: f64,
    /// Recommended internal phonon damping `c_m = 2 ζ √(K_m M_m)` (`N·s/m`).
    pub modal_damping_ns_m: f64,
}

/// Reduced-order covalent elastic basis attached to one subassembly part inside [`crate::MachineSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalPartBasis {
    /// Owning subassembly part ID.
    pub part_id: u16,
    /// Plain-language part name.
    pub part_name: String,
    /// Calibration provenance (`CalibratedUff` or `CalibratedDeltaNn`).
    pub calibration_source: ComplianceCalibrationSource,
    /// Lowest-frequency covalent elastic modes sorted ascending by frequency (`1..=6`).
    pub modes: Vec<ElasticMode>,
}

/// Computes Craig–Bampton FIRE-relaxed lowest-frequency covalent elastic modes for `part_id` using UFF.
pub fn compute_part_elastic_modes(
    assembly: &Assembly,
    part_id: u16,
    cfg: &ModalElasticConfig,
) -> Result<ModalPartBasis, StiffnessProbeError> {
    compute_part_elastic_modes_inner(assembly, part_id, cfg, None)
}

/// Computes Craig–Bampton FIRE-relaxed lowest-frequency covalent elastic modes for `part_id` using
/// UFF + [`TwoScaleDeltaPotential`].
pub fn compute_part_elastic_modes_with_delta(
    assembly: &Assembly,
    part_id: u16,
    cfg: &ModalElasticConfig,
    delta: &TwoScaleDeltaPotential,
) -> Result<ModalPartBasis, StiffnessProbeError> {
    compute_part_elastic_modes_inner(assembly, part_id, cfg, Some(delta))
}

fn compute_part_elastic_modes_inner(
    assembly: &Assembly,
    part_id: u16,
    cfg: &ModalElasticConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<ModalPartBasis, StiffnessProbeError> {
    // 1. Extract standalone sub-assembly for `part_id` (intra-part covalent elasticity only).
    let mut global_to_local = vec![usize::MAX; assembly.atoms.len()];
    let mut sub_asm = Assembly::new("modal-subpart");
    sub_asm.parts.push(eutactic_core::PartMeta {
        id: 0,
        name: assembly.part_name(part_id).to_string(),
        material_summary: String::new(),
        visible: true,
        frozen: false,
    });
    for (g_idx, atom) in assembly.atoms.iter().enumerate() {
        if atom.part_id != part_id {
            continue;
        }
        let l_idx = sub_asm.atoms.len();
        global_to_local[g_idx] = l_idx;
        let mut cloned = atom.clone();
        cloned.part_id = 0;
        cloned.bonds.clear();
        sub_asm.atoms.push(cloned);
    }
    let n = sub_asm.atoms.len();
    if n < 3 {
        return Err(StiffnessProbeError::MissingPart(part_id));
    }
    // Re-wire intra-part covalent bonds onto local indices.
    for (g_idx, atom) in assembly.atoms.iter().enumerate() {
        let la = global_to_local[g_idx];
        if la == usize::MAX {
            continue;
        }
        for b in &atom.bonds {
            let gb = b.target();
            if gb < global_to_local.len() {
                let lb = global_to_local[gb];
                if lb != usize::MAX && lb != la {
                    sub_asm.atoms[la].add_bond(lb, b.order());
                }
            }
        }
    }

    let rest_pos: Vec<DVec3> = sub_asm
        .atoms
        .iter()
        .map(|a| DVec3::from_array(a.pos))
        .collect();
    let masses_kg: Vec<f64> = sub_asm
        .atoms
        .iter()
        .map(|a| a.element.mass_amu() * AMU_TO_KG)
        .collect();
    let elements: Vec<Element> = sub_asm.atoms.iter().map(|a| a.element).collect();
    let part_ids = vec![0u16; n];
    let has_frozen = sub_asm
        .atoms
        .iter()
        .any(|a| a.flags.contains(AtomFlags::FROZEN));

    // 2. Relax baseline intra-part covalent geometry so equilibrium forces vanish cleanly.
    let base_topo = ForceFieldTopology::from_assembly(&sub_asm, &[]);
    let eq_fire = FireConfig {
        max_steps: cfg.relax_steps.min(40),
        force_tol_ev_a: 0.01,
        ..FireConfig::default()
    };
    let eq_pos = if cfg.relax_steps > 0 {
        if let Some(d) = delta {
            relax_fire_cpu_with_delta(&base_topo, &rest_pos, &elements, &part_ids, d, &eq_fire)?
                .positions
        } else {
            relax_fire_cpu(&base_topo, &rest_pos, &eq_fire).positions
        }
    } else {
        rest_pos
    };

    // 3. Compute COM, principal/reference frame, and inertia tensor for exact rigid-mode projection.
    let mut total_mass = 0.0_f64;
    let mut com = DVec3::ZERO;
    for (p, &m) in eq_pos.iter().zip(masses_kg.iter()) {
        total_mass += m;
        com += *p * m;
    }
    com /= total_mass.max(1.0e-30);

    let mut i_xx = 0.0_f64;
    let mut i_yy = 0.0_f64;
    let mut i_zz = 0.0_f64;
    let mut i_xy = 0.0_f64;
    let mut i_xz = 0.0_f64;
    let mut i_yz = 0.0_f64;
    for (p, &m) in eq_pos.iter().zip(masses_kg.iter()) {
        let r = *p - com;
        let r2 = r.length_squared();
        i_xx += m * (r2 - r.x * r.x);
        i_yy += m * (r2 - r.y * r.y);
        i_zz += m * (r2 - r.z * r.z);
        i_xy -= m * r.x * r.y;
        i_xz -= m * r.x * r.z;
        i_yz -= m * r.y * r.z;
    }
    let inertia_a2 = glam::DMat3::from_cols(
        DVec3::new(i_xx, i_xy, i_xz),
        DVec3::new(i_xy, i_yy, i_yz),
        DVec3::new(i_xz, i_yz, i_zz),
    );
    let inv_inertia_a2 = if inertia_a2.determinant().abs() > 1.0e-90 {
        inertia_a2.inverse()
    } else {
        glam::DMat3::ZERO
    };

    // Choose primary symmetry/span axis `e3` and orthonormal basis `(e1, e2, e3)`.
    let e3 = if let Some(ax) = cfg.reference_axis {
        DVec3::from_array(ax).normalize_or(DVec3::Z)
    } else if has_frozen {
        let mut c_anc = DVec3::ZERO;
        let mut n_anc = 0usize;
        for (a, &p) in sub_asm.atoms.iter().zip(eq_pos.iter()) {
            if a.flags.contains(AtomFlags::FROZEN) {
                c_anc += p;
                n_anc += 1;
            }
        }
        c_anc /= n_anc.max(1) as f64;
        let mut far_v = DVec3::X;
        let mut best_d2 = -1.0_f64;
        for &p in &eq_pos {
            let d2 = p.distance_squared(c_anc);
            if d2 > best_d2 {
                best_d2 = d2;
                far_v = p - c_anc;
            }
        }
        far_v.normalize_or(DVec3::X)
    } else {
        // Largest principal moment axis (normal to flat gears/discs, along shaft axis).
        let (evals, evecs) = jacobi_eigen_symmetric_3x3([i_xx, i_yy, i_zz, i_xy, i_xz, i_yz]);
        let max_col = if evals[0] >= evals[1] && evals[0] >= evals[2] {
            0
        } else if evals[1] >= evals[2] {
            1
        } else {
            2
        };
        evecs[max_col].normalize_or(DVec3::Z)
    };
    let tmp = if e3.x.abs() < 0.85 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let e1 = tmp.cross(e3).normalize_or(DVec3::X);
    let e2 = e3.cross(e1).normalize_or(DVec3::Y);

    // 4. Build Craig-Bampton static Green's-function compliance modes (`K_cov u = F_ext`):
    //    Pin ONLY the inner hub/anchor (`base_pinned`), NEVER pin outer tips (zero stretched-pin
    //    artifacts!). Apply distributed constant external loads `F_ext` to outer structural
    //    backbone atoms (`element != H`) and solve static equilibrium via fast Bitzek bonded FIRE
    //    (`~45 ms` per load case, parallelized across cores) so every C-C and C-H bond relaxes to
    //    zero-stretch covalent bending equilibrium.
    let mut base_pinned = vec![false; n];
    let mut load_cases: Vec<Vec<DVec3>> = Vec::new();
    let f_load_ev_a = 0.06_f64;

    if has_frozen {
        let mut c_anc = DVec3::ZERO;
        let mut n_anc = 0usize;
        for (i, a) in sub_asm.atoms.iter().enumerate() {
            if a.flags.contains(AtomFlags::FROZEN) {
                base_pinned[i] = true;
                c_anc += eq_pos[i];
                n_anc += 1;
            }
        }
        c_anc /= n_anc.max(1) as f64;
        let mut s_anc = f64::NEG_INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for (i, &p) in eq_pos.iter().enumerate() {
            let s = (p - c_anc).dot(e3);
            if base_pinned[i] {
                s_anc = s_anc.max(s);
            }
            s_max = s_max.max(s);
        }
        let span = (s_max - s_anc).max(1.0);
        let tip_cut = s_anc + 0.78 * span;
        let mut l_u = vec![DVec3::ZERO; n];
        let mut l_v = vec![DVec3::ZERO; n];
        let mut l_twist = vec![DVec3::ZERO; n];
        let mut l_ax = vec![DVec3::ZERO; n];
        for (i, &p) in eq_pos.iter().enumerate() {
            if base_pinned[i] || elements[i] == Element::H {
                continue;
            }
            let rel = p - c_anc;
            if rel.dot(e3) >= tip_cut {
                l_u[i] = e1 * f_load_ev_a;
                l_v[i] = e2 * f_load_ev_a;
                let r_perp = rel - e3 * rel.dot(e3);
                l_twist[i] = e3.cross(r_perp).normalize_or(e1) * f_load_ev_a;
                l_ax[i] = e3 * f_load_ev_a;
            }
        }
        load_cases.extend([l_u, l_v, l_twist, l_ax]);
    } else {
        // Pin ONLY the inner bearing collar / hub (closest 20% radially).
        let mut radii: Vec<(f64, usize)> = eq_pos
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let rel = p - com;
                let r_perp = (rel - e3 * rel.dot(e3)).length();
                (r_perp, i)
            })
            .collect();
        radii.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n_pin = (n * 20 / 100).clamp(3, n.saturating_sub(3));
        for &(_, idx) in radii.iter().take(n_pin) {
            base_pinned[idx] = true;
        }
        let r_hub = radii[n_pin.min(n - 1)].0;
        let r_max = radii[n - 1].0.max(r_hub + 1.0);
        let r_tip_cut = r_hub + 0.72 * (r_max - r_hub);

        // 6 physically orthogonal compliance load patterns:
        // 0: uniform circumferential tooth/spoke twist
        // 1 & 2: localized single-side circumferential tooth bend (cos θ > 0.5 / sin θ > 0.5)
        // 3: uniform axial out-of-plane rim/tooth bend
        // 4 & 5: localized single-side axial tooth bend (cos θ > 0.5 / sin θ > 0.5)
        let mut l_circ = vec![DVec3::ZERO; n];
        let mut l_circ_sec1 = vec![DVec3::ZERO; n];
        let mut l_circ_sec2 = vec![DVec3::ZERO; n];
        let mut l_axial = vec![DVec3::ZERO; n];
        let mut l_axial_sec1 = vec![DVec3::ZERO; n];
        let mut l_axial_sec2 = vec![DVec3::ZERO; n];
        for (i, &p) in eq_pos.iter().enumerate() {
            if base_pinned[i] || elements[i] == Element::H {
                continue;
            }
            let rel = p - com;
            let x1 = rel.dot(e1);
            let x2 = rel.dot(e2);
            let r_perp = (x1 * x1 + x2 * x2).sqrt();
            if r_perp < r_tip_cut {
                continue;
            }
            let cos_t = x1 / r_perp.max(1.0e-6);
            let sin_t = x2 / r_perp.max(1.0e-6);
            let t_hat = (e2 * cos_t - e1 * sin_t).normalize_or(e2);
            let w_sec1 = (cos_t - 0.5).max(0.0) * 2.0; // isolates ~120° contact arc
            let w_sec2 = (sin_t - 0.5).max(0.0) * 2.0;
            l_circ[i] = t_hat * f_load_ev_a;
            l_circ_sec1[i] = t_hat * (f_load_ev_a * 2.5 * w_sec1);
            l_circ_sec2[i] = t_hat * (f_load_ev_a * 2.5 * w_sec2);
            l_axial[i] = e3 * f_load_ev_a;
            l_axial_sec1[i] = e3 * (f_load_ev_a * 2.5 * w_sec1);
            l_axial_sec2[i] = e3 * (f_load_ev_a * 2.5 * w_sec2);
        }
        load_cases.extend([
            l_circ,
            l_circ_sec1,
            l_circ_sec2,
            l_axial,
            l_axial_sec1,
            l_axial_sec2,
        ]);
    }

    let mut load_topo = base_topo.clone();
    load_topo.frozen = base_pinned.clone();
    for (i, &is_pin) in base_pinned.iter().enumerate() {
        if let Some(im) = load_topo.inv_mass.get_mut(i) {
            *im = if is_pin {
                0.0
            } else {
                1.0 / elements[i].mass_amu().max(1.0)
            };
        }
    }

    let solve_load_case = |ext_f: &[DVec3]| -> Result<Vec<DVec3>, StiffnessProbeError> {
        let mut pos = eq_pos.clone();
        // Fast Bitzek bonded-only FIRE static solve (`K_cov u = F_ext`, zero optical locking).
        let bonded_steps = (cfg.relax_steps * 8).clamp(300, 650);
        relax_bonded_fire(
            &load_topo,
            &elements,
            &mut pos,
            Some(ext_f),
            bonded_steps,
            0.002,
        );
        Ok(pos
            .iter()
            .zip(eq_pos.iter())
            .map(|(&p, &p0)| p - p0)
            .collect())
    };

    #[cfg(not(target_arch = "wasm32"))]
    let raw_modes: Vec<Vec<DVec3>> = {
        use rayon::prelude::*;
        load_cases
            .par_iter()
            .map(|ext_f| solve_load_case(ext_f))
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let raw_modes: Vec<Vec<DVec3>> = load_cases
        .iter()
        .map(|ext_f| solve_load_case(ext_f))
        .collect::<Result<Vec<_>, _>>()?;

    // 5. Project out all 6 rigid-body modes (for free parts) & mass-orthonormalize via Gram-Schmidt.
    let mut basis: Vec<Vec<DVec3>> = Vec::with_capacity(raw_modes.len());
    for mut v in raw_modes {
        if has_frozen {
            for (i, vi) in v.iter_mut().enumerate() {
                if base_pinned[i] {
                    *vi = DVec3::ZERO;
                }
            }
        } else {
            // Subtract mass-weighted rigid translation & rotation so modal motion is strictly internal.
            let mut v_com = DVec3::ZERO;
            for (&vi, &m) in v.iter().zip(masses_kg.iter()) {
                v_com += vi * m;
            }
            v_com /= total_mass.max(1.0e-30);
            for vi in &mut v {
                *vi -= v_com;
            }
            let mut l_ang = DVec3::ZERO;
            for ((&vi, &p), &m) in v.iter().zip(eq_pos.iter()).zip(masses_kg.iter()) {
                l_ang += (p - com).cross(vi) * m;
            }
            let omega = inv_inertia_a2 * l_ang;
            for (vi, &p) in v.iter_mut().zip(eq_pos.iter()) {
                *vi -= omega.cross(p - com);
            }
        }

        // Mass-weighted Gram-Schmidt against existing basis vectors.
        for prev in &basis {
            let mut dot = 0.0_f64;
            for ((&vi, &pi), &m) in v.iter().zip(prev.iter()).zip(masses_kg.iter()) {
                dot += m * vi.dot(pi);
            }
            for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                *vi -= pi * dot;
            }
        }
        let mut norm_m2 = 0.0_f64;
        for (&vi, &m) in v.iter().zip(masses_kg.iter()) {
            norm_m2 += m * vi.length_squared();
        }
        if norm_m2 > 1.0e-34 {
            let inv_norm = 1.0 / norm_m2.sqrt();
            for vi in &mut v {
                *vi *= inv_norm;
            }
            basis.push(v);
        }
    }

    let m_dim = basis.len();
    if m_dim == 0 {
        return Err(StiffnessProbeError::MissingPart(part_id));
    }

    // 6. Compute exact reduced covalent stiffness matrix `K_red` (`s⁻²` in M-orthonormal coords)
    //    via symmetric directional finite differences of `UFF` / `Two-Scale Δ-NN`.
    let fd_peak_a = cfg.fd_step_a.clamp(0.005, 0.08);
    let mut eval_topo = base_topo;
    if !has_frozen {
        eval_topo.frozen.fill(false);
    }

    let eval_k_col = |col: usize| -> Result<Vec<f64>, StiffnessProbeError> {
        let q_vec = &basis[col];
        let mut peak = 0.0_f64;
        for &v in q_vec {
            peak = peak.max(v.length());
        }
        if peak <= 1.0e-30 {
            return Ok(vec![0.0; m_dim]);
        }
        // `eps` has units `Å * sqrt(kg)` so `eps * q_vec[i]` is in Å with peak `fd_peak_a`.
        let eps = fd_peak_a / peak;
        let pos_p: Vec<DVec3> = eq_pos
            .iter()
            .zip(q_vec.iter())
            .map(|(&p, &v)| p + v * eps)
            .collect();
        let pos_m: Vec<DVec3> = eq_pos
            .iter()
            .zip(q_vec.iter())
            .map(|(&p, &v)| p - v * eps)
            .collect();
        let f_p = if let Some(d) = delta {
            evaluate_forces_with_two_scale_delta(&eval_topo, &pos_p, &elements, &part_ids, d)?
                .forces
        } else {
            evaluate_forces(&eval_topo, &pos_p).forces
        };
        let f_m = if let Some(d) = delta {
            evaluate_forces_with_two_scale_delta(&eval_topo, &pos_m, &elements, &part_ids, d)?
                .forces
        } else {
            evaluate_forces(&eval_topo, &pos_m).forces
        };
        // Convert `(f_p - f_m)` (`eV/Å`) to SI `N` and `eps` (`Å * sqrt(kg)`) to `m * sqrt(kg)`.
        let eps_si = eps * 1.0e-10;
        let mut out_col = vec![0.0_f64; m_dim];
        for (row, q_row) in basis.iter().enumerate() {
            let mut proj_ev_a = 0.0_f64;
            for i in 0..n {
                proj_ev_a += (f_p[i] - f_m[i]).dot(q_row[i]);
            }
            // `K_red[row, col] = -ΔF_si · q_row / (2 eps_si)` in `s⁻²` (`ω²`).
            out_col[row] = -(proj_ev_a * EV_PER_ANGSTROM_TO_NEWTON) / (2.0 * eps_si);
        }
        Ok(out_col)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let k_cols: Vec<Vec<f64>> = {
        use rayon::prelude::*;
        (0..m_dim)
            .into_par_iter()
            .map(eval_k_col)
            .collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let k_cols: Vec<Vec<f64>> = (0..m_dim).map(eval_k_col).collect::<Result<Vec<_>, _>>()?;

    let mut k_sym = vec![vec![0.0_f64; m_dim]; m_dim];
    for r in 0..m_dim {
        for c in 0..m_dim {
            k_sym[r][c] = 0.5 * (k_cols[c][r] + k_cols[r][c]);
        }
    }

    // 7. Jacobi eigendecomposition of tiny `m_dim × m_dim` (`<= 6×6`) reduced stiffness matrix.
    let (omega2_vals, eig_vecs) = jacobi_eigen_symmetric_nxn(&k_sym);
    let mut order: Vec<usize> = (0..m_dim)
        .filter(|&k| omega2_vals[k] > 1.0e14) // positive physical elastic modes (> ~1.6 MHz)
        .collect();
    order.sort_by(|&a, &b| omega2_vals[a].total_cmp(&omega2_vals[b]));
    order.truncate(cfg.max_modes.clamp(1, MAX_MODAL_MODES));

    let zeta = cfg.damping_ratio.clamp(0.0, 0.5);
    let mut modes = Vec::with_capacity(order.len());
    for (out_idx, &eig_idx) in order.iter().enumerate() {
        let omega2 = omega2_vals[eig_idx];
        let omega = omega2.sqrt();
        let freq_ghz = omega / (std::f64::consts::TAU * 1.0e9);

        // Combine M-orthonormal basis vectors into the atomic mode shape.
        let mut shape_vec = vec![DVec3::ZERO; n];
        for b in 0..m_dim {
            let w = eig_vecs[b][eig_idx];
            if w == 0.0 {
                continue;
            }
            for i in 0..n {
                shape_vec[i] += basis[b][i] * w;
            }
        }
        let mut peak = 0.0_f64;
        for &v in &shape_vec {
            peak = peak.max(v.length());
        }
        if peak <= 1.0e-30 {
            continue;
        }
        // Normalize to unit peak displacement (`max_i ||shape[i]|| == 1.0`).
        let inv_peak = 1.0 / peak;
        let mut shape = Vec::with_capacity(n);
        let mut modal_mass_kg = 0.0_f64;
        for (v, &m) in shape_vec.iter().zip(masses_kg.iter()) {
            let u = *v * inv_peak;
            modal_mass_kg += m * u.length_squared();
            shape.push(u.to_array());
        }
        let modal_stiffness_npm = omega2 * modal_mass_kg;
        let modal_damping_ns_m = 2.0 * zeta * (modal_stiffness_npm * modal_mass_kg).max(0.0).sqrt();
        modes.push(ElasticMode {
            label: format!("Mode {} ({:.0} GHz)", out_idx + 1, freq_ghz),
            shape,
            modal_mass_kg,
            modal_stiffness_npm,
            freq_ghz,
            modal_damping_ns_m,
        });
    }

    let calibration_source = match delta {
        Some(d) => ComplianceCalibrationSource::CalibratedDeltaNn {
            model_label: d.metadata.name.clone(),
        },
        None => ComplianceCalibrationSource::CalibratedUff,
    };

    Ok(ModalPartBasis {
        part_id,
        part_name: assembly.part_name(part_id).to_string(),
        calibration_source,
        modes,
    })
}

/// Restores pinched geminal `H–C–H` dihydride passivants on `part_id` to a coherent right-handed
/// canted-dihydride `(100):2H` geometry (`min H–H >= 1.5 Å`, exact `C–H` bond lengths) on a working
/// coordinate buffer prior to constrained FIRE compliance probing.
fn precondition_flexure_passivants(assembly: &Assembly, part_id: u16, pos: &mut [DVec3]) {
    let n = assembly.atoms.len().min(pos.len());
    // Collect mobile terminal H passivants belonging to `part_id`: `(p_idx, host_idx, bond_len)`.
    let mut passivants: Vec<(usize, usize, f64)> = Vec::new();
    let mut part_indices: Vec<usize> = Vec::new();
    for i in 0..n {
        let atom = &assembly.atoms[i];
        if atom.part_id != part_id {
            continue;
        }
        part_indices.push(i);
        if atom.element == Element::H
            && !atom.flags.contains(AtomFlags::FROZEN)
            && atom.bonds.len() == 1
        {
            let host_idx = atom.bonds[0].target();
            if host_idx < n && assembly.atoms[host_idx].part_id == part_id {
                let bond_len = (pos[i] - pos[host_idx]).length().clamp(0.95, 1.55);
                passivants.push((i, host_idx, bond_len));
            }
        }
    }
    if passivants.is_empty() {
        return;
    }

    // Identify geminal H–host–H partners and reconstruct ideal tetrahedral directions from the
    // host's heavy back-bonds so pinched geminal or bent surface angles reset cleanly before canting.
    let mut geminal_partner: Vec<Option<usize>> = vec![None; passivants.len()];
    let mut orig_dirs: Vec<Option<DVec3>> = vec![None; passivants.len()];

    const COS_HALF_TETRA: f64 = 0.577_350_269_189_625_7; // 1 / sqrt(3)
    const SIN_HALF_TETRA: f64 = 0.816_496_580_927_726; // sqrt(2/3)
    const TETRA_CHORD_RATIO: f64 = 1.632_993_161_855_452; // 2 * sin(109.4712° / 2)

    for (slot, &(p_idx, host_idx, bond_len)) in passivants.iter().enumerate() {
        let host_pos = pos[host_idx];
        let heavy_dirs: Vec<DVec3> = assembly.atoms[host_idx]
            .bonds
            .iter()
            .map(|b| b.target())
            .filter(|&nbr| nbr < n && !assembly.atoms[nbr].flags.contains(AtomFlags::PASSIVANT))
            .map(|nbr| (pos[nbr] - host_pos).normalize_or(DVec3::X))
            .collect();
        if heavy_dirs.len() == 3 {
            let ideal = -(heavy_dirs[0] + heavy_dirs[1] + heavy_dirs[2])
                .normalize_or((pos[p_idx] - host_pos).normalize_or(DVec3::Z));
            orig_dirs[slot] = Some(ideal);
            pos[p_idx] = host_pos + ideal * bond_len;
        }
    }

    for slot_a in 0..passivants.len() {
        let (p_a, host_a, len_a) = passivants[slot_a];
        for slot_b in (slot_a + 1)..passivants.len() {
            let (p_b, host_b, len_b) = passivants[slot_b];
            if host_a != host_b || p_a == p_b {
                continue;
            }
            if geminal_partner[slot_a].is_none() {
                geminal_partner[slot_a] = Some(p_b);
            }
            if geminal_partner[slot_b].is_none() {
                geminal_partner[slot_b] = Some(p_a);
            }
            // Reconstruct ideal sp3 directions from the host's two non-passivant back-bonds.
            let host_pos = pos[host_a];
            let heavy_dirs: Vec<DVec3> = assembly.atoms[host_a]
                .bonds
                .iter()
                .map(|b| b.target())
                .filter(|&nbr| nbr < n && nbr != p_a && nbr != p_b)
                .map(|nbr| (pos[nbr] - host_pos).normalize_or(DVec3::X))
                .collect();
            if heavy_dirs.len() == 2 {
                let bisector = -(heavy_dirs[0] + heavy_dirs[1]).normalize_or(DVec3::Z);
                let perp = heavy_dirs[0].cross(heavy_dirs[1]).normalize_or(DVec3::X);
                let ideal_plus = (bisector * COS_HALF_TETRA + perp * SIN_HALF_TETRA).normalize();
                let ideal_minus = (bisector * COS_HALF_TETRA - perp * SIN_HALF_TETRA).normalize();
                let cur_a = (pos[p_a] - host_pos).normalize_or(ideal_plus);
                let cur_b = (pos[p_b] - host_pos).normalize_or(ideal_minus);
                let (dir_a, dir_b) = if cur_a.dot(ideal_plus) + cur_b.dot(ideal_minus)
                    >= cur_a.dot(ideal_minus) + cur_b.dot(ideal_plus)
                {
                    (ideal_plus, ideal_minus)
                } else {
                    (ideal_minus, ideal_plus)
                };
                orig_dirs[slot_a] = Some(dir_a);
                orig_dirs[slot_b] = Some(dir_b);
                pos[p_a] = host_pos + dir_a * len_a;
                pos[p_b] = host_pos + dir_b * len_b;
            }
        }
    }

    let mut deltas = vec![DVec3::ZERO; passivants.len()];
    for _iter in 0..14 {
        let mut grid = eutactic_core::SpatialHash::with_capacity(2.6, part_indices.len() / 2 + 1);
        for &idx in &part_indices {
            grid.insert(idx, pos[idx]);
        }

        let mut max_push = 0.0_f64;
        for (slot, &(p_idx, host_idx, bond_len)) in passivants.iter().enumerate() {
            let p_pos = pos[p_idx];
            let host_pos = pos[host_idx];
            let r_p = assembly.atoms[p_idx].element.vdw_radius_angstrom();
            let gem_pos = geminal_partner[slot].map(|gi| pos[gi]);
            let mut push = DVec3::ZERO;

            grid.for_each_in_radius(p_pos, 2.55, |other_idx| {
                if other_idx == p_idx || other_idx == host_idx {
                    return;
                }
                let other = &assembly.atoms[other_idx];
                let diff = p_pos - pos[other_idx];
                let dist = diff.length();
                if dist <= 1e-5 {
                    return;
                }

                // Preserve tetrahedral geminal H–C–H separation (~1.78 Å).
                if other.is_bonded_to(host_idx) && other.element == Element::H {
                    let target_gem = TETRA_CHORD_RATIO * bond_len;
                    if dist < target_gem {
                        push += (diff / dist) * ((target_gem - dist) * 0.75);
                    }
                    return;
                }

                let target_sep = if other.flags.contains(AtomFlags::PASSIVANT) {
                    0.72 * (r_p + other.element.vdw_radius_angstrom())
                } else {
                    0.68 * (r_p + other.element.vdw_radius_angstrom())
                };
                if dist < target_sep {
                    let overlap = target_sep - dist;
                    let dir = diff / dist;
                    let weight = if other.flags.contains(AtomFlags::PASSIVANT) {
                        0.45
                    } else {
                        0.75
                    };
                    push += dir * (overlap * weight);

                    // Coherent right-handed `(100):2H` canting breaks planar `(1-10)` head-on
                    // degeneracy so adjacent `CH₂` rows separate cleanly without collapsing
                    // geminal `H–C–H` angles.
                    if other.element == Element::H
                        && other.flags.contains(AtomFlags::PASSIVANT)
                        && let Some(gp) = gem_pos
                    {
                        let n = ((p_pos - host_pos) + (gp - host_pos)).normalize_or(DVec3::Z);
                        let pair_axis = (p_pos - gp).normalize_or(DVec3::X);
                        if dir.dot(pair_axis) < -0.35 {
                            let cant_dir = n.cross(pair_axis).normalize_or(DVec3::Y);
                            push += cant_dir * (overlap * 0.55);
                        }
                    }
                }
            });

            if let Some(orig_dir) = orig_dirs[slot] {
                let target_pos = host_pos + orig_dir * bond_len;
                push += (target_pos - p_pos) * 0.12;
            }

            max_push = max_push.max(push.length());
            deltas[slot] = push;
        }

        if max_push < 1e-3 {
            break;
        }

        for (slot, &(p_idx, host_idx, bond_len)) in passivants.iter().enumerate() {
            let push = deltas[slot];
            if push.length_squared() < 1e-10 {
                continue;
            }
            let host_pos = pos[host_idx];
            let cur_pos = pos[p_idx];
            let clamped = if push.length() > 0.35 {
                push.normalize() * 0.35
            } else {
                push
            };
            let new_dir = (cur_pos + clamped - host_pos)
                .normalize_or((cur_pos - host_pos).normalize_or(DVec3::Z));
            pos[p_idx] = host_pos + new_dir * bond_len;
        }
    }
}

/// Fast covalent bonded-only (`bonds + angles`) Bitzek et al. (2006) FIRE minimizer
/// (`~100 µs/step` on 4k atoms) with optional constant external load `ext_forces`, eliminating
/// bond-stretch locking across long compliant blades, spokes, and teeth.
fn relax_bonded_fire(
    topo: &ForceFieldTopology,
    elements: &[Element],
    positions: &mut [DVec3],
    ext_forces: Option<&[DVec3]>,
    max_steps: usize,
    force_tol_ev_a: f64,
) {
    let n = topo.atom_count.min(positions.len());
    if n == 0 || max_steps == 0 {
        return;
    }
    let mut forces = vec![DVec3::ZERO; n];
    let mut vel = vec![DVec3::ZERO; n];
    let mut dt = 0.08_f64;
    let mut alpha = 0.10_f64;
    let mut n_pos = 0usize;

    let eval_bonded = |pos: &[DVec3], out_f: &mut [DVec3]| -> f64 {
        out_f.fill(DVec3::ZERO);
        for b in &topo.bonds {
            let (i, j) = (b.i as usize, b.j as usize);
            if i >= n || j >= n {
                continue;
            }
            let d = pos[j] - pos[i];
            let r = d.length().max(1.0e-8);
            let f_vec = (d / r) * (b.k_ev_per_a2 * (r - b.r0_angstrom));
            out_f[i] += f_vec;
            out_f[j] -= f_vec;
        }
        for a in &topo.angles {
            let (i, j, k) = (a.i as usize, a.j as usize, a.k as usize);
            if i >= n || j >= n || k >= n {
                continue;
            }
            let v1 = pos[i] - pos[j];
            let v2 = pos[k] - pos[j];
            let r1 = v1.length().max(1.0e-8);
            let r2 = v2.length().max(1.0e-8);
            let u1 = v1 / r1;
            let u2 = v2 / r2;
            let cos_t = u1.dot(u2).clamp(-1.0, 1.0);
            let pref = -a.k_ev * (cos_t - a.cos_theta0);
            let fi = (u2 - u1 * cos_t) * (pref / r1);
            let fk = (u1 - u2 * cos_t) * (pref / r2);
            out_f[i] += fi;
            out_f[k] += fk;
            out_f[j] -= fi + fk;
        }
        let mut max_f2 = 0.0_f64;
        for i in 0..n {
            if topo.frozen.get(i).copied().unwrap_or(false) {
                out_f[i] = DVec3::ZERO;
                continue;
            }
            if let Some(ext) = ext_forces {
                out_f[i] += ext[i];
            }
            max_f2 = max_f2.max(out_f[i].length_squared());
        }
        max_f2
    };

    let tol2 = force_tol_ev_a * force_tol_ev_a;
    if eval_bonded(positions, &mut forces) <= tol2 {
        return;
    }

    for _ in 0..max_steps {
        // 1. Semi-implicit symplectic Euler step using current forces.
        for i in 0..n {
            if topo.frozen.get(i).copied().unwrap_or(false) {
                vel[i] = DVec3::ZERO;
                continue;
            }
            let m = elements.get(i).map_or(12.0, |e| e.mass_amu()).max(1.0);
            vel[i] += forces[i] * (dt / m);
            let mut disp = vel[i] * dt;
            let dlen = disp.length();
            if dlen > 0.10 {
                let scale = 0.10 / dlen;
                disp *= scale;
                vel[i] *= scale;
            }
            positions[i] += disp;
        }

        // 2. Re-evaluate forces at NEW positions before FIRE power check `P = F_new · v`.
        if eval_bonded(positions, &mut forces) <= tol2 {
            break;
        }

        let mut p_dot = 0.0_f64;
        let mut v_norm2 = 0.0_f64;
        let mut f_norm2 = 0.0_f64;
        for i in 0..n {
            if topo.frozen.get(i).copied().unwrap_or(false) {
                continue;
            }
            p_dot += forces[i].dot(vel[i]);
            v_norm2 += vel[i].length_squared();
            f_norm2 += forces[i].length_squared();
        }
        if p_dot > 0.0 {
            if f_norm2 > 1.0e-24 {
                let scale = alpha * (v_norm2 / f_norm2).sqrt();
                for i in 0..n {
                    if !topo.frozen.get(i).copied().unwrap_or(false) {
                        vel[i] = vel[i] * (1.0 - alpha) + forces[i] * scale;
                    }
                }
            }
            n_pos += 1;
            if n_pos > 5 {
                dt = (dt * 1.1).min(0.22);
                alpha *= 0.99;
            }
        } else {
            vel.fill(DVec3::ZERO);
            dt = (dt * 0.5).max(0.008);
            alpha = 0.10;
            n_pos = 0;
        }
    }
}

/// Exact cyclic Jacobi eigendecomposition for a symmetric `3×3` tensor `[xx, yy, zz, xy, xz, yz]`.
fn jacobi_eigen_symmetric_3x3(sym: [f64; 6]) -> ([f64; 3], [DVec3; 3]) {
    let mat = vec![
        vec![sym[0], sym[3], sym[4]],
        vec![sym[3], sym[1], sym[5]],
        vec![sym[4], sym[5], sym[2]],
    ];
    let (vals, vecs) = jacobi_eigen_symmetric_nxn(&mat);
    (
        [vals[0], vals[1], vals[2]],
        [
            DVec3::new(vecs[0][0], vecs[1][0], vecs[2][0]),
            DVec3::new(vecs[0][1], vecs[1][1], vecs[2][1]),
            DVec3::new(vecs[0][2], vecs[1][2], vecs[2][2]),
        ],
    )
}

/// Exact cyclic Jacobi eigendecomposition for a small symmetric `n×n` matrix (`n <= 12`).
/// Returns `(eigenvalues, eigenvectors_columns)` where column `k` is `[vecs[0][k], ..., vecs[n-1][k]]`.
fn jacobi_eigen_symmetric_nxn(mat: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = mat.len();
    let mut a = mat.to_vec();
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..32 {
        let mut max_off = 0.0_f64;
        for (p, row) in a.iter().enumerate() {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off < 1.0e-18 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1.0e-30 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let vals = (0..n).map(|i| a[i][i]).collect();
    (vals, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcefield::bond_params;
    use eutactic_core::{Atom, AtomFlags, BondOrder, Hybridization, PartMeta};

    #[test]
    fn stiffness_probe_recovers_exact_analytical_bond_spring_constant() {
        // One frozen anchor C at origin bonded along +X to a probed C on part 1 at equilibrium r0.
        let (r0, k_bond_ev_a2) = bond_params(
            Element::C,
            Hybridization::Sp3,
            Element::C,
            Hybridization::Sp3,
            BondOrder::Single,
        );
        let mut asm = Assembly::new("cc-spring");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Anchor".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Tip".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = AtomFlags::FROZEN;
        let mut a1 = Atom::new([r0, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 2);
        a0.add_bond(1, BondOrder::Single);
        a1.add_bond(0, BondOrder::Single);
        asm.atoms = vec![a0, a1];

        let cfg = StiffnessProbeConfig {
            disp_angstrom: 0.01,
            rot_rad: 0.005,
            relax_steps: 0,
            temp_k: 300.0,
        };
        let rep = compute_part_stiffness_6x6(&asm, 1, &cfg).expect("stiffness probe");
        let expected_kxx = k_bond_ev_a2 * EV_PER_A2_TO_NPM;
        let rel_err = (rep.translational_stiffness_npm[0] - expected_kxx).abs() / expected_kxx;
        assert!(
            rel_err < 1e-3,
            "Kxx mismatch: got {:.3} N/m vs expected {:.3} N/m (err {rel_err:.4})",
            rep.translational_stiffness_npm[0],
            expected_kxx
        );
        assert!(rep.asymmetry_ratio < 1e-6);
        assert!(rep.rms_jitter_xyz_nm[0] > 0.0);
    }

    #[test]
    fn stiffness_probe_with_delta_works_on_multi_part_ch_assembly() {
        let mut asm = Assembly::new("two-part-ch-stiffness");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Base".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Probe".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        let mut c0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        c0.flags = AtomFlags::FROZEN;
        let mut c1 = Atom::new([1.54, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 2);
        let mut c2 = Atom::new([2.31, 1.33, 0.0], Element::C, Hybridization::Sp3, 1, 3);
        let mut h0 = Atom::new(
            [2.31, -0.77, 0.77],
            Element::H,
            Hybridization::Terminal,
            1,
            4,
        );
        c0.add_bond(1, BondOrder::Single);
        c1.add_bond(0, BondOrder::Single);
        c1.add_bond(2, BondOrder::Single);
        c2.add_bond(1, BondOrder::Single);
        c1.add_bond(3, BondOrder::Single);
        h0.add_bond(1, BondOrder::Single);
        asm.atoms = vec![c0, c1, c2, h0];

        #[cfg(feature = "bundled-airebo")]
        {
            let delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1().expect("bundled delta");
            let cfg = StiffnessProbeConfig {
                relax_steps: 0,
                ..StiffnessProbeConfig::default()
            };
            let rep = compute_part_stiffness_6x6_with_delta(&asm, 1, &cfg, &delta)
                .expect("delta stiffness probe");
            assert!(rep.translational_stiffness_npm[0] > 50.0);
            assert!(rep.model_label.contains("Two-Scale"));
        }
    }

    #[test]
    fn flexure_axis_probe_recovers_exact_bond_stiffness_and_delta_provenance() {
        let (r0, k_bond_ev_a2) = bond_params(
            Element::C,
            Hybridization::Sp3,
            Element::C,
            Hybridization::Sp3,
            BondOrder::Single,
        );
        let mut asm = Assembly::new("cc-flexure-probe");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Anchor".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Shuttle".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = AtomFlags::FROZEN;
        let mut a1 = Atom::new([r0, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 2);
        a0.add_bond(1, BondOrder::Single);
        a1.add_bond(0, BondOrder::Single);
        asm.atoms = vec![a0, a1];

        let cfg = FlexureProbeConfig {
            small_disp_a: 0.02,
            large_disp_a: 0.10,
            relax_steps: 0,
            ..FlexureProbeConfig::default()
        };
        let cal =
            probe_flexure_axis_compliance(&asm, 1, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], false, &cfg)
                .expect("flexure axis probe");
        let expected_k = k_bond_ev_a2 * EV_PER_A2_TO_NPM;
        let rel_err = (cal.stiffness_si - expected_k).abs() / expected_k;
        assert!(
            rel_err < 1e-3,
            "flexure k2 mismatch: got {:.3} N/m vs expected {:.3} N/m (err {rel_err:.4})",
            cal.stiffness_si,
            expected_k
        );
        assert_eq!(
            cal.calibration_source,
            ComplianceCalibrationSource::CalibratedUff
        );
        assert!(cal.recommended_drag_si > 0.0);
        assert!(cal.resonant_freq_ghz > 0.0);
    }

    #[test]
    fn modal_elastic_basis_extracts_mass_orthogonal_covalent_modes() {
        // Small 6-atom zig-zag C chain (free body) to verify mass-orthogonality to all 6 rigid modes.
        let mut asm = Assembly::new("carbon-chain-modal");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Chain".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let coords = [
            [0.0, 0.0, 0.0],
            [1.25, 0.90, 0.0],
            [2.50, 0.0, 0.0],
            [3.75, 0.90, 0.0],
            [5.00, 0.0, 0.0],
            [6.25, 0.90, 0.0],
        ];
        for (i, &p) in coords.iter().enumerate() {
            asm.atoms.push(Atom::new(
                p,
                Element::C,
                Hybridization::Sp3,
                0,
                (i + 1) as u32,
            ));
        }
        for i in 0..(coords.len() - 1) {
            asm.atoms[i].add_bond(i + 1, BondOrder::Single);
            asm.atoms[i + 1].add_bond(i, BondOrder::Single);
        }

        let cfg = ModalElasticConfig {
            max_modes: 3,
            relax_steps: 25,
            ..ModalElasticConfig::default()
        };
        let basis = compute_part_elastic_modes(&asm, 0, &cfg).expect("modal basis");
        assert!(
            !basis.modes.is_empty(),
            "must extract >= 1 covalent elastic mode"
        );
        for mode in &basis.modes {
            assert_eq!(mode.shape.len(), coords.len());
            assert!(mode.modal_mass_kg > 0.0);
            assert!(mode.modal_stiffness_npm > 0.0);
            assert!(mode.freq_ghz > 0.0);
            let peak = mode
                .shape
                .iter()
                .map(|v| DVec3::from_array(*v).length())
                .fold(0.0_f64, f64::max);
            assert!(
                (peak - 1.0).abs() < 1e-9,
                "mode peak must be 1.0, got {peak}"
            );
            // Verify zero net translational momentum (mass-orthogonal to rigid translations).
            let net_p: DVec3 = mode.shape.iter().map(|v| DVec3::from_array(*v)).sum();
            assert!(
                net_p.length() < 1e-6,
                "mode must be mass-orthogonal to rigid translation, got |sum| = {:.3e}",
                net_p.length()
            );
        }
    }

    #[test]
    fn flexure_passivant_preconditioner_restores_pinched_geminal_h_ch_pairs() {
        let mut asm = Assembly::new("pinched-100-dihydride");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Diamond (100) Row".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        // Two adjacent (100) surface CH2 carbons spaced 2.522 Å along X, each with two bulk C
        // back-bonds and two deliberately pinched geminal H atoms (0.55 Å apart, ~29° H-C-H).
        let x_step = 2.522;
        let mut next_id = 1u32;
        let mut h_pairs = Vec::new();
        for k in 0..2 {
            let cx = (k as f64) * x_step;
            let c_idx = asm.atoms.len();
            asm.atoms.push(Atom::new(
                [cx, 0.0, 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                next_id,
            ));
            next_id += 1;
            let b0 = asm.atoms.len();
            asm.atoms.push(Atom::new(
                [cx, -0.89, -0.89],
                Element::C,
                Hybridization::Sp3,
                0,
                next_id,
            ));
            next_id += 1;
            let b1 = asm.atoms.len();
            asm.atoms.push(Atom::new(
                [cx, 0.89, -0.89],
                Element::C,
                Hybridization::Sp3,
                0,
                next_id,
            ));
            next_id += 1;
            let h0 = asm.atoms.len();
            let mut a_h0 = Atom::new(
                [cx - 0.275, 0.0, 1.055],
                Element::H,
                Hybridization::Terminal,
                0,
                next_id,
            );
            a_h0.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
            next_id += 1;
            asm.atoms.push(a_h0);
            let h1 = asm.atoms.len();
            let mut a_h1 = Atom::new(
                [cx + 0.275, 0.0, 1.055],
                Element::H,
                Hybridization::Terminal,
                0,
                next_id,
            );
            a_h1.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
            next_id += 1;
            asm.atoms.push(a_h1);

            for nbr in [b0, b1, h0, h1] {
                asm.atoms[c_idx].add_bond(nbr, BondOrder::Single);
                asm.atoms[nbr].add_bond(c_idx, BondOrder::Single);
            }
            h_pairs.push((c_idx, h0, h1));
        }

        let mut pos = asm.posed_positions();
        precondition_flexure_passivants(&asm, 0, &mut pos);

        for &(c_idx, h0, h1) in &h_pairs {
            let d_ch0 = (pos[h0] - pos[c_idx]).length();
            let d_ch1 = (pos[h1] - pos[c_idx]).length();
            assert!((d_ch0 - 1.09).abs() < 0.02, "C-H length drifted: {d_ch0}");
            assert!((d_ch1 - 1.09).abs() < 0.02, "C-H length drifted: {d_ch1}");
            let d_gem = (pos[h0] - pos[h1]).length();
            assert!(
                d_gem >= 1.55,
                "pinched geminal H-C-H must restore >= 1.55 Å, got {d_gem:.3} Å"
            );
        }
        // Adjacent non-bonded H atoms on neighboring carbons must separate cleanly via canting.
        let d_adj = (pos[h_pairs[0].2] - pos[h_pairs[1].1]).length();
        assert!(
            d_adj >= 1.35,
            "adjacent (100):2H hydrogens must cant cleanly >= 1.35 Å, got {d_adj:.3} Å"
        );
    }
}

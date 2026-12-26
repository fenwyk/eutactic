//! General numerical `6×6` Cartesian stiffness/compliance tensor and 300 K equipartition
//! thermal positional & angular jitter probe for any [`Assembly`] or declarative recipe.
//!
//! Uses central-difference 6-DOF rigid perturbations (`±δx, ±δy, ±δz, ±δθx, ±δθy, ±δθz`) on a
//! target part about its center of mass with constrained FIRE relaxation of all remaining mobile
//! atoms, returning SI tensors directly compatible with
//! [`crate::BoundarySpringCalibration::from_stiffness_6x6`].

use eutactic_core::{Assembly, Element};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::delta_mlp::{
    DeltaPotentialError, TwoScaleDeltaPotential, evaluate_forces_with_two_scale_delta,
};
use crate::fire::{FireConfig, evaluate_forces, relax_fire_cpu, relax_fire_cpu_with_delta};
use crate::forcefield::ForceFieldTopology;
use crate::steric_bridge::EV_PER_ANGSTROM_TO_NEWTON;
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
}

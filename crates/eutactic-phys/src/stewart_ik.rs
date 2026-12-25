//! Exact 6-DOF Stewart Platform (Hexapod) inverse kinematics, analytical `6×6` Jacobian &
//! Cartesian stiffness/compliance tensor (`K_eff = J^T diag(k) J`), and 300 K equipartition
//! thermal positional & angular RMS jitter analysis.

use std::f64::consts::TAU;

use eutactic_core::CntSpec;
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};

/// Exact 2019 SI Boltzmann constant (`J / K`).
pub const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;

/// Effective Young's modulus of an armchair single-wall carbon nanotube (`1.0 TPa = 1e12 N/m²`).
const CNT_YOUNG_MODULUS_PA: f64 = 1.0e12;

/// Effective graphene wall thickness (`0.34 nm = 3.4e-10 m`).
const CNT_WALL_THICKNESS_M: f64 = 3.4e-10;

/// 6-DOF end-effector pose relative to the hexapod's nominal neutral height (`Å` & degrees).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct StewartPose {
    /// Lateral X offset in Ångströms.
    pub tx_angstrom: f64,
    /// Lateral Y offset in Ångströms.
    pub ty_angstrom: f64,
    /// Vertical Z offset from nominal height in Ångströms.
    pub tz_angstrom: f64,
    /// Roll angle about X in degrees.
    pub rx_deg: f64,
    /// Pitch angle about Y in degrees.
    pub ry_deg: f64,
    /// Yaw / twist angle about Z in degrees.
    pub rz_deg: f64,
}

impl StewartPose {
    /// Returns the world-space orientation quaternion (`XYZ` intrinsic Euler).
    #[must_use]
    pub fn rotation(&self) -> DQuat {
        DQuat::from_euler(
            EulerRot::XYZ,
            self.rx_deg.to_radians(),
            self.ry_deg.to_radians(),
            self.rz_deg.to_radians(),
        )
    }

    /// Linearly interpolates between two 6-DOF poses with quintic minimum-jerk parameter `u ∈ [0, 1]`.
    #[must_use]
    pub fn lerp_minimum_jerk(a: Self, b: Self, t: f64) -> Self {
        let u = t.clamp(0.0, 1.0);
        let s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
        Self {
            tx_angstrom: a.tx_angstrom + (b.tx_angstrom - a.tx_angstrom) * s,
            ty_angstrom: a.ty_angstrom + (b.ty_angstrom - a.ty_angstrom) * s,
            tz_angstrom: a.tz_angstrom + (b.tz_angstrom - a.tz_angstrom) * s,
            rx_deg: a.rx_deg + (b.rx_deg - a.rx_deg) * s,
            ry_deg: a.ry_deg + (b.ry_deg - a.ry_deg) * s,
            rz_deg: a.rz_deg + (b.rz_deg - a.rz_deg) * s,
        }
    }
}

/// Kinematic anchor geometry of a 6-DOF diamondoid/CNT Stewart Platform hexapod.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StewartGeometry {
    /// Six base attachment joint centers on the base ring (`Å`).
    pub base_anchors: [DVec3; 6],
    /// Six platform attachment joint centers in the end-effector's local frame (`Å`).
    pub platform_anchors_local: [DVec3; 6],
    /// Nominal neutral height of the end-effector platform above the base ring (`Å`).
    pub nominal_height_angstrom: f64,
    /// Local tool-tip apex position relative to the end-effector platform center (`Å`).
    pub tool_tip_local: DVec3,
    /// Outer telescoping CNT chiral index `(n, n)`.
    pub outer_cnt_n: u32,
    /// Inner telescoping CNT chiral index `(n, n)`.
    pub inner_cnt_n: u32,
}

impl StewartGeometry {
    /// Constructs a symmetric 6-6 triangulated hexapod anchor layout (3 paired joints on base
    /// rotated 60° from 3 paired joints on the end-effector platform).
    #[must_use]
    pub fn symmetric_hexapod(
        base_radius_angstrom: f64,
        platform_radius_angstrom: f64,
        nominal_height_angstrom: f64,
        pair_half_sep_deg: f64,
        outer_cnt_n: u32,
        inner_cnt_n: u32,
        tool_tip_height_angstrom: f64,
    ) -> Self {
        let sep = pair_half_sep_deg.to_radians();
        let mut base_anchors = [DVec3::ZERO; 6];
        let mut platform_anchors_local = [DVec3::ZERO; 6];

        // Pair base joints around 0°, 120°, 240° and platform joints around 60°, 180°, 300°
        // so adjacent struts form stiff alternating triangles.
        let base_angles = [
            -sep,
            sep,
            TAU / 3.0 - sep,
            TAU / 3.0 + sep,
            2.0 * TAU / 3.0 - sep,
            2.0 * TAU / 3.0 + sep,
        ];
        // Pair each base joint with the nearest platform joint on the adjacent vertex.
        let plat_angles = [
            -TAU / 6.0 + sep,
            TAU / 6.0 - sep,
            TAU / 6.0 + sep,
            TAU / 2.0 - sep,
            TAU / 2.0 + sep,
            5.0 * TAU / 6.0 - sep,
        ];

        for k in 0..6 {
            let (sb, cb) = base_angles[k].sin_cos();
            base_anchors[k] = DVec3::new(base_radius_angstrom * cb, base_radius_angstrom * sb, 0.0);
            let (sp, cp) = plat_angles[k].sin_cos();
            platform_anchors_local[k] = DVec3::new(
                platform_radius_angstrom * cp,
                platform_radius_angstrom * sp,
                0.0,
            );
        }

        Self {
            base_anchors,
            platform_anchors_local,
            nominal_height_angstrom,
            tool_tip_local: DVec3::new(0.0, 0.0, tool_tip_height_angstrom),
            outer_cnt_n,
            inner_cnt_n,
        }
    }
}

/// Solved kinematics for a single telescoping strut.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrutIkSolution {
    /// Base joint anchor in world coordinates (`Å`).
    pub base_anchor: DVec3,
    /// Platform joint anchor in world coordinates (`Å`).
    pub platform_anchor: DVec3,
    /// Unit vector pointing from base anchor to platform anchor.
    pub axis: DVec3,
    /// Current center-to-center strut length (`Å`).
    pub length_angstrom: f64,
    /// Axial stroke extension relative to the neutral pose (`Å`).
    pub stroke_delta_angstrom: f64,
    /// Effective axial spring stiffness of this telescoping CNT strut (`N / m`).
    pub axial_stiffness_npm: f64,
}

/// Complete 6-DOF inverse kinematics, `6×6` Cartesian stiffness/compliance tensor, and
/// 300 K equipartition thermal-jitter analysis at the end-effector tool tip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StewartMechanicsReport {
    /// Evaluated 6-DOF pose.
    pub pose: StewartPose,
    /// World-space position of the end-effector tool-tip apex (`Å`).
    pub tool_tip_world_angstrom: DVec3,
    /// Per-strut IK geometry and axial stiffnesses.
    pub struts: [StrutIkSolution; 6],
    /// `6×6` Cartesian stiffness tensor at the tool tip (`N/m`, `N/rad`, `N·m/rad`).
    pub stiffness_6x6: [[f64; 6]; 6],
    /// `6×6` Cartesian compliance tensor `C = K⁻¹` (`m/N`, `rad/N`, `rad/(N·m)`).
    pub compliance_6x6: [[f64; 6]; 6],
    /// Translational stiffness diagonals `[K_xx, K_yy, K_zz]` at the tool tip (`N / m`).
    pub tip_stiffness_xyz_npm: [f64; 3],
    /// Rotational stiffness diagonals `[K_rx, K_ry, K_rz]` at the tool tip (`nN·nm / rad`).
    pub tip_rot_stiffness_nn_nm_rad: [f64; 3],
    /// Temperature used for thermal jitter evaluation (`K`).
    pub temperature_k: f64,
    /// Per-axis 1D thermal RMS positional jitter `[σ_x, σ_y, σ_z]` at the tool tip (`nm`).
    pub tip_jitter_xyz_nm: [f64; 3],
    /// Total 3D isotropic RMS thermal positional jitter `sqrt(σ_x² + σ_y² + σ_z²)` (`nm`).
    pub tip_jitter_3d_nm: f64,
    /// Total 3D RMS thermal angular jitter of the end-effector platform (`deg`).
    pub tip_angular_jitter_deg: f64,
    /// Translational stiffness anisotropy ratio `max(K_xyz) / min(K_xyz)`.
    pub translational_condition: f64,
    /// Whether the hexapod configuration is non-singular (`det(K) > 0` and invertible).
    pub well_conditioned: bool,
}

/// Solves exact 6-DOF inverse kinematics, `6×6` stiffness/compliance tensors, and equipartition
/// thermal RMS jitter at `temperature_k` for a Stewart Platform hexapod.
#[must_use]
pub fn solve_stewart_mechanics(
    geom: &StewartGeometry,
    pose: StewartPose,
    temperature_k: f64,
) -> StewartMechanicsReport {
    let neutral_center = DVec3::new(0.0, 0.0, geom.nominal_height_angstrom);
    let rot = pose.rotation();
    let plat_center =
        neutral_center + DVec3::new(pose.tx_angstrom, pose.ty_angstrom, pose.tz_angstrom);
    let tool_tip_world = plat_center + rot * geom.tool_tip_local;

    // Effective cross-sectional areas of the outer and inner armchair CNTs (SI m²).
    let r_out_m =
        CntSpec::carbon(geom.outer_cnt_n, geom.outer_cnt_n, 10.0).radius_angstrom() * 1e-10;
    let r_in_m =
        CntSpec::carbon(geom.inner_cnt_n, geom.inner_cnt_n, 10.0).radius_angstrom() * 1e-10;
    let area_out = TAU * r_out_m * CNT_WALL_THICKNESS_M;
    let area_in = TAU * r_in_m * CNT_WALL_THICKNESS_M;

    let mut struts = [StrutIkSolution {
        base_anchor: DVec3::ZERO,
        platform_anchor: DVec3::ZERO,
        axis: DVec3::Z,
        length_angstrom: 1.0,
        stroke_delta_angstrom: 0.0,
        axial_stiffness_npm: 100.0,
    }; 6];

    // 6x6 Jacobian J mapping [dx, dy, dz (m), rx, ry, rz (rad)] about tool_tip_world -> dL_k (m).
    let mut jac = [[0.0_f64; 6]; 6];

    for k in 0..6 {
        let b = geom.base_anchors[k];
        let p_neutral = neutral_center + geom.platform_anchors_local[k];
        let l_nom = (p_neutral - b).length();

        let p_world = plat_center + rot * geom.platform_anchors_local[k];
        let vec = p_world - b;
        let len_a = vec.length().max(1e-6);
        let axis = vec / len_a;

        // Series compliance of outer sleeve (~55% active span) + inner piston (~55% active span).
        let span_m = (0.55 * len_a * 1e-10).max(1e-10);
        let k_out = CNT_YOUNG_MODULUS_PA * area_out / span_m;
        let k_in = CNT_YOUNG_MODULUS_PA * area_in / span_m;
        let k_eff = 1.0 / (1.0 / k_out + 1.0 / k_in);

        struts[k] = StrutIkSolution {
            base_anchor: b,
            platform_anchor: p_world,
            axis,
            length_angstrom: len_a,
            stroke_delta_angstrom: len_a - l_nom,
            axial_stiffness_npm: k_eff,
        };

        let r_m = (p_world - tool_tip_world) * 1e-10;
        let r_cross_u = r_m.cross(axis);
        jac[k] = [
            axis.x,
            axis.y,
            axis.z,
            r_cross_u.x,
            r_cross_u.y,
            r_cross_u.z,
        ];
    }

    // Assemble exact 6×6 stiffness tensor K = J^T * diag(k) * J.
    let mut k_mat = [[0.0_f64; 6]; 6];
    for row in 0..6 {
        for col in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += jac[k][row] * struts[k].axial_stiffness_npm * jac[k][col];
            }
            k_mat[row][col] = acc;
        }
    }

    let (c_mat, well_conditioned) = match invert_6x6(&k_mat) {
        Some(inv) => (inv, true),
        None => ([[0.0; 6]; 6], false),
    };

    let kbt = BOLTZMANN_J_PER_K * temperature_k.max(0.0);
    let sx_nm = (kbt * c_mat[0][0].max(0.0)).sqrt() * 1e9;
    let sy_nm = (kbt * c_mat[1][1].max(0.0)).sqrt() * 1e9;
    let sz_nm = (kbt * c_mat[2][2].max(0.0)).sqrt() * 1e9;
    let s3d_nm = (sx_nm * sx_nm + sy_nm * sy_nm + sz_nm * sz_nm).sqrt();

    let s_ang_rad =
        (kbt * (c_mat[3][3].max(0.0) + c_mat[4][4].max(0.0) + c_mat[5][5].max(0.0))).sqrt();

    let k_xyz = [k_mat[0][0], k_mat[1][1], k_mat[2][2]];
    let k_min = k_xyz[0].min(k_xyz[1]).min(k_xyz[2]).max(1e-12);
    let k_max = k_xyz[0].max(k_xyz[1]).max(k_xyz[2]);

    // Convert N·m/rad -> nN·nm/rad (1 N·m = 1e18 nN·nm).
    let k_rot_nn_nm = [k_mat[3][3] * 1e18, k_mat[4][4] * 1e18, k_mat[5][5] * 1e18];

    StewartMechanicsReport {
        pose,
        tool_tip_world_angstrom: tool_tip_world,
        struts,
        stiffness_6x6: k_mat,
        compliance_6x6: c_mat,
        tip_stiffness_xyz_npm: k_xyz,
        tip_rot_stiffness_nn_nm_rad: k_rot_nn_nm,
        temperature_k,
        tip_jitter_xyz_nm: [sx_nm, sy_nm, sz_nm],
        tip_jitter_3d_nm: s3d_nm,
        tip_angular_jitter_deg: s_ang_rad.to_degrees(),
        translational_condition: k_max / k_min,
        well_conditioned,
    }
}

/// Exact `f64` Gauss-Jordan `6×6` matrix inversion with scaled partial pivoting.
fn invert_6x6(a: &[[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    // Scale angular rows/columns by `1e9` so translational (~1e2 N/m) and rotational (~1e-16 N·m/rad)
    // blocks have matched O(1) conditioning during Gaussian elimination.
    let s = [1.0, 1.0, 1.0, 1e9, 1e9, 1e9];
    let mut aug = [[0.0_f64; 12]; 6];
    for r in 0..6 {
        for c in 0..6 {
            aug[r][c] = a[r][c] * s[r] * s[c];
        }
        aug[r][6 + r] = 1.0;
    }

    for col in 0..6 {
        let mut pivot_row = col;
        let mut pivot_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-12 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let inv_pivot = 1.0 / aug[col][col];
        for entry in &mut aug[col] {
            *entry *= inv_pivot;
        }
        for r in 0..6 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor.abs() > 0.0 {
                let pivot_vals = aug[col];
                for c in 0..12 {
                    aug[r][c] -= factor * pivot_vals[c];
                }
            }
        }
    }

    let mut inv = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            inv[r][c] = aug[r][6 + c] * s[r] * s[c];
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stiffness_inversion_is_exact_and_300k_jitter_beats_005nm_gate() {
        // Test both the interactive 12 nm arm and the full-scale 24 nm arm.
        for (r_base, r_plat, height) in [(54.0, 38.0, 72.0), (110.0, 78.0, 160.0)] {
            let geom =
                StewartGeometry::symmetric_hexapod(r_base, r_plat, height, 15.0, 10, 5, 16.0);
            let rep = solve_stewart_mechanics(
                &geom,
                StewartPose {
                    tx_angstrom: 4.0,
                    ty_angstrom: -3.0,
                    tz_angstrom: 2.0,
                    rx_deg: 2.5,
                    ry_deg: -1.5,
                    rz_deg: 4.0,
                },
                300.0,
            );
            assert!(rep.well_conditioned, "expected non-singular 6x6 stiffness");

            // Verify dimensionless scaled K * C = I_6 to machine precision (scaling angular DOF by 1e9 nm/m).
            let scale = [1.0, 1.0, 1.0, 1e9, 1e9, 1e9];
            for i in 0..6 {
                for j in 0..6 {
                    let mut dot = 0.0;
                    for m in 0..6 {
                        dot += (rep.stiffness_6x6[i][m] * scale[i] * scale[m])
                            * (rep.compliance_6x6[m][j] / (scale[m] * scale[j]));
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-11,
                        "K*C[{i},{j}] = {dot} (expected {expected})"
                    );
                }
            }

            // M4 target: sub-0.05 nm 3D tip thermal positional jitter at 300 K!
            assert!(
                rep.tip_jitter_3d_nm > 0.0 && rep.tip_jitter_3d_nm < 0.05,
                "3D thermal jitter {:.4} nm exceeded 0.05 nm gate (K_xyz={:?})",
                rep.tip_jitter_3d_nm,
                rep.tip_stiffness_xyz_npm
            );
        }
    }
}

//! Atomistic rigid-body inertias, 1-DOF / 6-DOF / modal runtime states, and kinematic Jacobians.

use std::f64::consts::TAU;

use eutactic_core::{Assembly, RigidTransform};
use glam::{DMat3, DMat4, DQuat, DVec3, Mat4};
use serde::{Deserialize, Serialize};

use super::ANGSTROM_TO_M;
use super::spec::MachineJointSpec;
use crate::steric_bridge::AMU_TO_KG;
use crate::stiffness::{MAX_MODAL_MODES, ModalPartBasis};

/// Atomistic rigid-body inertial properties computed for one [`Assembly`] part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartInertia {
    /// Part identifier (`Atom::part_id`).
    pub part_id: u16,
    /// Number of atoms belonging to this part.
    pub atom_count: usize,
    /// Total atomic mass in kilograms (`kg`).
    pub mass_kg: f64,
    /// Center of mass in assembly rest coordinates (Ångströms).
    pub center_of_mass_a: [f64; 3],
    /// Principal-frame inertia tensor entries `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` about the center of
    /// mass in `kg·m²`.
    pub inertia_cm_kg_m2: [f64; 6],
}

impl PartInertia {
    /// Computes the scalar moment of inertia (`kg·m²`) about an arbitrary axis `(origin_a, dir)`
    /// via the parallel-axis theorem.
    #[must_use]
    pub fn moment_about_axis(&self, axis_origin_a: [f64; 3], axis_dir: [f64; 3]) -> f64 {
        let dir = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
        let [ixx, iyy, izz, ixy, ixz, iyz] = self.inertia_cm_kg_m2;
        let i_cm = dir.x * (ixx * dir.x + ixy * dir.y + ixz * dir.z)
            + dir.y * (ixy * dir.x + iyy * dir.y + iyz * dir.z)
            + dir.z * (ixz * dir.x + iyz * dir.y + izz * dir.z);

        let r_a = DVec3::from_array(self.center_of_mass_a) - DVec3::from_array(axis_origin_a);
        let r_perp_m = (r_a - dir * r_a.dot(dir)).length() * ANGSTROM_TO_M;
        (i_cm + self.mass_kg * r_perp_m * r_perp_m).max(1.0e-44)
    }

    /// Diagonalizes the symmetric `3×3` inertia tensor `inertia_cm_kg_m2` via exact Jacobi
    /// Givens rotations, returning `(principal_moments_kg_m2, q_prin)` where `R = DMat3::from_quat(q_prin)`
    /// is strictly right-handed (`det = +1`) and satisfies `Rᵀ I_cm R = diag(I_1, I_2, I_3)`.
    #[must_use]
    pub fn principal_axes(&self) -> (DVec3, DQuat) {
        let [ixx, iyy, izz, ixy, ixz, iyz] = self.inertia_cm_kg_m2;
        let mut a = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]];
        let mut v = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        let scale = (ixx.abs() + iyy.abs() + izz.abs()).max(1.0e-44);
        let tol = 1.0e-15 * scale;
        for _sweep in 0..24 {
            let mut max_off = 0.0_f64;
            for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
                let apq = a[p][q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= tol {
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

                let r = 3 - p - q;
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];

                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
            if max_off <= tol {
                break;
            }
        }

        let mut c0 = DVec3::new(v[0][0], v[1][0], v[2][0]).normalize_or(DVec3::X);
        let mut c1 = DVec3::new(v[0][1], v[1][1], v[2][1]);
        c1 = (c1 - c0 * c1.dot(c0)).normalize_or(DVec3::Y);
        let mut c2 = c0.cross(c1);
        if c2.length_squared() < 1.0e-12 {
            c0 = DVec3::X;
            c1 = DVec3::Y;
            c2 = DVec3::Z;
        } else {
            c2 = c2.normalize();
        }
        let rot_mat = DMat3::from_cols(c0, c1, c2);
        let q_prin = DQuat::from_mat3(&rot_mat).normalize();
        let moments = DVec3::new(
            a[0][0].max(1.0e-46),
            a[1][1].max(1.0e-46),
            a[2][2].max(1.0e-46),
        );
        (moments, q_prin)
    }
}

/// Computes exact atomistic mass, center of mass, and inertia tensor for every part in `assembly`.
#[must_use]
pub fn compute_part_inertias(assembly: &Assembly) -> Vec<PartInertia> {
    let num_parts = assembly
        .parts
        .iter()
        .map(|p| usize::from(p.id) + 1)
        .max()
        .unwrap_or(1)
        .max(
            assembly
                .atoms
                .iter()
                .map(|a| usize::from(a.part_id) + 1)
                .max()
                .unwrap_or(1),
        );

    let mut counts = vec![0usize; num_parts];
    let mut masses = vec![0.0f64; num_parts];
    let mut com_accum = vec![DVec3::ZERO; num_parts];

    for atom in &assembly.atoms {
        let pid = usize::from(atom.part_id);
        if pid < num_parts {
            let m = atom.element.mass_amu() * AMU_TO_KG;
            counts[pid] += 1;
            masses[pid] += m;
            com_accum[pid] += DVec3::from_array(atom.pos) * m;
        }
    }

    let mut coms = vec![DVec3::ZERO; num_parts];
    for pid in 0..num_parts {
        if masses[pid] > 0.0 {
            coms[pid] = com_accum[pid] / masses[pid];
        }
    }

    let mut ixx = vec![0.0f64; num_parts];
    let mut iyy = vec![0.0f64; num_parts];
    let mut izz = vec![0.0f64; num_parts];
    let mut ixy = vec![0.0f64; num_parts];
    let mut ixz = vec![0.0f64; num_parts];
    let mut iyz = vec![0.0f64; num_parts];

    for atom in &assembly.atoms {
        let pid = usize::from(atom.part_id);
        if pid < num_parts {
            let m = atom.element.mass_amu() * AMU_TO_KG;
            let r = (DVec3::from_array(atom.pos) - coms[pid]) * ANGSTROM_TO_M;
            let r2 = r.length_squared();
            ixx[pid] += m * (r2 - r.x * r.x);
            iyy[pid] += m * (r2 - r.y * r.y);
            izz[pid] += m * (r2 - r.z * r.z);
            ixy[pid] -= m * r.x * r.y;
            ixz[pid] -= m * r.x * r.z;
            iyz[pid] -= m * r.y * r.z;
        }
    }

    (0..num_parts)
        .map(|pid| PartInertia {
            part_id: u16::try_from(pid).unwrap_or(u16::MAX),
            atom_count: counts[pid],
            mass_kg: masses[pid].max(1.0e-26),
            center_of_mass_a: coms[pid].to_array(),
            inertia_cm_kg_m2: [
                ixx[pid].max(1.0e-44),
                iyy[pid].max(1.0e-44),
                izz[pid].max(1.0e-44),
                ixy[pid],
                ixz[pid],
                iyz[pid],
            ],
        })
        .collect()
}

#[derive(Debug, Clone)]
pub(super) struct FastRng {
    state: u64,
    spare: Option<f64>,
}

impl FastRng {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    pub(super) fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f64_open().clamp(1.0e-15, 1.0 - 1.0e-15);
        let u2 = self.next_f64_open();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare = Some(mag * theta.sin());
        mag * theta.cos()
    }
}

/// Precomputed runtime parameters for one primary 1-DOF joint.
#[derive(Debug, Clone)]
pub(super) struct DofRuntime {
    pub(super) joint_index: usize,
    pub(super) part_id: u16,
    pub(super) is_rotational: bool,
    pub(super) inertia_si: f64,
    pub(super) drag_si: f64,
    pub(super) transverse_stiffness_npm: f64,
}

/// Phase-space & inertial runtime state for one unconstrained 6-DOF [`MachineJointSpec::FreeRigidBody`].
#[derive(Debug, Clone)]
pub(super) struct FreeBodyState {
    pub(super) joint_index: usize,
    pub(super) part_id: u16,
    pub(super) mass_kg: f64,
    pub(super) inv_mass_kg: f64,
    /// Principal moments of inertia `(I_1, I_2, I_3)` in `kg·m²`.
    pub(super) i_prin: DVec3,
    /// Reciprocal principal moments `(1/I_1, 1/I_2, 1/I_3)`.
    pub(super) inv_i_prin: DVec3,
    /// Right-handed principal-frame orientation quaternion at assembly rest pose (`R_prin`).
    pub(super) q_prin_rest: DQuat,
    /// Center of mass in assembly rest coordinates (`Å`).
    pub(super) rest_com_a: DVec3,
    /// Nominal reference origin (`Å`) and unit axis for radial runout / axial play / tilt / drives.
    #[allow(dead_code)]
    pub(super) ref_origin_a: DVec3,
    pub(super) ref_axis: DVec3,
    /// When `true`, drives apply pure axial linear force (`N`); when `false`, axial torque (`N·m`).
    pub(super) drive_is_linear: bool,
    /// Translational and rotational Langevin friction coefficients.
    pub(super) drag_lin_ns_m: f64,
    pub(super) drag_rot_nms_rad: f64,
    /// Initial conditions (used by `reset()`).
    pub(super) pos_init_a: DVec3,
    pub(super) vel_init_ms: DVec3,
    pub(super) omega_init_rad_s: DVec3,
    // --- Dynamic 6-DOF phase-space coordinates ---
    /// World COM position in meters (`m`).
    pub(super) x_m: DVec3,
    /// Principal-to-world unit quaternion (`R = DMat3::from_quat(q_rot)`).
    pub(super) q_rot: DQuat,
    /// World linear momentum (`kg·m/s`).
    pub(super) p_lin: DVec3,
    /// Principal body-frame angular momentum (`kg·m²·rad/s`).
    pub(super) l_body: DVec3,
    /// Unwrapped cumulative twist angle (`rad`) around `ref_axis` (for gear ratio & UI telemetry).
    pub(super) unwrapped_twist_rad: f64,
    // --- Cached world-frame wrenches (`N`, `N·m`) ---
    pub(super) f_short_n: DVec3,
    pub(super) tau_short_nm: DVec3,
    pub(super) f_long_n: DVec3,
    pub(super) tau_long_nm: DVec3,
    pub(super) f_drive_n: DVec3,
    pub(super) tau_drive_nm: DVec3,
    pub(super) f_damp_n: DVec3,
    pub(super) tau_damp_nm: DVec3,
}

impl FreeBodyState {
    pub(super) fn from_spec(
        joint_index: usize,
        joint: &MachineJointSpec,
        inertia_rec: &PartInertia,
    ) -> Option<Self> {
        let MachineJointSpec::FreeRigidBody {
            part_id,
            reference_origin_a,
            reference_axis,
            drag_linear_ns_m,
            drag_rotational_nms_rad,
            pos_init_a,
            vel_init_m_s,
            omega_init_rad_s,
            drive_is_linear,
            ..
        } = joint
        else {
            return None;
        };
        let (i_prin, q_prin_rest) = inertia_rec.principal_axes();
        let inv_i_prin = DVec3::new(1.0 / i_prin.x, 1.0 / i_prin.y, 1.0 / i_prin.z);
        let mass_kg = inertia_rec.mass_kg.max(1.0e-26);
        let rest_com_a = DVec3::from_array(inertia_rec.center_of_mass_a);
        let axis = DVec3::from_array(*reference_axis).normalize_or(DVec3::Z);
        let pos0_a = DVec3::from_array(*pos_init_a);
        let vel0_ms = DVec3::from_array(*vel_init_m_s);
        let omega0 = DVec3::from_array(*omega_init_rad_s);
        let omega_b0 = q_prin_rest.conjugate() * omega0;
        let l_body0 = omega_b0 * i_prin;

        Some(Self {
            joint_index,
            part_id: *part_id,
            mass_kg,
            inv_mass_kg: 1.0 / mass_kg,
            i_prin,
            inv_i_prin,
            q_prin_rest,
            rest_com_a,
            ref_origin_a: DVec3::from_array(*reference_origin_a),
            ref_axis: axis,
            drive_is_linear: *drive_is_linear,
            drag_lin_ns_m: drag_linear_ns_m.max(0.0),
            drag_rot_nms_rad: drag_rotational_nms_rad.max(0.0),
            pos_init_a: pos0_a,
            vel_init_ms: vel0_ms,
            omega_init_rad_s: omega0,
            x_m: (rest_com_a + pos0_a) * ANGSTROM_TO_M,
            q_rot: q_prin_rest,
            p_lin: vel0_ms * mass_kg,
            l_body: l_body0,
            unwrapped_twist_rad: 0.0,
            f_short_n: DVec3::ZERO,
            tau_short_nm: DVec3::ZERO,
            f_long_n: DVec3::ZERO,
            tau_long_nm: DVec3::ZERO,
            f_drive_n: DVec3::ZERO,
            tau_drive_nm: DVec3::ZERO,
            f_damp_n: DVec3::ZERO,
            tau_damp_nm: DVec3::ZERO,
        })
    }

    pub(super) fn reset(&mut self) {
        self.x_m = (self.rest_com_a + self.pos_init_a) * ANGSTROM_TO_M;
        self.q_rot = self.q_prin_rest;
        self.p_lin = self.vel_init_ms * self.mass_kg;
        let omega_b0 = self.q_prin_rest.conjugate() * self.omega_init_rad_s;
        self.l_body = omega_b0 * self.i_prin;
        self.unwrapped_twist_rad = 0.0;
        self.f_short_n = DVec3::ZERO;
        self.tau_short_nm = DVec3::ZERO;
        self.f_long_n = DVec3::ZERO;
        self.tau_long_nm = DVec3::ZERO;
        self.f_drive_n = DVec3::ZERO;
        self.tau_drive_nm = DVec3::ZERO;
        self.f_damp_n = DVec3::ZERO;
        self.tau_damp_nm = DVec3::ZERO;
    }

    /// World-space [`RigidTransform`] mapping rest-frame atomic coordinates (`Å`) to live world (`Å`).
    #[inline]
    pub(super) fn world_transform(&self) -> RigidTransform {
        let rotation = (self.q_rot * self.q_prin_rest.conjugate()).normalize();
        let world_com_a = self.x_m / ANGSTROM_TO_M;
        RigidTransform {
            rotation,
            translation: world_com_a - rotation * self.rest_com_a,
        }
    }

    /// Instantaneous world-frame angular velocity (`rad/s`).
    #[inline]
    pub(super) fn omega_world(&self) -> DVec3 {
        self.q_rot * (self.l_body * self.inv_i_prin)
    }

    /// Instantaneous world-frame angular momentum (`kg·m²·rad/s`).
    #[inline]
    pub(super) fn ang_mom_world(&self) -> DVec3 {
        self.q_rot * self.l_body
    }

    /// Exact 6-DOF translational + rotational kinetic energy (`J`).
    #[inline]
    pub(super) fn kinetic_energy_j(&self) -> f64 {
        let ke_lin = 0.5 * self.p_lin.length_squared() * self.inv_mass_kg;
        let ke_rot = 0.5
            * (self.l_body.x * self.l_body.x * self.inv_i_prin.x
                + self.l_body.y * self.l_body.y * self.inv_i_prin.y
                + self.l_body.z * self.l_body.z * self.inv_i_prin.z);
        ke_lin + ke_rot
    }

    /// Computes live `(radial_runout_pm, axial_play_pm, shaft_tilt_deg)` relative to rest pose.
    #[inline]
    pub(super) fn runout_axial_tilt(&self) -> (f64, f64, f64) {
        let disp_a = (self.x_m / ANGSTROM_TO_M) - self.rest_com_a;
        let axial_a = disp_a.dot(self.ref_axis);
        let radial_a = (disp_a - self.ref_axis * axial_a).length();
        let rot = (self.q_rot * self.q_prin_rest.conjugate()).normalize();
        let live_axis = (rot * self.ref_axis).normalize_or(self.ref_axis);
        let tilt_deg = live_axis
            .dot(self.ref_axis)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        (radial_a * 100.0, axial_a * 100.0, tilt_deg)
    }

    /// Performs one elementary Dullweber–Leimkuhler–McLachlan free-rotation step `R_k(dt)` about
    /// principal axis `axis` (`0=X, 1=Y, 2=Z`), symplectically preserving `||q|| = 1`, `||L_b||`,
    /// and world angular momentum `R L_b` to machine precision.
    #[inline]
    fn dlm_rot_step(&mut self, axis: usize, dt: f64) {
        let omega_k = match axis {
            0 => self.l_body.x * self.inv_i_prin.x,
            1 => self.l_body.y * self.inv_i_prin.y,
            _ => self.l_body.z * self.inv_i_prin.z,
        };
        let alpha = omega_k * dt;
        let (sh, ch) = (0.5 * alpha).sin_cos();
        let dq = match axis {
            0 => DQuat::from_xyzw(sh, 0.0, 0.0, ch),
            1 => DQuat::from_xyzw(0.0, sh, 0.0, ch),
            _ => DQuat::from_xyzw(0.0, 0.0, sh, ch),
        };
        self.q_rot = (self.q_rot * dq).normalize();

        let (sa, ca) = alpha.sin_cos();
        match axis {
            0 => {
                let ly = ca * self.l_body.y + sa * self.l_body.z;
                let lz = -sa * self.l_body.y + ca * self.l_body.z;
                self.l_body.y = ly;
                self.l_body.z = lz;
            }
            1 => {
                let lx = ca * self.l_body.x - sa * self.l_body.z;
                let lz = sa * self.l_body.x + ca * self.l_body.z;
                self.l_body.x = lx;
                self.l_body.z = lz;
            }
            _ => {
                let lx = ca * self.l_body.x + sa * self.l_body.y;
                let ly = -sa * self.l_body.x + ca * self.l_body.y;
                self.l_body.x = lx;
                self.l_body.y = ly;
            }
        }
    }

    /// Performs the 5-step symmetric DLM free-rotation drift `R_1(dt/2) R_2(dt/2) R_3(dt) R_2(dt/2) R_1(dt/2)`
    /// plus exact linear COM drift `x += dt * p / M`.
    #[inline]
    pub(super) fn drift_a(&mut self, dt: f64) {
        self.x_m += dt * (self.p_lin * self.inv_mass_kg);
        let omega_mid = self.omega_world();
        self.unwrapped_twist_rad += omega_mid.dot(self.ref_axis) * dt;
        let half = 0.5 * dt;
        self.dlm_rot_step(0, half);
        self.dlm_rot_step(1, half);
        self.dlm_rot_step(2, dt);
        self.dlm_rot_step(1, half);
        self.dlm_rot_step(0, half);
    }
}

/// Symplectic reduced-order covalent modal oscillator state for one elastic sub-part.
#[derive(Debug, Clone)]
pub(super) struct ModalRuntime {
    pub(super) part_id: u16,
    pub(super) n_modes: usize,
    pub(super) mass_kg: [f64; MAX_MODAL_MODES],
    pub(super) inv_mass_kg: [f64; MAX_MODAL_MODES],
    pub(super) stiffness_npm: [f64; MAX_MODAL_MODES],
    pub(super) omega_rad_s: [f64; MAX_MODAL_MODES],
    pub(super) damping_ns_m: [f64; MAX_MODAL_MODES],
    pub(super) u_m: [f64; MAX_MODAL_MODES],
    pub(super) p_u: [f64; MAX_MODAL_MODES],
    pub(super) q_short_n: [f64; MAX_MODAL_MODES],
    pub(super) q_long_n: [f64; MAX_MODAL_MODES],
}

impl ModalRuntime {
    pub(super) fn from_basis(basis: &ModalPartBasis) -> Self {
        let n_modes = basis.modes.len().min(MAX_MODAL_MODES);
        let mut mass_kg = [1.0e-24; MAX_MODAL_MODES];
        let mut inv_mass_kg = [1.0e24; MAX_MODAL_MODES];
        let mut stiffness_npm = [1.0; MAX_MODAL_MODES];
        let mut omega_rad_s = [0.0; MAX_MODAL_MODES];
        let mut damping_ns_m = [0.0; MAX_MODAL_MODES];
        for (m, mode) in basis.modes.iter().take(n_modes).enumerate() {
            let mass = mode.modal_mass_kg.max(1.0e-27);
            let k = mode.modal_stiffness_npm.max(1.0e-6);
            mass_kg[m] = mass;
            inv_mass_kg[m] = 1.0 / mass;
            stiffness_npm[m] = k;
            omega_rad_s[m] = (k / mass).sqrt();
            damping_ns_m[m] = mode.modal_damping_ns_m.max(0.0);
        }
        Self {
            part_id: basis.part_id,
            n_modes,
            mass_kg,
            inv_mass_kg,
            stiffness_npm,
            omega_rad_s,
            damping_ns_m,
            u_m: [0.0; MAX_MODAL_MODES],
            p_u: [0.0; MAX_MODAL_MODES],
            q_short_n: [0.0; MAX_MODAL_MODES],
            q_long_n: [0.0; MAX_MODAL_MODES],
        }
    }

    pub(super) fn reset(&mut self) {
        self.u_m = [0.0; MAX_MODAL_MODES];
        self.p_u = [0.0; MAX_MODAL_MODES];
        self.q_short_n = [0.0; MAX_MODAL_MODES];
        self.q_long_n = [0.0; MAX_MODAL_MODES];
    }

    #[inline]
    pub(super) fn kinetic_energy_j(&self) -> f64 {
        let mut ke = 0.0;
        for m in 0..self.n_modes {
            ke += 0.5 * self.p_u[m] * self.p_u[m] * self.inv_mass_kg[m];
        }
        ke
    }

    #[inline]
    pub(super) fn potential_energy_j(&self) -> f64 {
        let mut u = 0.0;
        for m in 0..self.n_modes {
            u += 0.5 * self.stiffness_npm[m] * self.u_m[m] * self.u_m[m];
        }
        u
    }

    /// Exact symplectic trigonometric propagation of the covalent harmonic oscillator
    /// `H = p²/(2M) + ½ K u²` over duration `dt` (unconditionally stable at any THz frequency).
    #[inline]
    pub(super) fn drift_harmonic_a(&mut self, dt: f64) {
        for m in 0..self.n_modes {
            let w = self.omega_rad_s[m];
            let theta = w * dt;
            let c = theta.cos();
            let s = theta.sin();
            let u0 = self.u_m[m];
            let p0 = self.p_u[m];
            let mw = self.mass_kg[m] * w;
            self.u_m[m] = c * u0 + (s / mw) * p0;
            self.p_u[m] = -mw * s * u0 + c * p0;
        }
    }

    #[inline]
    pub(super) fn peak_deflection_pm(&self) -> f64 {
        let sum_m: f64 = self.u_m.iter().take(self.n_modes).map(|v| v.abs()).sum();
        sum_m * 1.0e12
    }
}

/// Stateful coupled BAOAB multibody simulator with exact First-Law energy tracking and
/// Exact instantaneous unit spatial velocity `(v_lin_ms_per_qdot, omega_rad_s_per_qdot)` at
/// world point `world_point_a` (`Å`) produced by a unit generalized velocity `q̇ = 1` on `joint`
/// whose parent frame sits at `parent_tf`.
///
/// Using this exact same Jacobian column for both forward velocity accumulation (`v = Σ J_d q̇_d`)
/// and transpose wrench projection (`Q_d = J_dᵀ W`) guarantees exact virtual-work energy
/// conservation (`Σ Q_d q̇_d ≡ F·v + τ·ω ≡ -dU/dt`) across arbitrary joint trees.
pub(super) fn joint_unit_velocity(
    joint: &MachineJointSpec,
    parent_tf: RigidTransform,
    world_point_a: DVec3,
) -> (DVec3, DVec3) {
    match joint {
        MachineJointSpec::RevoluteBearing {
            axis_origin_a,
            axis_dir,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
            let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
            (axis_w.cross(r_m), axis_w)
        }
        MachineJointSpec::PrismaticSlide { axis_dir, .. } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            (axis_w, DVec3::ZERO)
        }
        MachineJointSpec::HelicalScrew {
            axis_origin_a,
            axis_dir,
            pitch_a_per_rev,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
            let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
            let lead_m_per_rad = (*pitch_a_per_rev * ANGSTROM_TO_M) / TAU;
            (axis_w.cross(r_m) + axis_w * lead_m_per_rad, axis_w)
        }
        MachineJointSpec::StewartStrut {
            base_anchor_a,
            platform_anchor_a,
            ..
        } => {
            let dir_local = (DVec3::from_array(*platform_anchor_a)
                - DVec3::from_array(*base_anchor_a))
            .normalize_or(DVec3::Z);
            let dir_w = (parent_tf.rotation * dir_local).normalize_or(DVec3::Z);
            (dir_w, DVec3::ZERO)
        }
        MachineJointSpec::CompliantFlexure {
            axis_origin_a,
            axis_dir,
            is_rotational,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            if *is_rotational {
                let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
                let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
                (axis_w.cross(r_m), axis_w)
            } else {
                (axis_w, DVec3::ZERO)
            }
        }
        MachineJointSpec::GearMesh { .. }
        | MachineJointSpec::HardStop { .. }
        | MachineJointSpec::FreeRigidBody { .. } => (DVec3::ZERO, DVec3::ZERO),
    }
}

/// Converts a single primary joint coordinate `q` into its local [`RigidTransform`] (Ångströms).
pub(super) fn local_joint_transform(joint: &MachineJointSpec, q: f64) -> RigidTransform {
    match joint {
        MachineJointSpec::RevoluteBearing {
            axis_origin_a,
            axis_dir,
            ..
        } => {
            let origin = DVec3::from_array(*axis_origin_a);
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            let rot = DQuat::from_axis_angle(axis, q);
            RigidTransform {
                translation: origin - rot * origin,
                rotation: rot,
            }
        }
        MachineJointSpec::PrismaticSlide { axis_dir, .. } => {
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            RigidTransform {
                translation: axis * (q / ANGSTROM_TO_M),
                rotation: DQuat::IDENTITY,
            }
        }
        MachineJointSpec::HelicalScrew {
            axis_origin_a,
            axis_dir,
            pitch_a_per_rev,
            ..
        } => {
            let origin = DVec3::from_array(*axis_origin_a);
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            let rot = DQuat::from_axis_angle(axis, q);
            let axial_a = (q / TAU) * (*pitch_a_per_rev);
            RigidTransform {
                translation: origin - rot * origin + axis * axial_a,
                rotation: rot,
            }
        }
        MachineJointSpec::StewartStrut {
            base_anchor_a,
            platform_anchor_a,
            ..
        } => {
            let dir = (DVec3::from_array(*platform_anchor_a) - DVec3::from_array(*base_anchor_a))
                .normalize_or(DVec3::Z);
            RigidTransform {
                translation: dir * (q / ANGSTROM_TO_M),
                rotation: DQuat::IDENTITY,
            }
        }
        MachineJointSpec::CompliantFlexure {
            axis_origin_a,
            axis_dir,
            is_rotational,
            ..
        } => {
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            if *is_rotational {
                let origin = DVec3::from_array(*axis_origin_a);
                let rot = DQuat::from_axis_angle(axis, q);
                RigidTransform {
                    translation: origin - rot * origin,
                    rotation: rot,
                }
            } else {
                RigidTransform {
                    translation: axis * (q / ANGSTROM_TO_M),
                    rotation: DQuat::IDENTITY,
                }
            }
        }
        MachineJointSpec::GearMesh { .. }
        | MachineJointSpec::HardStop { .. }
        | MachineJointSpec::FreeRigidBody { .. } => RigidTransform::IDENTITY,
    }
}

/// Composes two [`RigidTransform`]s: `parent ∘ child`.
pub(super) fn compose_rigid(parent: RigidTransform, child: RigidTransform) -> RigidTransform {
    RigidTransform {
        translation: parent.translation + parent.rotation * child.translation,
        rotation: (parent.rotation * child.rotation).normalize(),
    }
}

/// Converts a double-precision [`RigidTransform`] to a column-major `f32` `4×4` matrix for WGSL.
#[must_use]
pub fn rigid_to_mat4_f32(tf: RigidTransform) -> [[f32; 4]; 4] {
    let m64 = DMat4::from_rotation_translation(tf.rotation, tf.translation);
    let m32 = Mat4::from_cols_array_2d(&[
        [
            m64.x_axis.x as f32,
            m64.x_axis.y as f32,
            m64.x_axis.z as f32,
            m64.x_axis.w as f32,
        ],
        [
            m64.y_axis.x as f32,
            m64.y_axis.y as f32,
            m64.y_axis.z as f32,
            m64.y_axis.w as f32,
        ],
        [
            m64.z_axis.x as f32,
            m64.z_axis.y as f32,
            m64.z_axis.z as f32,
            m64.z_axis.w as f32,
        ],
        [
            m64.w_axis.x as f32,
            m64.w_axis.y as f32,
            m64.w_axis.z as f32,
            m64.w_axis.w as f32,
        ],
    ]);
    m32.to_cols_array_2d()
}

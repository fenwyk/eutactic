//! Analytical velocity servos, explicit external drives, and live joint drive/stop controls.

use glam::DVec3;

use super::MultibodySimulation;
use super::spec::{JointDriveKind, MachineDriveSpec, MachineJointSpec};

impl MultibodySimulation {
    /// Returns `true` if any external mechanical drive currently targets `joint_index`.
    #[must_use]
    pub fn is_joint_driven(&self, joint_index: usize) -> bool {
        self.spec
            .drives
            .iter()
            .any(|d| d.target_joint() == joint_index)
    }

    /// Toggles whether `joint_index` is actively driven or free-coasting, adding a physically
    /// scaled default drive when enabling a previously unpowered primary DOF joint.
    pub fn set_joint_driven(&mut self, joint_index: usize, driven: bool) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let currently_driven = self.is_joint_driven(joint_index);
        if currently_driven == driven {
            return false;
        }
        if !driven {
            self.spec.drives.retain(|d| d.target_joint() != joint_index);
        } else if let Some(joint) = self.spec.joints.get(joint_index) {
            let drive = if joint.is_rotational() {
                MachineDriveSpec::VelocityServo {
                    name: format!("{} Motor", joint.name()),
                    target_joint: joint_index,
                    target_vel_si: 6.0e8,
                    kp_si: 3.0e-27,
                    max_effort_si: 2.0e-18,
                }
            } else {
                MachineDriveSpec::ConstantTorque {
                    name: format!("{} Actuator", joint.name()),
                    target_joint: joint_index,
                    effort_si: 1.5e-10,
                }
            };
            self.spec.drives.push(drive);
        }
        self.evaluate_forces();
        true
    }

    /// Returns the corrugation PMF barrier (`meV`) for a bearing, slide, or screw joint.
    #[must_use]
    pub fn joint_pmf_amplitude_mev(&self, joint_index: usize) -> Option<f64> {
        match self.spec.joints.get(joint_index)? {
            MachineJointSpec::RevoluteBearing {
                pmf_amplitude_mev, ..
            }
            | MachineJointSpec::PrismaticSlide {
                pmf_amplitude_mev, ..
            }
            | MachineJointSpec::HelicalScrew {
                pmf_amplitude_mev, ..
            } => Some(*pmf_amplitude_mev),
            _ => None,
        }
    }

    /// Updates the corrugation PMF barrier (`meV`) for a bearing, slide, or screw joint while
    /// shifting `initial_mech_j` by the instantaneous potential jump so First-Law drift remains clean.
    pub fn set_joint_pmf_amplitude(&mut self, joint_index: usize, amplitude_mev: f64) -> bool {
        let clamped = amplitude_mev.clamp(0.0, 5000.0);
        let old_u = self.potential_j;
        let updated = match self.spec.joints.get_mut(joint_index) {
            Some(
                MachineJointSpec::RevoluteBearing {
                    pmf_amplitude_mev, ..
                }
                | MachineJointSpec::PrismaticSlide {
                    pmf_amplitude_mev, ..
                }
                | MachineJointSpec::HelicalScrew {
                    pmf_amplitude_mev, ..
                },
            ) => {
                *pmf_amplitude_mev = clamped;
                true
            }
            _ => false,
        };
        if updated {
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
        }
        updated
    }

    /// Returns `(value, unit_label)` for the primary drive target acting on `joint_index`.
    #[must_use]
    pub fn joint_drive_target_si(&self, joint_index: usize) -> Option<(f64, &'static str)> {
        let is_rot = self
            .spec
            .joints
            .get(joint_index)
            .map(MachineJointSpec::is_rotational)
            .unwrap_or(true);
        let drive = self
            .spec
            .drives
            .iter()
            .find(|d| d.target_joint() == joint_index)?;
        match drive {
            MachineDriveSpec::VelocityServo { target_vel_si, .. } => {
                Some((*target_vel_si, if is_rot { "rad/s" } else { "m/s" }))
            }
            MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                Some((*effort_si, if is_rot { "N·m" } else { "N" }))
            }
            MachineDriveSpec::HarmonicOscillator { amplitude_si, .. } => {
                Some((*amplitude_si, if is_rot { "N·m" } else { "N" }))
            }
        }
    }

    /// Multiplies the drive target (speed, torque, or force amplitude) on `joint_index` by `factor`.
    pub fn scale_joint_drive_target(&mut self, joint_index: usize, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let is_rot = self
            .spec
            .joints
            .get(joint_index)
            .map(MachineJointSpec::is_rotational)
            .unwrap_or(true);
        let mut changed = false;
        for drive in &mut self.spec.drives {
            if drive.target_joint() != joint_index {
                continue;
            }
            match drive {
                MachineDriveSpec::VelocityServo {
                    target_vel_si,
                    max_effort_si,
                    ..
                } => {
                    let sign = if *target_vel_si < 0.0 { -1.0 } else { 1.0 };
                    let (v_min, v_max, f_min, f_max) = if is_rot {
                        (1.0e5, 5.0e11, 1.0e-20, 5.0e-16)
                    } else {
                        (1.0e-2, 1.0e4, 1.0e-13, 1.0e-7)
                    };
                    let mag = (target_vel_si.abs().max(v_min) * factor).clamp(v_min, v_max);
                    *target_vel_si = sign * mag;
                    *max_effort_si = (max_effort_si.abs().max(f_min) * factor).clamp(f_min, f_max);
                    changed = true;
                }
                MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                    let sign = if *effort_si < 0.0 { -1.0 } else { 1.0 };
                    let mag = (effort_si.abs().max(1.0e-21) * factor).clamp(1.0e-21, 1.0e-7);
                    *effort_si = sign * mag;
                    changed = true;
                }
                MachineDriveSpec::HarmonicOscillator { amplitude_si, .. } => {
                    *amplitude_si =
                        (amplitude_si.abs().max(1.0e-21) * factor).clamp(1.0e-21, 1.0e-7);
                    changed = true;
                }
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
        }
        changed
    }

    /// Returns the active drive waveform kind on `joint_index`, if driven.
    #[must_use]
    pub fn joint_drive_kind(&self, joint_index: usize) -> Option<JointDriveKind> {
        let drive = self
            .spec
            .drives
            .iter()
            .find(|d| d.target_joint() == joint_index)?;
        Some(match drive {
            MachineDriveSpec::VelocityServo { .. } => JointDriveKind::VelocityServo,
            MachineDriveSpec::ConstantTorque { .. } => JointDriveKind::ConstantTorque,
            MachineDriveSpec::HarmonicOscillator { .. } => JointDriveKind::HarmonicOscillator,
        })
    }

    /// Returns the harmonic drive frequency in `GHz` if `joint_index` is driven harmonically.
    #[must_use]
    pub fn joint_harmonic_freq_ghz(&self, joint_index: usize) -> Option<f64> {
        self.spec.drives.iter().find_map(|d| match d {
            MachineDriveSpec::HarmonicOscillator {
                target_joint,
                frequency_hz,
                ..
            } if *target_joint == joint_index => Some(frequency_hz * 1.0e-9),
            _ => None,
        })
    }

    /// Switches (or enables) the drive waveform on `joint_index` to `kind` with sensible
    /// nanomechanical defaults, preserving live simulation state.
    pub fn set_joint_drive_kind(&mut self, joint_index: usize, kind: JointDriveKind) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let Some(joint) = self.spec.joints.get(joint_index) else {
            return false;
        };
        let j_name = joint.name().to_string();
        let is_rot = joint.is_rotational();
        let new_drive = match kind {
            JointDriveKind::VelocityServo => MachineDriveSpec::VelocityServo {
                name: format!("{j_name} Servo"),
                target_joint: joint_index,
                target_vel_si: if is_rot { 6.0e8 } else { 2.0 },
                kp_si: if is_rot { 3.0e-27 } else { 5.0e-12 },
                max_effort_si: if is_rot { 2.0e-18 } else { 5.0e-10 },
            },
            JointDriveKind::ConstantTorque => MachineDriveSpec::ConstantTorque {
                name: format!("{j_name} Drive"),
                target_joint: joint_index,
                effort_si: if is_rot { 5.0e-19 } else { 1.5e-10 },
            },
            JointDriveKind::HarmonicOscillator => MachineDriveSpec::HarmonicOscillator {
                name: format!("{j_name} Harmonic"),
                target_joint: joint_index,
                amplitude_si: if is_rot { 6.5e-19 } else { 2.0e-10 },
                frequency_hz: 1.0e10,
                phase_rad: 0.0,
            },
        };
        if let Some(slot) = self
            .spec
            .drives
            .iter_mut()
            .find(|d| d.target_joint() == joint_index)
        {
            *slot = new_drive;
        } else {
            self.spec.drives.push(new_drive);
        }
        self.evaluate_forces();
        true
    }

    /// Cycles the active drive waveform on `joint_index` (`Servo -> Torque -> Harmonic -> Servo`).
    pub fn cycle_joint_drive_kind(&mut self, joint_index: usize) -> Option<JointDriveKind> {
        let next = self
            .joint_drive_kind(joint_index)
            .map_or(JointDriveKind::HarmonicOscillator, JointDriveKind::next);
        self.set_joint_drive_kind(joint_index, next).then_some(next)
    }

    /// Sets the harmonic drive frequency (`GHz`, clamped to `0.5..=200.0 GHz`) on `joint_index`.
    pub fn set_joint_harmonic_freq_ghz(&mut self, joint_index: usize, freq_ghz: f64) -> bool {
        if !freq_ghz.is_finite() {
            return false;
        }
        let clamped_hz = freq_ghz.clamp(0.5, 200.0) * 1.0e9;
        let mut changed = false;
        for drive in &mut self.spec.drives {
            if let MachineDriveSpec::HarmonicOscillator {
                target_joint,
                frequency_hz,
                ..
            } = drive
                && *target_joint == joint_index
            {
                *frequency_hz = clamped_hz;
                changed = true;
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
        }
        changed
    }

    /// Returns `(min_q, max_q)` for any active [`MachineJointSpec::HardStop`] on `joint_index`.
    #[must_use]
    pub fn joint_hard_stop_bounds(&self, joint_index: usize) -> Option<(f64, f64)> {
        self.spec.joints.iter().find_map(|j| match j {
            MachineJointSpec::HardStop {
                target_joint,
                min_q,
                max_q,
                ..
            } if *target_joint == joint_index => Some((*min_q, *max_q)),
            _ => None,
        })
    }

    /// Toggles a conservative steric [`MachineJointSpec::HardStop`] on `joint_index`, shifting
    /// `initial_mech_j` by any instantaneous potential change to preserve First-Law accounting.
    pub fn toggle_joint_hard_stop(&mut self, joint_index: usize) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let old_u = self.potential_j;
        if let Some(rm_idx) = self.spec.joints.iter().position(|j| {
            matches!(
                j,
                MachineJointSpec::HardStop { target_joint, .. } if *target_joint == joint_index
            )
        }) {
            self.spec.joints.remove(rm_idx);
            self.joint_to_dof.remove(rm_idx);
            self.joint_to_free.remove(rm_idx);
            // Remap any joint/drive references after `rm_idx` so indices stay exact.
            for dof in &mut self.dofs {
                if dof.joint_index > rm_idx {
                    dof.joint_index -= 1;
                }
            }
            for fb in &mut self.free_bodies {
                if fb.joint_index > rm_idx {
                    fb.joint_index -= 1;
                }
            }
            for j in &mut self.spec.joints {
                match j {
                    MachineJointSpec::RevoluteBearing { parent_joint, .. }
                    | MachineJointSpec::PrismaticSlide { parent_joint, .. }
                    | MachineJointSpec::HelicalScrew { parent_joint, .. }
                    | MachineJointSpec::CompliantFlexure { parent_joint, .. } => {
                        if let Some(p) = parent_joint
                            && *p > rm_idx
                        {
                            *p -= 1;
                        }
                    }
                    MachineJointSpec::GearMesh {
                        driving_joint,
                        driven_joint,
                        carrier_joint,
                        ..
                    } => {
                        if let Some(dj) = driving_joint
                            && *dj > rm_idx
                        {
                            *dj -= 1;
                        }
                        if *driven_joint > rm_idx {
                            *driven_joint -= 1;
                        }
                        if let Some(cj) = carrier_joint
                            && *cj > rm_idx
                        {
                            *cj -= 1;
                        }
                    }
                    MachineJointSpec::HardStop { target_joint, .. } => {
                        if *target_joint > rm_idx {
                            *target_joint -= 1;
                        }
                    }
                    MachineJointSpec::StewartStrut { .. }
                    | MachineJointSpec::FreeRigidBody { .. } => {}
                }
            }
            for d in &mut self.spec.drives {
                let tj = match d {
                    MachineDriveSpec::ConstantTorque { target_joint, .. }
                    | MachineDriveSpec::VelocityServo { target_joint, .. }
                    | MachineDriveSpec::HarmonicOscillator { target_joint, .. } => target_joint,
                };
                if *tj > rm_idx {
                    *tj -= 1;
                }
            }
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
            return false;
        }

        let Some(joint) = self.spec.joints.get(joint_index) else {
            return false;
        };
        let is_rot = joint.is_rotational();
        let stop_name = format!("{} Travel Stop", joint.name());
        let (min_q, max_q, wall_stiffness_si) = if is_rot {
            (-2.094_395_102_393_195_3, 2.094_395_102_393_195_3, 5.0e-17)
        } else {
            (-5.0e-10, 5.0e-10, 80.0)
        };
        self.spec.joints.push(MachineJointSpec::HardStop {
            name: stop_name,
            target_joint: joint_index,
            min_q,
            max_q,
            wall_stiffness_si,
            cubic_wall_si: 0.0,
        });
        self.joint_to_dof.push(None);
        self.joint_to_free.push(None);
        self.evaluate_forces();
        self.initial_mech_j += self.potential_j - old_u;
        true
    }

    /// Scales the travel span of any active [`MachineJointSpec::HardStop`] on `joint_index` by
    /// `factor` around its midpoint while keeping First-Law energy accounting exact.
    pub fn scale_joint_hard_stop_span(&mut self, joint_index: usize, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let is_rot = self
            .spec
            .joints
            .get(joint_index)
            .map(MachineJointSpec::is_rotational)
            .unwrap_or(true);
        let old_u = self.potential_j;
        let mut changed = false;
        for j in &mut self.spec.joints {
            if let MachineJointSpec::HardStop {
                target_joint,
                min_q,
                max_q,
                ..
            } = j
                && *target_joint == joint_index
            {
                let mid = 0.5 * (*min_q + *max_q);
                let half = (0.5 * (*max_q - *min_q)).max(if is_rot { 0.05 } else { 5.0e-11 });
                let (lo_lim, hi_lim) = if is_rot {
                    (0.087_266, 12.566_370)
                } else {
                    (5.0e-11, 1.0e-8)
                };
                let next_half = (half * factor).clamp(lo_lim, hi_lim);
                *min_q = mid - next_half;
                *max_q = mid + next_half;
                changed = true;
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
        }
        changed
    }

    /// Exact closed-form analytical operator `O_servo(dt_s)` for all active [`MachineDriveSpec::VelocityServo`]
    /// drives, solving `I * dv/dt = clamp(kp * (v_target - v), -f_max, +f_max)` at frozen coordinates
    /// with machine-precision First-Law work accounting (`ΔW_drive == ΔK`) and zero CFL limit.
    pub(super) fn apply_velocity_servos(&mut self, dt_s: f64) {
        let scale = self.drive_scale;
        if scale == 0.0 || dt_s <= 0.0 {
            return;
        }
        for drive in &self.spec.drives {
            let MachineDriveSpec::VelocityServo {
                target_joint,
                target_vel_si,
                kp_si,
                max_effort_si,
                ..
            } = drive
            else {
                continue;
            };
            if *kp_si <= 0.0 || *max_effort_si == 0.0 {
                continue;
            }
            let target_v = *target_vel_si * scale;
            let cap = max_effort_si.abs() * scale.abs().max(1.0);
            if let Some(&Some(d_t)) = self.joint_to_dof.get(*target_joint) {
                let m = self.dofs[d_t].inertia_si;
                let p_old = self.p[d_t];
                let v_old = p_old / m;
                let v_new = solve_exact_velocity_servo(v_old, m, target_v, *kp_si, cap, dt_s);
                let p_new = v_new * m;
                self.p[d_t] = p_new;
                self.drive_work_j += 0.5 * (p_new * p_new - p_old * p_old) / m;
            } else if let Some(&Some(fb_idx)) = self.joint_to_free.get(*target_joint) {
                let fb = &mut self.free_bodies[fb_idx];
                if fb.drive_is_linear {
                    let axis = fb.ref_axis;
                    let v_axis_old = (fb.p_lin * fb.inv_mass_kg).dot(axis);
                    let v_axis_new = solve_exact_velocity_servo(
                        v_axis_old, fb.mass_kg, target_v, *kp_si, cap, dt_s,
                    );
                    let ke_before = 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                    fb.p_lin += axis * (fb.mass_kg * (v_axis_new - v_axis_old));
                    let ke_after = 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                    self.drive_work_j += ke_after - ke_before;
                } else {
                    let axis_b = (fb.q_rot.conjugate() * fb.ref_axis).normalize_or(DVec3::Z);
                    let inv_i_axis = axis_b.x * axis_b.x * fb.inv_i_prin.x
                        + axis_b.y * axis_b.y * fb.inv_i_prin.y
                        + axis_b.z * axis_b.z * fb.inv_i_prin.z;
                    let i_axis = 1.0 / inv_i_axis.max(1.0e-50);
                    let omega_old = (fb.l_body * fb.inv_i_prin).dot(axis_b);
                    let omega_new =
                        solve_exact_velocity_servo(omega_old, i_axis, target_v, *kp_si, cap, dt_s);
                    let ke_before = 0.5 * (fb.l_body * fb.inv_i_prin).dot(fb.l_body);
                    fb.l_body += axis_b * (i_axis * (omega_new - omega_old));
                    let ke_after = 0.5 * (fb.l_body * fb.inv_i_prin).dot(fb.l_body);
                    self.drive_work_j += ke_after - ke_before;
                }
            }
        }
    }

    /// Instantaneous `VelocityServo` generalized effort (`N` or `N·m`) on `joint_index` for telemetry.
    pub(super) fn instantaneous_servo_effort(&self, joint_index: usize, vel_si: f64) -> f64 {
        let scale = self.drive_scale;
        if scale == 0.0 {
            return 0.0;
        }
        let mut total = 0.0;
        for drive in &self.spec.drives {
            if let MachineDriveSpec::VelocityServo {
                target_joint,
                target_vel_si,
                kp_si,
                max_effort_si,
                ..
            } = drive
                && *target_joint == joint_index
            {
                let target_v = *target_vel_si * scale;
                let cap = max_effort_si.abs() * scale.abs().max(1.0);
                total += ((*kp_si) * (target_v - vel_si)).clamp(-cap, cap);
            }
        }
        total
    }
}

/// Exact closed-form analytical solution of the saturated linear velocity-servo ODE
/// `I * dv/dt = clamp(kp * (v_target - v), -f_max, +f_max)` over `dt_s >= 0`.
///
/// Unconditionally stable for arbitrarily stiff `kp / I` with zero CFL substep limit,
/// matching the exact continuous trajectory across both saturated (`|e| > f_max / kp`) and
/// exponential-decay (`|e| <= f_max / kp`) regimes.
#[inline]
pub(super) fn solve_exact_velocity_servo(
    v0: f64,
    inertia: f64,
    target_v: f64,
    kp: f64,
    max_effort: f64,
    dt_s: f64,
) -> f64 {
    if dt_s <= 0.0 || inertia <= 0.0 || kp <= 0.0 || max_effort <= 0.0 {
        return v0;
    }
    let err0 = target_v - v0;
    let abs_err0 = err0.abs();
    if abs_err0 <= 1.0e-30 {
        return target_v;
    }
    let e_sat = max_effort / kp;
    if abs_err0 <= e_sat {
        let decay = (-(kp / inertia) * dt_s).exp();
        target_v - err0 * decay
    } else {
        let t_cross = inertia * (abs_err0 - e_sat) / max_effort;
        let sign = err0.signum();
        if dt_s <= t_cross {
            v0 + sign * (max_effort / inertia) * dt_s
        } else {
            let dt_rem = dt_s - t_cross;
            let decay = (-(kp / inertia) * dt_rem).exp();
            target_v - sign * e_sat * decay
        }
    }
}

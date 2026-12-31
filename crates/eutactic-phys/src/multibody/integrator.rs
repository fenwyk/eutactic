//! Symmetric r-RESPA / BAOAB multibody force evaluation and time integration.
//!
//! Integrator invariants:
//! - Every conservative force (`f_cons`, `f_long`) and non-stiff explicit drive (`ConstantTorque`,
//!   `HarmonicOscillator`) is integrated in symmetric `B_short` / outer `B_long` symplectic kicks.
//! - Every velocity-dependent or stiff dissipative/control operator (`O_bath` Langevin thermostat,
//!   `O_idealized_mesh_damp` analytical gear-mesh damping, `O_servo` exact closed-form saturated
//!   velocity servo, and `apply_macro_collision_damping` zero-overshoot atomic contact damping)
//!   is unconditionally stable at arbitrary stiffness/gain with exact `ΔK` heat/work accounting
//!   and strict Second-Law compliance (`ΔQ_mesh >= 0.0`).

use std::f64::consts::TAU;

use eutactic_core::RigidTransform;
use glam::DVec3;

use super::joints::{
    DofRuntime, FreeBodyState, compose_rigid, joint_unit_velocity, local_joint_transform,
};
use super::spec::{MachineDriveSpec, MachineJointSpec, MachinePhysicsMode};
use super::{ANGSTROM_TO_M, FS_TO_S, MEV_TO_J, MultibodyError, MultibodySimulation};
use crate::atomic_contact::{PartSpatialState, PartWrench};
use crate::stewart_ik::{BOLTZMANN_J_PER_K, StewartPose};
use crate::stiffness::MAX_MODAL_MODES;

/// Instantaneous kinematic state of a single [`MachineJointSpec::GearMesh`] constraint.
#[derive(Debug, Clone, Copy)]
struct GearMeshKinematics {
    d_driven: usize,
    d_driver: Option<usize>,
    d_carrier: Option<usize>,
    eff_delta: f64,
    r_inst: f64,
    delta_dot: f64,
    zero_backlash: bool,
    tooth_stiffness_nm_rad: f64,
    mesh_damping_nms_rad: f64,
}

impl MultibodySimulation {
    /// Evaluates conservative potential energy + conservative, drive, and telemetry damping forces
    /// (both short-range and long-range r-RESPA shells).
    pub(super) fn evaluate_forces(&mut self) {
        self.evaluate_forces_inner(true);
    }

    /// Evaluates instantaneous contact kinematics for one [`MachineJointSpec::GearMesh`].
    fn gear_mesh_contact_kinematics(&self, joint: &MachineJointSpec) -> Option<GearMeshKinematics> {
        let MachineJointSpec::GearMesh {
            driving_joint,
            driven_joint,
            carrier_joint,
            ratio,
            phase_offset_rad,
            tooth_stiffness_nm_rad,
            backlash_rad,
            mesh_damping_nms_rad,
            contact_profile,
            ..
        } = joint
        else {
            return None;
        };
        let d_driven = self.joint_to_dof[*driven_joint]?;
        let q_driven = self.q[d_driven];
        let v_driven = self.p[d_driven] / self.dofs[d_driven].inertia_si;

        let (d_driver, q_driver, v_driver) = match driving_joint {
            Some(dj) => match self.joint_to_dof[*dj] {
                Some(dd) => (Some(dd), self.q[dd], self.p[dd] / self.dofs[dd].inertia_si),
                None => (None, 0.0, 0.0),
            },
            None => (None, 0.0, 0.0),
        };
        let (d_carrier, q_carrier, v_carrier) = match carrier_joint {
            Some(cj) => match self.joint_to_dof[*cj] {
                Some(dc) => (Some(dc), self.q[dc], self.p[dc] / self.dofs[dc].inertia_si),
                None => (None, 0.0, 0.0),
            },
            None => (None, 0.0, 0.0),
        };

        let phi = q_driver - q_carrier;
        let (eff_delta, r_inst, zero_backlash) = if let Some(prof) = contact_profile
            && prof.samples.len() >= 4
        {
            // Phase-exact atomic contact envelope `[δ_min(φ), δ_max(φ)]`
            // with exact analytical chain-rule ratio `r_inst = r + δ'(φ)`.
            let delta = q_driven - (*ratio) * phi;
            let (d_min, dd_min, d_max, dd_max) = prof.evaluate(phi);
            if delta > d_max {
                (delta - d_max, *ratio + dd_max, false)
            } else if delta < d_min {
                (delta - d_min, *ratio + dd_min, false)
            } else {
                (0.0, *ratio, false)
            }
        } else {
            // Exact epicyclic tooth deflection δ = q_driven - ratio * (q_driver - q_carrier) - phase_0
            let delta = q_driven - (*ratio) * phi - *phase_offset_rad;
            let half_bl = 0.5 * backlash_rad.max(0.0);
            let ed = if delta > half_bl {
                delta - half_bl
            } else if delta < -half_bl {
                delta + half_bl
            } else {
                0.0
            };
            (ed, *ratio, half_bl == 0.0)
        };
        let delta_dot = v_driven - r_inst * (v_driver - v_carrier);

        Some(GearMeshKinematics {
            d_driven,
            d_driver,
            d_carrier,
            eff_delta,
            r_inst,
            delta_dot,
            zero_backlash,
            tooth_stiffness_nm_rad: tooth_stiffness_nm_rad.max(0.0),
            mesh_damping_nms_rad: mesh_damping_nms_rad.max(0.0),
        })
    }

    /// Resolves hierarchical joint parent/world transforms and updates world-space transforms,
    /// COMs, and exact spatial velocities `(v_com, ω)` for all `0..self.num_parts`.
    fn refresh_part_spatial_states(&mut self) {
        let n_joints = self.spec.joints.len();
        self.joint_world_tf.resize(n_joints, None);
        self.joint_parent_tf
            .resize(n_joints, RigidTransform::IDENTITY);
        self.joint_world_tf.fill(None);
        self.joint_parent_tf.fill(RigidTransform::IDENTITY);

        for _pass in 0..n_joints.max(1) {
            let mut progress = false;
            for j_idx in 0..n_joints {
                if self.joint_world_tf[j_idx].is_some() || !self.spec.joints[j_idx].is_primary_dof()
                {
                    continue;
                }
                let parent_tf = match self.spec.joints[j_idx].parent_joint() {
                    None => RigidTransform::IDENTITY,
                    Some(pj) => match self.joint_world_tf.get(pj).and_then(|o| *o) {
                        Some(tf) => tf,
                        None => continue,
                    },
                };
                let Some(d_idx) = self.joint_to_dof[j_idx] else {
                    continue;
                };
                let local_tf = local_joint_transform(&self.spec.joints[j_idx], self.q[d_idx]);
                self.joint_parent_tf[j_idx] = parent_tf;
                self.joint_world_tf[j_idx] = Some(compose_rigid(parent_tf, local_tf));
                progress = true;
            }
            if !progress {
                break;
            }
        }

        for pid in 0..self.num_parts {
            if let Some(fb_idx) = self.part_to_free[pid] {
                let fb = &self.free_bodies[fb_idx];
                self.part_states[pid] = PartSpatialState {
                    transform: fb.world_transform(),
                    world_com_a: fb.x_m / ANGSTROM_TO_M,
                    linear_vel_ms: fb.p_lin * fb.inv_mass_kg,
                    angular_vel_rad_s: fb.omega_world(),
                };
                continue;
            }
            let rest_com = self.atomic_contact.part_rest_com_a(pid);
            let chain = &self.part_chain[pid];
            if let Some(&leaf_d) = chain.last() {
                let leaf_j = self.dofs[leaf_d].joint_index;
                let tf = self.joint_world_tf[leaf_j].unwrap_or(RigidTransform::IDENTITY);
                let world_com_a = tf.transform_point(rest_com);
                let (lin_v, ang_v) = self.chain_spatial_velocity(chain, world_com_a);
                self.part_states[pid] = PartSpatialState {
                    transform: tf,
                    world_com_a,
                    linear_vel_ms: lin_v,
                    angular_vel_rad_s: ang_v,
                };
            } else {
                self.part_states[pid] = PartSpatialState {
                    transform: RigidTransform::IDENTITY,
                    world_com_a: rest_com,
                    linear_vel_ms: DVec3::ZERO,
                    angular_vel_rad_s: DVec3::ZERO,
                };
            }
        }
    }

    /// Refreshes only the spatial velocities in `self.part_states` (keeping existing transforms
    /// and world COMs from the current coordinates).
    fn refresh_part_spatial_velocities(&mut self) {
        for pid in 0..self.num_parts {
            if let Some(fb_idx) = self.part_to_free[pid] {
                let fb = &self.free_bodies[fb_idx];
                self.part_states[pid].linear_vel_ms = fb.p_lin * fb.inv_mass_kg;
                self.part_states[pid].angular_vel_rad_s = fb.omega_world();
                continue;
            }
            let chain = &self.part_chain[pid];
            if chain.is_empty() {
                self.part_states[pid].linear_vel_ms = DVec3::ZERO;
                self.part_states[pid].angular_vel_rad_s = DVec3::ZERO;
            } else {
                let world_com_a = self.part_states[pid].world_com_a;
                let (lin_v, ang_v) = self.chain_spatial_velocity(chain, world_com_a);
                self.part_states[pid].linear_vel_ms = lin_v;
                self.part_states[pid].angular_vel_rad_s = ang_v;
            }
        }
    }

    /// Computes exact forward spatial velocity `(v_com_ms, omega_rad_s)` at `world_com_a` for
    /// a kinematic ancestor chain of 1-DOF joints.
    #[inline]
    fn chain_spatial_velocity(&self, chain: &[usize], world_com_a: DVec3) -> (DVec3, DVec3) {
        let mut lin_v = DVec3::ZERO;
        let mut ang_v = DVec3::ZERO;
        for &d in chain {
            let j_idx = self.dofs[d].joint_index;
            let v_d = self.p[d] / self.dofs[d].inertia_si;
            let (u_lin, u_ang) = joint_unit_velocity(
                &self.spec.joints[j_idx],
                self.joint_parent_tf[j_idx],
                world_com_a,
            );
            lin_v += u_lin * v_d;
            ang_v += u_ang * v_d;
        }
        (lin_v, ang_v)
    }

    /// Evaluates only the r-RESPA long-range shell at the already-computed `self.part_states`,
    /// updating `self.f_long`, free-body long-range wrenches, `self.u_long_j`, and `self.potential_j`.
    fn evaluate_long_only(&mut self) {
        self.f_long.fill(0.0);
        for fb in &mut self.free_bodies {
            fb.f_long_n = DVec3::ZERO;
            fb.tau_long_nm = DVec3::ZERO;
        }
        for mp in &mut self.modal_parts {
            mp.q_long_n = [0.0; MAX_MODAL_MODES];
        }
        if self.spec.physics_mode != MachinePhysicsMode::AtomicContact {
            self.u_long_j = 0.0;
            self.potential_j = self.u_short_j;
            return;
        }
        for mp in &self.modal_parts {
            self.atomic_contact
                .set_part_modal_amplitudes_m(usize::from(mp.part_id), &mp.u_m[..mp.n_modes]);
        }
        let (u_long_j, wrenches_l) = self
            .atomic_contact
            .evaluate_long_wrenches(&self.part_states);
        self.u_long_j = u_long_j;
        project_part_wrenches(
            wrenches_l,
            self.num_parts,
            &self.part_to_free,
            &self.part_chain,
            &self.part_states,
            &self.dofs,
            &self.spec.joints,
            &self.joint_parent_tf,
            &mut self.free_bodies,
            &mut self.f_long,
            true,
        );
        for mp in &mut self.modal_parts {
            mp.q_long_n = self
                .atomic_contact
                .modal_long_forces_n(usize::from(mp.part_id));
        }
        self.potential_j = self.u_short_j + self.u_long_j;
    }

    /// Exact closed-form analytical relative-velocity damping `O_mesh(dt_s)` for all active
    /// [`MachineJointSpec::GearMesh`] constraints in [`MachinePhysicsMode::IdealizedKinematic`].
    ///
    /// Solves `d(δ̇)/dt = -(c · M_eff⁻¹) δ̇` analytically over `dt_s`, guaranteeing unconditional
    /// stability at arbitrary `mesh_damping_nms_rad`, exact momentum conservation along each
    /// kinematic constraint Jacobian, and strict Second-Law compliance (`ΔQ_mesh >= 0.0`).
    fn apply_idealized_mesh_damping(&mut self, dt_s: f64) {
        if dt_s <= 0.0 {
            return;
        }
        for j_idx in 0..self.spec.joints.len() {
            let Some(kin) = self.gear_mesh_contact_kinematics(&self.spec.joints[j_idx]) else {
                continue;
            };
            if kin.mesh_damping_nms_rad <= 0.0 || (!kin.zero_backlash && kin.eff_delta == 0.0) {
                continue;
            }
            if kin.delta_dot.abs() <= 1.0e-30 {
                continue;
            }
            let inv_i_driven = 1.0 / self.dofs[kin.d_driven].inertia_si;
            let mut inv_m_eff = inv_i_driven;
            if let Some(dd) = kin.d_driver {
                inv_m_eff += (kin.r_inst * kin.r_inst) / self.dofs[dd].inertia_si;
            }
            if let Some(dc) = kin.d_carrier {
                inv_m_eff += (kin.r_inst * kin.r_inst) / self.dofs[dc].inertia_si;
            }
            if inv_m_eff <= 0.0 {
                continue;
            }
            let decay = (-kin.mesh_damping_nms_rad * inv_m_eff * dt_s).exp();
            let j_imp = -(1.0 - decay) * kin.delta_dot / inv_m_eff;

            let mut ke_before = 0.5 * self.p[kin.d_driven] * self.p[kin.d_driven] * inv_i_driven;
            if let Some(dd) = kin.d_driver {
                ke_before += 0.5 * self.p[dd] * self.p[dd] / self.dofs[dd].inertia_si;
            }
            if let Some(dc) = kin.d_carrier {
                ke_before += 0.5 * self.p[dc] * self.p[dc] / self.dofs[dc].inertia_si;
            }

            self.p[kin.d_driven] += j_imp;
            if let Some(dd) = kin.d_driver {
                self.p[dd] -= kin.r_inst * j_imp;
            }
            if let Some(dc) = kin.d_carrier {
                self.p[dc] += kin.r_inst * j_imp;
            }

            let mut ke_after = 0.5 * self.p[kin.d_driven] * self.p[kin.d_driven] * inv_i_driven;
            if let Some(dd) = kin.d_driver {
                ke_after += 0.5 * self.p[dd] * self.p[dd] / self.dofs[dd].inertia_si;
            }
            if let Some(dc) = kin.d_carrier {
                ke_after += 0.5 * self.p[dc] * self.p[dc] / self.dofs[dc].inertia_si;
            }
            self.mesh_damping_heat_j += ke_before - ke_after;
        }
    }

    /// Applies short-range atomic collision damping ONCE per r-RESPA macro-step at the true
    /// post-`B_long` physical velocities with global zero-overshoot clamping and exact `ΔK`
    /// heat accounting (`ΔQ_mesh == K_before - K_after >= 0` to machine precision).
    fn apply_macro_collision_damping(&mut self, dt_outer_s: f64) {
        self.refresh_part_spatial_velocities();

        let wrenches = self
            .atomic_contact
            .evaluate_short_damping_wrenches(&self.part_states);

        // Reuse `self.f_mesh_damp` and `fb.{f_damp_n, tau_damp_nm}` as zero-allocation impulse
        // scratch (`dp = dt_outer * F_damp`), clearing them back to zero before returning.
        self.f_mesh_damp.fill(0.0);
        for fb in &mut self.free_bodies {
            fb.f_damp_n = DVec3::ZERO;
            fb.tau_damp_nm = DVec3::ZERO;
        }
        for (pid, &w) in wrenches.iter().enumerate().take(self.num_parts) {
            if w.force_damp_n == DVec3::ZERO && w.torque_damp_nm == DVec3::ZERO {
                continue;
            }
            if let Some(fb_idx) = self.part_to_free[pid] {
                let fb = &mut self.free_bodies[fb_idx];
                fb.f_damp_n += dt_outer_s * w.force_damp_n;
                fb.tau_damp_nm += dt_outer_s * (fb.q_rot.conjugate() * w.torque_damp_nm);
                continue;
            }
            let chain = &self.part_chain[pid];
            if chain.is_empty() {
                continue;
            }
            let world_com_a = self.part_states[pid].world_com_a;
            for &d in chain {
                let j_idx = self.dofs[d].joint_index;
                let (u_lin, u_ang) = joint_unit_velocity(
                    &self.spec.joints[j_idx],
                    self.joint_parent_tf[j_idx],
                    world_com_a,
                );
                self.f_mesh_damp[d] +=
                    dt_outer_s * (u_lin.dot(w.force_damp_n) + u_ang.dot(w.torque_damp_nm));
            }
        }

        // Compute global quadratic energy change `ΔK(α) = α·b + 0.5·α²·a` across all bodies so
        // every colliding body shares a single momentum-conserving, zero-overshoot step `α`.
        let mut b = 0.0_f64;
        let mut a = 0.0_f64;
        for (i, dof) in self.dofs.iter().enumerate() {
            let dp = self.f_mesh_damp[i];
            if dp != 0.0 {
                let inv_m = 1.0 / dof.inertia_si;
                b += self.p[i] * dp * inv_m;
                a += dp * dp * inv_m;
            }
        }
        for fb in &self.free_bodies {
            let dp = fb.f_damp_n;
            let dl = fb.tau_damp_nm;
            if dp != DVec3::ZERO {
                b += fb.p_lin.dot(dp) * fb.inv_mass_kg;
                a += dp.length_squared() * fb.inv_mass_kg;
            }
            if dl != DVec3::ZERO {
                b += (fb.l_body * fb.inv_i_prin).dot(dl);
                a += (dl * fb.inv_i_prin).dot(dl);
            }
        }

        if b < -1.0e-35 && a > 1.0e-35 {
            let alpha_min = -b / a;
            // Smooth exponential-like step: `≈ 1` when gently damped (`alpha_min >> 1`),
            // `≈ alpha_min` when heavily damped (`alpha_min << 1`), strictly `< alpha_min`
            // so `ΔK(α) < 0` (exact Second Law) and velocities never reverse past zero.
            let alpha = if alpha_min > 50.0 {
                1.0
            } else {
                alpha_min * (1.0 - (-1.0 / alpha_min).exp())
            };
            let mut ke_before = 0.0_f64;
            let mut ke_after = 0.0_f64;
            for (i, dof) in self.dofs.iter().enumerate() {
                let dp = self.f_mesh_damp[i];
                if dp != 0.0 {
                    let inv_m = 1.0 / dof.inertia_si;
                    ke_before += 0.5 * self.p[i] * self.p[i] * inv_m;
                    self.p[i] += alpha * dp;
                    ke_after += 0.5 * self.p[i] * self.p[i] * inv_m;
                }
            }
            for fb in &mut self.free_bodies {
                let dp = fb.f_damp_n;
                let dl = fb.tau_damp_nm;
                if dp != DVec3::ZERO {
                    ke_before += 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                    fb.p_lin += alpha * dp;
                    ke_after += 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                }
                if dl != DVec3::ZERO {
                    ke_before += 0.5 * (fb.l_body * fb.inv_i_prin).dot(fb.l_body);
                    fb.l_body += alpha * dl;
                    ke_after += 0.5 * (fb.l_body * fb.inv_i_prin).dot(fb.l_body);
                }
            }
            self.mesh_damping_heat_j += ke_before - ke_after;
        }

        self.f_mesh_damp.fill(0.0);
        for fb in &mut self.free_bodies {
            fb.f_damp_n = DVec3::ZERO;
            fb.tau_damp_nm = DVec3::ZERO;
        }
    }

    /// Evaluates conservative, explicit drive, and telemetry damping forces; refreshes the
    /// long-range r-RESPA shell when `eval_long` is `true`.
    fn evaluate_forces_inner(&mut self, eval_long: bool) {
        self.f_cons.fill(0.0);
        self.f_drive.fill(0.0);
        self.f_mesh_damp.fill(0.0);
        for fb in &mut self.free_bodies {
            fb.f_short_n = DVec3::ZERO;
            fb.tau_short_nm = DVec3::ZERO;
            fb.f_drive_n = DVec3::ZERO;
            fb.tau_drive_nm = DVec3::ZERO;
            fb.f_damp_n = DVec3::ZERO;
            fb.tau_damp_nm = DVec3::ZERO;
        }
        for mp in &mut self.modal_parts {
            mp.q_short_n = [0.0; MAX_MODAL_MODES];
        }
        let mut u_total = 0.0;
        for mp in &self.modal_parts {
            u_total += mp.potential_energy_j();
        }

        // 1. Primary joint internal conservative potentials (PMF corrugation, flexures, struts, stops).
        // In `AtomicContact` mode, synthetic inter-part PMF corrugation is bypassed because real
        // surface-atom vdW/Pauli interactions supply it directly; internal covalent springs
        // (`StewartStrut`, `CompliantFlexure`) and actuator travel stops still apply.
        let atomic_mode = self.spec.physics_mode == MachinePhysicsMode::AtomicContact;
        for d_idx in 0..self.dofs.len() {
            let j_idx = self.dofs[d_idx].joint_index;
            let q = self.q[d_idx];
            match &self.spec.joints[j_idx] {
                MachineJointSpec::RevoluteBearing {
                    pmf_amplitude_mev,
                    pmf_harmonics,
                    ..
                }
                | MachineJointSpec::HelicalScrew {
                    pmf_amplitude_mev,
                    pmf_harmonics,
                    ..
                } => {
                    if !atomic_mode && *pmf_amplitude_mev > 0.0 && *pmf_harmonics > 0 {
                        let a_j = *pmf_amplitude_mev * MEV_TO_J;
                        let n = f64::from(*pmf_harmonics);
                        u_total += 0.5 * a_j * (1.0 - (n * q).cos());
                        self.f_cons[d_idx] -= 0.5 * a_j * n * (n * q).sin();
                    }
                }
                MachineJointSpec::PrismaticSlide {
                    pmf_amplitude_mev,
                    pmf_period_a,
                    min_m,
                    max_m,
                    ..
                } => {
                    if !atomic_mode && *pmf_amplitude_mev > 0.0 && *pmf_period_a > 0.0 {
                        let a_j = *pmf_amplitude_mev * MEV_TO_J;
                        let k_wave = TAU / (*pmf_period_a * ANGSTROM_TO_M);
                        u_total += 0.5 * a_j * (1.0 - (k_wave * q).cos());
                        self.f_cons[d_idx] -= 0.5 * a_j * k_wave * (k_wave * q).sin();
                    }
                    // Actuator stage travel limits (`[min_m, max_m]`) stay active in both modes;
                    // free-sliding rods omit them (`None`) so real atomic stops govern motion.
                    let k_wall = 400.0; // N/m conservative stage travel stop
                    if let Some(lo) = min_m
                        && q < *lo
                    {
                        let pen = *lo - q;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] += k_wall * pen;
                    }
                    if let Some(hi) = max_m
                        && q > *hi
                    {
                        let pen = q - *hi;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] -= k_wall * pen;
                    }
                }
                MachineJointSpec::StewartStrut {
                    axial_stiffness_npm,
                    stroke_target_m,
                    min_stroke_m,
                    max_stroke_m,
                    ..
                } => {
                    let dq = q - *stroke_target_m;
                    let k = axial_stiffness_npm.max(0.0);
                    u_total += 0.5 * k * dq * dq;
                    self.f_cons[d_idx] -= k * dq;
                    let k_wall = k.max(200.0) * 4.0;
                    if q < *min_stroke_m {
                        let pen = *min_stroke_m - q;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] += k_wall * pen;
                    } else if q > *max_stroke_m {
                        let pen = q - *max_stroke_m;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] -= k_wall * pen;
                    }
                }
                MachineJointSpec::CompliantFlexure {
                    stiffness_si,
                    cubic_stiffness_si,
                    ..
                } => {
                    let k2 = stiffness_si.max(0.0);
                    let k4 = cubic_stiffness_si.max(0.0);
                    u_total += 0.5 * k2 * q * q + 0.25 * k4 * q * q * q * q;
                    self.f_cons[d_idx] -= k2 * q + k4 * q * q * q;
                }
                MachineJointSpec::GearMesh { .. }
                | MachineJointSpec::HardStop { .. }
                | MachineJointSpec::FreeRigidBody { .. } => {}
            }
        }

        // 2. Inter-part forces: either real-time pairwise surface-atom contact (`AtomicContact`)
        //    or analytical coupling constraints (`IdealizedKinematic`: `GearMesh` & `HardStop`).
        if atomic_mode {
            self.refresh_part_spatial_states();
            for mp in &self.modal_parts {
                self.atomic_contact
                    .set_part_modal_amplitudes_m(usize::from(mp.part_id), &mp.u_m[..mp.n_modes]);
            }
            let (u_short_j, wrenches_s) = self
                .atomic_contact
                .evaluate_short_wrenches(&self.part_states);
            u_total += u_short_j;
            project_part_wrenches(
                wrenches_s,
                self.num_parts,
                &self.part_to_free,
                &self.part_chain,
                &self.part_states,
                &self.dofs,
                &self.spec.joints,
                &self.joint_parent_tf,
                &mut self.free_bodies,
                &mut self.f_cons,
                false,
            );
            for mp in &mut self.modal_parts {
                mp.q_short_n = self
                    .atomic_contact
                    .modal_short_forces_n(usize::from(mp.part_id));
            }
            if self.fluid.is_active() {
                let (u_fluid_j, f_wrenches) = self.fluid.evaluate_forces(&self.part_states);
                u_total += u_fluid_j;
                project_part_wrenches(
                    f_wrenches,
                    self.num_parts,
                    &self.part_to_free,
                    &self.part_chain,
                    &self.part_states,
                    &self.dofs,
                    &self.spec.joints,
                    &self.joint_parent_tf,
                    &mut self.free_bodies,
                    &mut self.f_cons,
                    false,
                );
            }
            if eval_long {
                self.f_long.fill(0.0);
                for fb in &mut self.free_bodies {
                    fb.f_long_n = DVec3::ZERO;
                    fb.tau_long_nm = DVec3::ZERO;
                }
                for mp in &mut self.modal_parts {
                    mp.q_long_n = [0.0; MAX_MODAL_MODES];
                }
                let (u_long_j, wrenches_l) = self
                    .atomic_contact
                    .evaluate_long_wrenches(&self.part_states);
                self.u_long_j = u_long_j;
                project_part_wrenches(
                    wrenches_l,
                    self.num_parts,
                    &self.part_to_free,
                    &self.part_chain,
                    &self.part_states,
                    &self.dofs,
                    &self.spec.joints,
                    &self.joint_parent_tf,
                    &mut self.free_bodies,
                    &mut self.f_long,
                    true,
                );
                for mp in &mut self.modal_parts {
                    mp.q_long_n = self
                        .atomic_contact
                        .modal_long_forces_n(usize::from(mp.part_id));
                }
            }
        } else {
            for j_idx in 0..self.spec.joints.len() {
                if let Some(kin) = self.gear_mesh_contact_kinematics(&self.spec.joints[j_idx]) {
                    if kin.eff_delta != 0.0 {
                        let k = kin.tooth_stiffness_nm_rad;
                        u_total += 0.5 * k * kin.eff_delta * kin.eff_delta;
                        // Exact analytical conservative generalized forces (`F = -∂U/∂q`):
                        let f_delta = -k * kin.eff_delta;
                        self.f_cons[kin.d_driven] += f_delta;
                        if let Some(dd) = kin.d_driver {
                            self.f_cons[dd] -= kin.r_inst * f_delta;
                        }
                        if let Some(dc) = kin.d_carrier {
                            self.f_cons[dc] += kin.r_inst * f_delta;
                        }
                    }
                    // Instantaneous viscous damping torque recorded for telemetry only; actual
                    // integration uses exact analytical `apply_idealized_mesh_damping` in `O`.
                    if kin.mesh_damping_nms_rad > 0.0 && (kin.zero_backlash || kin.eff_delta != 0.0)
                    {
                        let f_damp = -kin.mesh_damping_nms_rad * kin.delta_dot;
                        self.f_mesh_damp[kin.d_driven] += f_damp;
                        if let Some(dd) = kin.d_driver {
                            self.f_mesh_damp[dd] -= kin.r_inst * f_damp;
                        }
                        if let Some(dc) = kin.d_carrier {
                            self.f_mesh_damp[dc] += kin.r_inst * f_damp;
                        }
                    }
                } else if let MachineJointSpec::HardStop {
                    target_joint,
                    min_q,
                    max_q,
                    wall_stiffness_si,
                    cubic_wall_si,
                    ..
                } = &self.spec.joints[j_idx]
                    && let Some(d_t) = self.joint_to_dof[*target_joint]
                {
                    let q = self.q[d_t];
                    let k2 = wall_stiffness_si.max(0.0);
                    let k4 = cubic_wall_si.max(0.0);
                    if q < *min_q {
                        let pen = *min_q - q;
                        u_total += 0.5 * k2 * pen * pen + 0.25 * k4 * pen * pen * pen * pen;
                        self.f_cons[d_t] += k2 * pen + k4 * pen * pen * pen;
                    } else if q > *max_q {
                        let pen = q - *max_q;
                        u_total += 0.5 * k2 * pen * pen + 0.25 * k4 * pen * pen * pen * pen;
                        self.f_cons[d_t] -= k2 * pen + k4 * pen * pen * pen;
                    }
                }
            }
        }

        // 3. Explicit external drives (`ConstantTorque` & `HarmonicOscillator`, scaled by `drive_scale`).
        // `VelocityServo` is integrated analytically in `apply_velocity_servos` inside `O`.
        let scale = self.drive_scale;
        if scale != 0.0 {
            for drive in &self.spec.drives {
                let effort = match drive {
                    MachineDriveSpec::ConstantTorque { effort_si, .. } => *effort_si * scale,
                    MachineDriveSpec::VelocityServo { .. } => 0.0,
                    MachineDriveSpec::HarmonicOscillator {
                        amplitude_si,
                        frequency_hz,
                        phase_rad,
                        ..
                    } => {
                        (*amplitude_si * scale)
                            * (TAU * (*frequency_hz) * self.time_s + *phase_rad).sin()
                    }
                };
                if effort == 0.0 {
                    continue;
                }
                let tj = drive.target_joint();
                if let Some(d_t) = self.joint_to_dof[tj] {
                    self.f_drive[d_t] += effort;
                } else if let Some(fb_idx) = self.joint_to_free[tj] {
                    let fb = &mut self.free_bodies[fb_idx];
                    if fb.drive_is_linear {
                        fb.f_drive_n += fb.ref_axis * effort;
                    } else {
                        fb.tau_drive_nm += fb.ref_axis * effort;
                    }
                }
            }
        }

        self.u_short_j = u_total;
        if !atomic_mode {
            self.u_long_j = 0.0;
            self.f_long.fill(0.0);
            for fb in &mut self.free_bodies {
                fb.f_long_n = DVec3::ZERO;
                fb.tau_long_nm = DVec3::ZERO;
            }
            for mp in &mut self.modal_parts {
                mp.q_long_n = [0.0; MAX_MODAL_MODES];
            }
        }
        self.potential_j = self.u_short_j + self.u_long_j;
    }

    /// Unified symplectic `B_short(half_dt)` momentum half-kick across 1-DOF joints, 6-DOF free
    /// rigid bodies, reduced-order modal parts, and 6-DOF fluid molecules.
    ///
    /// Applies only conservative forces (`f_cons`, optionally macro-cached `f_long`) and non-stiff
    /// explicit drives (`f_drive`); all velocity-dependent damping and stiff servos run in `O` or
    /// macro-step collision damping.
    fn kick_b_short(
        &mut self,
        half_dt: f64,
        include_long: bool,
        has_fluid: bool,
        validate_finite: bool,
    ) -> Result<(), MultibodyError> {
        for i in 0..self.dofs.len() {
            let m = self.dofs[i].inertia_si;
            let v0 = self.p[i] / m;
            let f_l = if include_long { self.f_long[i] } else { 0.0 };
            self.p[i] += half_dt * (self.f_cons[i] + f_l + self.f_drive[i]);
            if validate_finite && (!self.q[i].is_finite() || !self.p[i].is_finite()) {
                return Err(MultibodyError::Numerical(format!(
                    "Non-finite state on DOF {i} at step {} (try smaller dt_fs)",
                    self.step_count
                )));
            }
            let v1 = self.p[i] / m;
            self.drive_work_j += self.f_drive[i] * (0.5 * (v0 + v1) * half_dt);
        }
        for fb in &mut self.free_bodies {
            let v0 = fb.p_lin * fb.inv_mass_kg;
            let f_l = if include_long {
                fb.f_long_n
            } else {
                DVec3::ZERO
            };
            fb.p_lin += half_dt * (fb.f_short_n + f_l + fb.f_drive_n);
            let v1 = fb.p_lin * fb.inv_mass_kg;
            self.drive_work_j += fb.f_drive_n.dot(0.5 * (v0 + v1) * half_dt);

            let q_conj = fb.q_rot.conjugate();
            let tau_l = if include_long {
                fb.tau_long_nm
            } else {
                DVec3::ZERO
            };
            let tau_s_b = q_conj * (fb.tau_short_nm + tau_l);
            let tau_drv_b = q_conj * fb.tau_drive_nm;
            let w0 = fb.l_body * fb.inv_i_prin;
            fb.l_body += half_dt * (tau_s_b + tau_drv_b);
            let w1 = fb.l_body * fb.inv_i_prin;
            self.drive_work_j += tau_drv_b.dot(0.5 * (w0 + w1) * half_dt);

            if validate_finite
                && (!fb.x_m.is_finite()
                    || !fb.p_lin.is_finite()
                    || !fb.l_body.is_finite()
                    || !fb.q_rot.is_finite())
            {
                return Err(MultibodyError::Numerical(format!(
                    "Non-finite 6-DOF state on body part {} at step {} (try smaller dt_fs)",
                    fb.part_id, self.step_count
                )));
            }
        }
        for mp in &mut self.modal_parts {
            for m in 0..mp.n_modes {
                let q_l = if include_long { mp.q_long_n[m] } else { 0.0 };
                mp.p_u[m] += half_dt * (mp.q_short_n[m] + q_l);
                if validate_finite && (!mp.u_m[m].is_finite() || !mp.p_u[m].is_finite()) {
                    return Err(MultibodyError::Numerical(format!(
                        "Non-finite modal state on part {} mode {m} at step {}",
                        mp.part_id, self.step_count
                    )));
                }
            }
        }
        if has_fluid {
            self.fluid.kick_b(half_dt);
            if validate_finite {
                self.fluid.record_step_telemetry(2.0 * half_dt);
                if !self.fluid.all_finite() {
                    return Err(MultibodyError::Numerical(format!(
                        "Non-finite working-fluid molecule state at step {}",
                        self.step_count
                    )));
                }
            }
        }
        Ok(())
    }

    /// Unified symplectic `A(half_dt)` coordinate half-drift across 1-DOF joints, 6-DOF DLM free
    /// rigid bodies, exact trigonometric modal oscillators, and 6-DOF working fluid.
    fn drift_a(&mut self, half_dt: f64, has_fluid: bool) {
        for i in 0..self.dofs.len() {
            self.q[i] += half_dt * (self.p[i] / self.dofs[i].inertia_si);
        }
        for fb in &mut self.free_bodies {
            fb.drift_a(half_dt);
        }
        for mp in &mut self.modal_parts {
            mp.drift_harmonic_a(half_dt);
        }
        if has_fluid {
            self.fluid.drift_a(half_dt);
        }
    }

    /// Unified unconditionally-stable `O(dt_sub_s)` step applying exact Ornstein–Uhlenbeck bath
    /// relaxation (`O_bath`), exact analytical gear-mesh damping (`IdealizedKinematic`), and exact
    /// closed-form saturated velocity servos (`O_servo`) with machine-precision `ΔK` accounting.
    fn thermostat_o(
        &mut self,
        dt_sub_s: f64,
        kbt: f64,
        enable_modal_damping: bool,
        has_fluid: bool,
        has_active_servo: bool,
        is_idealized: bool,
    ) {
        for i in 0..self.dofs.len() {
            let gamma = self.dofs[i].drag_si;
            if gamma > 0.0 {
                let m = self.dofs[i].inertia_si;
                let c1 = (-gamma * dt_sub_s / m).exp();
                let ke_before = 0.5 * self.p[i] * self.p[i] / m;
                let noise = if kbt > 0.0 {
                    let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
                    c2 * (m * kbt).sqrt() * self.rng.next_normal()
                } else {
                    0.0
                };
                self.p[i] = c1 * self.p[i] + noise;
                let ke_after = 0.5 * self.p[i] * self.p[i] / m;
                self.bath_heat_j += ke_before - ke_after;
            }
        }
        for fb in &mut self.free_bodies {
            if fb.drag_lin_ns_m > 0.0 {
                let m = fb.mass_kg;
                let c1 = (-fb.drag_lin_ns_m * dt_sub_s / m).exp();
                let ke_before = 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                let scale_n = if kbt > 0.0 {
                    (1.0 - c1 * c1).max(0.0).sqrt() * (m * kbt).sqrt()
                } else {
                    0.0
                };
                fb.p_lin = c1 * fb.p_lin
                    + DVec3::new(
                        scale_n * self.rng.next_normal(),
                        scale_n * self.rng.next_normal(),
                        scale_n * self.rng.next_normal(),
                    );
                let ke_after = 0.5 * fb.p_lin.length_squared() * fb.inv_mass_kg;
                self.bath_heat_j += ke_before - ke_after;
            }
            if fb.drag_rot_nms_rad > 0.0 {
                let ke_before = 0.5
                    * (fb.l_body.x * fb.l_body.x * fb.inv_i_prin.x
                        + fb.l_body.y * fb.l_body.y * fb.inv_i_prin.y
                        + fb.l_body.z * fb.l_body.z * fb.inv_i_prin.z);
                let mut l_arr = fb.l_body.to_array();
                let i_arr = fb.i_prin.to_array();
                for k in 0..3 {
                    let ik = i_arr[k];
                    let c1 = (-fb.drag_rot_nms_rad * dt_sub_s / ik).exp();
                    let noise = if kbt > 0.0 {
                        (1.0 - c1 * c1).max(0.0).sqrt() * (ik * kbt).sqrt() * self.rng.next_normal()
                    } else {
                        0.0
                    };
                    l_arr[k] = c1 * l_arr[k] + noise;
                }
                fb.l_body = DVec3::from_array(l_arr);
                let ke_after = 0.5
                    * (fb.l_body.x * fb.l_body.x * fb.inv_i_prin.x
                        + fb.l_body.y * fb.l_body.y * fb.inv_i_prin.y
                        + fb.l_body.z * fb.l_body.z * fb.inv_i_prin.z);
                self.bath_heat_j += ke_before - ke_after;
            }
        }
        if enable_modal_damping {
            for mp in &mut self.modal_parts {
                for m in 0..mp.n_modes {
                    let gamma = mp.damping_ns_m[m];
                    if gamma > 0.0 {
                        let mass = mp.mass_kg[m];
                        let c1 = (-gamma * dt_sub_s / mass).exp();
                        let ke_before = 0.5 * mp.p_u[m] * mp.p_u[m] * mp.inv_mass_kg[m];
                        let noise = if kbt > 0.0 {
                            (1.0 - c1 * c1).max(0.0).sqrt()
                                * (mass * kbt).sqrt()
                                * self.rng.next_normal()
                        } else {
                            0.0
                        };
                        mp.p_u[m] = c1 * mp.p_u[m] + noise;
                        let ke_after = 0.5 * mp.p_u[m] * mp.p_u[m] * mp.inv_mass_kg[m];
                        self.bath_heat_j += ke_before - ke_after;
                    }
                }
            }
        }
        if has_fluid && self.spec.temperature_k > 0.0 {
            self.bath_heat_j += self.fluid.thermostat_o(dt_sub_s, self.spec.temperature_k);
        }
        if is_idealized {
            self.apply_idealized_mesh_damping(dt_sub_s);
        }
        if has_active_servo {
            self.apply_velocity_servos(dt_sub_s);
        }
    }

    /// Unified outer r-RESPA `B_long(half_dt_outer)` kick (pure NVE / non-servo) or exact
    /// trapezoidal macro-closure `0.5 * dt_outer * (F_long(q_1) - F_long(q_0))` (active servo).
    fn kick_b_long(
        &mut self,
        half_dt_outer: f64,
        trapezoidal_delta: bool,
        validate_finite: bool,
    ) -> Result<(), MultibodyError> {
        for i in 0..self.dofs.len() {
            let df_l = if trapezoidal_delta {
                self.f_long[i] - self.f_long_prev[i]
            } else {
                self.f_long[i]
            };
            self.p[i] += half_dt_outer * df_l;
            if validate_finite && !self.p[i].is_finite() {
                return Err(MultibodyError::Numerical(format!(
                    "Non-finite momentum on DOF {i} at step {}",
                    self.step_count
                )));
            }
        }
        for (fb_idx, fb) in self.free_bodies.iter_mut().enumerate() {
            let (df_l, dtau_l) = if trapezoidal_delta {
                let (prev_f, prev_tau) = self.fb_long_prev[fb_idx];
                (fb.f_long_n - prev_f, fb.tau_long_nm - prev_tau)
            } else {
                (fb.f_long_n, fb.tau_long_nm)
            };
            fb.p_lin += half_dt_outer * df_l;
            let tau_long_b = fb.q_rot.conjugate() * dtau_l;
            fb.l_body += half_dt_outer * tau_long_b;
            if validate_finite && (!fb.p_lin.is_finite() || !fb.l_body.is_finite()) {
                return Err(MultibodyError::Numerical(format!(
                    "Non-finite 6-DOF momentum on body part {} at step {}",
                    fb.part_id, self.step_count
                )));
            }
        }
        for (mp_idx, mp) in self.modal_parts.iter_mut().enumerate() {
            for m in 0..mp.n_modes {
                let dq_l = if trapezoidal_delta {
                    mp.q_long_n[m] - self.mp_long_prev[mp_idx][m]
                } else {
                    mp.q_long_n[m]
                };
                mp.p_u[m] += half_dt_outer * dq_l;
                if validate_finite && !mp.p_u[m].is_finite() {
                    return Err(MultibodyError::Numerical(format!(
                        "Non-finite modal momentum on part {} mode {m} at step {}",
                        mp.part_id, self.step_count
                    )));
                }
            }
        }
        Ok(())
    }

    /// Snapshots current long-range forces into pre-allocated scratch buffers for trapezoidal
    /// macro-step closure when `VelocityServo` is active.
    fn snapshot_long_range_forces(&mut self) {
        self.f_long_prev.resize(self.dofs.len(), 0.0);
        self.f_long_prev.copy_from_slice(&self.f_long);
        self.fb_long_prev
            .resize(self.free_bodies.len(), (DVec3::ZERO, DVec3::ZERO));
        for (dst, fb) in self.fb_long_prev.iter_mut().zip(&self.free_bodies) {
            *dst = (fb.f_long_n, fb.tau_long_nm);
        }
        self.mp_long_prev
            .resize(self.modal_parts.len(), [0.0; MAX_MODAL_MODES]);
        for (dst, mp) in self.mp_long_prev.iter_mut().zip(&self.modal_parts) {
            *dst = mp.q_long_n;
        }
    }

    /// Advances the coupled multibody machine by `n_steps` symmetric BAOAB Langevin steps.
    ///
    /// In [`MachinePhysicsMode::AtomicContact`], uses exact symmetric **r-RESPA** dual-shell
    /// splitting with exact analytical `O_servo(dt_sub)` inside each inner `O` step: the fast
    /// short-range Pauli shell (`r <= 4.2 Å`) substeps at `<= 7.5 fs` (`<= 5.0 fs` for 6-DOF),
    /// while the smooth long-range dispersion/polar shell (`r in [3.2, r_cut]`) refreshes once
    /// per outer macro-step (`<= 45.0 fs`), conserving First-Law energy to `< 1e-4` even for
    /// arbitrarily stiff velocity servos.
    pub fn step_n(&mut self, n_steps: usize) -> Result<(), MultibodyError> {
        if self.forces_dirty {
            let old_u = self.potential_j;
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
            self.forces_dirty = false;
        }
        let dt_s = self.spec.dt_fs * FS_TO_S;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(MultibodyError::Numerical(
                "Invalid integration timestep".to_string(),
            ));
        }
        let is_atomic = self.spec.physics_mode == MachinePhysicsMode::AtomicContact;
        let has_free = !self.free_bodies.is_empty();
        let has_modal = !self.modal_parts.is_empty();
        let has_fluid = is_atomic && self.fluid.is_active();
        let enable_modal_damping = self.spec.temperature_k > 0.0
            || self.dofs.iter().any(|d| d.drag_si > 0.0)
            || self
                .free_bodies
                .iter()
                .any(|fb| fb.drag_lin_ns_m > 0.0 || fb.drag_rot_nms_rad > 0.0);

        // Free 6-DOF, covalent modal oscillators, and light 6-DOF gas molecules have faster Pauli
        // impact frequencies than 1-DOF rigid rails, so cap inner micro-substeps accordingly.
        let mut max_sub_fs: f64 = match (has_free, has_modal) {
            (_, true) => 3.0,
            (true, false) => 5.0,
            (false, false) => 7.5,
        };
        if has_fluid {
            let fluid_cap = if self.fluid.has_polyatomic() {
                1.25
            } else {
                2.0
            };
            max_sub_fs = max_sub_fs.min(fluid_cap);
        }
        if is_atomic && self.initial_near_overlap {
            max_sub_fs = max_sub_fs.min(2.5);
        }
        if is_atomic && self.initial_severe_overlap {
            max_sub_fs = max_sub_fs.min(1.0);
        }
        // Physical kinematic barrier-resolution bound for ultra-lightweight rotors (`I ~ 1e-43`):
        // ensures a single `B(dt_sub/2)` corrugation kick cannot exceed `v_target` and stall the
        // midpoint `O_servo`, while remaining strictly independent of servo gain `kp_si` (zero CFL
        // cliff) and leaving normal bearings (`I >= 1e-41`) untouched at `7.5 fs`.
        if is_atomic && self.drive_scale != 0.0 {
            for drive in &self.spec.drives {
                if let MachineDriveSpec::VelocityServo {
                    target_joint,
                    target_vel_si,
                    max_effort_si,
                    ..
                } = drive
                {
                    let v_tgt = (target_vel_si * self.drive_scale).abs();
                    let f_cap = max_effort_si.abs() * self.drive_scale.abs().max(1.0);
                    if v_tgt > 1.0e-12 && f_cap > 1.0e-35 {
                        let inertia_opt =
                            self.joint_to_dof
                                .get(*target_joint)
                                .and_then(|o| *o)
                                .map(|d| self.dofs[d].inertia_si)
                                .or_else(|| {
                                    self.joint_to_free.get(*target_joint).and_then(|o| *o).map(
                                        |fi| {
                                            let fb = &self.free_bodies[fi];
                                            if fb.drive_is_linear {
                                                fb.mass_kg
                                            } else {
                                                fb.i_prin.min_element()
                                            }
                                        },
                                    )
                                });
                        if let Some(inertia) = inertia_opt {
                            let t_barrier_fs = (1.25 * inertia * v_tgt / f_cap) / FS_TO_S;
                            if t_barrier_fs < max_sub_fs {
                                max_sub_fs = max_sub_fs.min(t_barrier_fs.max(0.5));
                            }
                        }
                    }
                }
            }
        }
        let substeps = if is_atomic && self.spec.dt_fs > max_sub_fs {
            (self.spec.dt_fs / max_sub_fs).ceil().clamp(1.0, 48.0) as usize
        } else {
            1
        };
        let dt_sub_s = dt_s / (substeps as f64);
        let half_dt = 0.5 * dt_sub_s;
        let kbt = BOLTZMANN_J_PER_K * self.spec.temperature_k.max(0.0);

        let max_macro_steps = if is_atomic && !has_modal {
            if has_fluid {
                (12.0 / self.spec.dt_fs).floor().clamp(1.0, 4.0) as usize
            } else if self.spec.dt_fs < 5.0 {
                (10.0 / self.spec.dt_fs).floor().clamp(1.0, 2.0) as usize
            } else {
                // At `dt_fs >= 5.0`, inner substeps (`<= 7.5 fs` / `<= 5.0 fs` 6-DOF) already
                // provide up to 4:1–5:1 r-RESPA leverage per step while keeping `dt_outer == dt_fs`
                // strictly monotonic (preventing accuracy regressions when lowering `dt_fs`).
                1
            }
        } else {
            1
        };

        let has_active_servo = self.drive_scale != 0.0
            && self.spec.drives.iter().any(|d| {
                matches!(
                    d,
                    MachineDriveSpec::VelocityServo {
                        kp_si,
                        max_effort_si,
                        ..
                    } if *kp_si > 0.0 && *max_effort_si != 0.0
                )
            });

        // In pure NVE / non-servo runs, use exact textbook outer r-RESPA `B_long(dt_outer/2)`.
        // When an active `VelocityServo` is present, integrate `O_servo(dt_sub)` analytically
        // inside every inner `O` step while feeding macro-cached `f_long` across inner `B_short`
        // kicks and closing with the exact trapezoidal correction `0.5 * dt_outer * (F_l(q_1) - F_l(q_0))`,
        // keeping `evaluate_long_only()` at exactly ONCE per macro-step.
        let split_long_inner = is_atomic && has_active_servo;
        let outer_respa_b_long = is_atomic && !split_long_inner;

        let mut remaining = n_steps;
        while remaining > 0 {
            let macro_steps = remaining.min(max_macro_steps);
            remaining -= macro_steps;
            let half_dt_outer = 0.5 * (macro_steps as f64) * dt_s;

            if outer_respa_b_long {
                self.kick_b_long(half_dt_outer, false, false)?;
            } else if split_long_inner {
                self.snapshot_long_range_forces();
            }

            let inner_iters = macro_steps * substeps;
            for _ in 0..inner_iters {
                self.kick_b_short(half_dt, split_long_inner, has_fluid, false)?;
                self.drift_a(half_dt, has_fluid);
                self.thermostat_o(
                    dt_sub_s,
                    kbt,
                    enable_modal_damping,
                    has_fluid,
                    has_active_servo,
                    !is_atomic,
                );
                self.drift_a(half_dt, has_fluid);
                self.time_s += dt_sub_s;
                self.evaluate_forces_inner(false);
                self.kick_b_short(half_dt, split_long_inner, has_fluid, true)?;
            }

            // Refresh r-RESPA long-range shell ONCE per macro-block, close `B_long`, and apply
            // zero-overshoot atomic collision damping unconditionally whenever repulsive contacts exist.
            if is_atomic {
                self.evaluate_long_only();
                self.kick_b_long(half_dt_outer, split_long_inner, true)?;
                if self.atomic_contact.last_telemetry().active_repulsive_pairs > 0 {
                    let dt_outer_s = (macro_steps as f64) * dt_s;
                    self.apply_macro_collision_damping(dt_outer_s);
                }
            }

            self.step_count += macro_steps as u64;

            // Update low-pass signed velocity EMA (~0.25 ps time constant) so symmetric
            // high-frequency micro-vibration inside a jammed contact pocket averages to ~0.
            let dt_macro_s = (macro_steps as f64) * dt_s;
            let ema_a = 1.0 - (-dt_macro_s / 2.5e-13).exp();
            for (d_idx, dof) in self.dofs.iter().enumerate() {
                let v = self.p[d_idx] / dof.inertia_si;
                if let Some(slot) = self.dof_vel_ema.get_mut(d_idx) {
                    *slot += ema_a * (v - *slot);
                }
            }
            for (fb_idx, fb) in self.free_bodies.iter().enumerate() {
                let v = if fb.drive_is_linear {
                    (fb.p_lin * fb.inv_mass_kg).dot(fb.ref_axis)
                } else {
                    fb.omega_world().dot(fb.ref_axis)
                };
                if let Some(slot) = self.free_vel_ema.get_mut(fb_idx) {
                    *slot += ema_a * (v - *slot);
                }
            }

            let ke_now = self.kinetic_energy_j();
            let e_now = ke_now + self.potential_j;
            self.energy_scale_j = self
                .energy_scale_j
                .max(e_now.abs())
                .max(self.drive_work_j.abs())
                .max(self.bath_heat_j.abs())
                .max(self.mesh_damping_heat_j.abs());

            // Numerical blowup circuit breaker: never let a severe atomic-overlap instability
            // masquerade as a 26 THz spinning motor.
            if is_atomic && self.step_count >= 2 {
                let lhs = e_now - self.initial_mech_j;
                let rhs = self.drive_work_j - self.bath_heat_j - self.mesh_damping_heat_j;
                let residual = (lhs - rhs).abs() / self.energy_scale_j.max(1.0e-24);
                let ke_ev = ke_now / super::EV_TO_J;
                if residual > 0.35 && ke_ev > 500.0 {
                    return Err(MultibodyError::Numerical(format!(
                        "Simulation paused: severe atomic overlap exceeded integrator stability (First-Law drift {:.1}%). Separate overlapping parts or reduce timestep.",
                        residual * 100.0
                    )));
                }
            }
        }

        // Update optional Stewart 6-DOF workstation slew pose from its driver phase.
        if let Some(ref b) = self.spec.stewart_binding {
            let phase = b
                .phase_driver_joint
                .and_then(|j| {
                    let q = self.joint_position(j)?;
                    let is_rot = self
                        .spec
                        .joints
                        .get(j)
                        .is_none_or(MachineJointSpec::is_rotational);
                    // Linear phase drivers (e.g. StewartArm actuator) map 1 nm -> 1 rad slew cycle.
                    Some(if is_rot { q } else { q * 1.0e9 })
                })
                .unwrap_or(self.time_s * 1.0e11);
            // Wrap modulo 4π (= 2·TAU) so `0.5 * phase`, `phase`, and `2.0 * phase` remain
            // continuous with full f64 trig precision across arbitrarily long trajectories.
            let phase = phase.rem_euclid(2.0 * TAU);
            self.stewart_pose = StewartPose {
                tx_angstrom: b.slew_radius_a * phase.cos(),
                ty_angstrom: b.slew_radius_a * phase.sin(),
                tz_angstrom: b.z_stroke_a * (2.0 * phase).sin(),
                rx_deg: 2.0 * phase.sin(),
                ry_deg: 2.0 * phase.cos(),
                rz_deg: 4.0 * (0.5 * phase).sin(),
            };
        }

        Ok(())
    }
}

/// Projects world-space conservative [`PartWrench`]es onto free 6-DOF bodies and 1-DOF joint
/// chains via the exact Jacobian transpose `Q_d = J_dᵀ W` without copying the wrench slice.
#[allow(clippy::too_many_arguments)]
fn project_part_wrenches(
    wrenches: &[PartWrench],
    num_parts: usize,
    part_to_free: &[Option<usize>],
    part_chain: &[Vec<usize>],
    part_states: &[PartSpatialState],
    dofs: &[DofRuntime],
    joints: &[MachineJointSpec],
    joint_parent_tf: &[RigidTransform],
    free_bodies: &mut [FreeBodyState],
    dof_forces: &mut [f64],
    is_long: bool,
) {
    for (pid, &w) in wrenches.iter().enumerate().take(num_parts) {
        if w.force_cons_n == DVec3::ZERO && w.torque_cons_nm == DVec3::ZERO {
            continue;
        }
        if let Some(fb_idx) = part_to_free[pid] {
            if is_long {
                free_bodies[fb_idx].f_long_n += w.force_cons_n;
                free_bodies[fb_idx].tau_long_nm += w.torque_cons_nm;
            } else {
                free_bodies[fb_idx].f_short_n += w.force_cons_n;
                free_bodies[fb_idx].tau_short_nm += w.torque_cons_nm;
            }
            continue;
        }
        let chain = &part_chain[pid];
        if chain.is_empty() {
            continue;
        }
        let world_com_a = part_states[pid].world_com_a;
        for &d in chain {
            let j_idx = dofs[d].joint_index;
            let (u_lin, u_ang) =
                joint_unit_velocity(&joints[j_idx], joint_parent_tf[j_idx], world_com_a);
            dof_forces[d] += u_lin.dot(w.force_cons_n) + u_ang.dot(w.torque_cons_nm);
        }
    }
}

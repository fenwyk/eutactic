//! M11 GPU multibody machine simulation lifecycle, worker checkout/reclaim, swept DRC, and drive overlays.

use eutactic_core::{PartPairClearance, SweptDrcFinding};
use glam::Vec3;
use web_time::Instant;

use crate::renderer::{DriveOverlayKind, JointDriveOverlay};

use super::{ForceModelKind, PartAnchorMode, WorkbenchMode, WorkbenchState};

impl WorkbenchState {
    /// Resolves the authoritative [`eutactic_phys::MachineSpec`] for the active assembly:
    /// active recipe `[machine]` -> authored assembly mates (for imported / standalone assemblies)
    /// -> calibrated built-in preset spec.
    #[must_use]
    pub fn resolved_machine_spec(&self) -> (eutactic_phys::MachineSpec, Option<String>) {
        if let Some(ref recipe) = self.active_recipe {
            match eutactic_cad::compile_recipe_machine_for_assembly(recipe, &self.assembly) {
                Ok(Some(s)) => (s, None),
                Ok(None) => (
                    eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                    None,
                ),
                Err(err) => (
                    eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                    Some(err.to_string()),
                ),
            }
        } else if self.is_imported_or_standalone() {
            (
                eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                None,
            )
        } else {
            (
                eutactic_cad::default_machine_spec_for_preset(&self.params, &self.assembly),
                None,
            )
        }
    }

    /// Returns `true` if an up-to-date multibody simulator is active locally or on `sim_worker`
    /// matching the current `geometry_rev`.
    #[must_use]
    pub fn has_machine_sim(&self) -> bool {
        (self.machine_sim.is_some() || self.sim_worker.is_active())
            && self.machine_sim_geometry_rev == self.geometry_rev
    }

    /// Returns a read-only `(MachineSpec, drive_scale)` view without reclaiming from `sim_worker`.
    #[must_use]
    pub fn machine_spec_and_drive_scale(&self) -> Option<(&eutactic_phys::MachineSpec, f64)> {
        if let Some(ref sim) = self.machine_sim {
            Some((&sim.spec, sim.drive_scale))
        } else {
            self.machine_ui_snapshot
                .as_ref()
                .map(|snap| (&snap.spec, snap.drive_scale))
        }
    }

    /// Refreshes the cached UI metadata snapshot from `self.machine_sim` when locally owned.
    pub fn refresh_machine_ui_snapshot(&mut self) {
        if let Some(ref sim) = self.machine_sim {
            self.machine_ui_snapshot = Some(crate::sim_worker::MachineUiSnapshot::from_sim(sim));
        }
    }

    /// Reclaims exclusive ownership of `MultibodySimulation` from the background worker thread
    /// if currently checked out, updating local transforms & telemetry cleanly.
    pub fn reclaim_machine_sim(&mut self) {
        if let Some(sim) = self.sim_worker.reclaim() {
            self.machine_part_transforms = sim.compute_part_transforms_f32();
            self.machine_fluid_sites = sim.fluid_site_spheres();
            self.machine_telemetry = Some(sim.telemetry());
            self.machine_ui_snapshot = Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
            self.machine_sim = Some(sim);
            self.machine_transforms_dirty = true;
        }
    }

    /// Reclaims `machine_sim` from the background worker if needed and returns a mutable borrow.
    pub fn ensure_machine_sim_mut(&mut self) -> Option<&mut eutactic_phys::MultibodySimulation> {
        self.reclaim_machine_sim();
        self.machine_sim.as_mut()
    }

    /// Stops any active worker checkout and drops the active multibody simulator cleanly.
    pub fn clear_machine_sim(&mut self) {
        let _ = self.sim_worker.reclaim();
        let _ = self.machine_sim.take();
        self.machine_ui_snapshot = None;
        self.machine_sim_geometry_rev = 0;
        self.machine_step_ms_ema = 0.0;
        self.machine_steps_per_sec = 0.0;
    }

    /// Initializes (or re-initializes) the M11 coupled BAOAB multibody simulator for the active
    /// assembly, using `[machine]` from the active recipe if present, authored mates on imported
    /// structures, or the calibrated preset spec.
    pub fn init_machine_sim(&mut self) {
        let _ = self.sim_worker.reclaim();
        self.machine_sim_geometry_rev = self.geometry_rev;
        let (mut spec, compile_err) = self.resolved_machine_spec();
        if let Some(err) = compile_err {
            self.pending_toast = Some((true, err));
        }
        if self.machine_free_6dof {
            spec = spec.promote_to_free_6dof();
        }
        let fm_key = self.compliance_cache_key();
        if let Some((rev, ref key, ref summaries)) = self.machine_compliance_cache
            && rev == self.geometry_rev
            && *key == fm_key
        {
            for s in summaries {
                if let Some(eutactic_phys::MachineJointSpec::CompliantFlexure {
                    stiffness_si,
                    cubic_stiffness_si,
                    drag_coeff_si,
                    calibration_source,
                    ..
                }) = spec.joints.get_mut(s.joint_index)
                {
                    *stiffness_si = s.stiffness_si;
                    *cubic_stiffness_si = s.cubic_stiffness_si;
                    if *drag_coeff_si <= 0.0 {
                        *drag_coeff_si = s.drag_coeff_si;
                    }
                    *calibration_source = s.calibration_source.clone();
                }
            }
        }
        if self.machine_modal_elastic {
            if let Some((rev, ref key, ref cached_bases)) = self.machine_modal_cache
                && rev == self.geometry_rev
                && *key == fm_key
            {
                spec.modal_parts = cached_bases.clone();
            }
        } else {
            spec.modal_parts.clear();
        }
        let custom_delta = (self.force_model == ForceModelKind::CustomDelta)
            .then_some(self.custom_delta.as_deref())
            .flatten();
        match eutactic_phys::MultibodySimulation::new_with_options(
            &self.assembly,
            spec,
            eutactic_phys::AtomicContactPotentialKind::AutoDelta,
            custom_delta,
            self.polar_charge_mode,
            None,
        ) {
            Ok(mut sim) => {
                let any_non_zero_mate = self
                    .assembly
                    .mates
                    .iter()
                    .filter_map(eutactic_core::KinematicMate::scalar_range)
                    .any(|(v, _, _, _)| v.abs() > 1e-6);
                if any_non_zero_mate {
                    sim.sync_from_assembly_mates(&self.assembly);
                }
                self.machine_mesh_audits = sim.audit_gear_meshes(&self.assembly);
                self.machine_part_transforms = sim.compute_part_transforms_f32();
                self.machine_fluid_sites = sim.fluid_site_spheres();
                self.machine_telemetry = Some(sim.telemetry());
                self.machine_ui_snapshot =
                    Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                self.machine_sim = Some(sim);
                self.machine_step_ms_ema = 0.0;
                self.machine_steps_per_sec = 0.0;
                self.machine_transforms_dirty = true;
                if self.view.overlay_joint_drives {
                    self.gpu_dirty = true;
                }
            }
            Err(err) => {
                self.machine_playing = false;
                self.machine_mesh_audits.clear();
                self.pending_toast = Some((true, err.to_string()));
            }
        }
    }

    /// Re-derives every `GearMesh` backlash deadband in `machine_sim` directly from the real
    /// atomic coordinates of `self.assembly` (eliminating any phantom-gap warnings).
    pub fn calibrate_machine_gear_meshes(&mut self) {
        self.reclaim_machine_sim();
        if let Some(ref mut sim) = self.machine_sim {
            self.machine_mesh_audits = sim.calibrate_gear_meshes(&self.assembly);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
            self.pending_toast = Some((
                false,
                "Calibrated gear-mesh contact deadbands directly from atomic positions."
                    .to_string(),
            ));
        }
    }

    /// Advances the active M11 multibody machine simulation by `n_steps` and pushes GPU transforms.
    pub fn step_machine_sim(&mut self, n_steps: usize) {
        self.reclaim_machine_sim();
        if !self.has_machine_sim() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            let t0 = Instant::now();
            match sim.step_n(n_steps) {
                Ok(()) => {
                    if n_steps > 0 {
                        let elapsed_s = t0.elapsed().as_secs_f64();
                        let per_step_ms = (elapsed_s * 1_000.0) / (n_steps as f64);
                        self.machine_step_ms_ema = if self.machine_step_ms_ema <= 0.0 {
                            per_step_ms
                        } else {
                            self.machine_step_ms_ema * 0.75 + per_step_ms * 0.25
                        };
                        if elapsed_s > 1.0e-9 {
                            self.machine_steps_per_sec = (n_steps as f64) / elapsed_s;
                        }
                    }
                    self.machine_part_transforms = sim.compute_part_transforms_f32();
                    self.machine_fluid_sites = sim.fluid_site_spheres();
                    self.machine_telemetry = Some(sim.telemetry());
                    self.machine_transforms_dirty = true;
                }
                Err(err) => {
                    self.machine_playing = false;
                    self.pending_toast = Some((true, err.to_string()));
                }
            }
        }
    }

    /// Resets the active M11 multibody machine simulation back to `t = 0` rest transforms.
    pub fn reset_machine_sim(&mut self) {
        self.machine_playing = false;
        self.reclaim_machine_sim();
        if let Some(ref mut sim) = self.machine_sim {
            sim.reset();
            self.machine_part_transforms = sim.compute_part_transforms_f32();
            self.machine_fluid_sites = sim.fluid_site_spheres();
            self.machine_telemetry = Some(sim.telemetry());
            self.machine_step_ms_ema = 0.0;
            self.machine_steps_per_sec = 0.0;
            self.refresh_machine_ui_snapshot();
            self.machine_transforms_dirty = true;
        } else {
            self.init_machine_sim();
        }
    }

    /// Updates bath temperature (`K`) on the active M11 multibody simulator (`0 K` = pure NVE).
    pub fn set_machine_temperature(&mut self, temp_k: f64) {
        if self.sim_worker.is_active() {
            self.sim_worker.set_temperature(temp_k);
            if let Some(ref mut snap) = self.machine_ui_snapshot {
                snap.spec.temperature_k = temp_k.max(0.0);
            }
            if let Some(ref mut tel) = self.machine_telemetry {
                tel.temperature_k = temp_k.max(0.0);
            }
            return;
        }
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            sim.set_temperature_k(temp_k);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
        }
    }

    /// Toggles the live multibody simulator between real-time pairwise `AtomicContact` and
    /// `IdealizedKinematic` analytical couplings.
    pub fn toggle_machine_physics_mode(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            let next = sim.physics_mode().toggle();
            if next == eutactic_phys::MachinePhysicsMode::IdealizedKinematic
                && self.machine_free_6dof
            {
                self.machine_free_6dof = false;
                self.init_machine_sim();
                if let Some(ref mut sim2) = self.machine_sim {
                    sim2.set_physics_mode(next);
                    self.machine_telemetry = Some(sim2.telemetry());
                    self.refresh_machine_ui_snapshot();
                }
                return;
            }
            sim.set_physics_mode(next);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
        }
    }

    /// Stable cache key combining active force model selection & custom Δ-NN label.
    fn compliance_cache_key(&self) -> String {
        match self.force_model {
            ForceModelKind::CustomDelta => self
                .custom_delta_label
                .clone()
                .unwrap_or_else(|| "custom_delta".to_string()),
            other => other.cache_key().to_string(),
        }
    }

    /// Toggles unconstrained 6-DOF `FreeRigidBody` quaternion BAOAB mode (bearing-only atomic
    /// restraint with zero invisible 1-DOF axis rails).
    pub fn toggle_machine_free_6dof(&mut self) {
        self.machine_free_6dof = !self.machine_free_6dof;
        self.machine_playing = false;
        self.init_machine_sim();
        self.pending_toast = Some((
            false,
            if self.machine_free_6dof {
                "Unconstrained 6-DOF active — parts are held solely by atomic bearing & end-cap contacts."
                    .to_string()
            } else {
                "Switched back to 1-DOF axis-guided Atomic Contact.".to_string()
            },
        ));
    }

    /// Toggles Craig–Bampton covalent modal elasticity on movable parts, reusing cached modes
    /// keyed by `(geometry_rev, force_model_id)` or computing them off-thread in the worker.
    pub fn toggle_machine_modal_elastic(&mut self) {
        self.machine_modal_elastic = !self.machine_modal_elastic;
        self.machine_playing = false;
        if !self.machine_modal_elastic {
            self.init_machine_sim();
            self.pending_toast = Some((
                false,
                "Modal elasticity disabled (rigid-body sub-parts).".to_string(),
            ));
            return;
        }
        let fm_key = self.compliance_cache_key();
        let cache_hit = self
            .machine_modal_cache
            .as_ref()
            .is_some_and(|(rev, key, _)| *rev == self.geometry_rev && *key == fm_key);
        if cache_hit {
            self.init_machine_sim();
            self.pending_toast = Some((
                false,
                "Modal elasticity active (loaded from geometry cache).".to_string(),
            ));
        } else {
            self.reclaim_machine_sim();
            if self.machine_sim.is_none() {
                self.init_machine_sim();
            }
            if let Some(ref sim) = self.machine_sim {
                let (delta, _) = self.active_delta_for_assembly(&self.assembly);
                self.worker.submit_build_modal_modes(
                    self.assembly.clone(),
                    sim.spec.clone(),
                    delta,
                    self.geometry_rev,
                    fm_key,
                );
            }
        }
    }

    /// Dispatches background atomistic compliance calibration for every `CompliantFlexure` joint.
    pub fn request_calibrate_machine_compliance(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref sim) = self.machine_sim {
            let fm_key = self.compliance_cache_key();
            let (delta, _) = self.active_delta_for_assembly(&self.assembly);
            self.worker.submit_calibrate_machine_compliance(
                self.assembly.clone(),
                sim.spec.clone(),
                delta,
                self.geometry_rev,
                fm_key,
            );
        }
    }

    /// Updates the global external drive torque / speed multiplier on the M11 simulator.
    pub fn set_machine_drive_scale(&mut self, scale: f64) {
        if self.sim_worker.is_active() {
            self.sim_worker.set_drive_scale(scale);
            if let Some(ref mut snap) = self.machine_ui_snapshot {
                snap.drive_scale = scale;
            }
            if self.view.overlay_joint_drives {
                self.gpu_dirty = true;
            }
            return;
        }
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            sim.drive_scale = scale;
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
            if self.view.overlay_joint_drives {
                self.gpu_dirty = true;
            }
        }
    }

    /// Submits a background dynamic swept-envelope DRC audit from `Design` (active trajectory if
    /// loaded, otherwise sweeping the active movable mate across its full travel range).
    pub fn request_swept_drc_design(&mut self) {
        if let Some(ref traj) = self.trajectory
            && traj.frames.len() >= 2
        {
            self.worker
                .submit_swept_drc_trajectory(self.assembly.clone(), traj.clone(), 16);
            return;
        }
        if let Some(mate_idx) = self.clamped_mate_index() {
            self.worker
                .submit_swept_drc_mate(self.assembly.clone(), mate_idx, 17);
        }
    }

    /// Submits a background dynamic swept-envelope DRC audit across a 1,000-step multibody rollout
    /// of the active machine in `Simulate`.
    pub fn request_swept_drc_machine(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref sim) = self.machine_sim {
            self.worker
                .submit_swept_drc_machine(self.assembly.clone(), sim.clone(), 1_000, 12);
        }
    }

    /// Jumps the 3D viewport directly to a dynamic swept-envelope DRC finding's worst pose,
    /// highlights the clashing atom pair with the 2-atom 3D caliper, and frames the clash midpoint.
    pub fn jump_to_swept_finding(&mut self, finding: &SweptDrcFinding) {
        self.machine_playing = false;
        self.traj_playing = false;
        if let Some((mate_idx, val)) = finding.mate_value {
            self.jump_mate_scalar(mate_idx, val);
        } else if let Some(ref tfs) = finding.part_transforms {
            self.machine_part_transforms = tfs
                .iter()
                .copied()
                .map(eutactic_phys::rigid_to_mat4_f32)
                .collect();
            self.machine_transforms_dirty = true;
        } else if self.trajectory.is_some() {
            self.apply_trajectory_frame(finding.frame_index);
        }
        self.caliper_atoms.clear();
        self.caliper_atoms.push(finding.primary_atom);
        self.caliper_atoms.push(finding.secondary_atom);
        self.sync_caliper_to_view();
        if let Some(r) = self.renderer.as_mut() {
            r.camera.focus_point(finding.focus_pos, 18.0);
        }
    }

    /// Jumps the 3D viewport to the worst-clearance pose and closest atom pair of a
    /// [`PartPairClearance`] row from the latest swept-envelope audit.
    pub fn jump_to_swept_pair(&mut self, pair: &PartPairClearance) {
        self.machine_playing = false;
        self.traj_playing = false;
        if let Some(ref rep) = self.swept_drc {
            if let Some(matching) = rep.findings.iter().find(|f| {
                (f.primary_atom == pair.atom_a && f.secondary_atom == pair.atom_b)
                    || (f.primary_atom == pair.atom_b && f.secondary_atom == pair.atom_a)
            }) {
                let cloned = matching.clone();
                self.jump_to_swept_finding(&cloned);
                return;
            }
            if let Some((mate_idx, val)) = rep.worst_mate_value
                && rep.worst_frame_index == Some(pair.worst_frame_index)
            {
                self.jump_mate_scalar(mate_idx, val);
            } else if let Some(ref tfs) = rep.worst_part_transforms
                && rep.worst_frame_index == Some(pair.worst_frame_index)
            {
                self.machine_part_transforms = tfs
                    .iter()
                    .copied()
                    .map(eutactic_phys::rigid_to_mat4_f32)
                    .collect();
                self.machine_transforms_dirty = true;
            } else if self.trajectory.is_some() {
                self.apply_trajectory_frame(pair.worst_frame_index);
            }
        }
        self.caliper_atoms.clear();
        self.caliper_atoms.push(pair.atom_a);
        self.caliper_atoms.push(pair.atom_b);
        self.sync_caliper_to_view();
        if let Some(r) = self.renderer.as_mut() {
            r.camera.focus_point(pair.focus_pos, 20.0);
        }
    }

    /// Builds 3D directional torque/thrust indicator overlays for actively driven joints when
    /// `Machine Sim` has an active multibody simulation.
    #[must_use]
    pub fn active_joint_drive_overlays(&self) -> Vec<JointDriveOverlay> {
        if !self.view.overlay_joint_drives || self.active_mode != WorkbenchMode::Simulate {
            return Vec::new();
        }
        let Some((spec, drive_scale)) = self.machine_spec_and_drive_scale() else {
            return Vec::new();
        };
        let bb = self.assembly.posed_bounds();
        let diag = bb.map_or(40.0_f32, |b| {
            let ext = b.max - b.min;
            Vec3::new(ext.x as f32, ext.y as f32, ext.z as f32)
                .length()
                .max(12.0)
        });
        let z_top = bb.map_or(14.0_f32, |b| b.max.z as f32 + 4.0);
        let intensity = (drive_scale.abs() as f32 / 2.0).clamp(0.25, 1.0);
        let mut overlays = Vec::new();

        if drive_scale.abs() >= 1e-6 {
            for drive in &spec.drives {
                let j_idx = drive.target_joint();
                let Some(joint) = spec.joints.get(j_idx) else {
                    continue;
                };
                let sign_raw = match drive {
                    eutactic_phys::MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                        *effort_si * drive_scale
                    }
                    eutactic_phys::MachineDriveSpec::VelocityServo { target_vel_si, .. } => {
                        *target_vel_si * drive_scale
                    }
                    eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                        amplitude_si, ..
                    } => *amplitude_si * drive_scale,
                };
                let direction_sign = if sign_raw < 0.0 { -1.0 } else { 1.0 };

                match joint {
                    eutactic_phys::MachineJointSpec::RevoluteBearing {
                        part_id,
                        axis_origin_a,
                        axis_dir,
                        ..
                    }
                    | eutactic_phys::MachineJointSpec::HelicalScrew {
                        part_id,
                        axis_origin_a,
                        axis_dir,
                        ..
                    } => {
                        let dir =
                            Vec3::new(axis_dir[0] as f32, axis_dir[1] as f32, axis_dir[2] as f32)
                                .normalize_or(Vec3::Z);
                        let mut origin = Vec3::new(
                            axis_origin_a[0] as f32,
                            axis_origin_a[1] as f32,
                            axis_origin_a[2] as f32,
                        );
                        let mut part_max_z = f32::NEG_INFINITY;
                        let mut part_max_r = 0.0_f32;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                let az = a.pos[2] as f32;
                                if az > part_max_z {
                                    part_max_z = az;
                                }
                                let dx = a.pos[0] as f32 - origin.x;
                                let dy = a.pos[1] as f32 - origin.y;
                                let r = dx.hypot(dy);
                                if r > part_max_r {
                                    part_max_r = r;
                                }
                            }
                        }
                        if dir.z.abs() > 0.85 {
                            origin.z = if part_max_z.is_finite() {
                                part_max_z + 3.5
                            } else {
                                z_top
                            };
                        }
                        let ring_r = if part_max_r > 3.0 {
                            (part_max_r * 0.82).clamp(8.0, 30.0)
                        } else {
                            (diag * 0.16).clamp(8.0, 26.0)
                        };
                        overlays.push(JointDriveOverlay {
                            origin,
                            dir,
                            radius: ring_r,
                            kind: DriveOverlayKind::RotaryMotor,
                            direction_sign,
                            intensity,
                        });
                    }
                    eutactic_phys::MachineJointSpec::PrismaticSlide {
                        part_id, axis_dir, ..
                    } => {
                        let dir =
                            Vec3::new(axis_dir[0] as f32, axis_dir[1] as f32, axis_dir[2] as f32)
                                .normalize_or(Vec3::Z);
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                sum += Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                                cnt += 1;
                            }
                        }
                        let origin = if cnt > 0 {
                            sum / (cnt as f32)
                        } else {
                            Vec3::ZERO
                        };
                        overlays.push(JointDriveOverlay {
                            origin,
                            dir,
                            radius: (diag * 0.22).clamp(8.0, 28.0),
                            kind: DriveOverlayKind::LinearActuator,
                            direction_sign,
                            intensity,
                        });
                    }
                    eutactic_phys::MachineJointSpec::FreeRigidBody {
                        part_id,
                        reference_origin_a,
                        reference_axis,
                        drive_is_linear,
                        ..
                    } => {
                        let dir = Vec3::new(
                            reference_axis[0] as f32,
                            reference_axis[1] as f32,
                            reference_axis[2] as f32,
                        )
                        .normalize_or(Vec3::Z);
                        let mut origin = Vec3::new(
                            reference_origin_a[0] as f32,
                            reference_origin_a[1] as f32,
                            reference_origin_a[2] as f32,
                        );
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        let mut part_max_z = f32::NEG_INFINITY;
                        let mut part_max_r = 0.0_f32;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                let p =
                                    Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                                sum += p;
                                cnt += 1;
                                part_max_z = part_max_z.max(p.z);
                                part_max_r = part_max_r.max((p.x - origin.x).hypot(p.y - origin.y));
                            }
                        }
                        if *drive_is_linear {
                            if cnt > 0 {
                                origin = sum / (cnt as f32);
                            }
                            overlays.push(JointDriveOverlay {
                                origin,
                                dir,
                                radius: (diag * 0.22).clamp(8.0, 28.0),
                                kind: DriveOverlayKind::LinearActuator,
                                direction_sign,
                                intensity,
                            });
                        } else {
                            if dir.z.abs() > 0.85 && part_max_z.is_finite() {
                                origin.z = part_max_z + 3.5;
                            }
                            let ring_r = if part_max_r > 3.0 {
                                (part_max_r * 0.82).clamp(8.0, 30.0)
                            } else {
                                (diag * 0.16).clamp(8.0, 26.0)
                            };
                            overlays.push(JointDriveOverlay {
                                origin,
                                dir,
                                radius: ring_r,
                                kind: DriveOverlayKind::RotaryMotor,
                                direction_sign,
                                intensity,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        // Emit subtle machined 3D anchor pin markers on anchored/carbon-locked parts.
        for pm in &self.assembly.parts {
            let mode = self.part_anchor_mode(pm.id);
            if mode == PartAnchorMode::Free {
                continue;
            }
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            let mut max_z = f32::NEG_INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            for a in &self.assembly.atoms {
                if a.part_id == pm.id {
                    let p = Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                    sum += p;
                    cnt += 1;
                    max_z = max_z.max(p.z);
                    max_x = max_x.max(p.x);
                }
            }
            if cnt == 0 {
                continue;
            }
            let com = sum / (cnt as f32);
            let origin = Vec3::new(max_x + 2.2, com.y, max_z.min(com.z + 3.0));
            overlays.push(JointDriveOverlay {
                origin,
                dir: Vec3::Z,
                radius: (diag * 0.14).clamp(6.0, 18.0),
                kind: if mode == PartAnchorMode::CarbonBackboneOnly {
                    DriveOverlayKind::CarbonLockAnchor
                } else {
                    DriveOverlayKind::AnchorPin
                },
                direction_sign: 1.0,
                intensity: 0.7,
            });
        }
        overlays
    }

    /// Returns the active M12 arm stiffness multiplier (`1.0`, `0.35`, or `0.002`).
    #[must_use]
    pub const fn factory_stiffness_scale(&self) -> f64 {
        match self.factory_stiffness_idx {
            1 => 0.35,
            2 => 0.002,
            _ => 1.0,
        }
    }
}

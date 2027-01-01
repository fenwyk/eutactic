//! Per-frame worker polling, live simulation/animation stepping, and GPU upload/render tick.

use std::rc::Rc;

use eutactic_cad::PresetParams;
#[cfg(not(target_arch = "wasm32"))]
use eutactic_cad::{AssemblyRecipe, RecipeFormat};
use eutactic_core::{DrcConfig, run_drc};
use eutactic_phys::{EnergyBreakdown, StewartPose, measure_part_rotation_deg};
use web_time::Instant;

use crate::preferences::MateGizmoMode;
use crate::renderer::{RenderStyle, SceneDiagnostics, ViewportLens};
use crate::worker::{WorkerJobResult, WorkerPayload};

use super::factory::apply_recipe_camera_hint;
#[cfg(not(target_arch = "wasm32"))]
use super::recipe_fingerprint;
use super::{ForceModelKind, WorkbenchMode, WorkbenchState};

impl WorkbenchState {
    fn apply_worker_result(&mut self, res: WorkerJobResult) -> bool {
        let mut state_changed = false;
        match res.outcome {
            Ok(WorkerPayload::Built {
                output,
                initial_strain_ev,
                initial_force_mag,
                initial_energy,
                force_model_notice,
            }) => {
                self.assembly = output.assembly;
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.pending_pose_eval_at = None;
                self.drc = output.drc;
                self.reset_analysis_and_modes_for_new_assembly();
                self.passivation = output.passivation;
                self.per_atom_strain_ev = initial_strain_ev;
                self.per_atom_force_mag = initial_force_mag;
                self.energy = initial_energy;
                self.force_model_notice = force_model_notice;
                self.last_build_ms = res.elapsed_ms;
                // Preserve the user's selected part across visual CAD rebuilds whenever it still exists.
                let sel_valid = self
                    .selected_part
                    .is_some_and(|pid| self.assembly.parts.iter().any(|p| p.id == pid));
                if !sel_valid {
                    self.selected_part = self.assembly.parts.first().map(|p| p.id);
                }
                // Keep active_mate_idx within bounds and synced to the 3D mate axis gizmo.
                if self.assembly.mates.is_empty() {
                    self.active_mate_idx = 0;
                } else if self.active_mate_idx >= self.assembly.mates.len() {
                    self.active_mate_idx = self.assembly.mates.len() - 1;
                }
                self.view.active_mate_idx = self.active_mate_idx;
                self.gpu_dirty = true;
                if self.pending_auto_play_machine {
                    self.pending_auto_play_machine = false;
                    self.init_machine_sim();
                    self.machine_playing = !lumina_ui::preferences().motion.prefers_reduced();
                } else if self.active_mode == WorkbenchMode::Simulate {
                    self.init_machine_sim();
                }
                state_changed = true;
            }
            Ok(WorkerPayload::Relaxed {
                result,
                drc,
                trajectory,
                model_label,
                used_gpu,
                force_model_notice,
            }) => {
                self.push_undo_snapshot();
                for (atom, p) in self.assembly.atoms.iter_mut().zip(result.positions.iter()) {
                    atom.pos = [p.x, p.y, p.z];
                }
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.pending_pose_eval_at = None;
                for mate in &mut self.assembly.mates {
                    mate.set_scalar(0.0);
                }
                let delta = result.final_energy.total_ev - result.initial_energy.total_ev;
                let accel = if used_gpu { "GPU" } else { "CPU" };
                self.drc = drc;
                self.per_atom_strain_ev = result.per_atom_strain_ev;
                self.per_atom_force_mag = result.per_atom_force_mag;
                self.energy = result.final_energy;
                self.force_model_notice = force_model_notice;
                self.is_relaxed = true;
                self.pmf_curve = None;
                self.traj_frame = trajectory.frames.len().saturating_sub(1);
                self.traj_playing = false;
                self.trajectory = Some(trajectory);
                self.last_build_ms = res.elapsed_ms;
                self.pending_toast = Some((
                    false,
                    format!(
                        "FIRE [{accel} · {model_label}] ({} steps, {:.0} ms) · ΔE = {:.1} eV · max |F| = {:.2} eV/Å",
                        result.steps_taken,
                        res.elapsed_ms,
                        delta,
                        result.final_energy.max_force_ev_a
                    ),
                ));
                self.gpu_dirty = true;
                state_changed = true;
            }
            Ok(WorkerPayload::ThermalMd {
                result,
                model_label,
                used_gpu,
                force_model_notice,
            }) => {
                let accel = if used_gpu { "GPU" } else { "CPU" };
                let mean_t = result.mean_temperature_k;
                let max_jit_pm = result.max_atom_jitter_angstrom * 100.0;
                let n_steps = result.steps_taken;
                let part_ids: Vec<u16> = self.assembly.atoms.iter().map(|a| a.part_id).collect();
                let rot_summary: Vec<String> = self
                    .assembly
                    .mates
                    .iter()
                    .filter_map(|m| {
                        if let eutactic_core::KinematicMate::Revolute {
                            part_id,
                            axis_origin,
                            axis_dir,
                            ..
                        } = m
                        {
                            let deg = measure_part_rotation_deg(
                                &result.trajectory.frames,
                                &part_ids,
                                *part_id,
                                axis_origin.to_array(),
                                axis_dir.to_array(),
                            );
                            (deg.abs() >= 1.0).then(|| format!("P{part_id} {deg:+.1}°"))
                        } else {
                            None
                        }
                    })
                    .collect();
                self.force_model_notice = force_model_notice;
                self.last_md_temp_k = Some(mean_t);
                self.machine_playing = false;
                self.machine_part_transforms.clear();
                self.machine_transforms_dirty = true;
                self.trajectory = Some(result.trajectory);
                self.dynamic_bonds_enabled = false;
                self.ref_dynamic_bonds.clear();
                self.frame_dynamic_bonds.clear();
                self.frame_bond_diff = None;
                self.traj_frame = 0;
                self.traj_playing = !lumina_ui::preferences().motion.prefers_reduced();
                self.pending_open_traj_tab = true;
                self.apply_trajectory_frame(0);
                self.last_build_ms = res.elapsed_ms;
                let toast_msg = if rot_summary.is_empty() {
                    format!(
                        "300 K MD [{accel} · {model_label}] ({n_steps} steps, {:.0} ms) · mean {mean_t:.0} K · max jitter {max_jit_pm:.1} pm",
                        res.elapsed_ms
                    )
                } else {
                    format!(
                        "Driven Full-Atom MD [{accel} · {model_label}] ({n_steps} steps, {:.0} ms) · {} · mean {mean_t:.0} K",
                        res.elapsed_ms,
                        rot_summary.join(" → ")
                    )
                };
                self.pending_toast = Some((false, toast_msg));
                self.gpu_dirty = true;
                state_changed = true;
            }
            Ok(WorkerPayload::StiffnessMeasured {
                report,
                force_model_notice,
            }) => {
                let part_name = report.part_name.clone();
                let [kx, ky, kz] = report.translational_stiffness_npm;
                let jit_pm = report.rms_jitter_3d_nm * 1_000.0;
                self.force_model_notice = force_model_notice;
                self.stiffness_report = Some(*report);
                self.last_build_ms = res.elapsed_ms;
                self.pending_toast = Some((
                    false,
                    format!(
                        "6×6 Stiffness [{part_name}] ({:.0} ms) · K_xyz = {kx:.1} / {ky:.1} / {kz:.1} N/m · 300 K jitter {jit_pm:.1} pm",
                        res.elapsed_ms
                    ),
                ));
                state_changed = true;
            }
            Ok(WorkerPayload::Pmf {
                curve,
                force_model_notice,
            }) => {
                self.force_model_notice = force_model_notice;
                if let Some(ref c) = curve {
                    let model_lbl = self.effective_force_model_label();
                    self.pending_toast = Some((
                        false,
                        format!(
                            "PMF [{model_lbl}] ready ({:.0} ms) · barrier {:.2} meV",
                            res.elapsed_ms,
                            c.barrier_ev * 1_000.0
                        ),
                    ));
                }
                self.pmf_curve = curve;
                state_changed = true;
            }
            Ok(WorkerPayload::Dfm(report)) => {
                self.pending_toast = Some((
                    report.blocked_count > 0,
                    format!(
                        "Atomic DFM ({:.0} ms) · {:.1}% reachable ({} blocked)",
                        res.elapsed_ms, report.manufacturability_pct, report.blocked_count
                    ),
                ));
                self.dfm = Some(report);
                self.gpu_dirty = true;
                state_changed = true;
            }
            Ok(WorkerPayload::SweptDrc(report)) => {
                let gap_str = report.worst_clearance_angstrom.map_or_else(
                    || "n/a".to_string(),
                    |g| self.length_unit.format_angstrom(g),
                );
                self.pending_toast = Some((
                    !report.is_clean(),
                    format!(
                        "Motion envelope ({:.0} ms · {} poses): {} · min clearance {gap_str}",
                        res.elapsed_ms,
                        report.sample_count,
                        if report.is_clean() {
                            "Clean".to_string()
                        } else {
                            format!("{} clash(es)", report.error_count)
                        }
                    ),
                ));
                self.swept_drc = Some(*report);
                state_changed = true;
            }
            Ok(WorkerPayload::ReactiveSubboxCarved {
                subbox,
                calibration,
                drc,
            }) => {
                let n_atoms = subbox.assembly.atoms.len();
                let n_caps = subbox.severed_bonds_capped;
                let n_spr = subbox.spring_coupled_count;
                self.assembly = subbox.assembly.clone();
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.pending_pose_eval_at = None;
                self.drc = drc;
                self.dfm = None;
                self.per_atom_strain_ev = vec![0.0; n_atoms];
                self.per_atom_force_mag = vec![0.0; n_atoms];
                self.energy = EnergyBreakdown::default();
                self.trajectory = None;
                self.traj_frame = 0;
                self.traj_playing = false;
                self.ref_dynamic_bonds.clear();
                self.frame_dynamic_bonds.clear();
                self.frame_bond_diff = None;
                self.active_subbox = Some(subbox);
                self.subbox_calibration = Some(*calibration);
                self.reactive_report = None;
                self.view.selected_atom = None;
                self.caliper_atoms.clear();
                self.view.caliper_atoms = [None; 4];
                // Preserve the user's selected part across visual CAD rebuilds whenever it still exists.
                let sel_valid = self
                    .selected_part
                    .is_some_and(|pid| self.assembly.parts.iter().any(|p| p.id == pid));
                if !sel_valid {
                    self.selected_part = self.assembly.parts.first().map(|p| p.id);
                }
                // Keep active_mate_idx within bounds and synced to the 3D mate axis gizmo.
                if self.assembly.mates.is_empty() {
                    self.active_mate_idx = 0;
                } else if self.active_mate_idx >= self.assembly.mates.len() {
                    self.active_mate_idx = self.assembly.mates.len() - 1;
                }
                self.view.active_mate_idx = self.active_mate_idx;
                self.last_build_ms = res.elapsed_ms;
                self.pending_toast = Some((
                    false,
                    format!(
                        "Carved reactive sub-box ({n_atoms} atoms · {n_spr} spring-coupled · {n_caps} H-caps)"
                    ),
                ));
                self.gpu_dirty = true;
                self.pending_refit = true;
                state_changed = true;
            }
            Ok(WorkerPayload::ReactiveSubboxCompleted {
                subbox,
                drc,
                report,
            }) => {
                let n_frames = report.trajectory.frames.len();
                let n_formed = report.bonds_formed_final.len();
                let n_broken = report.bonds_broken_final.len();
                let peak_f = report.peak_tip_force_nn;
                let backend_lbl = report.backend_name.clone();
                self.assembly = subbox.assembly.clone();
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.pending_pose_eval_at = None;
                self.drc = drc;
                self.dfm = None;
                self.per_atom_strain_ev = vec![0.0; self.assembly.atoms.len()];
                self.per_atom_force_mag = vec![0.0; self.assembly.atoms.len()];
                self.active_subbox = Some(subbox);
                self.subbox_calibration = Some(report.calibration.clone());
                self.trajectory = Some(report.trajectory.clone());
                self.reactive_report = Some(*report);
                self.dynamic_bonds_enabled = true;
                self.ref_dynamic_bonds.clear();
                self.traj_frame = n_frames.saturating_sub(1);
                self.traj_playing = false;
                self.apply_trajectory_frame(self.traj_frame);
                self.view.render_style = RenderStyle::BallAndStick;
                self.last_build_ms = res.elapsed_ms;
                self.pending_toast = Some((
                    false,
                    format!(
                        "{backend_lbl} done ({:.1} s · {n_frames} frames) · +{n_formed} formed / -{n_broken} broken · peak {peak_f:.1} nN",
                        res.elapsed_ms * 1e-3
                    ),
                ));
                self.gpu_dirty = true;
                self.pending_refit = true;
                state_changed = true;
            }
            Ok(WorkerPayload::MechanosynthCompleted { report }) => {
                if self.mechanosynth_preview_parent.is_none() {
                    self.mechanosynth_preview_parent = Some(self.assembly.clone());
                }
                let n_frames = report.reactive.trajectory.frames.len();
                let verdict = report.outcome.verdict;
                let peak_f = report.reactive.peak_tip_force_nn;
                let op_name = report.op.display_name();
                let subbox = report.plan.subbox.clone();
                let cal = report.plan.calibration.clone();

                self.assembly = subbox.assembly.clone();
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.pending_pose_eval_at = None;
                self.drc = run_drc(&self.assembly, &DrcConfig::default());
                self.dfm = None;
                self.per_atom_strain_ev = vec![0.0; self.assembly.atoms.len()];
                self.per_atom_force_mag = vec![0.0; self.assembly.atoms.len()];
                self.active_subbox = Some(subbox);
                self.subbox_calibration = Some(cal);
                self.trajectory = Some(report.reactive.trajectory.clone());
                self.dynamic_bonds_enabled = true;
                self.ref_dynamic_bonds.clear();
                self.traj_frame = 0;
                self.traj_playing = n_frames > 1;
                self.apply_trajectory_frame(0);
                self.view.render_style = RenderStyle::BallAndStick;
                self.mechanosynth_report = Some(*report);
                self.last_build_ms = res.elapsed_ms;
                self.pending_toast = Some((
                    !verdict.is_success(),
                    format!(
                        "{op_name}: {} ({:.1} s · peak {peak_f:.1} nN)",
                        verdict.display_name(),
                        res.elapsed_ms * 1e-3
                    ),
                ));
                self.gpu_dirty = true;
                self.pending_refit = true;
                state_changed = true;
            }
            Ok(WorkerPayload::FactoryBuildCompleted {
                plan,
                report,
                cache,
                workstation,
                tooltip_part_id,
                tooltip_apex_z,
            }) => {
                let chuck_top_z = workstation
                    .atoms
                    .iter()
                    .filter(|a| a.part_id == 15)
                    .map(|a| a.pos[2])
                    .fold(f64::NEG_INFINITY, f64::max);
                let seed_min_z = plan
                    .seed_assembly
                    .atoms
                    .iter()
                    .map(|a| a.pos[2])
                    .fold(f64::INFINITY, f64::min);
                let z_offset = if chuck_top_z.is_finite() && seed_min_z.is_finite() {
                    (chuck_top_z - seed_min_z) + 3.2
                } else {
                    8.5
                };
                let part_name = plan.part_name.clone();
                let live_n = report.live_reactive_steps;
                let cached_n = report.cached_motif_steps;
                let hit_pct = report.cache_hit_rate * 100.0;
                let defects = report.defect_count;
                let drc_err = report.final_drc_errors;
                let final_atoms = report.final_atoms;

                self.factory_workpiece = Some(plan.seed_assembly.clone());
                self.factory_workpiece_z_offset = z_offset;
                self.factory_tooltip_part_id = tooltip_part_id;
                self.factory_tooltip_apex_z = tooltip_apex_z;
                self.factory_plan = Some(*plan);
                self.factory_report = Some(*report);
                self.factory_cache = *cache;
                self.factory_workstation_base = Some(*workstation);
                self.factory_step_idx = 0;
                self.factory_anim_phase = 0.0;
                self.factory_step_committed = false;
                self.factory_prev_pose = StewartPose::default();
                self.factory_prev_carousel_rad = 0.0;
                self.factory_highlight_sids.clear();
                self.factory_wp_patch_dirty = false;
                self.factory_playing = false;
                self.machine_playing = false;
                self.clear_machine_sim();
                self.machine_fluid_sites.clear();
                self.traj_playing = false;
                self.trajectory = None;
                self.last_build_ms = res.elapsed_ms;
                self.build_error = None;
                self.mount_factory_scene(true);
                self.pending_toast = Some((
                    defects > 0 || drc_err > 0,
                    format!(
                        "Factory verified '{part_name}' ({final_atoms} atoms · {live_n} Live / {cached_n} Cached [{hit_pct:.1}%] · {defects} defects · {drc_err} DRC)"
                    ),
                ));
                state_changed = true;
            }
            Ok(WorkerPayload::StericCalibrated {
                filename,
                json,
                model_label,
                stiffness_npm,
                r_squared,
            }) => {
                let toast_slot = Rc::clone(&self.async_pending_toast);
                crate::platform_io::save_json_file(&filename, json, move |res| match res {
                    Ok(Some(dest)) => {
                        *toast_slot.borrow_mut() = Some((
                            false,
                            format!(
                                "Exported steric PDK [{model_label}] ({stiffness_npm:.1} N/m, R² = {r_squared:.3}) to {dest}"
                            ),
                        ));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        *toast_slot.borrow_mut() = Some((true, err));
                    }
                });
                state_changed = true;
            }
            Ok(WorkerPayload::JointPmfMeasured {
                joint_idx,
                barrier_mev,
                model_label,
                force_model_notice,
            }) => {
                self.force_model_notice = force_model_notice;
                self.reclaim_machine_sim();
                let joint_name = if let Some(ref mut sim) = self.machine_sim {
                    sim.set_joint_pmf_amplitude(joint_idx, barrier_mev);
                    self.machine_telemetry = Some(sim.telemetry());
                    let jn = sim
                        .spec
                        .joints
                        .get(joint_idx)
                        .map(|j| j.name().to_string())
                        .unwrap_or_else(|| format!("Joint {}", joint_idx + 1));
                    self.refresh_machine_ui_snapshot();
                    jn
                } else {
                    format!("Joint {}", joint_idx + 1)
                };
                self.pending_toast = Some((
                    false,
                    format!(
                        "Measured PMF barrier for '{joint_name}': {barrier_mev:.2} meV [{model_label}]"
                    ),
                ));
                state_changed = true;
            }
            Ok(WorkerPayload::ComplianceCalibrated {
                spec,
                summaries,
                geometry_rev,
                force_model_key,
            }) => {
                let msg = if let Some(first) = summaries.first() {
                    format!(
                        "Calibrated {} flexure(s): '{}' k₂ = {:.1} N/m [{}]",
                        summaries.len(),
                        first.joint_name,
                        first.stiffness_si,
                        first.calibration_source.badge_label()
                    )
                } else {
                    "No CompliantFlexure joints found to calibrate.".to_string()
                };
                self.machine_compliance_cache = Some((geometry_rev, force_model_key, summaries));
                if geometry_rev == self.geometry_rev {
                    let custom_delta = (self.force_model == ForceModelKind::CustomDelta)
                        .then_some(self.custom_delta.as_deref())
                        .flatten();
                    if let Ok(sim) = eutactic_phys::MultibodySimulation::new_with_options(
                        &self.assembly,
                        *spec,
                        eutactic_phys::AtomicContactPotentialKind::AutoDelta,
                        custom_delta,
                        self.polar_charge_mode,
                        None,
                    ) {
                        self.clear_machine_sim();
                        self.machine_mesh_audits = sim.audit_gear_meshes(&self.assembly);
                        self.machine_part_transforms = sim.compute_part_transforms_f32();
                        self.machine_telemetry = Some(sim.telemetry());
                        self.machine_ui_snapshot =
                            Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                        self.machine_sim = Some(sim);
                        self.machine_transforms_dirty = true;
                    }
                }
                self.pending_toast = Some((false, msg));
                state_changed = true;
            }
            Ok(WorkerPayload::ModalModesBuilt {
                bases,
                geometry_rev,
                force_model_key,
            }) => {
                let n_parts = bases.len();
                let min_ghz = bases
                    .iter()
                    .flat_map(|b| b.modes.iter().map(|m| m.freq_ghz))
                    .fold(f64::INFINITY, f64::min);
                self.machine_modal_cache = Some((geometry_rev, force_model_key, bases));
                if geometry_rev == self.geometry_rev && self.machine_modal_elastic {
                    self.init_machine_sim();
                }
                self.pending_toast = Some((
                    false,
                    if n_parts > 0 && min_ghz.is_finite() {
                        format!(
                            "Modal elasticity active on {n_parts} part(s) (lowest bending mode {min_ghz:.0} GHz)."
                        )
                    } else {
                        "No deformable non-frozen parts available for modal elasticity.".to_string()
                    },
                ));
                state_changed = true;
            }
            Ok(WorkerPayload::PoseEvaluated {
                drc,
                strain_ev,
                force_mag,
                energy,
                force_model_notice,
            }) => {
                if let Some(drc) = drc {
                    self.drc = drc;
                }
                if !strain_ev.is_empty() {
                    self.per_atom_strain_ev = strain_ev;
                }
                if !force_mag.is_empty() {
                    self.per_atom_force_mag = force_mag;
                }
                self.energy = energy;
                self.force_model_notice = force_model_notice;
                let lens_needs_colors = matches!(
                    self.view.lens,
                    ViewportLens::ClearanceMap
                        | ViewportLens::AtomicDrc
                        | ViewportLens::StrainEnergy
                        | ViewportLens::ResidualForce
                ) || self.view.overlay_bearing_clearance;
                if lens_needs_colors {
                    self.gpu_dirty = true;
                }
                state_changed = true;
            }
            Ok(WorkerPayload::EngineeringPackageExported {
                out_dir,
                files_written,
                passed_all_gates,
            }) => {
                let gate = if passed_all_gates {
                    "PASS"
                } else {
                    "REVIEW NEEDED"
                };
                self.playbook_verified = true;
                self.pending_toast = Some((
                    false,
                    format!(
                        "Exported Engineering Review Package ({files_written} files · {gate}) to {}",
                        out_dir.display()
                    ),
                ));
                state_changed = true;
            }
            Ok(WorkerPayload::DesignSweepCompleted(report)) => {
                let clean_cnt = report.clean_count();
                let best_txt = report.best_point().map_or_else(String::new, |p| {
                    let kv = report
                        .axes
                        .iter()
                        .zip(p.coords.iter())
                        .map(|(ax, &v)| format!("{} = {:.2}", ax.label, v))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!(" · optimal {kv}")
                });
                let sur_txt = report.surrogate.as_ref().map_or_else(String::new, |s| {
                    format!(" · GP fit {:.1} ms", s.fit_time_ms)
                });
                self.pending_toast = Some((
                    false,
                    format!(
                        "Design Sweep finished ({clean_cnt}/{} DRC-clean{best_txt}{sur_txt})",
                        report.points.len()
                    ),
                ));
                self.design_sweep = Some(*report);
                self.playbook_optimized = true;
                state_changed = true;
            }
            Err(err) => {
                if !matches!(err, eutactic_core::MaterializeError::Cancelled) {
                    let msg = err.to_string();
                    self.build_error = Some(msg.clone());
                    self.pending_toast = Some((true, msg));
                    state_changed = true;
                }
            }
        }
        state_changed
    }

    /// Polls the background worker and renders one impostor frame if the renderer is initialized.
    pub fn tick_and_render(&mut self) -> (Option<wgpu::CommandBuffer>, bool) {
        let mut state_changed = false;
        if let Some(res) = self.worker.poll() {
            state_changed |= self.apply_worker_result(res);
        }

        let now = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        if self.recipe_live_watch
            && let Some(ref path) = self.active_recipe_path.clone()
            && (now - self.last_watch_poll).as_millis() >= 250
        {
            self.last_watch_poll = now;
            if let Ok(text) = std::fs::read_to_string(path) {
                let fp = recipe_fingerprint(&text);
                if self.last_recipe_fingerprint != Some(fp) {
                    self.last_recipe_fingerprint = Some(fp);
                    match AssemblyRecipe::parse_str(&text, Some(RecipeFormat::from_path(path))) {
                        Ok(recipe) => {
                            let name = recipe.name.clone();
                            self.active_recipe = Some(recipe);
                            self.recipe_error = None;
                            self.request_rebuild(false);
                            self.pending_toast =
                                Some((false, format!("Reloaded recipe '{name}'.")));
                            state_changed = true;
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            self.recipe_error = Some(msg.clone());
                            self.pending_toast = Some((true, msg));
                            state_changed = true;
                        }
                    }
                }
            }
        }
        if self.machine_playing {
            if !self.has_machine_sim() {
                self.init_machine_sim();
            }
            let max_steps = self.machine_substeps_per_frame.clamp(1, 200);
            // On native desktop, check out `MultibodySimulation` onto the dedicated background
            // worker thread so `on_pre_render` only performs a `< 2 µs` latest-snapshot swap.
            if let Some(sim) = self.machine_sim.take() {
                self.machine_ui_snapshot =
                    Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                match self.sim_worker.start(sim, max_steps) {
                    Ok(()) => {}
                    Err(sim_back) => {
                        self.machine_sim = Some(*sim_back);
                    }
                }
            }
            if self.sim_worker.is_active() {
                self.sim_worker.set_substeps_per_frame(max_steps);
                if let Some(snap) = self.sim_worker.take_latest() {
                    self.machine_part_transforms = snap.part_transforms;
                    self.machine_fluid_sites = snap.fluid_sites;
                    self.machine_telemetry = Some(snap.telemetry);
                    self.machine_step_ms_ema = snap.perf.step_ms_ema;
                    self.machine_steps_per_sec = snap.perf.steps_per_sec;
                    self.machine_transforms_dirty = true;
                    if let Some(err) = snap.error {
                        self.machine_playing = false;
                        self.reclaim_machine_sim();
                        self.pending_toast = Some((true, err));
                        state_changed = true;
                    }
                }
            } else if let Some(ref mut sim) = self.machine_sim {
                // `wasm32` / synchronous fallback: budget-adaptive chunks within a 6.0 ms budget.
                let frame_start = Instant::now();
                let budget_ms = 6.0_f64;
                let mut done = 0usize;
                let mut step_err = None;
                while done < max_steps {
                    let elapsed_ms = frame_start.elapsed().as_secs_f64() * 1_000.0;
                    let remaining_ms = budget_ms - elapsed_ms;
                    if done > 0 && remaining_ms <= 0.0 {
                        break;
                    }
                    let take = if self.machine_step_ms_ema <= 0.0 {
                        1
                    } else {
                        let fit =
                            (remaining_ms / self.machine_step_ms_ema).floor().max(1.0) as usize;
                        fit.min(3).min(max_steps - done)
                    };
                    let chunk_start = Instant::now();
                    if let Err(err) = sim.step_n(take) {
                        step_err = Some(err);
                        break;
                    }
                    let per_step_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0 / (take as f64);
                    self.machine_step_ms_ema = if self.machine_step_ms_ema <= 0.0 {
                        per_step_ms
                    } else {
                        self.machine_step_ms_ema * 0.75 + per_step_ms * 0.25
                    };
                    done += take;
                    if frame_start.elapsed().as_secs_f64() * 1_000.0 >= budget_ms {
                        break;
                    }
                }
                if done > 0 && self.machine_step_ms_ema > 0.0 {
                    let inst_sps = (done as f64) * 60.0;
                    self.machine_steps_per_sec = if self.machine_steps_per_sec <= 0.0 {
                        inst_sps
                    } else {
                        self.machine_steps_per_sec * 0.75 + inst_sps * 0.25
                    };
                }
                if let Some(err) = step_err {
                    self.machine_playing = false;
                    self.pending_toast = Some((true, err.to_string()));
                    state_changed = true;
                } else {
                    self.machine_part_transforms = sim.compute_part_transforms_f32();
                    self.machine_fluid_sites = sim.fluid_site_spheres();
                    self.machine_telemetry = Some(sim.telemetry());
                    self.machine_transforms_dirty = true;
                }
            }
        } else if self.sim_worker.is_active() {
            self.reclaim_machine_sim();
        }
        if self.traj_playing
            && let Some(ref traj) = self.trajectory
            && traj.frames.len() > 1
            && (now - self.last_traj_tick).as_millis() >= 110
        {
            self.last_traj_tick = now;
            let next_frame = (self.traj_frame + 1) % traj.frames.len();
            self.apply_trajectory_frame(next_frame);
            state_changed = true;
        }
        if self.preferences.mate_gizmo_mode == MateGizmoMode::WhileScrubbing
            && let Some(until) = self.mate_gizmo_until
            && now >= until
        {
            self.mate_gizmo_until = None;
            if self.view.show_mate_gizmo {
                self.view.show_mate_gizmo = false;
                self.gpu_dirty = true;
            }
        }
        if let Some(due) = self.pending_pose_eval_at
            && now >= due
            && !self.worker.is_busy()
        {
            self.pending_pose_eval_at = None;
            let delta = self.selected_delta();
            self.worker.submit_pose_eval(self.assembly.clone(), delta);
        }
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 1e-4 && dt < 0.20 {
            let inst_fps = 1.0 / dt;
            self.fps = self.fps * 0.88 + inst_fps * 0.12;
        }
        if self.factory_playing {
            let dt_s = f64::from(dt.clamp(0.001, 0.05));
            self.tick_factory_animation(dt_s);
        }
        if self.camera_rail_preview_playing {
            if !self.camera_rail.is_ready() {
                self.camera_rail_preview_playing = false;
            } else {
                let segs = if self.camera_rail.closed_loop {
                    self.camera_rail.keyframes.len()
                } else {
                    self.camera_rail.keyframes.len().saturating_sub(1)
                }
                .max(1) as f32;
                let dur_s = (segs * 1.4).clamp(2.5, 16.0);
                let next_u = self.camera_rail_preview_u + dt.clamp(0.001, 0.05) / dur_s;
                if next_u >= 1.0 {
                    if self.camera_rail.closed_loop {
                        self.camera_rail_preview_u = next_u.rem_euclid(1.0);
                    } else {
                        self.camera_rail_preview_u = 1.0;
                        self.camera_rail_preview_playing = false;
                        state_changed = true;
                    }
                } else {
                    self.camera_rail_preview_u = next_u;
                }
                if let Some(ref mut r) = self.renderer {
                    r.camera = crate::camera_rail::evaluate_camera_rail(
                        &self.camera_rail,
                        r.camera,
                        self.camera_rail_preview_u,
                    );
                    r.force_dirty();
                }
            }
        }

        let drive_overlays = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_joint_drive_overlays()
        } else {
            Vec::new()
        };
        let place_cone_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_place_approach_overlay()
        } else {
            None
        };
        let transform_gizmo_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_transform_gizmo_overlay()
        } else {
            None
        };
        let closest_pair_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_closest_pair_overlay()
        } else {
            None
        };
        let ghost_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_freehand_ghost_overlay()
        } else {
            None
        };
        let shape_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_shape_fill_overlay()
        } else {
            None
        };
        if self.gpu_dirty
            && !self.factory_scene_mounted
            && self.view.lens == ViewportLens::SurfaceCharge
        {
            self.ensure_partial_charges();
        }
        let cmd = if let Some(r) = self.renderer.as_mut() {
            if self.gpu_dirty {
                if self.factory_scene_mounted
                    && let (Some(ws), Some(wp)) = (
                        self.factory_workstation_base.as_ref(),
                        self.factory_workpiece.as_ref(),
                    )
                {
                    let wp_part_id = u16::try_from(ws.parts.len()).unwrap_or(17);
                    r.upload_factory_base(
                        ws,
                        wp,
                        wp_part_id,
                        self.factory_workpiece_z_offset,
                        &self.factory_highlight_sids,
                        self.view,
                        self.pending_refit,
                    );
                    self.factory_wp_patch_dirty = false;
                } else {
                    let dyn_bonds_slice =
                        if self.dynamic_bonds_enabled && !self.frame_dynamic_bonds.is_empty() {
                            Some(self.frame_dynamic_bonds.as_slice())
                        } else {
                            None
                        };
                    let formed_slice = self.frame_bond_diff.as_ref().map(|d| d.formed.as_slice());
                    let broken_slice = self.frame_bond_diff.as_ref().map(|d| d.broken.as_slice());
                    let roles_slice = self.active_subbox.as_ref().and_then(|sb| {
                        (sb.roles.len() == self.assembly.atoms.len()).then_some(sb.roles.as_slice())
                    });
                    let drift_slice = self
                        .roundtrip_report
                        .as_ref()
                        .map_or(&[][..], |rep| rep.per_atom_disp_a.as_slice());
                    let charge_slice =
                        if self.cached_partial_charges.len() == self.assembly.atoms.len() {
                            self.cached_partial_charges.as_slice()
                        } else {
                            &[]
                        };
                    r.upload_assembly(
                        &self.assembly,
                        SceneDiagnostics {
                            drc: &self.drc,
                            dfm: self.dfm.as_ref(),
                            subbox_roles: roles_slice,
                            dynamic_bonds: dyn_bonds_slice,
                            formed_bonds: formed_slice,
                            broken_bonds: broken_slice,
                            joint_drives: &drive_overlays,
                            approach_cone: place_cone_overlay,
                            transform_gizmo: transform_gizmo_overlay,
                            chemistry_zone: self.chem_zone_preview,
                            closest_pair: closest_pair_overlay,
                            freehand_ghost: ghost_overlay.as_ref(),
                            shape_fill: shape_overlay.as_ref(),
                            per_atom_strain: &self.per_atom_strain_ev,
                            per_atom_force: &self.per_atom_force_mag,
                            per_atom_drift_a: drift_slice,
                            per_atom_charge_e: charge_slice,
                            selected_atoms: &self.batch_selected_atoms,
                            geometry_rev: self.geometry_rev,
                            reuse_cached_ao: self.trajectory.is_some() || self.factory_playing,
                        },
                        self.view,
                        self.pending_refit,
                    );
                    if self.pending_refit {
                        if let Some(cam_hint) = self
                            .active_recipe
                            .as_ref()
                            .and_then(|rec| rec.camera.as_ref())
                        {
                            apply_recipe_camera_hint(&mut r.camera, cam_hint);
                        } else if self.active_recipe.is_none()
                            && matches!(self.params, PresetParams::OrthogonalGears(_))
                        {
                            r.camera.yaw = (-68.0_f32).to_radians();
                            r.camera.pitch = (13.0_f32).to_radians();
                            r.camera.distance *= 1.18;
                        }
                    }
                }
                if self.pending_refit {
                    state_changed = true;
                    self.zoom_gesture_anchor = None;
                }
                self.gpu_dirty = false;
                self.pending_refit = false;
                if !self.machine_part_transforms.is_empty() {
                    self.machine_transforms_dirty = true;
                }
            } else if self.factory_wp_patch_dirty
                && self.factory_scene_mounted
                && let (Some(ws), Some(wp)) = (
                    self.factory_workstation_base.as_ref(),
                    self.factory_workpiece.as_ref(),
                )
            {
                let wp_part_id = u16::try_from(ws.parts.len()).unwrap_or(17);
                if !r.patch_factory_workpiece(
                    wp,
                    wp_part_id,
                    self.factory_workpiece_z_offset,
                    &self.factory_highlight_sids,
                    self.view,
                ) {
                    r.upload_factory_base(
                        ws,
                        wp,
                        wp_part_id,
                        self.factory_workpiece_z_offset,
                        &self.factory_highlight_sids,
                        self.view,
                        false,
                    );
                }
                self.factory_wp_patch_dirty = false;
            }
            if self.machine_transforms_dirty && !self.machine_part_transforms.is_empty() {
                r.update_part_transforms(&self.machine_part_transforms);
                r.patch_fluid_sites(&self.machine_fluid_sites, self.view);
                self.machine_transforms_dirty = false;
            }
            let animating = self.machine_playing || self.traj_playing || self.factory_playing;
            r.render_if_dirty_with_activity(self.view, animating)
        } else {
            None
        };

        if cmd.is_some() || self.has_live_hud_activity() {
            self.last_active_frame = now;
        }

        (cmd, state_changed)
    }
}

//! M12 Additive Nanofactory preflight, workstation mounting, CAM playback, and hero viewport camera helpers.

use eutactic_cad::{CameraBookmark, FactoryTarget, PresetParams, StewartWorkstationParams};
use eutactic_core::{
    Assembly, CamStepOp, DfmBuildMode, DfmConfig, DrcConfig, PartMeta, TooltipKind, apply_cam_step,
    auto_align_assembly_to_build_plate, preflight_cam_target, run_atomic_dfm, run_drc,
};
use eutactic_phys::{StewartPose, solve_stewart_mechanics};
use glam::{DQuat, DVec3, Mat4, Quat, Vec3};
use web_time::Instant;

use crate::renderer::ViewportLens;

use super::WorkbenchState;

impl WorkbenchState {
    /// Returns the user's underlying design assembly (even when the 17-part Factory workstation
    /// scene is mounted in the 3D viewport).
    #[must_use]
    pub fn design_assembly_for_factory(&self) -> &Assembly {
        self.factory_saved_design_assembly
            .as_ref()
            .unwrap_or(&self.assembly)
    }

    /// Computes and caches the Atomic CAM manufacturability preflight report on the active design assembly.
    pub fn refresh_factory_preflight(&mut self) {
        let rep = preflight_cam_target(self.design_assembly_for_factory());
        self.factory_preflight = Some(rep);
    }

    /// Unmounts the 17-part Factory workstation scene and cleanly restores the user's stashed
    /// design assembly without losing any edits, imports, or recipes.
    pub fn unmount_factory_scene_restore_design(&mut self) {
        self.factory_playing = false;
        if !self.factory_scene_mounted {
            return;
        }
        self.factory_scene_mounted = false;
        if let Some(saved) = self.factory_saved_design_assembly.take() {
            self.assembly = saved;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
            self.recompute_active_forces();
            self.machine_part_transforms.clear();
            self.machine_transforms_dirty = false;
            self.gpu_dirty = true;
            self.pending_refit = true;
        }
    }

    /// Captures the current 3D orbit camera pose as the active recipe's default `[camera]` hero view.
    ///
    /// Automatically forks the current preset into an editable recipe if none is active yet.
    pub fn capture_hero_camera_to_recipe(&mut self) -> Result<(String, String), String> {
        let Some(cam) = self.renderer.as_ref().map(|r| r.camera) else {
            return Err("3D viewport camera is not initialized yet.".to_string());
        };
        let round1 = |v: f32| (v * 10.0).round() * 0.1;
        let yaw_deg = round1(cam.yaw.to_degrees());
        let pitch_deg = round1(cam.pitch.to_degrees().clamp(-87.0, 87.0));
        let distance = round1(cam.distance.clamp(5.0, 2_000.0));
        let target = [
            round1(cam.target.x),
            round1(cam.target.y),
            round1(cam.target.z),
        ];
        if self.should_edit_assembly_directly() {
            let bm = CameraBookmark {
                name: "Hero View".to_string(),
                target,
                yaw: cam.yaw,
                pitch: cam.pitch.clamp(-1.52, 1.52),
                distance,
            };
            if let Some(existing) = self
                .camera_bookmarks
                .iter_mut()
                .find(|b| b.name == "Hero View")
            {
                *existing = bm;
            } else {
                self.camera_bookmarks.push(bm);
            }
            return Ok((
                format!(
                    "Saved 'Hero View' camera bookmark (yaw {yaw_deg:.1}°, pitch {pitch_deg:.1}°)"
                ),
                String::new(),
            ));
        }
        let rec = self.require_editable_recipe_mut("Save recipe hero camera")?;
        rec.camera = Some(eutactic_cad::RecipeCamera {
            yaw_deg: Some(yaw_deg),
            pitch_deg: Some(pitch_deg),
            distance: Some(distance),
            target: Some(target),
        });
        let toml = rec
            .to_toml_string()
            .map_err(|e| format!("Failed to serialize recipe: {e}"))?;
        Ok((
            format!("Saved recipe [camera] hero view (yaw {yaw_deg:.1}°, pitch {pitch_deg:.1}°)"),
            toml,
        ))
    }

    /// Current visible vertical viewport span at the camera focal plane in Ångströms.
    #[must_use]
    pub fn current_view_span_angstrom(&self) -> Option<f32> {
        self.renderer
            .as_ref()
            .map(|r| r.camera.visible_vertical_span())
            .or(self.headless_view_span_a)
    }

    /// Invalidates the cached cursor-zoom 3D gesture anchor (called on orbit, pan, fit, or focus).
    pub fn clear_zoom_anchor(&mut self) {
        self.zoom_gesture_anchor = None;
    }

    /// Cursor-anchored 3D zoom for scroll wheel and trackpad pinch gestures.
    ///
    /// Anchors to the hovered 3D atom position at gesture start (cached across consecutive frames
    /// within `250 ms` and `1.5%` viewport UV so continuous trackpad gestures pay zero per-frame
    /// picking cost), falling back cleanly in O(1) to the camera-facing focal plane through
    /// `camera.target`.
    pub fn zoom_viewport_at_cursor(&mut self, factor: f32) {
        const MAX_PICK_ATOMS_FOR_ZOOM_ANCHOR: usize = 50_000;
        const GESTURE_CACHE_MS: u64 = 250;
        const GESTURE_UV_TOL: f32 = 0.015;

        let hover_uv = self.last_hover_uv;
        let view_settings = self.view;
        let now = Instant::now();

        let Some([u, v]) = hover_uv else {
            if let Some(r) = self.renderer.as_mut() {
                r.camera.zoom_by_factor(factor);
            }
            return;
        };

        let cached_anchor = self
            .zoom_gesture_anchor
            .filter(|(ts, [au, av], _)| {
                now.saturating_duration_since(*ts)
                    <= std::time::Duration::from_millis(GESTURE_CACHE_MS)
                    && (u - *au).hypot(v - *av) <= GESTURE_UV_TOL
            })
            .map(|(_, _, anchor)| anchor);

        let resolved_anchor = if let Some(anchor) = cached_anchor {
            Some(anchor)
        } else if let Some(r) = self.renderer.as_ref() {
            let atom_anchor = if r.cached_atom_count() <= MAX_PICK_ATOMS_FOR_ZOOM_ANCHOR {
                r.pick_atom_at_uv(u, v, view_settings)
                    .and_then(|idx| self.assembly.posed_atom_position(idx))
                    .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32))
            } else {
                None
            };
            atom_anchor.or_else(|| r.camera.zoom_anchor_at_uv(u, v, r.viewport_aspect()))
        } else {
            None
        };

        if let Some(r) = self.renderer.as_mut() {
            if let Some(anchor) = resolved_anchor {
                r.camera.zoom_toward(anchor, factor);
                self.zoom_gesture_anchor = Some((now, [u, v], anchor));
            } else {
                r.camera.zoom_by_factor(factor);
            }
        }
    }

    /// Re-centers the camera on the double-clicked 3D atom (or view-plane point) and dives in.
    pub fn focus_double_click_at_uv(&mut self, u: f32, v: f32, picked: Option<usize>) -> bool {
        self.zoom_gesture_anchor = None;
        let atom_pos = picked
            .and_then(|idx| self.assembly.posed_atom_position(idx))
            .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32));
        let Some(r) = self.renderer.as_mut() else {
            return false;
        };
        let target_pt = atom_pos.or_else(|| r.camera.zoom_anchor_at_uv(u, v, r.viewport_aspect()));
        let Some(pt) = target_pt else {
            return false;
        };
        r.camera.target = pt;
        r.camera.distance = r.camera.clamp_distance(r.camera.distance * 0.45);
        true
    }

    /// Fits the 3D viewport camera to the active assembly bounds (honoring any authored recipe `[camera]` hint).
    pub fn fit_camera_with_recipe_hint(&mut self) {
        self.zoom_gesture_anchor = None;
        if let Some(bb) = self.assembly.posed_bounds()
            && let Some(r) = self.renderer.as_mut()
        {
            r.camera.fit_bounds(bb);
            if !self.factory_scene_mounted {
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
    }

    /// Auto-aligns the active design assembly to cubic-diamond `(001)` `+Z` and seats `min_z = 0.0`
    /// on the build plate, recording an undo snapshot and refreshing preflight.
    pub fn auto_align_active_for_factory(&mut self) -> bool {
        if self.factory_scene_mounted {
            self.unmount_factory_scene_restore_design();
        }
        let snapshot = self.assembly.clone();
        let changed = auto_align_assembly_to_build_plate(&mut self.assembly);
        if changed {
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            if self.undo_stack.len() >= 20 {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(snapshot);
            self.redo_stack.clear();
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
            self.dfm = None;
            self.recompute_active_forces();
            self.gpu_dirty = true;
            self.pending_refit = true;
        }
        self.refresh_factory_preflight();
        changed
    }

    /// Highlights any unreachable / overhanging surface atoms from the latest CAM preflight directly
    /// in the 3D viewport using the Atomic DFM lens (`LayerByLayerZ`).
    pub fn highlight_unreachable_factory_atoms(&mut self) -> usize {
        if self.factory_scene_mounted {
            self.unmount_factory_scene_restore_design();
        }
        if self.factory_preflight.is_none() {
            self.refresh_factory_preflight();
        }
        let unreachable = self
            .factory_preflight
            .as_ref()
            .map(|p| p.unreachable_atom_indices.clone())
            .unwrap_or_default();
        self.dfm_config = DfmConfig {
            tooltip: TooltipKind::Dcb6Ge,
            mode: DfmBuildMode::LayerByLayerZ,
            approach_rays: 18,
            ..DfmConfig::default()
        };
        if self.assembly.atoms.len() <= 8_000 {
            self.dfm = Some(run_atomic_dfm(&self.assembly, &self.dfm_config));
        }
        self.view.lens = ViewportLens::AtomicDfm;
        self.batch_selected_atoms = unreachable.clone();
        if let Some(&first) = unreachable.first() {
            self.select_atom_for_caliper(Some(first), false);
            if let Some(pos) = self.assembly.posed_positions().get(first).copied()
                && let Some(r) = self.renderer.as_mut()
            {
                r.camera.focus_point([pos.x, pos.y, pos.z], 18.0);
            }
        }
        self.gpu_dirty = true;
        unreachable.len()
    }

    /// Loads the live-grown diamondoid workpiece directly back into `Design` mode as the active
    /// assembly with full Atomic DRC, strain evaluation, and Undo history.
    pub fn open_grown_part_in_design(&mut self) -> Result<String, String> {
        let grown = self
            .factory_report
            .as_ref()
            .and_then(|r| r.grown_assembly.clone())
            .or_else(|| self.factory_workpiece.clone())
            .ok_or_else(|| {
                "No grown workpiece is ready yet. Run Compile & Verify first.".to_string()
            })?;

        let prev_design = self
            .factory_saved_design_assembly
            .take()
            .unwrap_or_else(|| self.assembly.clone());
        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(prev_design);
        self.redo_stack.clear();

        let part_name = grown.name.clone();
        let n_atoms = grown.atoms.len();
        self.assembly = grown;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.factory_playing = false;
        self.factory_scene_mounted = false;
        self.factory_saved_design_assembly = None;
        self.machine_playing = false;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_part_transforms.clear();
        self.machine_fluid_sites.clear();
        self.machine_transforms_dirty = false;
        self.drc = run_drc(&self.assembly, &DrcConfig::default());
        self.swept_drc = None;
        self.dfm = None;
        self.recompute_active_forces();
        self.refresh_factory_preflight();
        self.selected_part = self.assembly.parts.first().map(|p| p.id);
        self.view.lens = ViewportLens::AtomicDrc;
        self.gpu_dirty = true;
        self.pending_refit = true;
        Ok(format!(
            "Opened grown '{part_name}' ({n_atoms} atoms · {} DRC errors) in Design.",
            self.drc.error_count
        ))
    }

    /// Submits a background M12 Atomic CAM compile + live LAMMPS/MLIP motif verification job for
    /// either the user's active design assembly or a built-in showcase target.
    pub fn request_factory_build(&mut self) {
        self.build_error = None;
        self.factory_playing = false;
        self.machine_playing = false;
        let active_target = match self.factory_target {
            FactoryTarget::ActiveAssembly => Some(self.design_assembly_for_factory().clone()),
            FactoryTarget::Preset { .. } => None,
        };
        let preset_kind = self
            .factory_target
            .preset_kind()
            .unwrap_or(self.factory_target_kind);
        self.worker.submit_factory_build(
            active_target,
            preset_kind,
            self.factory_stiffness_scale(),
            self.mechanosynth_backend,
            self.mlip_endpoint_url.clone(),
            self.preferences.chemical_yield_mode,
            self.factory_cache.clone(),
        );
    }

    /// Measures the real atomistic PMF corrugation barrier (`meV`) for `joint_idx` by sweeping its
    /// corresponding `KinematicMate` on the background worker and writing the barrier straight into `machine_sim`.
    pub fn request_measure_joint_pmf(&mut self, joint_idx: usize) -> Result<(), String> {
        let Some((spec, _)) = self.machine_spec_and_drive_scale() else {
            return Err("No active multibody simulation to calibrate.".to_string());
        };
        let part_id = spec
            .joints
            .get(joint_idx)
            .and_then(|j| j.part_id())
            .ok_or_else(|| "Selected joint does not map to a primary movable part.".to_string())?;
        let mate_idx = self
            .assembly
            .mates
            .iter()
            .position(|m| m.part_id() == part_id && m.scalar_range().is_some())
            .ok_or_else(|| {
                format!(
                    "Part {part_id} has no movable kinematic mate in the active assembly to sweep."
                )
            })?;
        let delta = self.selected_delta();
        self.worker
            .submit_joint_pmf_measure(self.assembly.clone(), joint_idx, mate_idx, 19, delta);
        Ok(())
    }

    /// Exports the live `MachineSpec` from `Simulate` back into a clean `[machine]` TOML section.
    /// Returns `(toml_text, updated_active_recipe)`.
    pub fn sync_machine_to_recipe(&mut self) -> Result<(String, bool), String> {
        let Some((spec, _)) = self.machine_spec_and_drive_scale() else {
            return Err("No active machine simulation to sync.".to_string());
        };
        let rm = eutactic_cad::recipe_machine_from_spec(self.active_recipe.as_ref(), spec);
        if let Some(ref mut rec) = self.active_recipe {
            rec.machine = Some(rm);
            let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
            Ok((toml, true))
        } else {
            let snippet =
                eutactic_cad::recipe_machine_to_toml_snippet(&rm).map_err(|e| e.to_string())?;
            Ok((snippet, false))
        }
    }

    /// Resets M12 factory playback to the starting passivated seed crystal (`step 0`).
    pub fn reset_factory_to_seed(&mut self) {
        self.factory_playing = false;
        self.factory_step_idx = 0;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_prev_pose = StewartPose::default();
        self.factory_prev_carousel_rad = 0.0;
        self.factory_highlight_sids.clear();
        if let Some(ref plan) = self.factory_plan {
            self.factory_workpiece = Some(plan.seed_assembly.clone());
        }
        self.mount_factory_scene(false);
    }

    /// Focuses the 3D orbit camera cleanly through the wide open front bay between hexapod struts 0 & 1
    /// (`yaw = 0.0`) onto the downward Ge/S/C₂ tooltip apex and growing diamondoid crystal top.
    pub fn focus_factory_tip(&mut self) {
        let wp_top_z = self
            .factory_workpiece
            .as_ref()
            .map(|wp| {
                wp.atoms
                    .iter()
                    .map(|a| a.pos[2] + self.factory_workpiece_z_offset)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .filter(|z| z.is_finite())
            .unwrap_or(18.0);
        if let Some(ref mut r) = self.renderer {
            r.camera.focus_point([0.0, 0.0, wp_top_z + 6.5], 70.0);
            r.camera.yaw = 0.0;
            r.camera.pitch = 0.22;
        }
    }

    /// Refreshes Atomic DRC on the growing workpiece (called on pause, manual step, or completion).
    pub fn refresh_factory_drc(&mut self) {
        if let Some(ref wp) = self.factory_workpiece {
            self.drc = run_drc(wp, &DrcConfig::default());
        }
    }

    /// Advances smooth 60–120 fps quintic minimum-jerk 3-phase tooltip slewing (`1×` / `10×` / `50×`).
    /// Updates ONLY the `< 1 KB` GPU `Mat4` transforms each frame and patches the tiny workpiece tail
    /// (`< 0.1 ms`) right at tip contact so live playback stays locked at `60–120 fps`.
    pub fn tick_factory_animation(&mut self, dt_s: f64) {
        let Some(total_steps) = self.factory_plan.as_ref().map(|p| p.steps.len()) else {
            self.factory_playing = false;
            return;
        };
        if self.factory_step_idx >= total_steps {
            self.factory_playing = false;
            self.refresh_factory_drc();
            return;
        }

        // 50× Layer Lapse mode: smoothly glide the downward tooltip along the crystal growth front
        // (~60 CAM steps/sec) without violent per-step carousel detours.
        if self.factory_speed_idx >= 2 {
            let steps_per_sec = 65.0;
            self.factory_anim_phase += dt_s * steps_per_sec;
            let whole = self.factory_anim_phase.floor() as usize;
            if whole > 0 {
                self.factory_anim_phase -= whole as f64;
                let target_idx = (self.factory_step_idx + whole).min(total_steps);
                let mut last_reaction_step = None;
                let mut latest_sids: Vec<u32> = Vec::new();
                if let (Some(plan), Some(wp)) =
                    (self.factory_plan.as_ref(), self.factory_workpiece.as_mut())
                {
                    let records = self
                        .factory_report
                        .as_ref()
                        .map(|r| r.step_records.as_slice());
                    for idx in self.factory_step_idx..target_idx {
                        let ok = records
                            .and_then(|recs| recs.get(idx))
                            .is_none_or(|rec| rec.succeeded);
                        if ok && let Some(step) = plan.steps.get(idx) {
                            let _ = apply_cam_step(wp, step);
                            if !matches!(step.op, CamStepOp::RechargeTooltip { .. }) {
                                last_reaction_step = Some(step.clone());
                                latest_sids = step
                                    .geometry_delta
                                    .added_atoms
                                    .iter()
                                    .map(|a| a.stable_id)
                                    .collect();
                            }
                        }
                    }
                }
                self.factory_step_idx = target_idx;
                self.factory_highlight_sids = latest_sids;
                self.factory_wp_patch_dirty = true;
                if let Some(step) = last_reaction_step {
                    let (target_pose, _) = self.factory_contact_and_safe_pose(&step);
                    // Smooth low-pass glide so the tooltip paints across the crystal fluidly.
                    let alpha = (dt_s * 14.0).clamp(0.12, 0.55);
                    let blended = lerp_stewart_pose(self.factory_prev_pose, target_pose, alpha);
                    let next_car = self.factory_prev_carousel_rad + dt_s * 0.45;
                    self.factory_prev_pose = blended;
                    self.factory_prev_carousel_rad = next_car;
                    self.apply_factory_transforms(blended, next_car);
                }
                if self.factory_step_idx >= total_steps {
                    self.factory_playing = false;
                    self.factory_highlight_sids.clear();
                    self.factory_wp_patch_dirty = true;
                    self.refresh_factory_drc();
                }
            }
            return;
        }

        // At 10× (Fast), skip intermediate carousel detours visually (advancing straight through
        // non-periodic recharge steps) so the tooltip paints smoothly across the crystal face and
        // swings gracefully to the rotary carousel once every 12 reaction strokes instead of
        // whipping back and forth 5 times per second.
        if self.factory_speed_idx == 1 {
            while self.factory_step_idx < total_steps {
                let Some(s) = self
                    .factory_plan
                    .as_ref()
                    .and_then(|p| p.steps.get(self.factory_step_idx))
                else {
                    break;
                };
                if matches!(s.op, CamStepOp::RechargeTooltip { .. }) && s.step_index % 24 != 1 {
                    self.factory_step_idx += 1;
                } else {
                    break;
                }
            }
            if self.factory_step_idx >= total_steps {
                self.factory_playing = false;
                self.factory_highlight_sids.clear();
                self.factory_wp_patch_dirty = true;
                self.refresh_factory_drc();
                return;
            }
        }

        // 1× (Inspect: 1.15 s/stroke) and 10× (Fast: 0.18 s/stroke):
        // Smooth 3-phase quintic minimum-jerk pick-and-place trajectory:
        //   0.00..0.38 -> Horizontal slew at safe clearance Z + smooth carousel indexing
        //   0.38..0.56 -> Vertical plunge (-Z) until downward tooltip apex kisses target site
        //   0.56       -> Commit covalent placement/abstraction right at contact!
        //   0.56..1.00 -> Vertical retract (+Z) back to safe clearance height
        let stroke_duration_s = if self.factory_speed_idx == 0 {
            1.15
        } else {
            0.18
        };
        self.factory_anim_phase += dt_s / stroke_duration_s;

        let step = match self
            .factory_plan
            .as_ref()
            .and_then(|p| p.steps.get(self.factory_step_idx))
        {
            Some(s) => s.clone(),
            None => {
                self.factory_playing = false;
                return;
            }
        };

        let (contact_pose, safe_pose, target_carousel_rad) = self.factory_step_poses(&step);
        let u = self.factory_anim_phase.clamp(0.0, 1.0);

        let (live_pose, live_carousel) = if u < 0.38 {
            let t = quintic_ease(u / 0.38);
            let start_safe = StewartPose {
                tz_angstrom: self
                    .factory_prev_pose
                    .tz_angstrom
                    .max(safe_pose.tz_angstrom),
                ..self.factory_prev_pose
            };
            (
                lerp_stewart_pose(start_safe, safe_pose, t),
                lerp_angle_shortest(self.factory_prev_carousel_rad, target_carousel_rad, t),
            )
        } else if u < 0.56 {
            let t = quintic_ease((u - 0.38) / 0.18);
            (
                lerp_stewart_pose(safe_pose, contact_pose, t),
                target_carousel_rad,
            )
        } else {
            if !self.factory_step_committed {
                self.commit_active_factory_step(&step);
            }
            let t = quintic_ease((u - 0.56) / 0.44);
            (
                lerp_stewart_pose(contact_pose, safe_pose, t),
                target_carousel_rad,
            )
        };

        self.apply_factory_transforms(live_pose, live_carousel);

        if self.factory_anim_phase >= 1.0 {
            if !self.factory_step_committed {
                self.commit_active_factory_step(&step);
            }
            self.factory_prev_pose = safe_pose;
            self.factory_prev_carousel_rad = target_carousel_rad;
            self.factory_step_idx += 1;
            self.factory_anim_phase = 0.0;
            self.factory_step_committed = false;
            if self.factory_step_idx >= total_steps {
                self.factory_playing = false;
                self.factory_highlight_sids.clear();
                self.factory_wp_patch_dirty = true;
                self.refresh_factory_drc();
            }
        }
    }

    fn commit_active_factory_step(&mut self, step: &eutactic_core::CamStep) {
        self.factory_step_committed = true;
        let ok = self
            .factory_report
            .as_ref()
            .and_then(|r| r.step_records.get(step.step_index))
            .is_none_or(|rec| rec.succeeded);
        if ok && let Some(ref mut wp) = self.factory_workpiece {
            let _ = apply_cam_step(wp, step);
            self.factory_highlight_sids = step
                .geometry_delta
                .added_atoms
                .iter()
                .map(|a| a.stable_id)
                .collect();
            self.factory_wp_patch_dirty = true;
        }
    }

    /// Advances M12 additive nanofactory playback by `count` discrete CAM steps (used by `Step +25`).
    pub fn advance_factory_steps(&mut self, count: usize) {
        let Some(ref plan) = self.factory_plan else {
            self.factory_playing = false;
            return;
        };
        let total = plan.steps.len();
        if self.factory_step_idx >= total {
            self.factory_playing = false;
            return;
        }
        let target_idx = (self.factory_step_idx + count).min(total);
        let records = self
            .factory_report
            .as_ref()
            .map(|r| r.step_records.as_slice());
        let mut latest_sids = Vec::new();
        if let Some(ref mut wp) = self.factory_workpiece {
            for idx in self.factory_step_idx..target_idx {
                let succeeded = records
                    .and_then(|recs| recs.get(idx))
                    .is_none_or(|rec| rec.succeeded);
                if succeeded && let Some(step) = plan.steps.get(idx) {
                    let _ = apply_cam_step(wp, step);
                    if !step.geometry_delta.added_atoms.is_empty() {
                        latest_sids = step
                            .geometry_delta
                            .added_atoms
                            .iter()
                            .map(|a| a.stable_id)
                            .collect();
                    }
                }
            }
        }
        self.factory_step_idx = target_idx;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_highlight_sids = latest_sids;
        if self.factory_step_idx >= total {
            self.factory_playing = false;
        }
        self.refresh_factory_drc();
        if let Some(step) = self
            .factory_plan
            .as_ref()
            .and_then(|p| p.steps.get(self.factory_step_idx.saturating_sub(1)))
            .cloned()
        {
            let (contact_pose, _, car_rad) = self.factory_step_poses(&step);
            self.factory_prev_pose = contact_pose;
            self.factory_prev_carousel_rad = car_rad;
            self.apply_factory_transforms(contact_pose, car_rad);
        }
        self.factory_wp_patch_dirty = true;
    }

    /// Fast-forwards the growing workpiece to the final verified part and refreshes Atomic DRC.
    pub fn jump_factory_to_end(&mut self) {
        self.factory_playing = false;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_highlight_sids.clear();
        let total = self.factory_plan.as_ref().map_or(0, |p| p.steps.len());
        if let Some(ref rep) = self.factory_report
            && let Some(ref grown) = rep.grown_assembly
        {
            self.factory_workpiece = Some(grown.clone());
            self.factory_step_idx = total;
            self.refresh_factory_drc();
            self.apply_factory_transforms(StewartPose::default(), 0.0);
            self.factory_wp_patch_dirty = true;
            return;
        }
        let remaining = total.saturating_sub(self.factory_step_idx);
        if remaining > 0 {
            self.advance_factory_steps(remaining);
        }
    }

    fn factory_contact_and_safe_pose(
        &self,
        step: &eutactic_core::CamStep,
    ) -> (StewartPose, StewartPose) {
        let (c, s, _) = self.factory_step_poses(step);
        (c, s)
    }

    fn factory_step_poses(&self, step: &eutactic_core::CamStep) -> (StewartPose, StewartPose, f64) {
        let tip_home_z = self.factory_tooltip_apex_z;
        match step.op {
            CamStepOp::RechargeTooltip { carousel_pocket } => {
                let pocket_ang = std::f64::consts::TAU * ((carousel_pocket % 6) as f64) / 6.0;
                // Slew outward and tilt gently toward the indexed rotary carousel pocket boss.
                let dir_x = pocket_ang.cos();
                let dir_y = pocket_ang.sin();
                let safe = StewartPose {
                    tx_angstrom: 14.0 * dir_x,
                    ty_angstrom: 14.0 * dir_y,
                    tz_angstrom: -4.0,
                    rx_deg: -7.5 * dir_y,
                    ry_deg: 7.5 * dir_x,
                    rz_deg: 0.0,
                };
                let contact = StewartPose {
                    tz_angstrom: -16.0,
                    rx_deg: -11.0 * dir_y,
                    ry_deg: 11.0 * dir_x,
                    ..safe
                };
                (contact, safe, -pocket_ang)
            }
            _ => {
                let wx = step.target_pos_a[0].clamp(-12.5, 12.5);
                let wy = step.target_pos_a[1].clamp(-12.5, 12.5);
                let wz = step.target_pos_a[2] + self.factory_workpiece_z_offset;
                // Plunge so the downward tooltip's active C₂/Ge apex physically contacts the crystal site (~1.8 Å).
                let tz_contact = ((wz + 1.8) - tip_home_z).clamp(-18.0, 4.0);
                let tz_safe = ((wz + 7.5) - tip_home_z).clamp(-12.0, 6.0);
                let rx = (wy * 0.12).clamp(-2.5, 2.5);
                let ry = (-wx * 0.12).clamp(-2.5, 2.5);
                let contact = StewartPose {
                    tx_angstrom: wx,
                    ty_angstrom: wy,
                    tz_angstrom: tz_contact,
                    rx_deg: rx,
                    ry_deg: ry,
                    rz_deg: 0.0,
                };
                let safe = StewartPose {
                    tz_angstrom: tz_safe,
                    ..contact
                };
                (contact, safe, self.factory_prev_carousel_rad)
            }
        }
    }

    /// Computes and stages exact 6-DOF Stewart IK + downward tooltip + rotary carousel GPU `Mat4` transforms.
    fn apply_factory_transforms(&mut self, pose: StewartPose, carousel_angle_rad: f64) {
        let num_parts = self.assembly.parts.len().max(18);
        let mut transforms = vec![Mat4::IDENTITY.to_cols_array_2d(); num_parts];
        let sp = StewartWorkstationParams::default().stewart_params();
        let geom = sp.geometry();
        let home_ik = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
        let live_ik = solve_stewart_mechanics(&geom, pose, 300.0);

        let home_p = DVec3::new(0.0, 0.0, geom.nominal_height_angstrom);
        let live_rot = pose.rotation();
        let live_p = home_p + DVec3::new(pose.tx_angstrom, pose.ty_angstrom, pose.tz_angstrom);
        let plat_t = live_p - live_rot * home_p;
        let plat_mat = rigid_to_mat4(plat_t, live_rot);
        if transforms.len() > 1 {
            transforms[1] = plat_mat;
        }
        // Downward mechanosynthetic tooltip probe moves rigidly with the End-Effector Platform!
        let tip_idx = usize::from(self.factory_tooltip_part_id);
        if tip_idx < transforms.len() {
            transforms[tip_idx] = plat_mat;
        }
        for s in 0..6 {
            let base_a = home_ik.struts[s].base_anchor;
            let dir_home = home_ik.struts[s].axis;
            let dir_live = live_ik.struts[s].axis;
            let rot_strut = DQuat::from_rotation_arc(dir_home, dir_live);
            let outer_t = base_a - rot_strut * base_a;
            if 2 + s < transforms.len() {
                transforms[2 + s] = rigid_to_mat4(outer_t, rot_strut);
            }
            let stroke_a = live_ik.struts[s].stroke_delta_angstrom;
            let inner_t = outer_t + dir_live * stroke_a;
            if 8 + s < transforms.len() {
                transforms[8 + s] = rigid_to_mat4(inner_t, rot_strut);
            }
        }
        if transforms.len() > 14 {
            transforms[14] = rigid_to_mat4(DVec3::ZERO, DQuat::from_rotation_z(carousel_angle_rad));
        }

        self.machine_part_transforms = transforms;
        self.machine_transforms_dirty = true;
    }

    /// Mounts the 17-part 6-DOF Stewart workstation + downward tooltip probe + growing diamondoid
    /// workpiece (`Part 17`) once into the workbench, using the fast GPU tail-patch architecture.
    pub fn mount_factory_scene(&mut self, refit: bool) {
        if !self.factory_scene_mounted && self.factory_saved_design_assembly.is_none() {
            self.factory_saved_design_assembly = Some(self.assembly.clone());
        }
        let (Some(ws_base), Some(wp)) = (
            self.factory_workstation_base.as_ref(),
            self.factory_workpiece.as_ref(),
        ) else {
            return;
        };

        let mut summary_asm = Assembly::new(format!(
            "Additive Nanofactory — {}",
            self.factory_plan
                .as_ref()
                .map_or("Diamondoid Part", |p| p.part_name.as_str())
        ));
        summary_asm.parts = ws_base.parts.clone();
        let wp_part_id = u16::try_from(summary_asm.parts.len()).unwrap_or(17);
        summary_asm.parts.push(PartMeta {
            id: wp_part_id,
            name: format!("Growing Workpiece ({} atoms)", wp.atoms.len()),
            material_summary: "Additive Diamondoid (M12 CAM)".to_string(),
            visible: true,
            frozen: false,
        });
        summary_asm.atoms = Vec::with_capacity(ws_base.atoms.len() + wp.atoms.len());
        summary_asm.atoms.extend_from_slice(&ws_base.atoms);
        for a in &wp.atoms {
            let mut copy = a.clone();
            copy.part_id = wp_part_id;
            copy.pos[2] += self.factory_workpiece_z_offset;
            summary_asm.atoms.push(copy);
        }

        let n_atoms = summary_asm.atoms.len();
        self.assembly = summary_asm;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.per_atom_strain_ev = vec![0.0; n_atoms];
        self.per_atom_force_mag = vec![0.0; n_atoms];
        self.drc = run_drc(wp, &DrcConfig::default());
        self.factory_scene_mounted = true;
        self.apply_factory_transforms(self.factory_prev_pose, self.factory_prev_carousel_rad);
        self.gpu_dirty = true;
        if refit {
            self.pending_refit = true;
        }
    }
}

pub(super) fn apply_recipe_camera_hint(
    camera: &mut crate::camera::OrbitCamera,
    hint: &eutactic_cad::RecipeCamera,
) {
    if let Some(yaw_deg) = hint.yaw_deg
        && yaw_deg.is_finite()
    {
        camera.yaw = yaw_deg.to_radians();
    }
    if let Some(pitch_deg) = hint.pitch_deg
        && pitch_deg.is_finite()
    {
        camera.pitch = pitch_deg.to_radians().clamp(-1.52, 1.52);
    }
    if let Some(dist) = hint.distance
        && dist.is_finite()
    {
        camera.distance = camera.clamp_distance(dist);
    }
    if let Some(t) = hint.target
        && t.iter().all(|v| v.is_finite())
    {
        camera.target = Vec3::from_array(t);
    }
}

fn quintic_ease(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

fn lerp_stewart_pose(a: StewartPose, b: StewartPose, t: f64) -> StewartPose {
    StewartPose {
        tx_angstrom: a.tx_angstrom + (b.tx_angstrom - a.tx_angstrom) * t,
        ty_angstrom: a.ty_angstrom + (b.ty_angstrom - a.ty_angstrom) * t,
        tz_angstrom: a.tz_angstrom + (b.tz_angstrom - a.tz_angstrom) * t,
        rx_deg: a.rx_deg + (b.rx_deg - a.rx_deg) * t,
        ry_deg: a.ry_deg + (b.ry_deg - a.ry_deg) * t,
        rz_deg: a.rz_deg + (b.rz_deg - a.rz_deg) * t,
    }
}

fn lerp_angle_shortest(a: f64, b: f64, t: f64) -> f64 {
    let mut diff = (b - a) % std::f64::consts::TAU;
    if diff > std::f64::consts::PI {
        diff -= std::f64::consts::TAU;
    } else if diff < -std::f64::consts::PI {
        diff += std::f64::consts::TAU;
    }
    a + diff * t
}

fn rigid_to_mat4(translation: DVec3, rotation: DQuat) -> [[f32; 4]; 4] {
    let q = Quat::from_xyzw(
        rotation.x as f32,
        rotation.y as f32,
        rotation.z as f32,
        rotation.w as f32,
    );
    let t = Vec3::new(
        translation.x as f32,
        translation.y as f32,
        translation.z as f32,
    );
    Mat4::from_rotation_translation(q, t).to_cols_array_2d()
}

//! 3D transform gizmo dragging, live FIRE sculpting, motif grafting, clearance snapping, and trajectory playback.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use eutactic_cad::AssemblyRecipe;
use eutactic_cad::{recipe_rotate_part, recipe_translate_part};
use eutactic_core::{
    Assembly, AtomicEditOp, DEFAULT_DYNAMIC_BOND_SCALE, Element, KinematicMate, MotifGraftOptions,
    NanomechMotif, apply_atomic_edit, diff_dynamic_bonds, extract_part_assembly,
    graft_nanomech_motif, infer_dynamic_bonds,
};
use eutactic_phys::{
    LocalPatchConfig, LocalPatchDisplacer, measure_part_rotation_deg,
    settle_local_patch_with_warmstart,
};
use glam::{DVec3, Mat4, Quat, Vec3};

use crate::renderer::{
    ChemistryZoneOverlay, ClosestPairOverlay, RenderStyle, TransformGizmoAxis, TransformGizmoMode,
    TransformGizmoOverlay,
};

use super::{WorkbenchMode, WorkbenchState};

impl WorkbenchState {
    /// Sets the active 3D Part Transform Gizmo or Freehand / Box-Fill Authoring mode (toggling
    /// back to `Off` if `mode` is already active).
    pub fn set_transform_gizmo_mode(&mut self, mode: TransformGizmoMode) {
        let next = if self.transform_gizmo_mode == mode {
            TransformGizmoMode::Off
        } else {
            mode
        };
        self.activate_transform_gizmo_mode(next);
    }

    /// Idempotently activates `mode` without toggling it off when already selected.
    pub fn activate_transform_gizmo_mode(&mut self, mode: TransformGizmoMode) {
        self.transform_gizmo_mode = mode;
        self.transform_gizmo_axis = None;
        self.gizmo_dragging = false;
        self.sculpt_session = None;
        self.sculpt_dragging = false;
        self.sculpt_anchor_atom = None;
        self.sculpt_last_report = None;
        self.authoring.clear_transient();
        if self.transform_gizmo_mode == TransformGizmoMode::ShapeFill {
            let posed = self.assembly.posed_positions();
            if !posed.is_empty() {
                let mut min_p = DVec3::splat(f64::INFINITY);
                let mut max_p = DVec3::splat(f64::NEG_INFINITY);
                for p in posed {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
                let c = (min_p + max_p) * 0.5;
                if self.authoring.shape_spec.mode == eutactic_cad::ShapeFillMode::CarveFromSelected
                {
                    self.authoring.shape_spec.center_a = [c.x, c.y, c.z];
                } else {
                    // Place the new reference box cleanly beside existing geometry at a clash-free
                    // 4.5 Å gap so 1-click `Fill Shape` yields 0 DRC errors out of the box.
                    let hx = self.authoring.shape_spec.half_extents_a[0].abs().max(1.5);
                    self.authoring.shape_spec.center_a = [max_p.x + hx + 4.5, c.y, c.z];
                }
            } else if let Some(r) = self.renderer.as_ref() {
                self.authoring.shape_spec.center_a = [
                    f64::from(r.camera.target.x),
                    f64::from(r.camera.target.y),
                    f64::from(r.camera.target.z),
                ];
            }
            self.frame_shape_fill_in_view();
        }
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.gizmo_drag_min_clearance_a = None;
        self.gpu_dirty = true;
    }

    /// Computes `(part_id, world_centroid, handle_scale)` for the currently selected part.
    #[must_use]
    pub fn selected_part_centroid_and_scale(&self) -> Option<(u16, Vec3, f32)> {
        if self.factory_scene_mounted || self.active_mode != WorkbenchMode::Design {
            return None;
        }
        let mut pid = match self.selected_part {
            Some(id) => id,
            None if self.assembly.parts.len() == 1 => self.assembly.parts[0].id,
            None => return None,
        };
        if !self.assembly.atoms.iter().any(|a| a.part_id == pid) {
            if self.assembly.parts.len() == 1 {
                pid = self.assembly.parts.first().map(|p| p.id)?;
            } else {
                return None;
            }
        }
        let posed = self.assembly.posed_positions();
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                min_p = min_p.min(pf);
                max_p = max_p.max(pf);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let mut centroid = 0.5 * (min_p + max_p);
        if self.gizmo_dragging && self.gizmo_drag_part_id == pid {
            centroid += self.gizmo_drag_delta_a;
        }
        let half_ext = (max_p - min_p) * 0.5;
        let max_half = half_ext.x.max(half_ext.y).max(half_ext.z).max(6.0);
        // Extend gizmo handles cleanly outside the selected part's envelope so all 3 RGB
        // arrows and rotation rings stay completely unobstructed and easy to grab.
        let scale = (max_half + 10.0).clamp(14.0, 62.0);
        Some((pid, centroid, scale))
    }

    /// Updates the live 3D wireframe boundary overlay for the Surface Chemistry & Doping zone.
    pub fn sync_chemistry_zone_preview(&mut self, open: bool, zone_idx: usize, zone_val: f64) {
        if !open || self.active_recipe.is_none() {
            if self.chem_zone_preview.is_some() {
                self.chem_zone_preview = None;
                self.gpu_dirty = true;
            }
            return;
        }
        let pid = match self.selected_part {
            Some(id) => id,
            None if self.assembly.parts.len() == 1 => self.assembly.parts[0].id,
            None => {
                if self.chem_zone_preview.is_some() {
                    self.chem_zone_preview = None;
                    self.gpu_dirty = true;
                }
                return;
            }
        };
        let posed = self.assembly.posed_positions();
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count == 0 {
            self.chem_zone_preview = None;
            self.gpu_dirty = true;
            return;
        }
        let c = 0.5 * (min_p + max_p);
        let half_h = (0.5 * (max_p.z - min_p.z)).max(4.0) as f32;
        let outer_r = (0.5 * (max_p.x - min_p.x).max(max_p.y - min_p.y)).max(5.0) as f32;
        let is_planar = zone_idx >= 2;
        let next = Some(ChemistryZoneOverlay {
            origin: Vec3::new(c.x as f32, c.y as f32, c.z as f32),
            radius_a: if is_planar {
                outer_r + 1.5
            } else {
                zone_val.clamp(2.0, 120.0) as f32
            },
            half_height_a: half_h + 1.0,
            plane_z_a: zone_val.clamp(-120.0, 120.0) as f32,
            is_planar,
            is_outer: zone_idx == 1,
        });
        if self.chem_zone_preview != next {
            self.chem_zone_preview = next;
            self.gpu_dirty = true;
        }
    }

    /// Returns the live 3D Part Transform Gizmo overlay descriptor for `SceneDiagnostics`.
    #[must_use]
    pub fn active_transform_gizmo_overlay(&self) -> Option<TransformGizmoOverlay> {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) {
            return None;
        }
        let (_pid, origin, scale) = self.selected_part_centroid_and_scale()?;
        Some(TransformGizmoOverlay {
            origin,
            scale,
            mode: self.transform_gizmo_mode,
            active_axis: self.transform_gizmo_axis,
        })
    }

    /// Updates hovered 3D transform gizmo axis highlight (`gold`) while moving pointer without dragging.
    /// Returns `true` only when the hovered axis actually changed, avoiding redundant GPU uploads.
    pub fn update_gizmo_hover(&mut self, u: f32, v: f32) -> bool {
        if self.gizmo_dragging
            || self.sculpt_dragging
            || !matches!(
                self.transform_gizmo_mode,
                TransformGizmoMode::Translate | TransformGizmoMode::Rotate
            )
        {
            return false;
        }
        let hit = self
            .selected_part_centroid_and_scale()
            .and_then(|(_, origin, scale)| {
                self.renderer.as_ref().and_then(|r| {
                    r.pick_transform_gizmo_axis(u, v, origin, scale, self.transform_gizmo_mode)
                })
            });
        if hit != self.transform_gizmo_axis {
            self.transform_gizmo_axis = hit;
            self.gpu_dirty = true;
            return true;
        }
        false
    }

    /// Attempts to begin an interactive 3D gizmo drag at normalized viewport UV `(u, v)`.
    pub fn try_begin_gizmo_drag(&mut self, u: f32, v: f32) -> bool {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) {
            return false;
        }
        let Some((pid, origin, scale)) = self.selected_part_centroid_and_scale() else {
            return false;
        };
        let hit = self.renderer.as_ref().and_then(|r| {
            r.pick_transform_gizmo_axis(u, v, origin, scale, self.transform_gizmo_mode)
        });
        let Some(axis) = hit else {
            return false;
        };
        self.gizmo_dragging = true;
        self.gizmo_drag_part_id = pid;
        self.gizmo_drag_origin = origin;
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.transform_gizmo_axis = Some(axis);
        self.gizmo_last_uv = [u, v];
        self.gizmo_drag_min_clearance_a = self.compute_dragged_part_min_clearance();
        self.gpu_dirty = true;
        true
    }

    /// Advances an active 3D Part Transform Gizmo drag, pushing `< 1 KB` GPU `Mat4` transforms
    /// at 60–120 fps and updating the live minimum inter-part clearance readout.
    pub fn update_gizmo_drag(&mut self, u: f32, v: f32, dx_px: f32) {
        if !self.gizmo_dragging {
            return;
        }
        let Some(axis) = self.transform_gizmo_axis else {
            return;
        };
        let [u0, v0] = self.gizmo_last_uv;
        self.gizmo_last_uv = [u, v];
        match self.transform_gizmo_mode {
            TransformGizmoMode::Translate => {
                let delta_s = self.renderer.as_ref().map_or(0.0, |r| {
                    r.gizmo_axis_drag_delta_a(
                        u0,
                        v0,
                        u,
                        v,
                        self.gizmo_drag_origin + self.gizmo_drag_delta_a,
                        axis,
                    )
                });
                self.gizmo_drag_delta_a += axis.unit_dir() * delta_s;
            }
            TransformGizmoMode::Rotate => {
                let d_deg = dx_px * 0.45;
                match axis {
                    TransformGizmoAxis::X => self.gizmo_drag_angle_deg.x += d_deg,
                    TransformGizmoAxis::Y => self.gizmo_drag_angle_deg.y += d_deg,
                    TransformGizmoAxis::Z => self.gizmo_drag_angle_deg.z += d_deg,
                }
            }
            TransformGizmoMode::Off
            | TransformGizmoMode::Sculpt
            | TransformGizmoMode::Draw
            | TransformGizmoMode::ShapeFill
            | TransformGizmoMode::BoxSelect => return,
        }

        let mate_tfs = self.assembly.part_rigid_transforms();
        let num_parts = self.assembly.parts.len().max(mate_tfs.len()).max(1);
        let mut transforms: Vec<[[f32; 4]; 4]> = (0..num_parts)
            .map(|i| {
                mate_tfs.get(i).copied().map_or(
                    Mat4::IDENTITY.to_cols_array_2d(),
                    eutactic_phys::rigid_to_mat4_f32,
                )
            })
            .collect();
        let pid_idx = usize::from(self.gizmo_drag_part_id);
        if let Some(slot) = transforms.get_mut(pid_idx) {
            let rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                self.gizmo_drag_angle_deg.x.to_radians(),
                self.gizmo_drag_angle_deg.y.to_radians(),
                self.gizmo_drag_angle_deg.z.to_radians(),
            );
            let o = self.gizmo_drag_origin;
            let delta_mat = Mat4::from_translation(o + self.gizmo_drag_delta_a)
                * Mat4::from_quat(rot)
                * Mat4::from_translation(-o);
            let base_mat = Mat4::from_cols_array_2d(slot);
            *slot = (delta_mat * base_mat).to_cols_array_2d();
        }
        self.machine_part_transforms = transforms;
        self.machine_transforms_dirty = true;
        self.gizmo_drag_min_clearance_a = self.compute_dragged_part_min_clearance();
    }

    /// Commits the completed 3D Part Transform Gizmo drag cleanly into the active recipe (or direct
    /// atom edit when no recipe is loaded) and resets temporary GPU preview transforms.
    pub fn finish_gizmo_drag(&mut self) -> Option<(String, Option<String>)> {
        if !self.gizmo_dragging {
            return None;
        }
        self.gizmo_dragging = false;
        let pid = self.gizmo_drag_part_id;
        let delta_a = self.gizmo_drag_delta_a;
        let angle_deg = self.gizmo_drag_angle_deg;
        let mode = self.transform_gizmo_mode;
        self.transform_gizmo_axis = None;
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.gizmo_drag_min_clearance_a = None;
        self.machine_part_transforms.clear();
        self.machine_transforms_dirty = false;
        self.gpu_dirty = true;

        match mode {
            TransformGizmoMode::Translate if delta_a.length() > 0.05 => {
                let d = [
                    f64::from(delta_a.x),
                    f64::from(delta_a.y),
                    f64::from(delta_a.z),
                ];
                if self.active_recipe.is_some() {
                    self.push_undo_snapshot();
                    if let Some(ref mut rec) = self.active_recipe
                        && recipe_translate_part(rec, usize::from(pid), d).is_ok()
                        && let Ok(toml) = rec.to_toml_string()
                    {
                        self.request_rebuild_preserving_undo(false);
                        return Some((
                            format!(
                                "Moved part by ({:+.2}, {:+.2}, {:+.2}) Å.",
                                d[0], d[1], d[2]
                            ),
                            Some(toml),
                        ));
                    }
                }
                let atom_indices: Vec<usize> = self
                    .assembly
                    .atoms
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| (a.part_id == pid).then_some(i))
                    .collect();
                let sum = self.apply_direct_edit(&AtomicEditOp::NudgeAtoms {
                    atom_indices,
                    delta_angstrom: DVec3::from_array(d),
                });
                Some((sum.description, None))
            }
            TransformGizmoMode::Rotate if angle_deg.length() > 0.5 => {
                let r = [
                    f64::from(angle_deg.x),
                    f64::from(angle_deg.y),
                    f64::from(angle_deg.z),
                ];
                if self.active_recipe.is_some() {
                    self.push_undo_snapshot();
                    if let Some(ref mut rec) = self.active_recipe
                        && recipe_rotate_part(rec, usize::from(pid), r).is_ok()
                        && let Ok(toml) = rec.to_toml_string()
                    {
                        self.request_rebuild_preserving_undo(false);
                        return Some((
                            format!(
                                "Rotated part by ({:+.1}°, {:+.1}°, {:+.1}°).",
                                r[0], r[1], r[2]
                            ),
                            Some(toml),
                        ));
                    }
                }
                let (axis, deg) = if r[0].abs() >= r[1].abs() && r[0].abs() >= r[2].abs() {
                    ([1.0, 0.0, 0.0], r[0])
                } else if r[1].abs() >= r[2].abs() {
                    ([0.0, 1.0, 0.0], r[1])
                } else {
                    ([0.0, 0.0, 1.0], r[2])
                };
                let origin_d = DVec3::new(
                    f64::from(self.gizmo_drag_origin.x),
                    f64::from(self.gizmo_drag_origin.y),
                    f64::from(self.gizmo_drag_origin.z),
                );
                let sum = self.apply_direct_edit(&AtomicEditOp::RotatePart {
                    part_id: pid,
                    axis_origin: origin_d,
                    axis_dir: DVec3::from_array(axis),
                    angle_deg: deg,
                });
                Some((sum.description, None))
            }
            _ => None,
        }
    }

    /// Computes the exact closest inter-part atom pair `(pos_on_part, pos_on_neighbor, dist_a)`
    /// between `pid` and all other visible parts (applying any active gizmo drag when `apply_drag`).
    #[must_use]
    pub fn compute_part_closest_interpart_pair(
        &self,
        pid: u16,
        apply_drag: bool,
    ) -> Option<(Vec3, Vec3, f64)> {
        if self.assembly.parts.len() < 2 {
            return None;
        }
        let rot = if apply_drag {
            Quat::from_euler(
                glam::EulerRot::XYZ,
                self.gizmo_drag_angle_deg.x.to_radians(),
                self.gizmo_drag_angle_deg.y.to_radians(),
                self.gizmo_drag_angle_deg.z.to_radians(),
            )
        } else {
            Quat::IDENTITY
        };
        let o = self.gizmo_drag_origin;
        let delta = if apply_drag {
            self.gizmo_drag_delta_a
        } else {
            Vec3::ZERO
        };
        let posed = self.assembly.posed_positions();
        let vis: Vec<bool> = self.assembly.parts.iter().map(|p| p.visible).collect();

        let mut moved_pts: Vec<Vec3> = Vec::new();
        let mut moved_min = Vec3::splat(f32::INFINITY);
        let mut moved_max = Vec3::splat(f32::NEG_INFINITY);
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                let tp = if apply_drag {
                    rot * (pf - o) + o + delta
                } else {
                    pf
                };
                moved_min = moved_min.min(tp);
                moved_max = moved_max.max(tp);
                moved_pts.push(tp);
            }
        }
        if moved_pts.is_empty() {
            return None;
        }
        let mut pad = Vec3::splat(8.0);
        let mut other_pts: Vec<Vec3> = Vec::new();
        for _ in 0..2 {
            let box_min = moved_min - pad;
            let box_max = moved_max + pad;
            other_pts.clear();
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id != pid && vis.get(usize::from(a.part_id)).copied().unwrap_or(true) {
                    let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                    if pf.cmpge(box_min).all() && pf.cmple(box_max).all() {
                        other_pts.push(pf);
                    }
                }
            }
            if !other_pts.is_empty() {
                break;
            }
            pad = Vec3::splat(80.0);
        }
        if other_pts.is_empty() {
            return None;
        }
        let step_m = (moved_pts.len() / 800).max(1);
        let step_o = (other_pts.len() / 800).max(1);
        let mut best_d2 = f32::INFINITY;
        let mut best_a = moved_pts[0];
        let mut best_b = other_pts[0];
        for &mp in moved_pts.iter().step_by(step_m) {
            for &op in other_pts.iter().step_by(step_o) {
                let d2 = mp.distance_squared(op);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_a = mp;
                    best_b = op;
                }
            }
        }
        // Local refinement around the coarse winner so Snap 0.34 nm is exact!
        if step_m > 1 || step_o > 1 {
            let refine_r2 = (best_d2.sqrt() + 3.5).powi(2);
            let near_m: Vec<Vec3> = moved_pts
                .iter()
                .copied()
                .filter(|p| p.distance_squared(best_b) <= refine_r2)
                .collect();
            let near_o: Vec<Vec3> = other_pts
                .iter()
                .copied()
                .filter(|p| p.distance_squared(best_a) <= refine_r2)
                .collect();
            for &mp in &near_m {
                for &op in &near_o {
                    let d2 = mp.distance_squared(op);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_a = mp;
                        best_b = op;
                    }
                }
            }
        }
        best_d2
            .is_finite()
            .then(|| (best_a, best_b, f64::from(best_d2.sqrt())))
    }

    /// Attempts to begin an interactive live-FIRE local-patch `Sculpt` drag on the atom picked at
    /// normalized viewport UV `(u, v)`. Returns `true` when an atom was grabbed.
    pub fn try_begin_sculpt_drag(&mut self, u: f32, v: f32) -> bool {
        if self.transform_gizmo_mode != TransformGizmoMode::Sculpt
            || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
        {
            return false;
        }
        let view_settings = self.view;
        let Some(picked) = self
            .renderer
            .as_ref()
            .and_then(|r| r.pick_atom_at_uv(u, v, view_settings))
        else {
            return false;
        };
        let Some(atom) = self.assembly.atoms.get(picked) else {
            return false;
        };
        let pid = atom.part_id;
        let (delta, _) = self.active_delta_for_assembly(&self.assembly);
        let Ok(session) = LocalPatchDisplacer::new(
            &self.assembly,
            &[picked],
            LocalPatchConfig {
                use_neural_warmstart: self.use_neural_fire_warmstart,
                ..LocalPatchConfig::default()
            },
            delta,
        ) else {
            return false;
        };
        let rest_c = session.anchor_start_centroid();
        let rest_c_f32 = Vec3::new(rest_c.x as f32, rest_c.y as f32, rest_c.z as f32);
        let world_plane = self
            .renderer
            .as_ref()
            .map_or(rest_c_f32, |r| r.part_rest_to_world(pid, rest_c_f32));

        self.select_atom_for_caliper(Some(picked), false);
        self.sculpt_session = Some(session);
        self.sculpt_dragging = true;
        self.sculpt_anchor_atom = Some(picked);
        self.sculpt_anchor_part_id = pid;
        self.sculpt_plane_world = world_plane;
        self.sculpt_last_report = None;
        true
    }

    /// Advances an active live-FIRE `Sculpt` drag toward cursor UV `(u, v)`, stepping the bounded
    /// local patch (`< 2 ms`) and patching only the touched GPU atom & bond slots (`< 50 µs`).
    pub fn update_sculpt_drag(&mut self, u: f32, v: f32) {
        if !self.sculpt_dragging {
            return;
        }
        let Some(world_target) = self
            .renderer
            .as_ref()
            .and_then(|r| r.ray_plane_intersection_at_uv(u, v, self.sculpt_plane_world))
        else {
            return;
        };
        let rest_target_f32 = self.renderer.as_ref().map_or(world_target, |r| {
            r.world_to_part_rest(self.sculpt_anchor_part_id, world_target)
        });
        let rest_target = DVec3::new(
            f64::from(rest_target_f32.x),
            f64::from(rest_target_f32.y),
            f64::from(rest_target_f32.z),
        );
        let report = {
            let Some(session) = self.sculpt_session.as_mut() else {
                return;
            };
            session.step_toward(rest_target)
        };
        if let Some(renderer) = self.renderer.as_mut() {
            let patch: Vec<(usize, [f32; 3])> = report
                .updates
                .iter()
                .map(|&(idx, p)| (idx, [p.x as f32, p.y as f32, p.z as f32]))
                .collect();
            renderer.patch_local_positions(&patch, self.sculpt_anchor_atom);
        }
        self.sculpt_last_report = Some(report);
    }

    /// Commits a completed live-FIRE `Sculpt` drag into a single `⌘Z` Undo step
    /// (`AtomicEditOp::ApplyLocalPositions`), refreshing Atomic DRC and full GPU buffers.
    pub fn finish_sculpt_drag(&mut self) -> Option<String> {
        if !self.sculpt_dragging {
            return None;
        }
        self.sculpt_dragging = false;
        let session = self.sculpt_session.take();
        let last_report = self.sculpt_last_report.take();
        self.sculpt_anchor_atom = None;

        let Some(session) = session else {
            self.gpu_dirty = true;
            return None;
        };
        let moved = last_report
            .as_ref()
            .is_some_and(|r| r.anchor_displacement_angstrom > 0.02);
        if !moved {
            self.gpu_dirty = true;
            return None;
        }
        let updates = session.commit_updates();
        let disp_a = last_report
            .as_ref()
            .map_or(0.0, |r| r.anchor_displacement_angstrom);
        let stretch_pct = last_report.as_ref().map_or(0.0, |r| r.max_bond_stretch_pct);
        let label = format!(
            "Sculpted {} local atoms (Δ {disp_a:.2} Å, peak bond stretch {stretch_pct:.1}%).",
            updates.len()
        );
        let sum = self.apply_direct_edit(&AtomicEditOp::ApplyLocalPositions {
            updates,
            label: label.clone(),
        });
        Some(sum.description)
    }

    /// Covalently grafts a [`NanomechMotif`] onto `atom_idx` (replacing a selected terminal
    /// passivant automatically) and optionally runs 1-click bounded-radius FIRE settling (`settle`)
    /// inside a single atomic `⌘Z` Undo step.
    pub fn graft_motif_and_settle(
        &mut self,
        atom_idx: usize,
        motif: NanomechMotif,
        twist_deg: f64,
        settle: bool,
    ) -> Result<String, String> {
        let mut working = self.assembly.clone();
        let opts = MotifGraftOptions {
            twist_deg,
            auto_optimize_twist: true,
            replace_terminal_passivant: true,
        };
        let graft = graft_nanomech_motif(&mut working, atom_idx, motif, opts)?;
        let mut settle_note = String::new();
        if settle && !graft.added_atom_indices.is_empty() {
            let mut seeds = Vec::with_capacity(graft.added_atom_indices.len() + 1);
            seeds.push(graft.host_atom_index);
            seeds.extend_from_slice(&graft.added_atom_indices);
            let (delta, _) = self.active_delta_for_assembly(&working);
            if let Ok(rep) = settle_local_patch_with_warmstart(
                &working,
                &seeds,
                2,
                80,
                delta,
                self.use_neural_fire_warmstart,
            ) {
                let _ = apply_atomic_edit(
                    &mut working,
                    &AtomicEditOp::ApplyLocalPositions {
                        updates: rep.updates,
                        label: "Post-graft local settle".to_string(),
                    },
                );
                settle_note = format!(
                    " Settled {} local atoms ({:.1} ms, max F {:.2} eV/Å).",
                    rep.mobile_atoms, rep.elapsed_ms, rep.final_max_force_ev_a
                );
            }
        }

        self.push_undo_snapshot();
        self.assembly = working;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.batch_selected_atoms.clear();
        self.caliper_atoms = vec![graft.host_atom_index];
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();

        let drc_note = if self.drc.error_count == 0 {
            "DRC clean (0 errors)."
        } else {
            "Check Atomic DRC drawer for tight contacts."
        };
        Ok(format!("{}{settle_note} {drc_note}", graft.description))
    }

    /// Runs 1-click bounded-radius FIRE relaxation around `atoms` and commits one `⌘Z` Undo step.
    pub fn settle_selected_local_patch(&mut self, atoms: &[usize]) -> Result<String, String> {
        let (delta, _) = self.active_delta_for_assembly(&self.assembly);
        let rep = settle_local_patch_with_warmstart(
            &self.assembly,
            atoms,
            2,
            80,
            delta,
            self.use_neural_fire_warmstart,
        )?;
        let label = format!(
            "Settled {} local atoms ({} steps, ΔE {:+.2} eV, max F {:.2} eV/Å in {:.1} ms).",
            rep.mobile_atoms,
            rep.steps_taken,
            rep.final_energy_ev - rep.initial_energy_ev,
            rep.final_max_force_ev_a,
            rep.elapsed_ms
        );
        let sum = self.apply_direct_edit(&AtomicEditOp::ApplyLocalPositions {
            updates: rep.updates,
            label,
        });
        Ok(sum.description)
    }

    /// Extracts the currently selected part (including sculpted edits and grafted motifs) as a
    /// standalone centered [`Assembly`] ready to export to `.mmp` or `.mol2` for reuse as
    /// `kind = "import"` in `.eutactic.toml` recipes.
    pub fn extract_selected_part(&self) -> Result<(Assembly, String), String> {
        let pid = self
            .selected_part
            .or_else(|| {
                self.view
                    .selected_atom
                    .and_then(|idx| self.assembly.atoms.get(idx).map(|a| a.part_id))
            })
            .or_else(|| self.assembly.parts.first().map(|p| p.id))
            .ok_or_else(|| "No part is currently selected to export.".to_string())?;
        let part_asm = extract_part_assembly(&self.assembly, pid)?;
        let slug: String = part_asm
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect::<String>()
            .trim_matches('_')
            .to_string();
        let clean_slug = if slug.is_empty() {
            format!("part_{pid}")
        } else {
            slug
        };
        Ok((part_asm, clean_slug))
    }

    /// Returns the live 3D closest-pair clearance laser overlay when the Transform Gizmo is active.
    #[must_use]
    pub fn active_closest_pair_overlay(&self) -> Option<ClosestPairOverlay> {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
            || self.assembly.parts.len() < 2
        {
            return None;
        }
        let pid = if self.gizmo_dragging {
            self.gizmo_drag_part_id
        } else {
            self.selected_part
                .or_else(|| self.assembly.parts.first().map(|p| p.id))?
        };
        let (pos_a, pos_b, dist) =
            self.compute_part_closest_interpart_pair(pid, self.gizmo_dragging)?;
        Some(ClosestPairOverlay {
            pos_a,
            pos_b,
            distance_a: dist as f32,
        })
    }

    /// Snaps `part_id` along the exact closest inter-part atom normal to hit `target_gap_a` (`3.40 Å`).
    pub fn visual_snap_part_to_clearance(
        &mut self,
        part_id: u16,
        target_gap_a: f64,
    ) -> Result<(String, String), String> {
        let Some((pa, pb, dist)) = self.compute_part_closest_interpart_pair(part_id, false) else {
            return Err(
                "Need at least two visible parts to snap inter-part van der Waals clearance."
                    .to_string(),
            );
        };
        let sep = pa - pb;
        let dir = if sep.length_squared() > 1.0e-6 {
            sep.normalize()
        } else {
            Vec3::X
        };
        let shift = (target_gap_a - dist).clamp(-25.0, 25.0);
        if shift.abs() < 0.02 {
            self.playbook_optimized = true;
            let toml = self
                .active_recipe
                .as_ref()
                .and_then(|r| r.to_toml_string().ok())
                .unwrap_or_default();
            return Ok((
                format!(
                    "Part already at ideal {:.2} Å ({:.3} nm) clearance",
                    dist,
                    dist * 0.1
                ),
                toml,
            ));
        }
        let delta = [
            f64::from(dir.x) * shift,
            f64::from(dir.y) * shift,
            f64::from(dir.z) * shift,
        ];
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            for a in &mut self.assembly.atoms {
                if a.part_id == part_id {
                    a.pos[0] += delta[0];
                    a.pos[1] += delta[1];
                    a.pos[2] += delta[2];
                }
            }
            let d_vec = DVec3::from_array(delta);
            for mate in &mut self.assembly.mates {
                match mate {
                    KinematicMate::Revolute {
                        part_id: mp,
                        axis_origin,
                        ..
                    }
                    | KinematicMate::Helical {
                        part_id: mp,
                        axis_origin,
                        ..
                    } if *mp == part_id => {
                        *axis_origin += d_vec;
                    }
                    _ => {}
                }
            }
            self.playbook_optimized = true;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((
                format!(
                    "Snapped part clearance {:.2} Å → {:.2} Å (Δ {:.2} Å)",
                    dist, target_gap_a, shift
                ),
                String::new(),
            ));
        }
        let res = self
            .require_editable_recipe_mut("Snap part clearance")
            .and_then(|rec| {
                recipe_translate_part(rec, usize::from(part_id), delta)?;
                rec.to_toml_string().map_err(|e| e.to_string())
            });
        match res {
            Ok(toml) => {
                self.playbook_optimized = true;
                self.request_rebuild_preserving_undo(false);
                Ok((
                    format!(
                        "Snapped part clearance {:.2} Å → {:.2} Å (Δ {:.2} Å)",
                        dist, target_gap_a, shift
                    ),
                    toml,
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Submits an off-thread 1D or 2D Parametric Design-Space Sweep (with online GP surrogate &
    /// Bayesian Expected Improvement, or uniform grid opt-out).
    pub fn request_design_sweep(
        &mut self,
        axes: Vec<eutactic_cad::DesignAxis>,
        config: eutactic_cad::DesignSweepConfig,
    ) {
        let Some(rec) = self.active_recipe.clone() else {
            self.pending_toast = Some((
                true,
                "Fork the preset as an editable recipe to run a Parametric Design Sweep."
                    .to_string(),
            ));
            return;
        };
        let delta = self.selected_delta();
        self.playbook_optimized = true;
        self.worker.submit_design_sweep(rec, axes, config, delta);
    }

    /// Evaluates one additional exact design point (`+1 Bayes Step` or clicked 2D heatmap cell)
    /// and refits the online GP surrogate without losing prior observations.
    pub fn request_design_sweep_append_point(
        &mut self,
        coords: Vec<f64>,
        provenance: eutactic_cad::SampleProvenance,
    ) {
        let Some(rec) = self.active_recipe.clone() else {
            return;
        };
        let Some(report) = self.design_sweep.clone() else {
            return;
        };
        let delta = self.selected_delta();
        self.playbook_optimized = true;
        self.worker
            .submit_design_sweep_append_point(rec, report, coords, provenance, delta);
    }

    /// Fast real-time minimum inter-part atomic clearance (`Å`) between the currently dragged part
    /// and all other visible parts, using AABB overlap culling so dragging stays locked at 60–120 fps.
    #[must_use]
    pub fn compute_dragged_part_min_clearance(&self) -> Option<f64> {
        if self.assembly.parts.len() < 2 {
            return None;
        }
        let pid = self.gizmo_drag_part_id;
        let rot = Quat::from_euler(
            glam::EulerRot::XYZ,
            self.gizmo_drag_angle_deg.x.to_radians(),
            self.gizmo_drag_angle_deg.y.to_radians(),
            self.gizmo_drag_angle_deg.z.to_radians(),
        );
        let o = self.gizmo_drag_origin;
        let delta = self.gizmo_drag_delta_a;
        let posed = self.assembly.posed_positions();

        let mut moved_pts: Vec<Vec3> = Vec::new();
        let mut moved_min = Vec3::splat(f32::INFINITY);
        let mut moved_max = Vec3::splat(f32::NEG_INFINITY);
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                let tp = rot * (pf - o) + o + delta;
                moved_min = moved_min.min(tp);
                moved_max = moved_max.max(tp);
                moved_pts.push(tp);
            }
        }
        if moved_pts.is_empty() {
            return None;
        }
        let pad = Vec3::splat(6.5);
        let box_min = moved_min - pad;
        let box_max = moved_max + pad;

        let mut other_pts: Vec<Vec3> = Vec::new();
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id != pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                if pf.cmpge(box_min).all() && pf.cmple(box_max).all() {
                    other_pts.push(pf);
                }
            }
        }
        if other_pts.is_empty() {
            return Some(6.5);
        }
        // Stride-cap very dense multi-part assemblies so drag HUD stays < 0.5 ms per frame.
        let step_m = (moved_pts.len() / 600).max(1);
        let step_o = (other_pts.len() / 600).max(1);
        let mut min_d2 = f32::INFINITY;
        for &mp in moved_pts.iter().step_by(step_m) {
            for &op in other_pts.iter().step_by(step_o) {
                let d2 = mp.distance_squared(op);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
        min_d2.is_finite().then(|| f64::from(min_d2.sqrt()))
    }

    /// Reads and loads a declarative recipe from disk, enabling live file watching.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_recipe_from_path(
        &mut self,
        path: PathBuf,
        refit: bool,
    ) -> Result<AssemblyRecipe, String> {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
        self.recipe_live_watch = true;
        self.load_recipe_text(&text, Some(path), refit)
    }

    /// Applies coordinate snapshot `frame_idx` from the active trajectory onto the 3D assembly
    /// and updates per-frame dynamic covalent bond inference when enabled.
    pub fn apply_trajectory_frame(&mut self, frame_idx: usize) {
        let Some(ref traj) = self.trajectory else {
            return;
        };
        if traj.frames.is_empty() {
            return;
        }
        let clamped = frame_idx.min(traj.frames.len() - 1);
        self.traj_frame = clamped;
        if let Some(frame) = traj.frames.get(clamped)
            && frame.positions.len() == self.assembly.atoms.len()
        {
            for (atom, p) in self.assembly.atoms.iter_mut().zip(frame.positions.iter()) {
                atom.pos = [p.x, p.y, p.z];
            }
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            for mate in &mut self.assembly.mates {
                mate.set_scalar(0.0);
            }
            self.refresh_dynamic_bonds_for_active_frame();
            // Update live per-frame rotation and inter-gear contact telemetry.
            let (mate_rots, contact_gap) = if let Some(ref traj) = self.trajectory
                && let Some(frame) = traj.frames.get(clamped)
            {
                let part_ids: Vec<u16> = self.assembly.atoms.iter().map(|a| a.part_id).collect();
                let rots = self
                    .assembly
                    .mates
                    .iter()
                    .filter_map(|m| {
                        if let eutactic_core::KinematicMate::Revolute {
                            name,
                            part_id,
                            axis_origin,
                            axis_dir,
                            ..
                        } = m
                        {
                            let deg = measure_part_rotation_deg(
                                &traj.frames[..=clamped],
                                &part_ids,
                                *part_id,
                                axis_origin.to_array(),
                                axis_dir.to_array(),
                            );
                            let short = name
                                .split_whitespace()
                                .take(2)
                                .collect::<Vec<_>>()
                                .join(" ");
                            Some((short, deg))
                        } else {
                            None
                        }
                    })
                    .collect();
                let gap = self.assembly.mate_couplings.first().and_then(|c| {
                    let pa = self.assembly.mates.get(c.driver_mate_idx)?.part_id();
                    let pb = self.assembly.mates.get(c.follower_mate_idx)?.part_id();
                    eutactic_phys::measure_frame_min_inter_part_gap_a(
                        &frame.positions,
                        &part_ids,
                        pa,
                        pb,
                    )
                });
                (rots, gap)
            } else {
                (Vec::new(), None)
            };
            self.traj_frame_mate_rotations = mate_rots;
            self.traj_frame_contact_gap_a = contact_gap;
            self.gpu_dirty = true;
        }
    }

    /// Recomputes dynamic covalent bonds and frame-0 bond diff for the active trajectory frame.
    pub fn refresh_dynamic_bonds_for_active_frame(&mut self) {
        if !self.dynamic_bonds_enabled
            || self.assembly.atoms.len() > 20_000
            || (self.view.render_style == RenderStyle::SpaceFilling
                && self.assembly.atoms.len() > 4_000)
        {
            self.frame_dynamic_bonds.clear();
            self.frame_bond_diff = None;
            return;
        }
        let Some(ref traj) = self.trajectory else {
            self.frame_dynamic_bonds.clear();
            self.frame_bond_diff = None;
            return;
        };
        let elements: Vec<Element> = self.assembly.atoms.iter().map(|a| a.element).collect();
        if self.ref_dynamic_bonds.is_empty()
            && let Some(f0) = traj.frames.first()
            && f0.positions.len() == elements.len()
        {
            self.ref_dynamic_bonds =
                infer_dynamic_bonds(&elements, &f0.positions, DEFAULT_DYNAMIC_BOND_SCALE);
        }
        if let Some(frame) = traj.frames.get(self.traj_frame)
            && frame.positions.len() == elements.len()
        {
            let cur = infer_dynamic_bonds(&elements, &frame.positions, DEFAULT_DYNAMIC_BOND_SCALE);
            self.frame_bond_diff = Some(diff_dynamic_bonds(&self.ref_dynamic_bonds, &cur));
            self.frame_dynamic_bonds = cur;
        }
    }
}

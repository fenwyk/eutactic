//! Viewport interaction controllers, clipboard/cluster operations, and 3D Box/Shape Fill
//! execution for [`WorkbenchState`] and [`WorkbenchUi`].

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use eutactic_cad::{
    NewMachineTemplate, RecipeGeometry, ShapeFillMode, ShapeFillSpec,
    materialize_shape_fill_standalone, recipe_add_shape_fill_part, recipe_carve_shape_from_part,
};
use eutactic_core::{
    Aabb, Assembly, AtomicEditOp, BuildBudget, DrcConfig, GhostValenceSite, Hybridization,
    NanomechMotif, PartMeta, Passivant, apply_atomic_edit, connected_component_atoms,
    predict_ghost_sites, run_drc,
};
use eutactic_phys::settle_local_patch_with_warmstart;
use glam::{DVec3, Vec3};

use crate::freehand_author::shape_passivant_to_index;
use crate::preferences::WorkspaceProfile;
use crate::recipe_editor::RecipeCompileStatus;
use crate::renderer::{
    FreehandGhostOverlay, RenderStyle, ShapeFillHandle, ShapeFillOverlay, TransformGizmoMode,
};
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi};

impl WorkbenchState {
    /// Returns the live 3D Freehand Draw ghost preview overlay when `Draw (A)` is active.
    #[must_use]
    pub fn active_freehand_ghost_overlay(&self) -> Option<FreehandGhostOverlay> {
        if self.transform_gizmo_mode != TransformGizmoMode::Draw
            || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
        {
            return None;
        }
        let camera_eye = self
            .renderer
            .as_ref()
            .map_or(Vec3::new(0.0, 0.0, 20.0), |r| r.camera.eye());
        self.authoring
            .build_ghost_overlay(&self.assembly, camera_eye)
    }

    /// Returns the live 3D Box / Cylinder / Sphere wireframe overlay when `ShapeFill (B)` is active.
    #[must_use]
    pub fn active_shape_fill_overlay(&self) -> Option<ShapeFillOverlay> {
        if self.transform_gizmo_mode != TransformGizmoMode::ShapeFill
            || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
        {
            return None;
        }
        Some(self.authoring.build_shape_overlay())
    }

    /// Smoothly frames the union of existing assembly atoms and the active 3D `ShapeFill`
    /// wireframe while preserving the user's current camera orbit angles (`yaw` / `pitch`).
    pub fn frame_shape_fill_in_view(&mut self) {
        let Some(r) = self.renderer.as_mut() else {
            return;
        };
        let c = DVec3::from_array(self.authoring.shape_spec.center_a);
        let h = DVec3::new(
            self.authoring.shape_spec.half_extents_a[0].abs().max(1.5),
            self.authoring.shape_spec.half_extents_a[1].abs().max(1.5),
            self.authoring.shape_spec.half_extents_a[2].abs().max(1.5),
        );
        let rot = self.authoring.shape_spec.rotation_quat();
        let pad = DVec3::splat(2.5);
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let corner = c + rot * DVec3::new(sx * h.x, sy * h.y, sz * h.z);
                    min_p = min_p.min(corner - pad);
                    max_p = max_p.max(corner + pad);
                }
            }
        }
        for p in self.assembly.posed_positions() {
            min_p = min_p.min(p - DVec3::splat(1.8));
            max_p = max_p.max(p + DVec3::splat(1.8));
        }
        r.camera.frame_bounds_preserving_angles(Aabb {
            min: min_p,
            max: max_p,
        });
        self.gpu_dirty = true;
    }

    /// Updates hover ghost previews in `Draw (A)` and handle highlights in `ShapeFill (B)`.
    /// Returns `true` when the visual overlay changed and needs a HUD/GPU refresh.
    pub fn update_authoring_hover(&mut self, u: f32, v: f32) -> bool {
        if self.active_mode != WorkbenchMode::Design || self.factory_scene_mounted {
            return false;
        }
        match self.transform_gizmo_mode {
            TransformGizmoMode::Draw => {
                let picked = self
                    .renderer
                    .as_ref()
                    .and_then(|r| r.pick_atom_at_uv(u, v, self.view));
                let mut next_ghost: Option<GhostValenceSite> = None;
                let mut next_plane: Option<Vec3> = None;
                if self.authoring.draw_erase_mode {
                    // Erase mode shows a crimson reticle around the hovered atom instead of a growth ghost.
                } else if let Some(atom_idx) = picked {
                    let candidates = predict_ghost_sites(
                        &self.assembly,
                        atom_idx,
                        self.authoring.draw_element,
                        self.authoring.draw_bond_order,
                    );
                    if !candidates.is_empty() {
                        next_ghost = self.pick_best_ghost_site(u, v, &candidates);
                    }
                } else {
                    next_plane = self.project_uv_to_working_plane(u, v);
                }
                let changed = self.authoring.hovered_atom != picked
                    || self.authoring.hovered_ghost_site != next_ghost
                    || self.authoring.plane_ghost_pos != next_plane;
                if changed {
                    self.authoring.hovered_atom = picked;
                    self.authoring.hovered_ghost_site = next_ghost;
                    self.authoring.plane_ghost_pos = next_plane;
                    self.gpu_dirty = true;
                }
                changed
            }
            TransformGizmoMode::ShapeFill => {
                let overlay = self.authoring.build_shape_overlay();
                let hit = self
                    .renderer
                    .as_ref()
                    .and_then(|r| r.pick_shape_fill_handle(u, v, &overlay));
                if hit != self.authoring.shape_active_handle {
                    self.authoring.shape_active_handle = hit;
                    self.gpu_dirty = true;
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Attempts to begin a viewport authoring drag (`BoxSelect`, `ShapeFill` handle drag, or
    /// `Draw` atom-to-atom bond drag). Returns `true` when pointer capture is claimed by the tool.
    pub fn try_begin_authoring_drag(
        &mut self,
        u: f32,
        v: f32,
        local_x: f32,
        local_y: f32,
        shift: bool,
    ) -> bool {
        if self.active_mode != WorkbenchMode::Design || self.factory_scene_mounted {
            return false;
        }
        match self.transform_gizmo_mode {
            TransformGizmoMode::BoxSelect => {
                self.authoring.marquee_dragging = true;
                self.authoring.marquee_start_px = [local_x, local_y];
                self.authoring.marquee_cur_px = [local_x, local_y];
                self.authoring.marquee_start_uv = [u, v];
                self.authoring.marquee_cur_uv = [u, v];
                self.authoring.marquee_additive = shift;
                true
            }
            TransformGizmoMode::ShapeFill => {
                let overlay = self.authoring.build_shape_overlay();
                if let Some(handle) = self
                    .renderer
                    .as_ref()
                    .and_then(|r| r.pick_shape_fill_handle(u, v, &overlay))
                {
                    self.authoring.shape_active_handle = Some(handle);
                    self.authoring.shape_dragging = true;
                    self.authoring.shape_drag_last_uv = [u, v];
                    self.gpu_dirty = true;
                    return true;
                }
                // Shift+Drag in Box Fill mode sketches a brand-new box footprint under the cursor!
                if shift && let Some(anchor) = self.project_uv_to_working_plane(u, v) {
                    self.authoring.shape_sketching = true;
                    self.authoring.shape_sketch_anchor = anchor;
                    self.authoring.shape_spec.center_a = [
                        f64::from(anchor.x),
                        f64::from(anchor.y),
                        f64::from(anchor.z),
                    ];
                    self.authoring.shape_spec.half_extents_a = [2.5, 2.5, 4.5];
                    self.gpu_dirty = true;
                    return true;
                }
                false
            }
            TransformGizmoMode::Draw => {
                if let Some(atom_idx) = self
                    .renderer
                    .as_ref()
                    .and_then(|r| r.pick_atom_at_uv(u, v, self.view))
                {
                    self.authoring.draw_drag_from_atom = Some(atom_idx);
                    self.authoring.hovered_atom = Some(atom_idx);
                    self.authoring.draw_drag_cursor_world = self.project_uv_to_working_plane(u, v);
                    self.gpu_dirty = true;
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Advances an active authoring drag (`BoxSelect` marquee, `ShapeFill` handle/ring/sketch, or
    /// `Draw` atom-to-atom bond drag). Returns `true` if handled.
    pub fn update_authoring_drag(
        &mut self,
        u: f32,
        v: f32,
        local_x: f32,
        local_y: f32,
        dx_px: f32,
    ) -> bool {
        if self.authoring.marquee_dragging {
            self.authoring.marquee_cur_px = [local_x, local_y];
            self.authoring.marquee_cur_uv = [u, v];
            return true;
        }
        if self.authoring.shape_dragging {
            let Some(handle) = self.authoring.shape_active_handle else {
                return false;
            };
            let [u0, v0] = self.authoring.shape_drag_last_uv;
            self.authoring.shape_drag_last_uv = [u, v];
            let c = Vec3::new(
                self.authoring.shape_spec.center_a[0] as f32,
                self.authoring.shape_spec.center_a[1] as f32,
                self.authoring.shape_spec.center_a[2] as f32,
            );
            let q_d = self.authoring.shape_spec.rotation_quat();
            let q_f = glam::Quat::from_xyzw(q_d.x as f32, q_d.y as f32, q_d.z as f32, q_d.w as f32)
                .normalize();
            if handle == ShapeFillHandle::Center {
                if let Some(r) = self.renderer.as_ref() {
                    let aspect = r.viewport_aspect();
                    if let (Some(p0), Some(p1)) = (
                        r.camera.ray_plane_intersection_at_uv(u0, v0, aspect, c),
                        r.camera.ray_plane_intersection_at_uv(u, v, aspect, c),
                    ) {
                        let d = p1 - p0;
                        self.authoring.shape_spec.center_a[0] += f64::from(d.x);
                        self.authoring.shape_spec.center_a[1] += f64::from(d.y);
                        self.authoring.shape_spec.center_a[2] += f64::from(d.z);
                        self.gpu_dirty = true;
                    }
                }
            } else if let Some(local_axis_f) = handle.rotation_axis_local() {
                let world_axis_f = (q_f * local_axis_f).normalize_or(local_axis_f);
                let d_deg = self.renderer.as_ref().map_or(dx_px * 0.45, |r| {
                    r.gizmo_ring_drag_angle_deg(u0, v0, u, v, dx_px, c, world_axis_f)
                });
                if d_deg.abs() > 1.0e-4 {
                    let local_axis_d = DVec3::new(
                        f64::from(local_axis_f.x),
                        f64::from(local_axis_f.y),
                        f64::from(local_axis_f.z),
                    );
                    let q_next = q_d
                        * glam::DQuat::from_axis_angle(local_axis_d, f64::from(d_deg).to_radians());
                    self.authoring.shape_spec.set_rotation_quat(q_next);
                    self.gpu_dirty = true;
                }
            } else if let Some(local_dir) = handle.outward_dir() {
                let (axis_idx, local_axis_f, outward_sign) = if local_dir.x.abs() > 0.5 {
                    (0usize, Vec3::X, local_dir.x.signum() as f64)
                } else if local_dir.y.abs() > 0.5 {
                    (1usize, Vec3::Y, local_dir.y.signum() as f64)
                } else {
                    (2usize, Vec3::Z, local_dir.z.signum() as f64)
                };
                let world_axis_f = (q_f * local_axis_f).normalize_or(local_axis_f);
                let world_axis_d = (q_d
                    * DVec3::new(
                        f64::from(local_axis_f.x),
                        f64::from(local_axis_f.y),
                        f64::from(local_axis_f.z),
                    ))
                .normalize_or(DVec3::Z);
                let signed_axis_delta = self.renderer.as_ref().map_or(0.0, |r| {
                    r.gizmo_dir_drag_delta_a(u0, v0, u, v, c, world_axis_f)
                });
                let expand = f64::from(signed_axis_delta) * outward_sign;
                match self.authoring.shape_spec.kind {
                    eutactic_cad::ShapeFillKind::Box => {
                        let old_h = self.authoring.shape_spec.half_extents_a[axis_idx];
                        let new_h = (old_h + expand * 0.5).clamp(1.5, 60.0);
                        let actual_delta = new_h - old_h;
                        self.authoring.shape_spec.half_extents_a[axis_idx] = new_h;
                        let shift = world_axis_d * (actual_delta * outward_sign);
                        self.authoring.shape_spec.center_a[0] += shift.x;
                        self.authoring.shape_spec.center_a[1] += shift.y;
                        self.authoring.shape_spec.center_a[2] += shift.z;
                    }
                    eutactic_cad::ShapeFillKind::Cylinder => {
                        if axis_idx == 2 {
                            let old_h = self.authoring.shape_spec.half_extents_a[2];
                            let new_h = (old_h + expand * 0.5).clamp(1.5, 60.0);
                            let actual_delta = new_h - old_h;
                            self.authoring.shape_spec.half_extents_a[2] = new_h;
                            let shift = world_axis_d * (actual_delta * outward_sign);
                            self.authoring.shape_spec.center_a[0] += shift.x;
                            self.authoring.shape_spec.center_a[1] += shift.y;
                            self.authoring.shape_spec.center_a[2] += shift.z;
                        } else {
                            let new_r = (self.authoring.shape_spec.half_extents_a[0]
                                .max(self.authoring.shape_spec.half_extents_a[1])
                                + expand)
                                .clamp(2.0, 50.0);
                            self.authoring.shape_spec.half_extents_a[0] = new_r;
                            self.authoring.shape_spec.half_extents_a[1] = new_r;
                        }
                    }
                    eutactic_cad::ShapeFillKind::Sphere => {
                        let cur_r = self.authoring.shape_spec.half_extents_a[0]
                            .max(self.authoring.shape_spec.half_extents_a[1])
                            .max(self.authoring.shape_spec.half_extents_a[2]);
                        let new_r = (cur_r + expand).clamp(2.0, 45.0);
                        self.authoring.shape_spec.half_extents_a = [new_r, new_r, new_r];
                    }
                }
                self.gpu_dirty = true;
            }
            return true;
        }
        if self.authoring.shape_sketching {
            if let Some(cur) = self.project_uv_to_working_plane(u, v) {
                let a = self.authoring.shape_sketch_anchor;
                let mid = (a + cur) * 0.5;
                let diff = (cur - a).abs() * 0.5;
                self.authoring.shape_spec.center_a =
                    [f64::from(mid.x), f64::from(mid.y), f64::from(mid.z)];
                self.authoring.shape_spec.half_extents_a = [
                    f64::from(diff.x).clamp(2.0, 50.0),
                    f64::from(diff.y).clamp(2.0, 50.0),
                    f64::from(diff.z).clamp(3.0, 50.0),
                ];
                self.gpu_dirty = true;
            }
            return true;
        }
        if self.authoring.draw_drag_from_atom.is_some() {
            let hovered = self
                .renderer
                .as_ref()
                .and_then(|r| r.pick_atom_at_uv(u, v, self.view));
            self.authoring.hovered_atom = hovered;
            self.authoring.draw_drag_cursor_world = self.project_uv_to_working_plane(u, v);
            self.gpu_dirty = true;
            return true;
        }
        false
    }

    /// Completes an active authoring click or drag (`Draw`, `ShapeFill`, or `BoxSelect`).
    /// Returns `Some(toast_message)` when the event was consumed by an authoring tool.
    pub fn finish_authoring_interaction(
        &mut self,
        u: f32,
        v: f32,
        was_click: bool,
        is_double_click: bool,
        alt_erase: bool,
    ) -> Option<String> {
        // 1. Box / Marquee Selection completion
        if self.authoring.marquee_dragging {
            self.authoring.marquee_dragging = false;
            let [u0, v0] = self.authoring.marquee_start_uv;
            let [u1, v1] = self.authoring.marquee_cur_uv;
            let additive = self.authoring.marquee_additive;
            if !was_click {
                let hits = self.renderer.as_ref().map_or_else(Vec::new, |r| {
                    r.pick_atoms_in_marquee(u0, v0, u1, v1, self.view)
                });
                let combine = if additive {
                    eutactic_core::SelectionCombineMode::Add
                } else {
                    self.selection_combine_mode
                };
                let cur = self.active_edit_atoms();
                self.caliper_atoms.clear();
                self.view.caliper_atoms = [None; 4];
                self.batch_selected_atoms = eutactic_core::combine_selections(
                    combine,
                    &cur,
                    &hits,
                    self.assembly.atoms.len(),
                );
                self.view.selected_atom = self.batch_selected_atoms.first().copied();
                self.gpu_dirty = true;
                let count = self.batch_selected_atoms.len();
                return Some(if count == 0 {
                    "Cleared selection.".to_string()
                } else {
                    format!("{} selection: {} atom(s).", combine.display_name(), count)
                });
            }
            // Click in BoxSelect mode: double-click selects connected molecule, single-click selects atom.
            let picked = self
                .renderer
                .as_ref()
                .and_then(|r| r.pick_atom_at_uv(u, v, self.view));
            if let Some(atom_idx) = picked {
                if is_double_click {
                    let comp = connected_component_atoms(&self.assembly, atom_idx);
                    let n = comp.len();
                    self.batch_selected_atoms = comp;
                    self.view.selected_atom = Some(atom_idx);
                    self.gpu_dirty = true;
                    return Some(format!("Selected connected molecule ({n} atoms)."));
                }
                self.select_atom_for_caliper(Some(atom_idx), additive);
                return Some(format!("Selected atom #{}.", atom_idx + 1));
            }
            self.batch_selected_atoms.clear();
            self.view.selected_atom = None;
            self.gpu_dirty = true;
            return Some("Cleared selection.".to_string());
        }

        // 2. 3D Box / Shape Fill handle, rotation ring, or sketch drag completion
        if self.authoring.shape_dragging || self.authoring.shape_sketching {
            let was_rot = self
                .authoring
                .shape_active_handle
                .is_some_and(ShapeFillHandle::is_rotation_ring);
            self.authoring.shape_dragging = false;
            self.authoring.shape_sketching = false;
            if was_rot {
                // Softly snap angles within 2.0° of crisp 45° multiples (0°, ±45°, ±90°, ±135°,
                // ±180°) and round others to 0.5° so exact orthogonal alignments are effortless.
                for deg in &mut self.authoring.shape_spec.rotation_deg {
                    let nearest_45 = (*deg / 45.0).round() * 45.0;
                    if (*deg - nearest_45).abs() <= 2.0 {
                        *deg = if nearest_45.abs() < 1.0e-6 {
                            0.0
                        } else if nearest_45 <= -180.0 {
                            180.0
                        } else {
                            nearest_45
                        };
                    } else {
                        let r = (*deg * 2.0).round() * 0.5;
                        *deg = if r.abs() < 1.0e-6 { 0.0 } else { r };
                    }
                }
                self.gpu_dirty = true;
                let r = self.authoring.shape_spec.rotation_deg;
                return Some(format!(
                    "Rotated {} wireframe ({:.0}°, {:.0}°, {:.0}°).",
                    self.authoring.shape_spec.kind.display_name(),
                    r[0],
                    r[1],
                    r[2],
                ));
            }
            // Snap half-extents cleanly to 0.5 Å increments for crisp crystal alignment.
            for h in &mut self.authoring.shape_spec.half_extents_a {
                *h = (*h * 2.0).round() * 0.5;
            }
            self.gpu_dirty = true;
            return Some(format!(
                "Resized {} wireframe (~{} atoms).",
                self.authoring.shape_spec.kind.display_name(),
                self.authoring.shape_spec.estimate_atoms()
            ));
        }

        // 3. Freehand Draw (A) click or atom-to-atom bond drag completion
        if self.transform_gizmo_mode == TransformGizmoMode::Draw {
            let drag_src = self.authoring.draw_drag_from_atom.take();
            self.authoring.draw_drag_cursor_world = None;
            let erase_active = self.authoring.draw_erase_mode || alt_erase;

            if !was_click {
                // Dragged from atom A to atom B -> remove bond in Erase mode, or create/cycle bond!
                if let Some(src_idx) = drag_src {
                    let dst_opt = self
                        .renderer
                        .as_ref()
                        .and_then(|r| r.pick_atom_at_uv(u, v, self.view));
                    if let Some(dst_idx) = dst_opt
                        && dst_idx != src_idx
                    {
                        let already_bonded = self
                            .assembly
                            .atoms
                            .get(src_idx)
                            .is_some_and(|a| a.bonds.iter().any(|b| b.target() == dst_idx));
                        if erase_active {
                            if already_bonded {
                                let sum = self.apply_direct_edit(&AtomicEditOp::RemoveBond {
                                    a: src_idx,
                                    b: dst_idx,
                                });
                                self.authoring.has_freehand_edits = true;
                                self.sync_inline_freehand_recipe_if_applicable();
                                return Some(sum.description);
                            }
                            return Some(
                                "No covalent bond between those atoms to erase.".to_string(),
                            );
                        }
                        let op = if already_bonded {
                            AtomicEditOp::CycleBondOrder {
                                a: src_idx,
                                b: dst_idx,
                            }
                        } else {
                            AtomicEditOp::AddBond {
                                a: src_idx,
                                b: dst_idx,
                                order: self.authoring.draw_bond_order,
                            }
                        };
                        let sum = self.apply_direct_edit(&op);
                        self.authoring.has_freehand_edits = true;
                        self.sync_inline_freehand_recipe_if_applicable();
                        return Some(sum.description);
                    }
                }
                return None;
            }

            // Erase mode (or Option+Click): delete the clicked atom immediately!
            if erase_active {
                let target_idx = drag_src.or_else(|| {
                    self.renderer
                        .as_ref()
                        .and_then(|r| r.pick_atom_at_uv(u, v, self.view))
                });
                if let Some(idx) = target_idx {
                    let sum = self.apply_direct_edit(&AtomicEditOp::DeleteAtoms {
                        atom_indices: vec![idx],
                    });
                    self.authoring.hovered_atom = None;
                    self.authoring.hovered_ghost_site = None;
                    self.authoring.has_freehand_edits = true;
                    self.sync_inline_freehand_recipe_if_applicable();
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.gpu_dirty = true;
                    return Some(sum.description);
                }
                return None;
            }

            // Armed Quick Fragment Stamp: clicking any atom/H in Draw mode grafts that fragment!
            if let Some(stamp) = self.authoring.draw_fragment_stamp {
                let picked = drag_src.or_else(|| {
                    self.renderer
                        .as_ref()
                        .and_then(|r| r.pick_atom_at_uv(u, v, self.view))
                });
                if let Some(atom_idx) = picked {
                    let target_idx = self.resolve_fragment_graft_target(atom_idx);
                    match self.graft_motif_and_settle(
                        target_idx,
                        stamp,
                        0.0,
                        self.authoring.auto_relax,
                    ) {
                        Ok(msg) => {
                            self.authoring.has_freehand_edits = true;
                            self.sync_inline_freehand_recipe_if_applicable();
                            return Some(msg);
                        }
                        Err(err) => return Some(err),
                    }
                }
            }

            // Clean click in Freehand Draw mode: grow from hovered atom/H, or drop in empty space!
            let elem = self.authoring.draw_element;
            let order = self.authoring.draw_bond_order;
            let auto_h = self.authoring.auto_passivate_h;
            let auto_relax = self.authoring.auto_relax;
            let picked = drag_src.or_else(|| {
                self.renderer
                    .as_ref()
                    .and_then(|r| r.pick_atom_at_uv(u, v, self.view))
            });

            let (focus_idx, desc) = if let Some(atom_idx) = picked {
                let candidates = predict_ghost_sites(&self.assembly, atom_idx, elem, order);
                let chosen = self.pick_best_ghost_site(u, v, &candidates);
                if let Some(site) = chosen {
                    if let Some(term_idx) = site.replace_terminal {
                        let sum = self.apply_direct_edit(&AtomicEditOp::ReplaceTerminalWithAtom {
                            terminal_idx: term_idx,
                            element: elem,
                            bond_order: order,
                            auto_passivate_h: auto_h,
                        });
                        (Some(term_idx), sum.description)
                    } else {
                        let pid = self
                            .assembly
                            .atoms
                            .get(site.host_idx)
                            .map_or(0, |a| a.part_id);
                        let new_idx = self.assembly.atoms.len();
                        let sum = self.apply_direct_edit(&AtomicEditOp::AddAtom {
                            pos: site.pos,
                            element: elem,
                            hybridization: Hybridization::Unassigned,
                            part_id: pid,
                            bond_to: Some((site.host_idx, order)),
                            auto_passivate_h: auto_h,
                        });
                        (Some(new_idx), sum.description)
                    }
                } else {
                    return Some(
                        "Clicked atom already has full valence; click an outer hydrogen or empty space."
                            .to_string(),
                    );
                }
            } else {
                let world_p = self.project_uv_to_working_plane(u, v)?;
                let pid = self
                    .selected_part
                    .or_else(|| self.assembly.parts.first().map(|p| p.id))
                    .unwrap_or(0);
                let new_idx = self.assembly.atoms.len();
                let sum = self.apply_direct_edit(&AtomicEditOp::AddAtom {
                    pos: DVec3::new(
                        f64::from(world_p.x),
                        f64::from(world_p.y),
                        f64::from(world_p.z),
                    ),
                    element: elem,
                    hybridization: Hybridization::Unassigned,
                    part_id: pid,
                    bond_to: None,
                    auto_passivate_h: auto_h,
                });
                (Some(new_idx), sum.description)
            };

            if let Some(idx) = focus_idx {
                self.view.selected_atom = Some(idx);
                if auto_relax && self.assembly.atoms.len() >= 2 {
                    let (delta, _) = self.active_delta_for_assembly(&self.assembly);
                    if let Ok(rep) = settle_local_patch_with_warmstart(
                        &self.assembly,
                        &[idx],
                        2,
                        48,
                        delta,
                        self.use_neural_fire_warmstart,
                    ) {
                        for (gi, pos) in rep.updates {
                            if let Some(a) = self.assembly.atoms.get_mut(gi) {
                                a.pos = [pos.x, pos.y, pos.z];
                            }
                        }
                        self.refresh_drc_bounded();
                    }
                }
            }
            self.authoring.has_freehand_edits = true;
            self.sync_inline_freehand_recipe_if_applicable();
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            return Some(desc);
        }

        None
    }

    /// Commits the active 3D Box / Cylinder / Sphere wireframe (`ShapeFill`) into the assembly
    /// (adding a parametric crystal part or carving a pocket from the selected part).
    pub fn commit_shape_fill(&mut self) -> Result<(String, Option<String>), String> {
        let spec = self.authoring.shape_spec.clone();
        let est = spec.estimate_atoms();
        let budget = BuildBudget::default();
        if est > budget.max_atoms {
            return Err(format!(
                "Estimated {est} atoms exceeds the safety limit of {} atoms; shrink the shape first.",
                budget.max_atoms
            ));
        }

        // Preserve any freehand edits made on an inline recipe part before mutating the recipe.
        self.sync_inline_freehand_recipe_if_applicable();

        if self.active_recipe.is_some() && !self.authoring.has_freehand_edits {
            self.push_undo_snapshot();
            let sel_idx = usize::from(
                self.selected_part
                    .or_else(|| self.assembly.parts.first().map(|p| p.id))
                    .unwrap_or(0),
            );
            let res = {
                let Some(ref mut rec) = self.active_recipe else {
                    return Err("No active recipe.".to_string());
                };
                if spec.mode == ShapeFillMode::CarveFromSelected {
                    recipe_carve_shape_from_part(rec, sel_idx, &spec)
                } else {
                    recipe_add_shape_fill_part(rec, &spec).map(|id| {
                        format!(
                            "Filled {} ({id}) with {} crystal.",
                            spec.kind.display_name(),
                            match spec.motif {
                                eutactic_cad::RecipeMotif::Silicon { .. } => "Silicon",
                                eutactic_cad::RecipeMotif::Sic3c { .. } => "3C-SiC",
                                eutactic_cad::RecipeMotif::Lonsdaleite => "Lonsdaleite",
                                _ => "Cubic Diamond",
                            }
                        )
                    })
                }
            };
            match res {
                Ok(desc) => {
                    let toml = self
                        .active_recipe
                        .as_ref()
                        .and_then(|r| r.to_toml_string().ok());
                    self.request_rebuild_preserving_undo(true);
                    return Ok((desc, toml));
                }
                Err(err) => {
                    let _ = self.undo_stack.pop();
                    let _ = self.recipe_undo_stack.pop();
                    return Err(err);
                }
            }
        }

        // Standalone / mixed freehand path: materialize or carve directly on `self.assembly`!
        if spec.mode == ShapeFillMode::CarveFromSelected {
            let vol = spec.to_volume_expr();
            let sel_pid = self
                .selected_part
                .or_else(|| self.assembly.parts.first().map(|p| p.id))
                .unwrap_or(0);
            let posed = self.assembly.posed_positions();
            let mut part_has_bonds = false;
            let to_delete: Vec<usize> = self
                .assembly
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(i, a)| {
                    if a.part_id != sel_pid {
                        return None;
                    }
                    if !a.bonds.is_empty() {
                        part_has_bonds = true;
                    }
                    posed.get(i).is_some_and(|&p| vol.contains(p)).then_some(i)
                })
                .collect();
            if to_delete.is_empty() {
                return Err(
                    "No atoms of the selected part lie inside the wireframe carve volume."
                        .to_string(),
                );
            }
            self.push_undo_snapshot();
            let del = apply_atomic_edit(
                &mut self.assembly,
                &AtomicEditOp::DeleteAtoms {
                    atom_indices: to_delete,
                },
            );
            // Clear stale selection indices invalidated by atom deletion.
            self.caliper_atoms.clear();
            self.batch_selected_atoms.clear();
            self.view.selected_atom = None;
            let mut passivated = false;
            if part_has_bonds {
                let passivant = match spec.passivant {
                    eutactic_cad::RecipePassivantKind::Fluorine => Passivant::Fluorine,
                    eutactic_cad::RecipePassivantKind::Chlorine => Passivant::Chlorine,
                    eutactic_cad::RecipePassivantKind::Bare => Passivant::BareActiveSite,
                    eutactic_cad::RecipePassivantKind::Hydrogen => Passivant::Hydrogen,
                };
                let _ = apply_atomic_edit(
                    &mut self.assembly,
                    &AtomicEditOp::RePassivatePart {
                        part_id: sel_pid,
                        passivant,
                    },
                );
                passivated = true;
            }
            self.refresh_drc_bounded();
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            let msg = if passivated {
                format!(
                    "Carved {} atom(s) and re-passivated cut surface.",
                    del.affected_atoms
                )
            } else {
                format!(
                    "Carved {} atom(s) (surface passivation skipped on unbonded bulk part).",
                    del.affected_atoms
                )
            };
            return Ok((msg, None));
        }

        let new_pid = self
            .assembly
            .parts
            .iter()
            .map(|p| p.id)
            .max()
            .map_or(0, |m| m.saturating_add(1));
        let part_name = format!(
            "{} {} {}",
            if spec.mode == ShapeFillMode::HollowShell {
                "Hollow"
            } else {
                "Filled"
            },
            spec.kind.display_name(),
            usize::from(new_pid) + 1
        );
        let built = materialize_shape_fill_standalone(&spec, new_pid, &part_name, &budget)
            .map_err(|e| e.to_string())?;
        let added_atoms = built.atoms.len();
        self.push_undo_snapshot();
        self.append_assembly_part(built);
        self.selected_part = Some(new_pid);
        self.is_standalone_assembly = true;
        self.refresh_drc_bounded();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.pending_refit = true;
        self.gpu_dirty = true;
        Ok((
            format!("Filled '{part_name}' (+{added_atoms} atoms)."),
            None,
        ))
    }

    /// Deletes the hovered atom (in `Draw` mode) or the current atom selection via `Backspace`/`Delete`.
    pub fn erase_hovered_or_selected_atoms(&mut self) -> Option<String> {
        let indices = if self.transform_gizmo_mode == TransformGizmoMode::Draw
            && let Some(hov) = self.authoring.hovered_atom
            && hov < self.assembly.atoms.len()
        {
            vec![hov]
        } else {
            self.active_edit_atoms()
        };
        if indices.is_empty() {
            return None;
        }
        let sum = self.apply_direct_edit(&AtomicEditOp::DeleteAtoms {
            atom_indices: indices,
        });
        self.batch_selected_atoms.clear();
        self.view.selected_atom = None;
        self.authoring.hovered_atom = None;
        self.authoring.hovered_ghost_site = None;
        self.authoring.has_freehand_edits = true;
        self.sync_inline_freehand_recipe_if_applicable();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        Some(sum.description)
    }

    /// Drops the active Freehand Draw element right at the origin (`0, 0, 0`), useful as a
    /// zero-friction starter button on an empty 0-atom canvas.
    pub fn drop_starter_atom_at_origin(&mut self) -> String {
        let elem = self.authoring.draw_element;
        let auto_h = self.authoring.auto_passivate_h;
        let pid = self
            .selected_part
            .or_else(|| self.assembly.parts.first().map(|p| p.id))
            .unwrap_or(0);
        let new_idx = self.assembly.atoms.len();
        let sum = self.apply_direct_edit(&AtomicEditOp::AddAtom {
            pos: DVec3::ZERO,
            element: elem,
            hybridization: Hybridization::Unassigned,
            part_id: pid,
            bond_to: None,
            auto_passivate_h: auto_h,
        });
        self.view.selected_atom = Some(new_idx);
        self.authoring.has_freehand_edits = true;
        self.sync_inline_freehand_recipe_if_applicable();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        sum.description
    }

    /// Resolves a user-clicked/selected atom into the best replaceable terminal passivant or
    /// open-valence host site for grafting a [`NanomechMotif`].
    fn resolve_fragment_graft_target(&self, preferred_idx: usize) -> usize {
        if let Some(atom) = self.assembly.atoms.get(preferred_idx) {
            let is_terminal_passivant = atom.bonds.len() == 1
                && matches!(
                    atom.element,
                    eutactic_core::Element::H
                        | eutactic_core::Element::F
                        | eutactic_core::Element::Cl
                );
            if is_terminal_passivant {
                return preferred_idx;
            }
            // If the user clicked a saturated heavy atom (like CH₄'s central C), automatically
            // pick one of its terminal passivant neighbors so 1-click stamping just works!
            for bond in &atom.bonds {
                let nb_idx = bond.target();
                if let Some(nb) = self.assembly.atoms.get(nb_idx)
                    && nb.bonds.len() == 1
                    && matches!(
                        nb.element,
                        eutactic_core::Element::H
                            | eutactic_core::Element::F
                            | eutactic_core::Element::Cl
                    )
                {
                    return nb_idx;
                }
            }
        }
        preferred_idx
    }

    /// Stamps a curated [`NanomechMotif`] building block in Simple Mode:
    /// - On an empty canvas: drops a starter carbon seed and grafts the fragment at the origin.
    /// - On an existing structure: grafts onto the selected atom (auto-resolving terminal `–H`
    ///   neighbors) or the first replaceable surface `–H`, and arms the stamp for repeat clicks.
    pub fn stamp_quick_fragment(&mut self, motif: NanomechMotif) -> Result<String, String> {
        self.authoring.draw_erase_mode = false;
        self.authoring.draw_fragment_stamp = Some(motif);
        self.activate_transform_gizmo_mode(TransformGizmoMode::Draw);

        let started_empty = self.assembly.atoms.is_empty();
        let pre_undo_len = self.undo_stack.len();
        if started_empty {
            let _ = self.drop_starter_atom_at_origin();
        }

        let candidate_idx = self
            .view
            .selected_atom
            .or_else(|| {
                self.assembly.atoms.iter().position(|a| {
                    a.bonds.len() == 1
                        && matches!(
                            a.element,
                            eutactic_core::Element::H
                                | eutactic_core::Element::F
                                | eutactic_core::Element::Cl
                        )
                })
            })
            .or_else(|| (!self.assembly.atoms.is_empty()).then_some(0))
            .ok_or_else(|| "Unable to find a graft site for this fragment.".to_string())?;

        let target_idx = self.resolve_fragment_graft_target(candidate_idx);
        let msg = self.graft_motif_and_settle(target_idx, motif, 0.0, self.authoring.auto_relax)?;
        // Collapse the intermediate starter-seed snapshot so one ⌘Z returns directly to empty canvas.
        if started_empty
            && self.undo_stack.len() >= pre_undo_len + 2
            && self.recipe_undo_stack.len() == self.undo_stack.len()
        {
            let remove_idx = self.undo_stack.len() - 1;
            self.undo_stack.remove(remove_idx);
            self.recipe_undo_stack.remove(remove_idx);
        }
        self.authoring.has_freehand_edits = true;
        self.sync_inline_freehand_recipe_if_applicable();
        self.pending_refit = true;
        Ok(msg)
    }

    /// Starts a clean 0-atom freehand sandbox ready for click-to-drop atoms or 3D Box Fill.
    pub fn start_empty_freehand_canvas(&mut self) {
        self.push_undo_snapshot();
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.recipe_live_watch = false;
        self.recipe_error = None;
        self.is_standalone_assembly = true;
        self.last_import_filename = Some("Freehand Canvas".to_string());
        self.last_import_summary = None;
        self.assembly = Assembly::new("Freehand Canvas");
        self.drc = run_drc(&self.assembly, &DrcConfig::default());
        self.selected_part = None;
        self.view.selected_atom = None;
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.view.render_style = RenderStyle::BallAndStick;
        self.authoring.clear_transient();
        self.authoring.has_freehand_edits = true;
        self.transform_gizmo_mode = TransformGizmoMode::Draw;
        if let Some(r) = self.renderer.as_mut() {
            r.camera.target = Vec3::ZERO;
            r.camera.distance = 18.0;
            r.camera.yaw = 0.65;
            r.camera.pitch = 0.38;
        }
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.pending_refit = false;
        self.gpu_dirty = true;
    }

    /// Copies the currently selected atom(s) and their internal covalent bonds into the session clipboard.
    pub fn copy_selected_atoms_to_clipboard(&mut self) -> Option<String> {
        let indices = self.active_edit_atoms();
        if indices.is_empty() {
            return None;
        }
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        let mut seen: HashSet<usize> = HashSet::new();
        for idx in indices {
            if idx < self.assembly.atoms.len() && seen.insert(idx) {
                unique.push(idx);
            }
        }
        if unique.is_empty() {
            return None;
        }
        let mut old_to_new: HashMap<usize, usize> = HashMap::with_capacity(unique.len());
        for (new_i, &old_i) in unique.iter().enumerate() {
            old_to_new.insert(old_i, new_i);
        }
        let mut clip = Assembly::new("Clipboard Cluster");
        for &old_i in &unique {
            if let Some(src) = self.assembly.atoms.get(old_i) {
                let mut atom = src.clone();
                atom.bonds.clear();
                for b in &src.bonds {
                    if let Some(&mapped) = old_to_new.get(&b.target()) {
                        let _ = atom.add_bond(mapped, b.order());
                    }
                }
                clip.atoms.push(atom);
            }
        }
        let count = clip.atoms.len();
        self.authoring.clipboard_cluster = Some(clip);
        self.authoring.clipboard_paste_count = 0;
        Some(format!("Copied {count} atom(s) to clipboard."))
    }

    /// Pastes the clipboard atom cluster cleanly offset along camera-right and selects the pasted atoms.
    pub fn paste_clipboard_atoms(&mut self) -> Option<String> {
        let clip = self.authoring.clipboard_cluster.clone()?;
        if clip.atoms.is_empty() {
            return None;
        }
        self.authoring.clipboard_paste_count =
            self.authoring.clipboard_paste_count.saturating_add(1);
        let right = self
            .renderer
            .as_ref()
            .map_or(Vec3::X, |r| r.camera.basis().0);
        let step = 4.5 * (self.authoring.clipboard_paste_count as f64);
        let delta = DVec3::new(
            f64::from(right.x) * step,
            f64::from(right.y) * step,
            f64::from(right.z) * step,
        );
        self.push_undo_snapshot();
        let pid = self
            .selected_part
            .or_else(|| self.assembly.parts.first().map(|p| p.id))
            .unwrap_or(0);
        if !self.assembly.parts.iter().any(|p| p.id == pid) {
            self.assembly.parts.push(PartMeta {
                id: pid,
                name: "Freehand Sketch".to_string(),
                material_summary: "Custom".to_string(),
                visible: true,
                frozen: false,
            });
        }
        let base_idx = self.assembly.atoms.len();
        let mut next_uid = self
            .assembly
            .atoms
            .iter()
            .map(|a| a.stable_id)
            .max()
            .unwrap_or(0)
            .max(self.assembly.next_stable_id)
            .saturating_add(1);
        for src in &clip.atoms {
            let mut atom = src.clone();
            atom.pos[0] += delta.x;
            atom.pos[1] += delta.y;
            atom.pos[2] += delta.z;
            atom.part_id = pid;
            atom.stable_id = next_uid;
            next_uid = next_uid.saturating_add(1);
            let remapped: Vec<(usize, eutactic_core::BondOrder)> = atom
                .bonds
                .iter()
                .map(|b| (base_idx + b.target(), b.order()))
                .collect();
            atom.bonds.clear();
            for (nb, ord) in remapped {
                let _ = atom.add_bond(nb, ord);
            }
            self.assembly.atoms.push(atom);
        }
        self.assembly.next_stable_id = next_uid;
        let count = clip.atoms.len();
        self.batch_selected_atoms = (base_idx..(base_idx + count)).collect();
        self.view.selected_atom = Some(base_idx);
        self.authoring.has_freehand_edits = true;
        self.sync_inline_freehand_recipe_if_applicable();
        self.refresh_drc_bounded();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.pending_refit = true;
        self.gpu_dirty = true;
        Some(format!("Pasted {count} atom(s)."))
    }

    /// Duplicates the currently selected atoms in-place with a clean offset along camera-right.
    pub fn duplicate_selected_atoms(&mut self) -> Option<String> {
        let indices = self.active_edit_atoms();
        if indices.is_empty() {
            return None;
        }
        let right = self
            .renderer
            .as_ref()
            .map_or(Vec3::X, |r| r.camera.basis().0);
        let delta = DVec3::new(
            f64::from(right.x) * 4.5,
            f64::from(right.y) * 4.5,
            f64::from(right.z) * 4.5,
        );
        let base_idx = self.assembly.atoms.len();
        let sum = self.apply_direct_edit(&AtomicEditOp::CloneAtoms {
            atom_indices: indices,
            delta_angstrom: delta,
            target_part_id: None,
        });
        if sum.affected_atoms > 0 {
            self.batch_selected_atoms = (base_idx..(base_idx + sum.affected_atoms)).collect();
            self.view.selected_atom = Some(base_idx);
            self.authoring.has_freehand_edits = true;
            self.sync_inline_freehand_recipe_if_applicable();
        }
        Some(sum.description)
    }

    /// Splits the currently selected atom cluster into its own independent subassembly part.
    pub fn split_selected_atoms_to_part(&mut self) -> Option<String> {
        let indices = self.active_edit_atoms();
        if indices.is_empty() {
            return None;
        }
        let next_num = self.assembly.parts.len() + 1;
        let sum = self.apply_direct_edit(&AtomicEditOp::SplitSelectionToPart {
            atom_indices: indices,
            part_name: format!("Custom Part {next_num}"),
        });
        if let Some(last) = self.assembly.parts.last() {
            self.selected_part = Some(last.id);
        }
        self.authoring.has_freehand_edits = true;
        Some(sum.description)
    }

    /// Appends a standalone single-part `Assembly` into `self.assembly`, remapping bond targets
    /// and stable IDs cleanly.
    fn append_assembly_part(&mut self, incoming: Assembly) {
        let base_idx = self.assembly.atoms.len();
        let mut next_uid = self
            .assembly
            .atoms
            .iter()
            .map(|a| a.stable_id)
            .max()
            .unwrap_or(0)
            .max(self.assembly.next_stable_id)
            .saturating_add(1);
        for meta in incoming.parts {
            if !self.assembly.parts.iter().any(|p| p.id == meta.id) {
                self.assembly.parts.push(meta);
            }
        }
        for mut atom in incoming.atoms {
            atom.stable_id = next_uid;
            next_uid = next_uid.saturating_add(1);
            let remapped: Vec<(usize, eutactic_core::BondOrder)> = atom
                .bonds
                .iter()
                .map(|b| (base_idx + b.target(), b.order()))
                .collect();
            atom.bonds.clear();
            for (nb, ord) in remapped {
                let _ = atom.add_bond(nb, ord);
            }
            self.assembly.atoms.push(atom);
        }
        self.assembly.next_stable_id = next_uid;
    }

    /// When the active recipe's single inline freehand part (`freehand_seed`) is edited directly,
    /// refreshes its embedded `.mol2` content so subsequent Box Fills keep all freehand atoms!
    fn sync_inline_freehand_recipe_if_applicable(&mut self) {
        let Some(ref mut rec) = self.active_recipe else {
            return;
        };
        if let Some(part) = rec.parts.first_mut()
            && let RecipeGeometry::Import {
                inline_content,
                format,
                ..
            } = &mut part.geometry
            && inline_content.is_some()
            && self.assembly.parts.len() == 1
            && let Ok(mol2) = eutactic_phys::export_mol2_string(&self.assembly)
        {
            *inline_content = Some(mol2);
            *format = Some("mol2".to_string());
            self.authoring.has_freehand_edits = false;
        }
    }

    /// Intersects viewport UV `(u, v)` with the camera-facing working plane passing through the
    /// currently selected atom (or `camera.target` when nothing is selected).
    fn project_uv_to_working_plane(&self, u: f32, v: f32) -> Option<Vec3> {
        let r = self.renderer.as_ref()?;
        let aspect = r.viewport_aspect();
        let plane_pt = self
            .view
            .selected_atom
            .and_then(|idx| self.assembly.posed_atom_position(idx))
            .map_or(r.camera.target, |p| {
                Vec3::new(p.x as f32, p.y as f32, p.z as f32)
            });
        r.camera
            .ray_plane_intersection_at_uv(u, v, aspect, plane_pt)
    }

    /// Selects the candidate [`GhostValenceSite`] whose 3D position lies closest to the cursor ray.
    fn pick_best_ghost_site(
        &self,
        u: f32,
        v: f32,
        candidates: &[GhostValenceSite],
    ) -> Option<GhostValenceSite> {
        if candidates.len() <= 1 {
            return candidates.first().copied();
        }
        let Some(r) = self.renderer.as_ref() else {
            return candidates.first().copied();
        };
        let aspect = r.viewport_aspect();
        let (ro, rd) = r.camera.ray_from_uv(u, v, aspect);
        let mut best: Option<(GhostValenceSite, f32)> = None;
        for &cand in candidates {
            let p = Vec3::new(cand.pos.x as f32, cand.pos.y as f32, cand.pos.z as f32);
            let t = (p - ro).dot(rd).max(0.0);
            let dist = (p - (ro + rd * t)).length();
            if best.is_none_or(|(_, bd)| dist < bd) {
                best = Some((cand, dist));
            }
        }
        best.map(|(c, _)| c)
    }
}

impl WorkbenchUi {
    /// Switches between [`WorkspaceProfile::Simple`] (Beginner) and [`WorkspaceProfile::Full`]
    /// (Engineering), persisting the preference immediately without losing any design edits.
    pub fn set_workspace_profile(
        &self,
        profile: WorkspaceProfile,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        self.workspace_profile.set(profile);
        self.prefs_profile_select
            .selected_signal()
            .set(Some(profile.index()));
        let mut paused_live_sim = false;
        if profile.is_simple() {
            // Simple Mode focuses cleanly inside Design mode with the drawer tucked away.
            if self.workbench_mode.get_untracked() != WorkbenchMode::Design {
                self.set_workbench_mode(WorkbenchMode::Design, state);
            }
            self.drawer_open.set(false);
            let mut st = state.borrow_mut();
            paused_live_sim = st.machine_playing || st.traj_playing || st.factory_playing;
            st.machine_playing = false;
            st.traj_playing = false;
            st.factory_playing = false;
            st.reclaim_machine_sim();
            if !st.machine_part_transforms.is_empty() {
                st.machine_part_transforms = st
                    .assembly
                    .part_rigid_transforms()
                    .into_iter()
                    .map(eutactic_phys::rigid_to_mat4_f32)
                    .collect();
                st.machine_transforms_dirty = true;
            }
        }
        {
            let mut st = state.borrow_mut();
            st.preferences.workspace_profile = profile;
            st.save_preferences_if_enabled();
            if profile.is_simple() && st.transform_gizmo_mode == TransformGizmoMode::Off {
                st.activate_transform_gizmo_mode(TransformGizmoMode::Draw);
            } else if !profile.is_simple()
                && st.transform_gizmo_mode == TransformGizmoMode::Draw
                && st.authoring.draw_drag_from_atom.is_none()
            {
                st.activate_transform_gizmo_mode(TransformGizmoMode::Off);
            }
        }
        let msg = if profile.is_simple() {
            if paused_live_sim {
                "Paused live simulation and switched to Simple (Beginner) Mode — switch back to Full Mode to resume."
            } else {
                "Switched to Simple (Beginner) Mode — Freehand Draw & 3D Box Fill ready."
            }
        } else {
            "Switched to Full Engineering Mode — all edits preserved."
        };
        let _ = self.toasts.info(msg);
        self.bump_scene();
        self.bump_hud();
    }

    /// Synchronizes the Inspector `ShapeFill` `NumberInputState`s and dropdowns from `spec`,
    /// converting values into the user's active [`LengthUnit`](crate::state::LengthUnit).
    pub fn sync_shape_fill_inputs(&self, spec: &ShapeFillSpec, unit: crate::state::LengthUnit) {
        let scale = match unit {
            crate::state::LengthUnit::Nanometers => 0.1_f64,
            crate::state::LengthUnit::Angstroms => 1.0_f64,
        };
        self.shape_width_x
            .sync((spec.half_extents_a[0] * 2.0 * scale) as f32);
        self.shape_depth_y
            .sync((spec.half_extents_a[1] * 2.0 * scale) as f32);
        self.shape_height_z
            .sync((spec.half_extents_a[2] * 2.0 * scale) as f32);
        self.shape_center_x.sync((spec.center_a[0] * scale) as f32);
        self.shape_center_y.sync((spec.center_a[1] * scale) as f32);
        self.shape_center_z.sync((spec.center_a[2] * scale) as f32);
        self.shape_rot_x.sync(spec.rotation_deg[0] as f32);
        self.shape_rot_y.sync(spec.rotation_deg[1] as f32);
        self.shape_rot_z.sync(spec.rotation_deg[2] as f32);
        self.shape_wall_thickness
            .sync((spec.wall_thickness_a * scale) as f32);
        if !matches!(
            spec.motif,
            eutactic_cad::RecipeMotif::Custom { .. } | eutactic_cad::RecipeMotif::Cif { .. }
        ) {
            self.shape_motif_select.selected_signal().set(Some(
                crate::unit_cell_dialog::crystal_motif_index_for(&spec.motif, &[]),
            ));
        }
        self.shape_passivant_select
            .selected_signal()
            .set(Some(shape_passivant_to_index(spec.passivant)));
    }

    /// Applies edited `ShapeFill` numeric controls back to `WorkbenchState::authoring.shape_spec`.
    pub fn apply_shape_fill_inputs(&self, state: &Rc<RefCell<WorkbenchState>>) {
        {
            let mut st = state.borrow_mut();
            let to_a = match st.length_unit {
                crate::state::LengthUnit::Nanometers => 10.0_f64,
                crate::state::LengthUnit::Angstroms => 1.0_f64,
            };
            st.authoring.shape_spec.half_extents_a = [
                (f64::from(self.shape_width_x.get_untracked()) * to_a * 0.5).clamp(1.5, 60.0),
                (f64::from(self.shape_depth_y.get_untracked()) * to_a * 0.5).clamp(1.5, 60.0),
                (f64::from(self.shape_height_z.get_untracked()) * to_a * 0.5).clamp(1.5, 60.0),
            ];
            st.authoring.shape_spec.center_a = [
                f64::from(self.shape_center_x.get_untracked()) * to_a,
                f64::from(self.shape_center_y.get_untracked()) * to_a,
                f64::from(self.shape_center_z.get_untracked()) * to_a,
            ];
            st.authoring.shape_spec.rotation_deg = [
                f64::from(self.shape_rot_x.get_untracked()).clamp(-180.0, 180.0),
                f64::from(self.shape_rot_y.get_untracked()).clamp(-180.0, 180.0),
                f64::from(self.shape_rot_z.get_untracked()).clamp(-180.0, 180.0),
            ];
            st.authoring.shape_spec.wall_thickness_a =
                (f64::from(self.shape_wall_thickness.get_untracked()) * to_a).clamp(2.2, 30.0);
            st.transform_gizmo_mode = TransformGizmoMode::ShapeFill;
            st.gpu_dirty = true;
        }
        self.bump_hud();
    }

    /// Stamps a quick nanomechanical building block in Simple Mode and notifies via toast.
    pub fn stamp_quick_fragment_in_simple(
        &self,
        motif: NanomechMotif,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let res = state.borrow_mut().stamp_quick_fragment(motif);
        match res {
            Ok(msg) => {
                let _ = self.toasts.success(msg);
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Commits the live 3D Box / Cylinder / Sphere wireframe fill or carve into the assembly.
    pub fn commit_active_shape_fill(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state.borrow_mut().commit_shape_fill();
        match res {
            Ok((desc, toml_opt)) => {
                if let Some(toml) = toml_opt {
                    self.preset_select.selected_signal().set(None);
                    self.sync_recipe_editor_text(&toml);
                }
                self.sync_selected_part_inputs(&state.borrow());
                let _ = self.toasts.success(desc);
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Starts an empty 0-atom freehand sandbox canvas and activates Freehand Draw (`A`).
    pub fn start_empty_freehand_canvas(&self, state: &Rc<RefCell<WorkbenchState>>) {
        state.borrow_mut().start_empty_freehand_canvas();
        self.preset_select.selected_signal().set(None);
        self.style_select
            .selected_signal()
            .set(Some(RenderStyle::BallAndStick as usize));
        let _ = self
            .toasts
            .info("Empty freehand canvas ready — click anywhere to place an atom or press B for 3D Box Fill.");
        self.bump_scene();
    }

    /// Starts a clean tetrahedral methane (`CH₄`) seed recipe ready for click-to-grow & Box Fill.
    pub fn start_freehand_seed_canvas(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state
            .borrow_mut()
            .create_new_machine(NewMachineTemplate::FreehandSeed, None);
        match res {
            Ok((name, toml)) => {
                self.preset_select.selected_signal().set(None);
                self.sync_recipe_editor_text(&toml);
                self.recipe_editor_status
                    .set(RecipeCompileStatus::Success(format!("Created {name}")));
                {
                    let mut st = state.borrow_mut();
                    st.view.render_style = RenderStyle::BallAndStick;
                    st.activate_transform_gizmo_mode(TransformGizmoMode::Draw);
                }
                self.style_select
                    .selected_signal()
                    .set(Some(RenderStyle::BallAndStick as usize));
                let _ = self.toasts.success(
                    "Created CH₄ freehand seed — click any H atom to grow your structure.",
                );
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Copies the selected atom(s) to the session clipboard.
    pub fn copy_selected_cluster(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let msg = state.borrow_mut().copy_selected_atoms_to_clipboard();
        if let Some(msg) = msg {
            let _ = self.toasts.info(msg);
            self.bump_hud();
        }
    }

    /// Pastes the clipboard atom cluster into the active assembly.
    pub fn paste_clipboard_cluster(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let msg = state.borrow_mut().paste_clipboard_atoms();
        if let Some(msg) = msg {
            let _ = self.toasts.success(msg);
            self.bump_scene();
        }
    }

    /// Duplicates the selected atom cluster cleanly alongside the selection.
    pub fn duplicate_selected_cluster(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let msg = state.borrow_mut().duplicate_selected_atoms();
        if let Some(msg) = msg {
            let _ = self.toasts.success(msg);
            self.bump_scene();
        }
    }

    /// Splits the selected atom cluster into its own independent subassembly part.
    pub fn split_selected_cluster_to_part(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let msg = state.borrow_mut().split_selected_atoms_to_part();
        if let Some(msg) = msg {
            let _ = self.toasts.success(msg);
            self.bump_scene();
        }
    }

    /// Deletes the currently selected atom(s).
    pub fn delete_selected_atoms(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ids = state.borrow().active_edit_atoms();
        if ids.is_empty() {
            return;
        }
        let sum = state
            .borrow_mut()
            .apply_direct_edit(&AtomicEditOp::DeleteAtoms { atom_indices: ids });
        {
            let mut st = state.borrow_mut();
            st.batch_selected_atoms.clear();
            st.view.selected_atom = None;
            st.authoring.has_freehand_edits = true;
            st.sync_inline_freehand_recipe_if_applicable();
        }
        let _ = self.toasts.info(sum.description);
        self.bump_scene();
    }
}

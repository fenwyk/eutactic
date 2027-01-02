//! Atom selection, 3D calipers, structure import, direct atomic edits, undo/redo, and DRC auto-fix.

use eutactic_cad::{
    AssemblyRecipe, NewMachineTemplate, assembly_to_editable_recipe, build_new_machine_recipe,
    preset_has_exact_recipe, preset_to_editable_recipe_with_assembly,
};
use eutactic_core::{
    AtomicEditOp, AtomicEditSummary, Element, ImportOptions, ImportSummary, NamedSelectionSet,
    PassivationStats, SelectionCombineMode, SelectionContext, SelectionError, SelectionExpr,
    apply_atomic_edit, combine_selections, evaluate_selection, expand_selection_to_molecules,
    grow_selection_by_bonds, import_structure_str, invert_selection, sanitize_selection_name,
    summarize_selection,
};
use eutactic_phys::{RelaxedComparisonReport, apply_relaxed_positions, compare_relaxed_structure};
use glam::{DVec3, Vec3};
use web_time::Instant;

use crate::renderer::TransformGizmoMode;

use super::{DocumentSourceKind, WorkbenchState};

impl WorkbenchState {
    /// Synchronizes `self.caliper_atoms` into `self.view` for 3D halo & strut rendering.
    pub fn sync_caliper_to_view(&mut self) {
        let mut arr = [None; 4];
        for (slot, &idx) in arr.iter_mut().zip(self.caliper_atoms.iter()) {
            *slot = Some(idx);
        }
        self.view.caliper_atoms = arr;
        self.view.selected_atom = self.caliper_atoms.last().copied();
        self.gpu_dirty = true;
    }

    /// Clears the active assembly part selection, turning off any part-targeted Translate/Rotate
    /// transform gizmo while preserving freehand Draw/ShapeFill/Sculpt tools.
    pub fn deselect_part(&mut self) {
        if self.selected_part.take().is_some()
            && matches!(
                self.transform_gizmo_mode,
                crate::renderer::TransformGizmoMode::Translate
                    | crate::renderer::TransformGizmoMode::Rotate
            )
        {
            self.transform_gizmo_mode = crate::renderer::TransformGizmoMode::Off;
            self.transform_gizmo_axis = None;
            self.gpu_dirty = true;
        }
    }

    /// Updates the 3D caliper / atom selection from a viewport click (`append = true` on `Shift+Click`).
    pub fn select_atom_for_caliper(&mut self, picked: Option<usize>, append: bool) {
        self.batch_selected_atoms.clear();
        match picked {
            None => {
                if !append {
                    self.caliper_atoms.clear();
                    if !matches!(
                        self.transform_gizmo_mode,
                        crate::renderer::TransformGizmoMode::Draw
                            | crate::renderer::TransformGizmoMode::ShapeFill
                            | crate::renderer::TransformGizmoMode::Sculpt
                    ) {
                        self.deselect_part();
                    }
                }
            }
            Some(idx) => {
                if !append {
                    self.caliper_atoms.clear();
                    self.caliper_atoms.push(idx);
                    if let Some(atom) = self.assembly.atoms.get(idx) {
                        self.selected_part = Some(atom.part_id);
                        self.playbook_picked_3d = true;
                    }
                } else if let Some(pos) = self.caliper_atoms.iter().position(|&a| a == idx) {
                    self.caliper_atoms.remove(pos);
                } else {
                    if self.caliper_atoms.len() >= 4 {
                        self.caliper_atoms.remove(0);
                    }
                    self.caliper_atoms.push(idx);
                }
            }
        }
        self.sync_caliper_to_view();
    }

    /// Selects every atom belonging to `part_id` for batch direct editing.
    pub fn select_part_atoms(&mut self, part_id: u16) -> usize {
        self.batch_selected_atoms = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.part_id == part_id).then_some(i))
            .collect();
        if let Some(&first) = self.batch_selected_atoms.first() {
            self.view.selected_atom = Some(first);
        }
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Selects every atom matching `element` across the active assembly for batch direct editing.
    pub fn select_element_atoms(&mut self, element: Element) -> usize {
        self.batch_selected_atoms = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element == element).then_some(i))
            .collect();
        if let Some(&first) = self.batch_selected_atoms.first() {
            self.view.selected_atom = Some(first);
        }
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Returns the effective target atom list for direct edits (batch selection if non-empty, else caliper selection).
    #[must_use]
    pub fn active_edit_atoms(&self) -> Vec<usize> {
        if !self.batch_selected_atoms.is_empty() {
            self.batch_selected_atoms.clone()
        } else {
            self.caliper_atoms.clone()
        }
    }

    /// Returns the clamped active kinematic mate index, if the assembly has any movable mate.
    #[must_use]
    pub fn clamped_mate_index(&self) -> Option<usize> {
        if self.assembly.mates.is_empty() {
            return None;
        }
        let idx = self.active_mate_idx.min(self.assembly.mates.len() - 1);
        if self.assembly.mates[idx].scalar_range().is_some() {
            Some(idx)
        } else {
            self.assembly
                .mates
                .iter()
                .position(|m| m.scalar_range().is_some())
        }
    }

    /// Clears all selected atoms and 3D caliper highlights.
    pub fn clear_caliper(&mut self) {
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.sync_caliper_to_view();
    }

    /// Evaluates a composable atom selection query without mutating the current selection,
    /// returning the matched atom count for live preview feedback.
    pub fn preview_selection_query(&mut self, query: &str) -> Result<usize, SelectionError> {
        let expr = SelectionExpr::parse(query)?;
        if expr.needs_partial_charges() {
            self.ensure_partial_charges();
        }
        let active = self.active_edit_atoms();
        let drift_slice: &[f32] = self
            .roundtrip_report
            .as_ref()
            .filter(|r| r.per_atom_disp_a.len() == self.assembly.atoms.len())
            .map_or(&[], |r| r.per_atom_disp_a.as_slice());
        let charge_slice: &[f32] = if self.cached_partial_charges.len() == self.assembly.atoms.len()
        {
            self.cached_partial_charges.as_slice()
        } else {
            &[]
        };
        let mut ctx = SelectionContext::new(&self.assembly, Some(&self.drc));
        ctx.per_atom_strain_ev = &self.per_atom_strain_ev;
        ctx.per_atom_force_ev_a = &self.per_atom_force_mag;
        ctx.per_atom_charge_e = charge_slice;
        ctx.per_atom_drift_a = drift_slice;
        ctx.current_selection = &active;
        ctx.named_sets = &self.named_selections;
        evaluate_selection(&expr, &ctx).map(|ids| ids.len())
    }

    /// Evaluates a composable atom selection query and combines it into `batch_selected_atoms`
    /// using `mode`, returning `(query_matches, new_total_selected)`.
    pub fn apply_selection_query(
        &mut self,
        query: &str,
        mode: SelectionCombineMode,
    ) -> Result<(usize, usize), SelectionError> {
        let expr = SelectionExpr::parse(query)?;
        if expr.needs_partial_charges() {
            self.ensure_partial_charges();
        }
        let active = self.active_edit_atoms();
        let drift_slice: &[f32] = self
            .roundtrip_report
            .as_ref()
            .filter(|r| r.per_atom_disp_a.len() == self.assembly.atoms.len())
            .map_or(&[], |r| r.per_atom_disp_a.as_slice());
        let charge_slice: &[f32] = if self.cached_partial_charges.len() == self.assembly.atoms.len()
        {
            self.cached_partial_charges.as_slice()
        } else {
            &[]
        };
        let mut ctx = SelectionContext::new(&self.assembly, Some(&self.drc));
        ctx.per_atom_strain_ev = &self.per_atom_strain_ev;
        ctx.per_atom_force_ev_a = &self.per_atom_force_mag;
        ctx.per_atom_charge_e = charge_slice;
        ctx.per_atom_drift_a = drift_slice;
        ctx.current_selection = &active;
        ctx.named_sets = &self.named_selections;

        let matched = evaluate_selection(&expr, &ctx)?;
        let query_hits = matched.len();
        let combined = combine_selections(mode, &active, &matched, self.assembly.atoms.len());
        self.caliper_atoms.clear();
        self.batch_selected_atoms = combined;
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = self.batch_selected_atoms.first().copied();
        self.last_selection_query = query.trim().to_string();
        self.gpu_dirty = true;
        Ok((query_hits, self.batch_selected_atoms.len()))
    }

    /// Expands the active atom selection by `hops` covalent bond hops.
    pub fn grow_active_selection_bonds(&mut self, hops: usize) -> usize {
        let cur = self.active_edit_atoms();
        if cur.is_empty() {
            return 0;
        }
        let grown = grow_selection_by_bonds(&self.assembly, &cur, hops);
        self.caliper_atoms.clear();
        self.batch_selected_atoms = grown;
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = self.batch_selected_atoms.first().copied();
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Expands the active atom selection to all complete covalently connected molecules.
    pub fn expand_active_selection_molecules(&mut self) -> usize {
        let cur = self.active_edit_atoms();
        if cur.is_empty() {
            return 0;
        }
        let expanded = expand_selection_to_molecules(&self.assembly, &cur);
        self.caliper_atoms.clear();
        self.batch_selected_atoms = expanded;
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = self.batch_selected_atoms.first().copied();
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Inverts the active atom selection across all atoms in the assembly.
    pub fn invert_active_selection(&mut self) -> usize {
        let cur = self.active_edit_atoms();
        let inverted = invert_selection(self.assembly.atoms.len(), &cur);
        self.caliper_atoms.clear();
        self.batch_selected_atoms = inverted;
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = self.batch_selected_atoms.first().copied();
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Smoothly frames the 3D viewport camera onto the bounding sphere of the active selection.
    pub fn frame_active_selection(&mut self) -> bool {
        let cur = self.active_edit_atoms();
        if cur.is_empty() {
            return false;
        }
        let summary = summarize_selection(&self.assembly, &cur, None);
        if let Some(center) = summary.center_angstrom
            && let Some(r) = self.renderer.as_mut()
        {
            let dist = ((summary.radius_angstrom as f32) * 2.8).clamp(14.0, 260.0);
            r.camera.focus_point(center, dist);
            self.gpu_dirty = true;
            return true;
        }
        false
    }

    /// Saves the active atom selection under a sanitized `@name` bookmark.
    pub fn save_named_selection(&mut self, raw_name: &str) -> Result<(String, usize), String> {
        let cur = self.active_edit_atoms();
        if cur.is_empty() {
            return Err("Select at least one atom before saving a named set.".to_string());
        }
        let clean = sanitize_selection_name(raw_name);
        let name = if clean.is_empty() {
            format!("set_{}", self.named_selections.len() + 1)
        } else {
            clean
        };
        let query = (!self.last_selection_query.trim().is_empty())
            .then(|| self.last_selection_query.clone());
        let count = cur.len();
        if let Some(existing) = self.named_selections.iter_mut().find(|s| s.name == name) {
            existing.atom_indices = cur;
            existing.query = query;
        } else {
            self.named_selections.push(NamedSelectionSet {
                name: name.clone(),
                query,
                atom_indices: cur,
            });
        }
        Ok((name, count))
    }

    /// Applies a saved `@name` selection set using `mode`, returning the new selection size.
    pub fn apply_named_selection(
        &mut self,
        name: &str,
        mode: SelectionCombineMode,
    ) -> Result<usize, String> {
        let clean = sanitize_selection_name(name);
        let Some(indices) = self
            .named_selections
            .iter()
            .find(|s| sanitize_selection_name(&s.name) == clean)
            .map(|s| s.atom_indices.clone())
        else {
            return Err(format!("Saved selection '@{name}' was not found."));
        };
        let cur = self.active_edit_atoms();
        let combined = combine_selections(mode, &cur, &indices, self.assembly.atoms.len());
        self.caliper_atoms.clear();
        self.batch_selected_atoms = combined;
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = self.batch_selected_atoms.first().copied();
        self.gpu_dirty = true;
        Ok(self.batch_selected_atoms.len())
    }

    /// Removes a saved `@name` selection set.
    pub fn delete_named_selection(&mut self, name: &str) -> bool {
        let before = self.named_selections.len();
        let clean = sanitize_selection_name(name);
        self.named_selections
            .retain(|s| sanitize_selection_name(&s.name) != clean);
        self.named_selections.len() != before
    }

    /// Imports an external atomic structure (`.xyz`, `.pdb`, `.mmp`, or LAMMPS `.data`) directly
    /// into the workbench, running Atomic DRC and force evaluation immediately.
    pub fn import_structure_text(
        &mut self,
        filename: &str,
        content: &str,
    ) -> Result<ImportSummary, String> {
        let stem = std::path::Path::new(filename)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Imported Structure".to_string());
        let start = Instant::now();
        let (asm, summary) =
            import_structure_str(&stem, Some(filename), content, &ImportOptions::default())
                .map_err(|e| e.to_string())?;
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.recipe_error = None;
        self.build_error = None;
        self.is_relaxed = false;
        self.swept_drc = None;
        self.dfm = None;
        self.active_subbox = None;
        self.subbox_calibration = None;
        self.reactive_report = None;
        self.ref_dynamic_bonds.clear();
        self.frame_dynamic_bonds.clear();
        self.frame_bond_diff = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.last_md_temp_k = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.active_mate_idx = 0;
        self.view.active_mate_idx = 0;
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.named_selections.clear();
        self.assembly = asm;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.passivation = PassivationStats::default();
        self.last_import_summary = Some(summary.clone());
        self.last_import_filename = Some(filename.to_string());
        self.is_standalone_assembly = true;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_playing = false;
        self.machine_part_transforms.clear();
        self.machine_fluid_sites.clear();
        self.factory_playing = false;
        self.factory_scene_mounted = false;
        self.factory_saved_design_assembly = None;
        self.selected_part = None;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        self.last_build_ms = start.elapsed().as_secs_f64() * 1_000.0;
        self.pending_refit = true;
        self.gpu_dirty = true;
        Ok(summary)
    }

    /// Applies a direct atomic edit with bounded undo snapshot capture and live DRC/force refresh.
    pub fn apply_direct_edit(&mut self, op: &AtomicEditOp) -> AtomicEditSummary {
        self.push_undo_snapshot();
        let summary = apply_atomic_edit(&mut self.assembly, op);
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if matches!(
            op,
            AtomicEditOp::DeleteAtoms { .. } | AtomicEditOp::DeletePart { .. }
        ) {
            self.caliper_atoms.clear();
            self.batch_selected_atoms.clear();
            self.named_selections.clear();
        } else {
            let n = self.assembly.atoms.len();
            self.caliper_atoms.retain(|&idx| idx < n);
            self.batch_selected_atoms.retain(|&idx| idx < n);
            for s in &mut self.named_selections {
                s.atom_indices.retain(|&idx| idx < n);
            }
        }
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        summary
    }

    /// Pushes paired assembly & recipe snapshots onto the bounded Undo stack (up to 20 steps,
    /// or up to ~4M stored atoms / at least 2 steps on million-atom assemblies so RAM stays
    /// bounded).
    pub fn push_undo_snapshot(&mut self) {
        const MAX_UNDO_STEPS: usize = 20;
        const MAX_UNDO_TOTAL_ATOMS: usize = 4_000_000;
        const MIN_LARGE_UNDO_STEPS: usize = 2;
        let new_atoms = self.assembly.atoms.len();
        let mut stored_atoms: usize = self.undo_stack.iter().map(|a| a.atoms.len()).sum();
        while self.undo_stack.len() >= MAX_UNDO_STEPS
            || (self.undo_stack.len() >= MIN_LARGE_UNDO_STEPS
                && stored_atoms.saturating_add(new_atoms) > MAX_UNDO_TOTAL_ATOMS)
        {
            let removed = self.undo_stack.remove(0);
            stored_atoms = stored_atoms.saturating_sub(removed.atoms.len());
            if !self.recipe_undo_stack.is_empty() {
                self.recipe_undo_stack.remove(0);
            }
        }
        self.undo_stack.push(self.assembly.clone());
        self.recipe_undo_stack.push(self.active_recipe.clone());
        self.redo_stack.clear();
        self.recipe_redo_stack.clear();
    }

    /// Discards the most recent paired undo snapshot (used when a direct edit aborts cleanly).
    pub(super) fn discard_last_undo_snapshot(&mut self) {
        let _ = self.undo_stack.pop();
        let _ = self.recipe_undo_stack.pop();
    }

    /// Rolls back a failed recipe mutation, restoring any auto-forked `active_recipe` and
    /// popping the paired undo snapshot.
    pub(super) fn rollback_failed_recipe_edit(&mut self) {
        let _ = self.undo_stack.pop();
        if let Some(prev_rec) = self.recipe_undo_stack.pop() {
            self.active_recipe = prev_rec;
        }
    }

    /// Reverts the most recent direct atomic or visual CAD edit snapshot, returning `true` if restored.
    pub fn undo_direct_edit(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let prev_rec = self.recipe_undo_stack.pop();
        if self.redo_stack.len() >= 20 {
            self.redo_stack.remove(0);
            if !self.recipe_redo_stack.is_empty() {
                self.recipe_redo_stack.remove(0);
            }
        }
        self.redo_stack.push(self.assembly.clone());
        self.recipe_redo_stack.push(self.active_recipe.clone());
        self.assembly = prev;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if let Some(rec_opt) = prev_rec {
            self.active_recipe = rec_opt;
        }
        if self.active_recipe.is_some()
            || (!self.assembly.atoms.is_empty()
                && self.last_import_filename.as_deref() == Some("Freehand Canvas"))
        {
            self.is_standalone_assembly = false;
            self.last_import_filename = None;
        }
        if let Some(sel) = self.selected_part
            && usize::from(sel) >= self.assembly.parts.len()
        {
            self.selected_part = self.assembly.parts.first().map(|p| p.id);
        }
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        true
    }

    /// Re-applies the most recently undone direct atomic or visual CAD edit snapshot.
    pub fn redo_direct_edit(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let next_rec = self.recipe_redo_stack.pop();
        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
            if !self.recipe_undo_stack.is_empty() {
                self.recipe_undo_stack.remove(0);
            }
        }
        self.undo_stack.push(self.assembly.clone());
        self.recipe_undo_stack.push(self.active_recipe.clone());
        self.assembly = next;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if let Some(rec_opt) = next_rec {
            self.active_recipe = rec_opt;
        }
        if self.active_recipe.is_some() {
            self.is_standalone_assembly = false;
            self.last_import_filename = None;
        } else if self.assembly.atoms.is_empty() && self.assembly.name == "Freehand Canvas" {
            self.is_standalone_assembly = true;
            self.last_import_filename = Some("Freehand Canvas".to_string());
        }
        if let Some(sel) = self.selected_part
            && usize::from(sel) >= self.assembly.parts.len()
        {
            self.selected_part = self.assembly.parts.first().map(|p| p.id);
        }
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        true
    }

    /// Returns `true` when the active assembly still matches an unmodified built-in preset
    /// (no direct atomic/part edits, relaxation, mechanosynthesis, or external import).
    #[must_use]
    pub fn can_fork_from_unmodified_preset(&self) -> bool {
        matches!(self.document_source_kind(), DocumentSourceKind::Preset(_))
            && self.undo_stack.is_empty()
            && !self.is_relaxed
            && self.mechanosynth_history.is_empty()
            && !self.authoring.has_freehand_edits
            && !self.assembly.atoms.is_empty()
    }

    /// Converts the active assembly (unmodified built-in preset, directly edited preset,
    /// freehand/Box-Fill creation, or imported structure) into an editable `.eutactic.toml`
    /// recipe AST while preserving the current assembly geometry, parts, and mates.
    ///
    /// Returns `(recipe_name, formatted_toml)`.
    pub fn fork_preset_as_editable_recipe(&mut self) -> Result<(String, String), String> {
        if self.factory_scene_mounted {
            self.unmount_factory_scene_restore_design();
        }
        if let Some(ref rec) = self.active_recipe {
            let name = rec.name.clone();
            let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
            return Ok((name, toml));
        }
        let rec = if self.can_fork_from_unmodified_preset() {
            preset_to_editable_recipe_with_assembly(&self.params, Some(&self.assembly))
        } else {
            assembly_to_editable_recipe(&self.assembly, self.selected_part)?
        };
        let name = rec.name.clone();
        let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
        self.push_undo_snapshot();
        self.active_recipe = Some(rec);
        self.active_recipe_path = None;
        self.recipe_error = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.is_standalone_assembly = false;
        self.authoring.has_freehand_edits = false;
        self.request_rebuild_preserving_undo(false);
        Ok((name, toml))
    }

    /// Verifies that the active document supports recipe-only parametric mutations without
    /// silently overwriting an imported file or procedural showcase preset.
    pub(super) fn check_editable_recipe_allowed(&self, action_label: &str) -> Result<(), String> {
        match self.document_source_kind() {
            DocumentSourceKind::Recipe => Ok(()),
            DocumentSourceKind::Preset(kind) if preset_has_exact_recipe(kind) => Ok(()),
            DocumentSourceKind::ImportedStandalone => Err(format!(
                "{action_label} requires a parametric crystal recipe. Imported structures support direct atomic editing, mates, and simulation."
            )),
            DocumentSourceKind::Preset(_) => Err(format!(
                "{action_label} requires an editable recipe (click Fork or File → New Machine…)."
            )),
        }
    }

    /// Returns a mutable handle to the active declarative [`AssemblyRecipe`], auto-forking only
    /// when the current document is a recipe-exact built-in preset. Never overwrites imported
    /// files or procedural showcase presets.
    pub(super) fn require_editable_recipe_mut(
        &mut self,
        action_label: &str,
    ) -> Result<&mut AssemblyRecipe, String> {
        self.check_editable_recipe_allowed(action_label)?;
        if self.active_recipe.is_none() {
            let rec = preset_to_editable_recipe_with_assembly(&self.params, Some(&self.assembly));
            self.active_recipe = Some(rec);
            self.active_recipe_path = None;
            self.recipe_error = None;
            self.last_import_summary = None;
            self.last_import_filename = None;
            self.is_standalone_assembly = false;
        }
        self.active_recipe
            .as_mut()
            .ok_or_else(|| "Active editable recipe is unavailable.".to_string())
    }

    /// Focuses the 3D camera smoothly onto atom `atom_idx` in posed world coordinates.
    pub fn focus_atom(&mut self, atom_idx: usize) {
        let posed = self.assembly.posed_positions();
        if let Some(&p) = posed.get(atom_idx)
            && let Some(r) = self.renderer.as_mut()
        {
            r.camera.target = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        }
    }

    /// Returns `true` when `part_id` is currently the only visible part in a multi-part assembly.
    #[must_use]
    pub fn is_part_isolated(&self, part_id: u16) -> bool {
        self.assembly.parts.len() > 1
            && self
                .assembly
                .parts
                .iter()
                .all(|p| p.visible == (p.id == part_id))
    }

    /// Toggles solo visibility on `part_id` (hides all other parts, or restores all parts if already isolated).
    pub fn toggle_isolate_part(&mut self, part_id: u16) -> String {
        if self.assembly.parts.len() <= 1 {
            return "Single-part assembly (nothing else to isolate).".to_string();
        }
        let already_isolated = self.is_part_isolated(part_id);
        let part_name = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());
        for p in &mut self.assembly.parts {
            p.visible = already_isolated || p.id == part_id;
        }
        self.gpu_dirty = true;
        self.playbook_picked_3d = true;
        if already_isolated {
            format!("Showing all {} parts", self.assembly.parts.len())
        } else {
            format!("Isolated '{part_name}' (right-click → Show All Parts to restore)")
        }
    }

    /// Smoothly frames the 3D viewport camera around `part_id`'s bounding sphere.
    pub fn focus_part(&mut self, part_id: u16) {
        let posed = self.assembly.posed_positions();
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == part_id {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count > 0
            && let Some(r) = self.renderer.as_mut()
        {
            let c = 0.5 * (min_p + max_p);
            let rad = (0.5 * (max_p - min_p).length()).max(8.0) as f32;
            r.camera
                .focus_point([c.x, c.y, c.z], (rad * 2.8).clamp(18.0, 260.0));
        }
    }

    /// Applies a one-click automated remediation for an Atomic DRC finding.
    pub fn auto_fix_drc_finding(
        &mut self,
        rule: eutactic_core::DrcRule,
        primary_atom: usize,
    ) -> Result<String, String> {
        use eutactic_core::{AtomicEditOp, DrcRule, Passivant};
        let part_id = self
            .assembly
            .atoms
            .get(primary_atom)
            .map_or(0, |a| a.part_id);
        let part_name = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());

        match rule {
            DrcRule::DanglingValence | DrcRule::ColdWeldHazard => {
                let sum = self.apply_direct_edit(&AtomicEditOp::RePassivatePart {
                    part_id,
                    passivant: Passivant::Hydrogen,
                });
                Ok(format!("Passivated '{part_name}' ({})", sum.description))
            }
            DrcRule::BondLengthStrain
            | DrcRule::BondAngleStrain
            | DrcRule::SmallRingStrain
            | DrcRule::IntraPartStericClash => {
                self.request_relax();
                Ok(format!(
                    "Running GPU FIRE relaxation to relieve strain on '{part_name}'"
                ))
            }
            DrcRule::InterPartHardClash
            | DrcRule::InterPartHighDrag
            | DrcRule::SlidingClearanceLoose => {
                self.select_atom_for_caliper(Some(primary_atom), false);
                self.focus_atom(primary_atom);
                self.activate_transform_gizmo_mode(TransformGizmoMode::Translate);
                Ok(format!(
                    "Selected '{part_name}' with Move gizmo — drag arrows to dial clearance into 0.32–0.38 nm"
                ))
            }
            DrcRule::OverCoordinated => {
                self.select_atom_for_caliper(Some(primary_atom), false);
                self.focus_atom(primary_atom);
                Ok(format!(
                    "Focused over-coordinated atom #{} on '{part_name}' for inspection",
                    primary_atom + 1
                ))
            }
        }
    }

    /// Compares an external relaxed structure file (`.mol2`, `.pdb`, `.xyz`, `.data`, `.lammpstrj`)
    /// against the active CAD assembly and caches the verification report for the modal.
    pub fn compare_relaxed_structure_text(
        &mut self,
        relaxed_text: &str,
        filename: &str,
    ) -> Result<RelaxedComparisonReport, String> {
        let report = compare_relaxed_structure(&self.assembly, relaxed_text, filename)?;
        self.roundtrip_report = Some(report.clone());
        Ok(report)
    }

    /// Applies the cached round-trip relaxed coordinates to the active assembly (with full Undo
    /// support) and re-runs Atomic DRC so clearances and bonds update immediately in 3D.
    pub fn apply_roundtrip_relaxed_coordinates(&mut self) -> Result<String, String> {
        let Some(rep) = self.roundtrip_report.clone() else {
            return Err("No relaxed-structure report available to apply.".to_string());
        };
        if rep.relaxed_positions.len() != self.assembly.atoms.len() {
            return Err("Active assembly changed since relaxed comparison was run.".to_string());
        }
        self.push_undo_snapshot();
        apply_relaxed_positions(&mut self.assembly, &rep.relaxed_positions);
        self.refresh_drc_bounded();
        self.is_relaxed = true;
        self.gpu_dirty = true;
        Ok(format!(
            "Applied relaxed coordinates from '{}' (RMSD {} · {} DRC {}).",
            rep.source_filename,
            self.length_unit.format_angstrom(rep.overall_rmsd_a),
            self.drc.error_count,
            if self.drc.error_count == 1 {
                "error"
            } else {
                "errors"
            }
        ))
    }

    /// Initializes a brand-new editable nanomechanical machine from `template` (`File → New Machine…`).
    pub fn create_new_machine(
        &mut self,
        template: NewMachineTemplate,
        custom_name: Option<&str>,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let rec = build_new_machine_recipe(template, custom_name);
        let name = rec.name.clone();
        let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
        self.active_recipe = Some(rec);
        self.active_recipe_path = None;
        self.active_project_path = None;
        self.recipe_error = None;
        self.selected_part = Some(0);
        self.active_mate_idx = 0;
        self.view.active_mate_idx = 0;
        self.clear_machine_sim();
        self.machine_fluid_sites.clear();
        self.machine_playing = false;
        self.request_rebuild_preserving_undo(true);
        Ok((name, toml))
    }
}

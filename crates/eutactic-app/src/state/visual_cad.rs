//! Bi-directional visual CAD part creation, geometry/material updates, booleans, and part deletion.

use eutactic_cad::{
    EditablePartGeometry, RecipeMotif, RecipePassivantKind, VisualBooleanOp, VisualDopingPreset,
    VisualPartTemplate, VisualSurfaceZone, preset_has_exact_recipe,
    recipe_add_imported_part_with_content, recipe_add_part_with_reference,
    recipe_add_passivation_region, recipe_add_substitution, recipe_apply_boolean,
    recipe_delete_part, recipe_duplicate_part, recipe_link_concentric_clearance,
    recipe_remove_csg_feature, recipe_remove_mate, recipe_remove_passivation_region,
    recipe_remove_substitution, recipe_scale_assembly, recipe_set_part_miller_align,
    recipe_set_part_polar_array, recipe_set_part_transform, recipe_subtract_crystal_parts,
    recipe_update_part_geometry, recipe_update_part_material, recipe_weld_crystal_parts,
};
use eutactic_core::{BuildBudget, ImportOptions, import_structure_str};
use glam::DVec3;

use super::{DocumentSourceKind, WorkbenchMode, WorkbenchState};

impl WorkbenchState {
    /// Returns `true` when visual CAD authoring actions should mutate `self.assembly` directly
    /// rather than auto-forking into a generic starter recipe (true for imported `.pdb`/`.mmp`
    /// structures and procedural showcase presets whose geometry is not represented 1:1 by
    /// `preset_to_editable_recipe`).
    #[must_use]
    pub fn should_edit_assembly_directly(&self) -> bool {
        match self.document_source_kind() {
            DocumentSourceKind::Recipe => false,
            DocumentSourceKind::ImportedStandalone => true,
            DocumentSourceKind::Preset(kind) => !preset_has_exact_recipe(kind),
        }
    }

    /// Adds a visual CAD primitive part to the active recipe (or directly onto the live assembly
    /// for procedural showcase presets and imported structures), placing it at a non-clashing `+X`
    /// clearance offset (or coaxially for `AutoFitCntSleeve`).
    pub fn visual_add_part(
        &mut self,
        template: VisualPartTemplate,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let (offset, around_r) = if template == VisualPartTemplate::AutoFitCntSleeve {
            // Auto-fit coaxially around the currently selected part's inner bore or outer radius.
            let sel_pid = self
                .selected_part
                .or_else(|| self.assembly.parts.first().map(|p| p.id))
                .unwrap_or(0);
            let posed = self.assembly.posed_positions();
            let mut min_p = DVec3::splat(f64::INFINITY);
            let mut max_p = DVec3::splat(f64::NEG_INFINITY);
            let mut count = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == sel_pid {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                    count += 1;
                }
            }
            if count > 0 {
                let center = 0.5 * (min_p + max_p);
                let mut min_r = f64::INFINITY;
                let mut max_r = 0.0_f64;
                for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                    if a.part_id == sel_pid {
                        let r = (p.x - center.x).hypot(p.y - center.y);
                        min_r = min_r.min(r);
                        max_r = max_r.max(r);
                    }
                }
                // If the selected part has a hollow bore (`min_r >= 7.0`), fit the CNT inside the bore;
                // otherwise place it cleanly beside the assembly sized to clear `max_r`.
                if min_r >= 7.0 && min_r.is_finite() {
                    (center.to_array(), Some(min_r))
                } else {
                    let x_off = self
                        .assembly
                        .posed_bounds()
                        .map_or(0.0, |bb| bb.max.x + max_r.max(10.0) + 5.2);
                    ([x_off, 0.0, 0.0], Some(max_r.max(10.2)))
                }
            } else {
                ([0.0, 0.0, 0.0], Some(10.2))
            }
        } else {
            let est_r = match template {
                VisualPartTemplate::DiamondTube => 18.0,
                VisualPartTemplate::FlexureBlade | VisualPartTemplate::LinearGuideRail => 16.5,
                VisualPartTemplate::DiamondGear => 13.6,
                VisualPartTemplate::DiamondCone => 9.0,
                VisualPartTemplate::DiamondBox => 8.5,
                VisualPartTemplate::DiamondCylinder => 7.5,
                VisualPartTemplate::ChiralCnt | VisualPartTemplate::AutoFitCntSleeve => 6.8,
            };
            let x_offset = self
                .assembly
                .posed_bounds()
                .map_or(0.0, |bb| bb.max.x + est_r + 5.2);
            ([x_offset, 0.0, 0.0], None)
        };
        if self.should_edit_assembly_directly() {
            let mut single = eutactic_cad::build_new_machine_recipe(
                eutactic_cad::NewMachineTemplate::BlankDiamondBlock,
                Some("Direct Part"),
            );
            let new_id = recipe_add_part_with_reference(&mut single, template, offset, around_r);
            let built = match eutactic_cad::build_recipe(&single, &BuildBudget::default()) {
                Ok(b) => b,
                Err(err) => {
                    self.discard_last_undo_snapshot();
                    return Err(format!(
                        "Failed to build {}: {err}",
                        template.display_name()
                    ));
                }
            };
            let new_part_idx = self.assembly.parts.len();
            let new_pid = u16::try_from(new_part_idx).map_err(|_| {
                self.discard_last_undo_snapshot();
                "Maximum part count exceeded.".to_string()
            })?;
            let mut new_meta =
                built
                    .assembly
                    .parts
                    .into_iter()
                    .next()
                    .unwrap_or(eutactic_core::PartMeta {
                        id: new_pid,
                        name: template.display_name().to_string(),
                        material_summary: "Diamondoid".to_string(),
                        visible: true,
                        frozen: false,
                    });
            new_meta.id = new_pid;
            let atom_offset = self.assembly.atoms.len();
            for mut a in built.assembly.atoms {
                a.part_id = new_pid;
                a.stable_id = self.assembly.next_stable_id;
                self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        u32::try_from(b.target() + atom_offset)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
                self.assembly.atoms.push(a);
            }
            self.assembly.parts.push(new_meta);
            self.selected_part = Some(new_pid);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((
                format!("Added {} ({new_id}) to assembly.", template.display_name()),
                String::new(),
            ));
        }
        let rec = match self.require_editable_recipe_mut("Add part") {
            Ok(rec) => rec,
            Err(err) => {
                self.discard_last_undo_snapshot();
                return Err(err);
            }
        };
        let new_id = recipe_add_part_with_reference(rec, template, offset, around_r);
        let new_part_idx = rec.parts.len().saturating_sub(1);
        let toml = match rec.to_toml_string() {
            Ok(t) => t,
            Err(e) => {
                self.rollback_failed_recipe_edit();
                return Err(e.to_string());
            }
        };
        self.selected_part = u16::try_from(new_part_idx).ok();
        self.request_rebuild_preserving_undo(false);
        Ok((
            format!("Added {} ({new_id}) to recipe.", template.display_name()),
            toml,
        ))
    }

    /// Duplicates `part_idx` with a non-clashing `+X` clearance offset and selects the new copy.
    pub fn visual_duplicate_part(&mut self, part_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let pid = u16::try_from(part_idx).unwrap_or(0);
        let posed = self.assembly.posed_positions();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
            }
        }
        let span_x = if max_x > min_x { max_x - min_x } else { 20.0 };
        if self.should_edit_assembly_directly() {
            let Some(orig_meta) = self.assembly.parts.get(part_idx).cloned() else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let new_part_idx = self.assembly.parts.len();
            let Ok(new_pid) = u16::try_from(new_part_idx) else {
                self.discard_last_undo_snapshot();
                return Err("Maximum part count exceeded.".to_string());
            };
            let shift_x = span_x + 4.5;
            let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
            let mut clones: Vec<eutactic_core::Atom> = Vec::new();
            let base_offset = self.assembly.atoms.len();
            for (old_idx, a) in self.assembly.atoms.iter().enumerate() {
                if a.part_id == pid {
                    old_to_new[old_idx] = Some(base_offset + clones.len());
                    let mut c = a.clone();
                    c.part_id = new_pid;
                    c.pos[0] += shift_x;
                    c.stable_id = self.assembly.next_stable_id;
                    self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                    clones.push(c);
                }
            }
            for c in &mut clones {
                let remapped: Vec<eutactic_core::InlineBond> = c
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                        u32::try_from(ni)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                c.bonds.clear();
                for b in remapped {
                    c.bonds.push(b);
                }
            }
            let copy_name = format!("{} (Copy)", orig_meta.name);
            self.assembly.atoms.extend(clones);
            self.assembly.parts.push(eutactic_core::PartMeta {
                id: new_pid,
                name: copy_name.clone(),
                material_summary: orig_meta.material_summary,
                visible: true,
                frozen: orig_meta.frozen,
            });
            self.selected_part = Some(new_pid);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((
                format!("Duplicated {} as {copy_name}.", orig_meta.name),
                String::new(),
            ));
        }
        let rec = match self.require_editable_recipe_mut("Duplicate part") {
            Ok(rec) => rec,
            Err(err) => {
                self.discard_last_undo_snapshot();
                return Err(err);
            }
        };
        let (new_idx, desc) = match recipe_duplicate_part(rec, part_idx, [span_x + 4.5, 0.0, 0.0]) {
            Ok(v) => v,
            Err(err) => {
                self.rollback_failed_recipe_edit();
                return Err(err);
            }
        };
        let toml = match rec.to_toml_string() {
            Ok(t) => t,
            Err(e) => {
                self.rollback_failed_recipe_edit();
                return Err(e.to_string());
            }
        };
        self.selected_part = u16::try_from(new_idx).ok();
        self.request_rebuild_preserving_undo(false);
        Ok((desc, toml))
    }

    /// Updates editable base geometry dimensions of `part_idx` in the active recipe.
    pub fn visual_update_part_geometry(
        &mut self,
        part_idx: usize,
        geom: EditablePartGeometry,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Editing part dimensions")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Editing part dimensions")
            .and_then(|rec| {
                let desc = recipe_update_part_geometry(rec, part_idx, geom)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets exact absolute translation (`Å`) and XYZ Euler rotation (`°`) on `part_idx`.
    pub fn visual_set_part_transform(
        &mut self,
        part_idx: usize,
        translation_a: [f64; 3],
        rotation_deg: [f64; 3],
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Setting parametric part transform")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Setting parametric part transform")
            .and_then(|rec| {
                let desc = recipe_set_part_transform(rec, part_idx, translation_a, rotation_deg)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets the crystallographic Miller plane aligned to `+Z` on crystal part `part_idx`.
    pub fn visual_set_part_miller_align(
        &mut self,
        part_idx: usize,
        miller: Option<[i32; 3]>,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Aligning crystallographic Miller plane")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Aligning crystallographic Miller plane")
            .and_then(|rec| {
                let desc = recipe_set_part_miller_align(rec, part_idx, miller)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets or clears a symmetric polar array repeat around `+Z` on `part_idx`.
    pub fn visual_set_part_polar_array(
        &mut self,
        part_idx: usize,
        count: u32,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Applying polar array repeat")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Applying polar array repeat")
            .and_then(|rec| {
                let desc = recipe_set_part_polar_array(rec, part_idx, count, false)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes CSG feature layer `depth` from crystal part `part_idx`.
    pub fn visual_remove_csg_feature(
        &mut self,
        part_idx: usize,
        depth: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing CSG feature")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing CSG feature")
            .and_then(|rec| {
                let desc = recipe_remove_csg_feature(rec, part_idx, depth)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes kinematic mate `mate_idx` from the active recipe and rebuilds.
    pub fn visual_remove_mate(&mut self, mate_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            if mate_idx >= self.assembly.mates.len() {
                self.discard_last_undo_snapshot();
                return Err(format!("Mate index {mate_idx} is out of range."));
            }
            let removed = self.assembly.mates.remove(mate_idx);
            self.assembly.mate_couplings.retain_mut(|c| {
                if c.driver_mate_idx == mate_idx || c.follower_mate_idx == mate_idx {
                    return false;
                }
                if c.driver_mate_idx > mate_idx {
                    c.driver_mate_idx -= 1;
                }
                if c.follower_mate_idx > mate_idx {
                    c.follower_mate_idx -= 1;
                }
                true
            });
            self.active_mate_idx = 0;
            self.view.active_mate_idx = 0;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((format!("Removed mate '{}'.", removed.name()), String::new()));
        }
        let res = self
            .require_editable_recipe_mut("Removing mate")
            .and_then(|rec| {
                let desc = recipe_remove_mate(rec, mate_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.active_mate_idx = 0;
                self.view.active_mate_idx = 0;
                self.clear_machine_sim();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds a region-scoped surface passivation override to `part_idx` in the active recipe.
    pub fn visual_add_passivation_region(
        &mut self,
        part_idx: usize,
        zone: VisualSurfaceZone,
        passivant: RecipePassivantKind,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Adding surface passivation zone")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Adding surface passivation zone")
            .and_then(|rec| {
                let desc = recipe_add_passivation_region(rec, part_idx, zone, passivant)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes surface passivation region `region_idx` from `part_idx`.
    pub fn visual_remove_passivation_region(
        &mut self,
        part_idx: usize,
        region_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing surface passivation zone")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing surface passivation zone")
            .and_then(|rec| {
                let desc = recipe_remove_passivation_region(rec, part_idx, region_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds a valence-safe heteroatomic substitutional doping rule to `part_idx`.
    pub fn visual_add_substitution(
        &mut self,
        part_idx: usize,
        zone: VisualSurfaceZone,
        preset: VisualDopingPreset,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Adding heteroatomic doping rule")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Adding heteroatomic doping rule")
            .and_then(|rec| {
                let desc = recipe_add_substitution(rec, part_idx, zone, preset)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes heteroatomic doping rule `sub_idx` from `part_idx`.
    pub fn visual_remove_substitution(
        &mut self,
        part_idx: usize,
        sub_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing heteroatomic doping rule")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing heteroatomic doping rule")
            .and_then(|rec| {
                let desc = recipe_remove_substitution(rec, part_idx, sub_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Covalently welds `source_part_idx` into `target_part_idx` via `SmoothUnion` / `Union`.
    pub fn visual_weld_crystal_parts(
        &mut self,
        target_part_idx: usize,
        source_part_idx: usize,
        fillet_radius_a: f64,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Welding crystal parts")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Welding crystal parts")
            .and_then(|rec| {
                let desc = recipe_weld_crystal_parts(
                    rec,
                    target_part_idx,
                    source_part_idx,
                    fillet_radius_a,
                )?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                let new_sel = if source_part_idx < target_part_idx {
                    target_part_idx.saturating_sub(1)
                } else {
                    target_part_idx
                };
                self.selected_part = u16::try_from(new_sel).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Carves `cutter_part_idx` out of `target_part_idx` via analytic CSG `Subtract` (`A − B`).
    pub fn visual_subtract_crystal_parts(
        &mut self,
        target_part_idx: usize,
        cutter_part_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Subtracting crystal parts")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Subtracting crystal parts")
            .and_then(|rec| {
                let desc = recipe_subtract_crystal_parts(rec, target_part_idx, cutter_part_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                let new_sel = if cutter_part_idx < target_part_idx {
                    target_part_idx.saturating_sub(1)
                } else {
                    target_part_idx
                };
                self.selected_part = u16::try_from(new_sel).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Links `housing_idx` and `rotor_idx` via shared parametric `[params]` locking `target_gap_a`.
    pub fn visual_link_concentric_clearance(
        &mut self,
        housing_idx: usize,
        rotor_idx: usize,
        target_gap_a: f64,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Linking concentric clearance")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Linking concentric clearance")
            .and_then(|rec| {
                let desc =
                    recipe_link_concentric_clearance(rec, housing_idx, rotor_idx, target_gap_a)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Scales the active recipe geometry by `scale_factor` while preserving atomic vdW clearances.
    pub fn visual_scale_assembly(&mut self, scale_factor: f64) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Parametric assembly scaling")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Parametric assembly scaling")
            .and_then(|rec| {
                let desc = recipe_scale_assembly(rec, scale_factor)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(true);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds an external structure file as a new part in the active recipe (or directly onto
    /// the live assembly for imported standalone structures and procedural showcase presets).
    pub fn visual_import_part(
        &mut self,
        path: String,
        display_name: String,
        inline_content: Option<String>,
    ) -> Result<(String, String), String> {
        if self.should_edit_assembly_directly() {
            let text = match inline_content {
                Some(t) => t,
                None => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        std::fs::read_to_string(&path)
                            .map_err(|e| format!("Failed to read '{path}': {e}"))?
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        return Err(
                            "Inline file contents are required to import parts in the browser."
                                .to_string(),
                        );
                    }
                }
            };
            let stem = std::path::Path::new(&display_name)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| display_name.clone());
            let (imp_asm, summary) =
                import_structure_str(&stem, Some(&path), &text, &ImportOptions::default())
                    .map_err(|e| e.to_string())?;
            if imp_asm.atoms.is_empty() {
                return Err(format!(
                    "Imported structure '{display_name}' contains no atoms."
                ));
            }
            let existing_max_x = self
                .assembly
                .posed_positions()
                .iter()
                .map(|p| p.x)
                .fold(f64::NEG_INFINITY, f64::max);
            let imp_min_x = imp_asm
                .atoms
                .iter()
                .map(|a| a.pos[0])
                .fold(f64::INFINITY, f64::min);
            let shift_x = if existing_max_x.is_finite() && imp_min_x.is_finite() {
                (existing_max_x - imp_min_x) + 4.5
            } else {
                0.0
            };
            let base_part_idx = self.assembly.parts.len();
            let first_new_pid = u16::try_from(base_part_idx)
                .map_err(|_| "Maximum part count exceeded.".to_string())?;
            let max_new_pid = base_part_idx.saturating_add(imp_asm.parts.len().max(1));
            if u16::try_from(max_new_pid).is_err() {
                return Err("Maximum part count exceeded.".to_string());
            }
            self.push_undo_snapshot();
            let base_atom_offset = self.assembly.atoms.len();
            let added_parts = imp_asm.parts.len().max(1);
            let added_atoms = imp_asm.atoms.len();
            for (local_idx, p) in imp_asm.parts.into_iter().enumerate() {
                let new_pid = u16::try_from(base_part_idx + local_idx).unwrap_or(first_new_pid);
                self.assembly.parts.push(eutactic_core::PartMeta {
                    id: new_pid,
                    name: if added_parts == 1 {
                        display_name.clone()
                    } else {
                        format!("{stem} · {}", p.name)
                    },
                    material_summary: p.material_summary,
                    visible: true,
                    frozen: p.frozen,
                });
            }
            for mut a in imp_asm.atoms {
                a.part_id = first_new_pid.saturating_add(a.part_id);
                a.pos[0] += shift_x;
                a.stable_id = self.assembly.next_stable_id;
                self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        u32::try_from(b.target() + base_atom_offset)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
                self.assembly.atoms.push(a);
            }
            self.selected_part = Some(first_new_pid);
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            self.refresh_pose_and_drc();
            return Ok((
                format!(
                    "Imported '{display_name}' ({added_atoms} atoms, {} parts) into assembly.",
                    summary.part_count.max(added_parts)
                ),
                String::new(),
            ));
        }
        self.check_editable_recipe_allowed("Importing a part into recipe")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Importing a part into recipe")
            .and_then(|rec| {
                let new_id = recipe_add_imported_part_with_content(
                    rec,
                    path,
                    display_name.clone(),
                    inline_content,
                );
                let new_part_idx = rec.parts.len().saturating_sub(1);
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((new_id, new_part_idx, toml))
            });
        match res {
            Ok((new_id, new_part_idx, toml)) => {
                self.selected_part = u16::try_from(new_part_idx).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((
                    format!("Added imported part '{display_name}' ({new_id})."),
                    toml,
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Applies a CSG boolean operation to `part_idx` in the active recipe and triggers rebuild.
    /// Applies a subtractive CSG boolean cut directly onto the live atoms of `part_idx` inside
    /// `self.assembly` (preserving procedural showcase presets and imported `.pdb`/`.mmp` structures
    /// without replacing the canvas with a generic starter recipe).
    fn apply_direct_assembly_boolean(
        &mut self,
        part_idx: usize,
        op: VisualBooleanOp,
    ) -> Result<String, String> {
        let Some(part_meta) = self.assembly.parts.get(part_idx).cloned() else {
            return Err(format!(
                "Part index {part_idx} not found in active assembly."
            ));
        };
        let pid = part_meta.id;
        let part_name = part_meta.name.clone();

        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        let mut cz = 0.0_f64;
        let mut count = 0usize;
        let mut min_r = f64::INFINITY;
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                cx += a.pos[0];
                cy += a.pos[1];
                cz += a.pos[2];
                count += 1;
            }
        }
        if count == 0 {
            return Err(format!("Part '{part_name}' has no atoms."));
        }
        let center = glam::DVec3::new(
            cx / (count as f64),
            cy / (count as f64),
            cz / (count as f64),
        );
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                min_r = min_r.min((a.pos[0] - center.x).hypot(a.pos[1] - center.y));
            }
        }

        let (desc, mut should_cut): (String, Box<dyn FnMut(glam::DVec3) -> bool>) = match op {
            VisualBooleanOp::ConcentricBore { radius_a } => {
                let r2 = radius_a * radius_a;
                (
                    format!("Cut {radius_a:.1} Å concentric bore through {part_name}."),
                    Box::new(move |p: glam::DVec3| {
                        let dx = p.x - center.x;
                        let dy = p.y - center.y;
                        dx * dx + dy * dy <= r2
                    }),
                )
            }
            VisualBooleanOp::MillerPlaneCut { miller, offset_d } => {
                let n = glam::DVec3::new(
                    f64::from(miller[0]),
                    f64::from(miller[1]),
                    f64::from(miller[2]),
                )
                .normalize_or(glam::DVec3::Z);
                let d_hkl = 3.567
                    / ((miller[0] * miller[0] + miller[1] * miller[1] + miller[2] * miller[2])
                        .max(1) as f64)
                        .sqrt();
                let thresh = offset_d * d_hkl;
                (
                    format!(
                        "Applied ({}{}{}) facet cut at {offset_d:.1} d to {part_name}.",
                        miller[0], miller[1], miller[2]
                    ),
                    Box::new(move |p: glam::DVec3| (p - center).dot(n) > thresh),
                )
            }
            VisualBooleanOp::PolarHoleArray {
                count: n_holes,
                orbit_r,
                hole_r,
            } => {
                let hr2 = hole_r * hole_r;
                let holes: Vec<(f64, f64)> = (0..n_holes)
                    .map(|k| {
                        let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n_holes.max(1));
                        (
                            center.x + orbit_r * ang.cos(),
                            center.y + orbit_r * ang.sin(),
                        )
                    })
                    .collect();
                (
                    format!(
                        "Drilled {n_holes}× polar bolt holes (R={hole_r:.1} Å) in {part_name}."
                    ),
                    Box::new(move |p: glam::DVec3| {
                        holes
                            .iter()
                            .any(|&(hx, hy)| (p.x - hx).powi(2) + (p.y - hy).powi(2) <= hr2)
                    }),
                )
            }
            VisualBooleanOp::UnionFlange { .. } => {
                return Err(
                    "Additive collar flanges require an editable recipe (click Fork or use File → New Machine…)."
                        .to_string(),
                );
            }
        };

        let mut kept_part: Vec<eutactic_core::Atom> = Vec::with_capacity(count);
        let mut other_atoms: Vec<eutactic_core::Atom> =
            Vec::with_capacity(self.assembly.atoms.len().saturating_sub(count));
        let mut cut_count = 0usize;
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                if should_cut(a.position()) {
                    cut_count += 1;
                } else {
                    let mut c = a.clone();
                    c.bonds.clear();
                    kept_part.push(c);
                }
            } else {
                other_atoms.push(a.clone());
            }
        }
        if cut_count == 0 {
            if let VisualBooleanOp::ConcentricBore { radius_a } = op {
                return Err(format!(
                    "No atoms inside {radius_a:.1} Å bore of {part_name} (inner clearance is already {min_r:.1} Å) — increase R above {min_r:.1} Å or select a solid part."
                ));
            }
            return Err(format!(
                "Boolean cut did not intersect any atoms of {part_name}."
            ));
        }
        if kept_part.is_empty() {
            return Err(format!(
                "Boolean cut would remove every atom of {part_name} — reduce the cut radius."
            ));
        }

        // Remove orphaned passivants and under-coordinated stubs on the cut face, then re-passivate.
        eutactic_core::infer_part_bonds(&mut kept_part, pid);
        kept_part.retain(|a| {
            !(a.flags.contains(eutactic_core::AtomFlags::PASSIVANT) && a.bonds.is_empty())
        });
        for a in &mut kept_part {
            a.bonds.clear();
        }
        eutactic_core::infer_part_bonds(&mut kept_part, pid);
        let pass_opts = eutactic_core::PassivationOptions {
            default_passivant: eutactic_core::Passivant::Hydrogen,
            reconstruct_100_dimers: false,
            concave_policy: eutactic_core::ConcavePolicy::FillWith(eutactic_core::Element::C),
            ..eutactic_core::PassivationOptions::default()
        };
        let budget = BuildBudget::default();
        let _ = eutactic_core::passivate_part(
            &mut kept_part,
            pid,
            &pass_opts,
            &mut self.assembly.next_stable_id,
            &budget,
        );

        // Rebuild global atom list preserving intra-part bond indices cleanly.
        let mut merged: Vec<eutactic_core::Atom> =
            Vec::with_capacity(other_atoms.len() + kept_part.len());
        let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
        for (old_idx, a) in self.assembly.atoms.iter().enumerate() {
            if a.part_id != pid {
                old_to_new[old_idx] = Some(merged.len());
                merged.push(a.clone());
            }
        }
        for a in &mut merged {
            let remapped: Vec<eutactic_core::InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                    u32::try_from(ni)
                        .ok()
                        .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
        }
        let part_offset = merged.len();
        for mut a in kept_part {
            let remapped: Vec<eutactic_core::InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    u32::try_from(b.target() + part_offset)
                        .ok()
                        .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
            merged.push(a);
        }

        self.assembly.atoms = merged;
        self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        self.clear_machine_sim();
        self.machine_fluid_sites.clear();
        self.machine_playing = false;
        Ok(desc)
    }

    /// Applies a CSG boolean operation to `part_idx` (directly on the live assembly for
    /// procedural showcase presets / imported files, or in the active recipe otherwise).
    pub fn visual_apply_boolean(
        &mut self,
        part_idx: usize,
        op: VisualBooleanOp,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            match self.apply_direct_assembly_boolean(part_idx, op) {
                Ok(desc) => return Ok((desc, String::new())),
                Err(err) => {
                    self.discard_last_undo_snapshot();
                    return Err(err);
                }
            }
        }
        let res = self
            .require_editable_recipe_mut("Applying CSG boolean")
            .and_then(|rec| {
                let desc = recipe_apply_boolean(rec, part_idx, op)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Updates crystal motif, passivant, or frozen anchor state on `part_idx` in the active recipe
    /// (or directly on the live assembly for procedural showcase presets & imported files).
    pub fn visual_update_part_material(
        &mut self,
        part_idx: usize,
        motif: Option<RecipeMotif>,
        passivant: Option<RecipePassivantKind>,
        frozen: Option<bool>,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            let Some(part_meta) = self.assembly.parts.get_mut(part_idx) else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let pid = part_meta.id;
            let part_name = part_meta.name.clone();
            if let Some(frz) = frozen {
                part_meta.frozen = frz;
                for a in &mut self.assembly.atoms {
                    if a.part_id == pid {
                        if frz {
                            a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
                        } else {
                            a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
                        }
                    }
                }
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.gpu_dirty = true;
                self.clear_machine_sim();
                self.machine_fluid_sites.clear();
                self.machine_playing = false;
                return Ok((
                    format!(
                        "{} {part_name}.",
                        if frz { "Anchored (frozen)" } else { "Unfroze" }
                    ),
                    String::new(),
                ));
            }
            if let Some(pass) = passivant {
                let target_el = match pass {
                    RecipePassivantKind::Hydrogen => Some(eutactic_core::Element::H),
                    RecipePassivantKind::Fluorine => Some(eutactic_core::Element::F),
                    RecipePassivantKind::Chlorine => Some(eutactic_core::Element::Cl),
                    RecipePassivantKind::Bare => None,
                };
                if let Some(el) = target_el {
                    for a in &mut self.assembly.atoms {
                        if a.part_id == pid && a.flags.contains(eutactic_core::AtomFlags::PASSIVANT)
                        {
                            a.element = el;
                        }
                    }
                    self.drc = eutactic_core::run_drc(
                        &self.assembly,
                        &eutactic_core::DrcConfig::default(),
                    );
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.gpu_dirty = true;
                    self.clear_machine_sim();
                    self.machine_fluid_sites.clear();
                    self.machine_playing = false;
                    return Ok((
                        format!(
                            "Updated surface passivants on {part_name} to {}.",
                            el.symbol()
                        ),
                        String::new(),
                    ));
                }
            }
            self.discard_last_undo_snapshot();
            let _ = motif;
            return Err(
                "Changing bulk crystal lattice on a procedural showcase preset or imported structure requires an editable recipe (click Fork or File → New Machine…)."
                    .to_string(),
            );
        }
        let res = self
            .require_editable_recipe_mut("Updating part material")
            .and_then(|rec| {
                let desc = recipe_update_part_material(rec, part_idx, motif, passivant, frozen)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Deletes `part_idx` from the active recipe (or directly from the live assembly).
    pub fn visual_delete_part(&mut self, part_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            if self.assembly.parts.len() <= 1 {
                self.discard_last_undo_snapshot();
                return Err("Cannot delete the last remaining part in the assembly.".to_string());
            }
            let Some(part_meta) = self.assembly.parts.get(part_idx).cloned() else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let removed_pid = part_meta.id;
            let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
            let mut kept: Vec<eutactic_core::Atom> = Vec::with_capacity(self.assembly.atoms.len());
            for (i, a) in self.assembly.atoms.iter().enumerate() {
                if a.part_id != removed_pid {
                    old_to_new[i] = Some(kept.len());
                    let mut c = a.clone();
                    if c.part_id > removed_pid {
                        c.part_id -= 1;
                    }
                    kept.push(c);
                }
            }
            for a in &mut kept {
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                        u32::try_from(ni)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
            }
            self.assembly.atoms = kept;
            self.assembly.parts.remove(part_idx);
            for (new_idx, p) in self.assembly.parts.iter_mut().enumerate() {
                p.id = u16::try_from(new_idx).unwrap_or(0);
            }
            self.selected_part = Some(0);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((format!("Deleted {}.", part_meta.name), String::new()));
        }
        let res = self
            .require_editable_recipe_mut("Deleting part")
            .and_then(|rec| {
                let desc = recipe_delete_part(rec, part_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.selected_part = Some(0);
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }
}

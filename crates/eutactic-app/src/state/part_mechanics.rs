//! Coaxial auto-alignment, click-to-mate authoring, bearing setup, part anchors, and motor toggles.

use eutactic_cad::{
    VisualMateKind, VisualMateOptions, compute_coaxial_auto_align_with_options,
    recipe_add_mate_with_options, recipe_translate_part, recipe_update_part_material,
};
use eutactic_core::{AtomicEditOp, Element, KinematicMate, MateCoupling};
use glam::DVec3;

use super::{PartAnchorMode, WorkbenchMode, WorkbenchState};

impl WorkbenchState {
    /// Coaxially aligns `moving_part_id` to `ref_part_id` along a custom axis & clearance target.
    pub fn visual_coaxial_auto_align_with_options(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
        options: VisualMateOptions,
    ) -> Result<(String, Option<String>), String> {
        let align = compute_coaxial_auto_align_with_options(
            &self.assembly,
            moving_part_id,
            ref_part_id,
            mate_kind,
            options,
        );
        let d = align.delta_translation_a;
        let gap_txt = align
            .estimated_clearance_a
            .map_or_else(String::new, |g| format!(" (est. clearance {:.2} Å)", g));
        if self.active_recipe.is_some() {
            self.push_undo_snapshot();
            let part_idx = usize::from(moving_part_id);
            if let Some(ref mut rec) = self.active_recipe {
                recipe_translate_part(rec, part_idx, d.to_array())?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                self.request_rebuild_preserving_undo(false);
                return Ok((
                    format!(
                        "Auto-aligned part by ({:+.1}, {:+.1}, {:+.1}) Å{gap_txt}.",
                        d.x, d.y, d.z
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
            .filter_map(|(i, a)| (a.part_id == moving_part_id).then_some(i))
            .collect();
        if atom_indices.is_empty() {
            return Err("Selected part contains no atoms to align.".to_string());
        }
        let _ = self.apply_direct_edit(&AtomicEditOp::NudgeAtoms {
            atom_indices,
            delta_angstrom: d,
        });
        Ok((
            format!(
                "Auto-aligned part by ({:+.1}, {:+.1}, {:+.1}) Å{gap_txt}.",
                d.x, d.y, d.z
            ),
            None,
        ))
    }

    /// Creates a kinematic mate between `moving_part_id` and `ref_part_id` (or Ground) inside the
    /// active recipe, illuminating the 3D mate axis gizmo and unlocking `Simulate`.
    #[cfg(all(test, feature = "headless"))]
    pub fn visual_add_mate(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
    ) -> Result<(String, String), String> {
        self.visual_add_mate_with_options(
            moving_part_id,
            ref_part_id,
            mate_kind,
            VisualMateOptions::default(),
        )
    }

    /// Creates a kinematic mate with custom axis, gear ratio, screw pitch, or stroke limit.
    pub fn visual_add_mate_with_options(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
        options: VisualMateOptions,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let moving_centroid = {
            let posed = self.assembly.posed_positions();
            let mut min_p = DVec3::splat(f64::INFINITY);
            let mut max_p = DVec3::splat(f64::NEG_INFINITY);
            let mut cnt = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == moving_part_id {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                0.5 * (min_p + max_p)
            } else {
                DVec3::ZERO
            }
        };
        let axis_origin_a = if ref_part_id.is_some() && mate_kind != VisualMateKind::GearMesh {
            let align = compute_coaxial_auto_align_with_options(
                &self.assembly,
                moving_part_id,
                ref_part_id,
                mate_kind,
                options,
            );
            align.axis_origin_a
        } else {
            moving_centroid
        };
        if self.should_edit_assembly_directly() {
            let axis_dir = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
            let moving_name = self.assembly.part_name(moving_part_id).to_string();
            let stroke = options.stroke_limit_a.abs().clamp(0.5, 100.0);
            let pitch = options.screw_pitch_a.abs().clamp(0.5, 50.0);
            let (new_mate, desc) = match mate_kind {
                VisualMateKind::RevoluteBearing => (
                    KinematicMate::Revolute {
                        name: format!("{moving_name} Revolute"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        angle_deg: 0.0,
                        min_deg: -180.0,
                        max_deg: 180.0,
                    },
                    format!(
                        "Added revolute bearing mate on '{moving_name}' about ({:.2}, {:.2}, {:.2}) Å.",
                        axis_origin_a.x, axis_origin_a.y, axis_origin_a.z
                    ),
                ),
                VisualMateKind::PrismaticSlide => (
                    KinematicMate::Prismatic {
                        name: format!("{moving_name} Slide"),
                        part_id: moving_part_id,
                        axis_dir,
                        offset_angstrom: 0.0,
                        min_angstrom: -stroke,
                        max_angstrom: stroke,
                    },
                    format!("Added prismatic slide mate (±{stroke:.1} Å) on '{moving_name}'."),
                ),
                VisualMateKind::HelicalScrew => (
                    KinematicMate::Helical {
                        name: format!("{moving_name} Helical"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        pitch_angstrom: pitch,
                        turns: 0.0,
                        min_turns: -1.0,
                        max_turns: 1.0,
                    },
                    format!("Added helical screw mate ({pitch:.1} Å/rev) on '{moving_name}'."),
                ),
                VisualMateKind::GearMesh => (
                    KinematicMate::Revolute {
                        name: format!("{moving_name} Gear"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        angle_deg: 0.0,
                        min_deg: -180.0,
                        max_deg: 180.0,
                    },
                    format!("Added meshing gear mate on '{moving_name}'."),
                ),
            };
            // Replace any existing mate targeting the same part so Simulate never duplicates DOFs.
            let new_mate_idx = if let Some(existing_idx) = self
                .assembly
                .mates
                .iter()
                .position(|m| m.part_id() == moving_part_id)
            {
                self.assembly.mates[existing_idx] = new_mate;
                existing_idx
            } else {
                self.assembly.mates.push(new_mate);
                self.assembly.mates.len().saturating_sub(1)
            };
            if mate_kind == VisualMateKind::GearMesh
                && let Some(ref_pid) = ref_part_id
                && let Some(driver_idx) = self
                    .assembly
                    .mates
                    .iter()
                    .position(|m| m.part_id() == ref_pid)
                && driver_idx != new_mate_idx
            {
                self.assembly
                    .mate_couplings
                    .retain(|c| c.follower_mate_idx != new_mate_idx);
                self.assembly.mate_couplings.push(MateCoupling {
                    driver_mate_idx: driver_idx,
                    follower_mate_idx: new_mate_idx,
                    ratio: options.gear_ratio,
                });
            }
            self.active_mate_idx = new_mate_idx;
            self.view.active_mate_idx = new_mate_idx;
            self.view.show_mate_gizmo = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((desc, String::new()));
        }
        let moving_idx = usize::from(moving_part_id);
        let ref_idx = ref_part_id.map(usize::from);
        let res = self
            .require_editable_recipe_mut("Adding kinematic mate")
            .and_then(|rec| {
                let desc = recipe_add_mate_with_options(
                    rec,
                    moving_idx,
                    ref_idx,
                    mate_kind,
                    axis_origin_a,
                    options,
                )?;
                let new_mate_idx = rec.mates.len().saturating_sub(1);
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, new_mate_idx, toml))
            });
        match res {
            Ok((desc, new_mate_idx, toml)) => {
                self.active_mate_idx = new_mate_idx;
                self.view.active_mate_idx = new_mate_idx;
                self.view.show_mate_gizmo = true;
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

    /// One-click coaxial bearing setup for any multi-part assembly (especially imported `.pdb`,
    /// `.mmp`, `.mol2`, or LAMMPS `.data` bearings with zero authored mates).
    ///
    /// Detects the symmetry axis (`+Z`, `+X`, or `+Y`) from radial circularity, anchors (freezes)
    /// the enclosing outer housing part (largest radial extent), adds a coaxial `Revolute` mate
    /// on the innermost rotor part, initializes `MachineSim`, and begins live simulation.
    pub fn auto_setup_bearing_from_parts(&mut self) -> Result<String, String> {
        if self.assembly.parts.len() < 2 {
            return Err(
                "Auto-Setup Bearing requires at least 2 parts (an outer housing and an inner rotor)."
                    .to_string(),
            );
        }
        let posed = self.assembly.posed_positions();
        if posed.is_empty() {
            return Err("Assembly contains no atoms.".to_string());
        }
        let total_n = posed.len() as f64;
        let center = posed.iter().copied().fold(DVec3::ZERO, |acc, p| acc + p) / total_n;

        // Detect symmetry axis among (+Z, +X, +Y) by perpendicular-plane circularity.
        let canonical_axes = [
            (DVec3::Z, DVec3::X, DVec3::Y, "+Z"),
            (DVec3::X, DVec3::Y, DVec3::Z, "+X"),
            (DVec3::Y, DVec3::Z, DVec3::X, "+Y"),
        ];
        let mut best_axis = canonical_axes[0];
        let mut best_circ = -1.0_f64;
        for cand in canonical_axes {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &posed {
                let rel = p - center;
                let u = rel.dot(cand.1);
                let v = rel.dot(cand.2);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let su = (max_u - min_u).max(1.0e-6);
            let sv = (max_v - min_v).max(1.0e-6);
            let circ = su.min(sv) / su.max(sv);
            // Prefer +Z on near-ties (within 5%), matching standard bearing coordinates.
            let bonus = if cand.0 == DVec3::Z { 0.05 } else { 0.0 };
            if circ + bonus > best_circ {
                best_circ = circ + bonus;
                best_axis = cand;
            }
        }
        let axis_dir = best_axis.0;
        let axis_label = best_axis.3;

        // Compute per-part mean radial distance from the symmetry axis & atom count.
        let mut part_stats: Vec<(usize, u16, f64, usize, DVec3)> = Vec::new();
        for (idx, pm) in self.assembly.parts.iter().enumerate() {
            let mut r_sum = 0.0_f64;
            let mut centroid_sum = DVec3::ZERO;
            let mut cnt = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == pm.id {
                    let rel = p - center;
                    let radial = rel - axis_dir * rel.dot(axis_dir);
                    r_sum += radial.length();
                    centroid_sum += p;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                part_stats.push((
                    idx,
                    pm.id,
                    r_sum / cnt as f64,
                    cnt,
                    centroid_sum / cnt as f64,
                ));
            }
        }
        if part_stats.len() < 2 {
            return Err("Need at least two non-empty parts to set up a bearing.".to_string());
        }

        // Outer housing = largest mean radius (ties broken by larger atom count);
        // Inner rotor = smallest mean radius (distinct from outer housing).
        part_stats.sort_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        let rotor = part_stats[0];
        let outer = part_stats[part_stats.len() - 1];
        let rotor_idx = rotor.0;
        let rotor_pid = rotor.1;
        let rotor_centroid = rotor.4;
        let outer_idx = outer.0;
        let outer_pid = outer.1;

        let rotor_name = self.assembly.part_name(rotor_pid).to_string();
        let outer_name = self.assembly.part_name(outer_pid).to_string();

        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            // Anchor outer housing, ensure inner rotor is mobile.
            if let Some(p) = self.assembly.parts.get_mut(outer_idx) {
                p.frozen = true;
            }
            if let Some(p) = self.assembly.parts.get_mut(rotor_idx) {
                p.frozen = false;
            }
            for a in &mut self.assembly.atoms {
                if a.part_id == outer_pid {
                    a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
                } else if a.part_id == rotor_pid {
                    a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
                }
            }
            let new_mate = KinematicMate::Revolute {
                name: format!("{rotor_name} Revolute"),
                part_id: rotor_pid,
                axis_origin: rotor_centroid,
                axis_dir,
                angle_deg: 0.0,
                min_deg: -180.0,
                max_deg: 180.0,
            };
            let new_mate_idx = if let Some(existing) = self
                .assembly
                .mates
                .iter()
                .position(|m| m.part_id() == rotor_pid)
            {
                self.assembly.mates[existing] = new_mate;
                existing
            } else {
                self.assembly.mates.push(new_mate);
                self.assembly.mates.len().saturating_sub(1)
            };
            self.selected_part = Some(rotor_pid);
            self.active_mate_idx = new_mate_idx;
            self.view.active_mate_idx = new_mate_idx;
            self.view.show_mate_gizmo = true;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.refresh_pose_and_drc();
            self.init_machine_sim();
            self.machine_playing = self
                .machine_telemetry
                .as_ref()
                .is_some_and(|t| !t.joints.is_empty());
            return Ok(format!(
                "Auto-setup bearing: anchored '{outer_name}', added {axis_label} revolute mate on '{rotor_name}'."
            ));
        }

        // Recipe / recipe-exact preset path.
        let opts = VisualMateOptions {
            axis_dir: axis_dir.to_array(),
            ..VisualMateOptions::default()
        };
        let res = self
            .require_editable_recipe_mut("Auto-setup bearing")
            .and_then(|rec| {
                let _ = recipe_update_part_material(rec, outer_idx, None, None, Some(true))?;
                let _ = recipe_update_part_material(rec, rotor_idx, None, None, Some(false))?;
                let _ = recipe_add_mate_with_options(
                    rec,
                    rotor_idx,
                    Some(outer_idx),
                    VisualMateKind::RevoluteBearing,
                    rotor_centroid,
                    opts,
                )?;
                let new_mate_idx = rec.mates.len().saturating_sub(1);
                Ok(new_mate_idx)
            });
        match res {
            Ok(new_mate_idx) => {
                self.selected_part = Some(rotor_pid);
                self.active_mate_idx = new_mate_idx;
                self.view.active_mate_idx = new_mate_idx;
                self.view.show_mate_gizmo = true;
                self.clear_machine_sim();
                self.request_rebuild_preserving_undo(false);
                Ok(format!(
                    "Auto-setup bearing: anchored '{outer_name}', added {axis_label} revolute mate on '{rotor_name}'."
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Classifies a part's current anchor state (`Free`, `AllAtoms`, or `CarbonBackboneOnly`).
    #[must_use]
    pub fn part_anchor_mode(&self, part_id: u16) -> PartAnchorMode {
        let meta_frozen = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .is_some_and(|p| p.frozen);
        let mut c_total = 0usize;
        let mut c_frozen = 0usize;
        let mut non_c_total = 0usize;
        let mut non_c_frozen = 0usize;
        for a in &self.assembly.atoms {
            if a.part_id != part_id {
                continue;
            }
            let frz = a.flags.contains(eutactic_core::AtomFlags::FROZEN);
            if a.element == Element::C {
                c_total += 1;
                if frz {
                    c_frozen += 1;
                }
            } else {
                non_c_total += 1;
                if frz {
                    non_c_frozen += 1;
                }
            }
        }
        if c_total > 0 && c_frozen == c_total && non_c_total > 0 && non_c_frozen == 0 {
            return PartAnchorMode::CarbonBackboneOnly;
        }
        if meta_frozen
            || (c_total + non_c_total > 0 && c_frozen + non_c_frozen == c_total + non_c_total)
        {
            PartAnchorMode::AllAtoms
        } else {
            PartAnchorMode::Free
        }
    }

    /// Returns `true` if `part_id` currently carries a rotary (`Revolute`/`Helical`) mate or drive.
    #[must_use]
    pub fn part_has_rotary_motor(&self, part_id: u16) -> bool {
        self.assembly.mates.iter().any(|m| {
            m.part_id() == part_id
                && matches!(
                    m,
                    KinematicMate::Revolute { .. } | KinematicMate::Helical { .. }
                )
        }) || self
            .machine_spec_and_drive_scale()
            .is_some_and(|(spec, _)| {
                spec.drives.iter().any(|d| {
                    spec.joints
                        .get(d.target_joint())
                        .is_some_and(|j| j.part_id() == Some(part_id) && j.is_rotational())
                })
            })
    }

    /// Returns `true` if `part_id` currently carries a linear (`Prismatic`) mate or drive.
    #[must_use]
    pub fn part_has_linear_actuator(&self, part_id: u16) -> bool {
        self.assembly
            .mates
            .iter()
            .any(|m| m.part_id() == part_id && matches!(m, KinematicMate::Prismatic { .. }))
            || self
                .machine_spec_and_drive_scale()
                .is_some_and(|(spec, _)| {
                    spec.drives.iter().any(|d| {
                        spec.joints
                            .get(d.target_joint())
                            .is_some_and(|j| j.part_id() == Some(part_id) && !j.is_rotational())
                    })
                })
    }

    /// Detects the best canonical symmetry axis (`+Z`, `+X`, or `+Y`) and centroid for `part_id`.
    fn detect_part_principal_axis(&self, part_id: u16) -> (DVec3, DVec3, &'static str) {
        let posed = self.assembly.posed_positions();
        let mut pts = Vec::new();
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == part_id {
                pts.push(p);
            }
        }
        if pts.is_empty() {
            return (DVec3::ZERO, DVec3::Z, "+Z");
        }
        let center = pts.iter().copied().fold(DVec3::ZERO, |acc, p| acc + p) / (pts.len() as f64);
        let canonical_axes = [
            (DVec3::Z, DVec3::X, DVec3::Y, "+Z"),
            (DVec3::X, DVec3::Y, DVec3::Z, "+X"),
            (DVec3::Y, DVec3::Z, DVec3::X, "+Y"),
        ];
        let mut best = canonical_axes[0];
        let mut best_score = -1.0_f64;
        for cand in canonical_axes {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &pts {
                let rel = p - center;
                let u = rel.dot(cand.1);
                let v = rel.dot(cand.2);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let su = (max_u - min_u).max(1.0e-6);
            let sv = (max_v - min_v).max(1.0e-6);
            let circ = su.min(sv) / su.max(sv);
            let bonus = if cand.0 == DVec3::Z { 0.05 } else { 0.0 };
            if circ + bonus > best_score {
                best_score = circ + bonus;
                best = cand;
            }
        }
        (center, best.0, best.3)
    }

    /// Sets `part_id`'s anchor mode (`Free`, `AllAtoms`, or `CarbonBackboneOnly`) across all
    /// document sources (`Recipe`, `Preset`, and `ImportedStandalone`) with undo support.
    pub fn set_part_anchor_mode(
        &mut self,
        part_id: u16,
        mode: PartAnchorMode,
    ) -> Result<(String, Option<String>), String> {
        let part_idx = self
            .assembly
            .parts
            .iter()
            .position(|p| p.id == part_id)
            .ok_or_else(|| "Selected part is no longer present in the assembly.".to_string())?;
        let part_name = self.assembly.parts[part_idx].name.clone();

        self.push_undo_snapshot();
        let is_frozen = mode != PartAnchorMode::Free;
        self.assembly.parts[part_idx].frozen = is_frozen;
        for a in &mut self.assembly.atoms {
            if a.part_id != part_id {
                continue;
            }
            let freeze_atom = match mode {
                PartAnchorMode::Free => false,
                PartAnchorMode::AllAtoms => true,
                PartAnchorMode::CarbonBackboneOnly => a.element == Element::C,
            };
            if freeze_atom {
                a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
            } else {
                a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
            }
        }

        let mut updated_toml = None;
        if !self.should_edit_assembly_directly()
            && let Some(rec) = self.active_recipe.as_mut()
            && let Some(rp) = rec.parts.get_mut(part_idx)
        {
            rp.frozen = is_frozen;
            rp.freeze_elements = match mode {
                PartAnchorMode::CarbonBackboneOnly => vec![Element::C],
                PartAnchorMode::Free | PartAnchorMode::AllAtoms => Vec::new(),
            };
            updated_toml = rec.to_toml_string().ok();
        }

        self.view.overlay_joint_drives = true;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        if self.active_mode == WorkbenchMode::Simulate || self.has_machine_sim() {
            self.machine_playing = false;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.init_machine_sim();
        }

        let msg = match mode {
            PartAnchorMode::Free => format!("Unfroze '{part_name}' (all atoms mobile)."),
            PartAnchorMode::AllAtoms => format!("Anchored '{part_name}' (all atoms locked)."),
            PartAnchorMode::CarbonBackboneOnly => format!(
                "Locked carbon skeleton of '{part_name}' (C fixed, surface H thermally mobile)."
            ),
        };
        Ok((msg, updated_toml))
    }

    /// Attaches or removes a 1-click virtual **Rotary Motor** or **Linear Actuator** directly on
    /// `part_id`, working seamlessly across Recipes, Presets, and imported `.pdb`/`.mmp` files.
    pub fn toggle_part_motor(
        &mut self,
        part_id: u16,
        is_rotary: bool,
    ) -> Result<(String, Option<String>), String> {
        let part_idx = self
            .assembly
            .parts
            .iter()
            .position(|p| p.id == part_id)
            .ok_or_else(|| "Selected part is no longer present in the assembly.".to_string())?;
        let part_name = self.assembly.parts[part_idx].name.clone();

        let existing_idx = self.assembly.mates.iter().position(|m| {
            m.part_id() == part_id
                && if is_rotary {
                    matches!(
                        m,
                        KinematicMate::Revolute { .. } | KinematicMate::Helical { .. }
                    )
                } else {
                    matches!(m, KinematicMate::Prismatic { .. })
                }
        });

        let kind_label = if is_rotary {
            "Rotary Motor"
        } else {
            "Linear Actuator"
        };

        let mate_matches_slug = |m: &eutactic_cad::RecipeMate, slug: &str| match m {
            eutactic_cad::RecipeMate::Fixed { part, .. }
            | eutactic_cad::RecipeMate::Revolute { part, .. }
            | eutactic_cad::RecipeMate::Prismatic { part, .. }
            | eutactic_cad::RecipeMate::Helical { part, .. } => part == slug,
        };
        let joint_matches_slug = |j: &eutactic_cad::RecipeMachineJoint, slug: &str| match j {
            eutactic_cad::RecipeMachineJoint::RevoluteBearing { part, .. }
            | eutactic_cad::RecipeMachineJoint::PrismaticSlide { part, .. }
            | eutactic_cad::RecipeMachineJoint::HelicalScrew { part, .. }
            | eutactic_cad::RecipeMachineJoint::FreeRigidBody { part, .. }
            | eutactic_cad::RecipeMachineJoint::CompliantFlexure { part, .. } => part == slug,
            eutactic_cad::RecipeMachineJoint::GearMesh { .. }
            | eutactic_cad::RecipeMachineJoint::HardStop { .. } => false,
        };

        self.push_undo_snapshot();
        if let Some(m_idx) = existing_idx {
            self.assembly.mates.remove(m_idx);
            let mut updated_toml = None;
            if !self.should_edit_assembly_directly()
                && let Some(rec) = self.active_recipe.as_mut()
                && let Some(slug) = rec.parts.get(part_idx).map(|p| p.id.clone())
            {
                rec.mates.retain(|m| !mate_matches_slug(m, &slug));
                if let Some(ref mut mach) = rec.machine {
                    mach.joints.retain(|j| !joint_matches_slug(j, &slug));
                }
                updated_toml = rec.to_toml_string().ok();
            }
            self.active_mate_idx = self
                .active_mate_idx
                .min(self.assembly.mates.len().saturating_sub(1));
            self.view.active_mate_idx = self.active_mate_idx;
            self.machine_playing = false;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.gpu_dirty = true;
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((
                format!("Removed {kind_label} from '{part_name}'."),
                updated_toml,
            ));
        }

        let (centroid, axis_dir, axis_label) = self.detect_part_principal_axis(part_id);
        self.assembly.parts[part_idx].frozen = false;
        for a in &mut self.assembly.atoms {
            if a.part_id == part_id {
                a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
            }
        }

        let new_mate = if is_rotary {
            KinematicMate::Revolute {
                name: format!("{part_name} Rotary Motor"),
                part_id,
                axis_origin: centroid,
                axis_dir,
                angle_deg: 0.0,
                min_deg: -180.0,
                max_deg: 180.0,
            }
        } else {
            KinematicMate::Prismatic {
                name: format!("{part_name} Linear Actuator"),
                part_id,
                axis_dir,
                offset_angstrom: 0.0,
                min_angstrom: -12.0,
                max_angstrom: 12.0,
            }
        };

        let new_mate_idx = if let Some(prev) = self
            .assembly
            .mates
            .iter()
            .position(|m| m.part_id() == part_id)
        {
            self.assembly.mates[prev] = new_mate;
            prev
        } else {
            self.assembly.mates.push(new_mate);
            self.assembly.mates.len().saturating_sub(1)
        };

        let mut updated_toml = None;
        if !self.should_edit_assembly_directly()
            && let Some(rec) = self.active_recipe.as_mut()
        {
            if let Some(rp) = rec.parts.get_mut(part_idx) {
                rp.frozen = false;
                rp.freeze_elements.clear();
            }
            let opts = VisualMateOptions {
                axis_dir: axis_dir.to_array(),
                ..VisualMateOptions::default()
            };
            let vkind = if is_rotary {
                VisualMateKind::RevoluteBearing
            } else {
                VisualMateKind::PrismaticSlide
            };
            let _ = recipe_add_mate_with_options(rec, part_idx, None, vkind, centroid, opts);
            let slug = rec.parts.get(part_idx).map(|p| p.id.clone());
            if let Some(ref s) = slug
                && let Some(ref mach) = rec.machine
                && !mach.joints.iter().any(|j| joint_matches_slug(j, s))
            {
                rec.machine = None;
            }
            updated_toml = rec.to_toml_string().ok();
        }

        self.selected_part = Some(part_id);
        self.active_mate_idx = new_mate_idx;
        self.view.active_mate_idx = new_mate_idx;
        self.view.overlay_joint_drives = true;
        self.active_mode = WorkbenchMode::Simulate;
        self.machine_playing = false;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_fluid_sites.clear();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        self.init_machine_sim();

        Ok((
            format!("Attached {axis_label} {kind_label} to '{part_name}'."),
            updated_toml,
        ))
    }
}

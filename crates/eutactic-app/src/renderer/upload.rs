//! Assembly GPU buffer upload, incremental sculpt/fluid/factory patching, and part-transform updates.

use bytemuck::Zeroable;
use eutactic_core::{Aabb, Assembly, AtomFlags, DfmSiteStatus, DrcSeverity, Element, SubboxRole};
use glam::{DVec3, Vec3};

use super::ao_cpu::{
    clearance_color, compute_baked_cavity_ao_and_interior, compute_bulk_interior_only, heat_ramp,
    part_palette, rendered_atom_radius, surface_charge_color,
};
use super::overlays::{
    ShapeFillHandle, TransformGizmoMode, append_approach_cone_overlays,
    append_freehand_ghost_overlays, append_joint_drive_overlays, append_shape_fill_overlays,
    append_transform_gizmo_overlays, push_cone_arrowhead, push_gizmo_ring, push_overlay_capsule,
};
use super::{
    AtomicRenderer, BOND_SHAPE_CAPSULE, GpuAtom, GpuBond, GpuGizmoArc, IDENTITY_MAT4, RenderStyle,
    SceneDiagnostics, ViewportLens, ViewportSettings, WORLD_OVERLAY_PART, create_bind_group,
    create_shadow_bind_group, create_storage_buf,
};

impl AtomicRenderer {
    /// Uploads posed atom & bond impostors to GPU storage buffers.
    pub fn upload_assembly(
        &mut self,
        assembly: &Assembly,
        diag: SceneDiagnostics<'_>,
        settings: ViewportSettings,
        refit_camera: bool,
    ) {
        let drc = diag.drc;
        let dfm = diag.dfm;
        let per_atom_strain = diag.per_atom_strain;
        let per_atom_force = diag.per_atom_force;
        self.factory_static_surface_len = None;
        self.factory_wp_slot_cap = 0;
        self.factory_prev_wp_len = 0;
        self.factory_base_atom_count = 0;
        // Upload rest coordinates into `atom_buf` and express kinematic mates via GPU
        // `part_transforms` so scrubbing mates takes `< 5 µs` with zero buffer rebuilds or
        // double-transforms when entering `Simulate`.
        let rest_positions: Vec<DVec3> = assembly
            .atoms
            .iter()
            .map(eutactic_core::Atom::position)
            .collect();
        let mate_rigid_tfs = assembly.part_rigid_transforms();
        let n = assembly.atoms.len();
        self.scene_bounds = assembly.posed_bounds();
        if let Some(bb) = self.scene_bounds {
            self.camera.set_scene_bounds(bb);
            if refit_camera {
                self.camera.fit_bounds(bb);
            }
        }

        // Precompute per-atom multi-selection mask for O(1) 3D halo lookup.
        let mut batch_selected_mask: Vec<bool> = Vec::new();
        if !diag.selected_atoms.is_empty() {
            batch_selected_mask.resize(n, false);
            for &sel_idx in diag.selected_atoms {
                if let Some(slot) = batch_selected_mask.get_mut(sel_idx) {
                    *slot = true;
                }
            }
        }

        // Precompute per-atom DRC severity map for fast O(1) coloring.
        let mut atom_drc_level = vec![0u8; n];
        for f in &drc.findings {
            let lvl = match f.severity {
                DrcSeverity::Error => 2,
                DrcSeverity::Warning => 1,
                DrcSeverity::Advisory => 0,
            };
            if let Some(s) = atom_drc_level.get_mut(f.primary_atom) {
                *s = (*s).max(lvl);
            }
            if let Some(sec) = f.secondary_atom
                && let Some(s) = atom_drc_level.get_mut(sec)
            {
                *s = (*s).max(lvl);
            }
        }

        let mut visible_parts = vec![true; assembly.parts.len().max(1)];
        let mut frozen_parts = vec![false; assembly.parts.len().max(1)];
        let mut any_frozen_part = false;
        for part in &assembly.parts {
            if let Some(slot) = visible_parts.get_mut(usize::from(part.id)) {
                *slot = part.visible;
            }
            if let Some(slot) = frozen_parts.get_mut(usize::from(part.id)) {
                *slot = part.frozen;
                any_frozen_part |= part.frozen;
            }
        }

        // Fast spatial-hash baked per-atom cavity Ambient Occlusion + bulk-interior occlusion tags.
        // When Live GPU Neural Cavity AO (or Off) is active, skip the 5.6 Å CPU AO bake completely
        // and only run the ~15× faster 2.25 Å bulk-interior seal check in Space-Filling mode.
        let needs_classic_ao = settings.cavity_ao.effective(self.cavity_ao.has_weights())
            == crate::cavity_ao::CavityAoMode::ClassicCpu;
        let ao_key = (
            diag.geometry_rev,
            n,
            settings.hide_hydrogens,
            needs_classic_ao,
            visible_parts.clone(),
        );
        let can_reuse_ao = self.cached_ao.len() == n
            && self.cached_bulk_interior.len() == n
            && (self.cached_ao_key.as_ref() == Some(&ao_key)
                || (diag.reuse_cached_ao
                    && self.cached_ao_key.as_ref().is_some_and(|k| {
                        k.1 == n
                            && k.2 == settings.hide_hydrogens
                            && k.3 == needs_classic_ao
                            && k.4 == visible_parts
                    })));
        if !can_reuse_ao {
            let (ao_vals, interior_flags) = if needs_classic_ao {
                compute_baked_cavity_ao_and_interior(
                    assembly,
                    &rest_positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                )
            } else {
                let interior = compute_bulk_interior_only(
                    assembly,
                    &rest_positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                );
                (vec![1.0_f32; n], interior)
            };
            self.cached_ao = ao_vals;
            self.cached_bulk_interior = interior_flags;
            self.cached_ao_key = Some(ao_key);
        }
        let ao_values = &self.cached_ao;
        let bulk_interior = &self.cached_bulk_interior;

        let mut reactive_atom_mark = vec![false; n];
        if settings.overlay_reactive_events {
            if let Some(formed) = diag.formed_bonds {
                for &(a, b) in formed {
                    if let Some(s) = reactive_atom_mark.get_mut(a) {
                        *s = true;
                    }
                    if let Some(s) = reactive_atom_mark.get_mut(b) {
                        *s = true;
                    }
                }
            }
            if let Some(broken) = diag.broken_bonds {
                for &(a, b) in broken {
                    if let Some(s) = reactive_atom_mark.get_mut(a) {
                        *s = true;
                    }
                    if let Some(s) = reactive_atom_mark.get_mut(b) {
                        *s = true;
                    }
                }
            }
        }

        let mut surface_atoms = Vec::with_capacity(n);
        let mut surface_indices = Vec::with_capacity(n);
        let mut interior_atoms = Vec::new();
        let mut interior_indices = Vec::new();
        self.cached_positions.clear();
        self.cached_positions.reserve(n);
        self.cached_radii.clear();
        self.cached_radii.reserve(n);
        self.cached_cut_exempt.clear();
        self.cached_cut_exempt.reserve(n);
        self.cached_part_ids.clear();
        self.cached_part_ids.reserve(n);
        self.cached_bond_slots.clear();

        for (idx, (atom, pos)) in assembly.atoms.iter().zip(rest_positions.iter()).enumerate() {
            let p3 = Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32);
            let is_vis = visible_parts
                .get(usize::from(atom.part_id))
                .copied()
                .unwrap_or(true)
                && !(settings.hide_hydrogens && atom.element == Element::H);
            let radius = if is_vis {
                match settings.render_style {
                    RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                    RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                    RenderStyle::CovalentLattice => 0.21,
                }
            } else {
                0.0
            };

            self.cached_positions.push(p3);
            self.cached_radii.push(radius);
            self.cached_part_ids.push(atom.part_id);

            let drc_lvl = atom_drc_level.get(idx).copied().unwrap_or(0);
            let clearance = drc
                .per_atom_clearance_angstrom
                .get(idx)
                .copied()
                .unwrap_or(f32::INFINITY);

            let strain_ev = per_atom_strain.get(idx).copied().unwrap_or(0.0);
            let force_mag = per_atom_force.get(idx).copied().unwrap_or(0.0);

            let dfm_status = dfm
                .and_then(|rep| rep.per_atom_status.get(idx).copied())
                .unwrap_or(DfmSiteStatus::Interior);
            let subbox_role = diag.subbox_roles.and_then(|roles| roles.get(idx).copied());

            let [sem_ok, sem_warn, sem_err] = settings.semantic_colors;
            let rgb = match settings.lens {
                ViewportLens::ElementCpk => atom.element.palette_rgb(settings.element_palette),
                ViewportLens::Subassembly => part_palette(atom.part_id),
                ViewportLens::ClearanceMap => clearance_color(clearance, settings.semantic_colors),
                ViewportLens::AtomicDrc => match drc_lvl {
                    2 => sem_err,
                    1 => sem_warn,
                    _ => [0.34, 0.35, 0.37],
                },
                ViewportLens::StrainEnergy => heat_ramp((strain_ev / 0.45).clamp(0.0, 1.0)),
                ViewportLens::ResidualForce => heat_ramp((force_mag / 3.0).clamp(0.0, 1.0)),
                ViewportLens::AtomicDfm => {
                    let chem_risk = if settings.dfm_chemical_heatmap {
                        dfm.and_then(|rep| rep.per_atom_yield_risk.get(idx).copied())
                            .filter(|&r| r >= 0.0)
                    } else {
                        None
                    };
                    if let Some(r) = chem_risk {
                        if dfm_status == DfmSiteStatus::Blocked {
                            sem_err
                        } else {
                            let t = r.clamp(0.0, 1.0);
                            if t < 0.5 {
                                let u = t * 2.0;
                                [
                                    sem_ok[0] + (sem_warn[0] - sem_ok[0]) * u,
                                    sem_ok[1] + (sem_warn[1] - sem_ok[1]) * u,
                                    sem_ok[2] + (sem_warn[2] - sem_ok[2]) * u,
                                ]
                            } else {
                                let u = (t - 0.5) * 2.0;
                                [
                                    sem_warn[0] + (sem_err[0] - sem_warn[0]) * u,
                                    sem_warn[1] + (sem_err[1] - sem_warn[1]) * u,
                                    sem_warn[2] + (sem_err[2] - sem_warn[2]) * u,
                                ]
                            }
                        }
                    } else {
                        match dfm_status {
                            DfmSiteStatus::Clear => sem_ok,
                            DfmSiteStatus::Tight => sem_warn,
                            DfmSiteStatus::Blocked => sem_err,
                            DfmSiteStatus::Interior => [0.32, 0.34, 0.37],
                        }
                    }
                }
                ViewportLens::SubboxCoupling => {
                    if atom.flags.contains(AtomFlags::ACTIVE_SITE) {
                        sem_err
                    } else {
                        match subbox_role {
                            Some(SubboxRole::SpringCoupled) => sem_warn,
                            Some(SubboxRole::BoundaryFixed) => [0.36, 0.42, 0.54],
                            Some(SubboxRole::CapHydrogen) => settings.selection_accent,
                            Some(SubboxRole::Active) | None => {
                                atom.element.palette_rgb(settings.element_palette)
                            }
                        }
                    }
                }
                ViewportLens::RelaxedDrift => {
                    if let Some(&disp_a) = diag.per_atom_drift_a.get(idx) {
                        // 0.00 Å (cool teal-slate) -> 0.25 Å (amber) -> >= 0.55 Å (crimson)
                        let t = (disp_a / 0.55).clamp(0.0, 1.0);
                        heat_ramp(t)
                    } else {
                        [0.34, 0.36, 0.40]
                    }
                }
                ViewportLens::SurfaceCharge => {
                    let q_e = diag.per_atom_charge_e.get(idx).copied().unwrap_or(0.0);
                    surface_charge_color(q_e)
                }
            };

            let drift_a = diag.per_atom_drift_a.get(idx).copied().unwrap_or(0.0);
            let is_caliper = settings.caliper_atoms.contains(&Some(idx));
            let is_batch_selected = batch_selected_mask.get(idx).copied().unwrap_or(false);
            let is_reactive_evt = reactive_atom_mark.get(idx).copied().unwrap_or(false);
            let state = if settings.selected_atom == Some(idx) || is_caliper || is_batch_selected {
                1u32
            } else if (settings.lens == ViewportLens::AtomicDrc && drc_lvl == 2)
                || (settings.lens == ViewportLens::AtomicDfm
                    && dfm_status == DfmSiteStatus::Blocked)
                || (settings.lens == ViewportLens::RelaxedDrift && drift_a >= 0.40)
            {
                2u32
            } else if (settings.lens == ViewportLens::AtomicDrc && drc_lvl == 1)
                || (settings.lens == ViewportLens::AtomicDfm && dfm_status == DfmSiteStatus::Tight)
                || (settings.lens == ViewportLens::RelaxedDrift && drift_a >= 0.18)
            {
                3u32
            } else if is_reactive_evt {
                7u32
            } else if settings.overlay_bearing_clearance && clearance.is_finite() && clearance < 4.0
            {
                if clearance < 2.6 {
                    6u32
                } else if clearance < 3.2 {
                    5u32
                } else {
                    4u32
                }
            } else {
                0u32
            };

            let part_is_housing = if any_frozen_part {
                frozen_parts
                    .get(usize::from(atom.part_id))
                    .copied()
                    .unwrap_or(false)
            } else {
                atom.part_id == 0
            };
            let cut_exempt = u32::from(!part_is_housing);
            self.cached_cut_exempt.push(!part_is_housing);
            let ao = ao_values.get(idx).copied().unwrap_or(1.0);
            let is_interior = bulk_interior.get(idx).copied().unwrap_or(false) && state == 0;

            let gpu_atom = GpuAtom {
                pos_radius: [p3.x, p3.y, p3.z, radius],
                color_ao: [rgb[0], rgb[1], rgb[2], ao],
                flags: [
                    state,
                    cut_exempt,
                    u32::from(is_interior),
                    u32::from(atom.part_id),
                ],
            };
            if is_interior {
                interior_atoms.push(gpu_atom);
                interior_indices.push(idx);
            } else {
                surface_atoms.push(gpu_atom);
                surface_indices.push(idx);
            }
        }

        // Append 3D Freehand Draw ghost preview spheres & Box-Fill handle spheres directly to
        // `surface_atoms` so they are always rendered regardless of Space-Filling interior culling
        // and never pollute `cached_positions` atom indices.
        if let Some(ghost) = diag.freehand_ghost {
            for &(pos, elem, is_primary) in &ghost.ghost_atoms {
                let (vis_pos, rad) = if is_primary {
                    if settings.render_style == RenderStyle::SpaceFilling
                        && let Some(anchor) = ghost.hovered_anchor
                    {
                        let r_hov = rendered_atom_radius(anchor.element, settings.render_style);
                        let axis = anchor.outward_dir.normalize_or(Vec3::Z);
                        let bead_r = (elem.display_radius_angstrom() * 0.95).clamp(0.38, 0.62);
                        (anchor.center + axis * (r_hov + bead_r + 0.22), bead_r)
                    } else {
                        (pos, (elem.display_radius_angstrom() * 0.92).max(0.42))
                    }
                } else {
                    (pos, 0.34)
                };
                let cpk = elem.palette_rgb(settings.element_palette);
                let rgb = if is_primary {
                    [
                        cpk[0] * 0.45 + 0.14,
                        cpk[1] * 0.45 + 0.50,
                        cpk[2] * 0.45 + 0.54,
                    ]
                } else {
                    [0.24, 0.78, 0.86]
                };
                surface_atoms.push(GpuAtom {
                    pos_radius: [vis_pos.x, vis_pos.y, vis_pos.z, rad],
                    color_ao: [rgb[0], rgb[1], rgb[2], 1.0],
                    flags: [if is_primary { 1 } else { 7 }, 1, 0, WORLD_OVERLAY_PART],
                });
            }
        }
        if let Some(sf) = diag.shape_fill {
            let max_h = sf.half_extents.max_element().max(3.0);
            let handle_r = (max_h * 0.085).clamp(0.48, 1.35);
            for handle in ShapeFillHandle::FACE_HANDLES {
                let pos = handle.world_pos(sf);
                let is_active = sf.active_handle == Some(handle);
                let rgb = if is_active {
                    [0.98, 0.84, 0.24]
                } else {
                    match handle {
                        ShapeFillHandle::Center => [0.22, 0.86, 0.94],
                        ShapeFillHandle::PosX | ShapeFillHandle::NegX => [0.95, 0.38, 0.34],
                        ShapeFillHandle::PosY | ShapeFillHandle::NegY => [0.28, 0.88, 0.52],
                        ShapeFillHandle::PosZ | ShapeFillHandle::NegZ => [0.34, 0.66, 0.98],
                        ShapeFillHandle::RotateX
                        | ShapeFillHandle::RotateY
                        | ShapeFillHandle::RotateZ => [0.98, 0.84, 0.24],
                    }
                };
                surface_atoms.push(GpuAtom {
                    pos_radius: [
                        pos.x,
                        pos.y,
                        pos.z,
                        if is_active { handle_r * 1.28 } else { handle_r },
                    ],
                    color_ao: [rgb[0], rgb[1], rgb[2], 1.0],
                    flags: [if is_active { 1 } else { 0 }, 1, 0, WORLD_OVERLAY_PART],
                });
            }
        }

        let surface_count = surface_atoms.len();
        surface_atoms.extend_from_slice(&interior_atoms);
        let gpu_atoms = surface_atoms;
        self.atom_to_gpu_slot.clear();
        self.atom_to_gpu_slot.resize(n, usize::MAX);
        for (slot, &atom_idx) in surface_indices.iter().enumerate() {
            if let Some(s) = self.atom_to_gpu_slot.get_mut(atom_idx) {
                *s = slot;
            }
        }
        for (offset, &atom_idx) in interior_indices.iter().enumerate() {
            if let Some(s) = self.atom_to_gpu_slot.get_mut(atom_idx) {
                *s = surface_count + offset;
            }
        }
        self.cached_gpu_atoms = gpu_atoms;
        let gpu_atoms = &self.cached_gpu_atoms;

        // Reserve a tail block after solid atoms so live 6-DOF fluid molecules patch in `< 10 µs`
        // without rebuilding solid geometry or recomputing cavity AO.
        const FLUID_SITE_TAIL_CAP: usize = 2_048;
        let needed_atom_cap = gpu_atoms.len() + FLUID_SITE_TAIL_CAP;
        let mut rebind = false;
        if needed_atom_cap > self.atom_capacity {
            self.atom_capacity = needed_atom_cap.next_power_of_two().max(16_384);
            self.atom_buf = create_storage_buf(
                &self.device,
                "eutactic-atoms",
                self.atom_capacity,
                std::mem::size_of::<GpuAtom>(),
            );
            rebind = true;
        }
        if !gpu_atoms.is_empty() {
            self.queue
                .write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(gpu_atoms));
        }
        self.surface_atom_count = u32::try_from(surface_count).unwrap_or(0);
        self.atom_count = u32::try_from(gpu_atoms.len()).unwrap_or(0);
        self.fluid_tail_offset = self.atom_count;
        self.fluid_tail_cap = self.atom_capacity.saturating_sub(gpu_atoms.len());
        self.fluid_site_count = 0;
        self.cached_fluid_atoms.clear();
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;

        // Upload covalent bonds for Ball & Stick and Covalent Lattice (skipped in Space-Filling where vdW spheres enclose bonds).
        let mut gpu_bonds: Vec<GpuBond> = Vec::new();
        let draw_bonds = settings.show_bonds
            && settings.render_style != RenderStyle::SpaceFilling
            && n <= 150_000;
        if draw_bonds {
            let bond_r = if settings.render_style == RenderStyle::CovalentLattice {
                0.16
            } else {
                0.14
            };
            if let Some(dyn_bonds) = diag.dynamic_bonds {
                let formed = diag.formed_bonds.unwrap_or(&[]);
                for db in dyn_bonds {
                    let i = db.a;
                    let j = db.b;
                    let r_i = self.cached_radii.get(i).copied().unwrap_or(0.0);
                    let r_j = self.cached_radii.get(j).copied().unwrap_or(0.0);
                    if r_i <= 0.0 || r_j <= 0.0 {
                        continue;
                    }
                    let (Some(&pa), Some(&pb), Some(atom_i)) = (
                        self.cached_positions.get(i),
                        self.cached_positions.get(j),
                        assembly.atoms.get(i),
                    ) else {
                        continue;
                    };
                    let part_is_housing = if any_frozen_part {
                        frozen_parts
                            .get(usize::from(atom_i.part_id))
                            .copied()
                            .unwrap_or(false)
                    } else {
                        atom_i.part_id == 0
                    };
                    let cut_exempt = if part_is_housing { 0.0 } else { 1.0 };
                    let ao_i = ao_values.get(i).copied().unwrap_or(1.0);
                    let ao_j = ao_values.get(j).copied().unwrap_or(1.0);
                    let is_formed = formed.binary_search(&(i, j)).is_ok();
                    let is_stretched = db.stretch_ratio() > 1.12;
                    let (rgb, radius_scale, dim) = if is_formed {
                        ([0.16, 0.88, 0.48], 1.25_f32, 1.0_f32)
                    } else if is_stretched {
                        ([0.96, 0.68, 0.16], 1.15_f32, 0.96_f32)
                    } else {
                        let d = if settings.lens == ViewportLens::AtomicDrc {
                            0.45
                        } else {
                            0.85 * (0.5 * (ao_i + ao_j))
                        };
                        ([0.58, 0.59, 0.62], 1.0_f32, d)
                    };
                    let part_b = assembly
                        .atoms
                        .get(j)
                        .map_or(u32::from(atom_i.part_id), |aj| u32::from(aj.part_id));
                    let bond_rec = GpuBond {
                        a_pos: [pa.x, pa.y, pa.z, bond_r * radius_scale],
                        b_pos: [pb.x, pb.y, pb.z, dim],
                        color: [rgb[0], rgb[1], rgb[2], cut_exempt],
                        part_ids: [u32::from(atom_i.part_id), part_b, 0, 0],
                    };
                    self.cached_bond_slots.push((i, j, bond_rec));
                    gpu_bonds.push(bond_rec);
                }
            } else {
                for (i, atom) in assembly.atoms.iter().enumerate() {
                    let r_i = self.cached_radii.get(i).copied().unwrap_or(0.0);
                    if r_i <= 0.0 {
                        continue;
                    }
                    let Some(&pa) = self.cached_positions.get(i) else {
                        continue;
                    };
                    let part_is_housing = if any_frozen_part {
                        frozen_parts
                            .get(usize::from(atom.part_id))
                            .copied()
                            .unwrap_or(false)
                    } else {
                        atom.part_id == 0
                    };
                    let cut_exempt = if part_is_housing { 0.0 } else { 1.0 };
                    let ao_i = ao_values.get(i).copied().unwrap_or(1.0);
                    for bond in &atom.bonds {
                        let j = bond.target();
                        if j <= i {
                            continue;
                        }
                        let r_j = self.cached_radii.get(j).copied().unwrap_or(0.0);
                        if r_j <= 0.0 {
                            continue;
                        }
                        let Some(&pb) = self.cached_positions.get(j) else {
                            continue;
                        };
                        let ao_j = ao_values.get(j).copied().unwrap_or(1.0);
                        let dim = if settings.lens == ViewportLens::AtomicDrc {
                            0.45
                        } else {
                            0.85 * (0.5 * (ao_i + ao_j))
                        };
                        let part_b = assembly
                            .atoms
                            .get(j)
                            .map_or(u32::from(atom.part_id), |aj| u32::from(aj.part_id));
                        let bond_rec = GpuBond {
                            a_pos: [pa.x, pa.y, pa.z, bond_r],
                            b_pos: [pb.x, pb.y, pb.z, dim],
                            color: [0.58, 0.59, 0.62, cut_exempt],
                            part_ids: [u32::from(atom.part_id), part_b, 0, 0],
                        };
                        self.cached_bond_slots.push((i, j, bond_rec));
                        gpu_bonds.push(bond_rec);
                    }
                }
            }
        }

        // Always render reactive event bond markers (newly formed emerald / broken crimson-amber)
        // when the Reactive Event Markers overlay is enabled, even in Space-Filling mode.
        if settings.overlay_reactive_events {
            if let Some(formed) = diag.formed_bonds {
                for &(a, b) in formed {
                    if let (Some(&pa), Some(&pb)) =
                        (self.cached_positions.get(a), self.cached_positions.get(b))
                    {
                        let pa_part = self
                            .cached_part_ids
                            .get(a)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        let pb_part = self
                            .cached_part_ids
                            .get(b)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        gpu_bonds.push(GpuBond {
                            a_pos: [pa.x, pa.y, pa.z, 0.23],
                            b_pos: [pb.x, pb.y, pb.z, 1.0],
                            color: [0.16, 0.94, 0.58, 1.0],
                            part_ids: [pa_part, pb_part, 0, 0],
                        });
                    }
                }
            }
            if let Some(broken) = diag.broken_bonds {
                for &(a, b) in broken {
                    if let (Some(&pa), Some(&pb)) =
                        (self.cached_positions.get(a), self.cached_positions.get(b))
                    {
                        let pa_part = self
                            .cached_part_ids
                            .get(a)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        let pb_part = self
                            .cached_part_ids
                            .get(b)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        // Render two short separated cleavage ticks near the endpoints to show bond cleavage.
                        let d = pb - pa;
                        let p_mid_a = pa + d * 0.34;
                        let p_mid_b = pb - d * 0.34;
                        for (s, e) in [(pa, p_mid_a), (p_mid_b, pb)] {
                            gpu_bonds.push(GpuBond {
                                a_pos: [s.x, s.y, s.z, 0.17],
                                b_pos: [e.x, e.y, e.z, 0.95],
                                color: [0.96, 0.34, 0.22, 1.0],
                                part_ids: [pa_part, pb_part, 0, 0],
                            });
                        }
                    }
                }
            }
        }

        // Collect exact analytical 3D torus-arc gizmo overlays (zero polygonization at any zoom).
        let mut gizmo_arcs: Vec<GpuGizmoArc> = Vec::new();

        // Render 3D directional torque/thrust drive indicators on actively driven joints in `Simulate`.
        if settings.overlay_joint_drives && !diag.joint_drives.is_empty() {
            append_joint_drive_overlays(&mut gpu_bonds, &mut gizmo_arcs, diag.joint_drives);
        }

        // Render 3D 5-axis tooltip approach cone & 300 K thermal jitter sphere in `Place` mode.
        if let Some(cone) = diag.approach_cone {
            append_approach_cone_overlays(&mut gpu_bonds, &mut gizmo_arcs, cone);
        }

        // Render interactive 3D Part Transform Gizmo (Translate arrows or Rotate rings) on selected part.
        if let Some(gizmo) = diag.transform_gizmo
            && matches!(
                gizmo.mode,
                TransformGizmoMode::Translate | TransformGizmoMode::Rotate
            )
        {
            append_transform_gizmo_overlays(&mut gpu_bonds, &mut gizmo_arcs, gizmo);
        }

        // Render live 3D closest-pair inter-part clearance beam, halo rings, and caliper arch
        // while Move/Rotate gizmo is active.
        if let Some(pair) = diag.closest_pair {
            let col = if pair.distance_a < 2.6 {
                [0.98, 0.24, 0.24, 1.0]
            } else if pair.distance_a < 3.2 {
                [0.98, 0.72, 0.18, 1.0]
            } else if pair.distance_a <= 3.85 {
                [0.20, 0.94, 0.58, 1.0]
            } else {
                [0.32, 0.82, 0.98, 1.0]
            };
            // Primary clearance strut between exact closest atom centers.
            push_overlay_capsule(&mut gpu_bonds, pair.pos_a, pair.pos_b, 0.34, col, 1.0);
            let dir = (pair.pos_b - pair.pos_a).normalize_or(Vec3::X);
            let ref_up = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
            let u_vec = dir.cross(ref_up).normalize_or(Vec3::Y);
            let v_vec = dir.cross(u_vec).normalize_or(Vec3::Z);
            // Caliper arch lifted perpendicular (+Z preferred) to the beam so it rises cleanly
            // above large vdW space-filling spheres and meshing gear teeth.
            let up_vec = if v_vec.z < 0.0 { -v_vec } else { v_vec };
            let lift = up_vec * 5.2;
            let top_a = pair.pos_a + lift;
            let top_b = pair.pos_b + lift;
            for (p0, p1, rad) in [
                (pair.pos_a, top_a, 0.22_f32),
                (pair.pos_b, top_b, 0.22_f32),
                (top_a, top_b, 0.30_f32),
            ] {
                push_overlay_capsule(&mut gpu_bonds, p0, p1, rad, col, 0.98);
            }
            // Smooth analytical end-cap halo rings clearing carbon/hydrogen vdW radii (1.70 Å).
            let ring_r = 2.05_f32;
            for center in [pair.pos_a, pair.pos_b] {
                push_gizmo_ring(&mut gizmo_arcs, center, dir, u_vec, ring_r, 0.18, col, 0.98);
            }
        }

        // Render live 3D Surface Chemistry & Doping zone boundary wireframe preview.
        if let Some(zone) = diag.chemistry_zone {
            let wire_r = (zone.radius_a * 0.014).clamp(0.09, 0.24);
            let col = if zone.is_planar {
                [0.30, 0.86, 0.98, 1.0]
            } else if zone.is_outer {
                [0.98, 0.74, 0.24, 1.0]
            } else {
                [0.24, 0.94, 0.64, 1.0]
            };
            let r = zone.radius_a.max(1.5);
            if zone.is_planar {
                let z = zone.origin.z + zone.plane_z_a;
                let center = Vec3::new(zone.origin.x, zone.origin.y, z);
                push_gizmo_ring(
                    &mut gizmo_arcs,
                    center,
                    Vec3::Z,
                    Vec3::X,
                    r,
                    wire_r,
                    col,
                    0.92,
                );
                for (dx, dy) in [(r, 0.0), (0.0, r)] {
                    let p0 = Vec3::new(zone.origin.x - dx, zone.origin.y - dy, z);
                    let p1 = Vec3::new(zone.origin.x + dx, zone.origin.y + dy, z);
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, wire_r * 0.75, col, 0.72);
                }
            } else {
                let hh = zone.half_height_a.max(4.0);
                for z_val in [zone.origin.z - hh, zone.origin.z, zone.origin.z + hh] {
                    push_gizmo_ring(
                        &mut gizmo_arcs,
                        Vec3::new(zone.origin.x, zone.origin.y, z_val),
                        Vec3::Z,
                        Vec3::X,
                        r,
                        wire_r,
                        col,
                        0.92,
                    );
                }
                for rib in 0..8usize {
                    let ang = std::f32::consts::TAU * (rib as f32) / 8.0;
                    let x = zone.origin.x + r * ang.cos();
                    let y = zone.origin.y + r * ang.sin();
                    let p0 = Vec3::new(x, y, zone.origin.z - hh);
                    let p1 = Vec3::new(x, y, zone.origin.z + hh);
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, wire_r * 0.72, col, 0.70);
                }
            }
        }

        // Render a subtle analytical working-plane origin reticle on a 0-atom empty canvas so
        // beginners have immediate 3D spatial grounding before dropping their first atom.
        if assembly.atoms.is_empty() && diag.shape_fill.is_none() {
            let reticle_col = [0.22, 0.78, 0.86, 1.0];
            push_gizmo_ring(
                &mut gizmo_arcs,
                Vec3::ZERO,
                Vec3::Z,
                Vec3::X,
                1.6,
                0.045,
                reticle_col,
                0.55,
            );
            push_overlay_capsule(
                &mut gpu_bonds,
                Vec3::new(-2.4, 0.0, 0.0),
                Vec3::new(2.4, 0.0, 0.0),
                0.04,
                reticle_col,
                0.42,
            );
            push_overlay_capsule(
                &mut gpu_bonds,
                Vec3::new(0.0, -2.4, 0.0),
                Vec3::new(0.0, 2.4, 0.0),
                0.04,
                reticle_col,
                0.42,
            );
        }

        // Render live 3D Freehand Draw analytical ghost bond capsules & snap-target halo rings.
        if let Some(ghost) = diag.freehand_ghost {
            append_freehand_ghost_overlays(
                &mut gpu_bonds,
                &mut gizmo_arcs,
                ghost,
                settings.render_style,
            );
        }

        // Render live 3D analytical Box / Cylinder / Sphere crystal-fill wireframe & handle collars.
        if let Some(sf) = diag.shape_fill {
            append_shape_fill_overlays(&mut gpu_bonds, &mut gizmo_arcs, sf);
        }

        // Always render bright warm-gold 3D caliper measurement struts between selected caliper atoms.
        let caliper_chain: Vec<usize> = settings.caliper_atoms.iter().flatten().copied().collect();
        for pair in caliper_chain.windows(2) {
            if let [a, b] = *pair
                && let (Some(&pa), Some(&pb)) =
                    (self.cached_positions.get(a), self.cached_positions.get(b))
            {
                let pa_part = self
                    .cached_part_ids
                    .get(a)
                    .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                let pb_part = self
                    .cached_part_ids
                    .get(b)
                    .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                gpu_bonds.push(GpuBond {
                    a_pos: [pa.x, pa.y, pa.z, 0.19],
                    b_pos: [pb.x, pb.y, pb.z, 1.0],
                    color: [0.98, 0.78, 0.22, 1.0],
                    part_ids: [pa_part, pb_part, 0, BOND_SHAPE_CAPSULE],
                });
            }
        }

        // Render crisp 3D kinematic mate axis & cutaway plane gizmo overlays (`cut_exempt = 1.0`).
        if (settings.show_mate_gizmo || settings.show_cutaway_frame)
            && let Some(bb) = self.scene_bounds
        {
            let bb_min = Vec3::new(bb.min.x as f32, bb.min.y as f32, bb.min.z as f32);
            let bb_max = Vec3::new(bb.max.x as f32, bb.max.y as f32, bb.max.z as f32);
            let diag = (bb_max - bb_min).length().max(4.0);
            let gizmo_r = (diag * 0.0038).clamp(0.08, 0.35);

            // 1. Active kinematic mate axis gizmo (Optical Teal axis rod + directional ticks/ring).
            if settings.show_mate_gizmo
                && let Some(mate) = assembly
                    .mates
                    .get(settings.active_mate_idx)
                    .or_else(|| assembly.mates.first())
            {
                let (origin, dir, is_rotary) = match *mate {
                    eutactic_core::KinematicMate::Revolute {
                        axis_origin,
                        axis_dir,
                        ..
                    }
                    | eutactic_core::KinematicMate::Helical {
                        axis_origin,
                        axis_dir,
                        ..
                    } => (
                        Vec3::new(
                            axis_origin.x as f32,
                            axis_origin.y as f32,
                            axis_origin.z as f32,
                        ),
                        Vec3::new(axis_dir.x as f32, axis_dir.y as f32, axis_dir.z as f32)
                            .normalize_or(Vec3::Z),
                        true,
                    ),
                    eutactic_core::KinematicMate::Prismatic {
                        part_id, axis_dir, ..
                    } => {
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        for (a, &p) in assembly.atoms.iter().zip(self.cached_positions.iter()) {
                            if a.part_id == part_id {
                                sum += p;
                                cnt += 1;
                            }
                        }
                        let c = if cnt > 0 {
                            let rest_c = sum / (cnt as f32);
                            let tf = mate_rigid_tfs
                                .get(usize::from(part_id))
                                .copied()
                                .unwrap_or(eutactic_core::RigidTransform::IDENTITY);
                            let posed = tf.transform_point(DVec3::new(
                                f64::from(rest_c.x),
                                f64::from(rest_c.y),
                                f64::from(rest_c.z),
                            ));
                            Vec3::new(posed.x as f32, posed.y as f32, posed.z as f32)
                        } else {
                            0.5 * (bb_min + bb_max)
                        };
                        (
                            c,
                            Vec3::new(axis_dir.x as f32, axis_dir.y as f32, axis_dir.z as f32)
                                .normalize_or(Vec3::Z),
                            false,
                        )
                    }
                    eutactic_core::KinematicMate::Fixed { .. } => (Vec3::ZERO, Vec3::ZERO, false),
                };

                if dir.length_squared() > 0.5 {
                    let axis_extent = 0.5 * (bb_max - bb_min).abs().dot(dir.abs());
                    let half_span = (axis_extent + 5.0).max(4.0);
                    let p0 = origin - dir * half_span;
                    let p1 = origin + dir * half_span;
                    let teal = [0.16, 0.86, 0.88, 1.0];
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, gizmo_r, teal, 0.95);

                    let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                    let u = dir.cross(ref_v).normalize_or(Vec3::Y);

                    if is_rotary {
                        // Exact analytical 360° rotation collar around the +dir end of the axis.
                        let ring_r = (diag * 0.08).clamp(1.2, 5.5);
                        let ring_c = p1 - dir * (half_span * 0.12);
                        push_gizmo_ring(
                            &mut gizmo_arcs,
                            ring_c,
                            dir,
                            u,
                            ring_r,
                            gizmo_r * 0.82,
                            teal,
                            0.94,
                        );
                    } else {
                        // Draw crisp solid machined cone arrowheads at both ends for prismatic slide axes.
                        let head_len = (diag * 0.09).clamp(1.4, 5.2);
                        let head_r = (gizmo_r * 2.75).max(head_len * 0.28);
                        push_cone_arrowhead(
                            &mut gpu_bonds,
                            p1 - dir * head_len,
                            p1,
                            head_r,
                            teal,
                            0.98,
                        );
                        push_cone_arrowhead(
                            &mut gpu_bonds,
                            p0 + dir * head_len,
                            p0,
                            head_r,
                            teal,
                            0.98,
                        );
                    }
                }
            }

            // 2. Cutaway plane boundary frame wire overlay when any slice plane is active.
            if settings.show_cutaway_frame {
                let cmin = bb_min - Vec3::splat(2.0);
                let cmax_full = bb_max + Vec3::splat(2.0);
                let span = cmax_full - cmin;
                let frame_r = (gizmo_r * 0.65).clamp(0.06, 0.22);
                let frame_col = [0.46, 0.74, 0.98, 1.0];
                let push_quad = |bonds: &mut Vec<GpuBond>, pts: [Vec3; 4]| {
                    for k in 0..4 {
                        let a = pts[k];
                        let b = pts[(k + 1) % 4];
                        push_overlay_capsule(bonds, a, b, frame_r, frame_col, 0.82);
                    }
                };
                if settings.slice_x < 0.999 {
                    let x = cmin.x + span.x * settings.slice_x.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(x, cmin.y, cmin.z),
                            Vec3::new(x, cmax_full.y, cmin.z),
                            Vec3::new(x, cmax_full.y, cmax_full.z),
                            Vec3::new(x, cmin.y, cmax_full.z),
                        ],
                    );
                }
                if settings.slice_y < 0.999 {
                    let y = cmin.y + span.y * settings.slice_y.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(cmin.x, y, cmin.z),
                            Vec3::new(cmax_full.x, y, cmin.z),
                            Vec3::new(cmax_full.x, y, cmax_full.z),
                            Vec3::new(cmin.x, y, cmax_full.z),
                        ],
                    );
                }
                if settings.slice_z < 0.999 {
                    let z = cmin.z + span.z * settings.slice_z.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(cmin.x, cmin.y, z),
                            Vec3::new(cmax_full.x, cmin.y, z),
                            Vec3::new(cmax_full.x, cmax_full.y, z),
                            Vec3::new(cmin.x, cmax_full.y, z),
                        ],
                    );
                }
            }
        }

        if gpu_bonds.len() > self.bond_capacity {
            self.bond_capacity = gpu_bonds.len().next_power_of_two().max(32_768);
            self.bond_buf = create_storage_buf(
                &self.device,
                "eutactic-bonds",
                self.bond_capacity,
                std::mem::size_of::<GpuBond>(),
            );
            rebind = true;
        }
        if !gpu_bonds.is_empty() {
            self.queue
                .write_buffer(&self.bond_buf, 0, bytemuck::cast_slice(&gpu_bonds));
        }
        self.bond_count = u32::try_from(gpu_bonds.len()).unwrap_or(0);

        if gizmo_arcs.len() > self.gizmo_arc_capacity {
            self.gizmo_arc_capacity = gizmo_arcs.len().next_power_of_two().max(256);
            self.gizmo_arc_buf = create_storage_buf(
                &self.device,
                "eutactic-gizmo-arcs",
                self.gizmo_arc_capacity,
                std::mem::size_of::<GpuGizmoArc>(),
            );
            rebind = true;
        }
        if !gizmo_arcs.is_empty() {
            self.queue
                .write_buffer(&self.gizmo_arc_buf, 0, bytemuck::cast_slice(&gizmo_arcs));
        }
        self.gizmo_arc_count = u32::try_from(gizmo_arcs.len()).unwrap_or(0);

        let needed_parts = visible_parts.len().max(mate_rigid_tfs.len()).max(1);
        if needed_parts > self.part_transform_capacity {
            self.part_transform_capacity = needed_parts.next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            rebind = true;
        }
        // Seed per-part GPU transforms from active kinematic mates (multibody playback and
        // live mate/gizmo drags push updated `Mat4` matrices via `update_part_transforms`
        // without rewriting `atom_buf`).
        self.cached_part_transforms
            .resize(self.part_transform_capacity, IDENTITY_MAT4);
        self.cached_part_transforms.fill(IDENTITY_MAT4);
        for (dst, &tf) in self
            .cached_part_transforms
            .iter_mut()
            .zip(mate_rigid_tfs.iter())
        {
            *dst = eutactic_phys::rigid_to_mat4_f32(tf);
        }
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(&self.cached_part_transforms),
        );

        if rebind {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }
    }

    /// Zero-rebuild GPU base upload for M12 Additive Nanofactory playback.
    ///
    /// Packs `atom_buf` into three contiguous regions:
    /// - `[0..static_surf_len]`: static workstation + downward tooltip surface atoms (baked cavity AO once)
    /// - `[static_surf_len..static_surf_len + wp_slot_cap]`: pre-allocated live growing workpiece tail
    /// - `[static_surf_len + wp_slot_cap..]`: static workstation bulk-interior atoms (revealed on cutaway)
    ///
    /// Subsequent growth steps call [`patch_factory_workpiece`](Self::patch_factory_workpiece) to write
    /// only the tiny workpiece tail (`< 0.1 ms`), keeping live playback locked at `60–120 fps`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_factory_base(
        &mut self,
        workstation: &Assembly,
        workpiece: &Assembly,
        workpiece_part_id: u16,
        workpiece_z_offset: f64,
        highlight_sids: &[u32],
        settings: ViewportSettings,
        refit_camera: bool,
    ) {
        let positions = workstation.posed_positions();
        let ws_n = workstation.atoms.len();
        let mut bounds = workstation.posed_bounds();
        for a in &workpiece.atoms {
            let p = DVec3::new(a.pos[0], a.pos[1], a.pos[2] + workpiece_z_offset);
            bounds = Some(match bounds {
                Some(mut bb) => {
                    bb.min = bb.min.min(p);
                    bb.max = bb.max.max(p);
                    bb
                }
                None => Aabb { min: p, max: p },
            });
        }
        self.scene_bounds = bounds;
        if let Some(bb) = self.scene_bounds {
            self.camera.set_scene_bounds(bb);
            if refit_camera {
                self.camera.fit_bounds(bb);
                // Frame cleanly through the wide open front bay between hexapod struts 0 & 1 (`yaw = 0.0`)
                // so the downward tooltip probe and growing crystal are unobstructed from the first frame.
                self.camera.yaw = 0.0;
                self.camera.pitch = 0.28;
            }
        }

        let mut visible_parts = vec![true; workstation.parts.len().max(1)];
        let mut frozen_parts = vec![false; workstation.parts.len().max(1)];
        let mut any_frozen_part = false;
        for part in &workstation.parts {
            if let Some(slot) = visible_parts.get_mut(usize::from(part.id)) {
                *slot = part.visible;
            }
            if let Some(slot) = frozen_parts.get_mut(usize::from(part.id)) {
                *slot = part.frozen;
                any_frozen_part |= part.frozen;
            }
        }

        let needs_classic_ao = settings.cavity_ao.effective(self.cavity_ao.has_weights())
            == crate::cavity_ao::CavityAoMode::ClassicCpu;
        let ao_key = (
            u64::MAX,
            ws_n,
            settings.hide_hydrogens,
            needs_classic_ao,
            visible_parts.clone(),
        );
        let can_reuse_ao = self.cached_ao.len() == ws_n
            && self.cached_bulk_interior.len() == ws_n
            && self.cached_ao_key.as_ref() == Some(&ao_key);
        if !can_reuse_ao {
            let (ao_vals, interior_flags) = if needs_classic_ao {
                compute_baked_cavity_ao_and_interior(
                    workstation,
                    &positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                )
            } else {
                let interior = if settings.render_style == RenderStyle::SpaceFilling {
                    compute_bulk_interior_only(
                        workstation,
                        &positions,
                        &visible_parts,
                        settings.hide_hydrogens,
                    )
                } else {
                    vec![false; ws_n]
                };
                (vec![1.0_f32; ws_n], interior)
            };
            self.cached_ao = ao_vals;
            self.cached_bulk_interior = interior_flags;
            self.cached_ao_key = Some(ao_key);
        }
        let ao_values = &self.cached_ao;
        let bulk_interior = &self.cached_bulk_interior;

        let mut surface_atoms = Vec::with_capacity(ws_n);
        let mut interior_atoms = Vec::new();
        let total_pick_cap = ws_n + workpiece.atoms.len() + 2048;
        self.cached_positions.clear();
        self.cached_positions.reserve(total_pick_cap);
        self.cached_radii.clear();
        self.cached_radii.reserve(total_pick_cap);
        self.cached_cut_exempt.clear();
        self.cached_cut_exempt.reserve(total_pick_cap);
        self.cached_part_ids.clear();
        self.cached_part_ids.reserve(total_pick_cap);
        self.cached_gpu_atoms.clear();
        self.atom_to_gpu_slot.clear();
        self.cached_bond_slots.clear();

        for (idx, (atom, pos)) in workstation.atoms.iter().zip(positions.iter()).enumerate() {
            let p3 = Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32);
            let is_vis = visible_parts
                .get(usize::from(atom.part_id))
                .copied()
                .unwrap_or(true)
                && !(settings.hide_hydrogens && atom.element == Element::H);
            let radius = if is_vis {
                match settings.render_style {
                    RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                    RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                    RenderStyle::CovalentLattice => 0.21,
                }
            } else {
                0.0
            };

            self.cached_positions.push(p3);
            self.cached_radii.push(radius);
            self.cached_part_ids.push(atom.part_id);

            let rgb = match settings.lens {
                ViewportLens::Subassembly => part_palette(atom.part_id),
                _ => atom.element.palette_rgb(settings.element_palette),
            };
            let is_tip_active = atom.flags.contains(AtomFlags::ACTIVE_SITE);
            let state = u32::from(is_tip_active);
            let part_is_housing = if any_frozen_part {
                frozen_parts
                    .get(usize::from(atom.part_id))
                    .copied()
                    .unwrap_or(false)
            } else {
                atom.part_id == 0
            };
            let cut_exempt = u32::from(!part_is_housing);
            self.cached_cut_exempt.push(!part_is_housing);
            let ao = ao_values.get(idx).copied().unwrap_or(1.0);
            let is_interior = bulk_interior.get(idx).copied().unwrap_or(false) && state == 0;

            let gpu_atom = GpuAtom {
                pos_radius: [p3.x, p3.y, p3.z, radius],
                color_ao: [rgb[0], rgb[1], rgb[2], ao],
                flags: [
                    state,
                    cut_exempt,
                    u32::from(is_interior),
                    u32::from(atom.part_id),
                ],
            };
            if is_interior {
                interior_atoms.push(gpu_atom);
            } else {
                surface_atoms.push(gpu_atom);
            }
        }

        let static_surface_len = surface_atoms.len();
        let wp_slot_cap = (workpiece.atoms.len() + 2048).max(4096);
        let wp_gpu = build_factory_workpiece_gpu_atoms(
            workpiece,
            workpiece_part_id,
            workpiece_z_offset,
            highlight_sids,
            settings,
            &mut self.cached_positions,
            &mut self.cached_radii,
            &mut self.cached_part_ids,
            &mut self.cached_cut_exempt,
        );

        let total_atoms = static_surface_len + wp_slot_cap + interior_atoms.len();
        let mut gpu_atoms = Vec::with_capacity(total_atoms);
        gpu_atoms.extend_from_slice(&surface_atoms);
        gpu_atoms.extend_from_slice(&wp_gpu);
        gpu_atoms.resize(static_surface_len + wp_slot_cap, GpuAtom::zeroed());
        gpu_atoms.extend_from_slice(&interior_atoms);

        let mut rebind = false;
        if gpu_atoms.len() > self.atom_capacity {
            self.atom_capacity = gpu_atoms.len().next_power_of_two().max(16_384);
            self.atom_buf = create_storage_buf(
                &self.device,
                "eutactic-atoms",
                self.atom_capacity,
                std::mem::size_of::<GpuAtom>(),
            );
            rebind = true;
        }
        if !gpu_atoms.is_empty() {
            self.queue
                .write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(&gpu_atoms));
        }

        self.factory_static_surface_len = Some(static_surface_len);
        self.factory_wp_slot_cap = wp_slot_cap;
        self.factory_prev_wp_len = workpiece.atoms.len();
        self.factory_base_atom_count = ws_n;
        self.surface_atom_count =
            u32::try_from(static_surface_len + workpiece.atoms.len()).unwrap_or(0);
        self.atom_count = u32::try_from(gpu_atoms.len()).unwrap_or(0);
        self.cached_gpu_atoms = gpu_atoms;
        self.fluid_site_count = 0;
        self.cached_fluid_atoms.clear();
        self.bond_count = 0;
        self.gizmo_arc_count = 0;

        let needed_parts = usize::from(workpiece_part_id) + 1;
        if needed_parts > self.part_transform_capacity {
            self.part_transform_capacity = needed_parts.next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            rebind = true;
        }
        self.cached_part_transforms
            .resize(self.part_transform_capacity, IDENTITY_MAT4);
        self.cached_part_transforms.fill(IDENTITY_MAT4);
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(&self.cached_part_transforms),
        );

        if rebind {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }

        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches ONLY the growing workpiece tail inside `atom_buf` (`< 0.1 ms`, zero workstation rebuild
    /// and zero cavity-AO recomputation). Returns `false` if a full base upload is required.
    pub fn patch_factory_workpiece(
        &mut self,
        workpiece: &Assembly,
        workpiece_part_id: u16,
        workpiece_z_offset: f64,
        highlight_sids: &[u32],
        settings: ViewportSettings,
    ) -> bool {
        let Some(static_surf) = self.factory_static_surface_len else {
            return false;
        };
        if workpiece.atoms.len() > self.factory_wp_slot_cap {
            return false;
        }
        self.cached_positions.truncate(self.factory_base_atom_count);
        self.cached_radii.truncate(self.factory_base_atom_count);
        self.cached_part_ids.truncate(self.factory_base_atom_count);
        self.cached_cut_exempt
            .truncate(self.factory_base_atom_count);

        let mut wp_gpu = build_factory_workpiece_gpu_atoms(
            workpiece,
            workpiece_part_id,
            workpiece_z_offset,
            highlight_sids,
            settings,
            &mut self.cached_positions,
            &mut self.cached_radii,
            &mut self.cached_part_ids,
            &mut self.cached_cut_exempt,
        );
        let new_len = wp_gpu.len();
        if new_len < self.factory_prev_wp_len {
            wp_gpu.resize(self.factory_prev_wp_len, GpuAtom::zeroed());
        }
        if !wp_gpu.is_empty() {
            let byte_offset = (static_surf * std::mem::size_of::<GpuAtom>()) as u64;
            self.queue
                .write_buffer(&self.atom_buf, byte_offset, bytemuck::cast_slice(&wp_gpu));
            let end_slot = static_surf + wp_gpu.len();
            if end_slot <= self.cached_gpu_atoms.len() {
                self.cached_gpu_atoms[static_surf..end_slot].copy_from_slice(&wp_gpu);
            }
        }

        self.factory_prev_wp_len = new_len;
        self.surface_atom_count = u32::try_from(static_surf + new_len).unwrap_or(0);
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
        true
    }

    /// Zero-CPU-vertex-rewrite GPU transform update for M11 live multibody co-simulation.
    ///
    /// Uploads only `transforms.len() × 64` bytes directly to `impostors.wgsl`'s
    /// `part_transforms` storage buffer (`< 5 µs` even on `10⁵–10⁶`-atom machines).
    pub fn update_part_transforms(&mut self, transforms: &[[[f32; 4]; 4]]) {
        if transforms.is_empty() {
            return;
        }
        if transforms.len() > self.part_transform_capacity {
            self.part_transform_capacity = transforms.len().next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            self.cached_part_transforms
                .resize(self.part_transform_capacity, IDENTITY_MAT4);
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }
        for (dst, &src) in self
            .cached_part_transforms
            .iter_mut()
            .zip(transforms.iter())
        {
            *dst = src;
        }
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(transforms),
        );
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches live explicit 6-DOF working-fluid interaction spheres into the reserved tail of
    /// `atom_buf` (`< 10 µs`, zero solid-scene rebuild and zero AO recomputation).
    pub fn patch_fluid_sites(
        &mut self,
        sites: &[eutactic_phys::FluidSiteRender],
        settings: ViewportSettings,
    ) {
        if sites.is_empty() || self.fluid_tail_cap == 0 {
            if self.fluid_site_count != 0 {
                self.fluid_site_count = 0;
                self.cached_fluid_atoms.clear();
                self.upload_rev = self.upload_rev.wrapping_add(1);
                self.last_render_key = None;
            }
            return;
        }
        let count = sites.len().min(self.fluid_tail_cap);
        let radius_scale = match settings.render_style {
            RenderStyle::SpaceFilling => 1.0_f32,
            RenderStyle::BallAndStick => 0.72_f32,
            RenderStyle::CovalentLattice => 0.55_f32,
        };
        let mut gpu_fluid = Vec::with_capacity(count);
        for s in sites.iter().take(count) {
            gpu_fluid.push(GpuAtom {
                pos_radius: [
                    s.pos_a[0],
                    s.pos_a[1],
                    s.pos_a[2],
                    (s.radius_a * radius_scale).max(0.25),
                ],
                color_ao: [s.color_rgb[0], s.color_rgb[1], s.color_rgb[2], 1.0],
                // Exempt from housing-only cutaway (`1`) so slicing the chamber reveals live gas!
                flags: [0, 1, 0, WORLD_OVERLAY_PART],
            });
        }
        let byte_offset = (self.fluid_tail_offset as usize * std::mem::size_of::<GpuAtom>()) as u64;
        self.queue.write_buffer(
            &self.atom_buf,
            byte_offset,
            bytemuck::cast_slice(&gpu_fluid),
        );
        self.fluid_site_count = u32::try_from(count).unwrap_or(0);
        self.cached_fluid_atoms = gpu_fluid;
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches a small local set of atom positions and their incident covalent bonds directly inside
    /// `atom_buf` and `bond_buf` (`< 50 µs`, zero AO rebuild or buffer reallocation) for interactive
    /// live-FIRE atomic sculpting.
    pub fn patch_local_positions(
        &mut self,
        updates: &[(usize, [f32; 3])],
        anchor_atom: Option<usize>,
    ) {
        if updates.is_empty() || self.atom_to_gpu_slot.is_empty() {
            return;
        }
        let n = self.cached_positions.len();
        if self.sculpt_patch_mark.len() < n {
            self.sculpt_patch_mark.resize(n, 0);
        }
        self.sculpt_patch_epoch = self.sculpt_patch_epoch.wrapping_add(1);
        if self.sculpt_patch_epoch == 0 {
            self.sculpt_patch_mark.fill(0);
            self.sculpt_patch_epoch = 1;
        }
        let epoch = self.sculpt_patch_epoch;
        let atom_stride = std::mem::size_of::<GpuAtom>() as u64;

        for &(atom_idx, pos) in updates {
            if let Some(cp) = self.cached_positions.get_mut(atom_idx) {
                *cp = Vec3::from_array(pos);
            }
            if let Some(mark) = self.sculpt_patch_mark.get_mut(atom_idx) {
                *mark = epoch;
            }
            if let Some(&slot) = self.atom_to_gpu_slot.get(atom_idx)
                && let Some(gpu_atom) = self.cached_gpu_atoms.get_mut(slot)
            {
                gpu_atom.pos_radius[0] = pos[0];
                gpu_atom.pos_radius[1] = pos[1];
                gpu_atom.pos_radius[2] = pos[2];
                if anchor_atom == Some(atom_idx) {
                    gpu_atom.flags[0] = 1;
                }
                let byte_offset = (slot as u64) * atom_stride;
                self.queue
                    .write_buffer(&self.atom_buf, byte_offset, bytemuck::bytes_of(gpu_atom));
            }
        }

        if !self.cached_bond_slots.is_empty() {
            let bond_stride = std::mem::size_of::<GpuBond>() as u64;
            for (slot, (a, b, bond_rec)) in self.cached_bond_slots.iter_mut().enumerate() {
                let touched_a = self.sculpt_patch_mark.get(*a).copied() == Some(epoch);
                let touched_b = self.sculpt_patch_mark.get(*b).copied() == Some(epoch);
                if !touched_a && !touched_b {
                    continue;
                }
                if let Some(&pa) = self.cached_positions.get(*a) {
                    bond_rec.a_pos[0] = pa.x;
                    bond_rec.a_pos[1] = pa.y;
                    bond_rec.a_pos[2] = pa.z;
                }
                if let Some(&pb) = self.cached_positions.get(*b) {
                    bond_rec.b_pos[0] = pb.x;
                    bond_rec.b_pos[1] = pb.y;
                    bond_rec.b_pos[2] = pb.z;
                }
                let byte_offset = (slot as u64) * bond_stride;
                self.queue
                    .write_buffer(&self.bond_buf, byte_offset, bytemuck::bytes_of(bond_rec));
            }
        }

        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_factory_workpiece_gpu_atoms(
    workpiece: &Assembly,
    workpiece_part_id: u16,
    workpiece_z_offset: f64,
    highlight_sids: &[u32],
    settings: ViewportSettings,
    cached_positions: &mut Vec<Vec3>,
    cached_radii: &mut Vec<f32>,
    cached_part_ids: &mut Vec<u16>,
    cached_cut_exempt: &mut Vec<bool>,
) -> Vec<GpuAtom> {
    let mut out = Vec::with_capacity(workpiece.atoms.len());
    for atom in &workpiece.atoms {
        let p3 = Vec3::new(
            atom.pos[0] as f32,
            atom.pos[1] as f32,
            (atom.pos[2] + workpiece_z_offset) as f32,
        );
        let is_vis = !(settings.hide_hydrogens && atom.element == Element::H);
        let radius = if is_vis {
            match settings.render_style {
                RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                RenderStyle::CovalentLattice => 0.21,
            }
        } else {
            0.0
        };
        cached_positions.push(p3);
        cached_radii.push(radius);
        cached_part_ids.push(workpiece_part_id);
        cached_cut_exempt.push(true);

        let is_highlighted = highlight_sids.contains(&atom.stable_id);
        let rgb = if is_highlighted && settings.overlay_reactive_events {
            [0.18, 0.94, 0.68]
        } else if is_highlighted {
            [0.20, 0.90, 0.80]
        } else {
            match settings.lens {
                ViewportLens::Subassembly => part_palette(workpiece_part_id),
                _ => atom.element.palette_rgb(settings.element_palette),
            }
        };
        let state = if is_highlighted {
            if settings.overlay_reactive_events {
                7
            } else {
                1
            }
        } else {
            0
        };
        let ao = if is_highlighted {
            1.0
        } else if atom.element == Element::H {
            0.96
        } else {
            0.88
        };
        out.push(GpuAtom {
            pos_radius: [p3.x, p3.y, p3.z, radius],
            color_ao: [rgb[0], rgb[1], rgb[2], ao],
            flags: [state, 1, 0, u32::from(workpiece_part_id)],
        });
    }
    out
}

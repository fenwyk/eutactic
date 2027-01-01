//! Contextual Selected Atom, 3D Caliper, Direct Atomic Edit, and Covalent Grafting inspector cards.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::{
    AtomFlags, AtomicEditOp, BondOrder, CaliperMeasurement, Element, FunctionalGroup,
    NanomechMotif, Passivant,
};
use glam::DVec3;
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{ButtonVariant, button, number_input, select_with_state};

use crate::icons;
use crate::platform_io;
use crate::state::{LengthUnit, WorkbenchState, WorkbenchUi, format_count};

use super::{
    EditContextSnapshot, GROUP_OPTIONS, MOTIF_OPTIONS, SelectedAtomSnapshot,
    TRANSMUTE_ELEMENT_OPTIONS, kv_row, make_caliper_toggle_btn, section_heading,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn build_selection_and_edit_sections(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    unit: LengthUnit,
    has_active_atom_selection: bool,
    selected_atom_info: Option<SelectedAtomSnapshot>,
    caliper_ids: Vec<usize>,
    caliper_meas: Option<CaliperMeasurement>,
    edit_context: EditContextSnapshot,
    is_busy: bool,
    caliper_mode: bool,
    caliper_tip: &str,
) -> Vec<View> {
    let make_caliper_toggle_btn = || make_caliper_toggle_btn(ui, caliper_mode, caliper_tip);
    let mut selection_views: Vec<View> = Vec::new();
    let mut selected_part_for_passivate: Option<u16> = None;
    let mut selected_elem_for_batch: Option<Element> = None;
    if has_active_atom_selection {
        selection_views.push(
            hstack([
                section_heading("SELECTED ATOM"),
                spacer().build(),
                make_caliper_toggle_btn(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }
    if let Some(SelectedAtomSnapshot {
        idx,
        part_id,
        element: elem,
        hybridization: hyb,
        bonds,
        target_valence: target,
        flags,
        part_name,
        pos,
        clearance,
        strain_ev,
        force_mag: fmag,
        charge_e,
        charge_lbl,
    }) = selected_atom_info
    {
        selected_part_for_passivate = Some(part_id);
        selected_elem_for_batch = Some(elem);
        selection_views.push(kv_row(
            "Atom",
            format!("#{} · {}", idx + 1, elem.display_name()),
        ));
        selection_views.push(kv_row("Subassembly", part_name));
        selection_views.push(kv_row("Hybridization", hyb.display_name().to_string()));
        selection_views.push(kv_row("Valence", format!("{bonds} / {target} bonds")));
        selection_views.push(kv_row(
            "Partial charge",
            format!("{charge_e:+.3} e ({charge_lbl})"),
        ));
        selection_views.push(kv_row(
            "Strain energy",
            format!("{:.1} meV", strain_ev * 1_000.0),
        ));
        selection_views.push(kv_row("Residual force", format!("{:.3} eV/Å", fmag)));
        selection_views.push(kv_row(
            "Position",
            format!(
                "({}, {}, {})",
                unit.format_angstrom(pos.x),
                unit.format_angstrom(pos.y),
                unit.format_angstrom(pos.z)
            ),
        ));
        if let Some(gap) = clearance {
            selection_views.push(kv_row(
                "Nearest part gap",
                unit.format_angstrom(f64::from(gap)),
            ));
        }
        let mut tags: Vec<&str> = Vec::new();
        if flags.contains(AtomFlags::FROZEN) {
            tags.push("Frozen");
        }
        if flags.contains(AtomFlags::PASSIVANT) {
            tags.push("Passivant");
        }
        if flags.contains(AtomFlags::RECONSTRUCTED) {
            tags.push("Dimer row");
        }
        if flags.contains(AtomFlags::ACTIVE_SITE) {
            tags.push("Active site");
        }
        if flags.contains(AtomFlags::CONCAVE_BRIDGE) {
            tags.push("Concave bridge");
        }
        if !tags.is_empty() {
            selection_views.push(kv_row("Role", tags.join(", ")));
        }
    }

    // 3D Geometric Caliper Card (Distance / Angle / Dihedral)
    if let Some(meas) = caliper_meas {
        let mut cal_rows: Vec<View> = Vec::new();
        cal_rows.push(
            hstack([
                section_heading("3D CALIPER"),
                spacer().build(),
                button("Clear")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::CLOSE)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().clear_caliper();
                        ui.bump_scene();
                    }))
                    .build(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        match meas {
            CaliperMeasurement::Distance {
                atoms: [a, b],
                distance_angstrom,
                vdw_gap_angstrom,
                bonded,
            } => {
                cal_rows.push(kv_row("Chain", format!("#{} ↔ #{}", a + 1, b + 1)));
                cal_rows.push(kv_row("Distance", unit.format_angstrom(distance_angstrom)));
                cal_rows.push(kv_row(
                    "vdW clearance",
                    unit.format_angstrom(vdw_gap_angstrom),
                ));
                cal_rows.push(kv_row(
                    "Bonding",
                    if bonded {
                        "Covalently bonded".to_string()
                    } else {
                        "Non-bonded pair".to_string()
                    },
                ));
            }
            CaliperMeasurement::Angle {
                atoms: [a, b, c],
                angle_deg,
                leg_ab_angstrom,
                leg_bc_angstrom,
            } => {
                cal_rows.push(kv_row(
                    "Chain",
                    format!("#{} — #{} — #{}", a + 1, b + 1, c + 1),
                ));
                cal_rows.push(kv_row("Angle", format!("{angle_deg:.2}°")));
                cal_rows.push(kv_row(
                    "Legs |AB| / |BC|",
                    format!(
                        "{} / {}",
                        unit.format_angstrom(leg_ab_angstrom),
                        unit.format_angstrom(leg_bc_angstrom)
                    ),
                ));
            }
            CaliperMeasurement::Dihedral {
                atoms: [a, b, c, d],
                dihedral_deg,
                central_length_angstrom,
            } => {
                cal_rows.push(kv_row(
                    "Chain",
                    format!("#{}–#{}–#{}–#{}", a + 1, b + 1, c + 1, d + 1),
                ));
                cal_rows.push(kv_row("Dihedral torsion", format!("{dihedral_deg:+.2}°")));
                cal_rows.push(kv_row(
                    "Central bond |BC|",
                    unit.format_angstrom(central_length_angstrom),
                ));
            }
        }
        selection_views.push(
            vstack(cal_rows)
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .build()
                .fill_width()
                .key("caliper-measurement-card"),
        );
    } else if caliper_ids.len() == 1 {
        let prompt = if caliper_mode {
            "Click 1–3 more atoms to measure distance, bond angle, or dihedral."
        } else {
            "Shift+Click 1–3 more atoms (or turn on Caliper) to measure distance, bond angle, or dihedral."
        };
        selection_views.push(label(prompt).caption().secondary().build());
    }

    // Direct Atomic Editing + Undo/Redo Card
    let EditContextSnapshot {
        edit_ids: selected_ids,
        is_batch_sel,
        any_frozen,
        any_active,
        pair_bond_info,
        undo_len: undo_depth,
        redo_len: redo_depth,
    } = edit_context;
    if !selected_ids.is_empty() || undo_depth > 0 || redo_depth > 0 {
        let mut edit_rows: Vec<View> = Vec::new();
        if !selected_ids.is_empty() {
            edit_rows.push(section_heading("DIRECT ATOMIC EDIT"));
        }

        if is_batch_sel {
            edit_rows.push(kv_row(
                "Selection",
                format!("{} atoms (batch)", format_count(selected_ids.len())),
            ));
        }

        if let (Some(pid), Some(sel_el)) = (selected_part_for_passivate, selected_elem_for_batch) {
            edit_rows.push(
                hstack([
                    button("Select Part")
                        .variant(ButtonVariant::Ghost)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let n = state.borrow_mut().select_part_atoms(pid);
                            let _ = ui
                                .toasts
                                .info(format!("Selected {n} atoms in active part."));
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                    button(format!("Select {}", sel_el.symbol()))
                        .variant(ButtonVariant::Ghost)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let n = state.borrow_mut().select_element_atoms(sel_el);
                            let _ = ui
                                .toasts
                                .info(format!("Selected {n} {} atoms.", sel_el.display_name()));
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }

        if !selected_ids.is_empty() {
            let target_ids_tr = selected_ids.clone();
            edit_rows.push(
                hstack([
                    select_with_state(TRANSMUTE_ELEMENT_OPTIONS, &ui.transmute_select)
                        .label("Transmute element")
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button("Transmute")
                        .variant(ButtonVariant::Secondary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, target_ids_tr], move || {
                            let el_idx = ui
                                .transmute_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let target = Element::ALL.get(el_idx).copied().unwrap_or(Element::C);
                            let sum = state.borrow_mut().apply_direct_edit(
                                &AtomicEditOp::TransmuteElement {
                                    atom_indices: target_ids_tr.clone(),
                                    target,
                                },
                            );
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            // Attach functional group (-H, -F, -Cl, -OH, -SH, -CH3)
            let target_ids_grp = selected_ids.clone();
            edit_rows.push(
                hstack([
                    select_with_state(GROUP_OPTIONS, &ui.group_select)
                        .label("Attach functional group")
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button("Attach")
                        .variant(ButtonVariant::Secondary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, target_ids_grp], move || {
                            let g_idx = ui
                                .group_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let group = FunctionalGroup::ALL
                                .get(g_idx)
                                .copied()
                                .unwrap_or(FunctionalGroup::Hydrogen);
                            let sum =
                                state
                                    .borrow_mut()
                                    .apply_direct_edit(&AtomicEditOp::AttachGroup {
                                        atom_indices: target_ids_grp.clone(),
                                        group,
                                    });
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            // Nanomechanics Motif Palette (covalent grafting + 1-click local FIRE settle)
            let primary_atom_for_graft = selected_ids[0];
            let target_ids_settle = selected_ids.clone();
            edit_rows.push(
                label("Nanomechanics Motif Palette")
                    .caption()
                    .secondary()
                    .build(),
            );
            edit_rows.push(
                        hstack([
                            select_with_state(MOTIF_OPTIONS, &ui.motif_select)
                                .label("Graft motif")
                                .build()
                                .key("inspector-motif-select")
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            Tooltip::new(
                                "Axial twist offset (°) around the grafted covalent bond (auto-staggers to maximize clearance)",
                            )
                            .trigger(
                                number_input(&ui.motif_twist_input)
                                    .key("inspector-motif-twist")
                                    .label("Graft axial twist")
                                    .range(0.0, 360.0)
                                    .step(15.0)
                                    .precision(0)
                                    .build()
                                    .with_style(|s| s.width(crate::theme::scaled_px(74.0))),
                            )
                            .build(),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
            edit_rows.push(
                        hstack([
                            Tooltip::new(
                                "Covalently graft the chosen nanomechanics motif onto the selected atom (auto-replacing terminal H/F/Cl) and relax the local junction",
                            )
                            .trigger(
                                button("Graft & Settle")
                                    .variant(ButtonVariant::Secondary)
                                    .icon(icons::ATOM_PLACE)
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        let m_idx = ui
                                            .motif_select
                                            .selected_signal()
                                            .get_untracked()
                                            .unwrap_or(0);
                                        let motif = NanomechMotif::ALL
                                            .get(m_idx)
                                            .copied()
                                            .unwrap_or(NanomechMotif::AdamantaneCage);
                                        let twist_deg = f64::from(
                                            ui.motif_twist_input.signal().get_untracked(),
                                        );
                                        let res = state.borrow_mut().graft_motif_and_settle(
                                            primary_atom_for_graft,
                                            motif,
                                            twist_deg,
                                            true,
                                        );
                                        match res {
                                            Ok(msg) => {
                                                let _ = ui.toasts.success(msg);
                                            }
                                            Err(err) => {
                                                let _ = ui.toasts.error(err);
                                            }
                                        }
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("inspector-graft-motif-btn")
                                    .with_style(|s| s.flex_grow(1.0)),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0)),
                            Tooltip::new(
                                "Run fast local-patch FIRE relaxation around the selected atom(s) without relaxing the entire machine",
                            )
                            .trigger(
                                button("Settle Local")
                                    .variant(ButtonVariant::Ghost)
                                    .icon(icons::RELAX)
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui, target_ids_settle], move || {
                                        let res = state
                                            .borrow_mut()
                                            .settle_selected_local_patch(&target_ids_settle);
                                        match res {
                                            Ok(msg) => {
                                                let _ = ui.toasts.success(msg);
                                            }
                                            Err(err) => {
                                                let _ = ui.toasts.error(err);
                                            }
                                        }
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("inspector-settle-local-btn")
                                    .with_style(|s| s.flex_grow(1.0)),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0)),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );

            let target_ids_pin = selected_ids.clone();
            let target_ids_act = selected_ids.clone();
            let next_freeze = !any_frozen;
            let next_active = !any_active;
            edit_rows.push(
                hstack([
                    button(if any_frozen { "Unpin" } else { "Pin Frozen" })
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PIN)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, target_ids_pin], move || {
                            let sum =
                                state
                                    .borrow_mut()
                                    .apply_direct_edit(&AtomicEditOp::SetFrozen {
                                        atom_indices: target_ids_pin.clone(),
                                        frozen: next_freeze,
                                    });
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                    button(if any_active {
                        "Clear Site"
                    } else {
                        "Active Site"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::CROSSHAIR)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, target_ids_act], move || {
                        let sum =
                            state
                                .borrow_mut()
                                .apply_direct_edit(&AtomicEditOp::SetActiveSite {
                                    atom_indices: target_ids_act.clone(),
                                    active: next_active,
                                });
                        let _ = ui.toasts.success(sum.description);
                        ui.bump_scene();
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            // Bond toggle (when 2 caliper atoms are selected) + Delete Atoms
            let target_ids_del = selected_ids.clone();
            let mut bond_del_row: Vec<View> = Vec::new();
            if let Some((a, b, bonded)) = pair_bond_info {
                bond_del_row.push(
                    button(if bonded { "Remove Bond" } else { "Add Bond" })
                        .variant(ButtonVariant::Ghost)
                        .icon(if bonded { icons::UNLINK } else { icons::LINK })
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let op = if bonded {
                                AtomicEditOp::RemoveBond { a, b }
                            } else {
                                AtomicEditOp::AddBond {
                                    a,
                                    b,
                                    order: BondOrder::Single,
                                }
                            };
                            let sum = state.borrow_mut().apply_direct_edit(&op);
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                );
            }
            bond_del_row.push(
                button("Delete")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::TRASH)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, target_ids_del], move || {
                        let sum =
                            state
                                .borrow_mut()
                                .apply_direct_edit(&AtomicEditOp::DeleteAtoms {
                                    atom_indices: target_ids_del.clone(),
                                });
                        let _ = ui.toasts.success(sum.description);
                        ui.bump_scene();
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0)),
            );
            edit_rows.push(
                hstack(bond_del_row)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
            );
        }

        if let Some(pid) = selected_part_for_passivate {
            edit_rows.push(
                hstack([
                    button(format!("Shift +{} Z", unit.format_angstrom(1.0)))
                        .variant(ButtonVariant::Ghost)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let sum = state.borrow_mut().apply_direct_edit(
                                &AtomicEditOp::TranslatePart {
                                    part_id: pid,
                                    delta_angstrom: DVec3::new(0.0, 0.0, 1.0),
                                },
                            );
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                    button("Rotate +15°")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::ROTATE_CW)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let origin = {
                                let st = state.borrow();
                                let mut s = DVec3::ZERO;
                                let mut c = 0usize;
                                for a in &st.assembly.atoms {
                                    if a.part_id == pid {
                                        s += a.position();
                                        c += 1;
                                    }
                                }
                                if c > 0 { s / (c as f64) } else { DVec3::ZERO }
                            };
                            let sum =
                                state
                                    .borrow_mut()
                                    .apply_direct_edit(&AtomicEditOp::RotatePart {
                                        part_id: pid,
                                        axis_origin: origin,
                                        axis_dir: DVec3::Z,
                                        angle_deg: 15.0,
                                    });
                            let _ = ui.toasts.success(sum.description);
                            ui.bump_scene();
                        }))
                        .build()
                        .with_style(|s| s.flex_grow(1.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            edit_rows.push(
                button("Passivate Part")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::RELAX)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let sum =
                            state
                                .borrow_mut()
                                .apply_direct_edit(&AtomicEditOp::RePassivatePart {
                                    part_id: pid,
                                    passivant: Passivant::Hydrogen,
                                });
                        let _ = ui.toasts.success(sum.description);
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
            edit_rows.push(
                        hstack([
                            Tooltip::new(
                                "Export only this part as a standalone NanoEngineer-1 .mmp file for reuse as an imported part in recipes",
                            )
                            .trigger(
                                button("Export Part (.mmp)")
                                    .variant(ButtonVariant::Ghost)
                                    .icon(icons::EXPORT)
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        let extracted = state.borrow().extract_selected_part();
                                        match extracted {
                                            Ok((part_asm, slug)) => {
                                                let fname = format!("{slug}.mmp");
                                                let n_atoms = part_asm.atoms.len();
                                                let ui = ui.clone();
                                                platform_io::save_mmp_file(
                                                    part_asm,
                                                    &fname,
                                                    move |res| match res {
                                                        Ok(Some(dest)) => {
                                                            let _ = ui.toasts.success(format!(
                                                                "Exported part ({n_atoms} atoms) to {dest}."
                                                            ));
                                                        }
                                                        Ok(None) => {}
                                                        Err(err) => {
                                                            let _ = ui.toasts.error(err);
                                                        }
                                                    },
                                                );
                                            }
                                            Err(err) => {
                                                let _ = ui.toasts.error(err);
                                            }
                                        }
                                    }))
                                    .build()
                                    .key("inspector-export-part-mmp-btn")
                                    .with_style(|s| s.flex_grow(1.0)),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0)),
                            Tooltip::new(
                                "Export only this part as a standalone bond-preserving Tripos .mol2 file for recipes or SAMSON handoff",
                            )
                            .trigger(
                                button("Export Part (.mol2)")
                                    .variant(ButtonVariant::Ghost)
                                    .icon(icons::EXPORT)
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        let extracted = state.borrow().extract_selected_part();
                                        match extracted {
                                            Ok((part_asm, slug)) => {
                                                let fname = format!("{slug}.mol2");
                                                let n_atoms = part_asm.atoms.len();
                                                let ui = ui.clone();
                                                platform_io::save_mol2_file(
                                                    part_asm,
                                                    &fname,
                                                    move |res| match res {
                                                        Ok(Some(dest)) => {
                                                            let _ = ui.toasts.success(format!(
                                                                "Exported part ({n_atoms} atoms) to {dest}."
                                                            ));
                                                        }
                                                        Ok(None) => {}
                                                        Err(err) => {
                                                            let _ = ui.toasts.error(err);
                                                        }
                                                    },
                                                );
                                            }
                                            Err(err) => {
                                                let _ = ui.toasts.error(err);
                                            }
                                        }
                                    }))
                                    .build()
                                    .key("inspector-export-part-mol2-btn")
                                    .with_style(|s| s.flex_grow(1.0)),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0)),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
        }

        edit_rows.push(
            hstack([
                button(if undo_depth > 0 {
                    format!("Undo ({undo_depth})")
                } else {
                    "Undo".to_string()
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::UNDO)
                .disabled(is_busy || undo_depth == 0)
                .on_click(clone!([state, ui], move || {
                    ui.undo_and_sync(&state);
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0)),
                button(if redo_depth > 0 {
                    format!("Redo ({redo_depth})")
                } else {
                    "Redo".to_string()
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::REDO)
                .disabled(is_busy || redo_depth == 0)
                .on_click(clone!([state, ui], move || {
                    ui.redo_and_sync(&state);
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        selection_views.push(
            vstack(edit_rows)
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .build()
                .fill_width()
                .key("direct-edit-card"),
        );
    }

    selection_views
}

//! Dense right-side Inspector pane following `docs/UI_DESIGN_SYSTEM.md`.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    PresetParams, ReactiveArmScale, StewartPlatformParams,
    generate_stewart_pick_and_place_trajectory,
};
use eutactic_core::{
    AtomFlags, AtomicEditOp, BondOrder, CaliperMeasurement, Element, FunctionalGroup,
    NanomechMotif, Passivant, measure_caliper,
};
use glam::DVec3;
use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, NumberInputState, button, icon_button, number_input, scroll_view,
    select_with_state, slider, toggle, with_control_size,
};

use crate::icons;
use crate::platform_io;
use crate::recipe_inspector::build_recipe_inspector_sections;
use crate::state::{
    ForceModelKind, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count, idx_to_passivant,
};

const PASSIVANT_OPTIONS: &[&str] = &[
    "Hydrogen (H)",
    "Fluorine (F)",
    "Chlorine (Cl)",
    "Bare active site",
];
const GROUP_OPTIONS: &[&str] = &[
    "Hydrogen (–H)",
    "Fluorine (–F)",
    "Chlorine (–Cl)",
    "Hydroxyl (–OH)",
    "Thiol (–SH)",
    "Methyl (–CH₃)",
];
const MOTIF_OPTIONS: &[&str] = &[
    "Adamantane Cage (C₁₀H₁₅)",
    "Diamantane Cage (C₁₄H₁₉)",
    "DCB6Ge Dimer Tooltip (GeC₂)",
    "Ethynyl Radical Tip (–C≡C•)",
    "Ortho-Benzyne Carrier (C₆H₃)",
    "Armchair (5,5) CNT Stub",
    "Alkyne Rigid Linker (–C₄H)",
    "Fluorosilane Anchor (–SiF₃)",
];
const FORCE_MODEL_BASE_OPTIONS: &[&str] = &[
    "UFF Baseline",
    "Two-Scale Δ-NN (AIREBO C/H)",
    "Two-Scale Δ-NN (DFT 9-Elem)",
];
const FORCE_MODEL_CUSTOM_OPTIONS: &[&str] = &[
    "UFF Baseline",
    "Two-Scale Δ-NN (AIREBO C/H)",
    "Two-Scale Δ-NN (DFT 9-Elem)",
    "Custom Δ-NN Weights",
];
const TRANSMUTE_ELEMENT_OPTIONS: &[&str] = &[
    "Carbon (C)",
    "Hydrogen (H)",
    "Silicon (Si)",
    "Germanium (Ge)",
    "Nitrogen (N)",
    "Oxygen (O)",
    "Fluorine (F)",
    "Sulfur (S)",
    "Phosphorus (P)",
    "Aluminum (Al)",
    "Boron (B)",
    "Chlorine (Cl)",
];

/// Builds the right-hand parametric inspector, cutaway controls, kinematic mate scrubber,
/// and selected-atom properties card.
pub fn build_inspector_pane(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let is_simple = ui.workspace_profile.get().is_simple();
    let header_title = if is_simple { "Builder" } else { "Inspector" };
    let header = hstack([label(header_title).subheading().build(), spacer().build()])
        .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
        .build()
        .no_shrink();

    let body = with_control_size(ControlSize::Small, || {
        if is_simple {
            let _ = ui.hud_rev.get();
            let simple_sections =
                crate::freehand_author::build_simple_inspector_sections(state, ui);
            return vstack(simple_sections)
                .gap(Space::Sm)
                .align(AlignItems::Stretch)
                .padding(Space::Md)
                .build()
                .fill_width()
                .key("simple-inspector-content");
        }
        let is_shape_fill_active =
            state.borrow().transform_gizmo_mode == crate::renderer::TransformGizmoMode::ShapeFill;
        if ui.workbench_mode.get() == WorkbenchMode::Factory || is_shape_fill_active {
            let _ = ui.hud_rev.get();
        }
        let mut sections: Vec<View> = Vec::new();
        if is_shape_fill_active {
            sections.extend(crate::freehand_author::build_shape_fill_inspector_card(
                state, ui,
            ));
            sections.push(divider().build());
        }
        let (
            params,
            active_recipe,
            import_summary,
            unit,
            mate_info,
            selected_atom_info,
            caliper_info,
            edit_context,
            error_msg,
            energy,
            is_relaxed,
            force_model_info,
            stiffness_info,
            factory_ctx,
            is_busy,
        ) = {
            if state.borrow().view.selected_atom.is_some() {
                state.borrow_mut().ensure_partial_charges();
            }
            let st = state.borrow();
            let active_m_idx = st.clamped_mate_index().unwrap_or(0);
            let mate_names: Vec<String> = st
                .assembly
                .mates
                .iter()
                .map(|m| m.name().to_string())
                .collect();
            let mate = st.assembly.mates.get(active_m_idx).and_then(|m| {
                m.scalar_range().map(|(val, min, max, unit_lbl)| {
                    (
                        active_m_idx,
                        mate_names,
                        m.name().to_string(),
                        val,
                        min,
                        max,
                        unit_lbl,
                    )
                })
            });
            let sel = st.view.selected_atom.and_then(|idx| {
                let a = st.assembly.atoms.get(idx)?;
                let pos = st.assembly.posed_atom_position(idx)?;
                let clearance = st
                    .drc
                    .per_atom_clearance_angstrom
                    .get(idx)
                    .copied()
                    .filter(|c| c.is_finite());
                let strain = st.per_atom_strain_ev.get(idx).copied().unwrap_or(0.0);
                let fmag = st.per_atom_force_mag.get(idx).copied().unwrap_or(0.0);
                let charge_e = st.cached_partial_charges.get(idx).copied().unwrap_or(0.0);
                let charge_lbl = st.polar_charge_mode.short_label();
                Some((
                    idx,
                    a.part_id,
                    a.element,
                    a.hybridization,
                    a.bond_count(),
                    a.target_valence(),
                    a.flags,
                    st.assembly.part_name(a.part_id).to_string(),
                    pos,
                    clearance,
                    strain,
                    fmag,
                    charge_e,
                    charge_lbl,
                ))
            });
            let caliper_meas = measure_caliper(&st.assembly, &st.caliper_atoms);
            let caliper_ids = st.caliper_atoms.clone();
            let edit_ids = st.active_edit_atoms();
            let is_batch_sel = !st.batch_selected_atoms.is_empty();
            let any_frozen = edit_ids.iter().any(|&i| {
                st.assembly
                    .atoms
                    .get(i)
                    .is_some_and(|a| a.flags.contains(AtomFlags::FROZEN))
            });
            let any_active = edit_ids.iter().any(|&i| {
                st.assembly
                    .atoms
                    .get(i)
                    .is_some_and(|a| a.flags.contains(AtomFlags::ACTIVE_SITE))
            });
            let pair_bond_info = if caliper_ids.len() == 2 {
                let a = caliper_ids[0];
                let b = caliper_ids[1];
                let bonded = st
                    .assembly
                    .atoms
                    .get(a)
                    .is_some_and(|at| at.bonds.iter().any(|bn| bn.target() == b));
                Some((a, b, bonded))
            } else {
                None
            };
            let edit_ctx = (
                edit_ids,
                is_batch_sel,
                any_frozen,
                any_active,
                pair_bond_info,
                st.undo_stack.len(),
                st.redo_stack.len(),
            );
            let (fm_meta, fm_desc) = match st.force_model {
                ForceModelKind::UffBaseline => (
                    None,
                    "Classical analytical UFF bonds, angles, and shifted-force Lennard-Jones (no neural weights active).",
                ),
                ForceModelKind::BundledAireboDelta => (
                    st.bundled_delta.as_ref().map(|d| {
                        format!(
                            "{} · {} params",
                            d.supported_species_label(),
                            format_count(d.parameter_count())
                        )
                    }),
                    "Conservative two-scale neural residual layered on UFF for hydrocarbon diamondoids and CNTs. Switch to UFF Baseline to turn off.",
                ),
                ForceModelKind::BundledDftHeteroDelta => (
                    st.bundled_dft_delta.as_ref().map(|d| {
                        format!(
                            "{} · {} params (ORB-v3 + PBE-D3)",
                            d.supported_species_label(),
                            format_count(d.parameter_count())
                        )
                    }),
                    "Conservative 9-element DFT-class neural residual layered on UFF for heteroatomic mechanisms. Switch to UFF Baseline to turn off.",
                ),
                ForceModelKind::CustomDelta => (
                    st.custom_delta.as_ref().map(|d| {
                        let lbl = st.custom_delta_label.as_deref().unwrap_or(&d.metadata.name);
                        format!(
                            "{lbl} ({}, {} params)",
                            d.supported_species_label(),
                            format_count(d.parameter_count())
                        )
                    }),
                    "Custom conservative two-scale neural residual layered on UFF. Switch to UFF Baseline to turn off.",
                ),
            };
            let warmstart_on = st.use_neural_fire_warmstart;
            let polar_charge_mode = st.polar_charge_mode;
            (
                st.params,
                st.active_recipe.clone(),
                (
                    st.last_import_summary.clone(),
                    st.last_import_filename.clone(),
                ),
                st.length_unit,
                mate,
                sel,
                (caliper_ids, caliper_meas),
                edit_ctx,
                st.build_error.clone(),
                st.energy,
                st.is_relaxed,
                (
                    st.custom_delta.is_some(),
                    fm_meta,
                    fm_desc,
                    st.force_model_notice.clone(),
                    warmstart_on,
                    polar_charge_mode,
                ),
                st.stiffness_report.clone(),
                if st.factory_scene_mounted {
                    Some((
                        st.factory_plan
                            .as_ref()
                            .map_or_else(|| "Diamondoid Part".to_string(), |p| p.part_name.clone()),
                        st.factory_workpiece.as_ref().map_or(0, |w| w.atoms.len()),
                        st.factory_plan.as_ref().map_or(0, |p| p.target_atom_count),
                        st.factory_step_idx,
                        st.factory_plan.as_ref().map_or(0, |p| p.steps.len()),
                        st.factory_report
                            .as_ref()
                            .map_or(0, |r| r.unique_motifs_verified),
                        st.factory_report
                            .as_ref()
                            .map_or(0.0, |r| r.cache_hit_rate * 100.0),
                        st.factory_report
                            .as_ref()
                            .map_or(100.0, |r| r.expected_yield_fraction * 100.0),
                        st.factory_report.as_ref().map_or(0, |r| r.defect_count),
                    ))
                } else {
                    None
                },
                st.worker.is_busy(),
            )
        };

        if let Some(msg) = error_msg {
            sections.push(
                lumina_ui::widgets::alert(msg)
                    .variant(lumina_ui::widgets::AlertVariant::Error)
                    .build(),
            );
        }

        let caliper_mode = ui.caliper_mode.get();
        let _actions_rev = ui.actions.revision().get();
        let caliper_tip = crate::keybindings::label_with_shortcut(
            "Toggle click-to-measure 3D caliper mode",
            &ui.actions,
            crate::keybindings::VIEW_CALIPER,
        );
        let make_caliper_toggle_btn = || {
            Tooltip::new(caliper_tip.clone())
                .trigger(
                    button(if caliper_mode {
                        "Caliper On"
                    } else {
                        "Caliper"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::RULER)
                    .active(caliper_mode)
                    .on_click(clone!([ui], move || {
                        let next = !ui.caliper_mode.get_untracked();
                        ui.caliper_mode.set(next);
                        ui.bump_scene();
                    }))
                    .build(),
                )
                .build()
        };

        // Contextual Priority Section: only surface SELECTED ATOM / DIRECT ATOMIC EDIT at the top
        // of the Inspector when an atom or caliper chain is actually selected. Undo/Redo history
        // alone renders as a compact history bar without a misleading SELECTED ATOM heading.
        let has_active_atom_selection = selected_atom_info.is_some()
            || !edit_context.0.is_empty()
            || !caliper_info.0.is_empty();
        let has_history_only =
            !has_active_atom_selection && (edit_context.5 > 0 || edit_context.6 > 0);
        let mut selection_views: Vec<View> = Vec::new();
        {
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
            if let Some((
                idx,
                part_id,
                elem,
                hyb,
                bonds,
                target,
                flags,
                part_name,
                pos,
                clearance,
                strain_ev,
                fmag,
                charge_e,
                charge_lbl,
            )) = selected_atom_info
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
            let (caliper_ids, caliper_meas) = caliper_info;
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
            let (
                selected_ids,
                is_batch_sel,
                any_frozen,
                any_active,
                pair_bond_info,
                undo_depth,
                redo_depth,
            ) = edit_context;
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

                if let (Some(pid), Some(sel_el)) =
                    (selected_part_for_passivate, selected_elem_for_batch)
                {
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
                                    let _ = ui.toasts.info(format!(
                                        "Selected {n} {} atoms.",
                                        sel_el.display_name()
                                    ));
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
                                    let target =
                                        Element::ALL.get(el_idx).copied().unwrap_or(Element::C);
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
                                    let sum = state.borrow_mut().apply_direct_edit(
                                        &AtomicEditOp::AttachGroup {
                                            atom_indices: target_ids_grp.clone(),
                                            group,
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
                                .build()
                                .key("inspector-motif-select")
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            Tooltip::new(
                                "Axial twist offset (°) around the grafted covalent bond (auto-staggers to maximize clearance)",
                            )
                            .trigger(
                                number_input(&ui.motif_twist_input)
                                    .key("inspector-motif-twist")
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
                                    let sum = state.borrow_mut().apply_direct_edit(
                                        &AtomicEditOp::SetFrozen {
                                            atom_indices: target_ids_pin.clone(),
                                            frozen: next_freeze,
                                        },
                                    );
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
                                let sum = state.borrow_mut().apply_direct_edit(
                                    &AtomicEditOp::SetActiveSite {
                                        atom_indices: target_ids_act.clone(),
                                        active: next_active,
                                    },
                                );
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
                                let sum = state.borrow_mut().apply_direct_edit(
                                    &AtomicEditOp::DeleteAtoms {
                                        atom_indices: target_ids_del.clone(),
                                    },
                                );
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
                                    let sum = state.borrow_mut().apply_direct_edit(
                                        &AtomicEditOp::RotatePart {
                                            part_id: pid,
                                            axis_origin: origin,
                                            axis_dir: DVec3::Z,
                                            angle_deg: 15.0,
                                        },
                                    );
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
                                let sum = state.borrow_mut().apply_direct_edit(
                                    &AtomicEditOp::RePassivatePart {
                                        part_id: pid,
                                        passivant: Passivant::Hydrogen,
                                    },
                                );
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
        }
        if has_active_atom_selection || has_history_only {
            sections.extend(selection_views);
            sections.push(divider().build());
        }

        // Section 1: Additive Nanofactory Context OR Declarative Recipe OR Imported Structure OR Built-In Preset
        if let Some((
            ref target_name,
            cur_atoms,
            tgt_atoms,
            step_i,
            total_steps,
            unique_motifs,
            hit_pct,
            yield_pct,
            defects,
        )) = factory_ctx
        {
            sections.push(section_heading("ADDITIVE NANOFACTORY"));
            sections.push(kv_row("Target part", target_name.clone()));
            sections.push(kv_row(
                "Workstation",
                "17-part Stewart + Tooltip + Chuck".to_string(),
            ));
            sections.push(kv_row(
                "Workpiece",
                format!(
                    "{} / {} atoms",
                    format_count(cur_atoms),
                    format_count(tgt_atoms)
                ),
            ));
            sections.push(kv_row(
                "CAM progress",
                format!(
                    "{} / {} steps",
                    format_count(step_i),
                    format_count(total_steps)
                ),
            ));
            sections.push(kv_row(
                "Motif cache",
                format!("{unique_motifs} live · {hit_pct:.1}% hit"),
            ));
            sections.push(kv_row(
                "Reliability",
                format!("{yield_pct:.4}% yield · {defects} defects"),
            ));
            sections.push(
                button("Return to Design Preset")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::RESET)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                    }))
                    .build()
                    .key("inspector-exit-factory-btn")
                    .fill_width(),
            );
        } else if let Some(ref recipe) = active_recipe {
            sections.extend(build_recipe_inspector_sections(recipe, state, ui));
        } else if let (Some(imp), import_filename) = import_summary {
            sections.push(section_heading("IMPORTED STRUCTURE"));
            if let Some(ref fname) = import_filename {
                sections.push(kv_row("File", fname.clone()));
            }
            sections.push(kv_row("Format", imp.format.display_name().to_string()));
            sections.push(kv_row("Atoms", format_count(imp.atom_count)));
            sections.push(kv_row(
                "Covalent bonds",
                format!(
                    "{} ({})",
                    format_count(imp.bond_count),
                    if imp.bonds_inferred {
                        "inferred"
                    } else {
                        "explicit"
                    }
                ),
            ));
            sections.push(kv_row("Subassemblies", format!("{}", imp.part_count)));
            if imp.skipped_bondpoints > 0 {
                sections.push(kv_row(
                    "Open bondpoints skipped",
                    format!("{}", imp.skipped_bondpoints),
                ));
            }
        } else {
            sections.push(section_heading("PARAMETERS"));
            match params {
                PresetParams::HeteroatomicBearing(_) => {
                    sections.push(param_length_row(
                        "Outer radius",
                        "hetero-outer-r",
                        &ui.num_outer_r,
                        19.0,
                        28.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                                p.outer_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Bore radius",
                        "hetero-bore-r",
                        &ui.num_bore_r,
                        12.5,
                        17.5,
                        0.3,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                                p.bore_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Housing length",
                        "hetero-len",
                        &ui.num_length,
                        24.0,
                        48.0,
                        2.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                                p.housing_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(
                        hstack([
                            label("Oxygen exterior stripes")
                                .caption()
                                .secondary()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            toggle(&ui.o_stripes_toggle, "")
                                .on_change(clone!([state, ui], move |enabled| {
                                    let mut st = state.borrow_mut();
                                    if let PresetParams::HeteroatomicBearing(ref mut p) = st.params
                                    {
                                        p.oxygen_stripes = enabled;
                                        st.request_rebuild(false);
                                    }
                                    drop(st);
                                    ui.bump_scene();
                                }))
                                .build(),
                        ])
                        .gap(Space::Sm)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
                    sections.push(
                        hstack([
                            label("Silicon tension bands")
                                .caption()
                                .secondary()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            toggle(&ui.si_shell_toggle, "")
                                .on_change(clone!([state, ui], move |enabled| {
                                    let mut st = state.borrow_mut();
                                    if let PresetParams::HeteroatomicBearing(ref mut p) = st.params
                                    {
                                        p.silicon_shell = enabled;
                                        st.request_rebuild(false);
                                    }
                                    drop(st);
                                    ui.bump_scene();
                                }))
                                .build(),
                        ])
                        .gap(Space::Sm)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
                }
                PresetParams::SleeveBearing(_) => {
                    sections.push(param_length_row(
                        "Outer radius",
                        "outer-r",
                        &ui.num_outer_r,
                        14.0,
                        32.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::SleeveBearing(ref mut p) = st.params {
                                p.outer_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Bore radius",
                        "bore-r",
                        &ui.num_bore_r,
                        9.0,
                        22.0,
                        0.2,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::SleeveBearing(ref mut p) = st.params {
                                p.bore_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Housing length",
                        "length",
                        &ui.num_length,
                        14.0,
                        60.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::SleeveBearing(ref mut p) = st.params {
                                p.housing_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Shaft CNT (n, n)",
                        "cnt-n",
                        &ui.num_cnt_n,
                        6.0,
                        16.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::SleeveBearing(ref mut p) = st.params {
                                p.shaft_cnt_n = v.round().clamp(6.0, 16.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(dimer_toggle_row(state, ui));
                }
                PresetParams::TelescopingStrut(_) => {
                    sections.push(param_number_row(
                        "Outer CNT (n, n)",
                        "strut-outer-n",
                        &ui.num_outer_r,
                        8.0,
                        18.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                                p.outer_cnt_n = v.round().clamp(8.0, 18.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Inner CNT (n, n)",
                        "strut-inner-n",
                        &ui.num_bore_r,
                        4.0,
                        14.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                                p.inner_cnt_n = v.round().clamp(4.0, 14.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Sleeve length",
                        "strut-len",
                        &ui.num_length,
                        16.0,
                        72.0,
                        2.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                                p.sleeve_length_angstrom = val_a;
                                p.piston_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                }
                PresetParams::StewartArm(sp) => {
                    sections.push(param_length_row(
                        "Base radius",
                        "arm-base-r",
                        &ui.num_outer_r,
                        44.0,
                        115.0,
                        2.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.base_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Platform radius",
                        "arm-plat-r",
                        &ui.num_bore_r,
                        28.0,
                        82.0,
                        2.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.platform_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Arm height",
                        "arm-height",
                        &ui.num_length,
                        54.0,
                        165.0,
                        2.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.arm_height_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(
                        hstack([button("Animate Pick-and-Place")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::PLAY)
                            .on_click(clone!([state, ui], move || {
                                let p = match state.borrow().params {
                                    PresetParams::StewartArm(p) => p,
                                    _ => return,
                                };
                                match generate_stewart_pick_and_place_trajectory(p, 4) {
                                    Ok((traj, _)) => {
                                        {
                                            let mut st = state.borrow_mut();
                                            st.trajectory = Some(traj);
                                            st.traj_frame = 0;
                                            st.traj_playing = true;
                                            st.last_traj_tick = web_time::Instant::now();
                                            st.apply_trajectory_frame(0);
                                        }
                                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                        ui.drawer_tab.set(2);
                                        ui.drawer_open.set(true);
                                        ui.bump_scene();
                                    }
                                    Err(err) => {
                                        let _ = ui.toasts.error(err.to_string());
                                    }
                                }
                            }))
                            .build()
                            .with_style(|s| s.flex_grow(1.0))])
                        .build()
                        .fill_width(),
                    );
                    let is_20nm = sp.base_radius_angstrom >= 95.0;
                    sections.push(
                        button(if is_20nm {
                            "Interactive Scale (~16k atoms)"
                        } else {
                            "Full 20 nm Scale (~160k atoms)"
                        })
                        .variant(ButtonVariant::Ghost)
                        .on_click(clone!([state, ui], move || {
                            let next = if is_20nm {
                                StewartPlatformParams::default()
                            } else {
                                StewartPlatformParams::full_scale_20nm()
                            };
                            ui.sync_inspector_from_params(PresetParams::StewartArm(next));
                            {
                                let mut st = state.borrow_mut();
                                st.params = PresetParams::StewartArm(next);
                                st.request_rebuild(true);
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width(),
                    );

                    // 6-DOF End-Effector Pose Controls
                    sections.push(divider().build());
                    sections.push(section_heading("6-DOF END-EFFECTOR POSE"));
                    sections.push(param_length_row(
                        "Tip X offset",
                        "pose-tx",
                        &ui.num_pose_tx,
                        -16.0,
                        16.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.tx_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Tip Y offset",
                        "pose-ty",
                        &ui.num_pose_ty,
                        -16.0,
                        16.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.ty_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Tip Z offset",
                        "pose-tz",
                        &ui.num_pose_tz,
                        -12.0,
                        12.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.tz_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Roll X (°)",
                        "pose-rx",
                        &ui.num_pose_rx,
                        -10.0,
                        10.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.rx_deg = f64::from(v);
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Pitch Y (°)",
                        "pose-ry",
                        &ui.num_pose_ry,
                        -10.0,
                        10.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.ry_deg = f64::from(v);
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Yaw Z (°)",
                        "pose-rz",
                        &ui.num_pose_rz,
                        -15.0,
                        15.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartArm(ref mut p) = st.params {
                                p.pose.rz_deg = f64::from(v);
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));

                    // 300 K Arm Mechanics & Thermal Jitter Readout
                    let mech = sp.mechanics_report(300.0);
                    sections.push(divider().build());
                    sections.push(section_heading("ARM MECHANICS (300 K)"));
                    sections.push(kv_row(
                        "Tip stiffness (X/Y/Z)",
                        format!(
                            "{:.0} / {:.0} / {:.0} N/m",
                            mech.tip_stiffness_xyz_npm[0],
                            mech.tip_stiffness_xyz_npm[1],
                            mech.tip_stiffness_xyz_npm[2]
                        ),
                    ));
                    sections.push(kv_row(
                        "3D thermal jitter",
                        format!(
                            "{:.4} nm ({:.1} pm)",
                            mech.tip_jitter_3d_nm,
                            mech.tip_jitter_3d_nm * 1_000.0
                        ),
                    ));
                    sections.push(kv_row(
                        "Angular jitter",
                        format!("{:.3}° RMS", mech.tip_angular_jitter_deg),
                    ));
                    sections.push(kv_row(
                        "Stiffness ratio",
                        format!("{:.2}×", mech.translational_condition),
                    ));
                    sections.push(
                        button("Carve Tool-Tip Sub-Box")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::REACTIVE)
                            .on_click(clone!([state, ui], move || {
                                let is_full = sp.base_radius_angstrom >= 95.0;
                                let arm_scale = if is_full {
                                    ReactiveArmScale::Full20nm
                                } else {
                                    ReactiveArmScale::Interactive12nm
                                };
                                ui.reactive_scenario_select.selected_signal().set(Some(2));
                                ui.reactive_arm_select
                                    .selected_signal()
                                    .set(Some(usize::from(is_full)));
                                ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                ui.drawer_tab.set(4);
                                ui.drawer_open.set(true);
                                {
                                    let mut st = state.borrow_mut();
                                    st.reactive_scenario =
                                        Some(eutactic_cad::ReactiveScenario::CarvedStewartTip);
                                    st.reactive_arm_scale = arm_scale;
                                    st.request_carve_subbox();
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    );
                }
                PresetParams::ReactiveSubbox(rp) => {
                    sections.push(param_length_row(
                        "Patch radius",
                        "subbox-patch-r",
                        &ui.num_outer_r,
                        6.5,
                        12.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::ReactiveSubbox(ref mut p) = st.params {
                                p.patch_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Approach gap",
                        "subbox-gap",
                        &ui.num_bore_r,
                        2.0,
                        4.5,
                        0.1,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::ReactiveSubbox(ref mut p) = st.params {
                                p.approach_gap_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(kv_row("Scenario", rp.scenario.display_name().to_string()));
                    sections.push(kv_row(
                        "Arm coupling",
                        rp.arm_scale.display_name().to_string(),
                    ));
                    sections.push(
                        button("Open Reactive Sub-Box Drawer")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::REACTIVE)
                            .on_click(clone!([state, ui], move || {
                                ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                ui.drawer_tab.set(4);
                                ui.drawer_open.set(true);
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    );
                }
                PresetParams::Diamond100Seed(_) => {
                    sections.push(param_length_row(
                        "Seed width",
                        "seed-width",
                        &ui.num_outer_r,
                        10.0,
                        36.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Diamond100Seed(ref mut p) = st.params {
                                p.width_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Slab thickness",
                        "seed-thickness",
                        &ui.num_length,
                        5.0,
                        18.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Diamond100Seed(ref mut p) = st.params {
                                p.thickness_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(
                        button("Open Build / Place Drawer")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::ATOM_PLACE)
                            .on_click(clone!([state, ui], move || {
                                ui.set_workbench_mode(WorkbenchMode::Place, &state);
                            }))
                            .build()
                            .fill_width(),
                    );
                }
                PresetParams::PlanetaryReducer(p) => {
                    let is_full = p.full_scale_100k;
                    sections.push(param_number_row(
                        "Sun / Planet teeth",
                        "planetary-teeth",
                        &ui.num_cnt_n,
                        8.0,
                        16.0,
                        2.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::PlanetaryReducer(ref mut pr) = st.params {
                                pr.sun_teeth = (v.round() as u32).clamp(8, 16);
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(
                        button(if is_full {
                            "Switch to Interactive (~19k)"
                        } else {
                            "Full Scale (111k+ Atoms)"
                        })
                        .variant(ButtonVariant::Secondary)
                        .on_click(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            if let PresetParams::PlanetaryReducer(ref mut pr) = st.params {
                                pr.full_scale_100k = !pr.full_scale_100k;
                                st.request_rebuild(true);
                            }
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width(),
                    );
                    sections.push(
                        button("Open Machine Co-Simulator")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::MACHINE)
                            .on_click(clone!([state, ui], move || {
                                ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                                {
                                    let mut st = state.borrow_mut();
                                    if !st.has_machine_sim() {
                                        st.init_machine_sim();
                                    }
                                    st.machine_playing = true;
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    );
                }
                PresetParams::StewartWorkstation(p) => {
                    let is_full = p.full_scale_20nm;
                    sections.push(param_number_row(
                        "Carousel pockets",
                        "workstation-pockets",
                        &ui.num_cnt_n,
                        4.0,
                        8.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartWorkstation(ref mut ws) = st.params {
                                ws.carousel_pockets = (v.round() as u32).clamp(4, 8);
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(
                        button(if is_full {
                            "Switch to Interactive (~28k)"
                        } else {
                            "Full 20 nm Scale (177k Atoms)"
                        })
                        .variant(ButtonVariant::Secondary)
                        .on_click(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            if let PresetParams::StewartWorkstation(ref mut ws) = st.params {
                                ws.full_scale_20nm = !ws.full_scale_20nm;
                                st.request_rebuild(true);
                            }
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width(),
                    );
                    sections.push(
                        button("Open Machine Co-Simulator")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::MACHINE)
                            .on_click(clone!([state, ui], move || {
                                ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                                {
                                    let mut st = state.borrow_mut();
                                    if !st.has_machine_sim() {
                                        st.init_machine_sim();
                                    }
                                    st.machine_playing = true;
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    );
                }
                PresetParams::Pdk0Interlock(_) => {
                    sections.push(param_length_row(
                        "Rod width",
                        "pdk0-width",
                        &ui.num_outer_r,
                        7.0,
                        14.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                                p.rod_width_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Rod length",
                        "pdk0-length",
                        &ui.num_length,
                        24.0,
                        48.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                                p.rod_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Resting gap",
                        "pdk0-gap",
                        &ui.num_bore_r,
                        2.8,
                        4.8,
                        0.1,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                                p.initial_gap_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                }
                PresetParams::Pdk1Rotary(_) => {
                    sections.push(param_length_row(
                        "Balance arm",
                        "pdk1-arm",
                        &ui.num_outer_r,
                        15.0,
                        26.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                                p.arm_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Pivot bore",
                        "pdk1-bore",
                        &ui.num_bore_r,
                        7.8,
                        12.0,
                        0.2,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                                p.bore_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Pivot CNT (n, n)",
                        "pdk1-cnt",
                        &ui.num_cnt_n,
                        5.0,
                        8.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                                p.pivot_cnt_n = v.round().clamp(5.0, 8.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                }
                PresetParams::FlexureHinge(_) => {
                    sections.push(param_length_row(
                        "Blade length",
                        "flex-len",
                        &ui.num_outer_r,
                        10.0,
                        24.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::FlexureHinge(ref mut p) = st.params {
                                p.blade_length_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Blade thickness",
                        "flex-thick",
                        &ui.num_bore_r,
                        4.0,
                        8.5,
                        0.2,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::FlexureHinge(ref mut p) = st.params {
                                p.blade_thickness_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Hinge depth",
                        "flex-depth",
                        &ui.num_length,
                        8.0,
                        18.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::FlexureHinge(ref mut p) = st.params {
                                p.depth_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Tip bend",
                        "flex-bend",
                        &ui.num_cnt_n,
                        -2.5,
                        2.5,
                        0.2,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::FlexureHinge(ref mut p) = st.params {
                                p.tip_deflection_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                }
                PresetParams::InvoluteGear(_) => {
                    sections.push(param_length_row(
                        "Pitch radius",
                        "gear-pitch",
                        &ui.num_outer_r,
                        11.0,
                        20.0,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::InvoluteGear(ref mut p) = st.params {
                                p.pitch_radius_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "Tooth count",
                        "gear-teeth",
                        &ui.num_cnt_n,
                        6.0,
                        12.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::InvoluteGear(ref mut p) = st.params {
                                p.tooth_count = v.round().clamp(6.0, 12.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Face width",
                        "gear-width",
                        &ui.num_length,
                        7.2,
                        14.4,
                        0.5,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::InvoluteGear(ref mut p) = st.params {
                                p.face_width_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                }
                PresetParams::OrthogonalGears(_) => {
                    sections.push(param_number_row(
                        "Tooth count",
                        "ortho-teeth",
                        &ui.num_cnt_n,
                        6.0,
                        10.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                                p.tooth_count = v.round().clamp(6.0, 10.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Face width",
                        "ortho-width",
                        &ui.num_length,
                        6.4,
                        10.0,
                        0.4,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                                p.face_width_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_number_row(
                        "CNT bearing index (n,n)",
                        "ortho-cnt",
                        &ui.num_bore_r,
                        10.0,
                        16.0,
                        1.0,
                        clone!([state, ui], move |v| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                                p.bearing_cnt_n = v.round().clamp(10.0, 16.0) as u32;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(
                        button("Open Machine Co-Simulator")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::MACHINE)
                            .on_click(clone!([state, ui], move || {
                                ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                                {
                                    let mut st = state.borrow_mut();
                                    if !st.has_machine_sim() {
                                        st.init_machine_sim();
                                    }
                                    st.machine_playing = true;
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    );
                    let atom_count = state.borrow().assembly.atoms.len();
                    let over_budget = atom_count > crate::worker::MAX_GPU_MD_ATOMS;
                    let md_tip = if is_busy {
                        "Wait for the active background physics job to finish\nbefore running Full-Atom MD."
                            .to_string()
                    } else if over_budget {
                        format!(
                            "Full-Atom MD supports up to {} atoms (current: {})\nExport to LAMMPS for batch MD.",
                            format_count(crate::worker::MAX_GPU_MD_ATOMS),
                            format_count(atom_count),
                        )
                    } else {
                        "Driven Full-Atom MD (3.2 ps GPU verification)\nDrives primary gear shafts while the follower spins from atomic contact, then opens Trajectory."
                            .to_string()
                    };
                    sections.push(
                        Tooltip::new(md_tip)
                            .trigger(
                                button("Run Driven Full-Atom MD")
                                    .variant(ButtonVariant::Secondary)
                                    .icon(icons::THERMOMETER)
                                    .disabled(is_busy || over_budget)
                                    .on_click(clone!([state, ui], move || {
                                        state.borrow_mut().request_driven_md();
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("inspector-driven-md-btn")
                                    .fill_width(),
                            )
                            .build(),
                    );
                }
                PresetParams::ConcaveChannel(_) => {
                    sections.push(param_length_row(
                        "Channel span",
                        "chan-span",
                        &ui.num_outer_r,
                        10.0,
                        32.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::ConcaveChannel(ref mut p) = st.params {
                                p.span_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(param_length_row(
                        "Channel depth",
                        "chan-depth",
                        &ui.num_length,
                        7.0,
                        28.0,
                        1.0,
                        unit,
                        clone!([state, ui], move |val_a| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::ConcaveChannel(ref mut p) = st.params {
                                p.depth_angstrom = val_a;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }),
                    ));
                    sections.push(passivant_row(state, ui));
                    sections.push(dimer_toggle_row(state, ui));
                }
                PresetParams::MillionAtomBenchmark => {
                    sections.push(
                    label("Bulk cubic-diamond stress scene (>1,000,000 atoms) for viewport frame-rate verification.")
                        .caption()
                        .secondary()
                        .build(),
                );
                }
            }
        }

        // Section 1b: Bi-Directional Visual Part Authoring & Click-to-Mate (Design mode)
        if factory_ctx.is_none() {
            sections.extend(crate::cad_author_panel::build_visual_cad_and_mate_sections(
                state, ui,
            ));
        }

        // Section 2: Kinematic Mate Scrubber (supports multi-mate selection)
        if let Some((active_m_idx, mate_names, mate_name, val, min, max, unit_lbl)) = mate_info {
            let axis_pinned = state.borrow().preferences.mate_gizmo_mode
                == crate::preferences::MateGizmoMode::Always;
            sections.push(divider().build());
            sections.push(
                hstack([
                    section_heading("KINEMATIC MATE"),
                    spacer().build(),
                    Tooltip::new(crate::keybindings::label_with_shortcut(
                        "Pin 3D mate axis gizmo on or auto-hide when idle",
                        &ui.actions,
                        crate::keybindings::VIEW_MATE_GIZMO,
                    ))
                    .trigger(
                        button(if axis_pinned { "Axis On" } else { "Axis" })
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::AXIS)
                            .active(axis_pinned)
                            .on_click(clone!([state, ui], move || {
                                ui.toggle_mate_gizmo_with_toast(&state);
                            }))
                            .build()
                            .key("inspector-axis-gizmo-btn"),
                    )
                    .build(),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            if mate_names.len() > 1 {
                ui.mate_select.selected_signal().set(Some(active_m_idx));
                let mate_opts: Vec<&str> = mate_names.iter().map(String::as_str).collect();
                sections.push(
                    select_with_state(&mate_opts, &ui.mate_select)
                        .on_change(clone!([state, ui], move |idx, _| {
                            let mut st = state.borrow_mut();
                            st.active_mate_idx = idx;
                            st.view.active_mate_idx = idx;
                            st.pmf_curve = None;
                            st.pulse_mate_gizmo();
                            st.gpu_dirty = true;
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width(),
                );
            }
            if (ui.mate_val.get_untracked() - val as f32).abs() > 1e-4 {
                ui.mate_val.set(val as f32);
            }
            let min_f32 = min as f32;
            let max_f32 = max as f32;
            let scrubber_key = format!("inspector-mate-scrubber-{active_m_idx}-{mate_name}");
            sections.push(
                component(
                    scrubber_key,
                    clone!([state, ui, mate_name], move || {
                        with_control_size(ControlSize::Small, || {
                            let live = ui.mate_val.get();
                            let u = ui.length_unit.get();
                            let readout = if unit_lbl == "Å" {
                                u.format_angstrom(f64::from(live))
                            } else {
                                format!("{live:.1}{unit_lbl}")
                            };
                            vstack([
                                hstack([
                                    label(&mate_name).caption().secondary().build(),
                                    spacer().build(),
                                    label(&readout).caption().monospace().tabular_nums().build(),
                                ])
                                .build()
                                .fill_width(),
                                slider(&ui.mate_val)
                                    .key("inspector-mate-slider")
                                    .range(min_f32, max_f32)
                                    .on_change(clone!([state, ui], move |v| {
                                        let paused_playback = {
                                            let mut st = state.borrow_mut();
                                            st.clamped_mate_index().is_some_and(|m_idx| {
                                                st.scrub_mate_scalar(m_idx, f64::from(v))
                                            })
                                        };
                                        if paused_playback {
                                            ui.bump_scene();
                                        }
                                    }))
                                    .build()
                                    .fill_width(),
                            ])
                            .gap(Space::Xs)
                            .build()
                            .fill_width()
                        })
                    }),
                )
                .fill_width(),
            );
        }

        // Section 3: Cross-Section Cutaway Planes (collapsible accordion)
        sections.push(divider().build());
        let cut_open = ui.sec_cutaway_open.get();
        let cut_active = ui.slice_x.get() < 0.999
            || ui.slice_y.get() < 0.999
            || ui.slice_z.get() < 0.999
            || ui.hide_h_toggle.get();
        let cut_title = if cut_active {
            "CUTAWAY PLANES · Active"
        } else {
            "CUTAWAY PLANES"
        };
        sections.push(
            hstack([
                button(cut_title)
                    .variant(ButtonVariant::Ghost)
                    .icon(if cut_open {
                        icons::CHEVRON_DOWN
                    } else {
                        icons::CHEVRON_RIGHT
                    })
                    .on_click(clone!([ui], move || {
                        ui.sec_cutaway_open
                            .set(!ui.sec_cutaway_open.get_untracked());
                    }))
                    .build()
                    .key("cutaway-accordion-btn")
                    .with_style(|s| {
                        s.flex_grow(1.0)
                            .min_width(0.0)
                            .justify(lumina::JustifyContent::Start)
                    }),
                button("Reset")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::RESET)
                    .on_click(clone!([state, ui], move || {
                        ui.slice_x.set(1.0);
                        ui.slice_y.set(1.0);
                        ui.slice_z.set(1.0);
                        ui.hide_h_toggle.set(false);
                        let mut st = state.borrow_mut();
                        st.view.slice_x = 1.0;
                        st.view.slice_y = 1.0;
                        st.view.slice_z = 1.0;
                        st.view.hide_hydrogens = false;
                        st.preferences.hide_hydrogens = false;
                        st.gpu_dirty = true;
                        st.save_preferences_if_enabled();
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        if cut_open {
            sections.push(slice_row(
                "inspector-slice-x",
                "X slice",
                &ui.slice_x,
                clone!([state], move |v| {
                    let mut st = state.borrow_mut();
                    st.view.slice_x = v;
                    if st.view.show_cutaway_frame {
                        st.gpu_dirty = true;
                    }
                }),
            ));
            sections.push(slice_row(
                "inspector-slice-y",
                "Y slice",
                &ui.slice_y,
                clone!([state], move |v| {
                    let mut st = state.borrow_mut();
                    st.view.slice_y = v;
                    if st.view.show_cutaway_frame {
                        st.gpu_dirty = true;
                    }
                }),
            ));
            sections.push(slice_row(
                "inspector-slice-z",
                "Z slice",
                &ui.slice_z,
                clone!([state], move |v| {
                    let mut st = state.borrow_mut();
                    st.view.slice_z = v;
                    if st.view.show_cutaway_frame {
                        st.gpu_dirty = true;
                    }
                }),
            ));
            sections.push(
                hstack([
                    label("Show cutaway frame")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.show_cutaway_frame_toggle, "")
                        .on_change(clone!([state, ui], move |enabled| {
                            state.borrow_mut().set_cutaway_frame(enabled);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                hstack([
                    label("Slice housing only")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.cut_housing_toggle, "")
                        .on_change(clone!([state, ui], move |enabled| {
                            {
                                let mut st = state.borrow_mut();
                                st.view.cut_housing_only = enabled;
                                st.preferences.cut_housing_only = enabled;
                                st.save_preferences_if_enabled();
                            }
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                hstack([
                    label("Hide surface hydrogens")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.hide_h_toggle, "")
                        .on_change(clone!([state, ui], move |enabled| {
                            let mut st = state.borrow_mut();
                            st.view.hide_hydrogens = enabled;
                            st.preferences.hide_hydrogens = enabled;
                            st.gpu_dirty = true;
                            st.save_preferences_if_enabled();
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }

        // Section 3b: Camera Bookmarks (persisted inside .eutactic project bundles)
        sections.push(divider().build());
        {
            let bookmarks: Vec<String> = state
                .borrow()
                .camera_bookmarks
                .iter()
                .map(|b| b.name.clone())
                .collect();
            let mut bm_rows: Vec<View> = vec![
                hstack([
                    section_heading("CAMERA VIEWS"),
                    spacer().build(),
                    button("Save View")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FIT_VIEW)
                        .on_click(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            let next_n = st.camera_bookmarks.len() + 1;
                            let name = format!("View {next_n}");
                            st.add_camera_bookmark(name.clone());
                            drop(st);
                            let _ = ui.toasts.success(format!("Saved camera view '{name}'."));
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-save-camera-view-btn"),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            ];
            if bookmarks.is_empty() {
                bm_rows.push(
                    label("Save viewpoints to jump back or persist inside .eutactic projects.")
                        .caption()
                        .secondary()
                        .build(),
                );
            } else {
                for (idx, bm_name) in bookmarks.into_iter().enumerate() {
                    let jump_name = bm_name.clone();
                    bm_rows.push(
                        hstack([
                            button(bm_name)
                                .variant(ButtonVariant::Secondary)
                                .icon(icons::FIT_VIEW)
                                .on_click(clone!([state, ui, jump_name], move || {
                                    if state.borrow_mut().jump_to_camera_bookmark(idx) {
                                        let _ = ui.toasts.info(format!("Jumped to '{jump_name}'."));
                                        ui.bump_scene();
                                    }
                                }))
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0))
                                .key(format!("inspector-camera-bookmark-{idx}")),
                            icon_button(icons::CLOSE, "Remove camera view")
                                .on_click(clone!([state, ui], move || {
                                    if state.borrow_mut().remove_camera_bookmark(idx).is_some() {
                                        ui.bump_scene();
                                    }
                                }))
                                .build()
                                .key(format!("inspector-camera-bookmark-del-{idx}")),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
                }
            }
            sections.push(
                vstack(bm_rows)
                    .gap(Space::Xs)
                    .build()
                    .fill_width()
                    .key("inspector-camera-bookmarks-card"),
            );
        }

        // Section 4: Force Model & Energetics Summary
        sections.push(divider().build());
        sections.push(section_heading(if is_relaxed {
            "ENERGETICS (RELAXED)"
        } else {
            "ENERGETICS (AS BUILT)"
        }));
        {
            let (has_custom, fm_meta, fm_desc, fm_notice, warmstart_on, polar_charge_mode) =
                force_model_info;
            let opts = if has_custom {
                FORCE_MODEL_CUSTOM_OPTIONS
            } else {
                FORCE_MODEL_BASE_OPTIONS
            };
            let mut fm_rows: Vec<View> = vec![
                hstack([
                    label("Force model").caption().secondary().build(),
                    spacer().build(),
                    button("Load Weights…")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FOLDER_OPEN)
                        .on_click(clone!([state, ui], move || {
                            let state = Rc::clone(&state);
                            let ui = ui.clone();
                            platform_io::open_delta_weights_file(move |result| match result {
                                Ok((name, bytes)) => {
                                    ui.apply_custom_delta_bytes(name, &bytes, &state);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            });
                        }))
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
                select_with_state(opts, &ui.force_model_select)
                    .on_change(clone!([state, ui], move |idx, _| {
                        ui.select_force_model(idx, &state);
                    }))
                    .build()
                    .fill_width(),
            ];
            if let Some(meta_txt) = fm_meta {
                fm_rows.push(
                    label(meta_txt)
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build(),
                );
            }
            fm_rows.push(label(fm_desc).caption().secondary().wrap().build());
            if let Some(notice_txt) = fm_notice {
                fm_rows.push(
                    lumina_ui::widgets::alert(notice_txt)
                        .variant(lumina_ui::widgets::AlertVariant::Warning)
                        .build()
                        .key("force-model-fallback-alert"),
                );
            }
            let warmstart_help = if warmstart_on {
                "Preconditions relaxation and live sculpting with a 13.5 KB equivariant stiffness network for faster convergence. Exact conservative forces still gate every step and stopping tolerance."
            } else {
                "Disabled — relaxation and sculpting run plain unpreconditioned FIRE directly on the active force model."
            };
            fm_rows.push(
                hstack([
                    Tooltip::new(
                        "Uses a compact equivariant local stiffness network to precondition FIRE relaxation and sculpting. Turn off anytime to run plain standard FIRE."
                            .to_string(),
                    )
                    .trigger(label("Neural FIRE warm-start").caption().secondary().build())
                    .build(),
                    spacer().build(),
                    toggle(&ui.fire_warmstart_toggle, "")
                        .on_change(clone!([state, ui], move |enabled| {
                            {
                                let mut st = state.borrow_mut();
                                st.use_neural_fire_warmstart = enabled;
                                st.preferences.use_neural_fire_warmstart = enabled;
                                st.save_preferences_if_enabled();
                            }
                            ui.prefs_fire_warmstart_toggle.set(enabled);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-fire-warmstart-toggle"),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            fm_rows.push(label(warmstart_help).caption().secondary().wrap().build());
            let polar_help = match polar_charge_mode {
                eutactic_phys::PartialChargeMode::Neural => {
                    "15 KB PBE/def2-SVP DFT bond-transfer network predicts 3D polar surface dipoles across all 12 elements with exact per-part neutrality. Switch to Classic Gasteiger or Off anytime."
                }
                eutactic_phys::PartialChargeMode::Gasteiger => {
                    "Legacy 1980 Gasteiger–Marsili topological partial charges (ignores 3D strain and surface dipole curvature)."
                }
                eutactic_phys::PartialChargeMode::Off => {
                    "Disabled — zero partial charges (purely nonpolar van der Waals contact and fluid interactions)."
                }
            };
            fm_rows.push(
                hstack([
                    Tooltip::new(eutactic_phys::POLAR_CHARGES_UI_EXPLANATION.to_string())
                        .trigger(label("Polar surface charges").caption().secondary().build())
                        .build(),
                    spacer().build(),
                    select_with_state(
                        eutactic_phys::PartialChargeMode::LABELS,
                        &ui.inspector_polar_charge_select,
                    )
                    .on_change(clone!([state, ui], move |idx, _| {
                        let req = eutactic_phys::PartialChargeMode::from_index(idx);
                        let eff =
                            req.effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some());
                        {
                            let mut st = state.borrow_mut();
                            st.set_polar_charge_mode(eff);
                        }
                        ui.prefs_polar_charge_select
                            .selected_signal()
                            .set(Some(eff.index()));
                        ui.inspector_polar_charge_select
                            .selected_signal()
                            .set(Some(eff.index()));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("inspector-polar-charge-select"),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            fm_rows.push(label(polar_help).caption().secondary().wrap().build());
            sections.push(
                vstack(fm_rows)
                    .gap(Space::Xs)
                    .align(AlignItems::Stretch)
                    .build()
                    .fill_width()
                    .key("force-model-section"),
            );
        }
        sections.push(kv_row("Total energy", format!("{:.1} eV", energy.total_ev)));
        sections.push(kv_row(
            "Bonds / Angles",
            format!("{:.1} / {:.1} eV", energy.bond_ev, energy.angle_ev),
        ));
        sections.push(kv_row("van der Waals", format!("{:.2} eV", energy.vdw_ev)));
        sections.push(kv_row(
            "Max force |F|",
            format!("{:.3} eV/Å", energy.max_force_ev_a),
        ));

        // Section 4b: General 6×6 Stiffness & 300 K Thermal Jitter Probe
        sections.push(divider().build());
        {
            let mut st_rows: Vec<View> = vec![
                hstack([
                    section_heading("STIFFNESS & JITTER"),
                    spacer().build(),
                    button(if is_busy {
                        "Probing…"
                    } else {
                        "Measure 6×6"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::GAUGE)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_stiffness_probe();
                        ui.bump_scene();
                    }))
                    .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            ];
            if let Some(ref rep) = stiffness_info {
                st_rows.push(kv_row(
                    "Probed part",
                    format!("{} ({}/6 DOFs)", rep.part_name, rep.constrained_dof_count),
                ));
                st_rows.push(kv_row(
                    "Linear stiffness",
                    format!(
                        "{:.1} / {:.1} / {:.1} N/m",
                        rep.translational_stiffness_npm[0],
                        rep.translational_stiffness_npm[1],
                        rep.translational_stiffness_npm[2]
                    ),
                ));
                st_rows.push(kv_row(
                    "Rotational stiffness",
                    format!(
                        "{:.1} / {:.1} / {:.1} nN·nm",
                        rep.rotational_stiffness_nm_per_rad[0] * 1.0e18,
                        rep.rotational_stiffness_nm_per_rad[1] * 1.0e18,
                        rep.rotational_stiffness_nm_per_rad[2] * 1.0e18
                    ),
                ));
                st_rows.push(kv_row(
                    "300 K 3D jitter",
                    format!("{:.2} pm", rep.rms_jitter_3d_nm * 1_000.0),
                ));
            } else {
                st_rows.push(
                    label("Probe any part's 6×6 tangent stiffness tensor and 300 K equipartition jitter.")
                        .caption()
                        .secondary()
                        .build(),
                );
            }
            sections.push(
                vstack(st_rows)
                    .gap(Space::Xs)
                    .align(AlignItems::Stretch)
                    .build()
                    .fill_width()
                    .key("stiffness-probe-section"),
            );
        }

        // Section 5: Resting Selected-Atom Hint (active selections are surfaced at the top)
        if !has_active_atom_selection {
            sections.push(divider().build());
            sections.push(
                hstack([
                    section_heading("SELECTED ATOM"),
                    spacer().build(),
                    make_caliper_toggle_btn(),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                label(
                    "Click any atom to inspect or edit it. Enable Caliper (C) or Shift+Click 2–4 atoms to measure.",
                )
                .caption()
                .secondary()
                .build(),
            );
        }

        vstack(sections)
            .gap(Space::Sm)
            .align(AlignItems::Stretch)
            .padding(Space::Md)
            .build()
            .fill_width()
    });

    let scroller = scroll_view(body)
        .controller(&ui.inspector_scroll)
        .key_prefix("inspector-scroll")
        .fill()
        .build();
    let scroller_wrap = View::new()
        .with_style(|s| {
            s.column()
                .align(AlignItems::Stretch)
                .width_percent(100.0)
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .child(scroller);

    vstack([header, divider().build(), scroller_wrap])
        .gap(Space::Px(0.0))
        .align(AlignItems::Stretch)
        .build()
        .with_style(move |s| {
            s.background(tc.surface)
                .width_percent(100.0)
                .height_percent(100.0)
                .min_width(0.0)
                .overflow(Overflow::Hidden)
        })
}

fn section_heading(text: &str) -> View {
    label(text).caption().secondary().build()
}

#[allow(clippy::too_many_arguments)]
fn param_length_row(
    base_caption: &str,
    key: &str,
    num_state: &NumberInputState,
    min_a: f64,
    max_a: f64,
    step_a: f64,
    unit: crate::state::LengthUnit,
    on_commit_angstrom: impl Fn(f64) + 'static,
) -> View {
    let precision = match unit {
        crate::state::LengthUnit::Nanometers => 2,
        crate::state::LengthUnit::Angstroms => 1,
    };
    hstack([
        label(format!("{base_caption} ({})", unit.suffix()))
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(num_state)
            .key(key)
            .range(unit.from_angstrom_f32(min_a), unit.from_angstrom_f32(max_a))
            .step(unit.from_angstrom_f32(step_a))
            .precision(precision)
            .on_change(move |v| on_commit_angstrom(unit.to_angstrom_f64(v)))
            .build()
            .with_style(|s| s.width(crate::theme::scaled_px(96.0))),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn param_number_row(
    caption: &str,
    key: &str,
    num_state: &NumberInputState,
    min: f32,
    max: f32,
    step: f32,
    on_commit: impl Fn(f32) + 'static,
) -> View {
    hstack([
        label(caption)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(num_state)
            .key(key)
            .range(min, max)
            .step(step)
            .on_change(on_commit)
            .build()
            .with_style(|s| s.width(crate::theme::scaled_px(96.0))),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn passivant_row(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    vstack([
        label("Surface passivation").caption().secondary().build(),
        select_with_state(PASSIVANT_OPTIONS, &ui.passivant_select)
            .on_change(clone!([state, ui], move |idx, _| {
                let species = idx_to_passivant(idx);
                let mut st = state.borrow_mut();
                match st.params {
                    PresetParams::SleeveBearing(ref mut p) => p.passivant = species,
                    PresetParams::TelescopingStrut(ref mut p) => p.passivant = species,
                    PresetParams::StewartArm(ref mut p) => p.passivant = species,
                    PresetParams::Diamond100Seed(ref mut p) => p.passivant = species,
                    PresetParams::PlanetaryReducer(ref mut p) => p.passivant = species,
                    PresetParams::StewartWorkstation(ref mut p) => p.passivant = species,
                    PresetParams::Pdk0Interlock(ref mut p) => p.passivant = species,
                    PresetParams::Pdk1Rotary(ref mut p) => p.passivant = species,
                    PresetParams::FlexureHinge(ref mut p) => p.passivant = species,
                    PresetParams::InvoluteGear(ref mut p) => p.passivant = species,
                    PresetParams::OrthogonalGears(ref mut p) => p.passivant = species,
                    PresetParams::ConcaveChannel(ref mut p) => p.passivant = species,
                    PresetParams::HeteroatomicBearing(_)
                    | PresetParams::ReactiveSubbox(_)
                    | PresetParams::MillionAtomBenchmark => {}
                }
                st.request_rebuild(false);
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .fill_width(),
    ])
    .gap(Space::Xs)
    .build()
    .fill_width()
}

fn dimer_toggle_row(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    hstack([
        label("Diamond (100) 2×1 dimers")
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        toggle(&ui.recon_toggle, "")
            .on_change(clone!([state, ui], move |enabled| {
                let mut st = state.borrow_mut();
                match st.params {
                    PresetParams::SleeveBearing(ref mut p) => p.reconstruct_100_dimers = enabled,
                    PresetParams::ConcaveChannel(ref mut p) => p.reconstruct_100_dimers = enabled,
                    _ => {}
                }
                st.request_rebuild(false);
                drop(st);
                ui.bump_scene();
            }))
            .build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn slice_row(
    key: &'static str,
    title: &'static str,
    sig: &lumina::Signal<f32>,
    on_change: impl Fn(f32) + 'static,
) -> View {
    let sig = sig.clone();
    let on_change = Rc::new(on_change);
    let slider_key = format!("{key}-slider");
    component(key, move || {
        with_control_size(ControlSize::Small, || {
            let pct = (sig.get() * 100.0).round() as i32;
            let cb = Rc::clone(&on_change);
            hstack([
                label(title)
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(62.0).flex_shrink(0.0)),
                slider(&sig)
                    .key(&slider_key)
                    .range(0.05, 1.0)
                    .on_change(move |v| cb(v))
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label(format!("{pct}%"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(36.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width()
        })
    })
    .fill_width()
}

fn kv_row(key: &str, value: String) -> View {
    hstack([
        label(key).caption().secondary().build(),
        spacer().build(),
        label(&value).caption().monospace().tabular_nums().build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

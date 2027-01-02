//! Wave 3 Inspector section: Visual Surface-Region Passivation, Valence-Safe Heteroatomic Doping,
//! Covalent Part Welding (`SmoothUnion`), and Parametric Linked Clearance & Multi-Scale Scaling.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    RecipeGeometry, RecipePassivantKind, VisualDopingPreset, VisualSurfaceZone, recipe_inspect_part,
};
use lumina::{AlignItems, JustifyContent, Radius, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{ButtonVariant, button, icon_button, number_input, select_with_state};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

const REGION_PASSIVANT_OPTIONS: &[&str] = &[
    "Fluorine (F)",
    "Chlorine (Cl)",
    "Hydrogen (H)",
    "Bare Active Site",
];

const DOPING_PRESET_OPTIONS: &[&str] = &[
    VisualDopingPreset::SiliconTensionBand.display_name(),
    VisualDopingPreset::GermaniumCore.display_name(),
    VisualDopingPreset::OxygenBridge.display_name(),
    VisualDopingPreset::SulfurRaceway.display_name(),
    VisualDopingPreset::NitrogenSpline.display_name(),
];

/// Builds the Wave 3 **Surface Chemistry, Covalent Welding & Parametric Scaling** card.
///
/// On built-in presets or imported assemblies (before forking), still exposes the collapsed
/// accordion header with a 1-click *Fork as Recipe* prompt so surface coatings, doping,
/// welding, and invariant-gap scaling remain discoverable from launch.
pub fn build_chemistry_weld_and_links_section(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let (has_recipe, snap_opt, is_busy, other_parts, other_crystal_parts, unit) = {
        let st = state.borrow();
        let Some(ref rec) = st.active_recipe else {
            return build_chemistry_preset_stub(state, ui, st.worker.is_busy());
        };
        let sel_pid = match st.selected_part {
            Some(id) => id,
            None if st.assembly.parts.len() == 1 => st.assembly.parts[0].id,
            None => {
                return build_chemistry_select_part_stub(ui);
            }
        };
        let sel_idx = usize::from(sel_pid);
        let snap = recipe_inspect_part(rec, sel_idx);
        let mut others: Vec<(usize, String)> = Vec::new();
        let mut other_crystals: Vec<(usize, String)> = Vec::new();
        let sel_is_crystal = rec
            .parts
            .get(sel_idx)
            .is_some_and(|p| matches!(p.geometry, RecipeGeometry::Crystal { .. }));
        for (idx, p) in rec.parts.iter().enumerate() {
            if idx != sel_idx {
                others.push((idx, p.name.clone()));
                if sel_is_crystal && matches!(p.geometry, RecipeGeometry::Crystal { .. }) {
                    other_crystals.push((idx, p.name.clone()));
                }
            }
        }
        (
            true,
            snap,
            st.worker.is_busy(),
            others,
            other_crystals,
            st.length_unit,
        )
    };
    let _ = has_recipe;

    let Some(snap) = snap_opt else {
        return Vec::new();
    };

    let tc = ThemeContext::current_theme().colors().clone();
    let part_idx = snap.part_idx;
    let is_open = ui.sec_chemistry_open.get();
    let active_rule_count = snap.passivation_regions.len() + snap.substitutions.len();
    let header_title = if active_rule_count == 0 {
        "SURFACE CHEMISTRY, WELD & SCALE".to_string()
    } else if active_rule_count == 1 {
        "SURFACE CHEMISTRY · 1 rule".to_string()
    } else {
        format!("SURFACE CHEMISTRY · {active_rule_count} rules")
    };
    let mut rows: Vec<View> = Vec::new();

    // Collapsible header (toggles live 3D chemistry zone wireframe preview!)
    rows.push(
        Tooltip::new(
            "Coat spatial surface zones with passivants (H/F/Cl/Bare), apply valence-safe heteroatomic doping, weld crystals smoothly, or link & scale clearances. Expanding shows a live 3D zone boundary wireframe.",
        )
        .trigger(
            button(header_title)
                .variant(ButtonVariant::Ghost)
                .icon(if is_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([state, ui], move || {
                    let next = !ui.sec_chemistry_open.get_untracked();
                    ui.sec_chemistry_open.set(next);
                    ui.sync_chemistry_preview(&state);
                    ui.bump_scene();
                }))
                .build()
                .key("chem-accordion-btn")
                .with_style(|s| s.justify(JustifyContent::Start))
                .fill_width(),
        )
        .build()
        .fill_width(),
    );

    if !is_open {
        let card = vstack(rows)
            .gap(Space::Xs)
            .align(AlignItems::Stretch)
            .build()
            .fill_width()
            .with_style(move |s| {
                s.background(tc.surface_elevated)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
                    .padding_edges(Space::Sm, Space::Sm, Space::Sm, Space::Sm)
            })
            .key("wave3-chemistry-links-card");
        return vec![card];
    }

    // 1. Surface Region Passivation & Heteroatomic Doping
    let zone_idx = ui.chem_zone_select.selected_signal().get().unwrap_or(0);
    let (z_min, z_max) = if zone_idx >= 2 {
        (-80.0_f32, 80.0_f32)
    } else {
        (3.0_f32, 80.0_f32)
    };
    rows.push(
        hstack([
            Tooltip::new(
                "Spatial zone to modify: inner bearing bore (≤ R, emerald preview), outer rim (≥ R, amber preview), or top/bottom end caps (cyan z plane).",
            )
            .trigger(
                select_with_state(
                    &[
                        &format!("Inner Bore ≤ R ({})", unit.suffix()),
                        &format!("Outer Rim ≥ R ({})", unit.suffix()),
                        &format!("Top Cap z ≥ ({})", unit.suffix()),
                        &format!("Bottom Cap z ≤ ({})", unit.suffix()),
                    ],
                    &ui.chem_zone_select,
                )
                    .label("Chemistry zone")
                    .on_change(clone!([state, ui], move |idx, _| {
                        let default_a = match idx {
                            1 => 14.5_f64,
                            2 => 4.0,
                            3 => -4.0,
                            _ => 12.5,
                        };
                        let u = ui.length_unit.get_untracked();
                        ui.chem_zone_value.sync(u.from_angstrom_f32(default_a));
                        ui.sync_chemistry_preview(&state);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("chem-zone-select")
                    .fill_width(),
            )
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            Tooltip::new(format!(
                "Zone radial or axial boundary in {} — updates the 3D boundary ring live",
                unit.suffix()
            ))
                .trigger(
                    number_input(&ui.chem_zone_value)
                        .key("chem-zone-value")
                        .label("Zone boundary value")
                        .range(
                            unit.from_angstrom_f32(f64::from(z_min)),
                            unit.from_angstrom_f32(f64::from(z_max)),
                        )
                        .step(unit.from_angstrom_f32(0.5).max(0.05))
                        .on_change(clone!([state, ui], move |_| {
                            ui.sync_chemistry_preview(&state);
                        }))
                        .build()
                        .with_style(|s| s.width(74.0).flex_shrink(0.0)),
                )
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    rows.push(
        hstack([
            Tooltip::new(
                "Surface passivant caps dangling carbon bonds so parts glide instead of cold-welding: H (compact), F (Teflon-like low friction), Cl (bulky stop), Bare (reactive site).",
            )
            .trigger(
                select_with_state(REGION_PASSIVANT_OPTIONS, &ui.chem_passivant_select)
                    .label("Zone surface passivant")
                    .build()
                    .fill_width(),
            )
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            Tooltip::new(
                "Apply this surface passivation coating to all cut ('dangling') bonds inside the selected zone.",
            )
            .trigger(
                button("Passivate")
                    .variant(ButtonVariant::Secondary)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let z_idx = ui
                            .chem_zone_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0);
                        let z_val = ui
                            .length_unit
                            .get_untracked()
                            .to_angstrom_f64(ui.chem_zone_value.get_untracked());
                        let zone = VisualSurfaceZone::from_index(z_idx, z_val);
                        let p_idx = ui
                            .chem_passivant_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0);
                        let pass = match p_idx {
                            1 => RecipePassivantKind::Chlorine,
                            2 => RecipePassivantKind::Hydrogen,
                            3 => RecipePassivantKind::Bare,
                            _ => RecipePassivantKind::Fluorine,
                        };
                        let res = state
                            .borrow_mut()
                            .visual_add_passivation_region(part_idx, zone, pass);
                        match res {
                            Ok((desc, toml)) => {
                                ui.sync_recipe_editor_text(&toml);
                                let _ = ui.toasts.success(desc);
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .key("chem-add-passivation-btn"),
            )
            .build()
            .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    rows.push(
        hstack([
            Tooltip::new(
                "Valence-safe heteroatomic dopant: swaps lattice carbons for Si/Ge (4-bond strain/core), O/S (2-bond bridges), or N (3-bond splines) without creating dangling-bond errors.",
            )
            .trigger(
                select_with_state(DOPING_PRESET_OPTIONS, &ui.chem_doping_select)
                    .label("Heteroatomic dopant")
                    .build()
                    .fill_width(),
            )
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            Tooltip::new(
                "Substitute matching lattice carbons inside the selected zone with this heteroatomic dopant.",
            )
            .trigger(
                button("Dope")
                    .variant(ButtonVariant::Secondary)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let z_idx = ui
                            .chem_zone_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0);
                        let z_val = f64::from(ui.chem_zone_value.get_untracked());
                        let zone = VisualSurfaceZone::from_index(z_idx, z_val);
                        let d_idx = ui
                            .chem_doping_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0);
                        let preset = VisualDopingPreset::from_index(d_idx);
                        let res = state
                            .borrow_mut()
                            .visual_add_substitution(part_idx, zone, preset);
                        match res {
                            Ok((desc, toml)) => {
                                ui.sync_recipe_editor_text(&toml);
                                let _ = ui.toasts.success(desc);
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .key("chem-add-doping-btn"),
            )
            .build()
            .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    // Active surface chemistry rules with 1-click removal.
    if !snap.passivation_regions.is_empty() || !snap.substitutions.is_empty() {
        rows.push(label("ACTIVE CHEMISTRY RULES").caption().tertiary().build());
        for rule in &snap.passivation_regions {
            let ridx = rule.index;
            rows.push(
                hstack([
                    label(format!("Cap · {}", rule.label))
                        .caption()
                        .monospace()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    Tooltip::new("Remove this surface passivation region")
                        .trigger(
                            icon_button(icons::CLOSE, format!("Remove {}", rule.label))
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    let res = state
                                        .borrow_mut()
                                        .visual_remove_passivation_region(part_idx, ridx);
                                    match res {
                                        Ok((desc, toml)) => {
                                            ui.sync_recipe_editor_text(&toml);
                                            let _ = ui.toasts.info(desc);
                                        }
                                        Err(err) => {
                                            let _ = ui.toasts.error(err);
                                        }
                                    }
                                    ui.bump_scene();
                                }))
                                .build()
                                .key(format!("chem-pass-remove-{ridx}")),
                        )
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }
        for sub in &snap.substitutions {
            let sidx = sub.index;
            rows.push(
                hstack([
                    label(format!("Dope · {}", sub.label))
                        .caption()
                        .monospace()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    Tooltip::new("Remove this heteroatomic doping rule")
                        .trigger(
                            icon_button(icons::CLOSE, format!("Remove {}", sub.label))
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    let res = state
                                        .borrow_mut()
                                        .visual_remove_substitution(part_idx, sidx);
                                    match res {
                                        Ok((desc, toml)) => {
                                            ui.sync_recipe_editor_text(&toml);
                                            let _ = ui.toasts.info(desc);
                                        }
                                        Err(err) => {
                                            let _ = ui.toasts.error(err);
                                        }
                                    }
                                    ui.bump_scene();
                                }))
                                .build()
                                .key(format!("chem-sub-remove-{sidx}")),
                        )
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }
    }

    // 2. Covalent Part Welding (SmoothUnion) when >= 2 crystal parts exist
    if !other_crystal_parts.is_empty() {
        rows.push(divider().build());
        rows.push(
            label("COVALENT WELD & BOOLEAN CUT")
                .caption()
                .secondary()
                .build(),
        );
        let weld_labels: Vec<&str> = other_crystal_parts
            .iter()
            .map(|(_, n)| n.as_str())
            .collect();
        let weld_indices: Vec<usize> = other_crystal_parts.iter().map(|(i, _)| *i).collect();
        let cur_w = ui
            .chem_weld_part_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        if cur_w >= weld_labels.len() {
            ui.chem_weld_part_select.selected_signal().set(Some(0));
        }
        rows.push(
            hstack([
                label("Partner").caption().secondary().build().no_shrink(),
                select_with_state(&weld_labels, &ui.chem_weld_part_select)
                    .label("Weld partner part")
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        rows.push(
            hstack([
                label(format!("Fillet ({})", unit.suffix()))
                    .caption()
                    .secondary()
                    .build()
                    .no_shrink(),
                Tooltip::new(format!(
                    "Covalent blend fillet radius in {} for Weld (0 = sharp union)",
                    unit.suffix()
                ))
                .trigger(
                    number_input(&ui.chem_weld_fillet)
                        .key("chem-weld-fillet")
                        .label("Weld fillet radius")
                        .range(0.0, unit.from_angstrom_f32(8.0))
                        .step(unit.from_angstrom_f32(0.5).max(0.05))
                        .build()
                        .with_style(|s| s.width(80.0).flex_shrink(0.0)),
                )
                .build()
                .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        rows.push(
            hstack([
                Tooltip::new(
                    "Covalently fuse two overlapping crystals into one continuous lattice with a smooth filleted joint (undoable via Boolean Feature History).",
                )
                .trigger(
                    button("Weld")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::LINK)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, weld_indices], move || {
                            let w_sel = ui
                                .chem_weld_part_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let Some(&src_idx) = weld_indices.get(w_sel) else {
                                return;
                            };
                            let fillet = ui
                                .length_unit
                                .get_untracked()
                                .to_angstrom_f64(ui.chem_weld_fillet.get_untracked());
                            let res = state
                                .borrow_mut()
                                .visual_weld_crystal_parts(part_idx, src_idx, fillet);
                            match res {
                                Ok((desc, toml)) => {
                                    ui.sync_recipe_editor_text(&toml);
                                    ui.sync_selected_part_inputs(&state.borrow());
                                    let _ = ui.toasts.success(desc);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("chem-weld-parts-btn"),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
                Tooltip::new(
                    "Boolean Subtract (A − B): carve the chosen crystal part out of the selected part to create off-center cutaway windows, pockets, or valve notches (removable in CSG Feature Stack).",
                )
                .trigger(
                    button("Cut (A − B)")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::SLICE)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, weld_indices], move || {
                            let w_sel = ui
                                .chem_weld_part_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let Some(&cut_idx) = weld_indices.get(w_sel) else {
                                return;
                            };
                            let res = state
                                .borrow_mut()
                                .visual_subtract_crystal_parts(part_idx, cut_idx);
                            match res {
                                Ok((desc, toml)) => {
                                    ui.sync_recipe_editor_text(&toml);
                                    ui.sync_selected_part_inputs(&state.borrow());
                                    let _ = ui.toasts.success(desc);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("chem-cut-parts-btn"),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }

    // 3. Parametric Linked Clearance & Invariant-Gap Multi-Scale Scaling
    rows.push(divider().build());
    rows.push(
        label("PARAMETRIC LINK & SCALE")
            .caption()
            .secondary()
            .build(),
    );

    if !other_parts.is_empty() {
        let link_labels: Vec<&str> = other_parts.iter().map(|(_, n)| n.as_str()).collect();
        let link_indices: Vec<usize> = other_parts.iter().map(|(i, _)| *i).collect();
        let cur_l = ui
            .chem_link_part_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        if cur_l >= link_labels.len() {
            ui.chem_link_part_select.selected_signal().set(Some(0));
        }
        rows.push(
            hstack([
                label("Partner").caption().secondary().build().no_shrink(),
                select_with_state(&link_labels, &ui.chem_link_part_select)
                    .label("Clearance link partner part")
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        rows.push(
            hstack([
                label(format!("Gap ({})", unit.suffix()))
                    .caption()
                    .secondary()
                    .build()
                    .no_shrink(),
                Tooltip::new(format!(
                    "Target radial van der Waals clearance ({}) locked via shared [params]",
                    unit.suffix()
                ))
                .trigger(
                    number_input(&ui.chem_link_gap)
                        .key("chem-link-gap")
                        .label("Target clearance gap")
                        .range(
                            unit.from_angstrom_f32(2.4),
                            unit.from_angstrom_f32(8.0),
                        )
                        .step(unit.from_angstrom_f32(0.1).max(0.01))
                        .build()
                        .with_style(|s| s.width(74.0).flex_shrink(0.0)),
                )
                .build()
                .no_shrink(),
                Tooltip::new(
                    "Link housing bore and concentric rotor via shared [params] so resizing automatically maintains a DRC-clean van der Waals gap (accounting for H/F/Cl passivant protrusion).",
                )
                .trigger(
                    button("Link Gap")
                        .variant(ButtonVariant::Secondary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, link_indices], move || {
                            let l_sel = ui
                                .chem_link_part_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let Some(&partner_idx) = link_indices.get(l_sel) else {
                                return;
                            };
                            let gap = ui
                                .length_unit
                                .get_untracked()
                                .to_angstrom_f64(ui.chem_link_gap.get_untracked());
                            let res = state.borrow_mut().visual_link_concentric_clearance(
                                part_idx,
                                partner_idx,
                                gap,
                            );
                            match res {
                                Ok((desc, toml)) => {
                                    ui.sync_recipe_editor_text(&toml);
                                    if let Some(ref rec) = state.borrow().active_recipe {
                                        ui.sync_recipe_param_inputs(rec);
                                    }
                                    ui.sync_selected_part_inputs(&state.borrow());
                                    let _ = ui.toasts.success(desc);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("chem-link-gap-btn"),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }

    let make_scale_btn = |lbl: &'static str, key: &'static str, factor: f64| {
        Tooltip::new(format!(
            "Scale assembly geometry by {lbl} while keeping atomic vdW clearances invariant"
        ))
        .trigger(
            button(lbl)
                .variant(ButtonVariant::Ghost)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let res = state.borrow_mut().visual_scale_assembly(factor);
                    match res {
                        Ok((desc, toml)) => {
                            ui.sync_recipe_editor_text(&toml);
                            if let Some(ref rec) = state.borrow().active_recipe {
                                ui.sync_recipe_param_inputs(rec);
                            }
                            ui.sync_selected_part_inputs(&state.borrow());
                            let _ = ui.toasts.success(desc);
                        }
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    }
                    ui.bump_scene();
                }))
                .build()
                .key(key)
                .with_style(|s| s.flex(1.0)),
        )
        .build()
        .with_style(|s| s.flex(1.0))
    };

    rows.push(
        hstack([
            label("Scale").caption().secondary().build().no_shrink(),
            make_scale_btn("0.75×", "chem-scale-075-btn", 0.75),
            make_scale_btn("1.25×", "chem-scale-125-btn", 1.25),
            make_scale_btn("1.5×", "chem-scale-150-btn", 1.5),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    let card = vstack(rows)
        .gap(Space::Xs)
        .align(AlignItems::Stretch)
        .build()
        .fill_width()
        .with_style(move |s| {
            s.background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .padding_edges(Space::Sm, Space::Sm, Space::Sm, Space::Sm)
        })
        .key("wave3-chemistry-links-card");

    vec![card]
}

fn build_chemistry_preset_stub(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    is_busy: bool,
) -> Vec<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let is_open = ui.sec_chemistry_open.get();
    let mut rows: Vec<View> = vec![
        Tooltip::new(
            "Coat surface zones (H/F/Cl/Bare), apply heteroatomic doping, weld crystals smoothly, or link & scale clearances.",
        )
        .trigger(
            button("SURFACE CHEMISTRY, WELD & SCALE")
                .variant(ButtonVariant::Ghost)
                .icon(if is_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([ui], move || {
                    ui.sec_chemistry_open
                        .set(!ui.sec_chemistry_open.get_untracked());
                }))
                .build()
                .key("chem-accordion-btn")
                .with_style(|s| s.justify(JustifyContent::Start))
                .fill_width(),
        )
        .build()
        .fill_width(),
    ];
    if is_open {
        rows.push(
            label(
                "Fork this assembly as an editable recipe to coat surface zones with H/F/Cl, apply Si/Ge/O/S/N doping, weld crystals, or link & scale clearances.",
            )
            .caption()
            .secondary()
            .wrap()
            .build(),
        );
        rows.push(
            button("Fork as Recipe")
                .variant(ButtonVariant::Secondary)
                .icon(icons::FILE_CODE)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let res = state.borrow_mut().fork_preset_as_editable_recipe();
                    match res {
                        Ok((name, toml)) => {
                            ui.preset_select.selected_signal().set(None);
                            ui.sync_recipe_editor_text(&toml);
                            {
                                let mut st = state.borrow_mut();
                                if st.selected_part.is_none() {
                                    st.selected_part = st.assembly.parts.first().map(|p| p.id);
                                }
                                if let Some(ref rec) = st.active_recipe {
                                    ui.sync_recipe_param_inputs(rec);
                                }
                                ui.sync_selected_part_inputs(&st);
                            }
                            ui.sec_chemistry_open.set(true);
                            ui.sync_chemistry_preview(&state);
                            let _ = ui.toasts.success(format!(
                                "Forked '{name}' for surface chemistry, welding & scaling."
                            ));
                        }
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    }
                    ui.bump_scene();
                }))
                .build()
                .key("chem-fork-recipe-btn")
                .fill_width(),
        );
    }
    let card = vstack(rows)
        .gap(Space::Xs)
        .align(AlignItems::Stretch)
        .build()
        .fill_width()
        .with_style(move |s| {
            s.background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .padding_edges(Space::Sm, Space::Sm, Space::Sm, Space::Sm)
        })
        .key("wave3-chemistry-links-card");
    vec![card]
}

fn build_chemistry_select_part_stub(ui: &WorkbenchUi) -> Vec<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let is_open = ui.sec_chemistry_open.get();
    let mut rows: Vec<View> = vec![
        Tooltip::new(
            "Select a part in the Assembly list or 3D viewport to coat surface zones, weld crystals, or link & scale clearances.",
        )
        .trigger(
            button("SURFACE CHEMISTRY, WELD & SCALE")
                .variant(ButtonVariant::Ghost)
                .icon(if is_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([ui], move || {
                    ui.sec_chemistry_open
                        .set(!ui.sec_chemistry_open.get_untracked());
                }))
                .build()
                .key("chem-accordion-btn")
                .with_style(|s| s.justify(JustifyContent::Start))
                .fill_width(),
        )
        .build()
        .fill_width(),
    ];
    if is_open {
        rows.push(
            label(
                "Select a part in the Assembly list or 3D viewport to edit surface passivation zones, doping, welding, and clearance links.",
            )
            .caption()
            .secondary()
            .wrap()
            .build(),
        );
    }
    let card = vstack(rows)
        .gap(Space::Xs)
        .align(AlignItems::Stretch)
        .build()
        .fill_width()
        .with_style(move |s| {
            s.background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .padding_edges(Space::Sm, Space::Sm, Space::Sm, Space::Sm)
        })
        .key("wave3-chemistry-links-card");
    vec![card]
}

//! Phase 3 Bi-Directional Visual Part Builder & Click-to-Mate Inspector Sections.
//!
//! Mutates the active [`AssemblyRecipe`] (`.eutactic.toml`) as the single deterministic source of
//! truth while keeping the Live Recipe Editor buffer synchronized on every visual CAD edit.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    RecipeMotif, RecipePassivantKind, VisualBooleanOp, VisualMateKind, VisualPartTemplate,
};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{ButtonVariant, button, select_with_state};

use crate::icons;
use crate::platform_io;
use crate::recipe_editor::RecipeCompileStatus;
use crate::state::{WorkbenchState, WorkbenchUi};

const PART_TEMPLATE_OPTIONS: &[&str] = &[
    "Diamond Cylinder",
    "Diamond Housing Tube",
    "Diamond Structural Block",
    "Tapered Diamond Cone",
    "Carbon Nanotube (10,10)",
    "Diamondoid Gear Blank",
];

const BOOLEAN_OPTIONS: &[&str] = &[
    "Concentric Bore (4.5 Å)",
    "(111) Facet Plane Cut",
    "6× Polar Bolt Holes",
    "Add Collar Flange",
];

const MOTIF_OPTIONS: &[&str] = &[
    "Cubic Diamond",
    "Silicon",
    "3C Silicon Carbide",
    "Lonsdaleite",
];

const PART_PASSIVANT_OPTIONS: &[&str] = &[
    "Hydrogen (H)",
    "Fluorine (F)",
    "Chlorine (Cl)",
    "Bare active site",
];

const MATE_KIND_OPTIONS: &[&str] = &[
    "Revolute Bearing",
    "Prismatic Slide",
    "Helical Screw",
    "Gear Mesh (-1:1)",
];

/// Builds the **Visual Part Authoring** and **Click-to-Mate** Inspector sections.
pub fn build_visual_cad_and_mate_sections(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let (
        has_recipe,
        is_busy,
        parts,
        selected_part_id,
        selected_part_frozen,
        selected_part_is_crystal,
    ) = {
        let st = state.borrow();
        let sel_pid = st
            .selected_part
            .or_else(|| st.assembly.parts.first().map(|p| p.id))
            .unwrap_or(0);
        let sel_frozen = st
            .assembly
            .parts
            .iter()
            .find(|p| p.id == sel_pid)
            .is_some_and(|p| p.frozen);
        let is_crys = st
            .active_recipe
            .as_ref()
            .and_then(|r| r.parts.get(usize::from(sel_pid)))
            .is_none_or(|p| matches!(p.geometry, eutactic_cad::RecipeGeometry::Crystal { .. }));
        let part_list: Vec<(u16, String)> = st
            .assembly
            .parts
            .iter()
            .map(|p| (p.id, p.name.clone()))
            .collect();
        (
            st.active_recipe.is_some(),
            st.worker.is_busy(),
            part_list,
            sel_pid,
            sel_frozen,
            is_crys,
        )
    };

    let selected_part_name = parts
        .iter()
        .find(|(id, _)| *id == selected_part_id)
        .map_or_else(|| "Selected Part".to_string(), |(_, n)| n.clone());

    let mut sections: Vec<View> = Vec::new();
    sections.push(divider().build());

    // Header + Fork Preset as Editable Recipe shortcut when viewing a built-in preset.
    let mut hdr_items = vec![
        label("PART AUTHORING").caption().secondary().build(),
        spacer().build(),
    ];
    if !has_recipe {
        hdr_items.push(
            Tooltip::new("Convert this built-in preset into an editable TOML recipe")
                .trigger(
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
                                    if let Some(ref rec) = state.borrow().active_recipe {
                                        ui.sync_recipe_param_inputs(rec);
                                    }
                                    ui.recipe_editor_status.set(RecipeCompileStatus::Success(
                                        format!("Forked {name}"),
                                    ));
                                    let _ = ui
                                        .toasts
                                        .success(format!("Forked '{name}' as an editable recipe."));
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("cad-fork-preset-btn"),
                )
                .build(),
        );
    }
    sections.push(
        hstack(hdr_items)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );

    // Row 1: Add visual primitive part OR Import external part into recipe.
    let add_part_row = hstack([
        select_with_state(PART_TEMPLATE_OPTIONS, &ui.cad_part_template_select)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        button("Add")
            .variant(ButtonVariant::Primary)
            .disabled(is_busy)
            .on_click(clone!([state, ui], move || {
                let idx = ui
                    .cad_part_template_select
                    .selected_signal()
                    .get_untracked()
                    .unwrap_or(0);
                let tmpl = VisualPartTemplate::from_index(idx);
                let res = state.borrow_mut().visual_add_part(tmpl);
                match res {
                    Ok((desc, toml)) => {
                        ui.preset_select.selected_signal().set(None);
                        ui.sync_recipe_editor_text(&toml);
                        if let Some(ref rec) = state.borrow().active_recipe {
                            ui.sync_recipe_param_inputs(rec);
                        }
                        let _ = ui.toasts.success(desc);
                    }
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
                ui.bump_scene();
            }))
            .build()
            .key("cad-add-part-btn")
            .no_shrink(),
        Tooltip::new("Import an external structure file as a new part in this recipe")
            .trigger(
                button("Import…")
                    .variant(ButtonVariant::Ghost)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        match platform_io::open_structure_file() {
                            Ok(Some((name, _text))) => {
                                let res = state.borrow_mut().visual_import_part(name.clone(), name);
                                match res {
                                    Ok((desc, toml)) => {
                                        ui.preset_select.selected_signal().set(None);
                                        ui.sync_recipe_editor_text(&toml);
                                        let _ = ui.toasts.success(desc);
                                    }
                                    Err(err) => {
                                        let _ = ui.toasts.error(err);
                                    }
                                }
                                ui.bump_scene();
                            }
                            Ok(None) => {}
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        }
                    }))
                    .build()
                    .no_shrink(),
            )
            .build(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .key("cad-add-part-row")
    .fill_width();
    sections.push(add_part_row);

    // Row 2: Selected part Boolean CSG cut/union.
    let part_idx = usize::from(selected_part_id);
    if selected_part_is_crystal {
        let bool_row = hstack([
            select_with_state(BOOLEAN_OPTIONS, &ui.cad_boolean_select)
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            button("Cut / Union")
                .variant(ButtonVariant::Secondary)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let idx = ui
                        .cad_boolean_select
                        .selected_signal()
                        .get_untracked()
                        .unwrap_or(0);
                    let op = match idx {
                        1 => VisualBooleanOp::MillerPlaneCut {
                            miller: [1, 1, 1],
                            offset_d: 4.0,
                        },
                        2 => VisualBooleanOp::PolarHoleArray {
                            count: 6,
                            orbit_r: 13.5,
                            hole_r: 2.2,
                        },
                        3 => VisualBooleanOp::UnionFlange {
                            outer_r: 23.0,
                            half_h: 4.5,
                        },
                        _ => VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
                    };
                    let res = state.borrow_mut().visual_apply_boolean(part_idx, op);
                    match res {
                        Ok((desc, toml)) => {
                            ui.preset_select.selected_signal().set(None);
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
                .key("cad-boolean-apply-btn")
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();
        sections.push(bool_row);
    }

    // Row 3: Selected part Material & Passivation + Freeze / Delete.
    let mat_row = hstack([
        select_with_state(MOTIF_OPTIONS, &ui.cad_motif_select)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        select_with_state(PART_PASSIVANT_OPTIONS, &ui.cad_part_passivant_select)
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        button("Apply")
            .variant(ButtonVariant::Ghost)
            .disabled(is_busy)
            .on_click(clone!([state, ui], move || {
                let m_idx = ui
                    .cad_motif_select
                    .selected_signal()
                    .get_untracked()
                    .unwrap_or(0);
                let p_idx = ui
                    .cad_part_passivant_select
                    .selected_signal()
                    .get_untracked()
                    .unwrap_or(0);
                let motif = match m_idx {
                    1 => RecipeMotif::Silicon { a: None },
                    2 => RecipeMotif::Sic3c { a: None },
                    3 => RecipeMotif::Lonsdaleite,
                    _ => RecipeMotif::CubicDiamond { a: None },
                };
                let pass = match p_idx {
                    1 => RecipePassivantKind::Fluorine,
                    2 => RecipePassivantKind::Chlorine,
                    3 => RecipePassivantKind::Bare,
                    _ => RecipePassivantKind::Hydrogen,
                };
                let res = state.borrow_mut().visual_update_part_material(
                    part_idx,
                    Some(motif),
                    Some(pass),
                    None,
                );
                match res {
                    Ok((desc, toml)) => {
                        ui.preset_select.selected_signal().set(None);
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
            .no_shrink(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();
    sections.push(mat_row);

    let part_ops_row = hstack([
        button(if selected_part_frozen {
            "Unfreeze Part"
        } else {
            "Freeze Anchor"
        })
        .variant(ButtonVariant::Ghost)
        .icon(icons::PIN)
        .disabled(is_busy)
        .on_click(clone!([state, ui], move || {
            let res = state.borrow_mut().visual_update_part_material(
                part_idx,
                None,
                None,
                Some(!selected_part_frozen),
            );
            match res {
                Ok((desc, toml)) => {
                    ui.preset_select.selected_signal().set(None);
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
        .with_style(|s| s.flex_grow(1.0)),
        button("Delete Part")
            .variant(ButtonVariant::Ghost)
            .icon(icons::TRASH)
            .disabled(is_busy || parts.len() <= 1)
            .on_click(clone!([state, ui], move || {
                let res = state.borrow_mut().visual_delete_part(part_idx);
                match res {
                    Ok((desc, toml)) => {
                        ui.preset_select.selected_signal().set(None);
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
            .with_style(|s| s.flex_grow(1.0)),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();
    sections.push(part_ops_row);

    // Click-to-Mate & Coaxial 0.34 nm Auto-Align Card
    sections.push(divider().build());
    sections.push(label("CLICK-TO-MATE").caption().secondary().build());

    let mut ref_labels: Vec<String> = vec!["Ground (Fixed Frame)".to_string()];
    let mut ref_ids: Vec<Option<u16>> = vec![None];
    for (pid, name) in &parts {
        if *pid != selected_part_id {
            ref_labels.push(name.clone());
            ref_ids.push(Some(*pid));
        }
    }
    let ref_label_slices: Vec<&str> = ref_labels.iter().map(String::as_str).collect();
    let cur_ref_sel = ui
        .mate_ref_part_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0);
    if cur_ref_sel >= ref_label_slices.len() {
        ui.mate_ref_part_select.selected_signal().set(Some(0));
    }

    let mate_card = vstack([
        label(format!("Moving: {selected_part_name}"))
            .caption()
            .secondary()
            .build(),
        hstack([
            label("Ref").caption().secondary().build().no_shrink(),
            select_with_state(&ref_label_slices, &ui.mate_ref_part_select)
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack([
            label("Joint").caption().secondary().build().no_shrink(),
            select_with_state(MATE_KIND_OPTIONS, &ui.mate_kind_select)
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack([
            Tooltip::new("Snap moving part coaxially (or mesh pitch circles at 0.34 nm vdW gap)")
                .trigger(
                    button("Auto-Align (0.34 nm)")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CROSSHAIR)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, ref_ids], move || {
                            let ref_idx = ui
                                .mate_ref_part_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let ref_pid = ref_ids.get(ref_idx).copied().flatten();
                            let kind_idx = ui
                                .mate_kind_select
                                .selected_signal()
                                .get_untracked()
                                .unwrap_or(0);
                            let kind = VisualMateKind::from_index(kind_idx);
                            let res = state.borrow_mut().visual_coaxial_auto_align(
                                selected_part_id,
                                ref_pid,
                                kind,
                            );
                            match res {
                                Ok((desc, toml_opt)) => {
                                    if let Some(toml) = toml_opt {
                                        ui.sync_recipe_editor_text(&toml);
                                    }
                                    let _ = ui.toasts.success(desc);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("cad-auto-align-mate-btn"),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0)),
            button("Add Mate")
                .variant(ButtonVariant::Primary)
                .icon(icons::AXIS)
                .disabled(is_busy)
                .on_click(clone!([state, ui, ref_ids], move || {
                    let ref_idx = ui
                        .mate_ref_part_select
                        .selected_signal()
                        .get_untracked()
                        .unwrap_or(0);
                    let ref_pid = ref_ids.get(ref_idx).copied().flatten();
                    let kind_idx = ui
                        .mate_kind_select
                        .selected_signal()
                        .get_untracked()
                        .unwrap_or(0);
                    let kind = VisualMateKind::from_index(kind_idx);
                    let res = state
                        .borrow_mut()
                        .visual_add_mate(selected_part_id, ref_pid, kind);
                    match res {
                        Ok((desc, toml)) => {
                            ui.preset_select.selected_signal().set(None);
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
                .key("cad-add-mate-btn")
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Stretch)
    .build()
    .key("cad-click-to-mate-card")
    .fill_width();

    sections.push(mate_card);
    sections
}

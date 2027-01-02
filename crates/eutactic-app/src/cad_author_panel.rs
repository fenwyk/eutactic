//! Bi-Directional Visual Part Builder, Parameterized Booleans, and Editable Click-to-Mate Sections.
//!
//! Mutates the active [`eutactic_cad::AssemblyRecipe`] (`.eutactic.toml`) as the single deterministic source of
//! truth while keeping the Live Recipe Editor buffer synchronized on every visual CAD edit.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    RecipeMate, RecipePassivantKind, VisualBooleanOp, VisualMateKind, VisualMateOptions,
    VisualPartTemplate,
};
use lumina::{AlignItems, JustifyContent, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{ButtonVariant, button, icon_button, number_input, select_with_state};

use crate::chemistry_panel::build_chemistry_weld_and_links_section;
use crate::icons;
use crate::part_properties_panel::build_selected_part_properties_section;
use crate::platform_io;
use crate::recipe_editor::RecipeCompileStatus;
use crate::state::{WorkbenchState, WorkbenchUi};

const PART_TEMPLATE_OPTIONS: &[&str] = &[
    "Diamond Cylinder",
    "Diamond Housing Tube",
    "Diamond Structural Block",
    "Tapered Diamond Cone",
    "Carbon Nanotube (10,10)",
    "Diamondoid Spur Gear",
    "Auto-Fit CNT Sleeve (0.34 nm)",
    "Compliant Flexure Blade",
    "Linear Guide Rail",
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
    "Gear Mesh",
];

fn axis_from_index(idx: usize) -> [f64; 3] {
    match idx {
        1 => [1.0, 0.0, 0.0],
        2 => [0.0, 1.0, 0.0],
        _ => [0.0, 0.0, 1.0],
    }
}

/// Builds the **Visual Part Authoring**, **Selected Part Properties**, and **Click-to-Mate**
/// Inspector sections.
pub fn build_visual_cad_and_mate_sections(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let (
        has_recipe,
        is_busy,
        parts,
        selected_part_opt,
        selected_part_id,
        selected_part_frozen,
        selected_part_is_crystal,
        recipe_mates,
    ) = {
        let st = state.borrow();
        let sel_opt = st.selected_part;
        let sel_pid = sel_opt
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
        let mates_list: Vec<String> = if let Some(ref rec) = st.active_recipe {
            rec.mates
                .iter()
                .map(|m| match m {
                    RecipeMate::Fixed { name, .. } => format!("Fixed · {name}"),
                    RecipeMate::Revolute {
                        name, coupled_to, ..
                    } => {
                        if coupled_to.is_some() {
                            format!("Gear Mesh · {name}")
                        } else {
                            format!("Revolute · {name}")
                        }
                    }
                    RecipeMate::Prismatic { name, .. } => format!("Prismatic · {name}"),
                    RecipeMate::Helical { name, .. } => format!("Helical · {name}"),
                })
                .collect()
        } else {
            st.assembly
                .mates
                .iter()
                .enumerate()
                .map(|(idx, m)| match m {
                    eutactic_core::KinematicMate::Fixed { name, .. } => format!("Fixed · {name}"),
                    eutactic_core::KinematicMate::Revolute { name, .. } => {
                        let is_coupled = st
                            .assembly
                            .mate_couplings
                            .iter()
                            .any(|c| c.follower_mate_idx == idx);
                        if is_coupled {
                            format!("Gear Mesh · {name}")
                        } else {
                            format!("Revolute · {name}")
                        }
                    }
                    eutactic_core::KinematicMate::Prismatic { name, .. } => {
                        format!("Prismatic · {name}")
                    }
                    eutactic_core::KinematicMate::Helical { name, .. } => {
                        format!("Helical · {name}")
                    }
                })
                .collect()
        };
        (
            st.active_recipe.is_some(),
            st.worker.is_busy(),
            part_list,
            sel_opt,
            sel_pid,
            sel_frozen,
            is_crys,
            mates_list,
        )
    };

    let selected_part_name = parts
        .iter()
        .find(|(id, _)| *id == selected_part_id)
        .map_or_else(|| "Selected Part".to_string(), |(_, n)| n.clone());

    let mut sections: Vec<View> = Vec::new();
    sections.push(divider().build());

    // Header + New Machine Wizard + Fork Preset as Editable Recipe shortcuts.
    let mut action_btns = vec![
        Tooltip::new("Create a new nanomechanical machine from a parametric starter template")
            .trigger(
                button("New…")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::PLUS)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.open_new_machine_dialog(&state);
                    }))
                    .build()
                    .key("cad-new-machine-btn"),
            )
            .build(),
    ];
    if !has_recipe {
        action_btns.push(
            Tooltip::new("Convert the current assembly into an editable recipe")
                .trigger(
                    button("Fork Recipe")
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
                                    ui.sync_selected_part_inputs(&state.borrow());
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
        vstack([
            label("PART AUTHORING").caption().secondary().build(),
            hstack(action_btns)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );

    // Row 1: Add parametric primitive part OR Import external structure with full resolvable path.
    let add_part_row = hstack([
        select_with_state(PART_TEMPLATE_OPTIONS, &ui.cad_part_template_select)
            .label("Parametric part template")
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        Tooltip::new(
            "Insert the selected diamondoid or carbon-nanotube primitive into this recipe with automatic non-clashing clearance.",
        )
        .trigger(
            button("Add")
                .variant(ButtonVariant::Secondary)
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
                            if !toml.is_empty() {
                                ui.preset_select.selected_signal().set(None);
                                ui.sync_recipe_editor_text(&toml);
                                if let Some(ref rec) = state.borrow().active_recipe {
                                    ui.sync_recipe_param_inputs(rec);
                                }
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
                .key("cad-add-part-btn"),
        )
        .build()
        .no_shrink(),
        Tooltip::new("Import an external structure file as a new part in this recipe")
            .trigger(
                button("Import…")
                    .variant(ButtonVariant::Ghost)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::open_structure_file_with_path(move |result| match result {
                            Ok((name, full_path, text)) => {
                                #[cfg(target_arch = "wasm32")]
                                let inline_content = Some(text);
                                #[cfg(not(target_arch = "wasm32"))]
                                let inline_content = {
                                    let _ = text;
                                    None
                                };
                                let res = state.borrow_mut().visual_import_part(
                                    full_path,
                                    name,
                                    inline_content,
                                );
                                match res {
                                    Ok((desc, toml)) => {
                                        if !toml.is_empty() {
                                            ui.preset_select.selected_signal().set(None);
                                            ui.sync_recipe_editor_text(&toml);
                                        }
                                        ui.sync_selected_part_inputs(&state.borrow());
                                        let _ = ui.toasts.success(desc);
                                    }
                                    Err(err) => {
                                        let _ = ui.toasts.error(err);
                                    }
                                }
                                ui.bump_scene();
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        });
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

    // Selected-Part Parametric Geometry, Transform, Crystal Orientation & CSG Feature Stack.
    sections.extend(build_selected_part_properties_section(state, ui));

    // Row 2 & 3: Part-specific Boolean CSG, Material/Passivation, and Freeze/Delete controls
    // are shown only when a part is actively selected so edits never silently target Part 0.
    let part_idx = usize::from(selected_part_id);
    if selected_part_opt.is_some() && selected_part_is_crystal {
        let unit = ui.length_unit.get();
        let u_lbl = unit.suffix();
        let bool_idx = ui.cad_boolean_select.selected_signal().get().unwrap_or(0);
        let (b_min, b_max, b_step) = match bool_idx {
            1 => (
                unit.from_angstrom_f32(-20.0),
                unit.from_angstrom_f32(20.0),
                unit.from_angstrom_f32(0.5).max(0.05),
            ),
            2 => (2.0_f32, 16.0_f32, 1.0_f32),
            3 => (
                unit.from_angstrom_f32(8.0),
                unit.from_angstrom_f32(50.0),
                unit.from_angstrom_f32(0.5).max(0.05),
            ),
            _ => (
                unit.from_angstrom_f32(2.5),
                unit.from_angstrom_f32(40.0),
                unit.from_angstrom_f32(0.5).max(0.05),
            ),
        };
        let bool_opt_0 = format!("Concentric Bore (R {u_lbl})");
        let bool_opt_1 = format!("(111) Facet Cut (d {u_lbl})");
        let bool_opt_3 = format!("Collar Flange (Outer R {u_lbl})");
        let bool_row = hstack([
            select_with_state(
                &[
                    bool_opt_0.as_str(),
                    bool_opt_1.as_str(),
                    "Polar Bolt Holes (N×)",
                    bool_opt_3.as_str(),
                ],
                &ui.cad_boolean_select,
            )
                .label("Boolean operation")
                .on_change(clone!([ui], move |idx, _| {
                    let u = ui.length_unit.get_untracked();
                    let default_val = match idx {
                        1 => u.from_angstrom_f32(4.0),
                        2 => 6.0,
                        3 => u.from_angstrom_f32(23.0),
                        _ => u.from_angstrom_f32(4.5),
                    };
                    ui.cad_bool_param.sync(default_val);
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            number_input(&ui.cad_bool_param)
                .key("cad-boolean-param-input")
                .label("Boolean operation parameter")
                .range(b_min, b_max)
                .step(b_step)
                .build()
                .with_style(|s| s.width(crate::theme::scaled_px(72.0)).flex_shrink(0.0)),
            Tooltip::new(
                "Apply a solid boolean operation (bore hole, crystal facet cut, bolt-hole ring, or collar flange) to this crystal part.",
            )
            .trigger(
                button("Apply")
                    .variant(ButtonVariant::Secondary)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let idx = ui
                            .cad_boolean_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0);
                        let raw = ui.cad_bool_param.get_untracked();
                        let u = ui.length_unit.get_untracked();
                        let val_a = u.to_angstrom_f64(raw);
                        let op = match idx {
                            1 => VisualBooleanOp::MillerPlaneCut {
                                miller: [1, 1, 1],
                                offset_d: val_a,
                            },
                            2 => VisualBooleanOp::PolarHoleArray {
                                count: f64::from(raw).round().clamp(2.0, 16.0) as u32,
                                orbit_r: 13.5,
                                hole_r: 2.2,
                            },
                            3 => VisualBooleanOp::UnionFlange {
                                outer_r: val_a.clamp(8.0, 50.0),
                                half_h: 4.5,
                            },
                            _ => VisualBooleanOp::ConcentricBore {
                                radius_a: val_a.clamp(2.5, 40.0),
                            },
                        };
                        let res = state.borrow_mut().visual_apply_boolean(part_idx, op);
                        match res {
                            Ok((desc, toml)) => {
                                if !toml.is_empty() {
                                    ui.preset_select.selected_signal().set(None);
                                    ui.sync_recipe_editor_text(&toml);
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
                    .key("cad-boolean-apply-btn"),
            )
            .build()
            .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();
        sections.push(bool_row);
    }

    if selected_part_opt.is_some() {
        // Row 3: Selected part Material & Passivation + Custom / CIF Unit-Cell Editor.
        let motif_labels_owned =
            crate::unit_cell_dialog::crystal_motif_labels(&state.borrow().custom_motifs);
        let motif_label_refs: Vec<&str> = motif_labels_owned.iter().map(String::as_str).collect();
        let mat_row = hstack([
        select_with_state(&motif_label_refs, &ui.cad_motif_select)
            .label("Part crystal motif")
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        select_with_state(PART_PASSIVANT_OPTIONS, &ui.cad_part_passivant_select)
            .label("Part surface passivant")
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        Tooltip::new(
            "Update bulk crystal material and default surface passivation (caps cut surface bonds with H, F, or Cl so separate parts slide smoothly instead of cold-welding).",
        )
        .trigger(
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
                    let motif = {
                        let st = state.borrow();
                        crate::unit_cell_dialog::crystal_recipe_motif_at(m_idx, &st.custom_motifs)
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
                            if !toml.is_empty() {
                                ui.preset_select.selected_signal().set(None);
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
                .build(),
        )
        .build()
        .no_shrink(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();
        sections.push(mat_row);
        sections.push(
            Tooltip::new(
                "Import a symmetry-expanded .cif crystal or author an arbitrary (a, b, c, α, β, γ) unit cell for Part Authoring and Box Fill",
            )
            .trigger(
                button("Custom Crystal / Import CIF…")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::PLUS)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.open_unit_cell_dialog(&state);
                    }))
                    .build()
                    .key("cad-custom-motif-btn")
                    .fill_width(),
            )
            .build()
            .fill_width(),
        );

        let part_ops_row = hstack([
        Tooltip::new(
            "Pin all atoms in this part fixed in space as a stationary frame/stator during relaxation, 300 K MD, and LAMMPS/SAMSON exports.",
        )
        .trigger(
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
                        if !toml.is_empty() {
                            ui.preset_select.selected_signal().set(None);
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
            .build(),
        )
        .build()
        .with_style(|s| s.flex(1.0).min_width(0.0)),
        button("Delete Part")
            .variant(ButtonVariant::Ghost)
            .icon(icons::TRASH)
            .disabled(is_busy || parts.len() <= 1)
            .on_click(clone!([state, ui], move || {
                let res = state.borrow_mut().visual_delete_part(part_idx);
                match res {
                    Ok((desc, toml)) => {
                        if !toml.is_empty() {
                            ui.preset_select.selected_signal().set(None);
                            ui.sync_recipe_editor_text(&toml);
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
            .with_style(|s| s.flex(1.0).min_width(0.0)),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();
        sections.push(part_ops_row);
    }

    // Click-to-Mate, Custom Axis/Ratio/Clearance & Active Mates Management (collapsible accordion)
    sections.push(divider().build());
    let mate_open = ui.sec_mate_open.get();
    let mate_title = if recipe_mates.is_empty() {
        "CLICK-TO-MATE".to_string()
    } else if recipe_mates.len() == 1 {
        "CLICK-TO-MATE · 1 mate".to_string()
    } else {
        format!("CLICK-TO-MATE · {} mates", recipe_mates.len())
    };
    sections.push(
        Tooltip::new(
            "Define mechanical joints (bearing rotation, linear slide, helical screw, or coupled gear mesh) to scrub motion, check swept clearances, and emit LAMMPS drives.",
        )
        .trigger(
            button(mate_title)
                .variant(ButtonVariant::Ghost)
                .icon(if mate_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([ui], move || {
                    ui.sec_mate_open.set(!ui.sec_mate_open.get_untracked());
                }))
                .build()
                .key("cad-mate-accordion-btn")
                .with_style(|s| s.justify(JustifyContent::Start))
                .fill_width(),
        )
        .build()
        .fill_width(),
    );

    if mate_open {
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

        let unit = ui.length_unit.get();
        let u_lbl = unit.suffix();
        let mate_kind_idx = ui.mate_kind_select.selected_signal().get().unwrap_or(0);
        let (param_lbl, p_min, p_max, p_step) = match mate_kind_idx {
            1 => (
                format!("Stroke ±{u_lbl}"),
                unit.from_angstrom_f32(1.0),
                unit.from_angstrom_f32(60.0),
                unit.from_angstrom_f32(1.0).max(0.05),
            ),
            2 => (
                format!("Pitch {u_lbl}"),
                unit.from_angstrom_f32(1.0),
                unit.from_angstrom_f32(24.0),
                unit.from_angstrom_f32(0.5).max(0.05),
            ),
            3 => ("Ratio".to_string(), -12.0, 12.0, 0.25),
            _ => (
                format!("Gap {u_lbl}"),
                unit.from_angstrom_f32(2.0),
                unit.from_angstrom_f32(12.0),
                unit.from_angstrom_f32(0.1).max(0.01),
            ),
        };

        let read_mate_options = clone!([ui], move || -> VisualMateOptions {
            let u = ui.length_unit.get_untracked();
            let axis_idx = ui
                .mate_axis_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0);
            let kind_idx = ui
                .mate_kind_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0);
            let clr = u.to_angstrom_f64(ui.mate_clearance_input.get_untracked());
            let raw_p = ui.mate_param_input.get_untracked();
            let mut opts = VisualMateOptions {
                axis_dir: axis_from_index(axis_idx),
                clearance_a: clr,
                ..VisualMateOptions::default()
            };
            match kind_idx {
                1 => opts.stroke_limit_a = u.to_angstrom_f64(raw_p),
                2 => opts.screw_pitch_a = u.to_angstrom_f64(raw_p),
                3 => opts.gear_ratio = f64::from(raw_p),
                _ => opts.clearance_a = clr,
            }
            opts
        });

        let mut mate_rows = if selected_part_opt.is_none() && parts.len() > 1 {
            vec![
                label("Select a moving part in the Assembly list or 3D viewport to create a kinematic mate.")
                    .caption()
                    .tertiary()
                    .wrap()
                    .build(),
            ]
        } else {
            vec![
        label(format!("Moving: {selected_part_name}"))
            .caption()
            .secondary()
            .build(),
        hstack([
            label("Ref").caption().secondary().build().no_shrink(),
            select_with_state(&ref_label_slices, &ui.mate_ref_part_select)
                .label("Mate reference part")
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
                .label("Mate joint type")
                .on_change(clone!([ui], move |idx, _| {
                    let u = ui.length_unit.get_untracked();
                    let default_param = match idx {
                        1 => u.from_angstrom_f32(8.0),
                        2 => u.from_angstrom_f32(4.0),
                        3 => -1.0,
                        _ => u.from_angstrom_f32(3.4),
                    };
                    ui.mate_param_input.sync(default_param);
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack([
            label("Axis").caption().secondary().build().no_shrink(),
            lumina_ui::widgets::segmented_control_controlled(
                &["+Z", "+X", "+Y"],
                Some(
                    ui.mate_axis_select
                        .selected_signal()
                        .get()
                        .unwrap_or(0)
                        .min(2),
                ),
                clone!([ui], move |idx| {
                    ui.mate_axis_select.selected_signal().set(Some(idx));
                }),
            )
            .key("mate-axis-select")
            .label("Mate axis")
            .build()
            .no_shrink(),
            label(param_lbl)
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            if mate_kind_idx == 0 {
                number_input(&ui.mate_clearance_input)
                    .key("mate-clearance-input")
                    .label("Mate clearance")
                    .range(
                        unit.from_angstrom_f32(2.0),
                        unit.from_angstrom_f32(12.0),
                    )
                    .step(unit.from_angstrom_f32(0.1).max(0.01))
                    .build()
                    .with_style(|s| s.width(crate::theme::scaled_px(72.0)).flex_shrink(0.0))
            } else {
                number_input(&ui.mate_param_input)
                    .key("mate-param-input")
                    .label("Mate parameter")
                    .range(p_min, p_max)
                    .step(p_step)
                    .build()
                    .with_style(|s| s.width(crate::theme::scaled_px(72.0)).flex_shrink(0.0))
            },
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack([
            Tooltip::new("Snap moving part coaxially (or mesh pitch circles at target vdW gap)")
                .trigger(
                    button("Auto-Align")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CROSSHAIR)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, ref_ids, read_mate_options], move || {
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
                            let opts = read_mate_options();
                            let res = state.borrow_mut().visual_coaxial_auto_align_with_options(
                                selected_part_id,
                                ref_pid,
                                kind,
                                opts,
                            );
                            match res {
                                Ok((desc, toml_opt)) => {
                                    if let Some(toml) = toml_opt {
                                        ui.sync_recipe_editor_text(&toml);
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
                        .key("cad-auto-align-mate-btn"),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0)),
            Tooltip::new(
                "Attach this kinematic joint to the recipe, unlocking the motion scrubber, 3D axis gizmo, Simulate mode, and LAMMPS drive export.",
            )
            .trigger(
                button("Add Mate")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::AXIS)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, ref_ids, read_mate_options], move || {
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
                        let opts = read_mate_options();
                        let res = state.borrow_mut().visual_add_mate_with_options(
                            selected_part_id,
                            ref_pid,
                            kind,
                            opts,
                        );
                        match res {
                            Ok((desc, toml)) => {
                                if !toml.is_empty() {
                                    ui.preset_select.selected_signal().set(None);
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
                    .key("cad-add-mate-btn"),
            )
            .build()
            .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    ]
        };

        if !recipe_mates.is_empty() {
            mate_rows.push(label("AUTHORED MATES").caption().tertiary().build());
            for (midx, mlabel) in recipe_mates.iter().enumerate() {
                mate_rows.push(
                    hstack([
                        label(mlabel.clone())
                            .caption()
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        Tooltip::new("Remove this kinematic mate from the recipe")
                            .trigger(
                                icon_button(icons::CLOSE, format!("Remove {mlabel}"))
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        let res = state.borrow_mut().visual_remove_mate(midx);
                                        match res {
                                            Ok((desc, toml)) => {
                                                if !toml.is_empty() {
                                                    ui.sync_recipe_editor_text(&toml);
                                                }
                                                let _ = ui.toasts.info(desc);
                                            }
                                            Err(err) => {
                                                let _ = ui.toasts.error(err);
                                            }
                                        }
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key(format!("cad-mate-remove-{midx}")),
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

        let mate_card = vstack(mate_rows)
            .gap(Space::Xs)
            .align(AlignItems::Stretch)
            .build()
            .key("cad-click-to-mate-card")
            .fill_width();

        sections.push(mate_card);
    }
    sections.extend(build_chemistry_weld_and_links_section(state, ui));
    sections
}

//! Selected-Part Parametric Geometry, Transform, Crystal Orientation, and CSG Feature Stack panel.
//!
//! Renders contextual dimension editors, numeric `X/Y/Z` & `Rx/Ry/Rz` transforms, Miller axis
//! orientation, polar array repeats, and removable CSG boolean history for the selected recipe part.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{EditablePartGeometry, VisualPartTemplate, recipe_inspect_part};
use lumina::{AlignItems, JustifyContent, Radius, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{ButtonVariant, NumberInputState, button, icon_button, number_input};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Builds the Selected-Part Geometry, Transform, Orientation, and Boolean Feature History Inspector card.
pub fn build_selected_part_properties_section(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let (selected_part, snapshot_opt, is_busy, has_recipe, unit) = {
        let st = state.borrow();
        let sel_pid = st.selected_part;
        let snap = sel_pid.and_then(|pid| {
            st.active_recipe
                .as_ref()
                .and_then(|rec| recipe_inspect_part(rec, usize::from(pid)))
        });
        (
            sel_pid,
            snap,
            st.worker.is_busy(),
            st.active_recipe.is_some(),
            st.length_unit,
        )
    };

    if selected_part.is_none() {
        return vec![
            label("Select a part in the Assembly list or viewport to edit its geometry, transform, and anchor.")
                .caption()
                .tertiary()
                .build()
                .key("inspector-no-part-selected"),
        ];
    }

    let Some(snap) = snapshot_opt else {
        if !has_recipe {
            return vec![
                label("Fork as Recipe or use File → New Machine… to edit part dimensions, transforms, and CSG history.")
                    .caption()
                    .tertiary()
                    .build(),
            ];
        }
        return Vec::new();
    };

    // Keep persistent NumberInputStates synchronized when the user switches parts or drags the 3D gizmo.
    ui.sync_part_inputs_from_snapshot(&snap, state.borrow().recipe_rev);

    let tc = ThemeContext::current_theme().colors().clone();
    let part_idx = snap.part_idx;
    let is_crystal = !matches!(
        snap.geometry,
        EditablePartGeometry::Cnt { .. }
            | EditablePartGeometry::Imported { .. }
            | EditablePartGeometry::PresetPart { .. }
    );

    let is_open = ui.sec_part_props_open.get();
    let mut card_rows: Vec<View> = Vec::new();

    // Header: Collapsible Selected Part Properties + Duplicate
    card_rows.push(
        hstack([
            button("PART PROPERTIES")
                .variant(ButtonVariant::Ghost)
                .icon(if is_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([ui], move || {
                    ui.sec_part_props_open
                        .set(!ui.sec_part_props_open.get_untracked());
                }))
                .build()
                .key("part-props-accordion-btn")
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(0.0)
                        .justify(JustifyContent::Start)
                }),
            Tooltip::new("Duplicate selected part with a clean clearance offset")
                .trigger(
                    icon_button(icons::COPY, "Duplicate Part")
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let res = state.borrow_mut().visual_duplicate_part(part_idx);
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
                        .key("part-duplicate-btn"),
                )
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    if !is_open {
        let card = vstack(card_rows)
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
            .key("part-properties-card");
        return vec![card];
    }

    card_rows.push(
        label(snap.name.clone())
            .caption()
            .tertiary()
            .build()
            .fill_width(),
    );

    // 1. Contextual Geometry Dimension Controls (in active display unit: nm or Å)
    let u_lbl = unit.suffix();
    let sc = |v_a: f64| unit.from_angstrom_f32(v_a);
    let st_step = |step_a: f64| unit.from_angstrom_f32(step_a).max(0.01);
    let geom_clone = snap.geometry.clone();
    match &snap.geometry {
        EditablePartGeometry::CrystalCylinder { .. } => {
            card_rows.push(compact_num_row(
                &format!("Radius ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(2.5),
                sc(80.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                &format!("Length ({u_lbl})"),
                "part-dim-b",
                &ui.part_dim_b,
                sc(4.0),
                sc(300.0),
                st_step(1.0),
            ));
        }
        EditablePartGeometry::CrystalTube { .. } => {
            card_rows.push(compact_num_row(
                &format!("Inner Bore R ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(2.5),
                sc(70.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                &format!("Outer Wall R ({u_lbl})"),
                "part-dim-b",
                &ui.part_dim_b,
                sc(6.0),
                sc(90.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                &format!("Length ({u_lbl})"),
                "part-dim-c",
                &ui.part_dim_c,
                sc(5.0),
                sc(300.0),
                st_step(1.0),
            ));
        }
        EditablePartGeometry::CrystalBox { .. } => {
            card_rows.push(compact_num_row(
                &format!("Width X ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(4.0),
                sc(200.0),
                st_step(1.0),
            ));
            card_rows.push(compact_num_row(
                &format!("Depth Y ({u_lbl})"),
                "part-dim-b",
                &ui.part_dim_b,
                sc(4.0),
                sc(200.0),
                st_step(1.0),
            ));
            card_rows.push(compact_num_row(
                &format!("Height Z ({u_lbl})"),
                "part-dim-c",
                &ui.part_dim_c,
                sc(4.0),
                sc(200.0),
                st_step(1.0),
            ));
        }
        EditablePartGeometry::CrystalCone { .. } => {
            card_rows.push(compact_num_row(
                &format!("Base R ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(2.5),
                sc(80.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                &format!("Top R ({u_lbl})"),
                "part-dim-b",
                &ui.part_dim_b,
                sc(1.5),
                sc(80.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                &format!("Length ({u_lbl})"),
                "part-dim-c",
                &ui.part_dim_c,
                sc(5.0),
                sc(300.0),
                st_step(1.0),
            ));
        }
        EditablePartGeometry::CrystalSphere { .. } => {
            card_rows.push(compact_num_row(
                &format!("Radius ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(3.0),
                sc(60.0),
                st_step(0.5),
            ));
        }
        EditablePartGeometry::CrystalGear { .. } => {
            card_rows.push(compact_num_row(
                &format!("Hub R ({u_lbl})"),
                "part-dim-a",
                &ui.part_dim_a,
                sc(5.0),
                sc(40.0),
                st_step(0.5),
            ));
            card_rows.push(compact_num_row(
                "Teeth (Z)",
                "part-dim-b",
                &ui.part_dim_b,
                4.0,
                24.0,
                1.0,
            ));
            card_rows.push(compact_num_row(
                &format!("Tooth R ({u_lbl})"),
                "part-dim-c",
                &ui.part_dim_c,
                sc(1.6),
                sc(8.0),
                st_step(0.2),
            ));
            card_rows.push(compact_num_row(
                &format!("Thickness ({u_lbl})"),
                "part-dim-d",
                &ui.part_dim_d,
                sc(5.0),
                sc(50.0),
                st_step(0.5),
            ));
        }
        EditablePartGeometry::Cnt {
            around_radius_a, ..
        } => {
            if around_radius_a.is_some() {
                card_rows.push(compact_num_row(
                    &format!("Bore Radius ({u_lbl})"),
                    "part-dim-a",
                    &ui.part_dim_a,
                    sc(6.0),
                    sc(80.0),
                    st_step(0.5),
                ));
                card_rows.push(compact_num_row(
                    &format!("vdW Gap ({u_lbl})"),
                    "part-dim-b",
                    &ui.part_dim_b,
                    sc(2.4),
                    sc(8.0),
                    st_step(0.1),
                ));
                card_rows.push(compact_num_row(
                    &format!("Length ({u_lbl})"),
                    "part-dim-c",
                    &ui.part_dim_c,
                    sc(6.0),
                    sc(200.0),
                    st_step(1.0),
                ));
            } else {
                card_rows.push(compact_num_row(
                    "Chiral n",
                    "part-dim-a",
                    &ui.part_dim_a,
                    3.0,
                    40.0,
                    1.0,
                ));
                card_rows.push(compact_num_row(
                    "Chiral m",
                    "part-dim-b",
                    &ui.part_dim_b,
                    0.0,
                    40.0,
                    1.0,
                ));
                card_rows.push(compact_num_row(
                    &format!("Length ({u_lbl})"),
                    "part-dim-c",
                    &ui.part_dim_c,
                    sc(6.0),
                    sc(200.0),
                    st_step(1.0),
                ));
            }
        }
        EditablePartGeometry::Imported { path } => {
            let short = std::path::Path::new(path)
                .file_name()
                .map_or_else(|| path.clone(), |s| s.to_string_lossy().to_string());
            card_rows.push(
                label(format!("Source: {short}"))
                    .caption()
                    .tertiary()
                    .build(),
            );
        }
        EditablePartGeometry::PresetPart {
            preset_display_name,
            ..
        } => {
            card_rows.push(
                label(format!(
                    "Parametric part from {preset_display_name}. Adjust shared parameters above or in Design Sweep, or transform below."
                ))
                .caption()
                .tertiary()
                .wrap()
                .build(),
            );
            card_rows.push(
                button("Open Design Sweep")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::GAUGE)
                    .on_click(clone!([state, ui], move || {
                        ui.open_design_sweep(&state);
                    }))
                    .build()
                    .key("part-props-open-design-sweep-btn")
                    .fill_width(),
            );
        }
        EditablePartGeometry::CompoundCrystal => {
            card_rows.push(
                label("Compound crystal volume (edit boolean layers below or in Recipe Editor).")
                    .caption()
                    .tertiary()
                    .wrap()
                    .build(),
            );
        }
    }

    let can_apply_dims = !matches!(
        snap.geometry,
        EditablePartGeometry::Imported { .. }
            | EditablePartGeometry::PresetPart { .. }
            | EditablePartGeometry::CompoundCrystal
    );
    if can_apply_dims {
        let apply_dims_btn = button("Apply Dimensions")
            .variant(ButtonVariant::Secondary)
            .disabled(is_busy)
            .on_click(clone!([state, ui, geom_clone], move || {
                let u = ui.length_unit.get_untracked();
                let a_raw = ui.part_dim_a.get_untracked();
                let b_raw = ui.part_dim_b.get_untracked();
                let c_raw = ui.part_dim_c.get_untracked();
                let d_raw = ui.part_dim_d.get_untracked();
                let a_len = u.to_angstrom_f64(a_raw);
                let b_len = u.to_angstrom_f64(b_raw);
                let c_len = u.to_angstrom_f64(c_raw);
                let d_len = u.to_angstrom_f64(d_raw);
                let updated = match &geom_clone {
                    EditablePartGeometry::CrystalCylinder { .. } => {
                        EditablePartGeometry::CrystalCylinder {
                            radius_a: a_len,
                            length_a: b_len,
                        }
                    }
                    EditablePartGeometry::CrystalTube { .. } => EditablePartGeometry::CrystalTube {
                        inner_radius_a: a_len,
                        outer_radius_a: b_len,
                        length_a: c_len,
                    },
                    EditablePartGeometry::CrystalBox { .. } => EditablePartGeometry::CrystalBox {
                        size_x_a: a_len,
                        size_y_a: b_len,
                        size_z_a: c_len,
                    },
                    EditablePartGeometry::CrystalCone { .. } => EditablePartGeometry::CrystalCone {
                        base_radius_a: a_len,
                        top_radius_a: b_len,
                        length_a: c_len,
                    },
                    EditablePartGeometry::CrystalSphere { .. } => {
                        EditablePartGeometry::CrystalSphere { radius_a: a_len }
                    }
                    EditablePartGeometry::CrystalGear { .. } => EditablePartGeometry::CrystalGear {
                        hub_radius_a: a_len,
                        teeth: f64::from(b_raw).round().clamp(4.0, 24.0) as u32,
                        tooth_radius_a: c_len,
                        thickness_a: d_len,
                    },
                    EditablePartGeometry::Cnt {
                        around_radius_a, ..
                    } => {
                        if around_radius_a.is_some() {
                            EditablePartGeometry::Cnt {
                                n: 10,
                                m: 10,
                                length_a: c_len,
                                around_radius_a: Some(a_len),
                                target_clearance_a: b_len,
                            }
                        } else {
                            EditablePartGeometry::Cnt {
                                n: f64::from(a_raw).round().clamp(3.0, 40.0) as u32,
                                m: f64::from(b_raw).round().clamp(0.0, 40.0) as u32,
                                length_a: c_len,
                                around_radius_a: None,
                                target_clearance_a: 3.4,
                            }
                        }
                    }
                    other => other.clone(),
                };
                let res = state
                    .borrow_mut()
                    .visual_update_part_geometry(part_idx, updated);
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
            .key("part-apply-dims-btn")
            .fill_width();
        card_rows.push(apply_dims_btn);
    }

    // 2. Crystal Orientation & Polar Array (for crystal parts)
    if is_crystal {
        card_rows.push(divider().build());
        let align_row = vstack([
            Tooltip::new(
                "Crystal lattice plane aligned along +Z: (001) standard cubic face, (110) grooved channel face, (111) ultra-smooth close-packed diamond plane.",
            )
            .trigger(label("Lattice Z plane").caption().secondary().build())
            .build(),
            lumina_ui::widgets::segmented_control_controlled(
                &["(001)", "(110)", "(111)"],
                Some(
                    ui.part_miller_select
                        .selected_signal()
                        .get()
                        .unwrap_or(0)
                        .min(2),
                ),
                clone!([state, ui], move |idx| {
                    ui.part_miller_select.selected_signal().set(Some(idx));
                    let miller = match idx {
                        1 => Some([1, 1, 0]),
                        2 => Some([1, 1, 1]),
                        _ => None,
                    };
                    let res = state
                        .borrow_mut()
                        .visual_set_part_miller_align(part_idx, miller);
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
                }),
            )
            .full_width(true)
            .key("part-miller-select")
            .label("Lattice Z plane")
            .build()
            .fill_width(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Stretch)
        .build()
        .fill_width();
        card_rows.push(align_row);
    }

    let polar_row = hstack([
        Tooltip::new(
            "Repeat this part evenly around the Z axis (e.g. 3× or 6× planet gears, spokes, or struts around the origin).",
        )
        .trigger(label("Polar Array (×)").caption().secondary().build())
        .build()
        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(&ui.part_polar_count)
            .key("part-polar-count")
            .label("Polar array count")
            .range(1.0, 12.0)
            .step(1.0)
            .build()
            .with_style(|s| s.width(72.0).flex_shrink(0.0)),
        button("Set")
            .variant(ButtonVariant::Ghost)
            .disabled(is_busy)
            .on_click(clone!([state, ui], move || {
                let count = ui.part_polar_count.get_untracked().round().clamp(1.0, 12.0) as u32;
                let res = state
                    .borrow_mut()
                    .visual_set_part_polar_array(part_idx, count);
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
            .key("part-polar-apply-btn")
            .no_shrink(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();
    card_rows.push(polar_row);

    // 3. Numeric Transform (Position nm/Å & Rotation °)
    card_rows.push(divider().build());
    card_rows.push(
        hstack([
            Tooltip::new(format!(
                "World-space position in {u_lbl} and XYZ rotation in degrees."
            ))
            .trigger(
                label(format!("TRANSFORM ({u_lbl} / °)"))
                    .caption()
                    .secondary()
                    .build(),
            )
            .build(),
            spacer().build(),
            button("Apply")
                .variant(ButtonVariant::Ghost)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let u = ui.length_unit.get_untracked();
                    let t = [
                        u.to_angstrom_f64(ui.part_tx.get_untracked()),
                        u.to_angstrom_f64(ui.part_ty.get_untracked()),
                        u.to_angstrom_f64(ui.part_tz.get_untracked()),
                    ];
                    let r = [
                        f64::from(ui.part_rx.get_untracked()),
                        f64::from(ui.part_ry.get_untracked()),
                        f64::from(ui.part_rz.get_untracked()),
                    ];
                    let res = state.borrow_mut().visual_set_part_transform(part_idx, t, r);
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
                .key("part-apply-transform-btn")
                .no_shrink(),
        ])
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    card_rows.push(triple_num_row(
        "Pos",
        ("part-tx", &ui.part_tx),
        ("part-ty", &ui.part_ty),
        ("part-tz", &ui.part_tz),
        sc(-200.0),
        sc(200.0),
        st_step(0.5),
    ));
    card_rows.push(triple_num_row(
        "Rot",
        ("part-rx", &ui.part_rx),
        ("part-ry", &ui.part_ry),
        ("part-rz", &ui.part_rz),
        -180.0,
        180.0,
        0.5,
    ));

    // Quick Auto-Fit CNT helper for housing/tube/cylinder parts
    if is_crystal {
        card_rows.push(
            Tooltip::new(format!(
                "Insert a concentric armchair CNT automatically sized for {} vdW clearance",
                unit.format_angstrom(3.4)
            ))
            .trigger(
                button(format!(
                    "Auto-Fit Concentric CNT ({})",
                    unit.format_angstrom(3.4)
                ))
                .variant(ButtonVariant::Ghost)
                .icon(icons::CROSSHAIR)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let res = state
                        .borrow_mut()
                        .visual_add_part(VisualPartTemplate::AutoFitCntSleeve);
                    match res {
                        Ok((desc, toml)) => {
                            ui.preset_select.selected_signal().set(None);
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
                .key("part-autofit-cnt-btn")
                .fill_width(),
            )
            .build(),
        );
    }

    // 4. Boolean Feature History
    if !snap.csg_features.is_empty() {
        card_rows.push(divider().build());
        card_rows.push(
            Tooltip::new(
                "Ordered history of solid boolean cuts, unions, and covalent welds on this part. Click × to unwrap any layer.",
            )
            .trigger(
                label("BOOLEAN FEATURE HISTORY")
                    .caption()
                    .secondary()
                    .build(),
            )
            .build(),
        );
        for feat in &snap.csg_features {
            let depth = feat.depth;
            let row = hstack([
                label(feat.label.clone())
                    .caption()
                    .monospace()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                Tooltip::new("Remove this CSG boolean layer from the part")
                    .trigger(
                        icon_button(icons::CLOSE, format!("Remove {}", feat.label))
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                let res = state
                                    .borrow_mut()
                                    .visual_remove_csg_feature(part_idx, depth);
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
                            .key(format!("part-csg-remove-{depth}")),
                    )
                    .build(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width();
            card_rows.push(row);
        }
    }

    let part_id = selected_part.unwrap_or(part_idx as u16);
    card_rows.push(divider().build());
    card_rows.push(
        hstack([
            Tooltip::new("Export only this part as a standalone NanoEngineer-1 .mmp file")
                .trigger(
                    button("Export .mmp")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::EXPORT)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.export_part_via_dialog(part_id, false, &state);
                        }))
                        .build()
                        .key("part-props-export-mmp-btn")
                        .with_style(|s| s.flex_grow(1.0)),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0)),
            Tooltip::new("Export only this part as a standalone bond-preserving Tripos .mol2 file")
                .trigger(
                    button("Export .mol2")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::EXPORT)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.export_part_via_dialog(part_id, true, &state);
                        }))
                        .build()
                        .key("part-props-export-mol2-btn")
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

    let card = vstack(card_rows)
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
        .key("part-properties-card");

    vec![card]
}

fn compact_num_row(
    caption: &str,
    key: &str,
    num_state: &NumberInputState,
    min: f32,
    max: f32,
    step: f32,
) -> View {
    hstack([
        label(caption)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(num_state)
            .key(key)
            .label(caption)
            .range(min, max)
            .step(step)
            .build()
            .with_style(|s| s.width(88.0).flex_shrink(0.0)),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn triple_num_row(
    caption: &str,
    a: (&str, &NumberInputState),
    b: (&str, &NumberInputState),
    c: (&str, &NumberInputState),
    min: f32,
    max: f32,
    step: f32,
) -> View {
    hstack([
        label(caption)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.width(26.0).flex_shrink(0.0)),
        number_input(a.1)
            .key(a.0)
            .label(format!("{caption} X"))
            .range(min, max)
            .step(step)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0)),
        number_input(b.1)
            .key(b.0)
            .label(format!("{caption} Y"))
            .range(min, max)
            .step(step)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0)),
        number_input(c.1)
            .key(c.0)
            .label(format!("{caption} Z"))
            .range(min, max)
            .step(step)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0)),
    ])
    .gap(Space::Px(4.0))
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

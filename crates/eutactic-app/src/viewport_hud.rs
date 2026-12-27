//! In-viewport floating HUD overlays:
//! - Quantitative **Diagnostic Lens Legend** scale bar (bottom-left when any non-CPK lens is active).
//! - **3D Right-Click Part Context Menu** (Isolate/Show All, Focus Camera, Move/Rotate Gizmo,
//!   Duplicate, Auto-Fit Concentric CNT, Freeze/Unfreeze Anchor, Delete Part).

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{RecipeGeometry, VisualPartTemplate};
use lumina::{AlignItems, Color, Position, Radius, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{ButtonVariant, ControlSize, button, icon_button, with_control_size};

use crate::icons;
use crate::renderer::{TransformGizmoMode, ViewportLens};
use crate::state::{WorkbenchState, WorkbenchUi, format_count};

/// Builds the bottom-left floating **Diagnostic Lens Legend HUD** when a non-CPK lens is active.
pub fn build_viewport_lens_legend_hud(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-lens-legend",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let (lens, unit, has_drift) = {
                let st = state.borrow();
                (st.view.lens, st.length_unit, st.roundtrip_report.is_some())
            };
            if lens == ViewportLens::ElementCpk {
                return View::new().key("viewport-lens-legend-hidden");
            }

            let tc = ThemeContext::current_theme().colors().clone();
            let swatches: Vec<(Color, String)> = match lens {
                ViewportLens::ElementCpk => Vec::new(),
                ViewportLens::Subassembly => vec![
                    (Color::rgb(66, 173, 230), "Part 1".to_string()),
                    (Color::rgb(235, 163, 61), "Part 2".to_string()),
                    (Color::rgb(82, 204, 143), "Part 3+".to_string()),
                ],
                ViewportLens::ClearanceMap => vec![
                    (
                        Color::rgb(235, 61, 56),
                        format!("< {} Clash", unit.format_angstrom(2.6)),
                    ),
                    (
                        Color::rgb(242, 179, 46),
                        format!(
                            "{}–{} Tight",
                            unit.format_angstrom(2.6),
                            unit.format_angstrom(3.2)
                        ),
                    ),
                    (
                        Color::rgb(46, 204, 122),
                        format!(
                            "{}–{} Ideal",
                            unit.format_angstrom(3.2),
                            unit.format_angstrom(3.8)
                        ),
                    ),
                    (
                        Color::rgb(107, 122, 143),
                        format!("> {} Open", unit.format_angstrom(4.0)),
                    ),
                ],
                ViewportLens::AtomicDrc => vec![
                    (Color::rgb(235, 61, 46), "Error".to_string()),
                    (Color::rgb(235, 173, 41), "Warning".to_string()),
                    (Color::rgb(92, 97, 107), "Healthy".to_string()),
                ],
                ViewportLens::StrainEnergy => vec![
                    (Color::rgb(46, 143, 194), "0.00 eV".to_string()),
                    (Color::rgb(242, 184, 46), "0.22 eV".to_string()),
                    (Color::rgb(240, 56, 51), "≥ 0.45 eV".to_string()),
                ],
                ViewportLens::ResidualForce => vec![
                    (Color::rgb(46, 143, 194), "0.0 eV/Å".to_string()),
                    (Color::rgb(242, 184, 46), "1.5 eV/Å".to_string()),
                    (Color::rgb(240, 56, 51), "≥ 3.0 eV/Å".to_string()),
                ],
                ViewportLens::AtomicDfm => vec![
                    (Color::rgb(46, 199, 117), "Clear".to_string()),
                    (Color::rgb(242, 173, 38), "Tight".to_string()),
                    (Color::rgb(235, 56, 46), "Blocked".to_string()),
                    (Color::rgb(87, 92, 102), "Interior".to_string()),
                ],
                ViewportLens::SubboxCoupling => vec![
                    (Color::rgb(240, 61, 56), "Active Site".to_string()),
                    (Color::rgb(240, 173, 41), "Spring Arm".to_string()),
                    (Color::rgb(117, 214, 184), "Cap H".to_string()),
                    (Color::rgb(92, 107, 138), "Fixed Base".to_string()),
                ],
                ViewportLens::RelaxedDrift => {
                    if has_drift {
                        vec![
                            (Color::rgb(51, 153, 189), unit.format_angstrom(0.0)),
                            (Color::rgb(242, 184, 46), unit.format_angstrom(0.25)),
                            (
                                Color::rgb(240, 56, 56),
                                format!("≥ {}", unit.format_angstrom(0.55)),
                            ),
                        ]
                    } else {
                        vec![(
                            Color::rgb(92, 97, 107),
                            "Run File → Compare Relaxed Structure…".to_string(),
                        )]
                    }
                }
            };

            let swatch_views: Vec<View> = swatches
                .into_iter()
                .map(|(col, txt)| {
                    hstack([
                        View::new().with_style(move |s| {
                            s.width(10.0)
                                .height(10.0)
                                .background(col)
                                .corner_radius(Radius::Px(2.5))
                                .flex_shrink(0.0)
                        }),
                        label(txt).caption().monospace().tabular_nums().build(),
                    ])
                    .gap(Space::Px(5.0))
                    .align(AlignItems::Center)
                    .build()
                })
                .collect();

            let reset_btn = Tooltip::new("Reset viewport color lens back to Element (CPK)")
                .trigger(
                    icon_button(icons::CLOSE, "Reset to Element (CPK)")
                        .on_click(clone!([state, ui], move || {
                            {
                                let mut st = state.borrow_mut();
                                st.view.lens = ViewportLens::ElementCpk;
                                st.gpu_dirty = true;
                            }
                            ui.lens_select
                                .selected_signal()
                                .set(Some(ViewportLens::ElementCpk as usize));
                            ui.bump_scene();
                        }))
                        .build()
                        .key("viewport-lens-legend-reset-btn"),
                )
                .build()
                .no_shrink();

            let card = with_control_size(ControlSize::Small, || {
                hstack([
                    label(lens.display_name())
                        .caption()
                        .secondary()
                        .build()
                        .no_shrink(),
                    hstack(swatch_views)
                        .gap(Space::Sm)
                        .align(AlignItems::Center)
                        .build(),
                    reset_btn,
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Xs, Space::Sm, Space::Xs, Space::Sm)
                .build()
                .key("viewport-lens-legend-card")
                .with_style(move |s| {
                    s.background(tc.surface.with_alpha(0.92))
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Sm)
                })
            });

            View::new()
                .with_style(|s| s.position(Position::Absolute).bottom(12.0).left(12.0))
                .child(card)
        }),
    )
}

/// Builds the floating **3D Right-Click Part Context Menu** inside `eutactic-viewport-host`.
pub fn build_viewport_part_context_menu(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-part-ctx-menu",
        clone!([state, ui], move || {
            let Some((part_id, x, y)) = ui.part_context_menu.get() else {
                return View::new().key("viewport-part-ctx-hidden");
            };
            let _scene = ui.scene_rev.get();
            let tc = ThemeContext::current_theme().colors().clone();
            let (
                part_name,
                atom_count,
                part_count,
                is_isolated,
                has_recipe,
                is_crystal,
                is_frozen,
                is_busy,
            ) = {
                let st = state.borrow();
                let name = st
                    .assembly
                    .parts
                    .iter()
                    .find(|p| p.id == part_id)
                    .map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());
                let count = st
                    .assembly
                    .atoms
                    .iter()
                    .filter(|a| a.part_id == part_id)
                    .count();
                let frozen = st
                    .assembly
                    .parts
                    .iter()
                    .find(|p| p.id == part_id)
                    .is_some_and(|p| p.frozen);
                let crystal = st
                    .active_recipe
                    .as_ref()
                    .and_then(|r| r.parts.get(usize::from(part_id)))
                    .is_some_and(|p| matches!(p.geometry, RecipeGeometry::Crystal { .. }));
                (
                    name,
                    count,
                    st.assembly.parts.len(),
                    st.is_part_isolated(part_id),
                    st.active_recipe.is_some(),
                    crystal,
                    frozen,
                    st.worker.is_busy(),
                )
            };

            let part_idx = usize::from(part_id);
            let card = with_control_size(ControlSize::Small, || {
                let mut rows: Vec<View> = vec![
                    vstack([
                        label(&part_name).caption().build(),
                        label(format!("{} atoms", format_count(atom_count)))
                            .caption()
                            .tertiary()
                            .build(),
                    ])
                    .gap(Space::Px(1.0))
                    .padding_edges(Space::Xs, Space::Sm, Space::Xs, Space::Sm)
                    .build()
                    .fill_width(),
                    divider().build(),
                ];

                if part_count > 1 {
                    let iso_lbl = if is_isolated {
                        "Show All Parts"
                    } else {
                        "Isolate Part"
                    };
                    rows.push(
                        button(iso_lbl)
                            .variant(ButtonVariant::Ghost)
                            .icon(if is_isolated {
                                icons::EYE
                            } else {
                                icons::EYE_OFF
                            })
                            .on_click(clone!([state, ui], move || {
                                let msg = state.borrow_mut().toggle_isolate_part(part_id);
                                ui.part_context_menu.set(None);
                                let _ = ui.toasts.info(msg);
                                ui.bump_scene();
                            }))
                            .build()
                            .key("ctx-isolate-part-btn")
                            .fill_width(),
                    );
                }

                rows.push(
                    button("Focus Camera")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FIT_VIEW)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().focus_part(part_id);
                            ui.part_context_menu.set(None);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("ctx-focus-part-btn")
                        .fill_width(),
                );

                rows.push(
                    hstack([
                        button("Move (W)")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::AXIS)
                            .on_click(clone!([state, ui], move || {
                                {
                                    let mut st = state.borrow_mut();
                                    st.selected_part = Some(part_id);
                                    st.set_transform_gizmo_mode(TransformGizmoMode::Translate);
                                }
                                ui.part_context_menu.set(None);
                                ui.bump_scene();
                            }))
                            .build()
                            .with_style(|s| s.flex(1.0)),
                        button("Rotate (E)")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::ROTATE_CW)
                            .on_click(clone!([state, ui], move || {
                                {
                                    let mut st = state.borrow_mut();
                                    st.selected_part = Some(part_id);
                                    st.set_transform_gizmo_mode(TransformGizmoMode::Rotate);
                                }
                                ui.part_context_menu.set(None);
                                ui.bump_scene();
                            }))
                            .build()
                            .with_style(|s| s.flex(1.0)),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );

                if has_recipe {
                    rows.push(divider().build());
                    if part_count > 1 {
                        rows.push(
                            button("Snap to 0.34 nm")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::CLEARANCE_GLOW)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.part_context_menu.set(None);
                                    let res = state
                                        .borrow_mut()
                                        .visual_snap_part_to_clearance(part_id, 3.4);
                                    match res {
                                        Ok((desc, toml)) => {
                                            if !toml.is_empty() {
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
                                .key("ctx-snap-034-btn")
                                .fill_width(),
                        );
                    }
                    rows.push(
                        button("Duplicate Part")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::COPY)
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                ui.part_context_menu.set(None);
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
                            .fill_width(),
                    );
                    if is_crystal {
                        rows.push(
                            button("Auto-Fit CNT (0.34 nm)")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::CROSSHAIR)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.part_context_menu.set(None);
                                    let res = state
                                        .borrow_mut()
                                        .visual_add_part(VisualPartTemplate::AutoFitCntSleeve);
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
                                .fill_width(),
                        );
                    }
                    rows.push(
                        button(if is_frozen {
                            "Unfreeze Anchor"
                        } else {
                            "Freeze Anchor"
                        })
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PIN)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.part_context_menu.set(None);
                            let res = state.borrow_mut().visual_update_part_material(
                                part_idx,
                                None,
                                None,
                                Some(!is_frozen),
                            );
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
                        .fill_width(),
                    );
                    if part_count > 1 {
                        rows.push(
                            button("Delete Part")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::TRASH)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.part_context_menu.set(None);
                                    let res = state.borrow_mut().visual_delete_part(part_idx);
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
                                .fill_width(),
                        );
                    }
                }

                vstack(rows)
                    .gap(Space::Px(2.0))
                    .padding(Space::Xs)
                    .build()
                    .key("viewport-part-context-menu")
                    .with_style(move |s| {
                        s.width(214.0)
                            .background(tc.surface.with_alpha(0.97))
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Md)
                    })
            });

            View::new()
                .with_style(move |s| {
                    s.position(Position::Absolute)
                        .left(x.max(8.0))
                        .top(y.max(8.0))
                })
                .child(card)
        }),
    )
}

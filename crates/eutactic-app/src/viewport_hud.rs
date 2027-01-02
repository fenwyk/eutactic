//! In-viewport floating HUD overlays:
//! - Quantitative **Diagnostic Lens Legend** scale bar (bottom-left when any non-CPK lens is active).
//! - **3D Right-Click Part Context Menu** (Isolate/Show All, Focus Camera, Move/Rotate Gizmo,
//!   Duplicate, Auto-Fit Concentric CNT, Freeze/Unfreeze Anchor, Delete Part).

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{RecipeGeometry, VisualPartTemplate};
use lumina::{AlignItems, Color, JustifyContent, Position, Radius, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::{ContextMenuRegistration, OverlayRegistration, Tooltip};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{ButtonVariant, ControlSize, button, icon_button, with_control_size};

use crate::clock_overlay::format_sim_clock;
use crate::icons;
use crate::renderer::{TransformGizmoMode, ViewportLens};
use crate::state::{PartAnchorMode, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};

/// Builds the bottom-left floating **Simulation Clock HUD** (`0.00 fs` / `12.00 ps`) whenever
/// `Simulate` mode, a live simulation, or a multi-frame `Trajectory` is active. When playback is
/// running while its drawer controls are hidden (e.g., closed drawer or switched to `Design`),
/// surfaces an inline 1-click **Pause** button so a running simulation always has an off switch.
pub fn build_viewport_sim_clock_hud(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "viewport-sim-clock-hud",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _hud = ui.hud_rev.get();
            let _dark = ui.dark_mode.get();
            let drawer_open = ui.drawer_open.get();
            let drawer_tab = ui.drawer_tab.get();
            let (visible, time_fs, is_running, show_pause_btn, has_lens_legend) = {
                let st = state.borrow();
                let lens_shown = st.view.lens != ViewportLens::ElementCpk;
                if (st.active_mode == WorkbenchMode::Simulate || st.machine_playing)
                    && let Some(ref tel) = st.machine_telemetry
                {
                    let controls_visible =
                        drawer_open && st.active_mode == WorkbenchMode::Simulate && drawer_tab == 7;
                    (
                        true,
                        tel.time_ps * 1_000.0,
                        st.machine_playing,
                        st.machine_playing && !controls_visible,
                        lens_shown,
                    )
                } else if let Some(ref traj) = st.trajectory
                    && traj.frames.len() > 1
                {
                    let step = traj
                        .frames
                        .get(st.traj_frame)
                        .map_or(st.traj_frame as u64, |fr| fr.step);
                    let controls_visible = drawer_open && drawer_tab == 2;
                    (
                        true,
                        (step as f64) * 0.5,
                        st.traj_playing,
                        st.traj_playing && !controls_visible,
                        lens_shown,
                    )
                } else {
                    (false, 0.0, false, false, lens_shown)
                }
            };
            if !visible {
                return View::new().key("viewport-sim-clock-hidden");
            }

            let tc = ThemeContext::current_theme().colors().clone();
            let dot_col = if is_running {
                tc.primary
            } else {
                tc.text_tertiary
            };
            let clock_str = format_sim_clock(time_fs);
            let bottom_px = if has_lens_legend { 50.0 } else { 12.0 };

            let card = with_control_size(ControlSize::Small, || {
                let mut items = vec![
                    View::new().with_style(move |s| {
                        s.width(7.0)
                            .height(7.0)
                            .background(dot_col)
                            .corner_radius(Radius::Px(3.5))
                            .flex_shrink(0.0)
                    }),
                    label(clock_str)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build(),
                ];
                if show_pause_btn {
                    items.push(
                        Tooltip::new("Pause running simulation")
                            .trigger(
                                button("Pause")
                                    .variant(ButtonVariant::Secondary)
                                    .icon(icons::PAUSE)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        st.machine_playing = false;
                                        st.traj_playing = false;
                                        st.reclaim_machine_sim();
                                        drop(st);
                                        ui.bump_scene();
                                        ui.bump_hud();
                                    }))
                                    .build()
                                    .key("viewport-sim-pause-btn")
                                    .no_shrink(),
                            )
                            .build(),
                    );
                }
                hstack(items)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Xs, Space::Sm, Space::Xs, Space::Sm)
                    .build()
                    .key("viewport-sim-clock-card")
                    .with_style(move |s| {
                        s.background(tc.surface.with_alpha(0.90))
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
            });

            View::new()
                .with_style(move |s| s.position(Position::Absolute).bottom(bottom_px).left(12.0))
                .child(card)
        }),
    )
}

/// Builds the top-left floating **Simulate Motor & Anchor Gizmo Bar** for 1-click rotary motor,
/// linear actuator, full anchor, and carbon-only lock placement on the selected part.
pub fn build_viewport_simulate_gizmo_chip(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-sim-gizmo-chip",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let (visible, pid_opt, part_name, has_rotary, has_linear, anchor_mode, is_busy) = {
                let st = state.borrow();
                let show = st.active_mode == WorkbenchMode::Simulate && !st.factory_scene_mounted;
                let pid_opt = st
                    .selected_part
                    .or_else(|| (st.assembly.parts.len() == 1).then(|| st.assembly.parts[0].id));
                if let Some(pid) = pid_opt {
                    let name = st.assembly.part_name(pid).to_string();
                    (
                        show,
                        Some(pid),
                        name,
                        st.part_has_rotary_motor(pid),
                        st.part_has_linear_actuator(pid),
                        st.part_anchor_mode(pid),
                        st.worker.is_busy(),
                    )
                } else {
                    (
                        show && !st.assembly.parts.is_empty(),
                        None,
                        String::new(),
                        false,
                        false,
                        PartAnchorMode::Free,
                        st.worker.is_busy(),
                    )
                }
            };
            if !visible {
                return View::new().key("viewport-sim-gizmo-hidden");
            }

            let tc = ThemeContext::current_theme().colors().clone();
            let Some(pid) = pid_opt else {
                let hint_card = with_control_size(ControlSize::Small, || {
                    hstack([
                        lumina_ui::widgets::icon(icons::CROSSHAIR)
                            .size(crate::theme::scaled_px(13.0))
                            .color(tc.text_secondary)
                            .build()
                            .no_shrink(),
                        label("Select a part to add a motor or anchor")
                            .caption()
                            .secondary()
                            .build()
                            .no_shrink(),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Xs, Space::Sm, Space::Xs, Space::Sm)
                    .build()
                    .key("viewport-sim-select-hint")
                    .with_style(move |s| {
                        s.background(tc.surface.with_alpha(0.92))
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
                });
                return View::new()
                    .with_style(|s| s.position(Position::Absolute).top(8.0).left(8.0))
                    .child(hint_card);
            };
            let short_part_name = if part_name.chars().count() > 14 {
                let head: String = part_name.chars().take(13).collect();
                format!("{}…", head.trim_end())
            } else {
                part_name.clone()
            };
            let is_anchored = anchor_mode == PartAnchorMode::AllAtoms;
            let is_c_locked = anchor_mode == PartAnchorMode::CarbonBackboneOnly;

            let card = with_control_size(ControlSize::Small, || {
                let rotary_btn = Tooltip::new(format!(
                    "Attach or remove a 3D Rotary Motor on '{part_name}' (auto-detects symmetry axis)"
                ))
                .trigger(
                    button("Motor")
                        .variant(if has_rotary {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .icon(icons::ROTATE_CW)
                        .active(has_rotary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let res = state.borrow_mut().toggle_part_motor(pid, true);
                            match res {
                                Ok((msg, toml)) => {
                                    if let Some(t) = toml {
                                        ui.sync_recipe_editor_text(&t);
                                    }
                                    let _ = ui.toasts.success(msg);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("viewport-sim-motor-btn")
                        .no_shrink(),
                )
                .build();

                let linear_btn = Tooltip::new(format!(
                    "Attach or remove a Linear Actuator on '{part_name}'"
                ))
                .trigger(
                    button("Linear")
                        .variant(if has_linear {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .icon(icons::SLIDE_ARROW)
                        .active(has_linear)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let res = state.borrow_mut().toggle_part_motor(pid, false);
                            match res {
                                Ok((msg, toml)) => {
                                    if let Some(t) = toml {
                                        ui.sync_recipe_editor_text(&t);
                                    }
                                    let _ = ui.toasts.success(msg);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("viewport-sim-linear-btn")
                        .no_shrink(),
                )
                .build();

                let anchor_btn =
                    Tooltip::new(format!("Anchor (lock all atoms of) '{part_name}' in place"))
                        .trigger(
                            button("Anchor")
                                .variant(if is_anchored {
                                    ButtonVariant::Secondary
                                } else {
                                    ButtonVariant::Ghost
                                })
                                .icon(icons::PIN)
                                .active(is_anchored)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    let next = if is_anchored {
                                        PartAnchorMode::Free
                                    } else {
                                        PartAnchorMode::AllAtoms
                                    };
                                    let res = state.borrow_mut().set_part_anchor_mode(pid, next);
                                    match res {
                                        Ok((msg, toml)) => {
                                            if let Some(t) = toml {
                                                ui.sync_recipe_editor_text(&t);
                                            }
                                            let _ = ui.toasts.success(msg);
                                        }
                                        Err(err) => {
                                            let _ = ui.toasts.error(err);
                                        }
                                    }
                                    ui.bump_scene();
                                }))
                                .build()
                                .key("viewport-sim-anchor-btn")
                                .no_shrink(),
                        )
                        .build();

                let c_lock_btn = Tooltip::new(format!(
                    "Lock only carbon atoms of '{part_name}' while keeping surface hydrogens thermally mobile in full-atom MD"
                ))
                .trigger(
                    button("Lock C")
                        .variant(if is_c_locked {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .icon(icons::LOCK)
                        .active(is_c_locked)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let next = if is_c_locked {
                                PartAnchorMode::Free
                            } else {
                                PartAnchorMode::CarbonBackboneOnly
                            };
                            let res = state.borrow_mut().set_part_anchor_mode(pid, next);
                            match res {
                                Ok((msg, toml)) => {
                                    if let Some(t) = toml {
                                        ui.sync_recipe_editor_text(&t);
                                    }
                                    let _ = ui.toasts.success(msg);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("viewport-sim-lock-c-btn")
                        .no_shrink(),
                )
                .build();

                let target_lbl = label(short_part_name)
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.padding_left(Space::Xs).padding_right(Space::Xs))
                    .no_shrink();

                hstack([target_lbl, rotary_btn, linear_btn, anchor_btn, c_lock_btn])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Xs, Space::Xs, Space::Xs, Space::Xs)
                    .build()
                    .key("viewport-sim-gizmo-card")
                    .with_style(move |s| {
                        s.background(tc.surface.with_alpha(0.92))
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
            });

            View::new()
                .with_style(|s| s.position(Position::Absolute).top(8.0).left(8.0))
                .child(card)
        }),
    )
}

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
            let (lens, unit, has_drift, dfm_has_chem_heatmap) = {
                let st = state.borrow();
                let chem = st.view.dfm_chemical_heatmap
                    && st
                        .dfm
                        .as_ref()
                        .is_some_and(|r| !r.per_atom_yield_risk.is_empty());
                (
                    st.view.lens,
                    st.length_unit,
                    st.roundtrip_report.is_some(),
                    chem,
                )
            };
            if lens == ViewportLens::ElementCpk {
                return View::new().key("viewport-lens-legend-hidden");
            }

            let tc = ThemeContext::current_theme().colors().clone();
            let swatches: Vec<(Color, String)> = match lens {
                ViewportLens::ElementCpk => Vec::new(),
                ViewportLens::Subassembly => vec![
                    (tc.primary, "Part 1".to_string()),
                    (tc.warning, "Part 2".to_string()),
                    (tc.success, "Part 3+".to_string()),
                ],
                ViewportLens::ClearanceMap => vec![
                    (tc.error, format!("< {} Clash", unit.format_angstrom(2.6))),
                    (
                        tc.warning,
                        format!(
                            "{}–{} Tight",
                            unit.format_angstrom(2.6),
                            unit.format_angstrom(3.2)
                        ),
                    ),
                    (
                        tc.success,
                        format!(
                            "{}–{} Ideal",
                            unit.format_angstrom(3.2),
                            unit.format_angstrom(3.8)
                        ),
                    ),
                    (
                        tc.text_secondary,
                        format!("> {} Open", unit.format_angstrom(4.0)),
                    ),
                ],
                ViewportLens::AtomicDrc => vec![
                    (tc.error, "Error".to_string()),
                    (tc.warning, "Warning".to_string()),
                    (tc.text_secondary, "Healthy".to_string()),
                ],
                ViewportLens::StrainEnergy => vec![
                    (tc.primary, "0.00 eV".to_string()),
                    (tc.warning, "0.22 eV".to_string()),
                    (tc.error, "≥ 0.45 eV".to_string()),
                ],
                ViewportLens::ResidualForce => vec![
                    (tc.primary, "0.0 eV/Å".to_string()),
                    (tc.warning, "1.5 eV/Å".to_string()),
                    (tc.error, "≥ 3.0 eV/Å".to_string()),
                ],
                ViewportLens::AtomicDfm => {
                    if dfm_has_chem_heatmap {
                        vec![
                            (tc.success, "Low Risk".to_string()),
                            (tc.warning, "Moderate Risk".to_string()),
                            (tc.error, "High Risk / Blocked".to_string()),
                            (tc.text_secondary, "Interior".to_string()),
                        ]
                    } else {
                        vec![
                            (tc.success, "Clear".to_string()),
                            (tc.warning, "Tight".to_string()),
                            (tc.error, "Blocked".to_string()),
                            (tc.text_secondary, "Interior".to_string()),
                        ]
                    }
                }
                ViewportLens::SubboxCoupling => vec![
                    (tc.error, "Active Site".to_string()),
                    (tc.warning, "Spring Arm".to_string()),
                    (tc.primary, "Cap H".to_string()),
                    (tc.text_secondary, "Fixed Base".to_string()),
                ],
                ViewportLens::RelaxedDrift => {
                    if has_drift {
                        vec![
                            (tc.primary, unit.format_angstrom(0.0)),
                            (tc.warning, unit.format_angstrom(0.25)),
                            (tc.error, format!("≥ {}", unit.format_angstrom(0.55))),
                        ]
                    } else {
                        Vec::new()
                    }
                }
                ViewportLens::SurfaceCharge => vec![
                    (tc.error, "δ− -0.50 e".to_string()),
                    (tc.text_secondary, "0.00 e".to_string()),
                    (tc.primary, "δ+ +0.50 e".to_string()),
                ],
            };

            let mut swatch_views: Vec<View> = swatches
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
            if lens == ViewportLens::RelaxedDrift && !has_drift {
                swatch_views.push(
                    button("Compare Relaxed Structure…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::UPLOAD)
                        .on_click(clone!([state, ui], move || {
                            ui.compare_relaxed_structure_via_dialog(&state);
                        }))
                        .build()
                        .key("viewport-lens-compare-relaxed-btn")
                        .no_shrink(),
                );
            }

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

/// Left-aligns a full-width unpaired context-menu action row (overriding `Button`'s default center alignment).
fn menu_row_view(view: View) -> View {
    view.with_style(|s| s.justify(JustifyContent::Start))
        .fill_width()
}

/// Builds the unified **Part Context Menu** card for the currently targeted part
/// (`ui.part_context_menu_part`), shared by both 3D viewport right-click and the
/// left-panel Assembly Parts list.
pub fn build_part_context_menu_card(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let Some(part_id) = ui.part_context_menu_part.get() else {
        return View::new().key("viewport-part-ctx-hidden");
    };
    let _scene = ui.scene_rev.get();
    let is_simple = ui.workspace_profile.get().is_simple();
    let tc = ThemeContext::current_theme().colors().clone();
    let (
        part_name,
        part_visible,
        atom_count,
        part_count,
        is_isolated,
        has_recipe,
        is_crystal,
        anchor_mode,
        has_rotary,
        has_linear,
        is_busy,
    ) = {
        let st = state.borrow();
        let part_meta = st.assembly.parts.iter().find(|p| p.id == part_id);
        let name = part_meta.map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());
        let visible = part_meta.is_none_or(|p| p.visible);
        let count = st
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == part_id)
            .count();
        let crystal = st
            .active_recipe
            .as_ref()
            .and_then(|r| r.parts.get(usize::from(part_id)))
            .is_some_and(|p| matches!(p.geometry, RecipeGeometry::Crystal { .. }));
        (
            name,
            visible,
            count,
            st.assembly.parts.len(),
            st.is_part_isolated(part_id),
            st.active_recipe.is_some(),
            crystal,
            st.part_anchor_mode(part_id),
            st.part_has_rotary_motor(part_id),
            st.part_has_linear_actuator(part_id),
            st.worker.is_busy(),
        )
    };

    let part_idx = usize::from(part_id);
    with_control_size(ControlSize::Small, || {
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

        rows.push(menu_row_view(
            button(if part_visible {
                "Hide Part"
            } else {
                "Show Part"
            })
            .variant(ButtonVariant::Ghost)
            .icon(if part_visible {
                icons::EYE_OFF
            } else {
                icons::EYE
            })
            .on_click(clone!([state, ui], move || {
                {
                    let mut st = state.borrow_mut();
                    if let Some(p) = st.assembly.parts.iter_mut().find(|p| p.id == part_id) {
                        p.visible = !p.visible;
                        st.gpu_dirty = true;
                    }
                }
                ui.close_part_context_menu();
                ui.bump_scene();
            }))
            .build()
            .key("ctx-toggle-vis-btn"),
        ));

        if part_count > 1 {
            let iso_lbl = if is_isolated {
                "Show All Parts"
            } else {
                "Isolate Part"
            };
            rows.push(menu_row_view(
                button(iso_lbl)
                    .variant(ButtonVariant::Ghost)
                    .icon(if is_isolated {
                        icons::EYE
                    } else {
                        icons::EYE_OFF
                    })
                    .on_click(clone!([state, ui], move || {
                        let msg = state.borrow_mut().toggle_isolate_part(part_id);
                        ui.close_part_context_menu();
                        let _ = ui.toasts.info(msg);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("ctx-isolate-part-btn"),
            ));
        }

        rows.push(menu_row_view(
            button("Focus Camera")
                .variant(ButtonVariant::Ghost)
                .icon(icons::FIT_VIEW)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().focus_part(part_id);
                    ui.close_part_context_menu();
                    ui.bump_scene();
                }))
                .build()
                .key("ctx-focus-part-btn"),
        ));

        let _actions_rev = ui.actions.revision().get();
        let move_label = crate::keybindings::label_with_shortcut(
            "Move",
            &ui.actions,
            crate::keybindings::TOOL_MOVE,
        );
        let rot_label = crate::keybindings::label_with_shortcut(
            "Rotate",
            &ui.actions,
            crate::keybindings::TOOL_ROTATE,
        );
        rows.push(
            hstack([
                button(move_label)
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::AXIS)
                    .on_click(clone!([state, ui], move || {
                        {
                            let mut st = state.borrow_mut();
                            st.selected_part = Some(part_id);
                            st.activate_transform_gizmo_mode(TransformGizmoMode::Translate);
                        }
                        ui.close_part_context_menu();
                        ui.bump_scene();
                    }))
                    .build()
                    .with_style(|s| s.flex(1.0)),
                button(rot_label)
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::ROTATE_CW)
                    .on_click(clone!([state, ui], move || {
                        {
                            let mut st = state.borrow_mut();
                            st.selected_part = Some(part_id);
                            st.activate_transform_gizmo_mode(TransformGizmoMode::Rotate);
                        }
                        ui.close_part_context_menu();
                        ui.bump_scene();
                    }))
                    .build()
                    .with_style(|s| s.flex(1.0)),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );

        if !is_simple {
            rows.push(divider().build());
            rows.push(menu_row_view(
                button(if has_rotary {
                    "Remove Rotary Motor"
                } else {
                    "Attach Rotary Motor"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::ROTATE_CW)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.close_part_context_menu();
                    let res = state.borrow_mut().toggle_part_motor(part_id, true);
                    match res {
                        Ok((desc, toml)) => {
                            if let Some(t) = toml {
                                ui.sync_recipe_editor_text(&t);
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
                .key("ctx-rotary-motor-btn"),
            ));
            rows.push(menu_row_view(
                button(if has_linear {
                    "Remove Linear Actuator"
                } else {
                    "Attach Linear Actuator"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::SLIDE_ARROW)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.close_part_context_menu();
                    let res = state.borrow_mut().toggle_part_motor(part_id, false);
                    match res {
                        Ok((desc, toml)) => {
                            if let Some(t) = toml {
                                ui.sync_recipe_editor_text(&t);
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
                .key("ctx-linear-actuator-btn"),
            ));
            let is_anchored = anchor_mode == PartAnchorMode::AllAtoms;
            let is_c_locked = anchor_mode == PartAnchorMode::CarbonBackboneOnly;
            rows.push(menu_row_view(
                button(if is_anchored {
                    "Unfreeze Anchor"
                } else {
                    "Freeze Anchor (All Atoms)"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::PIN)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.close_part_context_menu();
                    let next = if is_anchored {
                        PartAnchorMode::Free
                    } else {
                        PartAnchorMode::AllAtoms
                    };
                    let res = state.borrow_mut().set_part_anchor_mode(part_id, next);
                    match res {
                        Ok((desc, toml)) => {
                            if let Some(t) = toml {
                                ui.sync_recipe_editor_text(&t);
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
                .key("ctx-anchor-all-btn"),
            ));
            rows.push(menu_row_view(
                button(if is_c_locked {
                    "Unlock Carbon Skeleton"
                } else {
                    "Lock Carbons Only (H Mobile)"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::LOCK)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.close_part_context_menu();
                    let next = if is_c_locked {
                        PartAnchorMode::Free
                    } else {
                        PartAnchorMode::CarbonBackboneOnly
                    };
                    let res = state.borrow_mut().set_part_anchor_mode(part_id, next);
                    match res {
                        Ok((desc, toml)) => {
                            if let Some(t) = toml {
                                ui.sync_recipe_editor_text(&t);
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
                .key("ctx-lock-carbons-btn"),
            ));
        }

        if has_recipe {
            rows.push(divider().build());
            if part_count > 1 && !is_simple {
                rows.push(menu_row_view(
                    button("Snap to 0.34 nm")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::CLEARANCE_GLOW)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.close_part_context_menu();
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
                        .key("ctx-snap-034-btn"),
                ));
            }
            rows.push(menu_row_view(
                button("Duplicate Part")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::COPY)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.close_part_context_menu();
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
                    .build(),
            ));
            if is_crystal && !is_simple {
                rows.push(menu_row_view(
                    button("Auto-Fit CNT (0.34 nm)")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::CROSSHAIR)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.close_part_context_menu();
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
                        .build(),
                ));
            }
            if part_count > 1 {
                rows.push(menu_row_view(
                    button("Delete Part")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::TRASH)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.close_part_context_menu();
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
                        .build(),
                ));
            }
        }

        if !is_simple {
            rows.push(divider().build());
            rows.push(
                hstack([
                    Tooltip::new("Export only this part as a standalone NanoEngineer-1 .mmp file")
                        .trigger(
                            button("Export .mmp")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::EXPORT)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.close_part_context_menu();
                                    ui.export_part_via_dialog(part_id, false, &state);
                                }))
                                .build()
                                .key("ctx-export-part-mmp-btn")
                                .with_style(|s| s.flex(1.0)),
                        )
                        .build()
                        .with_style(|s| s.flex(1.0)),
                    Tooltip::new(
                        "Export only this part as a standalone bond-preserving Tripos .mol2 file",
                    )
                    .trigger(
                        button("Export .mol2")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::EXPORT)
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                ui.close_part_context_menu();
                                ui.export_part_via_dialog(part_id, true, &state);
                            }))
                            .build()
                            .key("ctx-export-part-mol2-btn")
                            .with_style(|s| s.flex(1.0)),
                    )
                    .build()
                    .with_style(|s| s.flex(1.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
        }

        vstack(rows)
            .gap(Space::Px(2.0))
            .padding(Space::Xs)
            .build()
            .key("viewport-part-context-menu")
            .with_style(move |s| {
                s.width(220.0)
                    .background(tc.surface.with_alpha(0.97))
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Md)
            })
    })
}

/// Builds the root-mounted `OverlayRegistration::ContextMenu` anchor for the unified
/// Part Context Menu (automatic window edge-flipping, outside-click & Escape dismissal).
pub fn build_part_context_menu_anchor(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    let content: Rc<dyn Fn() -> View> = Rc::new(clone!([state, ui], move || {
        build_part_context_menu_card(&state, &ui)
    }));
    let registration = OverlayRegistration::ContextMenu(ContextMenuRegistration::new(
        ui.part_context_menu_open.clone(),
        ui.part_context_menu_pos.clone(),
        content,
    ));
    View::new()
        .key("eutactic-part-context-menu-anchor")
        .with_style(|s| {
            s.position(Position::Absolute)
                .left(0.0)
                .top(0.0)
                .width(0.0)
                .height(0.0)
        })
        .user_data(registration)
}

#[cfg(all(test, feature = "headless"))]
mod tests {
    use super::*;
    use crate::theme::LatticeTheme;
    use lumina::ViewTree;

    #[test]
    fn context_menu_unpaired_buttons_are_left_aligned() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.open_part_context_menu(1, 100.0, 100.0);

        let card = build_part_context_menu_card(&state, &ui);
        let mut tree = ViewTree::new(card).expect("context menu tree");
        tree.compute_layout(600.0, 600.0)
            .expect("context menu layout");

        for key in [
            "ctx-toggle-vis-btn",
            "ctx-isolate-part-btn",
            "ctx-focus-part-btn",
            "ctx-rotary-motor-btn",
            "ctx-linear-actuator-btn",
            "ctx-anchor-all-btn",
            "ctx-lock-carbons-btn",
        ] {
            let id = tree
                .find_view_by_key(key)
                .unwrap_or_else(|| panic!("missing menu row {key}"));
            let view = tree.view_at(id).expect("menu row view");
            assert_eq!(
                view.get_style().justify_content,
                JustifyContent::Start,
                "unpaired context menu button `{key}` must be left-aligned"
            );
        }
    }
}

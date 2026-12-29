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

use crate::clock_overlay::format_sim_clock;
use crate::icons;
use crate::renderer::{TransformGizmoMode, ViewportLens};
use crate::state::{PartAnchorMode, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};

/// Builds the bottom-left floating **Simulation Clock HUD** (`0.00 fs` / `12.00 ps`) whenever
/// `Simulate` mode or a multi-frame `Trajectory` is active.
pub fn build_viewport_sim_clock_hud(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "viewport-sim-clock-hud",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _hud = ui.hud_rev.get();
            let _dark = ui.dark_mode.get();
            let (visible, time_fs, is_running, has_lens_legend) = {
                let st = state.borrow();
                let lens_shown = st.view.lens != ViewportLens::ElementCpk;
                if st.active_mode == WorkbenchMode::Simulate
                    && let Some(ref tel) = st.machine_telemetry
                {
                    (true, tel.time_ps * 1_000.0, st.machine_playing, lens_shown)
                } else if let Some(ref traj) = st.trajectory
                    && traj.frames.len() > 1
                {
                    let step = traj
                        .frames
                        .get(st.traj_frame)
                        .map_or(st.traj_frame as u64, |fr| fr.step);
                    (true, (step as f64) * 0.5, st.traj_playing, lens_shown)
                } else {
                    (false, 0.0, false, lens_shown)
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
                hstack([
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
                ])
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
            let (visible, pid, part_name, has_rotary, has_linear, anchor_mode, is_busy) = {
                let st = state.borrow();
                let show = st.active_mode == WorkbenchMode::Simulate && !st.factory_scene_mounted;
                let pid = st
                    .selected_part
                    .or_else(|| st.assembly.parts.first().map(|p| p.id));
                let Some(pid) = pid else {
                    return View::new().key("viewport-sim-gizmo-hidden");
                };
                let name = st.assembly.part_name(pid).to_string();
                (
                    show,
                    pid,
                    name,
                    st.part_has_rotary_motor(pid),
                    st.part_has_linear_actuator(pid),
                    st.part_anchor_mode(pid),
                    st.worker.is_busy(),
                )
            };
            if !visible {
                return View::new().key("viewport-sim-gizmo-hidden");
            }

            let tc = ThemeContext::current_theme().colors().clone();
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

                hstack([rotary_btn, linear_btn, anchor_btn, c_lock_btn])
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
                anchor_mode,
                has_rotary,
                has_linear,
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
                    st.part_anchor_mode(part_id),
                    st.part_has_rotary_motor(part_id),
                    st.part_has_linear_actuator(part_id),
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

                rows.push(divider().build());
                rows.push(
                    button(if has_rotary {
                        "Remove Rotary Motor"
                    } else {
                        "Attach Rotary Motor"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::ROTATE_CW)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.part_context_menu.set(None);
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
                    .key("ctx-rotary-motor-btn")
                    .fill_width(),
                );
                rows.push(
                    button(if has_linear {
                        "Remove Linear Actuator"
                    } else {
                        "Attach Linear Actuator"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::SLIDE_ARROW)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.part_context_menu.set(None);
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
                    .key("ctx-linear-actuator-btn")
                    .fill_width(),
                );
                let is_anchored = anchor_mode == PartAnchorMode::AllAtoms;
                let is_c_locked = anchor_mode == PartAnchorMode::CarbonBackboneOnly;
                rows.push(
                    button(if is_anchored {
                        "Unfreeze Anchor"
                    } else {
                        "Freeze Anchor (All Atoms)"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::PIN)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.part_context_menu.set(None);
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
                    .key("ctx-anchor-all-btn")
                    .fill_width(),
                );
                rows.push(
                    button(if is_c_locked {
                        "Unlock Carbon Skeleton"
                    } else {
                        "Lock Carbons Only (H Mobile)"
                    })
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::LOCK)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        ui.part_context_menu.set(None);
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
                    .key("ctx-lock-carbons-btn")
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

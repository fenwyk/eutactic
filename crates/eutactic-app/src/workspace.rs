//! Top-level Lattice workbench shell (`lumina-ui` + `wgpu 31` `foreign_viewport`)
//! plus headless `ViewTree::compute_layout` regression tests.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use eutactic_cad::PresetKind;
use lumina::{
    AlignItems, CursorStyle, EventResult, ForeignTextureId, JustifyContent, Key, KeyEvent,
    Overflow, Position, Role, Space, View, clone,
};
use lumina_ui::Alignment;
use lumina_ui::component;
use lumina_ui::layout::{columns, divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{ToastLayerExt, Tooltip};
use lumina_ui::prelude::*;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, ToolbarItem, button, icon, icon_button, interactive_surface,
    scroll_view, segmented_control_controlled, select_with_state, split_view, status_bar, toolbar,
    with_control_size,
};
use web_time::Instant;

use crate::camera::OrbitCamera;
use crate::command_palette::build_command_palette_modal;
use crate::drc_panel::build_drc_drawer;
use crate::export_dialog::build_export_modal;
use crate::freehand_author::{
    build_viewport_authoring_subbar, build_viewport_empty_canvas_hint,
    build_viewport_marquee_overlay,
};
use crate::icons;
use crate::inspector::build_inspector_pane;
use crate::new_machine_dialog::build_new_machine_modal;
use crate::playbook_hud::build_guided_playbook_hud;
use crate::preferences::WorkspaceProfile;
use crate::prefs_dialog::build_preferences_modal;
use crate::renderer::{RenderStyle, TransformGizmoMode, ViewportLens};
use crate::roundtrip_dialog::build_roundtrip_modal;
use crate::shortcuts_dialog::build_shortcuts_modal;
use crate::state::{LengthUnit, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};
use crate::studio_dialog::build_studio_capture_modal;
use crate::unit_cell_dialog::build_unit_cell_modal;
use crate::viewport_hud::{
    build_part_context_menu_anchor, build_viewport_lens_legend_hud, build_viewport_sim_clock_hud,
    build_viewport_simulate_gizmo_chip,
};

const PRESET_LABELS: &[&str] = &[
    PresetKind::HeteroatomicBearing.display_name(),
    PresetKind::SleeveBearing.display_name(),
    PresetKind::TelescopingStrut.display_name(),
    PresetKind::StewartArm.display_name(),
    PresetKind::PlanetaryReducer.display_name(),
    PresetKind::OrthogonalGears.display_name(),
    PresetKind::StewartWorkstation.display_name(),
    PresetKind::ReactiveSubbox.display_name(),
    PresetKind::Diamond100Seed.display_name(),
    PresetKind::Pdk0Interlock.display_name(),
    PresetKind::Pdk1Rotary.display_name(),
    PresetKind::FlexureHinge.display_name(),
    PresetKind::InvoluteGear.display_name(),
    PresetKind::ConcaveChannel.display_name(),
    PresetKind::MillionAtomBenchmark.display_name(),
];

const STYLE_LABELS: &[&str] = &[
    RenderStyle::SpaceFilling.display_name(),
    RenderStyle::BallAndStick.display_name(),
    RenderStyle::CovalentLattice.display_name(),
];

const LENS_LABELS: &[&str] = &[
    ViewportLens::ElementCpk.display_name(),
    ViewportLens::Subassembly.display_name(),
    ViewportLens::ClearanceMap.display_name(),
    ViewportLens::AtomicDrc.display_name(),
    ViewportLens::StrainEnergy.display_name(),
    ViewportLens::ResidualForce.display_name(),
    ViewportLens::AtomicDfm.display_name(),
    ViewportLens::SubboxCoupling.display_name(),
    ViewportLens::RelaxedDrift.display_name(),
    ViewportLens::SurfaceCharge.display_name(),
];

/// Builds the full workbench shell. Kept pure so headless layout tests verify the exact
/// production view hierarchy across desktop, narrow, light/dark, and stressed modal states.
pub fn build_workbench_shell(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    viewport_view: View,
) -> View {
    let _dark = ui.dark_mode.get();
    let _ui_size = ui.ui_size.get();
    let _profile = ui.workspace_profile.get();
    let is_drawer_open = ui.drawer_open.get();
    let _scene_rev = ui.scene_rev.get();

    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let top_bar = build_studio_toolbar(state, ui);
    let left_tree = build_assembly_tree(state, ui);
    let right_insp = component(
        "eutactic-inspector-pane",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let _ui_size = ui.ui_size.get();
            build_inspector_pane(&state, &ui)
        }),
    )
    .with_style(|s| s.width_percent(100.0).height_percent(100.0).min_width(0.0));

    let overlay_chip = build_viewport_overlay_chip(state, ui);
    let gizmo_chip = build_viewport_transform_gizmo_chip(state, ui);
    let sim_gizmo_chip = build_viewport_simulate_gizmo_chip(state, ui);
    let authoring_subbar = build_viewport_authoring_subbar(state, ui);
    let marquee_overlay = build_viewport_marquee_overlay(state, ui);
    let empty_canvas_hint = build_viewport_empty_canvas_hint(state, ui);
    let lens_legend = build_viewport_lens_legend_hud(state, ui);
    let sim_clock_hud = build_viewport_sim_clock_hud(state, ui);
    let guided_playbook = build_guided_playbook_hud(state, ui);
    let radial_wheel = crate::radial_wheel::build_viewport_radial_wheel(state, ui);
    let center_host = View::new()
        .key("eutactic-viewport-host")
        .role(Role::Main)
        .label("3D Atomic Viewport")
        .with_style(|s| {
            s.position(Position::Relative)
                .column()
                .flex(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .children(vec![
            viewport_view,
            marquee_overlay,
            empty_canvas_hint,
            gizmo_chip,
            sim_gizmo_chip,
            authoring_subbar,
            overlay_chip,
            lens_legend,
            sim_clock_hud,
            guided_playbook,
            radial_wheel,
        ]);

    let center_and_right = split_view(center_host, right_insp)
        .key("eutactic-right-split")
        .ratio(&ui.right_split)
        .min_first(320.0)
        .min_second(240.0)
        .divider_width(1.0)
        .build()
        .with_style(|s| s.flex(1.0).min_width(0.0).min_height(0.0));

    let main_split = split_view(left_tree, center_and_right)
        .key("eutactic-left-split")
        .ratio(&ui.left_split)
        .min_first(180.0)
        .min_second(560.0)
        .divider_width(1.0)
        .build()
        .with_style(|s| s.flex(1.0).min_width(0.0).min_height(0.0));

    let main_row = columns([main_split])
        .gap(Space::Px(0.0))
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        });

    // Persistent vertical SplitView with `.second_size` + `.second_collapsed` so the bottom
    // analysis drawer spring-animates open/closed and supports drag-resizing while the 3D
    // viewport resizes smoothly alongside it (matching `steric`).
    let drawer_comp = component(
        "eutactic-drawer",
        clone!([state, ui], move || {
            if !ui.drawer_open.get() {
                let surface = ThemeContext::current_theme().colors().surface;
                return View::new()
                    .key("eutactic-drawer-closed")
                    .with_style(move |s| {
                        s.background(surface)
                            .width_percent(100.0)
                            .height_percent(100.0)
                    });
            }
            build_drc_drawer(&state, &ui)
        }),
    );

    let workspace_body = split_view(main_row, drawer_comp)
        .key("eutactic-drawer-split")
        .vertical()
        .second_size(&ui.drawer_height)
        .second_collapsed(!is_drawer_open)
        .min_first(220.0)
        .min_second(160.0)
        .max_second(440.0)
        .divider_width(1.0)
        .build()
        .with_style(|s| s.flex_grow(1.0).min_width(0.0).min_height(0.0))
        .fill_width();

    let shell_children = vec![
        top_bar,
        divider().build(),
        workspace_body,
        divider().build(),
        build_status_bar(state, ui),
    ];

    let root = vstack(shell_children)
        .gap(Space::Px(0.0))
        .build()
        .with_style(move |s| s.background(tc.background).fill())
        .toasts(&ui.toasts);

    let file_drop_overlay = build_file_drop_overlay(ui);
    let part_ctx_anchor = build_part_context_menu_anchor(state, ui);
    let modal = build_command_palette_modal(state, ui)
        .or_else(|| build_new_machine_modal(state, ui))
        .or_else(|| build_unit_cell_modal(state, ui))
        .or_else(|| build_roundtrip_modal(state, ui))
        .or_else(|| build_studio_capture_modal(state, ui))
        .or_else(|| build_export_modal(state, ui))
        .or_else(|| build_preferences_modal(state, ui))
        .or_else(|| build_shortcuts_modal(ui));
    let mut layers = vec![root, part_ctx_anchor, file_drop_overlay];
    if let Some(modal) = modal {
        layers.push(modal);
    }
    View::new()
        .with_style(|s| s.position(Position::Relative).fill())
        .children(layers)
}

/// Floating full-window drop target overlay displayed while dragging a file over the desktop window.
fn build_file_drop_overlay(ui: &WorkbenchUi) -> View {
    component(
        "eutactic-file-drop-overlay",
        clone!([ui], move || {
            let Some(filename) = ui.file_drop_hover.get() else {
                return View::new().with_style(|s| {
                    s.position(Position::Absolute)
                        .left(0.0)
                        .top(0.0)
                        .width(0.0)
                        .height(0.0)
                        .pointer_events(false)
                });
            };
            let _dark = ui.dark_mode.get();
            let theme = ThemeContext::current_theme();
            let tc = theme.colors();
            let header = hstack(vec![
                icon(icons::UPLOAD)
                    .size(crate::theme::scaled_px(20.0))
                    .color(tc.primary)
                    .build(),
                label(format!("Drop to open {filename}"))
                    .subheading()
                    .color(tc.text)
                    .build(),
            ])
            .gap(Space::Sm)
            .build()
            .with_style(|s| s.pointer_events(false));

            let card = vstack(vec![
                header,
                label(
                    "Structures (.pdb, .mmp, .xyz, .mol2, .data) · Recipes (.eutactic.toml) · Projects (.eutactic) · Trajectories · Weights",
                )
                .caption()
                .secondary()
                .build(),
            ])
            .gap(Space::Xs)
            .build()
            .key("eutactic-file-drop-card")
            .with_style(move |s| {
                s.background(tc.surface_elevated)
                    .border(2.0, tc.primary)
                    .corner_radius(Radius::Lg)
                    .padding_vh(Space::Lg, Space::Xl)
                    .min_width(320.0)
                    .align(AlignItems::Center)
                    .pointer_events(false)
            });

            View::new()
                .with_style(move |s| {
                    s.position(Position::Absolute)
                        .left(0.0)
                        .top(0.0)
                        .width_percent(100.0)
                        .height_percent(100.0)
                        .z_index(120.0)
                        .background(tc.primary.with_alpha(0.08))
                        .border(2.0, tc.primary.with_alpha(0.75))
                        .justify(JustifyContent::Center)
                        .align(AlignItems::Center)
                        .pointer_events(false)
                })
                .child(card)
        }),
    )
}

/// Builds the interactive 3D `foreign_viewport` hosting `AtomicRenderer`.
pub fn build_3d_viewport(
    vp_id: Option<ForeignTextureId>,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    foreign_updater: lumina_ui::ForeignTextureUpdater,
) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    if let Some(id) = vp_id {
        foreign_viewport(id)
            .key("eutactic-3d-viewport")
            .label("Eutactic 3D Atomic Assembly Viewport")
            .flex_grow(1.0)
            .min_size(240.0, 240.0)
            .cursor(CursorStyle::Grab)
            .on_input(clone!(
                [state, ui, foreign_updater],
                move |event| match event {
                    ViewportEvent::Resize(e) => {
                        let mut st = state.borrow_mut();
                        let w = e.physical_width.max(64);
                        let h = e.physical_height.max(64);
                        if let Some(r) = st.renderer.as_mut()
                            && let Some(new_view) = r.resize(w, h)
                        {
                            foreign_updater.update(id, Arc::new(new_view));
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::PointerDown(e) => {
                        if ui.is_part_context_menu_open() {
                            ui.close_part_context_menu();
                        }
                        if ui.is_radial_wheel_open() {
                            ui.close_radial_wheel();
                        }
                        let mut st = state.borrow_mut();
                        st.pointer_down = true;
                        st.right_button_down = (e.buttons_down & 2) != 0;
                        st.pan_mode = e.modifiers.shift || st.right_button_down;
                        st.last_pos = [e.local_x, e.local_y];
                        st.last_pointer_local = Some([e.local_x, e.local_y]);
                        if e.view_width > 0.0 && e.view_height > 0.0 {
                            st.viewport_logical_size = [e.view_width, e.view_height];
                            st.last_hover_uv =
                                Some([e.local_x / e.view_width, e.local_y / e.view_height]);
                        }
                        st.clear_zoom_anchor();
                        st.drag_distance = 0.0;
                        if (e.buttons_down & 1) != 0 && e.view_width > 0.0 && e.view_height > 0.0 {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            if st.try_begin_authoring_drag(
                                u,
                                v,
                                e.local_x,
                                e.local_y,
                                e.modifiers.shift,
                            ) {
                                drop(st);
                                ui.bump_hud();
                                return EventResult::ConsumeAndCapture;
                            }
                            if !e.modifiers.shift {
                                if st.try_begin_sculpt_drag(u, v) {
                                    drop(st);
                                    ui.bump_scene();
                                    return EventResult::ConsumeAndCapture;
                                }
                                if st.try_begin_gizmo_drag(u, v) {
                                    drop(st);
                                    ui.bump_scene();
                                    return EventResult::ConsumeAndCapture;
                                }
                            }
                        }
                        EventResult::ConsumeAndCapture
                    }
                    ViewportEvent::PointerMove(e) => {
                        let mut st = state.borrow_mut();
                        st.last_pointer_local = Some([e.local_x, e.local_y]);
                        if e.view_width > 0.0 && e.view_height > 0.0 {
                            st.viewport_logical_size = [e.view_width, e.view_height];
                            st.last_hover_uv =
                                Some([e.local_x / e.view_width, e.local_y / e.view_height]);
                        }
                        if (st.authoring.marquee_dragging
                            || st.authoring.shape_dragging
                            || st.authoring.shape_sketching
                            || st.authoring.draw_drag_from_atom.is_some())
                            && e.buttons_down != 0
                        {
                            let dx = e.local_x - st.last_pos[0];
                            let dy = e.local_y - st.last_pos[1];
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            if e.view_width > 0.0 && e.view_height > 0.0 {
                                let u = e.local_x / e.view_width;
                                let v = e.local_y / e.view_height;
                                if st.update_authoring_drag(u, v, e.local_x, e.local_y, dx) {
                                    drop(st);
                                    ui.bump_hud();
                                    return EventResult::Consume;
                                }
                            }
                        }
                        if st.sculpt_dragging && e.buttons_down != 0 {
                            let dx = e.local_x - st.last_pos[0];
                            let dy = e.local_y - st.last_pos[1];
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            if e.view_width > 0.0 && e.view_height > 0.0 {
                                let u = e.local_x / e.view_width;
                                let v = e.local_y / e.view_height;
                                st.update_sculpt_drag(u, v);
                                drop(st);
                                ui.bump_hud();
                                return EventResult::Consume;
                            }
                        }
                        if st.gizmo_dragging && e.buttons_down != 0 {
                            let dx = e.local_x - st.last_pos[0];
                            let dy = e.local_y - st.last_pos[1];
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            if e.view_width > 0.0 && e.view_height > 0.0 {
                                let u = e.local_x / e.view_width;
                                let v = e.local_y / e.view_height;
                                st.update_gizmo_drag(u, v, dx);
                                drop(st);
                                ui.bump_hud();
                                return EventResult::Consume;
                            }
                        }
                        if st.pointer_down && e.buttons_down != 0 {
                            let dx = e.local_x - st.last_pos[0];
                            let dy = e.local_y - st.last_pos[1];
                            st.drag_distance += dx.hypot(dy);
                            st.last_pos = [e.local_x, e.local_y];
                            st.clear_zoom_anchor();
                            let pan = st.pan_mode || e.modifiers.shift;
                            if let Some(r) = st.renderer.as_mut() {
                                if pan {
                                    r.camera.pan(dx, dy, e.view_height.max(1.0));
                                } else {
                                    r.camera.orbit(dx, dy);
                                }
                            }
                        } else if !st.gizmo_dragging
                            && !st.pointer_down
                            && e.buttons_down == 0
                            && e.view_width > 0.0
                            && e.view_height > 0.0
                        {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            if st.update_authoring_hover(u, v) || st.update_gizmo_hover(u, v) {
                                drop(st);
                                ui.bump_hud();
                                return EventResult::Consume;
                            }
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::PointerUp(e) => {
                        let mut st = state.borrow_mut();
                        let authoring_active = st.authoring.marquee_dragging
                            || st.authoring.shape_dragging
                            || st.authoring.shape_sketching
                            || st.authoring.draw_drag_from_atom.is_some()
                            || (st.transform_gizmo_mode == TransformGizmoMode::Draw
                                && !st.right_button_down
                                && st.drag_distance < 5.0);
                        if authoring_active && e.view_width > 0.0 && e.view_height > 0.0 {
                            let was_click = st.drag_distance < 5.0;
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            let now = Instant::now();
                            let click_pos = [e.local_x, e.local_y];
                            let is_double_click = was_click
                                && st.last_left_click.is_some_and(|(prev_t, prev_p)| {
                                    now.saturating_duration_since(prev_t)
                                        <= std::time::Duration::from_millis(380)
                                        && (click_pos[0] - prev_p[0])
                                            .hypot(click_pos[1] - prev_p[1])
                                            <= 6.0
                                });
                            st.last_left_click = if was_click && !is_double_click {
                                Some((now, click_pos))
                            } else {
                                None
                            };
                            st.pointer_down = false;
                            st.right_button_down = false;
                            if let Some(msg) = st.finish_authoring_interaction(
                                u,
                                v,
                                was_click,
                                is_double_click,
                                e.modifiers.alt,
                            ) {
                                drop(st);
                                let _ = ui.toasts.info(msg);
                                ui.bump_scene();
                                return EventResult::Consume;
                            }
                        }
                        if st.sculpt_dragging {
                            let was_click_only = st.drag_distance < 4.0;
                            st.pointer_down = false;
                            let committed = st.finish_sculpt_drag();
                            if !was_click_only {
                                drop(st);
                                if let Some(desc) = committed {
                                    let _ = ui.toasts.success(desc);
                                }
                                ui.bump_scene();
                                return EventResult::Consume;
                            }
                            drop(st);
                            ui.bump_scene();
                            return EventResult::Consume;
                        }
                        if st.gizmo_dragging {
                            let was_click_only = st.drag_distance < 5.0;
                            st.pointer_down = false;
                            let committed = st.finish_gizmo_drag();
                            if !was_click_only {
                                drop(st);
                                if let Some((desc, toml_opt)) = committed {
                                    if let Some(toml) = toml_opt {
                                        ui.sync_recipe_editor_text(&toml);
                                    }
                                    let _ = ui.toasts.success(desc);
                                }
                                ui.bump_scene();
                                return EventResult::Consume;
                            }
                            // Plain click without dragging falls through to 3D atom/part selection!
                            st.pointer_down = true;
                        }
                        let was_click = st.pointer_down && st.drag_distance < 5.0;
                        let was_right = st.right_button_down;
                        st.pointer_down = false;
                        st.right_button_down = false;
                        if was_click && e.view_width > 0.0 && e.view_height > 0.0 {
                            let u = e.local_x / e.view_width;
                            let v = e.local_y / e.view_height;
                            let view_settings = st.view;
                            let picked = st
                                .renderer
                                .as_ref()
                                .and_then(|r| r.pick_atom_at_uv(u, v, view_settings));
                            if was_right {
                                if let Some(atom_idx) = picked
                                    && let Some(atom) = st.assembly.atoms.get(atom_idx)
                                {
                                    let pid = atom.part_id;
                                    st.selected_part = Some(pid);
                                    ui.sync_selected_part_inputs(&st);
                                    drop(st);
                                    ui.sync_chemistry_preview(&state);
                                    ui.open_part_context_menu(pid, e.x, e.y);
                                    ui.bump_scene();
                                } else if ui.workspace_profile.get_untracked().is_simple()
                                    && st.active_mode == WorkbenchMode::Design
                                    && !st.factory_scene_mounted
                                {
                                    st.viewport_logical_size = [e.view_width, e.view_height];
                                    let pos = (e.local_x, e.local_y);
                                    drop(st);
                                    ui.open_radial_wheel(Some(pos));
                                }
                                return EventResult::Consume;
                            }
                            let extend_caliper = picked.is_some()
                                && (e.modifiers.shift || ui.caliper_mode.get_untracked())
                                || (picked.is_none() && e.modifiers.shift);
                            let now = Instant::now();
                            let click_pos = [e.local_x, e.local_y];
                            let allow_dbl_focus = !extend_caliper
                                && !ui.caliper_mode.get_untracked()
                                && st.transform_gizmo_mode != TransformGizmoMode::Sculpt;
                            let is_double_click = allow_dbl_focus
                                && st.last_left_click.is_some_and(|(prev_t, prev_p)| {
                                    now.saturating_duration_since(prev_t)
                                        <= std::time::Duration::from_millis(380)
                                        && (click_pos[0] - prev_p[0])
                                            .hypot(click_pos[1] - prev_p[1])
                                            <= 6.0
                                });
                            if is_double_click {
                                st.last_left_click = None;
                                st.focus_double_click_at_uv(u, v, picked);
                            } else if allow_dbl_focus {
                                st.last_left_click = Some((now, click_pos));
                            } else {
                                st.last_left_click = None;
                            }
                            st.select_atom_for_caliper(picked, extend_caliper);
                            let picked_elem_idx = picked.and_then(|idx| {
                                let el = st.assembly.atoms.get(idx)?.element;
                                eutactic_core::Element::ALL
                                    .iter()
                                    .position(|&cand| cand == el)
                            });
                            if !extend_caliper && picked.is_some() {
                                ui.sync_selected_part_inputs(&st);
                            }
                            drop(st);
                            if !extend_caliper && picked.is_some() {
                                ui.sync_chemistry_preview(&state);
                            }
                            if let Some(el_idx) = picked_elem_idx {
                                ui.transmute_select.selected_signal().set(Some(el_idx));
                            }
                            if is_double_click {
                                ui.bump_view_span();
                            }
                            ui.bump_scene();
                        }
                        EventResult::Consume
                    }
                    ViewportEvent::Scroll(e) => {
                        let factor = OrbitCamera::scroll_zoom_factor(e.scroll_up_amount());
                        state.borrow_mut().zoom_viewport_at_cursor(factor);
                        ui.bump_view_span();
                        EventResult::Consume
                    }
                    ViewportEvent::Magnify(e) => {
                        let factor = OrbitCamera::pinch_zoom_factor(e.delta);
                        state.borrow_mut().zoom_viewport_at_cursor(factor);
                        ui.bump_view_span();
                        EventResult::Consume
                    }
                    ViewportEvent::KeyDown(e) => {
                        let KeyEvent::Down { key, modifiers } = e else {
                            return EventResult::Propagate;
                        };
                        if modifiers.ctrl || modifiers.meta || modifiers.alt {
                            return EventResult::Propagate;
                        }
                        match key {
                            Key::Left | Key::Right | Key::Up | Key::Down => {
                                let (dx, dy) = match key {
                                    Key::Left => (-28.0_f32, 0.0_f32),
                                    Key::Right => (28.0_f32, 0.0_f32),
                                    Key::Up => (0.0_f32, -28.0_f32),
                                    Key::Down => (0.0_f32, 28.0_f32),
                                    _ => (0.0, 0.0),
                                };
                                let mut st = state.borrow_mut();
                                st.clear_zoom_anchor();
                                if let Some(r) = st.renderer.as_mut() {
                                    if modifiers.shift {
                                        r.camera.pan(dx, dy, 600.0);
                                    } else {
                                        r.camera.orbit(dx, dy);
                                    }
                                }
                                EventResult::Consume
                            }
                            Key::Equal | Key::Plus => {
                                state.borrow_mut().zoom_viewport_at_cursor(0.86);
                                ui.bump_view_span();
                                EventResult::Consume
                            }
                            Key::Minus => {
                                state.borrow_mut().zoom_viewport_at_cursor(1.16);
                                ui.bump_view_span();
                                EventResult::Consume
                            }
                            Key::Home => {
                                ui.fit_camera(&state);
                                EventResult::Consume
                            }
                            _ => EventResult::Propagate,
                        }
                    }
                    _ => EventResult::Propagate,
                }
            ))
            .build()
    } else {
        View::new()
            .key("eutactic-viewport-placeholder")
            .with_style(move |s| {
                s.background(tc.background)
                    .flex_grow(1.0)
                    .min_width(240.0)
                    .min_height(240.0)
                    .align(AlignItems::Center)
                    .justify(lumina::JustifyContent::Center)
            })
            .child(
                label("Initializing 3D Atomic Viewport…")
                    .secondary()
                    .build(),
            )
    }
}

fn truncate_toolbar_label(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed = head.trim_end();
        format!("{trimmed}…")
    } else {
        head
    }
}

/// Compact floating Lattice chip anchored at the top-left corner of the 3D viewport
/// toggling the 3D Part Transform Gizmo (`Move` / `Rotate`) and displaying live Minimum
/// Inter-Part Clearance (`Å`) while dragging a part at 60–120 fps.
fn build_viewport_transform_gizmo_chip(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-transform-gizmo-host",
        clone!([state, ui], move || {
            let theme = ThemeContext::current_theme();
            let tc = theme.colors().clone();
            let inset = theme.spacing().sm;
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let (mode, visible, can_snap, is_busy, sel_pid_opt) = {
                let st = state.borrow();
                let pid_opt = st
                    .selected_part
                    .or_else(|| (st.assembly.parts.len() == 1).then(|| st.assembly.parts[0].id));
                (
                    st.transform_gizmo_mode,
                    st.active_mode == WorkbenchMode::Design && !st.factory_scene_mounted,
                    st.active_recipe.is_some() && st.assembly.parts.len() > 1 && pid_opt.is_some(),
                    st.worker.is_busy(),
                    pid_opt,
                )
            };
            if !visible {
                return View::new().key("viewport-transform-gizmo-hidden");
            }

            let state = &state;
            let ui = &ui;
            with_control_size(ControlSize::Small, || {
                let move_on = mode == crate::renderer::TransformGizmoMode::Translate;
                let rot_on = mode == crate::renderer::TransformGizmoMode::Rotate;
                let active_tool_idx = match mode {
                    crate::renderer::TransformGizmoMode::Off => 0,
                    crate::renderer::TransformGizmoMode::Draw => 1,
                    crate::renderer::TransformGizmoMode::ShapeFill => 2,
                    crate::renderer::TransformGizmoMode::BoxSelect => 3,
                    crate::renderer::TransformGizmoMode::Sculpt => 4,
                    crate::renderer::TransformGizmoMode::Translate => 5,
                    crate::renderer::TransformGizmoMode::Rotate => 6,
                };
                let _actions_rev = ui.actions.revision().get();
                let tool_labels = [
                    crate::keybindings::label_with_shortcut(
                        "Orbit / Pick",
                        &ui.actions,
                        crate::keybindings::APP_DISMISS,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "Freehand Draw",
                        &ui.actions,
                        crate::keybindings::TOOL_DRAW,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "3D Box / Shape Fill",
                        &ui.actions,
                        crate::keybindings::TOOL_SHAPE_FILL,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "Box Select",
                        &ui.actions,
                        crate::keybindings::TOOL_BOX_SELECT,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "Sculpt Atoms",
                        &ui.actions,
                        crate::keybindings::TOOL_SCULPT,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "Move Part",
                        &ui.actions,
                        crate::keybindings::TOOL_MOVE,
                    ),
                    crate::keybindings::label_with_shortcut(
                        "Rotate Part",
                        &ui.actions,
                        crate::keybindings::TOOL_ROTATE,
                    ),
                ];
                let tool_label_refs: Vec<&str> = tool_labels.iter().map(String::as_str).collect();
                let tool_seg = segmented_control_controlled(
                    &tool_label_refs,
                    Some(active_tool_idx),
                    clone!([state, ui], move |idx| {
                        let next = match idx {
                            1 => crate::renderer::TransformGizmoMode::Draw,
                            2 => crate::renderer::TransformGizmoMode::ShapeFill,
                            3 => crate::renderer::TransformGizmoMode::BoxSelect,
                            4 => crate::renderer::TransformGizmoMode::Sculpt,
                            5 => crate::renderer::TransformGizmoMode::Translate,
                            6 => crate::renderer::TransformGizmoMode::Rotate,
                            _ => crate::renderer::TransformGizmoMode::Off,
                        };
                        state.borrow_mut().activate_transform_gizmo_mode(next);
                        ui.bump_scene();
                    }),
                )
                .icons([
                    icons::POINTER,
                    icons::PENCIL_DRAW,
                    icons::BOX_SHAPE,
                    icons::MARQUEE_SELECT,
                    icons::SCULPT,
                    icons::AXIS,
                    icons::ROTATE_CW,
                ])
                .icon_only(true)
                .tooltip_placement(Alignment::Bottom)
                .key("viewport-gizmo-segmented")
                .label("3D viewport tool")
                .build()
                .no_shrink();

                let mut items = vec![tool_seg];

                if ui.workspace_profile.get().is_simple() {
                    let wheel_open = ui.radial_wheel_open.get();
                    let wheel_btn = Tooltip::new(
                        "Open the 8-spoke Radial Tool Wheel (or right-click empty viewport space / press Space)",
                    )
                    .trigger(
                        button("Wheel")
                            .variant(if wheel_open {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Ghost
                            })
                            .icon(icons::RADIAL_WHEEL)
                            .active(wheel_open)
                            .on_click(clone!([ui], move || {
                                ui.toggle_radial_wheel(None);
                            }))
                            .build()
                            .key("viewport-radial-wheel-btn")
                            .no_shrink(),
                    )
                    .build();
                    items.push(wheel_btn);
                }

                if let (true, Some(sel_pid)) = (can_snap && (move_on || rot_on), sel_pid_opt) {
                    let snap_unit = state.borrow().length_unit;
                    let snap_btn = Tooltip::new(format!(
                        "Snap selected part along exact closest-atom normal to hit {} van der Waals sliding contact",
                        snap_unit.format_angstrom(3.40)
                    ))
                    .trigger(
                        button(format!("Snap {}", snap_unit.format_angstrom(3.40)))
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::CLEARANCE_GLOW)
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                let res = state
                                    .borrow_mut()
                                    .visual_snap_part_to_clearance(sel_pid, 3.4);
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
                            .key("viewport-gizmo-snap-btn")
                            .no_shrink(),
                    )
                    .build();
                    items.push(snap_btn);
                }

                // Isolate live drag/hover/sculpt telemetry inside its own component so HUD ticks
                // never rebuild the button row or cancel Move/Rotate/Sculpt/Snap hover tooltips.
                let live_readout = component(
                    "viewport-gizmo-live-readout",
                    clone!([state, ui], move || {
                        let _hud = ui.hud_rev.get();
                        let _scene = ui.scene_rev.get();
                        let (
                            mode,
                            dragging,
                            sculpt_dragging,
                            sculpt_hud,
                            active_axis,
                            delta_a,
                            angle_deg,
                            min_clr_a,
                            unit,
                            can_snap,
                            has_part_target,
                            static_gap_a,
                        ) = {
                            let st = state.borrow();
                            let sculpt_hud = st.sculpt_last_report.as_ref().map(|r| {
                                (
                                    r.anchor_displacement_angstrom,
                                    r.patch_mobile_atoms,
                                    r.max_bond_stretch_pct,
                                    r.elapsed_ms,
                                )
                            });
                            let has_target =
                                st.selected_part.is_some() || st.assembly.parts.len() == 1;
                            (
                                st.transform_gizmo_mode,
                                st.gizmo_dragging,
                                st.sculpt_dragging,
                                sculpt_hud,
                                st.transform_gizmo_axis,
                                st.gizmo_drag_delta_a,
                                st.gizmo_drag_angle_deg,
                                st.gizmo_drag_min_clearance_a,
                                st.length_unit,
                                st.active_recipe.is_some() && st.assembly.parts.len() > 1,
                                has_target,
                                st.drc.min_inter_part_clearance_angstrom,
                            )
                        };
                        let move_on = mode == crate::renderer::TransformGizmoMode::Translate;
                        let rot_on = mode == crate::renderer::TransformGizmoMode::Rotate;
                        let sculpt_on = mode == crate::renderer::TransformGizmoMode::Sculpt;

                        with_control_size(ControlSize::Small, || {
                            let mut live_items: Vec<View> = Vec::new();
                            if (move_on || rot_on) && !has_part_target {
                                live_items.push(
                                    badge(if move_on {
                                        "Click a part to move"
                                    } else {
                                        "Click a part to rotate"
                                    })
                                    .variant(BadgeVariant::Info)
                                    .build()
                                    .key("viewport-gizmo-select-part-hint")
                                    .no_shrink(),
                                );
                            }
                            if sculpt_on {
                                if sculpt_dragging
                                    && let Some((disp_a, mobile_n, stretch_pct, step_ms)) =
                                        sculpt_hud
                                {
                                    live_items.push(
                                        label(format!(
                                            "Δ {} · {mobile_n} atoms · {step_ms:.1} ms",
                                            unit.format_angstrom(disp_a)
                                        ))
                                        .caption()
                                        .monospace()
                                        .tabular_nums()
                                        .build()
                                        .no_shrink(),
                                    );
                                    let var = if stretch_pct > 12.0 {
                                        BadgeVariant::Error
                                    } else if stretch_pct > 6.0 {
                                        BadgeVariant::Warning
                                    } else {
                                        BadgeVariant::Success
                                    };
                                    live_items.push(
                                        badge(format!("Stretch {stretch_pct:.1}%"))
                                            .variant(var)
                                            .build()
                                            .key("viewport-sculpt-hud-badge")
                                            .no_shrink(),
                                    );
                                } else {
                                    live_items.push(
                                        badge("Drag any atom · Live FIRE")
                                            .variant(BadgeVariant::Info)
                                            .build()
                                            .key("viewport-sculpt-hint-badge")
                                            .no_shrink(),
                                    );
                                }
                            }
                            if can_snap
                                && (move_on || rot_on)
                                && !dragging
                                && let Some(gap_a) = static_gap_a
                            {
                                let var = if gap_a < 2.6 {
                                    BadgeVariant::Error
                                } else if gap_a < 3.2 {
                                    BadgeVariant::Warning
                                } else if gap_a <= 3.85 {
                                    BadgeVariant::Success
                                } else {
                                    BadgeVariant::Info
                                };
                                live_items.push(
                                    badge(format!("Gap {}", unit.format_angstrom(gap_a)))
                                        .variant(var)
                                        .build()
                                        .key("viewport-gizmo-gap-badge")
                                        .no_shrink(),
                                );
                            }
                            if dragging {
                                let axis_lbl = active_axis.map_or("Axis", |a| a.label());
                                let delta_txt = match mode {
                                    crate::renderer::TransformGizmoMode::Translate => {
                                        let mag = match active_axis {
                                            Some(crate::renderer::TransformGizmoAxis::X) => {
                                                delta_a.x
                                            }
                                            Some(crate::renderer::TransformGizmoAxis::Y) => {
                                                delta_a.y
                                            }
                                            Some(crate::renderer::TransformGizmoAxis::Z) => {
                                                delta_a.z
                                            }
                                            None => delta_a.length(),
                                        };
                                        format!(
                                            "Move {axis_lbl} {}",
                                            unit.format_signed_angstrom(f64::from(mag))
                                        )
                                    }
                                    crate::renderer::TransformGizmoMode::Rotate => {
                                        let deg = match active_axis {
                                            Some(crate::renderer::TransformGizmoAxis::X) => {
                                                angle_deg.x
                                            }
                                            Some(crate::renderer::TransformGizmoAxis::Y) => {
                                                angle_deg.y
                                            }
                                            Some(crate::renderer::TransformGizmoAxis::Z) => {
                                                angle_deg.z
                                            }
                                            None => angle_deg.length(),
                                        };
                                        format!("Rotate {axis_lbl} {deg:+.1}°")
                                    }
                                    crate::renderer::TransformGizmoMode::Off
                                    | crate::renderer::TransformGizmoMode::Sculpt
                                    | crate::renderer::TransformGizmoMode::Draw
                                    | crate::renderer::TransformGizmoMode::ShapeFill
                                    | crate::renderer::TransformGizmoMode::BoxSelect => {
                                        String::new()
                                    }
                                };
                                live_items.push(
                                    label(delta_txt)
                                        .caption()
                                        .monospace()
                                        .tabular_nums()
                                        .build()
                                        .no_shrink(),
                                );
                                if let Some(gap_a) = min_clr_a {
                                    let var = if gap_a < 2.4 {
                                        BadgeVariant::Error
                                    } else if gap_a < 3.0 {
                                        BadgeVariant::Warning
                                    } else {
                                        BadgeVariant::Success
                                    };
                                    live_items.push(
                                        badge(format!("Min Gap {}", unit.format_angstrom(gap_a)))
                                            .variant(var)
                                            .build()
                                            .key("viewport-gizmo-clearance-badge")
                                            .no_shrink(),
                                    );
                                }
                            } else if let Some(axis) = active_axis {
                                let hover_lbl = match mode {
                                    crate::renderer::TransformGizmoMode::Rotate => {
                                        format!("Rotate {}", axis.label())
                                    }
                                    _ => format!("{} Axis", axis.label()),
                                };
                                live_items.push(
                                    badge(hover_lbl)
                                        .variant(BadgeVariant::Warning)
                                        .build()
                                        .key("viewport-gizmo-hover-badge")
                                        .no_shrink(),
                                );
                            }
                            if live_items.is_empty() {
                                View::new().key("viewport-gizmo-live-empty")
                            } else {
                                hstack(live_items)
                                    .gap(Space::Xs)
                                    .align(AlignItems::Center)
                                    .build()
                                    .no_shrink()
                            }
                        })
                    }),
                );
                items.push(live_readout);

                let chip = hstack(items)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .padding(Space::Px(3.0))
                    .build()
                    .key("viewport-transform-gizmo-chip")
                    .with_style(move |s| {
                        s.background(tc.surface.with_alpha(0.90))
                            .corner_radius(lumina::Radius::Sm)
                            .border(1.0, tc.border)
                    });

                View::new()
                    .with_style(move |s| s.position(Position::Absolute).top(inset).left(inset))
                    .child(chip)
            })
        }),
    )
}

/// Compact floating Lattice chip anchored at the top-right corner of the 3D viewport
/// toggling live physics overlays (Bearing Clearance Glow, Joint Drive Indicators, Reactive Markers).
fn build_viewport_overlay_chip(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors().clone();
    let inset = theme.spacing().sm;
    let (clr_on, drv_on, rxn_on, studio_on, live_pt_on, denoise_on, render_style, active_mode) = {
        let st = state.borrow();
        (
            st.view.overlay_bearing_clearance,
            st.view.overlay_joint_drives,
            st.view.overlay_reactive_events,
            st.view.studio_shadows,
            st.view.live_pathtrace,
            st.view.pathtrace_denoiser == crate::pathtracer_denoiser::DenoiserMode::Neural,
            st.view.render_style,
            st.active_mode,
        )
    };

    with_control_size(ControlSize::Small, || {
        let style_idx = match render_style {
            RenderStyle::SpaceFilling => 0,
            RenderStyle::BallAndStick => 1,
            RenderStyle::CovalentLattice => 2,
        };
        let style_seg = segmented_control_controlled(
            STYLE_LABELS,
            Some(style_idx),
            clone!([state, ui], move |idx| {
                ui.select_render_style(idx, &state);
            }),
        )
        .icons([
            icons::STYLE_VDW,
            icons::STYLE_BALL_STICK,
            icons::STYLE_LATTICE,
        ])
        .icon_only(true)
        .tooltip_placement(Alignment::Bottom)
        .key("viewport-style-segmented")
        .label("Atomic render style")
        .build()
        .no_shrink();
        let clearance_btn = Tooltip::new(
            "Bearing Clearance Glow: highlight inter-part interface atoms < 4.0 Å (emerald 3.2–3.8 Å, amber 2.6–3.2 Å, red < 2.6 Å)",
        )
        .trigger(
            button("Clearance")
                .variant(if clr_on {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(icons::CLEARANCE_GLOW)
                .active(clr_on)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.overlay_bearing_clearance = !st.view.overlay_bearing_clearance;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .key("viewport-overlay-clearance")
                .no_shrink(),
        )
        .build();

        let drives_btn = Tooltip::new(
            "Joint Drive Indicators: show 3D directional torque and thrust arrows on driven joints in Simulate",
        )
        .trigger(
            button("Drives")
                .variant(if drv_on {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(icons::ROTATE_CW)
                .active(drv_on)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.overlay_joint_drives = !st.view.overlay_joint_drives;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .key("viewport-overlay-drives")
                .no_shrink(),
        )
        .build();

        let reactive_btn = Tooltip::new(
            "Reactive Event Markers: highlight newly formed and cleaved covalent bonds during Place and Factory strokes",
        )
        .trigger(
            button("Events")
                .variant(if rxn_on {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(icons::REACTIVE)
                .active(rxn_on)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.overlay_reactive_events = !st.view.overlay_reactive_events;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .key("viewport-overlay-reactive")
                .no_shrink(),
        )
        .build();

        let studio_btn = Tooltip::new(
            "Studio Shadows: real-time 2048² analytical PCF cast shadows and studio hemisphere lighting (zero overhead when off)",
        )
        .trigger(
            button("Studio")
                .variant(if studio_on {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(icons::STUDIO_LIGHT)
                .active(studio_on)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.studio_shadows = !st.view.studio_shadows;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .key("viewport-overlay-studio")
                .no_shrink(),
        )
        .build();

        let live_pt_tip = if denoise_on {
            "Live Path-Traced GI: fast impostors while orbiting, then automatic 4–16 spp multi-bounce WGSL path tracing cleaned by the compact 79 KB neural denoiser (~100 ms on pause). Turn denoiser off in View, Preferences, or Studio Capture for raw Monte Carlo."
        } else {
            "Live Path-Traced GI (Raw Monte Carlo): fast impostors while orbiting, then unbiased progressive multi-bounce WGSL path tracing up to 64 spp on pause (neural denoiser is off)."
        };
        let live_pt_btn = Tooltip::new(live_pt_tip)
            .trigger(
                button("Path Trace")
                    .variant(if live_pt_on {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .icon(icons::SUN)
                    .active(live_pt_on)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        st.view.live_pathtrace = !st.view.live_pathtrace;
                        st.gpu_dirty = true;
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("viewport-overlay-pathtrace")
                    .no_shrink(),
            )
            .build();

        let _actions_rev = ui.actions.revision().get();
        let capture_tip = format!(
            "{}: path-traced stills, MP4/APNG turntables, keyframed camera rails & simulation video",
            crate::keybindings::label_with_shortcut(
                "Studio Capture",
                &ui.actions,
                crate::keybindings::FILE_STUDIO_CAPTURE,
            )
        );
        let capture_btn = Tooltip::new(capture_tip)
            .trigger(
                button("Capture")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::CAMERA)
                    .on_click(clone!([state, ui], move || {
                        ui.open_studio_capture_dialog(&state);
                    }))
                    .build()
                    .key("viewport-overlay-capture")
                    .no_shrink(),
            )
            .build();

        let is_simple = ui.workspace_profile.get_untracked().is_simple();
        let chip_items = if is_simple {
            vec![style_seg, studio_btn, live_pt_btn, capture_btn]
        } else {
            match active_mode {
                WorkbenchMode::Design => {
                    vec![
                        style_seg,
                        clearance_btn,
                        studio_btn,
                        live_pt_btn,
                        capture_btn,
                    ]
                }
                WorkbenchMode::Simulate => {
                    vec![
                        style_seg,
                        clearance_btn,
                        drives_btn,
                        studio_btn,
                        capture_btn,
                    ]
                }
                WorkbenchMode::Place | WorkbenchMode::Factory => {
                    vec![
                        style_seg,
                        reactive_btn,
                        studio_btn,
                        live_pt_btn,
                        capture_btn,
                    ]
                }
            }
        };

        hstack(chip_items)
            .gap(Space::Px(2.0))
            .align(AlignItems::Center)
            .padding(Space::Px(3.0))
            .build()
            .key("viewport-physics-overlays-chip")
            .with_style(move |s| {
                s.position(Position::Absolute)
                    .top(inset)
                    .right(inset)
                    .background(tc.surface.with_alpha(0.90))
                    .corner_radius(lumina::Radius::Sm)
                    .border(1.0, tc.border)
            })
    })
}

fn build_studio_toolbar(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let is_dark = ui.dark_mode.get_untracked();
    let is_drawer = ui.drawer_open.get_untracked();
    let active_mode = ui.workbench_mode.get();
    let (errors, warnings, busy_label, is_relaxed, external_label, factory_mounted, undo_n, redo_n) = {
        let st = state.borrow();
        let ext_lbl = if st.factory_scene_mounted {
            Some("Additive Nanofactory".to_string())
        } else if st.is_imported_or_standalone() {
            Some(
                st.last_import_filename
                    .clone()
                    .unwrap_or_else(|| st.assembly.name.clone()),
            )
        } else if let Some(ref rec) = st.active_recipe {
            Some(
                st.active_recipe_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| rec.name.clone()),
            )
        } else {
            None
        };
        (
            st.drc.error_count,
            st.drc.warning_count,
            st.worker.busy_label(),
            st.is_relaxed,
            ext_lbl,
            st.factory_scene_mounted,
            st.undo_stack.len(),
            st.redo_stack.len(),
        )
    };
    let is_busy = busy_label.is_some();

    with_control_size(ControlSize::Small, || {
        let active_mode_idx = match active_mode {
            WorkbenchMode::Design => 0,
            WorkbenchMode::Place => 1,
            WorkbenchMode::Simulate => 2,
            WorkbenchMode::Factory => 3,
        };
        let mode_switcher = Tooltip::new(
            "Design: CAD, parts & relaxation · Place: reactive tooltip chemistry · Simulate: motor-driven kinematics · Factory: layer-by-layer additive CAM",
        )
        .trigger(
            segmented_control_controlled(
                &["Design", "Place", "Simulate", "Factory"],
                Some(active_mode_idx),
                clone!([state, ui], move |idx| {
                    if let Some(&mode) = WorkbenchMode::ALL.get(idx) {
                        ui.set_workbench_mode(mode, &state);
                    }
                }),
            )
            .key("workbench-mode-switcher")
            .label("Workbench mode")
            .build(),
        )
        .build()
        .no_shrink();

        let placeholder_txt = external_label
            .as_deref()
            .map(|lbl| truncate_toolbar_label(lbl, 22))
            .unwrap_or_else(|| "Select preset…".to_string());
        if factory_mounted && ui.preset_select.selected_signal().get_untracked().is_some() {
            ui.preset_select.selected_signal().set(None);
        }
        let preset_picker = select_with_state(PRESET_LABELS, &ui.preset_select)
            .label("Assembly preset")
            .in_toolbar()
            .placeholder(placeholder_txt)
            .on_change(clone!([state, ui], move |idx, _| {
                if let Some(&kind) = PresetKind::ALL.get(idx) {
                    ui.select_preset(kind, &state);
                }
            }))
            .build()
            .key("toolbar-preset-select")
            .with_style(|s| s.min_width(88.0).max_width(crate::theme::scaled_px(168.0)));

        let open_recipe_btn = Tooltip::new("Open declarative assembly recipe (.toml / .json)")
            .trigger(
                icon_button(icons::FILE_CODE, "Open declarative assembly recipe")
                    .active(state.borrow().active_recipe.is_some())
                    .on_click(clone!([state, ui], move || {
                        ui.open_recipe_via_dialog(&state);
                    }))
                    .build(),
            )
            .build();

        let import_btn = Tooltip::new(
            "Import atomic structure (.xyz, .pdb, .cif, .gro, .mol, .sdf, .mol2, .mmp, LAMMPS)",
        )
        .trigger(
            icon_button(icons::UPLOAD, "Import atomic structure")
                .active(state.borrow().is_imported_or_standalone())
                .on_click(clone!([state, ui], move || {
                    ui.import_structure_via_dialog(&state);
                }))
                .build()
                .key("toolbar-import-btn"),
        )
        .build();

        let lens_picker = select_with_state(LENS_LABELS, &ui.lens_select)
            .label("Viewport color lens")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                ui.select_lens(idx, &state);
            }))
            .build()
            .key("toolbar-lens-select")
            .with_style(|s| s.min_width(76.0).max_width(crate::theme::scaled_px(132.0)));

        let _actions_rev = ui.actions.revision().get();
        let fit_btn = Tooltip::new(crate::keybindings::label_with_shortcut(
            "Fit camera to assembly",
            &ui.actions,
            crate::keybindings::VIEW_FIT_CAMERA,
        ))
        .trigger(
            icon_button(icons::FIT_VIEW, "Fit camera to assembly")
                .on_click(clone!([state, ui], move || {
                    ui.fit_camera(&state);
                }))
                .build(),
        )
        .build();

        let relaxed_with_clashes = !is_busy && is_relaxed && errors > 0;
        let relax_label_sc = crate::keybindings::label_with_shortcut(
            "Relax geometry",
            &ui.actions,
            crate::keybindings::PHYSICS_RELAX,
        );
        let relax_tooltip = if relaxed_with_clashes {
            let relax_again = crate::keybindings::label_with_shortcut(
                "relax again",
                &ui.actions,
                crate::keybindings::PHYSICS_RELAX,
            );
            format!(
                "Locally relaxed, but {errors} steric DRC {} remain (frozen or interpenetrating parts cannot separate under local FIRE minimization). Separate overlapping parts, then {relax_again}.",
                if errors == 1 { "clash" } else { "clashes" }
            )
        } else {
            format!(
                "{relax_label_sc}: run GPU FIRE energy minimization to relieve bond strain and settle atoms into equilibrium"
            )
        };
        let relax_btn = Tooltip::new(relax_tooltip)
            .trigger(
                button(if is_busy {
                    busy_label.unwrap_or("Working…")
                } else if relaxed_with_clashes {
                    "Relaxed (Clashes)"
                } else if is_relaxed {
                    "Relaxed"
                } else {
                    "Relax"
                })
                .variant(if relaxed_with_clashes {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(if relaxed_with_clashes {
                    icons::ALERT_TRIANGLE
                } else {
                    icons::RELAX
                })
                .active(is_relaxed && !relaxed_with_clashes)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().request_relax();
                    ui.bump_scene();
                }))
                .build()
                .key("toolbar-relax-btn"),
            )
            .build();

        let md_btn = Tooltip::new(format!(
            "{}: run 300 K room-temperature Langevin molecular dynamics to test thermal stability and vibration",
            crate::keybindings::label_with_shortcut(
                "Thermal MD",
                &ui.actions,
                crate::keybindings::PHYSICS_THERMAL_MD,
            )
        ))
            .trigger(
                button("MD")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::THERMOMETER)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_thermal_md();
                        ui.bump_scene();
                    }))
                    .build()
                    .key("toolbar-thermal-md-btn"),
            )
            .build();

        let drc_label = if busy_label == Some("Rebuilding…") {
            "Rebuilding…".to_string()
        } else if errors > 0 {
            format!(
                "{} {}",
                format_count(errors),
                if errors == 1 { "Error" } else { "Errors" }
            )
        } else if warnings > 0 {
            format!("{} Warn", format_count(warnings))
        } else {
            "Clean".to_string()
        };
        let drc_icon = if errors > 0 {
            icons::ALERT_OCTAGON
        } else if warnings > 0 {
            icons::ALERT_TRIANGLE
        } else {
            icons::CHECK_CIRCLE
        };
        let drc_btn = Tooltip::new(format!(
            "{}: open the Analysis Drawer on Atomic DRC to inspect steric clashes, dangling bonds, over-coordination, and bond-strain diagnostics",
            crate::keybindings::label_with_shortcut(
                "Atomic Design Rule Check",
                &ui.actions,
                crate::keybindings::VIEW_DRAWER,
            )
        ))
            .trigger(
                button(&drc_label)
                    .variant(ButtonVariant::Ghost)
                    .icon(drc_icon)
                    .active(
                        is_drawer
                            && active_mode == WorkbenchMode::Design
                            && ui.drawer_tab.get_untracked() == 0,
                    )
                    .on_click(clone!([state, ui], move || {
                        if ui.workbench_mode.get_untracked() != WorkbenchMode::Design {
                            ui.set_workbench_mode(WorkbenchMode::Design, &state);
                            ui.drawer_tab.set(0);
                            ui.drawer_open.set(true);
                        } else if ui.drawer_tab.get_untracked() != 0 {
                            ui.drawer_tab.set(0);
                            ui.drawer_open.set(true);
                        } else {
                            ui.drawer_open.set(!ui.drawer_open.get_untracked());
                        }
                    }))
                    .build(),
            )
            .build();

        let cmd_palette_tip = format!(
            "{}: search any tool, surface chemistry, lens, or export",
            crate::keybindings::label_with_shortcut(
                "Command Palette",
                &ui.actions,
                crate::keybindings::VIEW_COMMAND_PALETTE,
            )
        );
        let cmd_palette_btn = Tooltip::new(cmd_palette_tip)
            .trigger(
                icon_button(icons::SEARCH, "Command Palette")
                    .on_click(clone!([ui], move || {
                        ui.open_command_palette();
                    }))
                    .build()
                    .key("toolbar-cmd-palette-btn"),
            )
            .build();

        let prefs_btn = Tooltip::new(crate::keybindings::label_with_shortcut(
            "Preferences",
            &ui.actions,
            crate::keybindings::APP_PREFERENCES,
        ))
        .trigger(
            icon_button(icons::SETTINGS, "Open preferences")
                .on_click(clone!([state, ui], move || {
                    ui.open_preferences_dialog(&state);
                }))
                .build()
                .key("toolbar-prefs-btn"),
        )
        .build();

        let theme_tip = if is_dark {
            "Switch to Lattice Light mode"
        } else {
            "Switch to Lattice Dark mode"
        };
        let theme_btn = Tooltip::new(theme_tip)
            .trigger(
                icon_button(if is_dark { icons::SUN } else { icons::MOON }, theme_tip)
                    .on_click(clone!([state, ui], move || ui.toggle_theme(&state)))
                    .build(),
            )
            .build();

        let export_btn = button("Export…")
            .variant(ButtonVariant::Primary)
            .icon(icons::EXPORT)
            .on_click(clone!([state, ui], move || {
                ui.open_export_dialog(&state);
            }))
            .build()
            .key("toolbar-export-btn");

        let is_simple = ui.workspace_profile.get_untracked().is_simple();
        let profile_btn = Tooltip::new(
            "Switch between Simple (Beginner) Mode and Pro Engineering Mode — all edits preserved",
        )
        .trigger(
            segmented_control_controlled(
                &["Simple", "Pro"],
                Some(if is_simple { 0 } else { 1 }),
                clone!([state, ui], move |idx| {
                    let next = if idx == 0 {
                        WorkspaceProfile::Simple
                    } else {
                        WorkspaceProfile::Full
                    };
                    if ui.workspace_profile.get_untracked() != next {
                        ui.set_workspace_profile(next, &state);
                    }
                }),
            )
            .key("toolbar-profile-toggle-btn")
            .label("Workspace profile")
            .build()
            .no_shrink(),
        )
        .build()
        .no_shrink();

        let tc = ThemeContext::current_theme().colors().clone();
        let ui_size = ui.ui_size.get_untracked();
        let brand_mark = if ui_size == crate::preferences::SizePreset::ExtraLarge {
            Tooltip::new("eutactic — Atomic CAD & Nanomechanics Workbench")
                .trigger(
                    icon(icons::EMBLEM)
                        .size(crate::theme::text_scaled_px(16.0))
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                )
                .build()
        } else {
            hstack([
                icon(icons::EMBLEM)
                    .size(crate::theme::text_scaled_px(16.0))
                    .color(tc.primary)
                    .build(),
                label("eutactic").subheading().build(),
            ])
            .gap(Space::Xs)
            .build()
        };

        if is_simple {
            let undo_btn = Tooltip::new("Undo last edit")
                .trigger(
                    icon_button(icons::UNDO, "Undo")
                        .disabled(undo_n == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.undo_and_sync(&state);
                        }))
                        .build()
                        .key("toolbar-simple-undo-btn"),
                )
                .build();
            let redo_btn = Tooltip::new("Redo edit")
                .trigger(
                    icon_button(icons::REDO, "Redo")
                        .disabled(redo_n == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.redo_and_sync(&state);
                        }))
                        .build()
                        .key("toolbar-simple-redo-btn"),
                )
                .build();
            return toolbar(vec![
                ToolbarItem::custom(brand_mark),
                ToolbarItem::Separator,
                ToolbarItem::custom(undo_btn),
                ToolbarItem::custom(redo_btn),
                ToolbarItem::Separator,
                ToolbarItem::custom(preset_picker),
                ToolbarItem::custom(fit_btn),
                ToolbarItem::Spacer,
                ToolbarItem::custom(profile_btn),
                ToolbarItem::custom(cmd_palette_btn),
                ToolbarItem::custom(prefs_btn),
                ToolbarItem::custom(theme_btn),
                ToolbarItem::custom(export_btn),
            ])
            .build();
        }

        toolbar(vec![
            ToolbarItem::custom(brand_mark),
            ToolbarItem::custom(mode_switcher),
            ToolbarItem::custom(preset_picker),
            ToolbarItem::custom(open_recipe_btn),
            ToolbarItem::custom(import_btn),
            ToolbarItem::custom(lens_picker),
            ToolbarItem::Separator,
            ToolbarItem::custom(fit_btn),
            ToolbarItem::custom(relax_btn),
            ToolbarItem::custom(md_btn),
            ToolbarItem::custom(drc_btn),
            ToolbarItem::Spacer,
            ToolbarItem::custom(profile_btn),
            ToolbarItem::custom(cmd_palette_btn),
            ToolbarItem::custom(prefs_btn),
            ToolbarItem::custom(theme_btn),
            ToolbarItem::custom(export_btn),
        ])
        .build()
    })
}

fn select_part_and_sync(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi, part_id: u16) {
    {
        let mut st = state.borrow_mut();
        st.selected_part = Some(part_id);
        if st.transform_gizmo_mode != crate::renderer::TransformGizmoMode::Off {
            st.transform_gizmo_axis = None;
            st.gpu_dirty = true;
        }
        ui.sync_selected_part_inputs(&st);
    }
    ui.sync_chemistry_preview(state);
    ui.bump_scene();
}

fn toggle_or_select_part_and_sync(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    part_id: u16,
) {
    let deselected = {
        let mut st = state.borrow_mut();
        if st.selected_part == Some(part_id) {
            st.deselect_part();
            true
        } else {
            st.selected_part = Some(part_id);
            if st.transform_gizmo_mode != crate::renderer::TransformGizmoMode::Off {
                st.transform_gizmo_axis = None;
                st.gpu_dirty = true;
            }
            ui.sync_selected_part_inputs(&st);
            false
        }
    };
    if !deselected {
        ui.sync_chemistry_preview(state);
    }
    ui.bump_scene();
}

fn deselect_part_and_sync(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let had = {
        let mut st = state.borrow_mut();
        let had = st.selected_part.is_some();
        st.deselect_part();
        had
    };
    if had {
        ui.bump_scene();
    }
}

fn build_assembly_tree(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (parts, selected_part, counts) = {
        let st = state.borrow();
        let counts: Vec<usize> = st
            .assembly
            .parts
            .iter()
            .map(|p| st.assembly.part_atom_count(p.id))
            .collect();
        (st.assembly.parts.clone(), st.selected_part, counts)
    };

    let header = hstack([
        label("Assembly")
            .subheading()
            .build()
            .role(Role::Heading { level: 2 })
            .label("Assembly"),
        spacer().build(),
        label(format!("{} parts", parts.len()))
            .caption()
            .secondary()
            .tabular_nums()
            .build(),
    ])
    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
    .build()
    .fill_width()
    .no_shrink();

    let rows: Vec<View> = with_control_size(ControlSize::Small, || {
        parts
            .iter()
            .enumerate()
            .map(|(idx, part)| {
                let is_sel = selected_part == Some(part.id);
                let count = counts.get(idx).copied().unwrap_or(0);
                let part_id = part.id;
                let vis = part.visible;

                let vis_tip = if vis { "Hide part" } else { "Show part" };
                let vis_btn = Tooltip::new(vis_tip)
                    .trigger(
                        icon_button(if vis { icons::EYE } else { icons::EYE_OFF }, vis_tip)
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                if let Some(p) =
                                    st.assembly.parts.iter_mut().find(|p| p.id == part_id)
                                {
                                    p.visible = !p.visible;
                                    st.gpu_dirty = true;
                                }
                                drop(st);
                                ui.bump_scene();
                            }))
                            .build(),
                    )
                    .build()
                    .no_shrink();

                let more_pos = Rc::new(Cell::new(None::<(f32, f32)>));
                let more_btn = Tooltip::new("Part actions (or right-click part)")
                    .trigger(
                        icon_button(
                            icons::MORE_VERTICAL,
                            format!("Part actions for {}", part.name),
                        )
                        .on_click(clone!([state, ui, more_pos], move || {
                            select_part_and_sync(&state, &ui, part_id);
                            let (mx, my) = more_pos.get().unwrap_or((216.0, 120.0));
                            ui.open_part_context_menu(part_id, mx, my);
                        }))
                        .build()
                        .key(format!("part-more-{part_id}"))
                        .on_pointer_move(clone!([more_pos], move |e| {
                            more_pos.set(Some((e.x, e.y)));
                            EventResult::Propagate
                        })),
                    )
                    .build()
                    .no_shrink();

                let text_col = vstack([
                    label(&part.name).body().build(),
                    label(format!(
                        "{} · {} atoms",
                        part.material_summary,
                        format_count(count)
                    ))
                    .caption()
                    .secondary()
                    .tabular_nums()
                    .build(),
                ])
                .gap(Space::Px(2.0))
                .padding_edges(Space::Xs, Space::Xs, Space::Xs, Space::Sm)
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0));

                let sel_tint = lumina_ui::theme::tinted_surface(tc.primary, tc.surface, 0.16, 0.0);
                let select_row = interactive_surface(text_col)
                    .key(format!("part-row-{part_id}"))
                    .role(Role::Button)
                    .label(format!("{}, {} atoms", part.name, count))
                    .selected(is_sel)
                    .on_click(clone!([state, ui], move || {
                        toggle_or_select_part_and_sync(&state, &ui, part_id);
                    }))
                    .build()
                    .with_style(|s| {
                        let mut s = s
                            .flex_grow(1.0)
                            .min_width(0.0)
                            .min_height(crate::theme::scaled_px(32.0));
                        s.align_items = AlignItems::Center;
                        s
                    });

                hstack([select_row, vis_btn, more_btn])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Px(0.0), Space::Sm, Space::Px(0.0), Space::Px(0.0))
                    .build()
                    .key(format!("part-list-item-{part_id}"))
                    .role(Role::ListItem)
                    .label(format!("{}, {} atoms", part.name, count))
                    .a11y_selected(is_sel)
                    .a11y_in_set(idx, parts.len())
                    .with_style(move |s| {
                        let s = s.width_percent(100.0);
                        if is_sel {
                            s.background(sel_tint.background)
                        } else {
                            s
                        }
                    })
                    .on_context_menu(clone!([state, ui], move |e| {
                        select_part_and_sync(&state, &ui, part_id);
                        ui.open_part_context_menu(part_id, e.x, e.y);
                        EventResult::Consume
                    }))
                    .fill_width()
            })
            .collect()
    });

    let part_ids: Vec<u16> = parts.iter().map(|p| p.id).collect();
    let list_inner = vstack(rows)
        .gap(Space::Px(1.0))
        .build()
        .role(Role::List)
        .label("Assembly parts")
        .a11y_set_size(part_ids.len())
        .fill_width();
    let scroller = scroll_view(list_inner)
        .controller(&ui.left_scroll)
        .key_prefix("parts-scroll")
        .fill()
        .build();
    let list_wrap = View::new()
        .key("assembly-parts-panel")
        .with_style(move |s| {
            s.column()
                .align(AlignItems::Stretch)
                .background(tc.surface)
                .width_percent(100.0)
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .on_click(clone!([state, ui], move || {
            deselect_part_and_sync(&state, &ui);
        }))
        .on_key_down(clone!([state, ui], move |e: &KeyEvent| {
            let Some(key) = e.key() else {
                return EventResult::Propagate;
            };
            if part_ids.is_empty() {
                return EventResult::Propagate;
            }
            let cur_pos = state
                .borrow()
                .selected_part
                .and_then(|id| part_ids.iter().position(|&p| p == id));
            let next_pos = match (key, cur_pos) {
                (Key::Down, None) => 0,
                (Key::Up, None) => part_ids.len() - 1,
                (Key::Down, Some(c)) => (c + 1).min(part_ids.len() - 1),
                (Key::Up, Some(c)) => c.saturating_sub(1),
                _ => return EventResult::Propagate,
            };
            if let Some(&next_id) = part_ids.get(next_pos) {
                {
                    let mut st = state.borrow_mut();
                    st.selected_part = Some(next_id);
                    if st.transform_gizmo_mode != crate::renderer::TransformGizmoMode::Off {
                        st.transform_gizmo_axis = None;
                        st.gpu_dirty = true;
                    }
                    ui.sync_selected_part_inputs(&st);
                }
                ui.left_scroll.scroll_signal().update(|s| {
                    let vh = s.viewport_height().max(240.0);
                    s.scroll_to_item(next_pos, 42.0, vh);
                });
                ui.sync_chemistry_preview(&state);
                ui.bump_scene();
            }
            EventResult::Consume
        }))
        .child(scroller);

    vstack([header, divider().build(), list_wrap])
        .gap(Space::Px(0.0))
        .align(AlignItems::Stretch)
        .build()
        .key("eutactic-assembly-panel")
        .with_style(move |s| {
            s.background(tc.surface)
                .width_percent(100.0)
                .height_percent(100.0)
                .min_width(0.0)
                .overflow(Overflow::Hidden)
        })
}

fn build_status_bar(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "eutactic-status-bar",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let ui_size = ui.ui_size.get();

            let (atoms, part_count, gap, unit, errors, warnings, recipe_status, force_model_status) = {
                let st = state.borrow();
                let r_stat = if st.active_recipe.is_some() {
                    if st.recipe_live_watch && st.active_recipe_path.is_some() {
                        Some("Recipe · Live Watch")
                    } else {
                        Some("Recipe")
                    }
                } else {
                    None
                };
                let fm_stat = (st.force_model != crate::state::ForceModelKind::UffBaseline)
                    .then(|| st.effective_force_model_label());
                (
                    st.assembly.atoms.len(),
                    st.assembly.parts.len(),
                    st.drc.min_inter_part_clearance_angstrom,
                    st.length_unit,
                    st.drc.error_count,
                    st.drc.warning_count,
                    r_stat,
                    fm_stat,
                )
            };

            let atoms_txt = format!("{} atoms", format_count(atoms));
            let gap_txt = match gap {
                Some(g) => format!("Min clearance {}", unit.format_angstrom(g)),
                None if part_count > 1 => format!("{part_count} parts"),
                None => "Single-part assembly".to_string(),
            };
            let (drc_txt, drc_icon) = if errors > 0 {
                (
                    format!("{} Err", format_count(errors)),
                    icons::ALERT_OCTAGON,
                )
            } else if warnings > 0 {
                (
                    format!("{} Warn", format_count(warnings)),
                    icons::ALERT_TRIANGLE,
                )
            } else {
                ("Clean".to_string(), icons::CHECK_CIRCLE)
            };
            let sb_metrics = ThemeContext::current_theme().status_bar();
            let sb_btn_h = (sb_metrics.height - sb_metrics.border_width - 4.0).max(20.0);
            let fit_sb_btn = |v: View| {
                v.with_style(move |s| {
                    s.height(sb_btn_h)
                        .padding_top(Space::Px(0.0))
                        .padding_bottom(Space::Px(0.0))
                })
            };

            let status_drc_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new(
                    "Open the Analysis Drawer on Atomic DRC to inspect steric clashes, dangling bonds, and clearances",
                )
                    .trigger(fit_sb_btn(
                        button(&drc_txt)
                            .variant(ButtonVariant::Ghost)
                            .icon(drc_icon)
                            .on_click(clone!([state, ui], move || {
                                if ui.workspace_profile.get_untracked().is_simple() {
                                    ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                                }
                                ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                ui.drawer_tab.set(0);
                                ui.drawer_open.set(true);
                            }))
                            .build()
                            .key("status-drc-btn")
                            .no_shrink(),
                    ))
                    .build()
            });

            let drawer_is_open = ui.drawer_open.get();
            let _drawer_actions_rev = ui.actions.revision().get();
            let drawer_tip = format!(
                "{}: toggle bottom dock (Atomic DRC, PMF, Trajectory, Atomic DFM, Reactive, Recipe Editor, Design Sweep)",
                crate::keybindings::label_with_shortcut(
                    "Analysis Drawer",
                    &ui.actions,
                    crate::keybindings::VIEW_DRAWER,
                )
            );
            let status_drawer_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new(drawer_tip)
                    .trigger(fit_sb_btn(
                        button("Drawer")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::DRAWER)
                            .active(drawer_is_open)
                            .on_click(clone!([state, ui], move || {
                                if ui.workspace_profile.get_untracked().is_simple() {
                                    ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                                    ui.drawer_open.set(true);
                                    return;
                                }
                                ui.drawer_open.set(!ui.drawer_open.get_untracked());
                            }))
                            .build()
                            .key("status-drawer-btn")
                            .no_shrink(),
                    ))
                    .build()
            });

            let guide_open = ui.playbook_open.get();
            let guide_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new("Guided Nanomachine Build Playbook: interactive 5-step checklist")
                    .trigger(fit_sb_btn(
                        button("Guide")
                            .variant(ButtonVariant::Ghost)
                            .icon(icons::CHECK_CIRCLE)
                            .active(guide_open)
                            .on_click(clone!([ui], move || {
                                ui.playbook_open.set(!ui.playbook_open.get_untracked());
                            }))
                            .build()
                            .key("status-guide-btn")
                            .no_shrink(),
                    ))
                    .build()
            });

            let _actions_rev = ui.actions.revision().get();
            let shortcuts_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new(crate::keybindings::label_with_shortcut(
                    "Keyboard shortcuts",
                    &ui.actions,
                    crate::keybindings::APP_KEYBOARD_SHORTCUTS,
                ))
                .trigger(fit_sb_btn(
                    button("Shortcuts")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::KEYBOARD)
                        .on_click(clone!([state, ui], move || {
                            ui.toggle_shortcuts_dialog(&state);
                        }))
                        .build()
                        .key("status-shortcuts-btn")
                        .no_shrink(),
                ))
                .build()
            });

            let ui_size_tip = match (
                ui.actions
                    .shortcut_display(crate::keybindings::VIEW_UI_SCALE_UP),
                ui.actions
                    .shortcut_display(crate::keybindings::VIEW_UI_SCALE_DOWN),
            ) {
                (Some(up), Some(down)) => format!(
                    "UI magnification: {} ({}%) — click to cycle ({up} / {down})",
                    ui_size.display_name(),
                    ui_size.percent()
                ),
                _ => format!(
                    "UI magnification: {} ({}%) — click to cycle",
                    ui_size.display_name(),
                    ui_size.percent()
                ),
            };
            let ui_size_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new(ui_size_tip)
                    .trigger(fit_sb_btn(
                        button(format!("UI: {}%", ui_size.percent()))
                            .variant(ButtonVariant::Ghost)
                            .active(ui_size != crate::preferences::SizePreset::Compact)
                            .on_click(clone!([state, ui], move || {
                                ui.cycle_ui_size(&state);
                            }))
                            .build()
                            .key("status-ui-size-btn")
                            .no_shrink(),
                    ))
                    .build()
            });

            let unit_btn = with_control_size(ControlSize::Small, || {
                Tooltip::new("Switch display units between Ångströms (Å) and nanometers (nm)")
                    .trigger(fit_sb_btn(
                        button(format!("Units: {}", unit.suffix()))
                            .variant(ButtonVariant::Ghost)
                            .on_click(clone!([state, ui], move || {
                                let next = match state.borrow().length_unit {
                                    LengthUnit::Nanometers => LengthUnit::Angstroms,
                                    LengthUnit::Angstroms => LengthUnit::Nanometers,
                                };
                                ui.set_length_unit(next, &state);
                            }))
                            .build()
                            .key("status-unit-btn")
                            .no_shrink(),
                    ))
                    .build()
            });

            let mut left_items = vec![
                label(&atoms_txt)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .no_shrink(),
                label(&gap_txt)
                    .caption()
                    .secondary()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .no_shrink(),
                status_drc_btn,
                status_drawer_btn,
            ];
            if let Some(rs) = recipe_status {
                left_items.push(label(rs).caption().secondary().build().no_shrink());
            }
            if let Some(fm) = force_model_status {
                left_items.push(label(fm).caption().secondary().build());
            }
            if let Some(prog) = ui.capture_progress.get() {
                let cap_txt = format!(
                    "Capturing {}: {}/{} ({}%)",
                    prog.label,
                    prog.frame_done,
                    prog.frame_total,
                    prog.percent()
                );
                let cancel_btn = with_control_size(ControlSize::Small, || {
                    fit_sb_btn(
                        button("Cancel")
                            .variant(ButtonVariant::Ghost)
                            .on_click(clone!([state, ui], move || {
                                if state.borrow_mut().cancel_active_capture() {
                                    ui.capture_progress.set(None);
                                    ui.bump_scene();
                                    let _ = ui.toasts.info("Video capture cancelled.");
                                }
                            }))
                            .build()
                            .key("status-capture-cancel-btn"),
                    )
                });
                left_items.push(
                    hstack([
                        label(&cap_txt)
                            .caption()
                            .monospace()
                            .tabular_nums()
                            .build()
                            .key("status-capture-progress-label")
                            .role(Role::Status)
                            .live(lumina::Live::Polite)
                            .no_shrink(),
                        cancel_btn,
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .no_shrink(),
                );
            }

            let view_span_chip = component(
                "status-view-span",
                clone!([state, ui], move || {
                    let _span_rev = ui.view_span_rev.get();
                    let _scene_rev = ui.scene_rev.get();
                    let (span_a, active_unit) = {
                        let st = state.borrow();
                        (st.current_view_span_angstrom(), st.length_unit)
                    };
                    let Some(span_a) = span_a else {
                        return View::new();
                    };
                    let span_txt =
                        format!("View {}", active_unit.format_view_span(f64::from(span_a)));
                    Tooltip::new("Visible vertical viewport span at the camera focal plane")
                        .trigger(
                            hstack([
                                spacer().build(),
                                label(&span_txt)
                                    .caption()
                                    .secondary()
                                    .monospace()
                                    .tabular_nums()
                                    .build()
                                    .key("status-view-span-label"),
                            ])
                            .align(AlignItems::Center)
                            .build()
                            .key("status-view-span-chip")
                            .with_style(|s| {
                                s.width(crate::theme::text_scaled_px(112.0))
                                    .flex_shrink(0.0)
                            }),
                        )
                        .build()
                }),
            );

            let fps_readout = component(
                "status-fps-readout",
                clone!([state, ui], move || {
                    let _fps_rev = ui.fps_rev.get();
                    let (fps, idle, cap_label) = {
                        let st = state.borrow();
                        (st.fps, st.is_render_idle(), st.effective_frame_rate_label())
                    };
                    let text = if idle {
                        "Idle".to_owned()
                    } else {
                        format!("{fps:.0} fps")
                    };
                    let _actions_rev = ui.actions.revision().get();
                    let prefs_hint = crate::keybindings::label_with_shortcut(
                        "Preferences",
                        &ui.actions,
                        crate::keybindings::APP_PREFERENCES,
                    );
                    Tooltip::new(format!(
                        "Viewport frame rate limit: {cap_label} (change in {prefs_hint})"
                    ))
                    .trigger(
                        label(text)
                            .caption()
                            .secondary()
                            .monospace()
                            .tabular_nums()
                            .build(),
                    )
                    .build()
                }),
            );

            let right_items = vec![
                guide_btn,
                shortcuts_btn,
                view_span_chip,
                ui_size_btn,
                unit_btn,
                fps_readout,
            ];

            status_bar().left(left_items).right(right_items).build()
        }),
    )
}

#[cfg(all(test, feature = "headless"))]
#[allow(clippy::expect_used)]
mod headless_tests {
    use super::*;
    use crate::theme::LatticeTheme;
    use eutactic_core::{DrcFinding, DrcRule, DrcSeverity};
    use lumina::ViewTree;

    fn assert_layout_invariants(width: f32, height: f32, dark: bool, stressed: bool) {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.dark_mode.set(dark);

        if stressed {
            // Stress layout with active DRC error findings, expanded bottom drawer, and open Export modal.
            {
                let mut st = state.borrow_mut();
                st.drc.error_count = 2;
                st.drc.findings.push(DrcFinding {
                    rule: DrcRule::InterPartHardClash,
                    severity: DrcSeverity::Error,
                    primary_atom: 0,
                    secondary_atom: Some(1),
                    focus_pos: [0.0, 0.0, 0.0],
                    summary: "Inter-part clash (0.21 nm) between Diamond Housing and Shaft"
                        .to_string(),
                    remediation: "Increase radial clearance toward 0.35 nm.".to_string(),
                });
            }
            ui.drawer_open.set(true);
            ui.export_open.set(true);
        }

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("view tree build");
        tree.compute_layout(width, height).expect("layout compute");

        let vp_rect = tree
            .find_view_by_key("eutactic-viewport-host")
            .and_then(|id| tree.get_bounds(id))
            .expect("viewport host must have layout");
        assert!(
            vp_rect.width >= 200.0 && vp_rect.height >= 200.0,
            "viewport collapsed at {width}x{height} (stressed={stressed}): {vp_rect:?}"
        );

        if stressed {
            let drc_row = tree
                .find_view_by_key("drc-row-0")
                .and_then(|id| tree.get_bounds(id))
                .expect("stressed DRC row must have layout");
            assert!(
                drc_row.width >= 300.0 && drc_row.height >= 16.0,
                "DRC row collapsed: {drc_row:?}"
            );
        }
    }

    #[test]
    fn export_dialog_shell_holds_stressed_warning_invariants() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        state.borrow_mut().drc.error_count = 3;
        let ui = WorkbenchUi::new();
        ui.export_open.set(true);

        let shell = crate::export_dialog::build_export_shell(&state, &ui);
        let mut tree = ViewTree::new(shell).expect("dialog tree");
        tree.compute_layout(580.0, 450.0).expect("dialog layout");

        let modal_body = tree
            .find_view_by_key("dialog-shell-body")
            .and_then(|id| tree.get_bounds(id))
            .expect("export dialog body must have layout");
        assert!(
            modal_body.height >= 120.0,
            "export dialog body crushed: {modal_body:?}"
        );
        // Verify MD Topologies tab (tab 2) lays out streaming topology buttons cleanly.
        ui.export_tab.set(2);
        let shell_topo = crate::export_dialog::build_export_shell(&state, &ui);
        let mut topo_tree = ViewTree::new(shell_topo).expect("dialog topo tree");
        topo_tree
            .compute_layout(580.0, 450.0)
            .expect("dialog topo layout");
        for key in ["export-gromacs-btn", "export-psf-btn"] {
            let btn = topo_tree
                .find_view_by_key(key)
                .and_then(|id| topo_tree.get_bounds(id))
                .expect("streaming topology export button must have layout");
            assert!(
                btn.width >= 120.0 && btn.height >= 24.0,
                "{key} collapsed: {btn:?}"
            );
        }
        ui.export_tab.set(0);
        let top_sep = tree
            .find_view_by_key("dialog-shell-top-sep")
            .and_then(|id| tree.get_bounds(id))
            .expect("dialog top separator must exist");
        assert!(
            top_sep.height >= 1.0,
            "dialog separator collapsed: {top_sep:?}"
        );
        let bottom_sep = tree
            .find_view_by_key("dialog-shell-bottom-sep")
            .and_then(|id| tree.get_bounds(id))
            .expect("dialog bottom separator must exist");
        assert!(
            bottom_sep.height >= 1.0,
            "dialog bottom separator collapsed: {bottom_sep:?}"
        );
    }

    #[test]
    fn desktop_and_narrow_layouts_hold_resting_and_stressed_invariants() {
        assert_layout_invariants(1360.0, 840.0, true, false);
        assert_layout_invariants(1360.0, 840.0, false, true);
        assert_layout_invariants(960.0, 600.0, true, true);
    }

    #[test]
    fn widened_left_assembly_sidebar_fills_split_pane_without_gap() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.left_split.set(0.32);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("widened sidebar tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("widened sidebar layout");

        let panel = tree
            .find_view_by_key("eutactic-assembly-panel")
            .and_then(|id| tree.get_bounds(id))
            .expect("assembly panel must have layout");
        let row0 = tree
            .find_view_by_key("part-list-item-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("part list item 0 must have layout");
        let select_btn0 = tree
            .find_view_by_key("part-row-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("part row 0 button must have layout");
        assert!(
            panel.width >= 420.0,
            "widened left sidebar failed to fill split pane: {panel:?}"
        );
        assert!(
            (row0.width - panel.width).abs() <= 2.0,
            "part row failed to stretch to widened sidebar width: row={row0:?} panel={panel:?}"
        );
        assert!(
            select_btn0.height >= 28.0 && select_btn0.width >= 300.0,
            "part row select target collapsed: {select_btn0:?}"
        );
    }

    #[test]
    fn kinematic_pmf_tab_lays_out_populated_curve_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let curve = eutactic_phys::compute_mate_pmf(&state.borrow().assembly, 0, 11, 0);
        state.borrow_mut().pmf_curve = curve;

        let ui = WorkbenchUi::new();
        ui.drawer_open.set(true);
        ui.drawer_tab.set(1);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("pmf view tree");
        tree.compute_layout(1360.0, 840.0).expect("pmf layout");

        let bar0 = tree
            .find_view_by_key("pmf-col-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("pmf bar 0 must have layout");
        assert!(
            bar0.width >= 20.0 && bar0.height >= 60.0,
            "pmf bar collapsed: {bar0:?}"
        );
    }

    #[test]
    fn trajectory_tab_lays_out_recorded_frames_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let pts = state.borrow().assembly.posed_positions();
        let traj = eutactic_phys::Trajectory::from_frames(
            "FIRE Relaxation",
            vec![
                (0, Some(100.0), pts.clone()),
                (10, Some(80.0), pts.clone()),
                (20, Some(60.0), pts),
            ],
        )
        .expect("synthetic trajectory");
        state.borrow_mut().trajectory = Some(traj);

        let ui = WorkbenchUi::new();
        ui.drawer_open.set(true);
        ui.drawer_tab.set(2);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("traj view tree");
        tree.compute_layout(1360.0, 840.0).expect("traj layout");

        let col0 = tree
            .find_view_by_key("traj-col-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("traj bar 0 must have layout");
        assert!(
            col0.width >= 20.0 && col0.height >= 60.0,
            "traj bar collapsed: {col0:?}"
        );
    }

    #[test]
    fn atomic_dfm_tab_lays_out_populated_report_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let report = eutactic_core::run_atomic_dfm(
            &state.borrow().assembly,
            &eutactic_core::DfmConfig::default(),
        );
        state.borrow_mut().dfm = Some(report);

        let ui = WorkbenchUi::new();
        ui.drawer_open.set(true);
        ui.drawer_tab.set(3);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("dfm view tree");
        tree.compute_layout(1360.0, 840.0).expect("dfm layout");

        let row0 = tree
            .find_view_by_key("dfm-row-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("dfm hotspot row 0 must have layout");
        assert!(
            row0.width >= 300.0 && row0.height >= 16.0,
            "dfm hotspot row collapsed: {row0:?}"
        );
    }

    #[test]
    fn reactive_subbox_tab_lays_out_calibrated_coupling_summary_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let built = eutactic_cad::build_reactive_subbox_full(
            eutactic_cad::ReactiveSubboxParams::default(),
            &eutactic_core::BuildBudget::default(),
        )
        .expect("reactive subbox build");
        {
            let mut st = state.borrow_mut();
            st.assembly = built.build.assembly;
            st.drc = built.build.drc;
            st.active_subbox = Some(built.subbox);
            st.subbox_calibration = Some(built.calibration);
        }

        let ui = WorkbenchUi::new();
        ui.drawer_open.set(true);
        ui.drawer_tab.set(4);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("reactive view tree");
        tree.compute_layout(1360.0, 840.0).expect("reactive layout");

        let card = tree
            .find_view_by_key("reactive-summary-row")
            .and_then(|id| tree.get_bounds(id))
            .expect("reactive summary card must have layout");
        assert!(
            card.width >= 400.0 && card.height >= 40.0,
            "reactive summary row collapsed: {card:?}"
        );
    }

    #[test]
    fn declarative_recipe_inspector_lays_out_dynamic_params_and_error_banner_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let recipe = eutactic_cad::AssemblyRecipe::parse_str(
            eutactic_cad::RecipeTemplate::SleeveBearing.toml_source(),
            None,
        )
        .expect("parse starter recipe");
        let built = eutactic_cad::build_recipe(&recipe, &eutactic_core::BuildBudget::default())
            .expect("build starter recipe");
        {
            let mut st = state.borrow_mut();
            st.assembly = built.assembly;
            st.drc = built.drc;
            st.active_recipe = Some(recipe.clone());
            st.active_recipe_path = Some(std::path::PathBuf::from("sleeve_bearing.eutactic.toml"));
            st.recipe_error = Some("TOML recipe parse error: expected '='".to_string());
        }

        let ui = WorkbenchUi::new();
        ui.sync_recipe_param_inputs(&recipe);

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("recipe view tree");
        tree.compute_layout(1360.0, 840.0).expect("recipe layout");

        let param_row = tree
            .find_view_by_key("recipe-param-outer_radius")
            .and_then(|id| tree.get_bounds(id))
            .expect("dynamic recipe parameter row must have layout");
        assert!(
            param_row.width >= 160.0 && param_row.height >= 20.0,
            "recipe parameter row collapsed: {param_row:?}"
        );
        let err_banner = tree
            .find_view_by_key("recipe-error-banner")
            .and_then(|id| tree.get_bounds(id))
            .expect("recipe error banner must have layout");
        assert!(
            err_banner.width >= 160.0 && err_banner.height >= 24.0,
            "recipe error banner collapsed: {err_banner:?}"
        );
    }

    #[test]
    fn force_model_selector_and_fallback_alert_lay_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        // Default preset is Heteroatomic Bearing (contains Si/O/S/N/F), so selecting the bundled
        // C/H Δ-NN model exercises both the selector and the plain-language fallback alert.
        ui.select_force_model(
            crate::state::ForceModelKind::BundledAireboDelta.index(),
            &state,
        );
        ui.force_model_select.selected_signal().set(Some(
            crate::state::ForceModelKind::BundledAireboDelta.index(),
        ));

        assert!(
            state.borrow().force_model_notice.is_some(),
            "heteroatomic assembly should surface plain-language C/H fallback notice"
        );

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("force model view tree");
            tree.compute_layout(w, h).expect("force model layout");

            let fm_sec = tree
                .find_view_by_key("force-model-section")
                .and_then(|id| tree.get_bounds(id))
                .expect("force model section must have layout");
            assert!(
                fm_sec.width >= 160.0 && fm_sec.height >= 64.0,
                "force model section collapsed at {w}x{h}: {fm_sec:?}"
            );
            let alert_rect = tree
                .find_view_by_key("force-model-fallback-alert")
                .and_then(|id| tree.get_bounds(id))
                .expect("force model fallback alert must have layout");
            assert!(
                alert_rect.width >= 160.0 && alert_rect.height >= 24.0,
                "force model fallback alert collapsed at {w}x{h}: {alert_rect:?}"
            );
        }
    }

    #[test]
    fn stiffness_probe_card_and_thermal_md_toolbar_lay_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        state.borrow_mut().stiffness_report = Some(eutactic_phys::PartStiffnessReport {
            part_id: 1,
            part_name: "Rotor Shaft".to_string(),
            pivot_angstrom: [0.0, 0.0, 0.0],
            temp_k: 300.0,
            model_label: "UFF Baseline".to_string(),
            stiffness_6x6: [[0.0; 6]; 6],
            compliance_6x6: [[0.0; 6]; 6],
            asymmetry_ratio: 1e-4,
            translational_stiffness_npm: [45.2, 45.1, 138.4],
            rotational_stiffness_nm_per_rad: [1.2e-17, 1.2e-17, 0.0],
            free_dofs: [false, false, false, false, false, true],
            unstable_dofs: [false; 6],
            constrained_dof_count: 5,
            rms_jitter_xyz_nm: [0.0096, 0.0096, 0.0055],
            rms_jitter_3d_nm: 0.0146,
            rms_angular_jitter_mrad: [18.5, 18.5, 0.0],
        });
        let ui = WorkbenchUi::new();

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("m7 view tree");
            tree.compute_layout(w, h).expect("m7 layout");

            let md_btn = tree
                .find_view_by_key("toolbar-thermal-md-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar 300 K MD button must have layout");
            assert!(
                md_btn.width >= 32.0 && md_btn.height >= 24.0,
                "300 K MD toolbar button collapsed at {w}x{h}: {md_btn:?}"
            );
            let st_sec = tree
                .find_view_by_key("stiffness-probe-section")
                .and_then(|id| tree.get_bounds(id))
                .expect("stiffness probe section must have layout");
            assert!(
                st_sec.width >= 160.0 && st_sec.height >= 32.0,
                "stiffness probe section collapsed at {w}x{h}: {st_sec:?}"
            );
        }
    }

    #[test]
    fn caliper_and_direct_edit_inspector_cards_lay_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        {
            let mut st = state.borrow_mut();
            st.select_atom_for_caliper(Some(0), false);
            st.select_atom_for_caliper(Some(1), true);
            st.select_atom_for_caliper(Some(2), true);
            assert_eq!(st.caliper_atoms, vec![0, 1, 2]);
        }
        let ui = WorkbenchUi::new();

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("m8 view tree");
            tree.compute_layout(w, h).expect("m8 layout");

            let imp_btn = tree
                .find_view_by_key("toolbar-import-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar Import button must have layout");
            assert!(
                imp_btn.width >= 24.0 && imp_btn.height >= 24.0,
                "Import toolbar button collapsed at {w}x{h}: {imp_btn:?}"
            );
            let cal_card = tree
                .find_view_by_key("caliper-measurement-card")
                .and_then(|id| tree.get_bounds(id))
                .expect("caliper measurement card must have layout");
            assert!(
                cal_card.width >= 160.0 && cal_card.height >= 30.0,
                "caliper card collapsed at {w}x{h}: {cal_card:?}"
            );
            let edit_card = tree
                .find_view_by_key("direct-edit-card")
                .and_then(|id| tree.get_bounds(id))
                .expect("direct edit card must have layout");
            assert!(
                edit_card.width >= 160.0 && edit_card.height >= 64.0,
                "direct edit card collapsed at {w}x{h}: {edit_card:?}"
            );
            let prefs_btn = tree
                .find_view_by_key("toolbar-prefs-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar Preferences button must have layout");
            assert!(
                prefs_btn.width >= 20.0 && prefs_btn.height >= 20.0,
                "toolbar Preferences button collapsed at {w}x{h}: {prefs_btn:?}"
            );
            let sc_btn = tree
                .find_view_by_key("status-shortcuts-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("status bar Shortcuts button must have layout");
            assert!(
                sc_btn.width >= 28.0 && sc_btn.height >= 16.0,
                "status bar Shortcuts button collapsed at {w}x{h}: {sc_btn:?}"
            );
        }
    }

    #[test]
    fn preferences_dialog_shell_holds_layout_invariants() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.open_preferences_dialog(&state);
        ui.prefs_theme_select
            .selected_signal()
            .set(Some(crate::preferences::ThemeChoice::CUSTOM_FILE_INDEX));
        ui.prefs_accent_enabled.set(true);

        let shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
        let mut tree = ViewTree::new(shell).expect("prefs dialog tree");
        tree.compute_layout(560.0, 568.0)
            .expect("prefs dialog layout");

        let body = tree
            .find_view_by_key("dialog-shell-body")
            .and_then(|id| tree.get_bounds(id))
            .expect("prefs dialog body must have layout");
        assert!(body.height >= 240.0, "prefs dialog body crushed: {body:?}");
        assert!(
            tree.find_view_by_key("prefs-accent-swatch").is_some(),
            "prefs-accent-swatch must render when custom accent is enabled"
        );
        assert!(
            tree.find_view_by_key("prefs-browse-theme-btn").is_some(),
            "prefs-browse-theme-btn must render when Custom Theme File is selected"
        );
        let reset_btn = tree
            .find_view_by_key("prefs-reset-btn")
            .and_then(|id| tree.get_bounds(id))
            .expect("prefs dialog reset button must exist");
        assert!(
            reset_btn.width >= 20.0 && reset_btn.height >= 24.0,
            "prefs-reset-btn collapsed: {reset_btn:?}"
        );
        let footer = tree
            .find_view_by_key("dialog-shell-footer")
            .and_then(|id| tree.get_bounds(id))
            .expect("prefs dialog footer must exist");
        assert!(footer.height >= 36.0, "prefs footer collapsed: {footer:?}");
        let tabs_b = tree
            .find_view_by_key("prefs-tab-switcher")
            .and_then(|id| tree.get_bounds(id))
            .expect("prefs-tab-switcher must exist");
        assert!(
            tabs_b.width >= 200.0 && tabs_b.height >= 24.0,
            "prefs-tab-switcher collapsed: {tabs_b:?}"
        );
        assert!(
            tree.find_view_by_key("prefs-force-select").is_none(),
            "General tab must stay uncluttered and not render Neural Models controls"
        );

        // Switch to Neural Models tab and verify all 6 local neural controls + bulk opt-out render cleanly.
        ui.prefs_tab.set(1);
        let neural_shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
        let mut ntree = ViewTree::new(neural_shell).expect("prefs neural tab tree");
        ntree
            .compute_layout(560.0, 568.0)
            .expect("prefs neural tab layout");
        for (key, min_w) in [
            ("prefs-tab-switcher", 200.0_f32),
            ("prefs-neural-disable-all-btn", 16.0_f32),
            ("prefs-force-select", 180.0_f32),
            ("prefs-fire-warmstart-toggle", 24.0_f32),
            ("prefs-polar-charge-select", 180.0_f32),
            ("prefs-reactive-select", 180.0_f32),
            ("prefs-cavity-ao-select", 180.0_f32),
            ("prefs-denoise-toggle", 24.0_f32),
        ] {
            let b = ntree
                .find_view_by_key(key)
                .and_then(|id| ntree.get_bounds(id))
                .unwrap_or_else(|| panic!("Neural Models tab missing widget '{key}'"));
            assert!(
                b.width >= min_w && b.height >= 16.0,
                "Neural Models widget '{key}' collapsed: {b:?}"
            );
        }

        // Turning all neural models off switches the quick action to Enable Recommended, and Cancel reverts cleanly.
        ui.disable_all_neural_preferences_draft();
        let off_shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
        let mut offtree = ViewTree::new(off_shell).expect("prefs neural off tree");
        offtree
            .compute_layout(560.0, 568.0)
            .expect("prefs neural off layout");
        assert!(
            offtree
                .find_view_by_key("prefs-neural-enable-all-btn")
                .is_some(),
            "Enable Recommended button must appear when all 6 neural models are disabled"
        );
        ui.cancel_preferences_dialog(&state);
        assert!(
            ui.prefs_fire_warmstart_toggle.get_untracked(),
            "Cancel must revert draft neural toggles to pre-open snapshot"
        );
    }

    #[test]
    fn shortcuts_dialog_shell_holds_layout_invariants() {
        LatticeTheme::install_context();
        let ui = WorkbenchUi::new();
        ui.shortcuts_open.set(true);

        let shell = crate::shortcuts_dialog::build_shortcuts_shell(&ui);
        let mut tree = ViewTree::new(shell).expect("shortcuts dialog tree");
        tree.compute_layout(680.0, 500.0)
            .expect("shortcuts dialog layout");

        let grid = tree
            .find_view_by_key("shortcuts-directory-grid")
            .and_then(|id| tree.get_bounds(id))
            .expect("shortcuts directory grid must have layout");
        assert!(
            grid.width >= 500.0 && grid.height >= 100.0,
            "shortcuts directory grid collapsed: {grid:?}"
        );
        let vp = tree
            .find_view_by_key("shortcuts-scroll-scroll-viewport")
            .and_then(|id| tree.get_bounds(id))
            .expect("shortcuts scroll viewport must have layout");
        assert!(
            vp.width >= 500.0 && vp.height >= 200.0,
            "shortcuts scroll viewport collapsed: vp={vp:?}"
        );
        let footer = tree
            .find_view_by_key("dialog-shell-footer")
            .and_then(|id| tree.get_bounds(id))
            .expect("shortcuts dialog footer must exist");
        assert!(
            footer.height >= 36.0,
            "shortcuts footer collapsed: {footer:?}"
        );
    }

    #[test]
    fn app_menu_bar_populates_all_five_top_level_menus() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        let menus = crate::menu::build_app_menu_bar(&state, &ui);
        assert_eq!(menus.len(), 5, "expected File, Edit, View, Physics, Help");
    }

    #[test]
    fn recipe_editor_drawer_tab_lays_out_and_compiles_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.open_recipe_editor(&state);

        // Compile starter template from editor and verify success status.
        crate::recipe_editor::compile_and_load_recipe_from_editor(&state, &ui, false);
        assert!(
            matches!(
                ui.recipe_editor_status.get_untracked(),
                crate::recipe_editor::RecipeCompileStatus::Success(_)
            ),
            "expected starter recipe to compile cleanly"
        );

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("recipe editor view tree");
            tree.compute_layout(w, h).expect("recipe editor layout");

            let tab_btn = tree
                .find_view_by_key("drawer-tab-recipe-editor")
                .and_then(|id| tree.get_bounds(id))
                .expect("drawer-tab-recipe-editor must have layout");
            assert!(
                tab_btn.width >= 32.0 && tab_btn.height >= 24.0,
                "Recipe Editor tab collapsed at {w}x{h}: {tab_btn:?}"
            );

            let build_btn = tree
                .find_view_by_key("recipe-editor-build-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("recipe-editor-build-btn must have layout");
            assert!(
                build_btn.width >= 32.0 && build_btn.height >= 24.0,
                "Build & Load button collapsed at {w}x{h}: {build_btn:?}"
            );

            let editor = tree
                .find_view_by_key("eutactic-recipe-code-editor")
                .and_then(|id| tree.get_bounds(id))
                .expect("eutactic-recipe-code-editor must have layout");
            assert!(
                editor.width >= 400.0 && editor.height >= 96.0,
                "TOML code editor collapsed at {w}x{h}: {editor:?}"
            );
        }

        // Introduce invalid TOML and verify error diagnostic status is reported cleanly.
        ui.recipe_editor.set_text("name = [unclosed\n");
        crate::recipe_editor::compile_and_load_recipe_from_editor(&state, &ui, false);
        assert!(
            matches!(
                ui.recipe_editor_status.get_untracked(),
                crate::recipe_editor::RecipeCompileStatus::Error(_)
            ),
            "expected broken TOML to report RecipeCompileStatus::Error"
        );
    }

    #[test]
    fn build_place_mechanosynthesis_tab_lays_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let built = eutactic_cad::build_preset(
            &eutactic_cad::PresetParams::default_for(PresetKind::Diamond100Seed),
            &eutactic_core::BuildBudget::default(),
        )
        .expect("diamond 100 seed build");
        {
            let mut st = state.borrow_mut();
            st.params = eutactic_cad::PresetParams::default_for(PresetKind::Diamond100Seed);
            st.assembly = built.assembly;
            st.drc = built.drc;
            let _ = st.auto_pick_next_mechanosynth_site();
        }

        let ui = WorkbenchUi::new();
        ui.workbench_mode.set(WorkbenchMode::Place);
        ui.drawer_open.set(true);
        ui.drawer_tab.set(6);

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("mechanosynth view tree");
            tree.compute_layout(w, h).expect("mechanosynth layout");

            let mode_btn = tree
                .find_view_by_key(WorkbenchMode::Place.widget_key())
                .and_then(|id| tree.get_bounds(id))
                .expect("Place mode segment must have layout");
            assert!(
                mode_btn.width >= 12.0 && mode_btn.height >= 16.0,
                "Place mode button collapsed at {w}x{h}: {mode_btn:?}"
            );

            let tab_btn = tree
                .find_view_by_key("drawer-tab-build-place")
                .and_then(|id| tree.get_bounds(id))
                .expect("drawer-tab-build-place must have layout");
            assert!(
                tab_btn.width >= 15.0 && tab_btn.height >= 14.0,
                "Build / Place dock header collapsed at {w}x{h}: {tab_btn:?}"
            );

            let controls = tree
                .find_view_by_key("mechanosynth-controls-bar")
                .and_then(|id| tree.get_bounds(id))
                .expect("mechanosynth controls bar must have layout");
            assert!(
                controls.width >= 500.0 && controls.height >= 28.0,
                "mechanosynth controls bar collapsed at {w}x{h}: {controls:?}"
            );
            let summary = tree
                .find_view_by_key("mechanosynth-summary-row")
                .and_then(|id| tree.get_bounds(id))
                .expect("mechanosynth summary row must have layout");
            assert!(
                summary.width >= 500.0 && summary.height >= 64.0,
                "mechanosynth summary row collapsed at {w}x{h}: {summary:?}"
            );
        }
    }

    #[test]
    fn machine_sim_drawer_tab_lays_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let built = eutactic_cad::build_preset(
            &eutactic_cad::PresetParams::default_for(PresetKind::PlanetaryReducer),
            &eutactic_core::BuildBudget::default(),
        )
        .expect("planetary reducer build");
        {
            let mut st = state.borrow_mut();
            st.params = eutactic_cad::PresetParams::default_for(PresetKind::PlanetaryReducer);
            st.assembly = built.assembly;
            st.drc = built.drc;
            st.init_machine_sim();
            st.step_machine_sim(200);
        }

        let ui = WorkbenchUi::new();
        ui.workbench_mode.set(WorkbenchMode::Simulate);
        ui.drawer_open.set(true);
        ui.drawer_tab.set(7);

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("machine sim view tree");
            tree.compute_layout(w, h).expect("machine sim layout");

            let mode_btn = tree
                .find_view_by_key(WorkbenchMode::Simulate.widget_key())
                .and_then(|id| tree.get_bounds(id))
                .expect("Simulate mode segment must have layout");
            assert!(
                mode_btn.width >= 12.0 && mode_btn.height >= 16.0,
                "Simulate mode button collapsed at {w}x{h}: {mode_btn:?}"
            );

            let tab_btn = tree
                .find_view_by_key("drawer-tab-machine-sim")
                .and_then(|id| tree.get_bounds(id))
                .expect("drawer-tab-machine-sim must have layout");
            assert!(
                tab_btn.width >= 15.0 && tab_btn.height >= 14.0,
                "Machine Sim dock header collapsed at {w}x{h}: {tab_btn:?}"
            );

            let controls = tree
                .find_view_by_key("machine-controls-bar")
                .and_then(|id| tree.get_bounds(id))
                .expect("machine controls bar must have layout");
            assert!(
                controls.width >= 500.0 && controls.height >= 28.0,
                "machine controls bar collapsed at {w}x{h}: {controls:?}"
            );

            let summary = tree
                .find_view_by_key("machine-summary-row")
                .and_then(|id| tree.get_bounds(id))
                .expect("machine summary row must have layout");
            assert!(
                summary.width >= 500.0 && summary.height >= 64.0,
                "machine summary row collapsed at {w}x{h}: {summary:?}"
            );

            let env_btn = tree
                .find_view_by_key("machine-check-envelope-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("machine-check-envelope-btn must have layout");
            assert!(
                env_btn.width >= 32.0 && env_btn.height >= 20.0,
                "Check Motion Envelope button collapsed at {w}x{h}: {env_btn:?}"
            );

            let driven_md_btn = tree
                .find_view_by_key("machine-driven-md-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("machine-driven-md-btn must have layout");
            assert!(
                driven_md_btn.width >= 32.0 && driven_md_btn.height >= 20.0,
                "Full-Atom MD button collapsed at {w}x{h}: {driven_md_btn:?}"
            );

            let overlay_chip = tree
                .find_view_by_key("viewport-physics-overlays-chip")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-physics-overlays-chip must have layout");
            assert!(
                overlay_chip.width >= 90.0 && overlay_chip.height >= 24.0,
                "Viewport physics overlays chip collapsed at {w}x{h}: {overlay_chip:?}"
            );
        }
    }

    #[test]
    fn factory_drawer_tab_lays_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.workbench_mode.set(WorkbenchMode::Factory);
        ui.drawer_open.set(true);
        ui.drawer_tab.set(8);

        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("factory view tree");
            tree.compute_layout(w, h).expect("factory layout");

            let switcher = tree
                .find_view_by_key("workbench-mode-switcher")
                .and_then(|id| tree.get_bounds(id))
                .expect("workbench-mode-switcher must have layout");
            assert!(
                switcher.width >= 60.0 && switcher.height >= 24.0,
                "Workbench mode switcher collapsed at {w}x{h}: {switcher:?}"
            );

            let tab_btn = tree
                .find_view_by_key("drawer-tab-factory")
                .and_then(|id| tree.get_bounds(id))
                .expect("drawer-tab-factory must have layout");
            assert!(
                tab_btn.width >= 15.0 && tab_btn.height >= 14.0,
                "Factory dock header collapsed at {w}x{h}: {tab_btn:?}"
            );

            let controls = tree
                .find_view_by_key("factory-controls-bar")
                .and_then(|id| tree.get_bounds(id))
                .expect("factory controls bar must have layout");
            assert!(
                controls.width >= 500.0 && controls.height >= 28.0,
                "factory controls bar collapsed at {w}x{h}: {controls:?}"
            );

            let summary = tree
                .find_view_by_key("factory-summary-row")
                .and_then(|id| tree.get_bounds(id))
                .expect("factory summary row must have layout");
            assert!(
                summary.width >= 500.0 && summary.height >= 64.0,
                "factory summary row collapsed at {w}x{h}: {summary:?}"
            );

            let preflight = tree
                .find_view_by_key("factory-preflight-bar")
                .and_then(|id| tree.get_bounds(id))
                .expect("factory preflight bar must have layout when Active Assembly is targeted");
            assert!(
                preflight.width >= 500.0 && preflight.height >= 24.0,
                "factory preflight bar collapsed at {w}x{h}: {preflight:?}"
            );
        }
    }

    #[test]
    fn phase2_non_destructive_mode_switching_and_unified_active_assembly_workflows() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        let original_name = state.borrow().assembly.name.clone();
        let original_atoms = state.borrow().assembly.atoms.len();
        assert!(original_atoms > 100);

        // 1. Switching across all 4 modes must NEVER silently replace the active assembly.
        for mode in [
            WorkbenchMode::Place,
            WorkbenchMode::Simulate,
            WorkbenchMode::Factory,
            WorkbenchMode::Design,
        ] {
            ui.set_workbench_mode(mode, &state);
            let st = state.borrow();
            assert_eq!(st.active_mode, mode);
            assert_eq!(
                st.assembly.name, original_name,
                "mode switch to {mode:?} unexpectedly replaced active assembly"
            );
            assert_eq!(
                st.assembly.atoms.len(),
                original_atoms,
                "mode switch to {mode:?} changed atom count"
            );
        }

        // 2. Design -> Place on the default bearing (non-seed): Auto-Pick Best Exposed Site + 3D approach cone.
        ui.set_workbench_mode(WorkbenchMode::Place, &state);
        {
            let mut st = state.borrow_mut();
            let (_op, atom_idx) = st
                .auto_pick_next_mechanosynth_site()
                .expect("auto-pick best exposed site on bearing");
            assert!(atom_idx < st.assembly.atoms.len());
            let cone = st
                .active_place_approach_overlay()
                .expect("3D approach cone overlay must activate in Place mode");
            assert!(cone.jitter_radius_a > 0.05);
            assert!(cone.approach_dir.length() > 0.9);
        }

        // 3. Design -> Simulate on the default bearing: interactive per-joint setup + Sync to Recipe.
        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
        {
            let mut st = state.borrow_mut();
            let sim = st
                .machine_sim
                .as_mut()
                .expect("bearing mates must auto-generate MachineSpec");
            assert!(!sim.spec.joints.is_empty());
            let was_driven = sim.is_joint_driven(0);
            assert!(sim.set_joint_driven(0, !was_driven));
            assert_eq!(sim.is_joint_driven(0), !was_driven);
            let _ = sim.set_joint_pmf_amplitude(0, 18.5);
        }
        ui.sync_machine_to_recipe(&state);
        let editor_txt = ui.recipe_editor.snapshot().to_string();
        assert!(
            editor_txt.contains("[machine]") && editor_txt.contains("pmf_amplitude_mev = 18.5"),
            "Sync to Recipe must emit formatted [machine] TOML, got:\n{editor_txt}"
        );

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("simulate setup view tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("simulate setup layout");
        let setup_bar = tree
            .find_view_by_key("machine-joint-setup-bar")
            .and_then(|id| tree.get_bounds(id))
            .expect("machine-joint-setup-bar must have layout");
        assert!(setup_bar.width >= 100.0 && setup_bar.height >= 20.0);

        // 4. Design -> Factory preflight & Open Grown Part in Design round-trip.
        ui.set_workbench_mode(WorkbenchMode::Factory, &state);
        {
            let st = state.borrow();
            let pf = st
                .factory_preflight
                .as_ref()
                .expect("Factory mode must compute CAM preflight on active assembly");
            assert_eq!(pf.total_atom_count, original_atoms);
        }
        let grown_rod = eutactic_cad::build_factory_target(
            eutactic_cad::FactoryTargetParams::default(),
            &eutactic_core::BuildBudget::default(),
        )
        .expect("factory target")
        .assembly;
        let grown_atoms = grown_rod.atoms.len();
        state.borrow_mut().factory_workpiece = Some(grown_rod);
        ui.open_grown_part_in_design(&state);
        {
            let st = state.borrow();
            assert_eq!(st.active_mode, WorkbenchMode::Design);
            assert_eq!(st.assembly.atoms.len(), grown_atoms);
            assert_eq!(st.drc.error_count, 0);
            assert!(!st.undo_stack.is_empty());
        }
    }

    #[test]
    fn phase3_visual_part_authoring_click_to_mate_and_transform_gizmo_lay_out_cleanly() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Fork built-in preset as editable recipe, add a visual Diamond Cylinder, apply a bore cut,
        //    add a coupled Gear Mesh mate, and confirm TOML stays valid and round-trips cleanly.
        {
            let mut st = state.borrow_mut();
            let (_name, toml0) = st
                .fork_preset_as_editable_recipe()
                .expect("fork preset as editable recipe");
            assert!(toml0.contains("[[parts]]"));
            let (_desc_add, toml1) = st
                .visual_add_part(eutactic_cad::VisualPartTemplate::DiamondCylinder)
                .expect("add visual diamond cylinder");
            assert!(toml1.contains("cylinder"));
            let new_idx = st.active_recipe.as_ref().expect("recipe").parts.len() - 1;
            let (_desc_bool, toml2) = st
                .visual_apply_boolean(
                    new_idx,
                    eutactic_cad::VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
                )
                .expect("apply concentric bore");
            assert!(toml2.contains("subtract"));
            let (_desc_mate, toml3) = st
                .visual_add_mate(
                    u16::try_from(new_idx).unwrap_or(0),
                    Some(1),
                    eutactic_cad::VisualMateKind::GearMesh,
                )
                .expect("add gear mesh mate");
            assert!(toml3.contains("coupled_to"));

            // Verify Undo reverts the last recipe AST mutation cleanly.
            let prev_mates = st.active_recipe.as_ref().expect("rec").mates.len();
            assert!(st.undo_direct_edit());
            assert!(st.active_recipe.as_ref().expect("rec").mates.len() < prev_mates);
        }

        // 2. Enable 3D Part Transform Gizmo on selected Part 1 and verify live clearance readout + layout invariants.
        {
            let mut st = state.borrow_mut();
            st.selected_part = Some(1);
            st.set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Translate);
            let overlay = st
                .active_transform_gizmo_overlay()
                .expect("transform gizmo overlay active in Design mode");
            assert_eq!(overlay.mode, crate::renderer::TransformGizmoMode::Translate);
            assert!(overlay.scale >= 8.0);
            st.gizmo_dragging = true;
            st.gizmo_drag_part_id = 1;
            st.transform_gizmo_axis = Some(crate::renderer::TransformGizmoAxis::X);
            st.gizmo_drag_delta_a = glam::Vec3::new(1.5, 0.0, 0.0);
            st.gizmo_drag_min_clearance_a = st.compute_dragged_part_min_clearance();
            assert!(st.gizmo_drag_min_clearance_a.is_some());
        }

        ui.sec_mate_open.set(true);
        for (w, h) in [(1360.0, 840.0), (960.0, 600.0)] {
            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("phase3 view tree");
            tree.compute_layout(w, h).expect("phase3 layout");

            let gizmo_chip = tree
                .find_view_by_key("viewport-transform-gizmo-chip")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-transform-gizmo-chip must have layout");
            assert!(
                gizmo_chip.width >= 80.0 && gizmo_chip.height >= 24.0,
                "Transform gizmo chip collapsed at {w}x{h}: {gizmo_chip:?}"
            );

            let clr_badge = tree
                .find_view_by_key("viewport-gizmo-clearance-badge")
                .and_then(|id| tree.get_bounds(id))
                .expect("live clearance badge must appear while dragging gizmo");
            assert!(clr_badge.width >= 10.0 && clr_badge.height >= 14.0);

            let add_row = tree
                .find_view_by_key("cad-add-part-row")
                .and_then(|id| tree.get_bounds(id))
                .expect("cad-add-part-row must have layout");
            assert!(add_row.width >= 160.0 && add_row.height >= 24.0);

            let mate_card = tree
                .find_view_by_key("cad-click-to-mate-card")
                .and_then(|id| tree.get_bounds(id))
                .expect("cad-click-to-mate-card must have layout");
            assert!(mate_card.width >= 160.0 && mate_card.height >= 64.0);
        }
    }

    #[test]
    fn mate_slider_scrubbing_pauses_simulation_without_stalling_ui_or_rebuilding_shell() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // Start a live multibody simulation in Simulate mode (the exact freeze trigger).
        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
        {
            let mut st = state.borrow_mut();
            st.init_machine_sim();
            st.machine_playing = true;
            st.gpu_dirty = false;
            st.machine_transforms_dirty = false;
        }

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("mate scrub view tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("mate scrub layout");

        let slider_bounds = tree
            .find_view_by_key("inspector-mate-slider")
            .and_then(|id| tree.get_bounds(id))
            .expect("inspector-mate-slider must be present and laid out");
        assert!(
            slider_bounds.width >= 80.0 && slider_bounds.height >= 10.0,
            "mate slider collapsed: {slider_bounds:?}"
        );

        let mut interaction = lumina::InteractionContext::new();
        let rev_before = ui.scene_rev.get_untracked();
        let scrub_start = web_time::Instant::now();

        // 1. PointerDown on the mate slider while simulation is playing pauses playback once.
        let down_x = slider_bounds.x + slider_bounds.width * 0.25;
        let mid_y = slider_bounds.y + slider_bounds.height * 0.5;
        let mut ev_down = lumina::PointerEvent::new(down_x, mid_y);
        ev_down.buttons_down = 1;
        tree.handle_pointer_event(&mut interaction, ev_down, lumina::PointerEventKind::Down);

        let rev_after_down = ui.scene_rev.get_untracked();
        assert_eq!(
            rev_after_down,
            rev_before + 1,
            "first scrub event should bump scene_rev once to update Play/Pause state"
        );
        {
            let st = state.borrow();
            assert!(
                !st.machine_playing,
                "scrubbing the mate slider must pause active machine playback"
            );
            assert!(
                st.machine_transforms_dirty && !st.machine_part_transforms.is_empty(),
                "scrubbing must push lightweight GPU part_transforms"
            );
            assert!(
                st.pending_pose_eval_at.is_some(),
                "DRC/force evaluation must be debounced off the UI thread"
            );
        }

        // Clear the one-time initial gizmo gpu_dirty pulse and simulate 25 continuous drag moves.
        state.borrow_mut().gpu_dirty = false;
        for step in 1..=25 {
            let frac = 0.25 + 0.55 * (step as f32 / 25.0);
            let mut ev_move =
                lumina::PointerEvent::new(slider_bounds.x + slider_bounds.width * frac, mid_y);
            ev_move.buttons_down = 1;
            tree.handle_pointer_event(&mut interaction, ev_move, lumina::PointerEventKind::Move);
        }
        let elapsed_ms = scrub_start.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(
            ui.scene_rev.get_untracked(),
            rev_after_down,
            "continuous slider drag moves must not rebuild the full workbench shell"
        );
        assert!(
            !state.borrow().gpu_dirty,
            "continuous slider drag moves must not trigger full atom_buf / AO re-uploads"
        );
        assert!(
            elapsed_ms < 250.0,
            "25 mate-slider drag events took {elapsed_ms:.1} ms (must stay sub-millisecond per tick)"
        );
        let final_angle = state
            .borrow()
            .assembly
            .mates
            .first()
            .and_then(eutactic_core::KinematicMate::scalar_range)
            .map(|(v, _, _, _)| v)
            .expect("mate scalar");
        assert!(
            final_angle > 180.0,
            "mate angle should reflect dragged slider position, got {final_angle:.1}"
        );

        let ev_up = lumina::PointerEvent::new(slider_bounds.x + slider_bounds.width * 0.8, mid_y);
        tree.handle_pointer_event(&mut interaction, ev_up, lumina::PointerEventKind::Up);
    }

    #[test]
    fn phase4_project_bundle_roundtrip_and_export_review_package_layout() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Mutate session (fork recipe, add caliper, add camera bookmark, toggle overlays/cutaways).
        let json_str = {
            let mut st = state.borrow_mut();
            st.fork_preset_as_editable_recipe()
                .expect("fork preset to recipe");
            st.caliper_atoms = vec![0, 1];
            st.view.slice_x = 0.62;
            st.view.cut_housing_only = true;
            st.view.overlay_bearing_clearance = true;
            st.view.render_style = crate::renderer::RenderStyle::BallAndStick;
            st.add_camera_bookmark("Inspection Cutaway");
            let bundle = st.export_project_bundle(WorkbenchMode::Simulate);
            bundle.to_json_string().expect("serialize .eutactic bundle")
        };

        // 2. Round-trip into a fresh WorkbenchState and verify full session fidelity.
        let fresh = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let parsed =
            eutactic_cad::ProjectBundle::from_json_str(&json_str).expect("parse .eutactic bundle");
        let restored_mode = fresh
            .borrow_mut()
            .load_project_bundle(parsed)
            .expect("load project bundle");
        assert_eq!(restored_mode, WorkbenchMode::Simulate);
        {
            let st = fresh.borrow();
            assert!(st.active_recipe.is_some());
            assert_eq!(st.caliper_atoms, vec![0, 1]);
            assert!((st.view.slice_x - 0.62).abs() < 1e-4);
            assert!(st.view.cut_housing_only);
            assert!(st.view.overlay_bearing_clearance);
            assert_eq!(
                st.view.render_style,
                crate::renderer::RenderStyle::BallAndStick
            );
            assert_eq!(st.camera_bookmarks.len(), 1);
            assert_eq!(st.camera_bookmarks[0].name, "Inspection Cutaway");
            assert_eq!(st.drc.error_count, 0);
        }

        // 3. Verify Export modal lays out the Engineering Review Package button cleanly on Tab 1.
        ui.open_export_dialog(&state);
        ui.export_tab.set(1);
        let shell = crate::export_dialog::build_export_shell(&state, &ui);
        let mut tree = ViewTree::new(shell).expect("export dialog tree");
        tree.compute_layout(620.0, 525.0)
            .expect("export dialog layout");
        let review_btn = tree
            .find_view_by_key("export-review-package-btn")
            .and_then(|id| tree.get_bounds(id))
            .expect("export-review-package-btn must have layout");
        assert!(
            review_btn.width >= 200.0 && review_btn.height >= 24.0,
            "Engineering Review Package button collapsed: {review_btn:?}"
        );
        let footer = tree
            .find_view_by_key("dialog-shell-footer")
            .and_then(|id| tree.get_bounds(id))
            .expect("export dialog footer must exist");
        assert!(footer.height >= 36.0, "export footer collapsed: {footer:?}");
        ui.export_tab.set(0);

        // 4. Verify Camera Bookmarks card & Gizmo hover badge lay out cleanly in the main shell.
        ui.export_open.set(false);
        {
            let mut st = fresh.borrow_mut();
            st.set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Translate);
            st.transform_gizmo_axis = Some(crate::renderer::TransformGizmoAxis::Z);
            st.gizmo_dragging = false;
        }
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let shell_root = build_workbench_shell(&fresh, &ui, placeholder_vp);
        let mut main_tree = ViewTree::new(shell_root).expect("hardening main tree");
        main_tree
            .compute_layout(1360.0, 840.0)
            .expect("hardening main layout");
        let bm_card = main_tree
            .find_view_by_key("inspector-camera-bookmarks-card")
            .and_then(|id| main_tree.get_bounds(id))
            .expect("inspector-camera-bookmarks-card must have layout");
        assert!(
            bm_card.width >= 160.0 && bm_card.height >= 40.0,
            "camera bookmarks card collapsed: {bm_card:?}"
        );
        let bm_btn = main_tree
            .find_view_by_key("inspector-camera-bookmark-0")
            .and_then(|id| main_tree.get_bounds(id))
            .expect("saved camera bookmark button must have layout");
        assert!(bm_btn.width >= 100.0 && bm_btn.height >= 24.0);
        let hover_badge = main_tree
            .find_view_by_key("viewport-gizmo-hover-badge")
            .and_then(|id| main_tree.get_bounds(id))
            .expect("gizmo hover badge must appear when hovering an axis");
        assert!(hover_badge.width >= 10.0 && hover_badge.height >= 14.0);
    }

    #[test]
    fn wave1_new_machine_wizard_selected_part_properties_and_feature_stack_layout() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Verify New Nanomechanical Machine starter wizard modal shell lays out cleanly.
        ui.open_new_machine_dialog(&state);
        let wizard_shell = crate::new_machine_dialog::build_new_machine_shell(&state, &ui);
        let mut wiz_tree = ViewTree::new(wizard_shell).expect("new machine wizard tree");
        wiz_tree
            .compute_layout(560.0, 480.0)
            .expect("new machine wizard layout");
        let name_input = wiz_tree
            .find_view_by_key("new-machine-name-input")
            .and_then(|id| wiz_tree.get_bounds(id))
            .expect("new-machine-name-input must have layout");
        assert!(name_input.width >= 200.0 && name_input.height >= 24.0);
        for idx in 0..eutactic_cad::NewMachineTemplate::ALL.len() {
            let card = wiz_tree
                .find_view_by_key(&format!("new-machine-card-{idx}"))
                .and_then(|id| wiz_tree.get_bounds(id))
                .expect("starter card must have layout");
            assert!(
                card.width >= 200.0 && card.height >= 16.0,
                "starter card {idx} collapsed: {card:?}"
            );
        }
        let footer = wiz_tree
            .find_view_by_key("dialog-shell-footer")
            .and_then(|id| wiz_tree.get_bounds(id))
            .expect("wizard footer must exist");
        assert!(footer.height >= 36.0);

        // 2. Create a Spur Gear Train machine, cut a bore into gear 0, and verify Selected Part Properties,
        //    CSG Feature Stack removal button, and Authored Mates list lay out cleanly.
        ui.new_machine_open.set(false);
        {
            let mut st = state.borrow_mut();
            let (_name, _toml) = st
                .create_new_machine(eutactic_cad::NewMachineTemplate::SpurGearTrain, None)
                .expect("create spur gear train");
            let (_desc, _toml2) = st
                .visual_apply_boolean(
                    0,
                    eutactic_cad::VisualBooleanOp::ConcentricBore { radius_a: 4.0 },
                )
                .expect("cut bore");
            let rec = st.active_recipe.clone().expect("active recipe");
            let built = eutactic_cad::build_recipe(&rec, &eutactic_core::BuildBudget::default())
                .expect("build spur gear train");
            st.assembly = built.assembly;
            st.drc = built.drc;
        }
        ui.sec_mate_open.set(true);
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("wave1 main tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("wave1 main layout");

        let props_card = tree
            .find_view_by_key("part-properties-card")
            .and_then(|id| tree.get_bounds(id))
            .expect("part-properties-card must have layout");
        assert!(
            props_card.width >= 160.0 && props_card.height >= 120.0,
            "part-properties-card collapsed: {props_card:?}"
        );
        let apply_dims = tree
            .find_view_by_key("part-apply-dims-btn")
            .and_then(|id| tree.get_bounds(id))
            .expect("part-apply-dims-btn must have layout");
        assert!(apply_dims.width >= 120.0 && apply_dims.height >= 24.0);
        let csg_remove = tree
            .find_view_by_key("part-csg-remove-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("part-csg-remove-0 must appear in CSG feature stack");
        assert!(csg_remove.width >= 18.0 && csg_remove.height >= 18.0);
        let mate_remove = tree
            .find_view_by_key("cad-mate-remove-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("cad-mate-remove-0 must appear in authored mates list");
        assert!(mate_remove.width >= 18.0 && mate_remove.height >= 18.0);
    }

    #[test]
    fn wave2_export_samson_and_roundtrip_verification_modal_layout() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Verify upgraded Export modal (LAMMPS tab + SAMSON/Review tab) lays out cleanly.
        ui.open_export_dialog(&state);
        ui.export_tab.set(0);
        let export_shell = crate::export_dialog::build_export_shell(&state, &ui);
        let mut exp_tree = ViewTree::new(export_shell).expect("wave2 export tree");
        exp_tree
            .compute_layout(640.0, 560.0)
            .expect("wave2 export layout");
        let groups_toggle = exp_tree
            .find_view_by_key("export-part-groups-toggle")
            .and_then(|id| exp_tree.get_bounds(id))
            .expect("export-part-groups-toggle must have layout");
        assert!(groups_toggle.width >= 24.0 && groups_toggle.height >= 16.0);
        let footer = exp_tree
            .find_view_by_key("dialog-shell-footer")
            .and_then(|id| exp_tree.get_bounds(id))
            .expect("export footer must exist");
        assert!(footer.height >= 36.0);

        ui.export_tab.set(1);
        let samson_shell = crate::export_dialog::build_export_shell(&state, &ui);
        let mut samson_tree = ViewTree::new(samson_shell).expect("wave2 export samson tree");
        samson_tree
            .compute_layout(640.0, 560.0)
            .expect("wave2 export samson layout");
        let samson_btn = samson_tree
            .find_view_by_key("export-samson-btn")
            .and_then(|id| samson_tree.get_bounds(id))
            .expect("export-samson-btn must have layout");
        assert!(samson_btn.width >= 200.0 && samson_btn.height >= 24.0);
        ui.export_tab.set(0);

        // 2. Round-trip SAMSON .mol2 export through compare_relaxed_structure_text and verify modal layout.
        ui.export_open.set(false);
        {
            let mut st = state.borrow_mut();
            let mol2 = eutactic_phys::export_mol2_string(&st.assembly).expect("export mol2");
            let rep = st
                .compare_relaxed_structure_text(&mol2, "bearing_relaxed.mol2")
                .expect("compare relaxed mol2");
            assert_eq!(rep.verdict, eutactic_phys::RoundTripVerdict::Intact);
            assert!(rep.overall_rmsd_a < 1.0e-3);
        }
        ui.roundtrip_open.set(true);
        let rt_shell = crate::roundtrip_dialog::build_roundtrip_shell(&state, &ui);
        let mut rt_tree = ViewTree::new(rt_shell).expect("roundtrip modal tree");
        rt_tree
            .compute_layout(640.0, 490.0)
            .expect("roundtrip modal layout");
        let badge = rt_tree
            .find_view_by_key("roundtrip-verdict-badge")
            .and_then(|id| rt_tree.get_bounds(id))
            .expect("roundtrip-verdict-badge must have layout");
        assert!(badge.width >= 10.0 && badge.height >= 14.0);
        let worst_btn = rt_tree
            .find_view_by_key("roundtrip-inspect-worst-btn")
            .and_then(|id| rt_tree.get_bounds(id))
            .expect("roundtrip-inspect-worst-btn must have layout");
        assert!(
            worst_btn.width >= 24.0 && worst_btn.height >= 24.0,
            "inspect worst button collapsed: {worst_btn:?}"
        );
    }

    #[test]
    fn wave3_surface_chemistry_doping_weld_and_linked_scaling_card_layout() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            let (_name, _toml) = st
                .create_new_machine(eutactic_cad::NewMachineTemplate::RotaryBearing, None)
                .expect("create rotary bearing");
            let _ = st
                .visual_add_passivation_region(
                    0,
                    eutactic_cad::VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
                    eutactic_cad::RecipePassivantKind::Fluorine,
                )
                .expect("add F raceway");
            let _ = st
                .visual_add_substitution(
                    0,
                    eutactic_cad::VisualSurfaceZone::OuterRimBand {
                        inner_radius_a: 15.0,
                    },
                    eutactic_cad::VisualDopingPreset::SiliconTensionBand,
                )
                .expect("add Si band");
            let _ = st
                .visual_link_concentric_clearance(0, 1, 3.4)
                .expect("link clearance");
            let rec = st.active_recipe.clone().expect("active recipe");
            ui.sync_recipe_param_inputs(&rec);
            let built = eutactic_cad::build_recipe(&rec, &eutactic_core::BuildBudget::default())
                .expect("build wave3 bearing");
            assert_eq!(
                built.drc.error_count,
                0,
                "wave3 bearing DRC findings: {:?}",
                built.drc.findings.iter().take(8).collect::<Vec<_>>()
            );
            st.assembly = built.assembly;
            st.drc = built.drc;
        }
        ui.sec_chemistry_open.set(true);
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("wave3 tree");
        tree.compute_layout(1360.0, 840.0).expect("wave3 layout");

        let chem_card = tree
            .find_view_by_key("wave3-chemistry-links-card")
            .and_then(|id| tree.get_bounds(id))
            .expect("wave3-chemistry-links-card must have layout");
        assert!(
            chem_card.width >= 160.0 && chem_card.height >= 120.0,
            "wave3 card collapsed: {chem_card:?}"
        );
        let pass_rm = tree
            .find_view_by_key("chem-pass-remove-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("chem-pass-remove-0 must appear");
        assert!(pass_rm.width >= 18.0 && pass_rm.height >= 18.0);
        let sub_rm = tree
            .find_view_by_key("chem-sub-remove-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("chem-sub-remove-0 must appear");
        assert!(sub_rm.width >= 18.0 && sub_rm.height >= 18.0);
        let link_btn = tree
            .find_view_by_key("chem-link-gap-btn")
            .and_then(|id| tree.get_bounds(id))
            .expect("chem-link-gap-btn must appear");
        assert!(
            link_btn.width >= 24.0 && link_btn.height >= 24.0,
            "link_btn collapsed: {link_btn:?}"
        );
    }

    #[test]
    fn ux_ergonomics_3d_pick_accordions_drift_lens_and_zone_preview() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            let _ = st
                .create_new_machine(eutactic_cad::NewMachineTemplate::RotaryBearing, None)
                .expect("create rotary bearing");
            let rec = st.active_recipe.clone().expect("active recipe");
            let built = eutactic_cad::build_recipe(&rec, &eutactic_core::BuildBudget::default())
                .expect("build bearing");
            st.assembly = built.assembly;
            st.drc = built.drc;

            // 1. Plain-clicking an atom on Part 1 (CNT shaft) selects Part 1 directly!
            let shaft_atom = st
                .assembly
                .atoms
                .iter()
                .position(|a| a.part_id == 1)
                .expect("shaft atom must exist");
            st.select_atom_for_caliper(Some(shaft_atom), false);
            assert_eq!(st.selected_part, Some(1));

            // Shift+Click appends to caliper without changing selected_part.
            let housing_atom = st
                .assembly
                .atoms
                .iter()
                .position(|a| a.part_id == 0)
                .expect("housing atom must exist");
            st.select_atom_for_caliper(Some(housing_atom), true);
            assert_eq!(st.selected_part, Some(1));

            // 2. Round-trip comparison populates per-atom displacements for RelaxedDrift lens.
            let mol2 = eutactic_phys::export_mol2_string(&st.assembly).expect("export mol2");
            let rep = st
                .compare_relaxed_structure_text(&mol2, "bearing_relaxed.mol2")
                .expect("compare relaxed");
            assert_eq!(rep.per_atom_disp_a.len(), st.assembly.atoms.len());
        }

        // 3. Expanding Surface Chemistry activates live 3D zone boundary wireframe preview.
        ui.sec_chemistry_open.set(true);
        ui.sync_chemistry_preview(&state);
        assert!(state.borrow().chem_zone_preview.is_some());
        ui.sec_chemistry_open.set(false);
        ui.sync_chemistry_preview(&state);
        assert!(state.borrow().chem_zone_preview.is_none());

        // 4. Round-trip modal surfaces the 3D Drift Map button cleanly.
        ui.roundtrip_open.set(true);
        let rt_shell = crate::roundtrip_dialog::build_roundtrip_shell(&state, &ui);
        let mut rt_tree = ViewTree::new(rt_shell).expect("rt tree");
        rt_tree.compute_layout(640.0, 490.0).expect("rt layout");
        let drift_btn = rt_tree
            .find_view_by_key("roundtrip-drift-lens-btn")
            .and_then(|id| rt_tree.get_bounds(id))
            .expect("roundtrip-drift-lens-btn must appear");
        assert!(drift_btn.width >= 24.0 && drift_btn.height >= 24.0);

        // 5. Collapsed accordions keep Inspector compact with all header toggles visible.
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("accordion tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("accordion layout");
        for key in [
            "part-props-accordion-btn",
            "cad-mate-accordion-btn",
            "chem-accordion-btn",
            "cutaway-accordion-btn",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .expect("accordion header must have layout");
            assert!(
                b.width >= 80.0 && b.height >= 20.0,
                "{key} collapsed: {b:?}"
            );
        }
    }

    #[test]
    fn pro_ux_command_palette_lens_legend_context_menu_and_drc_autofix() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            let _ = st
                .create_new_machine(eutactic_cad::NewMachineTemplate::RotaryBearing, None)
                .expect("create rotary bearing");
            let rec = st.active_recipe.clone().expect("active recipe");
            let built = eutactic_cad::build_recipe(&rec, &eutactic_core::BuildBudget::default())
                .expect("build bearing");
            st.assembly = built.assembly;
            st.drc = built.drc;

            // 1. Isolate Part hides all other parts, second toggle restores all.
            let iso_msg = st.toggle_isolate_part(1);
            assert!(iso_msg.contains("Isolated"));
            assert!(st.is_part_isolated(1));
            assert!(!st.assembly.parts[0].visible && st.assembly.parts[1].visible);
            let restore_msg = st.toggle_isolate_part(1);
            assert!(restore_msg.contains("Showing all"));
            assert!(st.assembly.parts[0].visible && st.assembly.parts[1].visible);

            // 2. Switch lens to ClearanceMap to trigger the in-viewport Lens Legend HUD.
            st.view.lens = ViewportLens::ClearanceMap;

            // 3. Inject a DRC finding to verify one-click Auto-Fix button layout & execution.
            st.drc.error_count = 1;
            st.drc.findings.push(DrcFinding {
                rule: DrcRule::InterPartHardClash,
                severity: DrcSeverity::Error,
                primary_atom: 0,
                secondary_atom: Some(1),
                focus_pos: [0.0, 0.0, 0.0],
                summary: "Test clash".to_string(),
                remediation: "Slide clear".to_string(),
            });
            let fix_msg = st
                .auto_fix_drc_finding(DrcRule::InterPartHardClash, 0)
                .expect("auto fix clash");
            assert!(fix_msg.contains("Move gizmo"));
            assert_eq!(
                st.transform_gizmo_mode,
                crate::renderer::TransformGizmoMode::Translate
            );
        }

        // 4. Intent-based Command Palette fuzzy search ("teflon" -> Fluorine passivation!).
        let teflon_hits = crate::command_palette::filter_palette_commands("teflon");
        assert!(
            teflon_hits
                .iter()
                .any(|c| c.id == crate::command_palette::CommandId::FluorinateInnerBore),
            "searching 'teflon' must surface Fluorinate Inner Bore"
        );
        ui.cmd_palette_open.set(true);
        let pal_shell = crate::command_palette::build_command_palette_shell(&state, &ui);
        let mut pal_tree = ViewTree::new(pal_shell).expect("palette tree");
        pal_tree
            .compute_layout(560.0, 440.0)
            .expect("palette layout");
        let row0 = pal_tree
            .find_view_by_key("cmd-palette-row-0")
            .and_then(|id| pal_tree.get_bounds(id))
            .expect("cmd-palette-row-0 must have layout");
        assert!(row0.width >= 300.0 && row0.height >= 28.0);
        ui.cmd_palette_open.set(false);

        // 5. Verify Lens Legend HUD, Unified Part Context Menu card, and DRC Auto-Fix button layout!
        ui.drawer_open.set(true);
        ui.open_part_context_menu(1, 220.0, 180.0);
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("pro ux tree");
        tree.compute_layout(1360.0, 840.0).expect("pro ux layout");

        let legend = tree
            .find_view_by_key("viewport-lens-legend-card")
            .and_then(|id| tree.get_bounds(id))
            .expect("viewport-lens-legend-card must have layout");
        assert!(legend.width >= 120.0 && legend.height >= 20.0);

        let anchor = tree
            .find_view_by_key("eutactic-part-context-menu-anchor")
            .expect("eutactic-part-context-menu-anchor must be mounted in shell");
        let _ = anchor;

        let card_view = crate::viewport_hud::build_part_context_menu_card(&state, &ui);
        let mut ctx_tree = ViewTree::new(card_view).expect("part context menu card tree");
        ctx_tree
            .compute_layout(1360.0, 840.0)
            .expect("part context menu card layout");
        let ctx_menu = ctx_tree
            .find_view_by_key("viewport-part-context-menu")
            .and_then(|id| ctx_tree.get_bounds(id))
            .expect("viewport-part-context-menu must have layout");
        assert!(ctx_menu.width >= 180.0 && ctx_menu.height >= 100.0);

        let drc_fix = tree
            .find_view_by_key("drc-fix-btn-0")
            .and_then(|id| tree.get_bounds(id))
            .expect("drc-fix-btn-0 must have layout");
        assert!(drc_fix.width >= 40.0 && drc_fix.height >= 20.0);
    }

    #[test]
    fn final_form_snap_beam_design_sweep_and_guided_playbook() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            let _ = st
                .create_new_machine(eutactic_cad::NewMachineTemplate::SpurGearTrain, None)
                .expect("create spur gear train");
            let rec = st.active_recipe.clone().expect("active recipe");
            let built = eutactic_cad::build_recipe(&rec, &eutactic_core::BuildBudget::default())
                .expect("build gear train");
            st.assembly = built.assembly;
            st.drc = built.drc;

            // 1. Live 3D closest-pair clearance beam activates when Move gizmo is ON.
            st.selected_part = Some(1);
            st.set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Translate);
            let beam = st
                .active_closest_pair_overlay()
                .expect("closest-pair clearance beam must activate for multi-part Move gizmo");
            assert!(beam.distance_a > 1.5 && beam.distance_a < 15.0);

            // 2. Snap to 0.34 nm translates gear 1 cleanly along exact closest-pair normal.
            let (snap_desc, _toml) = st
                .visual_snap_part_to_clearance(1, 3.4)
                .expect("snap gear to 0.34 nm");
            assert!(snap_desc.contains("3.40") || snap_desc.contains("ideal"));
            assert!(st.playbook_optimized);

            // 3. Populate a synthetic 1D Design Sweep report (with GP surrogate) and verify Design Sweep tab + Live Inspector GP Preview + Playbook HUD!
            let rec_bearing = eutactic_cad::build_new_machine_recipe(
                eutactic_cad::NewMachineTemplate::RotaryBearing,
                None,
            );
            let bore_ax = eutactic_cad::DesignAxis {
                name: "bore_radius".to_string(),
                label: "Bore radius".to_string(),
                unit: "Å".to_string(),
                min: 10.5,
                max: 13.5,
            };
            let pts = vec![
                eutactic_cad::DesignEvalPoint {
                    coords: vec![10.5],
                    provenance: eutactic_cad::SampleProvenance::InitialSpaceFilling,
                    atom_count: 9800,
                    drc_errors: 4,
                    drc_warnings: 12,
                    min_clearance_a: Some(2.35),
                    pmf_barrier_mev: Some(68.0),
                    peak_strain_ev: 1.42,
                    thermal_jitter_pm: Some(9.2),
                    energy_per_atom_ev: 0.14,
                    objective_score: 9.8,
                },
                eutactic_cad::DesignEvalPoint {
                    coords: vec![11.9],
                    provenance: eutactic_cad::SampleProvenance::BayesianExpectedImprovement,
                    atom_count: 10244,
                    drc_errors: 0,
                    drc_warnings: 0,
                    min_clearance_a: Some(3.52),
                    pmf_barrier_mev: Some(9.4),
                    peak_strain_ev: 0.31,
                    thermal_jitter_pm: Some(14.5),
                    energy_per_atom_ev: 0.08,
                    objective_score: 0.42,
                },
                eutactic_cad::DesignEvalPoint {
                    coords: vec![13.5],
                    provenance: eutactic_cad::SampleProvenance::InitialSpaceFilling,
                    atom_count: 11050,
                    drc_errors: 0,
                    drc_warnings: 0,
                    min_clearance_a: Some(4.10),
                    pmf_barrier_mev: Some(15.2),
                    peak_strain_ev: 0.39,
                    thermal_jitter_pm: Some(26.0),
                    energy_per_atom_ev: 0.09,
                    objective_score: 1.24,
                },
            ];
            let sur = eutactic_cad::DesignSweepSurrogate::fit(
                vec![bore_ax.clone()],
                &pts,
                eutactic_cad::DesignObjective::BalancedNanomechanics,
                eutactic_cad::SurrogateKernel::Matern52,
            )
            .expect("fit 1D synthetic GP");
            let suggestions = sur.suggest_next_candidates(2);
            st.active_recipe = Some(rec_bearing);
            st.design_sweep = Some(crate::worker::DesignSweepReport {
                recipe_name: "Rotary Bearing".to_string(),
                axes: vec![bore_ax],
                mode: eutactic_cad::DesignSweepMode::SurrogateBayesOpt,
                objective: eutactic_cad::DesignObjective::BalancedNanomechanics,
                points: pts,
                best_idx: Some(1),
                surrogate: Some(sur),
                suggestions,
                include_pmf: true,
                include_thermal_jitter: true,
            });
        }

        ui.playbook_open.set(true);
        ui.drawer_open.set(true);
        ui.drawer_tab.set(6);
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("final form tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("final form layout");

        for key in [
            "viewport-gizmo-snap-btn",
            "viewport-guided-playbook-card",
            "drawer-tab-design-sweep",
            "design-sweep-chart",
            "sweep-apply-best-btn",
            "sweep-apply-row-1",
            "status-guide-btn",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("final form widget '{key}' must have layout"));
            assert!(
                b.width >= 12.0 && b.height >= 18.0,
                "{key} collapsed: {b:?}"
            );
        }
    }

    #[test]
    fn design_sweep_2d_gp_heatmap_live_preview_and_opt_out_layout() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            let rec = eutactic_cad::AssemblyRecipe::parse_str(
                eutactic_cad::RecipeTemplate::SleeveBearing.toml_source(),
                Some(eutactic_cad::RecipeFormat::Toml),
            )
            .expect("parse sleeve bearing");
            let ax_x = eutactic_cad::DesignAxis::from_recipe(&rec, "bore_radius", 11.0, 13.0)
                .expect("bore axis");
            let ax_y = eutactic_cad::DesignAxis::from_recipe(&rec, "outer_radius", 19.0, 24.0)
                .expect("outer axis");
            let pts: Vec<eutactic_cad::DesignEvalPoint> =
                eutactic_cad::generate_initial_space_filling_points(2, 6)
                    .into_iter()
                    .map(|u| {
                        let x = ax_x.denormalize(u[0]);
                        let y = ax_y.denormalize(u[1]);
                        let gap = 3.1 + 0.35 * (x - 11.0);
                        let score = eutactic_cad::compute_objective_score(
                            eutactic_cad::DesignObjective::BalancedNanomechanics,
                            0,
                            Some(gap),
                            Some(11.0),
                            0.35,
                            Some(15.0),
                            -0.08,
                        );
                        eutactic_cad::DesignEvalPoint {
                            coords: vec![x, y],
                            provenance: eutactic_cad::SampleProvenance::InitialSpaceFilling,
                            atom_count: 9000,
                            drc_errors: 0,
                            drc_warnings: 0,
                            min_clearance_a: Some(gap),
                            pmf_barrier_mev: Some(11.0),
                            peak_strain_ev: 0.35,
                            thermal_jitter_pm: Some(15.0),
                            energy_per_atom_ev: -0.08,
                            objective_score: score,
                        }
                    })
                    .collect();
            let sur = eutactic_cad::DesignSweepSurrogate::fit(
                vec![ax_x.clone(), ax_y.clone()],
                &pts,
                eutactic_cad::DesignObjective::BalancedNanomechanics,
                eutactic_cad::SurrogateKernel::Matern52,
            )
            .expect("fit 2D GP");
            let suggestions = sur.suggest_next_candidates(2);
            st.active_recipe = Some(rec);
            st.design_sweep = Some(crate::worker::DesignSweepReport {
                recipe_name: "Custom Diamondoid/CNT Bearing".to_string(),
                axes: vec![ax_x, ax_y],
                mode: eutactic_cad::DesignSweepMode::SurrogateBayesOpt,
                objective: eutactic_cad::DesignObjective::BalancedNanomechanics,
                points: pts,
                best_idx: Some(0),
                surrogate: Some(sur),
                suggestions,
                include_pmf: true,
                include_thermal_jitter: true,
            });
        }

        ui.drawer_open.set(true);
        ui.drawer_tab.set(6);
        let vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, vp);
        let mut tree = ViewTree::new(root).expect("2d sweep tree");
        tree.compute_layout(1440.0, 900.0).expect("2d sweep layout");

        for key in [
            "design-sweep-chart",
            "design-sweep-heatmap-2d",
            "sweep-param-y-select",
            "sweep-objective-select",
            "sweep-surrogate-toggle",
            "sweep-bayes-step-btn",
            "sweep-apply-best-btn",
            "recipe-surrogate-preview-card",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("2D GP sweep widget '{key}' must have layout"));
            assert!(
                b.width >= 12.0 && b.height >= 16.0,
                "{key} collapsed: {b:?}"
            );
        }

        // Verify Preferences Neural Models tab opt-out disables the live GP preview cleanly.
        ui.prefs_tab.set(1);
        ui.disable_all_neural_preferences_draft();
        assert!(!ui.prefs_design_surrogate_toggle.get_untracked());
        let prefs_shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
        let mut prefs_tree = ViewTree::new(prefs_shell).expect("prefs tree");
        prefs_tree
            .compute_layout(1200.0, 800.0)
            .expect("prefs layout");
        assert!(
            prefs_tree
                .find_view_by_key("prefs-design-surrogate-toggle")
                .is_some(),
            "Preferences Neural Models tab must expose the GP surrogate opt-out toggle"
        );

        state.borrow_mut().use_design_sweep_surrogate = false;
        let vp_off = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root_off = build_workbench_shell(&state, &ui, vp_off);
        let tree_off = ViewTree::new(root_off).expect("opt-out tree");
        assert!(
            tree_off
                .find_view_by_key("recipe-surrogate-preview-card")
                .is_none(),
            "Live GP preview must vanish when surrogate opt-out is active"
        );
    }

    #[test]
    fn visual_cut_boolean_and_sim_drive_waveform_controls_layout() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Add a second crystal part so both Weld and Cut (A - B) render in Surface Chemistry.
        {
            let mut st = state.borrow_mut();
            let _ = st.create_new_machine(
                eutactic_cad::NewMachineTemplate::BlankDiamondBlock,
                Some("Cut Test"),
            );
            let _ = st.visual_add_part(eutactic_cad::VisualPartTemplate::DiamondCylinder);
            st.selected_part = Some(0);
        }
        ui.sec_chemistry_open.set(true);
        let vp1 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root1 = build_workbench_shell(&state, &ui, vp1);
        let mut tree1 = ViewTree::new(root1).expect("cut tree");
        tree1.compute_layout(1360.0, 840.0).expect("cut layout");
        for key in ["chem-weld-parts-btn", "chem-cut-parts-btn"] {
            let b = tree1
                .find_view_by_key(key)
                .and_then(|id| tree1.get_bounds(id))
                .unwrap_or_else(|| panic!("widget '{key}' must have layout"));
            assert!(
                b.width >= 40.0 && b.height >= 18.0,
                "{key} collapsed: {b:?}"
            );
        }

        // 2. Switch to Simulate, cycle drive mode to Harmonic + enable Hard Stop, verify layout.
        {
            let mut st = state.borrow_mut();
            let _ = st.create_new_machine(
                eutactic_cad::NewMachineTemplate::RotaryBearing,
                Some("Sim Drive Test"),
            );
            st.active_mode = WorkbenchMode::Simulate;
            st.init_machine_sim();
            if let Some(ref mut sim) = st.machine_sim {
                let _ =
                    sim.set_joint_drive_kind(0, eutactic_phys::JointDriveKind::HarmonicOscillator);
                let _ = sim.toggle_joint_hard_stop(0);
                st.machine_telemetry = Some(sim.telemetry());
            }
        }
        ui.workbench_mode.set(WorkbenchMode::Simulate);
        ui.drawer_open.set(true);
        ui.drawer_tab.set(7);
        let vp2 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root2 = build_workbench_shell(&state, &ui, vp2);
        let mut tree2 = ViewTree::new(root2).expect("sim tree");
        tree2.compute_layout(1360.0, 840.0).expect("sim layout");
        for key in [
            "machine-joint-waveform-bar",
            "machine-joint-drive-mode-btn",
            "machine-joint-freq-down",
            "machine-joint-freq-up",
            "machine-joint-hardstop-toggle",
            "machine-joint-hardstop-tighten",
            "machine-joint-hardstop-widen",
        ] {
            let b = tree2
                .find_view_by_key(key)
                .and_then(|id| tree2.get_bounds(id))
                .unwrap_or_else(|| panic!("simulate widget '{key}' must have layout"));
            assert!(
                b.width >= 16.0 && b.height >= 18.0,
                "{key} collapsed: {b:?}"
            );
        }
    }

    #[test]
    fn direct_authoring_on_procedural_presets_preserves_canvas_assembly() {
        // Default preset is Heteroatomic Bearing (procedural showcase preset).
        let mut st = WorkbenchState::new_default();
        assert_eq!(st.params.kind(), PresetKind::HeteroatomicBearing);
        let initial_atoms = st.assembly.atoms.len();
        let initial_part0_name = st.assembly.parts[0].name.clone();
        let has_sulfur_before = st
            .assembly
            .atoms
            .iter()
            .any(|a| a.element == eutactic_core::Element::S);
        assert!(
            has_sulfur_before,
            "Heteroatomic Bearing should contain sulfur"
        );

        // 1. Applying a 4.5 Å bore to the already-hollow housing (Part 0, inner R ~14.2 Å)
        //    must return a helpful error and NEVER replace the canvas with a Sleeve Bearing.
        let err = st
            .visual_apply_boolean(
                0,
                eutactic_cad::VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
            )
            .expect_err("4.5 Å bore inside 14.2 Å hollow housing should report no cut");
        assert!(
            err.contains("inner clearance"),
            "expected helpful clearance message, got: {err}"
        );
        assert!(
            st.active_recipe.is_none(),
            "failed direct boolean must not auto-fork into a Sleeve Bearing"
        );
        assert_eq!(st.assembly.atoms.len(), initial_atoms);
        assert_eq!(st.assembly.parts[0].name, initial_part0_name);

        // 2. Applying a 4.5 Å bore to the solid rotor shaft (Part 1) must carve the bore
        //    directly into the heteroatomic rotor while preserving the heteroatomic housing.
        let (desc, toml) = st
            .visual_apply_boolean(
                1,
                eutactic_cad::VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
            )
            .expect("4.5 Å bore through solid heteroatomic rotor should succeed");
        assert!(
            toml.is_empty(),
            "direct assembly cut should not emit starter TOML"
        );
        assert!(
            desc.contains("4.5"),
            "desc should mention bore radius: {desc}"
        );
        assert!(st.active_recipe.is_none());
        assert_eq!(st.assembly.parts[0].name, initial_part0_name);
        assert!(
            st.assembly.atoms.len() < initial_atoms,
            "concentric bore must remove core atoms from the rotor"
        );
        assert!(
            st.assembly
                .atoms
                .iter()
                .any(|a| a.element == eutactic_core::Element::S),
            "heteroatomic sulfur atoms must remain intact after direct boolean"
        );

        // Undo must restore the exact pre-bore heteroatomic assembly.
        assert!(st.undo_direct_edit());
        assert_eq!(st.assembly.atoms.len(), initial_atoms);

        // 3. Adding a Diamond Cylinder on a procedural preset must append a part directly
        //    rather than replacing the assembly with a Sleeve Bearing.
        let orig_parts = st.assembly.parts.len();
        let (_add_desc, add_toml) = st
            .visual_add_part(eutactic_cad::VisualPartTemplate::DiamondCylinder)
            .expect("add cylinder to procedural preset");
        assert!(add_toml.is_empty());
        assert_eq!(st.assembly.parts.len(), orig_parts + 1);
        assert_eq!(st.assembly.parts[0].name, initial_part0_name);
    }

    #[test]
    fn track2_sculpt_gizmo_motif_palette_and_project_roundtrip_work_end_to_end() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // Use the default 10,801-atom 2-part Heteroatomic Bearing so we test live sculpting,
        // covalent grafting, standalone single-part extraction, and .eutactic round-trip at real scale.
        {
            let mut st = state.borrow_mut();
            // Pick highest-Z outward-facing terminal passivant (`H`/`F`/`Cl`) on the open top end-cap.
            let top_passivant = st
                .assembly
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    matches!(
                        a.element,
                        eutactic_core::Element::H
                            | eutactic_core::Element::F
                            | eutactic_core::Element::Cl
                    ) && a.bond_count() == 1
                })
                .max_by(|(_, a), (_, b)| {
                    a.pos[2]
                        .partial_cmp(&b.pos[2])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .expect("bearing has surface terminal passivants");
            st.select_atom_for_caliper(Some(top_passivant), false);
            st.set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Sculpt);
        }

        // 1. Verify Sculpt gizmo button, hint badge, Motif Palette, Settle Local & Export Part lay out cleanly.
        let vp1 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root1 = build_workbench_shell(&state, &ui, vp1);
        let mut tree = ViewTree::new(root1).expect("track2 tree");
        tree.compute_layout(1360.0, 840.0).expect("track2 layout");
        for key in [
            "viewport-gizmo-segmented",
            "viewport-sculpt-hint-badge",
            "inspector-motif-select",
            "inspector-motif-twist",
            "inspector-graft-motif-btn",
            "inspector-settle-local-btn",
            "inspector-export-part-mmp-btn",
            "inspector-export-part-mol2-btn",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("Track 2 widget '{key}' must have layout"));
            assert!(
                b.width >= 16.0 && b.height >= 16.0,
                "Track 2 widget '{key}' collapsed: {b:?}"
            );
        }

        // 2. Verify live Sculpt drag HUD badge lays out cleanly while dragging.
        {
            let mut st = state.borrow_mut();
            let anchor = st.view.selected_atom.expect("selected atom");
            let mut session = eutactic_phys::LocalPatchDisplacer::new(
                &st.assembly,
                &[anchor],
                eutactic_phys::LocalPatchConfig::default(),
                None,
            )
            .expect("init sculpt session");
            let target = session.anchor_start_centroid() + glam::DVec3::new(0.0, 0.0, 0.35);
            let rep = session.step_toward(target);
            assert!(
                rep.elapsed_ms < 50.0,
                "local patch step should be fast, got {:.2} ms",
                rep.elapsed_ms
            );
            st.sculpt_session = Some(session);
            st.sculpt_dragging = true;
            st.sculpt_anchor_atom = Some(anchor);
            st.sculpt_last_report = Some(rep);
        }
        let vp2 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root2 = build_workbench_shell(&state, &ui, vp2);
        let mut tree_drag = ViewTree::new(root2).expect("track2 drag tree");
        tree_drag
            .compute_layout(1360.0, 840.0)
            .expect("track2 drag layout");
        let hud_b = tree_drag
            .find_view_by_key("viewport-sculpt-hud-badge")
            .and_then(|id| tree_drag.get_bounds(id))
            .expect("viewport-sculpt-hud-badge must be visible while sculpt dragging");
        assert!(
            hud_b.width >= 16.0 && hud_b.height >= 16.0,
            "viewport-sculpt-hud-badge unexpected bounds: {hud_b:?}"
        );

        // Commit sculpt drag and verify Undo restores exact coordinates.
        let pre_sculpt_pos = state.borrow().assembly.atoms[0].pos;
        let commit_msg = state
            .borrow_mut()
            .finish_sculpt_drag()
            .expect("sculpt drag commits an undo step");
        assert!(commit_msg.contains("Sculpted"));
        assert!(state.borrow_mut().undo_direct_edit());
        assert_eq!(state.borrow().assembly.atoms[0].pos, pre_sculpt_pos);

        // 3. Graft DCB6Ge tooltip head + local settle -> 0 DRC errors, extract part, .eutactic round-trip, Undo/Redo!
        let (pre_graft_n, target_passivant) = {
            let st = state.borrow();
            let top_passivant = st
                .assembly
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    matches!(
                        a.element,
                        eutactic_core::Element::H
                            | eutactic_core::Element::F
                            | eutactic_core::Element::Cl
                    ) && a.bond_count() == 1
                })
                .max_by(|(_, a), (_, b)| {
                    a.pos[2]
                        .partial_cmp(&b.pos[2])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .expect("surface terminal passivant");
            (st.assembly.atoms.len(), top_passivant)
        };
        let graft_msg = state
            .borrow_mut()
            .graft_motif_and_settle(
                target_passivant,
                eutactic_core::NanomechMotif::Dcb6GeTooltip,
                0.0,
                true,
            )
            .expect("graft DCB6Ge tooltip and settle");
        assert!(graft_msg.contains("DCB6Ge"), "unexpected msg: {graft_msg}");
        let post_graft_n = state.borrow().assembly.atoms.len();
        assert!(post_graft_n > pre_graft_n);
        assert_eq!(
            state.borrow().drc.error_count,
            0,
            "grafted & settled DCB6Ge tooltip must pass Atomic DRC with 0 errors; findings={:?}",
            state
                .borrow()
                .drc
                .findings
                .iter()
                .filter(|f| matches!(f.severity, eutactic_core::DrcSeverity::Error))
                .collect::<Vec<_>>()
        );

        // Standalone part extraction for .mmp / .mol2 export (must isolate ONLY the selected part).
        let (part_asm, slug) = state
            .borrow()
            .extract_selected_part()
            .expect("extract sculpted part");
        let expected_part_atoms = {
            let st = state.borrow();
            let pid = st.selected_part.expect("selected part");
            st.assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == pid)
                .count()
        };
        assert_eq!(part_asm.atoms.len(), expected_part_atoms);
        assert!(
            part_asm.atoms.len() < post_graft_n,
            "extract_selected_part must isolate the single selected part from a multi-part assembly"
        );
        assert!(!slug.is_empty());
        let mol2 = eutactic_phys::export_mol2_string(&part_asm).expect("export part mol2");
        assert!(mol2.contains("@<TRIPOS>ATOM"));

        // .eutactic ProjectBundle save -> load round-trip preserves direct sculpted & grafted edits!
        let bundle = state
            .borrow()
            .export_project_bundle(crate::state::WorkbenchMode::Design);
        assert!(bundle.edits.has_direct_overrides);
        assert!(bundle.edits.assembly_override.is_some());
        let mut reloaded = WorkbenchState::new_default();
        let _mode = reloaded
            .load_project_bundle(bundle)
            .expect("reload project bundle");
        assert_eq!(reloaded.assembly.atoms.len(), post_graft_n);
        assert_eq!(reloaded.drc.error_count, 0);

        // Single-step Undo reverts graft + settle atomically; Redo restores it.
        assert!(state.borrow_mut().undo_direct_edit());
        assert_eq!(state.borrow().assembly.atoms.len(), pre_graft_n);
        assert!(state.borrow_mut().redo_direct_edit());
        assert_eq!(state.borrow().assembly.atoms.len(), post_graft_n);

        // Standalone Settle Local works cleanly on selected atom.
        let sel = state.borrow().view.selected_atom.unwrap_or(0);
        let settle_msg = state
            .borrow_mut()
            .settle_selected_local_patch(&[sel])
            .expect("settle local patch");
        assert!(settle_msg.contains("Settled"));
    }

    #[test]
    fn track3_studio_shadows_and_capture_modal_lay_out_cleanly() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            st.view.studio_shadows = true;
        }

        // 1. Verify viewport top-right Studio & Still overlay chip controls lay out cleanly.
        let vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, vp);
        let mut tree = ViewTree::new(root).expect("track3 workbench tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("track3 workbench layout");
        for key in [
            "viewport-overlay-studio",
            "viewport-overlay-pathtrace",
            "viewport-overlay-capture",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("Track 3 viewport widget '{key}' must have layout"));
            assert!(
                b.width >= 16.0 && b.height >= 16.0,
                "Track 3 viewport widget '{key}' collapsed: {b:?}"
            );
        }

        // 2. Verify Studio Still & Video Capture dialog shell lays out cleanly (idle + active capture).
        let shell = crate::studio_dialog::build_studio_capture_shell(&state, &ui);
        let mut modal_tree = ViewTree::new(shell).expect("track3 modal tree");
        modal_tree
            .compute_layout(560.0, 540.0)
            .expect("track3 modal layout");
        for key in [
            "studio-mode-select",
            "studio-format-select",
            "studio-res-select",
            "studio-spp-input",
            "studio-frames-input",
            "studio-fps-input",
            "studio-orbit-input",
            "studio-denoise-switch",
            "studio-denoise-explanation",
            "studio-turntable-btn",
            "studio-sim-capture-btn",
        ] {
            let b = modal_tree
                .find_view_by_key(key)
                .and_then(|id| modal_tree.get_bounds(id))
                .unwrap_or_else(|| panic!("Track 3 modal widget '{key}' must have layout"));
            assert!(
                b.width >= 16.0 && b.height >= 12.0,
                "Track 3 modal widget '{key}' collapsed: {b:?}"
            );
        }
        let hint_b = modal_tree
            .find_view_by_key("studio-sim-hint")
            .and_then(|id| modal_tree.get_bounds(id))
            .expect("studio-sim-hint must exist when no sim is active");
        assert!(
            hint_b.width >= 100.0,
            "studio-sim-hint collapsed: {hint_b:?}"
        );

        // 3. Verify active non-blocking capture progress renders cleanly in both modal and status bar.
        ui.capture_progress
            .set(Some(crate::capture_job::CaptureProgress {
                label: "Simulation MP4 (AV1)".to_string(),
                frame_done: 12,
                frame_total: 48,
                started_at: web_time::Instant::now(),
            }));
        let active_shell = crate::studio_dialog::build_studio_capture_shell(&state, &ui);
        let mut active_tree = ViewTree::new(active_shell).expect("active capture modal tree");
        active_tree
            .compute_layout(560.0, 464.0)
            .expect("active capture modal layout");
        let prog_b = active_tree
            .find_view_by_key("studio-capture-progress")
            .and_then(|id| active_tree.get_bounds(id))
            .expect("studio-capture-progress must exist while busy");
        assert!(
            prog_b.width >= 80.0,
            "studio-capture-progress collapsed: {prog_b:?}"
        );
        let cancel_b = active_tree
            .find_view_by_key("studio-capture-cancel-btn")
            .and_then(|id| active_tree.get_bounds(id))
            .expect("studio-capture-cancel-btn must exist while busy");
        assert!(
            cancel_b.width >= 16.0 && cancel_b.height >= 12.0,
            "studio-capture-cancel-btn collapsed: {cancel_b:?}"
        );
        let vp2 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root2 = build_workbench_shell(&state, &ui, vp2);
        let mut sb_tree = ViewTree::new(root2).expect("status bar progress tree");
        sb_tree
            .compute_layout(1360.0, 840.0)
            .expect("status bar progress layout");
        let sb_cancel = sb_tree
            .find_view_by_key("status-capture-cancel-btn")
            .and_then(|id| sb_tree.get_bounds(id))
            .expect("status-capture-cancel-btn must exist while busy");
        assert!(
            sb_cancel.width >= 16.0 && sb_cancel.height >= 12.0,
            "status-capture-cancel-btn collapsed: {sb_cancel:?}"
        );
    }

    #[test]
    fn imported_pdb_mates_simulate_and_project_roundtrip_preserve_structure() {
        // Minimal 2-chain off-origin concentric bearing PDB (Chain A inner ring + Chain B outer ring)
        // centered at (-2.968, -0.498, 0.0) Å, mirroring Tom Moore's large_bearing.pdb layout.
        let mut pdb = String::new();
        let ox = -2.968_f64;
        let oy = -0.498_f64;
        let mut ser = 1usize;
        for i in 0..12 {
            let th = std::f64::consts::TAU * (i as f64) / 12.0;
            let r = if i % 2 == 0 { 11.2 } else { 15.8 };
            let x = ox + r * th.cos();
            let y = oy + r * th.sin();
            pdb.push_str(&format!(
                "HETATM{ser:5}  C   RNG A   1    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00           C\n",
                z = 0.0
            ));
            ser += 1;
        }
        for i in 0..12 {
            let th = std::f64::consts::TAU * (i as f64) / 12.0;
            let r = 19.6;
            let x = ox + r * th.cos();
            let y = oy + r * th.sin();
            pdb.push_str(&format!(
                "HETATM{ser:5}  C   RNG B   1    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00           C\n",
                z = 0.0
            ));
            ser += 1;
        }
        for i in 1..=12 {
            let next = if i == 12 { 1 } else { i + 1 };
            pdb.push_str(&format!("CONECT{i:5}{next:5}\n"));
        }
        for i in 13..=24 {
            let next = if i == 24 { 13 } else { i + 1 };
            pdb.push_str(&format!("CONECT{i:5}{next:5}\n"));
        }
        pdb.push_str("END\n");

        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        {
            let mut st = state.borrow_mut();
            let sum = st
                .import_structure_text("off_origin_bearing.pdb", &pdb)
                .expect("import 2-chain PDB");
            assert_eq!(sum.atom_count, 24);
            assert_eq!(st.assembly.parts.len(), 2);
            assert!(st.is_imported_or_standalone());

            // 1. Freeze Chain B (outer ring, part_idx 1) directly on the imported assembly.
            let (_, toml) = st
                .visual_update_part_material(1, None, None, Some(true))
                .expect("freeze outer ring");
            assert!(toml.is_empty());
            assert!(st.assembly.parts[1].frozen);
            assert_eq!(st.assembly.atoms.len(), 24);

            // 2. Add a Revolute Bearing mate on Chain A (part_id 0) — MUST NOT wipe the PDB!
            let (_, mate_toml) = st
                .visual_add_mate_with_options(
                    0,
                    Some(1),
                    eutactic_cad::VisualMateKind::RevoluteBearing,
                    eutactic_cad::VisualMateOptions::default(),
                )
                .expect("add revolute mate directly on imported PDB");
            assert!(mate_toml.is_empty());
            assert_eq!(
                st.assembly.atoms.len(),
                24,
                "Add Mate must preserve imported PDB atoms rather than forking a built-in preset"
            );
            assert_eq!(st.assembly.mates.len(), 1);
            if let eutactic_core::KinematicMate::Revolute {
                part_id,
                axis_origin,
                ..
            } = &st.assembly.mates[0]
            {
                assert_eq!(*part_id, 0);
                assert!((axis_origin.x - ox).abs() < 0.05);
                assert!((axis_origin.y - oy).abs() < 0.05);
            } else {
                panic!("expected Revolute mate on imported Chain A");
            }

            // 3. Init Simulate: must resolve MachineSpec from the imported PDB's authored mates,
            //    never from the previously loaded built-in preset.
            st.init_machine_sim();
            let tel = st
                .machine_telemetry
                .as_ref()
                .expect("machine telemetry for imported PDB");
            assert_eq!(tel.joints.len(), 1);
            assert!(tel.joints[0].is_rotational);

            // 4. Save & reload .eutactic ProjectBundle: preserves standalone identity & Simulate spec.
            let bundle = st.export_project_bundle(WorkbenchMode::Simulate);
            assert!(bundle.preset_params.is_none());
            assert!(bundle.recipe_toml.is_none());
            assert!(bundle.edits.assembly_override.is_some());

            let mut reloaded = WorkbenchState::new_default();
            let mode = reloaded
                .load_project_bundle(bundle)
                .expect("reload standalone imported .eutactic bundle");
            assert_eq!(mode, WorkbenchMode::Simulate);
            assert!(reloaded.is_imported_or_standalone());
            assert_eq!(reloaded.assembly.atoms.len(), 24);
            assert_eq!(reloaded.assembly.mates.len(), 1);
            reloaded.init_machine_sim();
            assert_eq!(
                reloaded
                    .machine_telemetry
                    .as_ref()
                    .expect("reloaded telemetry")
                    .joints
                    .len(),
                1
            );

            // 5. Removing the mate directly works without forking a preset.
            let (_, rem_toml) = st.visual_remove_mate(0).expect("remove direct mate");
            assert!(rem_toml.is_empty());
            assert!(st.assembly.mates.is_empty());
            assert_eq!(st.assembly.atoms.len(), 24);
        }
    }

    #[test]
    fn simulate_mode_preserves_mode_on_preset_switch_and_locks_card_widths_on_contact() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Switching presets while already in Simulate mode must stay in Simulate (never drop to Design).
        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
        assert_eq!(ui.workbench_mode.get_untracked(), WorkbenchMode::Simulate);
        assert_eq!(state.borrow().active_mode, WorkbenchMode::Simulate);

        ui.select_preset(eutactic_cad::PresetKind::HeteroatomicBearing, &state);
        assert_eq!(ui.workbench_mode.get_untracked(), WorkbenchMode::Simulate);
        assert_eq!(ui.drawer_tab.get_untracked(), 7);
        assert_eq!(state.borrow().active_mode, WorkbenchMode::Simulate);

        ui.select_preset(eutactic_cad::PresetKind::SleeveBearing, &state);
        assert_eq!(ui.workbench_mode.get_untracked(), WorkbenchMode::Simulate);
        assert_eq!(ui.drawer_tab.get_untracked(), 7);
        assert_eq!(state.borrow().active_mode, WorkbenchMode::Simulate);

        // 2. Machine Sim right card must maintain exact layout width & height when atomic contact
        //    toggles between Clear (0 pairs) and active green Contact (2146 pairs).
        state.borrow_mut().init_machine_sim();

        let measure_cards = |active_pairs: usize, peak_nn: f64| -> Vec<(f32, f32)> {
            {
                let mut st = state.borrow_mut();
                if let Some(ref mut tel) = st.machine_telemetry {
                    tel.physics_mode = eutactic_phys::MachinePhysicsMode::AtomicContact;
                    tel.active_contact_pairs = active_pairs;
                    tel.min_contact_dist_a = Some(if active_pairs > 0 { 2.57 } else { 3.45 });
                    tel.peak_contact_force_nn = peak_nn;
                }
            }
            let body = crate::machine_panel::build_machine_tab_body(&state, &ui);
            let mut tree = ViewTree::new(body).expect("machine tab tree");
            tree.compute_layout(1360.0, 260.0)
                .expect("machine tab layout");
            [
                "machine-first-law-card",
                "machine-joints-card",
                "machine-gpu-card",
            ]
            .into_iter()
            .map(|k| {
                let b = tree
                    .find_view_by_key(k)
                    .and_then(|id| tree.get_bounds(id))
                    .unwrap_or_else(|| panic!("missing card '{k}'"));
                (b.width, b.height)
            })
            .collect()
        };

        let clear_dims = measure_cards(0, 0.0);
        let contact_dims = measure_cards(2_146, 12.34);
        for (idx, ((w0, h0), (w1, h1))) in clear_dims.iter().zip(contact_dims.iter()).enumerate() {
            assert!(
                (w0 - w1).abs() < 0.01 && (h0 - h1).abs() < 0.01,
                "Simulate summary card #{idx} jittered on contact toggle: clear=({w0:.2}x{h0:.2}) vs contact=({w1:.2}x{h1:.2})"
            );
        }

        // 3. Export modal includes rotation period (ps/rev) and binary DCD dump toggle.
        let export_shell = crate::export_dialog::build_export_shell(&state, &ui);
        let mut exp_tree = ViewTree::new(export_shell).expect("export modal tree");
        exp_tree
            .compute_layout(640.0, 560.0)
            .expect("export modal layout");
        for key in ["export-actuation-period", "export-dump-dcd-toggle"] {
            let b = exp_tree
                .find_view_by_key(key)
                .and_then(|id| exp_tree.get_bounds(id))
                .unwrap_or_else(|| panic!("missing export control '{key}'"));
            assert!(b.width >= 16.0 && b.height >= 16.0);
        }
    }

    #[test]
    fn freehand_to_box_authoring_and_simple_mode_layout_and_workflow() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();

        // 1. Switch into Simple (Beginner) Mode via WorkbenchUi & verify layout with Draw + Box Fill.
        ui.set_workspace_profile(WorkspaceProfile::Simple, &state);
        assert!(ui.workspace_profile.get_untracked().is_simple());
        assert_eq!(
            state.borrow().transform_gizmo_mode,
            TransformGizmoMode::Draw
        );

        // Verify CH4 Seed keeps Draw mode active idempotently and Box Fill auto-offsets clash-free!
        ui.start_freehand_seed_canvas(&state);
        assert_eq!(
            state.borrow().transform_gizmo_mode,
            TransformGizmoMode::Draw,
            "starting CH4 seed while already in Draw mode must not toggle Draw off"
        );
        state
            .borrow_mut()
            .activate_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
        assert!(
            state.borrow().authoring.shape_spec.center_a[0] > 4.0,
            "Box Fill on non-empty scene must auto-offset beside existing atoms"
        );

        // Start empty freehand canvas -> verify onboarding hint, 1-click fragment stamp, and Erase.
        ui.start_empty_freehand_canvas(&state);
        assert_eq!(state.borrow().assembly.atoms.len(), 0);
        {
            let empty_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let empty_root = build_workbench_shell(&state, &ui, empty_vp);
            let mut empty_tree = ViewTree::new(empty_root).expect("empty canvas tree");
            empty_tree
                .compute_layout(1360.0, 840.0)
                .expect("empty canvas layout");
            let hint = empty_tree
                .find_view_by_key("viewport-empty-canvas-hint")
                .and_then(|id| empty_tree.get_bounds(id))
                .expect("empty canvas onboarding hint should render at 0 atoms");
            assert!(
                hint.width >= 100.0 && hint.height >= 24.0,
                "empty canvas hint collapsed: {hint:?}"
            );
        }
        let stamp_msg = state
            .borrow_mut()
            .stamp_quick_fragment(eutactic_core::NanomechMotif::AdamantaneCage)
            .expect("quick fragment stamp on empty canvas should succeed");
        assert!(
            stamp_msg.contains("Adamantane"),
            "unexpected stamp summary: {stamp_msg}"
        );
        assert!(state.borrow().assembly.atoms.len() >= 25);
        assert_eq!(state.borrow().drc.error_count, 0);
        {
            let mut st = state.borrow_mut();
            let before = st.assembly.atoms.len();
            st.authoring.hovered_atom = Some(before - 1);
            let msg = st
                .erase_hovered_or_selected_atoms()
                .expect("erase hovered atom should succeed");
            assert!(msg.contains("Deleted"), "unexpected erase summary: {msg}");
            assert_eq!(st.assembly.atoms.len(), before - 1);
        }

        // Reset to empty canvas -> drop Carbon (auto-H -> CH4 = 5 atoms).
        ui.start_empty_freehand_canvas(&state);
        assert_eq!(state.borrow().assembly.atoms.len(), 0);
        {
            let mut st = state.borrow_mut();
            let sum = st.apply_direct_edit(&eutactic_core::AtomicEditOp::AddAtom {
                pos: glam::DVec3::ZERO,
                element: eutactic_core::Element::C,
                hybridization: eutactic_core::Hybridization::Unassigned,
                part_id: 0,
                bond_to: None,
                auto_passivate_h: true,
            });
            assert_eq!(sum.affected_atoms, 5);
            st.batch_selected_atoms = (0..5).collect();
        }
        // Copy + Paste cluster -> 10 atoms; Split pasted cluster into Part 2!
        ui.copy_selected_cluster(&state);
        ui.paste_clipboard_cluster(&state);
        assert_eq!(state.borrow().assembly.atoms.len(), 10);
        ui.split_selected_cluster_to_part(&state);
        assert_eq!(state.borrow().assembly.parts.len(), 2);

        // Switch to 3D Box Fill mode (HollowShell) and commit a hollow diamond shell alongside freehand molecules!
        {
            let mut st = state.borrow_mut();
            st.set_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
            st.authoring.shape_spec.mode = eutactic_cad::ShapeFillMode::HollowShell;
            st.authoring.shape_spec.wall_thickness_a = 3.2;
            st.authoring.shape_spec.center_a = [20.0, 0.0, 0.0];
            st.authoring.shape_spec.half_extents_a = [6.0, 6.0, 5.0];
        }
        ui.commit_active_shape_fill(&state);
        let total_after_box = state.borrow().assembly.atoms.len();
        assert!(
            total_after_box > 100,
            "3D Box Fill should materialize diamond crystal alongside freehand molecules, got {total_after_box}"
        );
        assert_eq!(state.borrow().assembly.parts.len(), 3);

        // Verify Simple Mode workbench shell layout with active HollowShell ShapeFill sub-bar + Builder Inspector.
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("simple mode shell tree");
        tree.compute_layout(1360.0, 840.0)
            .expect("simple mode shell layout");
        for key in [
            "toolbar-profile-toggle-btn",
            "toolbar-simple-undo-btn",
            "viewport-gizmo-segmented",
            "viewport-style-segmented",
            "simple-tool-segmented",
            "simple-shape-kind-segmented",
            "simple-shape-mode-segmented",
            "simple-builder-header-card",
            "simple-health-badge",
            "shape-wall-input",
            "simple-shape-fill-commit-btn",
            "simple-switch-to-full-btn",
            "status-unit-btn",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("Simple Mode widget '{key}' missing layout"));
            assert!(
                b.width >= 12.0 && b.height >= 18.0,
                "{key} collapsed: {b:?}"
            );
        }

        // Verify Preferences modal lays out cleanly with the new Workspace Mode selector.
        let prefs_shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
        let mut ptree = ViewTree::new(prefs_shell).expect("prefs shell tree");
        ptree
            .compute_layout(580.0, 600.0)
            .expect("prefs shell layout");
        let prof_b = ptree
            .find_view_by_key("prefs-profile-select")
            .and_then(|id| ptree.get_bounds(id))
            .expect("prefs-profile-select missing layout");
        assert!(prof_b.width >= 120.0 && prof_b.height >= 20.0);

        // Switching back to Full Engineering Mode preserves every freehand & box-filled atom!
        ui.set_workspace_profile(WorkspaceProfile::Full, &state);
        assert!(!ui.workspace_profile.get_untracked().is_simple());
        assert_eq!(state.borrow().assembly.atoms.len(), total_after_box);
        assert_eq!(state.borrow().assembly.parts.len(), 3);
    }

    #[test]
    fn native_file_drop_overlay_lays_out_full_window_without_collapsing_shell() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.file_drop_hover
            .set(Some("large bearing.pdb".to_string()));

        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("shell tree with drop overlay");
        tree.compute_layout(1360.0, 840.0)
            .expect("shell layout with drop overlay");

        let banner = tree
            .find_view_by_key("eutactic-file-drop-overlay")
            .and_then(|id| tree.get_bounds(id))
            .expect("file drop overlay should render while hovering");
        assert!(
            (banner.width - 1360.0).abs() < 1.0 && (banner.height - 840.0).abs() < 1.0,
            "file drop overlay should cover full window, got {banner:?}"
        );
        let card = tree
            .find_view_by_key("eutactic-file-drop-card")
            .and_then(|id| tree.get_bounds(id))
            .expect("file drop card should render inside overlay");
        assert!(
            card.width >= 200.0 && card.height >= 48.0,
            "file drop card collapsed: {card:?}"
        );

        let vp = tree
            .find_view_by_key("eutactic-3d-viewport")
            .and_then(|id| tree.get_bounds(id))
            .expect("3D viewport should remain intact behind overlay");
        assert!(
            vp.width >= 320.0 && vp.height >= 240.0,
            "3D viewport collapsed under drop overlay: {vp:?}"
        );

        // Clearing hover restores hidden 0x0 state cleanly.
        ui.file_drop_hover.set(None);
        let placeholder_vp2 = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root2 = build_workbench_shell(&state, &ui, placeholder_vp2);
        let mut tree2 = ViewTree::new(root2).expect("shell tree without drop overlay");
        tree2
            .compute_layout(1360.0, 840.0)
            .expect("shell layout without drop overlay");
        assert!(tree2.find_view_by_key("eutactic-file-drop-card").is_none());
        let hidden = tree2
            .find_view_by_key("eutactic-file-drop-overlay")
            .and_then(|id| tree2.get_bounds(id))
            .expect("overlay component node should exist");
        assert!(
            hidden.width < 1.0 && hidden.height < 1.0,
            "cleared file drop overlay should collapse to 0x0, got {hidden:?}"
        );
    }

    #[test]
    fn narrow_960x680_toolbar_selects_and_viewport_chips_never_collapse_or_overlap() {
        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.workspace_profile.set(WorkspaceProfile::Full);

        for mode in [
            TransformGizmoMode::Off,
            TransformGizmoMode::Draw,
            TransformGizmoMode::ShapeFill,
        ] {
            state.borrow_mut().activate_transform_gizmo_mode(mode);
            let vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, vp);
            let mut tree = ViewTree::new(root).expect("narrow shell tree");
            tree.compute_layout(960.0, 680.0)
                .expect("narrow shell layout");

            let preset_b = tree
                .find_view_by_key("toolbar-preset-select")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar-preset-select must have layout");
            assert!(
                preset_b.width >= 85.0 && preset_b.height >= 20.0,
                "preset select collapsed at 960x680 ({mode:?}): {preset_b:?}"
            );

            let lens_b = tree
                .find_view_by_key("toolbar-lens-select")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar-lens-select must have layout");
            assert!(
                lens_b.width >= 72.0 && lens_b.height >= 20.0,
                "lens select collapsed at 960x680 ({mode:?}): {lens_b:?}"
            );

            let export_b = tree
                .find_view_by_key("toolbar-export-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar-export-btn must have layout");
            assert!(
                export_b.x + export_b.width <= 961.0,
                "toolbar Export button overflowed 960px right edge ({mode:?}): {export_b:?}"
            );

            let mode_b = tree
                .find_view_by_key("workbench-mode-switcher")
                .and_then(|id| tree.get_bounds(id))
                .expect("workbench-mode-switcher must have layout");
            let mode_cy = mode_b.y + mode_b.height * 0.5;
            let export_cy = export_b.y + export_b.height * 0.5;
            assert!(
                (mode_cy - export_cy).abs() <= 1.5,
                "workbench-mode-switcher not vertically centered in toolbar: mode={mode_b:?} vs export={export_b:?}"
            );

            let gizmo_b = tree
                .find_view_by_key("viewport-transform-gizmo-chip")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-transform-gizmo-chip must have layout");
            let overlay_b = tree
                .find_view_by_key("viewport-physics-overlays-chip")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-physics-overlays-chip must have layout");
            assert!(
                gizmo_b.x + gizmo_b.width <= overlay_b.x + 0.5,
                "top-left gizmo chip ({gizmo_b:?}) overlaps top-right overlay chip ({overlay_b:?}) at 960x680"
            );

            if matches!(
                mode,
                TransformGizmoMode::Draw | TransformGizmoMode::ShapeFill
            ) {
                let vp_b = tree
                    .find_view_by_key("eutactic-viewport-host")
                    .and_then(|id| tree.get_bounds(id))
                    .expect("viewport host bounds");
                let sub_b = tree
                    .find_view_by_key("viewport-authoring-subbar")
                    .and_then(|id| tree.get_bounds(id))
                    .expect("authoring subbar bounds");
                assert!(
                    sub_b.x + sub_b.width <= vp_b.x + vp_b.width + 1.0,
                    "authoring subbar ({sub_b:?}) overflows viewport ({vp_b:?}) at 960x680 ({mode:?})"
                );
            }
        }
    }

    #[test]
    fn ui_magnification_scales_icon_only_segmented_controls_and_holds_modal_invariants() {
        use crate::preferences::SizePreset;

        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        let initial_prefs = state.borrow().preferences.clone();
        ui.apply_theme_preferences(&initial_prefs, &state);
        let mut prev_gizmo_h = 0.0_f32;
        let mut prev_gizmo_w = 0.0_f32;
        let mut prev_style_h = 0.0_f32;
        let mut prev_style_w = 0.0_f32;

        for preset in SizePreset::ALL {
            ui.set_ui_size(preset, &state);
            assert_eq!(ui.ui_size.get_untracked(), preset);
            assert_eq!(state.borrow().preferences.ui_size, preset);

            let placeholder_vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, placeholder_vp);
            let mut tree = ViewTree::new(root).expect("magnified shell tree");
            tree.compute_layout(1360.0, 840.0)
                .expect("magnified shell layout");

            let vp_b = tree
                .find_view_by_key("eutactic-viewport-host")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport host bounds");
            assert!(
                vp_b.width >= 300.0 && vp_b.height >= 300.0,
                "viewport collapsed at {preset:?}: {vp_b:?}"
            );

            let gizmo_seg = tree
                .find_view_by_key("viewport-gizmo-segmented")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-gizmo-segmented bounds");
            let style_seg = tree
                .find_view_by_key("viewport-style-segmented")
                .and_then(|id| tree.get_bounds(id))
                .expect("viewport-style-segmented bounds");
            assert!(
                gizmo_seg.height > prev_gizmo_h && gizmo_seg.width > prev_gizmo_w,
                "icon-only gizmo segmented control must grow at {preset:?}: {gizmo_seg:?} vs prev ({prev_gizmo_w}x{prev_gizmo_h})"
            );
            assert!(
                style_seg.height > prev_style_h && style_seg.width > prev_style_w,
                "icon-only style segmented control must grow at {preset:?}: {style_seg:?} vs prev ({prev_style_w}x{prev_style_h})"
            );
            prev_gizmo_h = gizmo_seg.height;
            prev_gizmo_w = gizmo_seg.width;
            prev_style_h = style_seg.height;
            prev_style_w = style_seg.width;

            let ui_size_btn = tree
                .find_view_by_key("status-ui-size-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("status-ui-size-btn bounds");
            assert!(
                ui_size_btn.width >= 16.0 && ui_size_btn.height >= 20.0,
                "status-ui-size-btn collapsed at {preset:?}: {ui_size_btn:?}"
            );
            assert!(
                ui_size_btn.x + ui_size_btn.width <= 1360.5,
                "status-ui-size-btn overflowed 1360px right edge at {preset:?}: {ui_size_btn:?}"
            );

            let export_b = tree
                .find_view_by_key("toolbar-export-btn")
                .and_then(|id| tree.get_bounds(id))
                .expect("toolbar-export-btn bounds");
            assert!(
                export_b.x + export_b.width <= 1360.5,
                "toolbar Export button overflowed 1360px right edge at {preset:?}: {export_b:?}"
            );

            // Preferences modal must hold layout invariants without overflowing vertically.
            ui.open_preferences_dialog(&state);
            let prefs_shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
            let mut prefs_tree = ViewTree::new(prefs_shell).expect("prefs shell tree");
            prefs_tree
                .compute_layout(1360.0, 840.0)
                .expect("prefs shell layout");
            let dlg_root = prefs_tree
                .get_bounds(prefs_tree.root().id())
                .expect("prefs root bounds");
            assert!(
                dlg_root.height <= 700.0,
                "Preferences dialog overflowed at {preset:?}: {dlg_root:?}"
            );
            let size_sel = prefs_tree
                .find_view_by_key("prefs-ui-size-select")
                .and_then(|id| prefs_tree.get_bounds(id))
                .expect("prefs-ui-size-select bounds");
            assert!(
                size_sel.width >= 180.0 && size_sel.height >= 22.0,
                "prefs-ui-size-select collapsed at {preset:?}: {size_sel:?}"
            );
            let body = prefs_tree
                .find_view_by_key("dialog-shell-body")
                .and_then(|id| prefs_tree.get_bounds(id))
                .expect("dialog-shell-body bounds");
            assert!(
                body.height >= 140.0,
                "Preferences dialog body crushed at {preset:?}: {body:?}"
            );
            ui.cancel_preferences_dialog(&state);
        }

        // Verify live preview + Cancel reverts UI magnification cleanly.
        ui.set_ui_size(SizePreset::Compact, &state);
        ui.open_preferences_dialog(&state);
        ui.prefs_ui_size_select
            .selected_signal()
            .set(Some(SizePreset::ExtraLarge.index()));
        ui.preview_preferences_draft(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::ExtraLarge);
        ui.cancel_preferences_dialog(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::Compact);
        assert_eq!(state.borrow().preferences.ui_size, SizePreset::Compact);

        // Verify step up / step down / reset / command palette search.
        ui.increase_ui_size(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::Default);
        ui.increase_ui_size(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::Large);
        ui.decrease_ui_size(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::Default);
        ui.reset_ui_size(&state);
        assert_eq!(ui.ui_size.get_untracked(), SizePreset::Compact);

        let pal_hits = crate::command_palette::filter_palette_commands("magnification");
        assert!(
            pal_hits
                .iter()
                .any(|c| c.id == crate::command_palette::CommandId::IncreaseUiSize),
            "Command Palette should find UI magnification commands"
        );
    }

    /// Wave 3 automated accessibility guardrail: walks the laid-out `ViewTree`
    /// across all workbench modes, Design drawer tabs, Simple mode, and all
    /// modal dialogs, asserting zero unlabeled or generically `"Select"`-named
    /// controls, zero nested interactive controls, and required landmarks/roles.
    #[test]
    fn accessibility_tree_invariants_across_modes_and_modals() {
        fn is_interactive_role(role: Role) -> bool {
            matches!(
                role,
                Role::Button
                    | Role::Switch
                    | Role::Checkbox
                    | Role::RadioButton
                    | Role::ComboBox
                    | Role::Slider
                    | Role::TextField
                    | Role::Tab
                    | Role::Link
            )
        }

        fn collect_descendant_text(view: &View, out: &mut String) {
            if view.a11y().hidden {
                return;
            }
            if let Some(tc) = view.text_content() {
                let t = tc.text.trim();
                if !t.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(t);
                }
            }
            for child in view.child_views() {
                collect_descendant_text(child, out);
            }
        }

        fn walk_a11y(
            view: &View,
            inside_interactive: Option<(Role, String)>,
            context: &str,
            violations: &mut Vec<String>,
        ) {
            let a11y = view.a11y();
            if a11y.hidden {
                return;
            }
            let role = a11y.role;
            let key = view.get_key().unwrap_or("<anon>");
            let explicit_label = a11y
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let next_interactive = if is_interactive_role(role) {
                if let Some((parent_role, ref parent_desc)) = inside_interactive {
                    // Composite TextField widgets (`NumberInput` steppers, `TextInput` clear/suffix
                    // actions) intentionally place internal `Role::Button` adornments inside their
                    // `Role::TextField` wrapper; forbid all other nested interactive combinations.
                    let is_allowed_textfield_adornment =
                        parent_role == Role::TextField && role == Role::Button;
                    if !is_allowed_textfield_adornment {
                        violations.push(format!(
                            "[{context}] nested interactive control: {role:?} (key={key:?}, label={explicit_label:?}) inside {parent_role:?} ({parent_desc})"
                        ));
                    }
                }

                // Form controls and buttons must carry an accessible name.
                let mut desc_text = String::new();
                if matches!(
                    role,
                    Role::Button
                        | Role::Tab
                        | Role::Link
                        | Role::Switch
                        | Role::Checkbox
                        | Role::RadioButton
                ) {
                    collect_descendant_text(view, &mut desc_text);
                }
                let has_name =
                    explicit_label.is_some() || a11y.labelled_by.is_some() || !desc_text.is_empty();
                if !has_name {
                    violations.push(format!(
                        "[{context}] unnamed {role:?} control (key={key:?})"
                    ));
                }
                if role == Role::ComboBox && explicit_label == Some("Select") {
                    violations.push(format!(
                        "[{context}] ComboBox fell back to generic \"Select\" label (key={key:?})"
                    ));
                }

                let self_desc = explicit_label
                    .map(ToOwned::to_owned)
                    .or_else(|| (!desc_text.is_empty()).then_some(desc_text))
                    .unwrap_or_else(|| format!("key={key:?}"));
                Some((role, self_desc))
            } else {
                inside_interactive
            };

            for child in view.child_views() {
                walk_a11y(child, next_interactive.clone(), context, violations);
            }
        }

        fn audit_tree(root: View, width: f32, height: f32, context: &str) -> ViewTree {
            let mut tree = ViewTree::new(root)
                .unwrap_or_else(|e| panic!("[{context}] ViewTree build failed: {e:?}"));
            tree.compute_layout(width, height)
                .unwrap_or_else(|e| panic!("[{context}] layout failed: {e:?}"));
            let mut violations = Vec::new();
            walk_a11y(tree.root(), None, context, &mut violations);
            assert!(
                violations.is_empty(),
                "[{context}] accessibility violations ({}):\n  - {}",
                violations.len(),
                violations.join("\n  - ")
            );
            tree
        }

        LatticeTheme::install_context();
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        ui.drawer_open.set(true);
        // Select Part 0 so Part Properties / Chemistry / Authoring panels render too.
        select_part_and_sync(&state, &ui, 0);

        // 1. Main workbench across all Design drawer tabs (0..=6).
        for tab in 0..=6 {
            ui.set_workbench_mode(WorkbenchMode::Design, &state);
            ui.drawer_tab.set(tab);
            let vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, vp);
            let tree = audit_tree(root, 1360.0, 840.0, &format!("Design/tab-{tab}"));

            // Verify required landmarks & tab semantics on Design mode.
            let mut has_main = false;
            let mut has_tablist = false;
            let mut has_tabpanel = false;
            let mut tab_count = 0usize;
            let mut has_list = false;
            tree.for_each_view(|v| match v.a11y().role {
                Role::Main => has_main = true,
                Role::TabList => has_tablist = true,
                Role::TabPanel => has_tabpanel = true,
                Role::Tab => tab_count += 1,
                Role::List => has_list = true,
                _ => {}
            });
            assert!(has_main, "Design/tab-{tab} missing Role::Main landmark");
            assert!(has_tablist, "Design/tab-{tab} missing Role::TabList");
            assert!(has_tabpanel, "Design/tab-{tab} missing Role::TabPanel");
            assert!(
                tab_count >= 7,
                "Design/tab-{tab} expected >=7 Role::Tab nodes, got {tab_count}"
            );
            assert!(
                has_list,
                "Design/tab-{tab} missing Role::List for Assembly parts"
            );
        }

        // 1b. Forked PresetPart recipe: exercises Recipe Parameters (`recipe-num-*`),
        //     `EditablePartGeometry::PresetPart` Part Properties, Recipe Editor, and
        //     the populated 1D/2D Design Sweep toolbar (`sweep-param-select`, etc.).
        {
            let forked_state = Rc::new(RefCell::new(WorkbenchState::new_default()));
            let forked_ui = WorkbenchUi::new();
            let (_name, toml) = forked_state
                .borrow_mut()
                .fork_preset_as_editable_recipe()
                .expect("fork default preset as editable recipe");
            forked_ui.sync_recipe_editor_text(&toml);
            if let Some(rec) = forked_state.borrow().active_recipe.clone() {
                forked_ui.sync_recipe_param_inputs(&rec);
            }
            select_part_and_sync(&forked_state, &forked_ui, 0);
            forked_ui.sec_part_props_open.set(true);
            forked_ui.drawer_open.set(true);

            for (tab, ctx) in [
                (5usize, "ForkedRecipe/RecipeEditor"),
                (6usize, "ForkedRecipe/DesignSweep"),
            ] {
                forked_ui.drawer_tab.set(tab);
                let vp = View::new()
                    .key("eutactic-3d-viewport")
                    .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
                let root = build_workbench_shell(&forked_state, &forked_ui, vp);
                let tree = audit_tree(root, 1360.0, 840.0, ctx);

                let mut has_recipe_heading = false;
                let mut has_params_heading = false;
                let mut recipe_num_count = 0usize;
                let mut has_sweep_param_select = false;
                tree.for_each_view(|v| {
                    if v.a11y().role == (Role::Heading { level: 3 }) {
                        if v.a11y().label.as_deref() == Some("Declarative Recipe") {
                            has_recipe_heading = true;
                        }
                        if v.a11y().label.as_deref() == Some("Recipe Parameters") {
                            has_params_heading = true;
                        }
                    }
                    if let Some(k) = v.get_key() {
                        if k.starts_with("recipe-num-") {
                            recipe_num_count += 1;
                        }
                        if k == "sweep-param-select" {
                            has_sweep_param_select = true;
                        }
                    }
                });
                assert!(
                    has_recipe_heading,
                    "{ctx} missing Declarative Recipe heading"
                );
                assert!(
                    has_params_heading,
                    "{ctx} missing Recipe Parameters heading"
                );
                assert!(
                    recipe_num_count >= 3,
                    "{ctx} expected >=3 dynamic recipe-num-* inputs, got {recipe_num_count}"
                );
                if tab == 6 {
                    assert!(
                        has_sweep_param_select,
                        "{ctx} expected populated Design Sweep toolbar (sweep-param-select)"
                    );
                }
            }
        }

        // 2. Place, Simulate, and Factory workbench modes.
        for mode in [
            WorkbenchMode::Place,
            WorkbenchMode::Simulate,
            WorkbenchMode::Factory,
        ] {
            ui.set_workbench_mode(mode, &state);
            let vp = View::new()
                .key("eutactic-3d-viewport")
                .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
            let root = build_workbench_shell(&state, &ui, vp);
            let _ = audit_tree(root, 1360.0, 840.0, &format!("Mode/{mode:?}"));
        }

        // 3. Simple (Beginner) mode.
        ui.set_workbench_mode(WorkbenchMode::Design, &state);
        ui.set_workspace_profile(WorkspaceProfile::Simple, &state);
        let vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, vp);
        let _ = audit_tree(root, 1360.0, 840.0, "SimpleMode");
        ui.set_workspace_profile(WorkspaceProfile::Full, &state);

        // 4. Preferences modal across all 4 tabs.
        ui.open_preferences_dialog(&state);
        for tab in 0..4 {
            ui.prefs_tab.set(tab);
            let shell = crate::prefs_dialog::build_preferences_shell(&state, &ui);
            let _ = audit_tree(shell, 1360.0, 840.0, &format!("Preferences/tab-{tab}"));
        }
        ui.cancel_preferences_dialog(&state);

        // 5. Export Assembly modal across all 4 tabs.
        for tab in 0..4 {
            ui.export_tab.set(tab);
            let shell = crate::export_dialog::build_export_shell(&state, &ui);
            let _ = audit_tree(shell, 1360.0, 840.0, &format!("Export/tab-{tab}"));
        }

        // 6. Studio Capture, Command Palette, Keyboard Shortcuts, New Machine, Round-Trip modals.
        let _ = audit_tree(
            crate::studio_dialog::build_studio_capture_shell(&state, &ui),
            1360.0,
            840.0,
            "StudioCapture",
        );
        let pal_tree = audit_tree(
            crate::command_palette::build_command_palette_shell(&state, &ui),
            1360.0,
            840.0,
            "CommandPalette",
        );
        let mut pal_has_dialog = false;
        let mut pal_has_status_live = false;
        pal_tree.for_each_view(|v| {
            if v.a11y().role == Role::Dialog {
                pal_has_dialog = true;
            }
            if v.a11y().role == Role::Status && v.a11y().live == lumina::Live::Polite {
                pal_has_status_live = true;
            }
        });
        assert!(pal_has_dialog, "CommandPalette missing Role::Dialog");
        assert!(
            pal_has_status_live,
            "CommandPalette missing Live::Polite Role::Status match count"
        );

        let _ = audit_tree(
            crate::shortcuts_dialog::build_shortcuts_shell(&ui),
            1360.0,
            840.0,
            "ShortcutsDialog",
        );
        let _ = audit_tree(
            crate::new_machine_dialog::build_new_machine_shell(&state, &ui),
            1360.0,
            840.0,
            "NewMachineDialog",
        );
        let _ = audit_tree(
            crate::roundtrip_dialog::build_roundtrip_shell(&state, &ui),
            1360.0,
            840.0,
            "RoundtripDialog",
        );
    }

    #[test]
    fn carving_20k_sphere_from_million_atom_benchmark_completes_quickly_and_undoes_cleanly() {
        let budget = eutactic_core::BuildBudget::default();
        let built =
            eutactic_cad::build_preset(&eutactic_cad::PresetParams::MillionAtomBenchmark, &budget)
                .expect("build million-atom benchmark");
        let initial_count = built.assembly.atoms.len();
        assert!(
            initial_count >= 1_000_000,
            "expected >= 1M atoms, got {initial_count}"
        );

        let mut st = WorkbenchState::new_default();
        st.active_recipe = None;
        st.params = eutactic_cad::PresetParams::MillionAtomBenchmark;
        st.assembly = built.assembly;
        st.drc = built.drc;
        st.selected_part = Some(0);
        st.authoring.shape_spec.kind = eutactic_cad::ShapeFillKind::Sphere;
        st.authoring.shape_spec.mode = eutactic_cad::ShapeFillMode::CarveFromSelected;
        st.authoring.shape_spec.center_a = [0.0, 0.0, 0.0];
        // R = 30 Å in cubic diamond (~0.176 atoms/Å³) encloses ~19,900 atoms (~20k).
        st.authoring.shape_spec.half_extents_a = [30.0, 30.0, 30.0];
        st.authoring.shape_spec.passivant = eutactic_cad::RecipePassivantKind::Hydrogen;

        let t0 = std::time::Instant::now();
        let (msg, toml_opt) = st
            .commit_shape_fill()
            .expect("carving 20k sphere from 1M benchmark must succeed");
        let elapsed = t0.elapsed();
        assert!(toml_opt.is_none());
        assert!(msg.contains("Carved"), "unexpected message: {msg}");

        let after_count = st.assembly.atoms.len();
        let carved = initial_count.saturating_sub(after_count);
        assert!(
            (18_000..=22_000).contains(&carved),
            "expected ~20k carved atoms, carved {carved} ({initial_count} -> {after_count})"
        );
        // Verify zero surviving atoms lie inside the carved 30 Å sphere.
        assert!(
            st.assembly
                .atoms
                .iter()
                .all(|a| a.position().length_squared() > 30.0 * 30.0),
            "found surviving atom inside carved sphere"
        );
        assert_eq!(st.drc.per_atom_clearance_angstrom.len(), after_count);
        assert!(
            elapsed.as_secs_f64() < 10.0,
            "carving 20k sphere from 1M benchmark took too long: {elapsed:?}"
        );

        // Undo restores the exact original 1M-atom assembly.
        assert!(st.undo_direct_edit());
        assert_eq!(st.assembly.atoms.len(), initial_count);
    }

    #[test]
    fn carving_sphere_from_bonded_standalone_part_repassivates_cut_surface() {
        let mut st = WorkbenchState::new_default();
        st.start_empty_freehand_canvas();
        st.authoring.shape_spec.kind = eutactic_cad::ShapeFillKind::Box;
        st.authoring.shape_spec.mode = eutactic_cad::ShapeFillMode::SolidCrystal;
        st.authoring.shape_spec.center_a = [0.0, 0.0, 0.0];
        st.authoring.shape_spec.half_extents_a = [10.0, 10.0, 10.0];
        st.authoring.shape_spec.passivant = eutactic_cad::RecipePassivantKind::Hydrogen;
        let _ = st.commit_shape_fill().expect("create bonded diamond box");
        let c_before = st
            .assembly
            .atoms
            .iter()
            .filter(|a| a.element == eutactic_core::Element::C)
            .count();
        let h_before = st
            .assembly
            .atoms
            .iter()
            .filter(|a| a.element == eutactic_core::Element::H)
            .count();
        assert!(c_before > 1_000);

        // Now carve a 5 Å sphere out of the bonded diamond cube and verify cut wall re-passivation.
        st.authoring.shape_spec.kind = eutactic_cad::ShapeFillKind::Sphere;
        st.authoring.shape_spec.mode = eutactic_cad::ShapeFillMode::CarveFromSelected;
        st.authoring.shape_spec.center_a = [0.0, 0.0, 0.0];
        st.authoring.shape_spec.half_extents_a = [5.0, 5.0, 5.0];
        let (msg, _) = st
            .commit_shape_fill()
            .expect("carve sphere from bonded box");
        assert!(
            msg.contains("re-passivated"),
            "bonded carve should re-passivate cut surface, got: {msg}"
        );
        let c_after = st
            .assembly
            .atoms
            .iter()
            .filter(|a| a.element == eutactic_core::Element::C)
            .count();
        let h_after = st
            .assembly
            .atoms
            .iter()
            .filter(|a| a.element == eutactic_core::Element::H)
            .count();
        assert!(
            c_after < c_before,
            "carving 5 Å sphere must remove carbon atoms ({c_before} -> {c_after})"
        );
        assert!(
            h_after > h_before,
            "carving bonded diamond must add surface H passivants ({h_before} -> {h_after})"
        );
        assert!(
            st.assembly
                .atoms
                .iter()
                .all(|a| a.bond_count() == a.target_valence()),
            "bonded carved diamond cavity must have zero dangling valences"
        );
    }

    #[test]
    fn shape_cage_rotation_handles_drag_snap_materialization_and_inspector_layout() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        {
            let mut st = state.borrow_mut();
            st.start_empty_freehand_canvas();
            st.activate_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
            st.authoring.shape_spec.kind = eutactic_cad::ShapeFillKind::Cylinder;
            st.authoring.shape_spec.mode = eutactic_cad::ShapeFillMode::SolidCrystal;
            st.authoring.shape_spec.center_a = [0.0, 0.0, 0.0];
            st.authoring.shape_spec.half_extents_a = [4.5, 4.5, 13.0];
            st.authoring.shape_spec.rotation_deg = [0.0, 90.0, 0.0];

            // 1. +Z Top handle must rotate with the cage onto +X (13.0, 0, 0), and outward dir -> +X.
            let overlay = st.authoring.build_shape_overlay();
            let top_pos = crate::renderer::ShapeFillHandle::PosZ.world_pos(&overlay);
            assert!(
                (top_pos - glam::Vec3::new(13.0, 0.0, 0.0)).length() < 1e-3,
                "expected +Z Top handle at +X (13,0,0), got {top_pos:?}"
            );
            let top_dir = crate::renderer::ShapeFillHandle::PosZ
                .world_outward_dir(&overlay)
                .expect("top outward dir");
            assert!((top_dir - glam::Vec3::X).length() < 1e-3);

            // 2. Dragging RotateY ring updates rotation_deg and soft-snaps near 45° multiples on release.
            st.authoring.shape_spec.rotation_deg = [0.0, 88.8, 0.0];
            st.authoring.shape_active_handle = Some(crate::renderer::ShapeFillHandle::RotateY);
            st.authoring.shape_dragging = true;
            st.authoring.shape_drag_last_uv = [0.5, 0.5];
            assert!(st.update_authoring_drag(0.502, 0.5, 502.0, 400.0, 1.0));
            let msg = st
                .finish_authoring_interaction(0.502, 0.5, false, false, false)
                .expect("rotation drag finish toast");
            assert!(msg.contains("Rotated Cylinder"), "unexpected toast: {msg}");
            assert!(
                (st.authoring.shape_spec.rotation_deg[1] - 90.0).abs() < 1e-6,
                "expected soft snap to 90°, got {:?}",
                st.authoring.shape_spec.rotation_deg
            );
        }

        // 3. Layout audit: Rotation X/Y/Z inputs, Align X/Y/Z/Reset buttons, and rotation badge
        // lay out cleanly without collapsing in both Full and Simple modes.
        let placeholder_vp = View::new()
            .key("eutactic-3d-viewport")
            .with_style(|s| s.flex_grow(1.0).min_width(240.0).min_height(240.0));
        let root = build_workbench_shell(&state, &ui, placeholder_vp);
        let mut tree = ViewTree::new(root).expect("pro shape rotation shell");
        tree.compute_layout(1360.0, 840.0)
            .expect("pro shape rotation layout");
        for key in [
            "shape-fill-rot-badge",
            "shape-rx-input",
            "shape-ry-input",
            "shape-rz-input",
            "shape-align-x-btn",
            "shape-align-y-btn",
            "shape-align-z-btn",
            "shape-rot-reset-btn",
        ] {
            let b = tree
                .find_view_by_key(key)
                .and_then(|id| tree.get_bounds(id))
                .unwrap_or_else(|| panic!("Shape rotation control '{key}' missing layout"));
            assert!(
                b.width >= 16.0 && b.height >= 18.0,
                "{key} collapsed: {b:?}"
            );
        }

        // 4. Materializing the 90° Y-rotated cylinder produces an X-aligned diamond cylinder.
        ui.commit_active_shape_fill(&state);
        let bb = state
            .borrow()
            .assembly
            .posed_bounds()
            .expect("rotated cylinder bounds");
        let span_x = bb.max.x - bb.min.x;
        let span_z = bb.max.z - bb.min.z;
        assert!(
            span_x > span_z + 10.0,
            "committed 90° Y-rotated cylinder should be longer along X than Z ({span_x:.1} vs {span_z:.1})"
        );
    }
}

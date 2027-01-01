//! Interactive 3D atomic CAD workbench for `eutactic`, built on `lumina-ui` + `wgpu 31`.

pub(crate) mod authoring_ops;
pub(crate) mod cad_author_panel;
pub(crate) mod camera;
pub(crate) mod camera_rail;
pub(crate) mod capture_job;
pub mod cavity_ao;
pub(crate) mod chemistry_panel;
pub(crate) mod clock_overlay;
pub(crate) mod command_palette;
pub(crate) mod dfm_panel;
pub(crate) mod drc_panel;
pub(crate) mod export_dialog;
pub(crate) mod factory_panel;
pub(crate) mod freehand_author;
pub(crate) mod headless_capture;
pub(crate) mod icons;
pub(crate) mod inspector;
pub(crate) mod keybindings;
pub(crate) mod machine_panel;
pub(crate) mod mechanosynth_panel;
pub(crate) mod menu;
pub(crate) mod mp4_muxer;
pub(crate) mod new_machine_dialog;
pub(crate) mod part_properties_panel;
pub mod pathtracer;
pub(crate) mod pathtracer_denoiser;
pub(crate) mod platform_io;
pub(crate) mod playbook_hud;
pub(crate) mod pmf_panel;
pub(crate) mod preferences;
pub(crate) mod prefs_dialog;
pub(crate) mod radial_wheel;
pub(crate) mod reactive_panel;
pub(crate) mod recipe_editor;
pub(crate) mod recipe_inspector;
pub mod renderer;
pub(crate) mod roundtrip_dialog;
pub(crate) mod selection_query;
pub(crate) mod shortcuts_dialog;
pub(crate) mod sim_worker;
pub(crate) mod state;
pub(crate) mod studio_dialog;
pub(crate) mod sweep_panel;
pub(crate) mod theme;
pub(crate) mod traj_panel;
pub(crate) mod unit_cell_dialog;
pub(crate) mod video_encoder;
pub(crate) mod viewport_hud;
pub mod wasm_worker;
pub(crate) mod worker;
pub(crate) mod workspace;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod workflow_e2e;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use lumina::{ForeignTextureId, Signal, StandardCommand, clone};
use web_time::Instant;

use crate::preferences::UserPreferences;
#[cfg(not(target_arch = "wasm32"))]
use crate::preferences::{FrameRateLimit, SizePreset};
use crate::renderer::AtomicRenderer;
use crate::state::{WorkbenchState, WorkbenchUi};
use crate::workspace::{build_3d_viewport, build_workbench_shell};

/// Launches the `eutactic` interactive 3D atomic CAD workbench (or runs headless GPU
/// `--render-still` / `--render-turntable` capture when requested on CLI).
pub fn run() {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(res) = headless_capture::maybe_run_headless_cli_capture() {
        if let Err(err) = res {
            eprintln!("eutactic-app capture error: {err}");
            std::process::exit(1);
        }
        return;
    }

    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut prefs = UserPreferences::load();
    #[cfg(not(target_arch = "wasm32"))]
    let mut ui_size_cli_err: Option<String> = None;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(size_spec) = parse_startup_ui_size_arg() {
        if let Some(preset) = SizePreset::parse_cli_spec(&size_spec) {
            prefs.ui_size = preset;
        } else {
            ui_size_cli_err = Some(format!(
                "Unrecognized --ui-size '{size_spec}' (use compact, default, large, or extra-large)."
            ));
        }
    }
    let actions = keybindings::default_registry();
    let saved_overrides = keybindings::load_overrides();
    let _collisions = actions.apply_overrides(&saved_overrides);
    let state = Rc::new(RefCell::new(WorkbenchState::new_with_preferences(
        prefs.clone(),
        true,
    )));
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(msg) = ui_size_cli_err {
        state.borrow_mut().pending_toast = Some((true, msg));
    }
    let ui = WorkbenchUi::new_with_preferences_and_actions(prefs.clone(), actions.clone(), true);

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(fps_spec) = parse_startup_max_fps_arg() {
        if let Some((preset, custom)) = FrameRateLimit::parse_cli_spec(&fps_spec) {
            let mut st = state.borrow_mut();
            if let Some(lim) = preset {
                st.preferences.frame_rate_limit = lim;
                st.cli_frame_rate_override = None;
                ui.prefs_fps_limit_select
                    .selected_signal()
                    .set(Some(lim.index()));
            } else if let Some(n) = custom {
                st.cli_frame_rate_override = Some(n);
            }
        } else {
            state.borrow_mut().pending_toast = Some((
                true,
                format!("Unrecognized --max-fps '{fps_spec}' (use vsync, unlimited, or 10..1000)."),
            ));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(delta_spec) = parse_startup_delta_arg() {
        let mut st = state.borrow_mut();
        if delta_spec.eq_ignore_ascii_case("bundled")
            || delta_spec.eq_ignore_ascii_case("bundled-airebo")
        {
            st.force_model = crate::state::ForceModelKind::BundledAireboDelta;
            st.recompute_active_forces();
            ui.force_model_select.selected_signal().set(Some(
                crate::state::ForceModelKind::BundledAireboDelta.index(),
            ));
        } else if delta_spec.eq_ignore_ascii_case("bundled-dft")
            || delta_spec.eq_ignore_ascii_case("dft")
        {
            st.force_model = crate::state::ForceModelKind::BundledDftHeteroDelta;
            st.recompute_active_forces();
            ui.force_model_select.selected_signal().set(Some(
                crate::state::ForceModelKind::BundledDftHeteroDelta.index(),
            ));
        } else {
            match std::fs::read(&delta_spec) {
                Ok(bytes) => {
                    let lbl = std::path::Path::new(&delta_spec)
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| delta_spec.clone());
                    match st.load_custom_delta_bytes(lbl, &bytes) {
                        Ok(_) => {
                            ui.force_model_select
                                .selected_signal()
                                .set(Some(crate::state::ForceModelKind::CustomDelta.index()));
                        }
                        Err(err) => {
                            st.pending_toast = Some((true, err));
                        }
                    }
                }
                Err(err) => {
                    st.pending_toast = Some((
                        true,
                        format!("Failed to read --delta-potential '{delta_spec}': {err}"),
                    ));
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(startup_project) = parse_startup_project_arg() {
        match eutactic_cad::ProjectBundle::read_path(&startup_project) {
            Ok(bundle) => {
                let name = bundle.name.clone();
                let load_res = state.borrow_mut().load_project_bundle(bundle);
                match load_res {
                    Ok(restored_mode) => {
                        state.borrow_mut().active_project_path = Some(startup_project);
                        let (style_idx, lens_idx, recipe_opt, preset_idx, restored_params) = {
                            let st = state.borrow();
                            let p_idx =
                                if st.active_recipe.is_none() && !st.is_imported_or_standalone() {
                                    eutactic_cad::PresetKind::ALL
                                        .iter()
                                        .position(|&k| k == st.params.kind())
                                } else {
                                    None
                                };
                            (
                                st.view.render_style as usize,
                                st.view.lens as usize,
                                st.active_recipe.clone(),
                                p_idx,
                                st.params,
                            )
                        };
                        ui.style_select.selected_signal().set(Some(style_idx));
                        ui.lens_select.selected_signal().set(Some(lens_idx));
                        ui.preset_select.selected_signal().set(preset_idx);
                        ui.sync_inspector_from_params(restored_params);
                        if let Some(ref rec) = recipe_opt {
                            ui.sync_recipe_param_inputs(rec);
                            if let Ok(toml) = rec.to_toml_string() {
                                ui.sync_recipe_editor_text(&toml);
                            }
                        }
                        ui.set_workbench_mode(restored_mode, &state);
                        state.borrow_mut().pending_toast =
                            Some((false, format!("Opened project '{name}'.")));
                    }
                    Err(err) => {
                        state.borrow_mut().pending_toast = Some((true, err));
                    }
                }
            }
            Err(err) => {
                state.borrow_mut().pending_toast = Some((
                    true,
                    format!(
                        "Failed to open project '{}': {err}",
                        startup_project.display()
                    ),
                ));
            }
        }
    } else if let Some(startup_input) = parse_startup_input_arg() {
        match std::fs::read_to_string(&startup_input) {
            Ok(text) => {
                let fname = startup_input
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "imported_structure.xyz".to_string());
                let mut st = state.borrow_mut();
                match st.import_structure_text(&fname, &text) {
                    Ok(sum) => {
                        ui.preset_select.selected_signal().set(None);
                        st.pending_toast = Some((
                            false,
                            format!(
                                "Imported {} ({} atoms · {} bonds).",
                                sum.format.display_name(),
                                sum.atom_count,
                                sum.bond_count
                            ),
                        ));
                    }
                    Err(err) => {
                        st.pending_toast = Some((true, err));
                    }
                }
            }
            Err(err) => {
                state.borrow_mut().pending_toast = Some((
                    true,
                    format!("Failed to read '{}': {err}", startup_input.display()),
                ));
            }
        }
    } else if let Some(startup_recipe) = parse_startup_recipe_arg() {
        let raw_text = std::fs::read_to_string(&startup_recipe).ok();
        match state
            .borrow_mut()
            .load_recipe_from_path(startup_recipe, true)
        {
            Ok(rec) => {
                ui.preset_select.selected_signal().set(None);
                ui.sync_recipe_param_inputs(&rec);
                if let Some(txt) = raw_text {
                    ui.sync_recipe_editor_text(&txt);
                }
            }
            Err(err) => {
                state.borrow_mut().recipe_error = Some(err);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(rel_path) = parse_startup_compare_relaxed_arg() {
        match std::fs::read_to_string(&rel_path) {
            Ok(text) => {
                let fname = rel_path.file_name().map_or_else(
                    || rel_path.display().to_string(),
                    |s| s.to_string_lossy().to_string(),
                );
                let cmp = state
                    .borrow_mut()
                    .compare_relaxed_structure_text(&text, &fname);
                match cmp {
                    Ok(_) => {
                        ui.roundtrip_open.set(true);
                    }
                    Err(err) => {
                        state.borrow_mut().pending_toast = Some((true, err));
                    }
                }
            }
            Err(err) => {
                state.borrow_mut().pending_toast = Some((
                    true,
                    format!(
                        "Failed to read --compare-relaxed '{}': {err}",
                        rel_path.display()
                    ),
                ));
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let initial_stop = read_web_url_tour().unwrap_or(WebTourStop::Bearing);
        apply_web_tour(initial_stop, &state, &ui);
    }

    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);

    // Install the user's preferred theme (Lattice default, lumina-ui built-in, or custom file)
    // and sync 3D viewport polarity, backdrop clear color, and selection rim accent.
    ui.apply_theme_preferences(&prefs, &state);

    let app_builder = lumina_ui::app("eutactic — Atomic CAD & Nanomechanics Workbench")
        .with_actions(actions)
        .size(1360, 840)
        .min_size(960, 600);
    // On `wasm32`, `requestAnimationFrame` is browser-VSynced; on native desktop, avoid
    // `.continuous_redraw()` so Vulkan/Wayland `Mailbox` never spins unboundedly at 4,000+ fps.
    // Instead, active animations/workers drive paced redraws and a lightweight 4 Hz interval
    // polls recipe file watching and deferred timers while idle (~0% GPU).
    #[cfg(target_arch = "wasm32")]
    let app_builder = app_builder.continuous_redraw();
    #[cfg(not(target_arch = "wasm32"))]
    let app_builder = app_builder.on_interval(std::time::Duration::from_millis(250), || {});
    #[cfg(all(feature = "devtools", not(target_arch = "wasm32")))]
    let app_builder = match std::env::var("LUMINA_DEVTOOLS_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
    {
        Some(port) => app_builder.devtools_port(port),
        None => app_builder,
    };

    #[cfg(not(target_arch = "wasm32"))]
    let app_builder = app_builder.on_file_drop(clone!([state, ui], move |event| match event {
        lumina_ui::FileDropEvent::Hovered { path } => {
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| path.display().to_string());
            ui.file_drop_hover.set(Some(name));
        }
        lumina_ui::FileDropEvent::Cancelled => {
            ui.file_drop_hover.set(None);
        }
        lumina_ui::FileDropEvent::Dropped { path } => {
            ui.file_drop_hover.set(None);
            ui.handle_dropped_path(&path, &state);
        }
        _ => {}
    }));

    let app_result = app_builder
        .on_shortcut_key(clone!([state, ui], move |key, mods| {
            if ui
                .shortcuts
                .handle_key_capture(&ui.shortcuts_open, key, mods, &ui.toasts)
            {
                return true;
            }
            // Honor factory alternate shortcuts for menu-owned actions while they
            // remain on their default binding (`Z` = Undo, `Y` = Redo, `?` = Shortcuts).
            if !ui.any_modal_open()
                && keybindings::matches_uncustomized_alternate(
                    &ui.actions,
                    keybindings::EDIT_UNDO,
                    key,
                    mods,
                )
            {
                let _ = ui.undo_and_sync(&state);
                return true;
            }
            if !ui.any_modal_open()
                && keybindings::matches_uncustomized_alternate(
                    &ui.actions,
                    keybindings::EDIT_REDO,
                    key,
                    mods,
                )
            {
                let _ = ui.redo_and_sync(&state);
                return true;
            }
            if (!ui.any_modal_open() || ui.shortcuts_open.get_untracked())
                && keybindings::matches_uncustomized_alternate(
                    &ui.actions,
                    keybindings::APP_KEYBOARD_SHORTCUTS,
                    key,
                    mods,
                )
            {
                ui.toggle_shortcuts_dialog(&state);
                return true;
            }
            if !ui.any_modal_open()
                && (keybindings::matches_uncustomized_alternate(
                    &ui.actions,
                    keybindings::VIEW_UI_SCALE_UP,
                    key,
                    mods,
                ) || (ui
                    .actions
                    .binding(keybindings::VIEW_UI_SCALE_UP)
                    .is_some_and(|b| !b.is_customized())
                    && lumina::Shortcut::new(lumina::Modifier::Primary, lumina::Key::Plus)
                        .matches(key, mods.ctrl, mods.shift, mods.alt, mods.meta)))
            {
                ui.increase_ui_size(&state);
                return true;
            }
            if !ui.any_modal_open()
                && keybindings::matches_uncustomized_alternate(
                    &ui.actions,
                    keybindings::VIEW_UI_SCALE_DOWN,
                    key,
                    mods,
                )
            {
                ui.decrease_ui_size(&state);
                return true;
            }
            false
        }))
        .menu_bar(clone!([state, ui], move |_cx| {
            menu::build_app_menu_bar(&state, &ui)
        }))
        .on_command(clone!([state, ui], move |cmd| match cmd {
            StandardCommand::Undo => {
                if ui.any_modal_open() {
                    return false;
                }
                ui.undo_and_sync(&state)
            }
            StandardCommand::Redo => {
                if ui.any_modal_open() {
                    return false;
                }
                ui.redo_and_sync(&state)
            }
            StandardCommand::Copy => {
                if ui.any_modal_open() {
                    return false;
                }
                let msg = state.borrow_mut().copy_selected_atoms_to_clipboard();
                if let Some(msg) = msg {
                    let _ = ui.toasts.info(msg);
                    ui.bump_hud();
                    true
                } else {
                    false
                }
            }
            StandardCommand::Paste => {
                if ui.any_modal_open() {
                    return false;
                }
                let msg = state.borrow_mut().paste_clipboard_atoms();
                if let Some(msg) = msg {
                    let _ = ui.toasts.success(msg);
                    ui.bump_scene();
                    true
                } else {
                    false
                }
            }
            _ => false,
        }))
        .action(
            keybindings::spec_for(keybindings::PHYSICS_PLAY_PAUSE),
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                if !ui.toggle_playback_space(&state)
                    && ui.workspace_profile.get_untracked().is_simple()
                    && ui.workbench_mode.get_untracked() == crate::state::WorkbenchMode::Design
                {
                    let pos = state.borrow().last_pointer_local.map(|[x, y]| (x, y));
                    ui.toggle_radial_wheel(pos);
                }
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_MOVE),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Translate);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_ROTATE),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Rotate);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_SCULPT),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Sculpt);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_DRAW),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Draw);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_SHAPE_FILL),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::ShapeFill);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_BOX_SELECT),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                state
                    .borrow_mut()
                    .set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::BoxSelect);
                ui.bump_scene();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::EDIT_SELECTION_QUERY),
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                ui.set_workbench_mode(crate::state::WorkbenchMode::Design, &state);
                state
                    .borrow_mut()
                    .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::BoxSelect);
                ui.selection_query_focus_rev
                    .set(ui.selection_query_focus_rev.get_untracked().wrapping_add(1));
                ui.bump_scene();
                ui.bump_hud();
            }),
        )
        .action(
            keybindings::spec_for(keybindings::TOOL_COMMIT_SHAPE_FILL),
            clone!([state, ui], move || {
                if ui.any_modal_open()
                    || ui.workbench_mode.get_untracked() != crate::state::WorkbenchMode::Design
                {
                    return;
                }
                let is_shape = state.borrow().transform_gizmo_mode
                    == crate::renderer::TransformGizmoMode::ShapeFill;
                if is_shape {
                    ui.commit_active_shape_fill(&state);
                }
            }),
        )
        .action(
            keybindings::spec_for(keybindings::EDIT_ERASE_ATOMS),
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                let msg = state.borrow_mut().erase_hovered_or_selected_atoms();
                if let Some(msg) = msg {
                    let _ = ui.toasts.info(msg);
                    ui.bump_scene();
                }
            }),
        )
        .action(
            keybindings::spec_for(keybindings::EDIT_DUPLICATE_CLUSTER),
            clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                ui.duplicate_selected_cluster(&state);
            }),
        )
        .action(
            keybindings::spec_for(keybindings::APP_DISMISS),
            clone!([state, ui], move || {
                if ui.shortcuts.is_capturing(&ui.shortcuts_open) {
                    ui.shortcuts.cancel_capture();
                    return;
                }
                if ui.is_radial_wheel_open() {
                    ui.close_radial_wheel();
                    return;
                }
                if ui.is_part_context_menu_open() {
                    ui.close_part_context_menu();
                    return;
                }
                if ui.cmd_palette_open.get_untracked() {
                    ui.cmd_palette_open.set(false);
                    return;
                }
                if ui.roundtrip_open.get_untracked() {
                    ui.roundtrip_open.set(false);
                    return;
                }
                if ui.new_machine_open.get_untracked() {
                    ui.new_machine_open.set(false);
                    return;
                }
                if ui.unit_cell_open.get_untracked() {
                    ui.unit_cell_open.set(false);
                    return;
                }
                if ui.export_open.get_untracked() {
                    ui.cancel_export_dialog(&state);
                    return;
                }
                if ui.studio_open.get_untracked() {
                    state.borrow_mut().stop_camera_rail_preview(false);
                    ui.studio_open.set(false);
                    return;
                }
                if ui.prefs_open.get_untracked() {
                    ui.cancel_preferences_dialog(&state);
                    return;
                }
                if ui.shortcuts_open.get_untracked() {
                    if !ui.shortcuts.search.get_untracked().trim().is_empty() {
                        ui.shortcuts.search.set("");
                    } else {
                        ui.shortcuts.close(&ui.shortcuts_open);
                    }
                    return;
                }
                if ui.playbook_open.get_untracked() {
                    ui.playbook_open.set(false);
                    return;
                }
                let had_sel = {
                    let mut st = state.borrow_mut();
                    let had_submode =
                        st.authoring.draw_fragment_stamp.is_some() || st.authoring.draw_erase_mode;
                    if had_submode {
                        st.authoring.draw_fragment_stamp = None;
                        st.authoring.draw_erase_mode = false;
                        st.gpu_dirty = true;
                        true
                    } else {
                        let had_gizmo =
                            st.transform_gizmo_mode != crate::renderer::TransformGizmoMode::Off;
                        if had_gizmo {
                            st.set_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Off);
                        }
                        let any_atom = !st.caliper_atoms.is_empty()
                            || !st.batch_selected_atoms.is_empty()
                            || st.view.selected_atom.is_some();
                        if any_atom {
                            st.clear_caliper();
                        }
                        let had_part = if !had_gizmo && !any_atom && st.selected_part.is_some() {
                            st.deselect_part();
                            true
                        } else {
                            false
                        };
                        any_atom || had_gizmo || had_part
                    }
                };
                let was_caliper = ui.caliper_mode.get_untracked();
                if was_caliper {
                    ui.caliper_mode.set(false);
                }
                if had_sel || was_caliper {
                    ui.bump_scene();
                    return;
                }
                if ui.drawer_open.get_untracked() {
                    ui.drawer_open.set(false);
                }
            }),
        )
        .on_setup({
            let st_slot = Rc::clone(&state);
            let id_sig = foreign_id.clone();
            let ui_clone = ui.clone();
            move |ctx| {
                let device = ctx.device_arc();
                let queue = ctx.queue_arc();
                let view = {
                    let mut st = st_slot.borrow_mut();
                    let gpu_solver =
                        eutactic_phys::GpuFireSolver::new(Arc::clone(&device), Arc::clone(&queue));
                    let mut renderer = AtomicRenderer::new(device, queue, 800, 640);
                    let had_pending_cam = if let Some(bm) = st.pending_camera_pose.take() {
                        renderer.camera.target = glam::Vec3::from_array(bm.target);
                        renderer.camera.yaw = bm.yaw;
                        renderer.camera.pitch = bm.pitch.clamp(-1.52, 1.52);
                        renderer.camera.distance = renderer.camera.clamp_distance(bm.distance);
                        true
                    } else {
                        false
                    };
                    let view = renderer.color_view();
                    st.renderer = Some(renderer);
                    st.gpu_solver = Some(Arc::new(gpu_solver));
                    st.gpu_dirty = true;
                    st.pending_refit = !had_pending_cam;
                    view
                };
                #[cfg(not(target_arch = "wasm32"))]
                let (win_handle, display_refresh_hz, hw_vsync_active) = {
                    let win = ctx.window().cloned();
                    let refresh_hz = win
                        .as_ref()
                        .and_then(|w| w.current_monitor())
                        .and_then(|m| m.refresh_rate_millihertz())
                        .map(|mh| f64::from(mh) / 1000.0);
                    let want_hw_vsync = {
                        let st = st_slot.borrow();
                        st.cli_frame_rate_override.is_none()
                            && st.preferences.frame_rate_limit == FrameRateLimit::Vsync
                    };
                    let mut vsync_active = false;
                    if want_hw_vsync && let Some(renderer) = ctx.renderer() {
                        renderer.set_presentation_mode(lumina::PresentationMode::Vsync);
                        vsync_active = true;
                    }
                    (win, refresh_hz, vsync_active)
                };
                if let Ok(id) = ctx.register_foreign_texture(Arc::new(view)) {
                    id_sig.set(Some(id));
                    let st_render = Rc::clone(&st_slot);
                    let ui_render = ui_clone.clone();
                    #[cfg(not(target_arch = "wasm32"))]
                    let mut last_paced_at: Option<std::time::Instant> = None;
                    ctx.on_pre_render(move |_device, _queue| {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let min_interval = st_render
                                .borrow()
                                .active_frame_interval(display_refresh_hz, hw_vsync_active);
                            pace_native_frame(&mut last_paced_at, min_interval);
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            if let Some(tour_stop) = take_web_pending_tour() {
                                apply_web_tour(tour_stop, &st_render, &ui_render);
                            }
                            for (name, bytes) in take_web_pending_drops() {
                                ui_render.handle_dropped_file(&name, &bytes, &st_render);
                            }
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let step_out = {
                                let mut st = st_render.borrow_mut();
                                if let Some(mut job) = st.active_capture.take() {
                                    let out = job.step_one_frame(&mut st);
                                    if matches!(
                                        out,
                                        crate::capture_job::CaptureStepOutcome::InProgress(_)
                                    ) {
                                        st.active_capture = Some(job);
                                    }
                                    Some(out)
                                } else {
                                    None
                                }
                            };
                            if let Some(out) = step_out {
                                match out {
                                    crate::capture_job::CaptureStepOutcome::InProgress(prog) => {
                                        ui_render.capture_progress.set(Some(prog));
                                        ui_render.bump_hud();
                                    }
                                    crate::capture_job::CaptureStepOutcome::Finished(msg) => {
                                        ui_render.capture_progress.set(None);
                                        ui_render.bump_scene();
                                        let _ = ui_render.toasts.success(msg);
                                    }
                                    crate::capture_job::CaptureStepOutcome::Failed(err) => {
                                        ui_render.capture_progress.set(None);
                                        ui_render.bump_scene();
                                        let _ = ui_render.toasts.error(err);
                                    }
                                }
                            }
                        }
                        let (
                            cmd,
                            scene_changed,
                            sync_hud,
                            sync_fps,
                            toast_msg,
                            open_traj,
                            needs_next_frame,
                        ) = {
                            let mut st = st_render.borrow_mut();
                            let ctx_part = if ui_render.part_context_menu_open.get_untracked() {
                                ui_render.part_context_menu_part.get_untracked()
                            } else {
                                None
                            };
                            st.view.highlighted_part = if let Some(pid) = ctx_part {
                                Some(pid)
                            } else if st.machine_playing || st.traj_playing || st.factory_playing {
                                None
                            } else {
                                st.selected_part
                            };
                            let (cmd, changed) = st.tick_and_render();
                            let toast_msg = st
                                .pending_toast
                                .take()
                                .or_else(|| st.async_pending_toast.borrow_mut().take());
                            let open_traj = std::mem::take(&mut st.pending_open_traj_tab);
                            let now = Instant::now();
                            let (sync_hud, sync_fps) =
                                if (now - st.last_hud_sync).as_millis() >= 200 {
                                    st.last_hud_sync = now;
                                    let hud = st.has_live_hud_activity();
                                    let is_idle = st.is_render_idle();
                                    let rounded_fps = st.fps.round().max(0.0) as u32;
                                    let fps_changed = is_idle != st.last_reported_idle
                                        || (!is_idle && rounded_fps != st.last_reported_fps);
                                    if fps_changed {
                                        st.last_reported_idle = is_idle;
                                        st.last_reported_fps = rounded_fps;
                                    }
                                    (hud, fps_changed)
                                } else {
                                    (false, false)
                                };
                            let needs_next_frame = st.needs_continuous_redraw();
                            (
                                cmd,
                                changed,
                                sync_hud,
                                sync_fps,
                                toast_msg,
                                open_traj,
                                needs_next_frame,
                            )
                        };
                        if let Some((is_err, msg)) = toast_msg {
                            if is_err {
                                let _ = ui_render.toasts.error(msg);
                            } else {
                                let _ = ui_render.toasts.success(msg);
                            }
                        }
                        if open_traj {
                            if ui_render.workspace_profile.get_untracked().is_simple() {
                                // In Simple Mode, keep playback running directly in the viewport without
                                // trapping the user inside an engineering drawer; they can click Pause on the clock pill.
                                ui_render.bump_hud();
                            } else {
                                ui_render.set_workbench_mode(
                                    crate::state::WorkbenchMode::Design,
                                    &st_render,
                                );
                                ui_render.drawer_open.set(true);
                                ui_render.drawer_tab.set(2);
                            }
                        }
                        if scene_changed {
                            let (style_idx, active_rec) = {
                                let st = st_render.borrow();
                                (st.view.render_style as usize, st.active_recipe.clone())
                            };
                            ui_render
                                .style_select
                                .selected_signal()
                                .set(Some(style_idx));
                            if let Some(rec) = active_rec {
                                ui_render.sync_recipe_param_inputs(&rec);
                            }
                            ui_render.bump_scene();
                        } else {
                            if sync_hud {
                                let rail_u = {
                                    let st = st_render.borrow();
                                    st.camera_rail_preview_playing
                                        .then_some(st.camera_rail_preview_u)
                                };
                                if let Some(u) = rail_u {
                                    ui_render.studio_rail_preview_u.set(u);
                                }
                                ui_render.bump_hud();
                            }
                            if sync_fps {
                                ui_render.bump_fps();
                            }
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        if needs_next_frame && let Some(ref win) = win_handle {
                            win.request_redraw();
                        }
                        #[cfg(target_arch = "wasm32")]
                        let _ = needs_next_frame;
                        cmd
                    });
                }
                #[cfg(target_arch = "wasm32")]
                if let Some(window) = web_sys::window()
                    && let Ok(ev) = web_sys::Event::new("eutactic-ready")
                {
                    let _ = window.dispatch_event(&ev);
                }
            }
        })
        .build(move |cx| {
            let foreign_updater = cx.foreign_textures();
            let vp_id = foreign_id.get();
            let viewport_view = build_3d_viewport(vp_id, &state, &ui, foreign_updater);
            build_workbench_shell(&state, &ui, viewport_view)
        })
        .run();

    if let Err(err) = app_result {
        eprintln!("eutactic-app failed: {err}");
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pace_native_frame(
    last_paced_at: &mut Option<std::time::Instant>,
    min_interval: Option<std::time::Duration>,
) {
    let Some(interval) = min_interval else {
        *last_paced_at = None;
        return;
    };
    let now = std::time::Instant::now();
    if let Some(prev) = *last_paced_at {
        let target = prev + interval;
        if now < target {
            let remaining = target.saturating_duration_since(now);
            let spin_margin = std::time::Duration::from_micros(500);
            if remaining > spin_margin {
                std::thread::sleep(remaining - spin_margin);
            }
            while std::time::Instant::now() < target {
                std::thread::yield_now();
            }
        }
    }
    *last_paced_at = Some(std::time::Instant::now());
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_max_fps_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--max-fps"))
        .and_then(|w| w.get(1).cloned())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_ui_size_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--ui-size"))
        .and_then(|w| w.get(1).cloned())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_delta_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--delta-potential"))
        .and_then(|w| w.get(1).cloned())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_project_arg() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(val) = args
        .windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--project"))
        .and_then(|w| w.get(1))
    {
        return Some(std::path::PathBuf::from(val));
    }
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--delta-potential"
            || a == "--recipe"
            || a == "--input"
            || a == "--project"
            || a == "--compare-relaxed"
            || a == "--max-fps"
            || a == "--ui-size"
        {
            i += 2;
            continue;
        }
        let lower = a.to_ascii_lowercase();
        if !a.starts_with('-') && lower.ends_with(".eutactic") {
            return Some(std::path::PathBuf::from(a));
        }
        i += 1;
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_compare_relaxed_arg() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--compare-relaxed"))
        .and_then(|w| w.get(1))
        .map(std::path::PathBuf::from)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_input_arg() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(val) = args
        .windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--input"))
        .and_then(|w| w.get(1))
    {
        return Some(std::path::PathBuf::from(val));
    }
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--delta-potential"
            || a == "--recipe"
            || a == "--input"
            || a == "--project"
            || a == "--compare-relaxed"
            || a == "--max-fps"
            || a == "--ui-size"
        {
            i += 2;
            continue;
        }
        let lower = a.to_ascii_lowercase();
        if !a.starts_with('-')
            && (lower.ends_with(".xyz")
                || lower.ends_with(".extxyz")
                || lower.ends_with(".pdb")
                || lower.ends_with(".ent")
                || lower.ends_with(".mmp")
                || lower.ends_with(".data")
                || lower.ends_with(".lmpdata"))
        {
            return Some(std::path::PathBuf::from(a));
        }
        i += 1;
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_startup_recipe_arg() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(val) = args
        .windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--recipe"))
        .and_then(|w| w.get(1))
    {
        return Some(std::path::PathBuf::from(val));
    }
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--delta-potential"
            || a == "--recipe"
            || a == "--input"
            || a == "--project"
            || a == "--compare-relaxed"
            || a == "--max-fps"
            || a == "--ui-size"
        {
            i += 2;
            continue;
        }
        if !a.starts_with('-') && (a.ends_with(".toml") || a.ends_with(".json")) {
            return Some(std::path::PathBuf::from(a));
        }
        i += 1;
    }
    None
}

/// Interactive Guided Tour stops exposed via `?tour=<key>` and `window.__eutactic_pending_tour`
/// in the zero-install WebGPU browser showcase.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebTourStop {
    /// Heteroatomic Strained-Shell Bearing with X cutaway revealing the internal rotor.
    Bearing,
    /// 6-DOF Stewart Mechanical Arm (Hexapod) with live IK poses.
    Stewart,
    /// Live 60 fps Coupled BAOAB Planetary Diamondoid Reducer in `Simulate` mode.
    Simulate,
    /// Atomic DFM 5-axis mechanosynthetic tooltip reachability lens and audit tab.
    Dfm,
    /// Multiscale Reactive Sub-Box (`M5b`) coupling lens and drawer tab.
    Reactive,
    /// Live `.eutactic.toml` Recipe Editor tab pre-loaded with the Parametric Sleeve Bearing.
    Recipe,
    /// 90° Orthogonal Diamondoid Gears running unconstrained Free 6-DOF on CNT axles & hex caps.
    Gears,
    /// Molecular Piston Pump compressing 64 explicit 6-DOF Ne molecules under a housing cutaway.
    Pump,
    /// Sealed Tilted-Annular-Cam CO₂ Filter compressing 16 CO₂ + 16 N₂ under a housing cutaway.
    Co2,
}

#[cfg(any(target_arch = "wasm32", test))]
fn parse_web_tour_key(raw: &str) -> Option<WebTourStop> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bearing" | "hetero" | "shell" => Some(WebTourStop::Bearing),
        "stewart" | "hexapod" | "arm" => Some(WebTourStop::Stewart),
        "simulate" | "machine" | "planetary" | "gearbox" => Some(WebTourStop::Simulate),
        "gears" | "orthogonal" | "6dof" => Some(WebTourStop::Gears),
        "pump" | "fluid" | "valve" => Some(WebTourStop::Pump),
        "co2" | "cam" | "filter" | "separator" => Some(WebTourStop::Co2),
        "dfm" | "tooltip" | "reachability" => Some(WebTourStop::Dfm),
        "reactive" | "subbox" | "m5b" => Some(WebTourStop::Reactive),
        "recipe" | "editor" | "toml" => Some(WebTourStop::Recipe),
        _ => None,
    }
}

#[cfg(target_arch = "wasm32")]
fn read_web_url_tour() -> Option<WebTourStop> {
    let search = web_sys::window()?.location().search().ok()?;
    for pair in search.trim_start_matches('?').split('&') {
        if let Some(val) = pair.strip_prefix("tour=")
            && let Some(stop) = parse_web_tour_key(val)
        {
            return Some(stop);
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn take_web_pending_tour() -> Option<WebTourStop> {
    let window = web_sys::window()?;
    let key_js = wasm_bindgen::JsValue::from_str("__eutactic_pending_tour");
    let val = js_sys::Reflect::get(&window, &key_js).ok()?;
    let key = val.as_string()?;
    if key.is_empty() {
        return None;
    }
    let _ = js_sys::Reflect::set(&window, &key_js, &wasm_bindgen::JsValue::NULL);
    parse_web_tour_key(&key)
}

#[cfg(target_arch = "wasm32")]
fn take_web_pending_drops() -> Vec<(String, Vec<u8>)> {
    use wasm_bindgen::JsCast;

    let Some(window) = web_sys::window() else {
        return Vec::new();
    };
    let key_js = wasm_bindgen::JsValue::from_str("__eutactic_pending_drops");
    let Ok(val) = js_sys::Reflect::get(&window, &key_js) else {
        return Vec::new();
    };
    let Ok(arr) = val.dyn_into::<js_sys::Array>() else {
        return Vec::new();
    };
    let len = arr.length();
    if len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(len as usize);
    let name_key = wasm_bindgen::JsValue::from_str("name");
    let bytes_key = wasm_bindgen::JsValue::from_str("bytes");
    for _ in 0..len {
        let item = arr.shift();
        let Ok(name_val) = js_sys::Reflect::get(&item, &name_key) else {
            continue;
        };
        let Ok(bytes_val) = js_sys::Reflect::get(&item, &bytes_key) else {
            continue;
        };
        let Some(name) = name_val.as_string() else {
            continue;
        };
        let bytes = js_sys::Uint8Array::new(&bytes_val).to_vec();
        out.push((name, bytes));
    }
    out
}

#[cfg(any(target_arch = "wasm32", test))]
fn apply_web_tour(stop: WebTourStop, state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    use crate::renderer::ViewportLens;
    use eutactic_cad::{PresetKind, RecipeTemplate};

    let set_cutaway = |x_frac: f32, housing_only: bool| {
        ui.slice_x.set(x_frac);
        ui.slice_y.set(1.0);
        ui.slice_z.set(1.0);
        ui.cut_housing_toggle.set(housing_only);
        let mut st = state.borrow_mut();
        st.view.slice_x = x_frac;
        st.view.slice_y = 1.0;
        st.view.slice_z = 1.0;
        st.view.cut_housing_only = housing_only;
        st.gpu_dirty = true;
    };

    match stop {
        WebTourStop::Bearing => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::HeteroatomicBearing)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.select_preset(PresetKind::HeteroatomicBearing, state);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::ElementCpk as usize));
            ui.select_lens(ViewportLens::ElementCpk as usize, state);
            set_cutaway(0.52, true);
            ui.drawer_open.set(false);
        }
        WebTourStop::Stewart => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::StewartArm)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.select_preset(PresetKind::StewartArm, state);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::Subassembly as usize));
            ui.select_lens(ViewportLens::Subassembly as usize, state);
            set_cutaway(1.0, false);
            ui.drawer_open.set(false);
        }
        WebTourStop::Simulate => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::PlanetaryReducer)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            state.borrow_mut().pending_auto_play_machine = true;
            ui.select_preset(PresetKind::PlanetaryReducer, state);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::Subassembly as usize));
            ui.select_lens(ViewportLens::Subassembly as usize, state);
            set_cutaway(1.0, false);
        }
        WebTourStop::Dfm => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::HeteroatomicBearing)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.select_preset(PresetKind::HeteroatomicBearing, state);
            set_cutaway(1.0, false);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::AtomicDfm as usize));
            ui.select_lens(ViewportLens::AtomicDfm as usize, state);
            ui.drawer_tab.set(3);
            ui.drawer_open.set(true);
        }
        WebTourStop::Reactive => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::ReactiveSubbox)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.select_preset(PresetKind::ReactiveSubbox, state);
            set_cutaway(1.0, false);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::SubboxCoupling as usize));
            ui.select_lens(ViewportLens::SubboxCoupling as usize, state);
            ui.drawer_tab.set(4);
            ui.drawer_open.set(true);
        }
        WebTourStop::Recipe => {
            set_cutaway(0.55, true);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::ElementCpk as usize));
            ui.select_lens(ViewportLens::ElementCpk as usize, state);
            crate::recipe_editor::load_template_into_recipe_editor(
                RecipeTemplate::SleeveBearing,
                state,
                ui,
            );
            if ui.drawer_height.get_untracked() < 260.0 {
                ui.drawer_height.set(280.0);
            }
            ui.drawer_tab.set(5);
            ui.drawer_open.set(true);
        }
        WebTourStop::Gears => {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::OrthogonalGears)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            {
                let mut st = state.borrow_mut();
                st.machine_free_6dof = true;
                st.pending_auto_play_machine = true;
            }
            ui.select_preset(PresetKind::OrthogonalGears, state);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::ElementCpk as usize));
            ui.select_lens(ViewportLens::ElementCpk as usize, state);
            set_cutaway(1.0, false);
            ui.set_workbench_mode(crate::state::WorkbenchMode::Simulate, state);
        }
        WebTourStop::Pump => {
            const PUMP_TOML: &str =
                include_str!("../../../examples/recipes/molecular_pump.eutactic.toml");
            ui.recipe_editor.set_text(PUMP_TOML);
            ui.recipe_editor.set_diagnostics(Vec::new());
            {
                let mut st = state.borrow_mut();
                st.active_recipe_path = None;
                st.machine_free_6dof = false;
                st.pending_auto_play_machine = true;
            }
            crate::recipe_editor::compile_and_load_recipe_from_editor(state, ui, true);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::ElementCpk as usize));
            ui.select_lens(ViewportLens::ElementCpk as usize, state);
            set_cutaway(0.51, true);
            ui.set_workbench_mode(crate::state::WorkbenchMode::Simulate, state);
        }
        WebTourStop::Co2 => {
            const CO2_TOML: &str =
                include_str!("../../../examples/recipes/co2_cam_filter.eutactic.toml");
            ui.recipe_editor.set_text(CO2_TOML);
            ui.recipe_editor.set_diagnostics(Vec::new());
            {
                let mut st = state.borrow_mut();
                st.active_recipe_path = None;
                st.machine_free_6dof = false;
                st.pending_auto_play_machine = true;
            }
            crate::recipe_editor::compile_and_load_recipe_from_editor(state, ui, true);
            ui.lens_select
                .selected_signal()
                .set(Some(ViewportLens::ElementCpk as usize));
            ui.select_lens(ViewportLens::ElementCpk as usize, state);
            set_cutaway(0.53, true);
            ui.set_workbench_mode(crate::state::WorkbenchMode::Simulate, state);
        }
    }
    ui.bump_scene();
}

#[cfg(test)]
mod web_tour_tests {
    use super::*;

    #[test]
    fn web_tour_key_parsing_covers_all_nine_stops() {
        assert_eq!(parse_web_tour_key("bearing"), Some(WebTourStop::Bearing));
        assert_eq!(parse_web_tour_key("stewart"), Some(WebTourStop::Stewart));
        assert_eq!(parse_web_tour_key("simulate"), Some(WebTourStop::Simulate));
        assert_eq!(parse_web_tour_key("machine"), Some(WebTourStop::Simulate));
        assert_eq!(parse_web_tour_key("gears"), Some(WebTourStop::Gears));
        assert_eq!(parse_web_tour_key("pump"), Some(WebTourStop::Pump));
        assert_eq!(parse_web_tour_key("fluid"), Some(WebTourStop::Pump));
        assert_eq!(parse_web_tour_key("co2"), Some(WebTourStop::Co2));
        assert_eq!(parse_web_tour_key("cam"), Some(WebTourStop::Co2));
        assert_eq!(parse_web_tour_key("filter"), Some(WebTourStop::Co2));
        assert_eq!(parse_web_tour_key("dfm"), Some(WebTourStop::Dfm));
        assert_eq!(parse_web_tour_key("reactive"), Some(WebTourStop::Reactive));
        assert_eq!(parse_web_tour_key("recipe"), Some(WebTourStop::Recipe));
        assert_eq!(parse_web_tour_key("unknown"), None);
    }

    #[test]
    fn apply_web_tour_transitions_all_nine_stops_cleanly() {
        let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
        let ui = WorkbenchUi::new();
        for stop in [
            WebTourStop::Co2,
            WebTourStop::Bearing,
            WebTourStop::Stewart,
            WebTourStop::Simulate,
            WebTourStop::Gears,
            WebTourStop::Pump,
            WebTourStop::Dfm,
            WebTourStop::Reactive,
            WebTourStop::Recipe,
        ] {
            apply_web_tour(stop, &state, &ui);
            if matches!(
                stop,
                WebTourStop::Co2 | WebTourStop::Simulate | WebTourStop::Gears | WebTourStop::Pump
            ) {
                assert_eq!(
                    ui.workbench_mode.get_untracked(),
                    crate::state::WorkbenchMode::Simulate
                );
                assert!(ui.drawer_open.get_untracked());
                assert!(state.borrow().pending_auto_play_machine);
            }
            if stop == WebTourStop::Co2 {
                assert!((state.borrow().view.slice_x - 0.53).abs() < 1e-4);
                assert!(state.borrow().view.cut_housing_only);
                assert!(state.borrow().active_recipe.is_some());
            }
        }
        assert!(ui.drawer_open.get_untracked());
        assert_eq!(ui.drawer_tab.get_untracked(), 5);
        assert!(state.borrow().active_recipe.is_some());
    }
}

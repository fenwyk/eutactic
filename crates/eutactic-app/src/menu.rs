//! Native platform menu bar for `eutactic-app` (`MenuBarStyle::Platform`).
//!
//! On macOS, `lumina-ui` mounts these menus directly into the screen-top system
//! menu bar (merging the standard App, Window, and Help roles automatically).
//! On Windows, Linux, and the web, `lumina-ui` renders a standard top menu bar.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{StandardCommand, clone};
use lumina_ui::widgets::{MenuBarItem, MenuEntry, menu_bar_item, menu_item, menu_separator};

use crate::keybindings;

use crate::preferences::{MateGizmoMode, SizePreset, WorkspaceProfile};
use crate::renderer::{RenderStyle, ViewportLens};
use crate::state::{LengthUnit, WorkbenchMode, WorkbenchState, WorkbenchUi};

/// Returns the live menu accelerator for `id`, returning `None` while the user is
/// recording a new shortcut so macOS `NSMenu` never intercepts chords during capture.
pub(crate) fn effective_menu_shortcut(
    ui: &WorkbenchUi,
    id: lumina_ui::ActionId,
) -> Option<lumina::Shortcut> {
    let shortcuts_open = ui.shortcuts_open.get();
    let _actions_rev = ui.actions.revision().get();
    let capturing_shortcut = shortcuts_open && ui.shortcuts.capturing.get().is_some();
    if capturing_shortcut {
        None
    } else {
        ui.actions.shortcut(id)
    }
}

/// Builds the reactive platform menu bar items from current workbench state & UI signals.
pub fn build_app_menu_bar(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<MenuBarItem> {
    // Subscribe to reactive signals so checkmarks & enabled states stay live.
    let is_dark = ui.dark_mode.get();
    let ui_size = ui.ui_size.get();
    let is_simple = ui.workspace_profile.get().is_simple();
    let drawer_open = ui.drawer_open.get();
    let caliper_on = ui.caliper_mode.get();
    let _scene_rev = ui.scene_rev.get();
    let _export_open = ui.export_open.get();
    let _studio_open = ui.studio_open.get();
    let _prefs_open = ui.prefs_open.get();
    let sc = |id: lumina_ui::ActionId| effective_menu_shortcut(ui, id);

    let (
        unit,
        style,
        lens,
        element_palette,
        mate_gizmo_pinned,
        show_cut_frame,
        hide_h,
        cut_housing,
        overlay_clearance,
        overlay_drives,
        overlay_reactive,
        studio_shadows,
        live_pathtrace,
        pathtrace_denoiser,
        cavity_ao_mode,
        polar_charge_mode,
        chemical_yield_mode,
        has_selection,
        is_busy,
        has_mate,
        has_recipe,
        gizmo_mode,
        bookmark_names,
    ) = {
        let st = state.borrow();
        let has_sel = !st.caliper_atoms.is_empty()
            || !st.batch_selected_atoms.is_empty()
            || st.view.selected_atom.is_some()
            || st.selected_part.is_some();
        let bms: Vec<String> = st.camera_bookmarks.iter().map(|b| b.name.clone()).collect();
        (
            st.length_unit,
            st.view.render_style,
            st.view.lens,
            st.view.element_palette,
            st.preferences.mate_gizmo_mode == MateGizmoMode::Always,
            st.view.show_cutaway_frame,
            st.view.hide_hydrogens,
            st.view.cut_housing_only,
            st.view.overlay_bearing_clearance,
            st.view.overlay_joint_drives,
            st.view.overlay_reactive_events,
            st.view.studio_shadows,
            st.view.live_pathtrace,
            st.view.pathtrace_denoiser == crate::pathtracer_denoiser::DenoiserMode::Neural,
            st.view.cavity_ao,
            st.polar_charge_mode,
            st.dfm_config.yield_mode,
            has_sel,
            st.worker.is_busy(),
            st.clamped_mate_index().is_some(),
            st.active_recipe.is_some(),
            st.transform_gizmo_mode,
            bms,
        )
    };

    // File menu
    let file_menu = menu_bar_item(
        "File",
        vec![
            menu_item("New Machine…")
                .shortcut_opt(sc(keybindings::FILE_NEW_MACHINE))
                .action(clone!([state, ui], move || {
                    ui.open_new_machine_dialog(&state);
                }))
                .into(),
            menu_item("New Empty Freehand Canvas")
                .action(clone!([state, ui], move || {
                    ui.start_empty_freehand_canvas(&state);
                }))
                .into(),
            menu_item("New Freehand Molecule Seed (CH₄)")
                .action(clone!([state, ui], move || {
                    ui.start_freehand_seed_canvas(&state);
                }))
                .into(),
            menu_separator(),
            menu_item("Save Project…")
                .shortcut_opt(sc(keybindings::FILE_SAVE_PROJECT))
                .action(clone!([state, ui], move || {
                    ui.save_project_via_dialog(&state);
                }))
                .into(),
            menu_item("Save Project As…")
                .shortcut_opt(sc(keybindings::FILE_SAVE_PROJECT_AS))
                .action(clone!([state, ui], move || {
                    ui.save_project_as_via_dialog(&state);
                }))
                .into(),
            menu_item("Open Project…")
                .shortcut_opt(sc(keybindings::FILE_OPEN_PROJECT))
                .action(clone!([state, ui], move || {
                    ui.open_project_via_dialog(&state);
                }))
                .into(),
            menu_separator(),
            menu_item("Open Recipe…")
                .shortcut_opt(sc(keybindings::FILE_OPEN_RECIPE))
                .action(clone!([state, ui], move || {
                    ui.open_recipe_via_dialog(&state);
                }))
                .into(),
            menu_item("Live Recipe Editor")
                .shortcut_opt(sc(keybindings::FILE_RECIPE_EDITOR))
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.open_recipe_editor(&state);
                }))
                .into(),
            menu_item("Fork as Editable Recipe")
                .disabled(is_busy || has_recipe)
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    let res = state.borrow_mut().fork_preset_as_editable_recipe();
                    match res {
                        Ok((name, toml)) => {
                            ui.preset_select.selected_signal().set(None);
                            ui.sync_recipe_editor_text(&toml);
                            if let Some(ref rec) = state.borrow().active_recipe {
                                ui.sync_recipe_param_inputs(rec);
                            }
                            ui.sync_selected_part_inputs(&state.borrow());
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
                .into(),
            menu_item("Import Structure…")
                .shortcut_opt(sc(keybindings::FILE_IMPORT))
                .action(clone!([state, ui], move || {
                    ui.import_structure_via_dialog(&state);
                }))
                .into(),
            menu_item("Custom Crystal / Import CIF…")
                .action(clone!([state, ui], move || {
                    ui.open_unit_cell_dialog(&state);
                }))
                .into(),
            menu_item("Load Trajectory…")
                .shortcut_opt(sc(keybindings::FILE_LOAD_TRAJECTORY))
                .action(clone!([state, ui], move || {
                    ui.load_trajectory_via_dialog(&state);
                }))
                .into(),
            menu_item("Compare Relaxed Structure…")
                .shortcut_opt(sc(keybindings::FILE_COMPARE_RELAXED))
                .action(clone!([state, ui], move || {
                    ui.compare_relaxed_structure_via_dialog(&state);
                }))
                .into(),
            menu_separator(),
            menu_item("Export Engineering Package…")
                .shortcut_opt(sc(keybindings::FILE_REVIEW_PACKAGE))
                .action(clone!([state, ui], move || {
                    ui.export_engineering_package_via_dialog(&state);
                }))
                .into(),
            menu_item("Studio Still & Video Capture…")
                .shortcut_opt(sc(keybindings::FILE_STUDIO_CAPTURE))
                .action(clone!([state, ui], move || {
                    ui.open_studio_capture_dialog(&state);
                }))
                .into(),
            menu_item("Export…")
                .shortcut_opt(sc(keybindings::FILE_EXPORT))
                .action(clone!([state, ui], move || {
                    ui.open_export_dialog(&state);
                }))
                .into(),
            menu_separator(),
            menu_item("Preferences…")
                .shortcut_opt(sc(keybindings::APP_PREFERENCES))
                .action(clone!([state, ui], move || {
                    ui.open_preferences_dialog(&state);
                }))
                .into(),
        ],
    );

    // Edit menu: standard responder-chain items (text fields first, AppBuilder::on_command
    // handles Undo/Redo/Copy/Paste fallback for direct atomic edits) + Command Palette + Clear Selection.
    let edit_entries = vec![
        menu_item("Undo")
            .shortcut_opt(sc(keybindings::EDIT_UNDO))
            .action(|| lumina_ui::dispatch_command(StandardCommand::Undo))
            .into(),
        menu_item("Redo")
            .shortcut_opt(sc(keybindings::EDIT_REDO))
            .action(|| lumina_ui::dispatch_command(StandardCommand::Redo))
            .into(),
        menu_separator(),
        menu_item("Cut")
            .shortcut_opt(sc(keybindings::EDIT_CUT))
            .action(|| lumina_ui::dispatch_command(StandardCommand::Cut))
            .into(),
        menu_item("Copy")
            .shortcut_opt(sc(keybindings::EDIT_COPY))
            .action(|| lumina_ui::dispatch_command(StandardCommand::Copy))
            .into(),
        menu_item("Paste")
            .shortcut_opt(sc(keybindings::EDIT_PASTE))
            .action(|| lumina_ui::dispatch_command(StandardCommand::Paste))
            .into(),
        menu_item("Select All")
            .shortcut_opt(sc(keybindings::EDIT_SELECT_ALL))
            .action(|| lumina_ui::dispatch_command(StandardCommand::SelectAll))
            .into(),
        menu_item("Select by Query…")
            .shortcut_opt(sc(keybindings::EDIT_SELECTION_QUERY))
            .action(clone!([state, ui], move || {
                ui.set_workbench_mode(crate::state::WorkbenchMode::Design, &state);
                state
                    .borrow_mut()
                    .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::BoxSelect);
                ui.selection_query_focus_rev
                    .set(ui.selection_query_focus_rev.get_untracked().wrapping_add(1));
                ui.bump_scene();
                ui.bump_hud();
            }))
            .into(),
        menu_item("Grow Selection (+1 Bond)")
            .disabled(!has_selection)
            .action(clone!([state, ui], move || {
                let n = state.borrow_mut().grow_active_selection_bonds(1);
                let _ = ui
                    .toasts
                    .info(format!("Expanded selection to {n} atom(s)."));
                ui.bump_scene();
            }))
            .into(),
        menu_item("Invert Selection")
            .action(clone!([state, ui], move || {
                let n = state.borrow_mut().invert_active_selection();
                let _ = ui.toasts.info(format!("Inverted selection ({n} atoms)."));
                ui.bump_scene();
            }))
            .into(),
        menu_item("Frame Selected Atoms")
            .disabled(!has_selection)
            .action(clone!([state, ui], move || {
                if state.borrow_mut().frame_active_selection() {
                    ui.bump_scene();
                }
            }))
            .into(),
        menu_separator(),
        menu_item("3D Authoring Tools")
            .submenu(vec![
                menu_item("Orbit / Pick")
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::Off)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::Off,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("Freehand Atom & Bond Draw")
                    .shortcut_opt(sc(keybindings::TOOL_DRAW))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::Draw)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::Draw,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("3D Box / Shape Crystal Fill")
                    .shortcut_opt(sc(keybindings::TOOL_SHAPE_FILL))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::ShapeFill)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::ShapeFill,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("2D Box / Marquee Select")
                    .shortcut_opt(sc(keybindings::TOOL_BOX_SELECT))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::BoxSelect)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::BoxSelect,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("Sculpt Atoms (Live FIRE)")
                    .shortcut_opt(sc(keybindings::TOOL_SCULPT))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::Sculpt)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::Sculpt,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("Move Part Gizmo")
                    .shortcut_opt(sc(keybindings::TOOL_MOVE))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::Translate)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::Translate,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
                menu_item("Rotate Part Gizmo")
                    .shortcut_opt(sc(keybindings::TOOL_ROTATE))
                    .checked(gizmo_mode == crate::renderer::TransformGizmoMode::Rotate)
                    .action(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        state.borrow_mut().activate_transform_gizmo_mode(
                            crate::renderer::TransformGizmoMode::Rotate,
                        );
                        ui.bump_scene();
                    }))
                    .into(),
            ])
            .into(),
        menu_item("Surface Chemistry, Weld & Scale")
            .action(clone!([state, ui], move || {
                if ui.workspace_profile.get_untracked().is_simple() {
                    ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                }
                ui.set_workbench_mode(WorkbenchMode::Design, &state);
                ui.sec_chemistry_open.set(true);
                ui.sync_chemistry_preview(&state);
                ui.bump_scene();
            }))
            .into(),
        menu_separator(),
        menu_item("Command Palette…")
            .shortcut_opt(sc(keybindings::VIEW_COMMAND_PALETTE))
            .action(clone!([ui], move || {
                ui.open_command_palette();
            }))
            .into(),
        menu_item("Clear Selection")
            .disabled(!has_selection && !caliper_on)
            .action(clone!([state, ui], move || {
                {
                    let mut st = state.borrow_mut();
                    st.clear_caliper();
                    st.deselect_part();
                }
                ui.caliper_mode.set(false);
                ui.bump_scene();
            }))
            .into(),
    ];
    let edit_menu = menu_bar_item("Edit", edit_entries);

    // View menu
    let style_entries: Vec<MenuEntry> = RenderStyle::ALL
        .iter()
        .enumerate()
        .map(|(idx, &cand)| {
            menu_item(cand.display_name())
                .checked(style == cand)
                .action(clone!([state, ui], move || {
                    ui.style_select.selected_signal().set(Some(idx));
                    ui.select_render_style(idx, &state);
                }))
                .into()
        })
        .collect();

    let lens_entries: Vec<MenuEntry> = ViewportLens::ALL
        .iter()
        .enumerate()
        .map(|(idx, &cand)| {
            menu_item(cand.display_name())
                .checked(lens == cand)
                .action(clone!([state, ui], move || {
                    ui.lens_select.selected_signal().set(Some(idx));
                    ui.select_lens(idx, &state);
                }))
                .into()
        })
        .collect();

    let element_palette_entries: Vec<MenuEntry> = eutactic_core::ElementPalette::ALL
        .iter()
        .copied()
        .map(|cand| {
            menu_item(cand.display_name())
                .checked(element_palette == cand)
                .action(clone!([state, ui], move || {
                    ui.set_element_palette(cand, &state);
                }))
                .into()
        })
        .collect();

    let mut bookmark_entries: Vec<MenuEntry> = vec![
        menu_item("Save Current Camera View")
            .action(clone!([state, ui], move || {
                let mut st = state.borrow_mut();
                let next_n = st.camera_bookmarks.len() + 1;
                let name = format!("View {next_n}");
                st.add_camera_bookmark(name.clone());
                drop(st);
                let _ = ui
                    .toasts
                    .success(format!("Saved camera bookmark '{name}'."));
                ui.bump_scene();
            }))
            .into(),
    ];
    if !bookmark_names.is_empty() {
        bookmark_entries.push(menu_separator());
        for (idx, bm_name) in bookmark_names.into_iter().enumerate() {
            bookmark_entries.push(
                menu_item(bm_name)
                    .action(clone!([state, ui], move || {
                        if state.borrow_mut().jump_to_camera_bookmark(idx) {
                            ui.bump_scene();
                        }
                    }))
                    .into(),
            );
        }
    }

    let mut ui_size_entries: Vec<MenuEntry> = SizePreset::ALL
        .iter()
        .copied()
        .map(|cand| {
            menu_item(format!("{} ({}%)", cand.display_name(), cand.percent()))
                .checked(ui_size == cand)
                .action(clone!([state, ui], move || {
                    ui.set_ui_size(cand, &state);
                }))
                .into()
        })
        .collect();
    ui_size_entries.push(menu_separator());
    ui_size_entries.push(
        menu_item("Increase UI Size")
            .shortcut_opt(sc(keybindings::VIEW_UI_SCALE_UP))
            .disabled(ui_size == SizePreset::ExtraLarge)
            .action(clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                ui.increase_ui_size(&state);
            }))
            .into(),
    );
    ui_size_entries.push(
        menu_item("Decrease UI Size")
            .shortcut_opt(sc(keybindings::VIEW_UI_SCALE_DOWN))
            .disabled(ui_size == SizePreset::Compact)
            .action(clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                ui.decrease_ui_size(&state);
            }))
            .into(),
    );
    ui_size_entries.push(
        menu_item("Reset UI Size")
            .shortcut_opt(sc(keybindings::VIEW_UI_SCALE_RESET))
            .disabled(ui_size == SizePreset::Compact)
            .action(clone!([state, ui], move || {
                if ui.any_modal_open() {
                    return;
                }
                ui.reset_ui_size(&state);
            }))
            .into(),
    );

    let view_menu = menu_bar_item(
        "View",
        vec![
            menu_item("Simple (Beginner) Mode")
                .checked(is_simple)
                .action(clone!([state, ui], move || {
                    let next = if ui.workspace_profile.get_untracked().is_simple() {
                        WorkspaceProfile::Full
                    } else {
                        WorkspaceProfile::Simple
                    };
                    ui.set_workspace_profile(next, &state);
                }))
                .into(),
            menu_item("Radial Tool Wheel")
                .action(clone!([ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.toggle_radial_wheel(None);
                }))
                .into(),
            menu_item("Dark Appearance")
                .checked(is_dark)
                .action(clone!([state, ui], move || {
                    ui.toggle_theme(&state);
                }))
                .into(),
            menu_item("UI Size").submenu(ui_size_entries).into(),
            menu_item("Camera Views").submenu(bookmark_entries).into(),
            menu_item("Units")
                .submenu(vec![
                    menu_item("Nanometers (nm)")
                        .checked(unit == LengthUnit::Nanometers)
                        .action(clone!([state, ui], move || {
                            ui.set_length_unit(LengthUnit::Nanometers, &state);
                        }))
                        .into(),
                    menu_item("Ångströms (Å)")
                        .checked(unit == LengthUnit::Angstroms)
                        .action(clone!([state, ui], move || {
                            ui.set_length_unit(LengthUnit::Angstroms, &state);
                        }))
                        .into(),
                ])
                .into(),
            menu_separator(),
            menu_item("Render Style").submenu(style_entries).into(),
            menu_item("Color Lens").submenu(lens_entries).into(),
            menu_item("Element Palette")
                .submenu(element_palette_entries)
                .into(),
            menu_item("Studio Shadows (PCF)")
                .checked(studio_shadows)
                .action(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.studio_shadows = !st.view.studio_shadows;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Live Path-Traced Viewport (WGSL GI)")
                .checked(live_pathtrace)
                .action(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.view.live_pathtrace = !st.view.live_pathtrace;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Neural Path-Trace Denoiser")
                .checked(pathtrace_denoiser)
                .action(clone!([state, ui], move || {
                    let next = !pathtrace_denoiser;
                    {
                        let mut st = state.borrow_mut();
                        st.view.pathtrace_denoiser = if next && cfg!(feature = "bundled-denoiser") {
                            crate::pathtracer_denoiser::DenoiserMode::Neural
                        } else {
                            crate::pathtracer_denoiser::DenoiserMode::Off
                        };
                        st.preferences.pathtrace_denoiser = next;
                        st.save_preferences_if_enabled();
                        st.gpu_dirty = true;
                    }
                    ui.studio_denoise_toggle.set(next);
                    ui.prefs_denoise_toggle.set(next);
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Cavity Shading (AO)")
                .submenu(
                    crate::cavity_ao::CavityAoMode::ALL
                        .into_iter()
                        .map(|mode| {
                            menu_item(mode.display_name())
                                .checked(cavity_ao_mode == mode)
                                .action(clone!([state, ui], move || {
                                    let eff = mode.effective(cfg!(feature = "bundled-cavity-ao"));
                                    {
                                        let mut st = state.borrow_mut();
                                        st.view.cavity_ao = eff;
                                        st.preferences.cavity_ao_mode = eff;
                                        st.save_preferences_if_enabled();
                                        st.gpu_dirty = true;
                                    }
                                    ui.prefs_cavity_ao_select
                                        .selected_signal()
                                        .set(Some(eff.index()));
                                    ui.bump_scene();
                                }))
                                .into()
                        })
                        .collect(),
                )
                .into(),
            menu_item("Polar Surface Charges")
                .submenu(
                    eutactic_phys::PartialChargeMode::ALL
                        .into_iter()
                        .map(|mode| {
                            menu_item(mode.display_name())
                                .checked(polar_charge_mode == mode)
                                .action(clone!([state, ui], move || {
                                    let eff = mode.effective(
                                        eutactic_phys::PolarChargeModel::bundled_v1().is_some(),
                                    );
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
                                .into()
                        })
                        .collect(),
                )
                .into(),
            menu_item("Chemical Yield & Risk (DFM/CAM)")
                .submenu(
                    [
                        eutactic_core::ChemicalYieldMode::Neural,
                        eutactic_core::ChemicalYieldMode::Off,
                    ]
                    .into_iter()
                    .map(|mode| {
                        menu_item(mode.display_name())
                            .checked(chemical_yield_mode == mode)
                            .action(clone!([state, ui], move || {
                                state.borrow_mut().set_chemical_yield_mode(mode);
                                ui.prefs_yield_mode_select
                                    .selected_signal()
                                    .set(Some(mode.index()));
                                ui.bump_scene();
                            }))
                            .into()
                    })
                    .collect(),
                )
                .into(),
            menu_item("Physics Overlays")
                .submenu(vec![
                    menu_item("Bearing Clearance Glow")
                        .checked(overlay_clearance)
                        .action(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            st.view.overlay_bearing_clearance = !st.view.overlay_bearing_clearance;
                            st.gpu_dirty = true;
                            drop(st);
                            ui.bump_scene();
                        }))
                        .into(),
                    menu_item("Joint Drive Indicators")
                        .checked(overlay_drives)
                        .action(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            st.view.overlay_joint_drives = !st.view.overlay_joint_drives;
                            st.gpu_dirty = true;
                            drop(st);
                            ui.bump_scene();
                        }))
                        .into(),
                    menu_item("Reactive Event Markers")
                        .checked(overlay_reactive)
                        .action(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            st.view.overlay_reactive_events = !st.view.overlay_reactive_events;
                            st.gpu_dirty = true;
                            drop(st);
                            ui.bump_scene();
                        }))
                        .into(),
                ])
                .into(),
            menu_separator(),
            menu_item("Show Mate Axis Gizmo")
                .shortcut_opt(sc(keybindings::VIEW_MATE_GIZMO))
                .checked(mate_gizmo_pinned)
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.toggle_mate_gizmo_with_toast(&state);
                }))
                .into(),
            menu_item("Show Cutaway Frame")
                .checked(show_cut_frame)
                .action(clone!([state, ui], move || {
                    let next = !state.borrow().view.show_cutaway_frame;
                    ui.show_cutaway_frame_toggle.set(next);
                    state.borrow_mut().set_cutaway_frame(next);
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Hide Surface Hydrogens")
                .checked(hide_h)
                .action(clone!([state, ui], move || {
                    let next = !state.borrow().view.hide_hydrogens;
                    ui.hide_h_toggle.set(next);
                    {
                        let mut st = state.borrow_mut();
                        st.view.hide_hydrogens = next;
                        st.preferences.hide_hydrogens = next;
                        st.gpu_dirty = true;
                        st.save_preferences_if_enabled();
                    }
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Slice Housing Only")
                .checked(cut_housing)
                .action(clone!([state, ui], move || {
                    let next = !state.borrow().view.cut_housing_only;
                    ui.cut_housing_toggle.set(next);
                    {
                        let mut st = state.borrow_mut();
                        st.view.cut_housing_only = next;
                        st.preferences.cut_housing_only = next;
                        st.save_preferences_if_enabled();
                    }
                    ui.bump_scene();
                }))
                .into(),
            menu_item("3D Caliper Mode")
                .shortcut_opt(sc(keybindings::VIEW_CALIPER))
                .checked(caliper_on)
                .action(clone!([ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    let next = !ui.caliper_mode.get_untracked();
                    ui.caliper_mode.set(next);
                    ui.bump_scene();
                }))
                .into(),
            menu_separator(),
            menu_item("Fit Camera to Assembly")
                .shortcut_opt(sc(keybindings::VIEW_FIT_CAMERA))
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.fit_camera(&state);
                }))
                .into(),
            menu_item("Analysis Drawer")
                .shortcut_opt(sc(keybindings::VIEW_DRAWER))
                .checked(drawer_open)
                .action(clone!([ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.drawer_open.set(!ui.drawer_open.get_untracked());
                }))
                .into(),
        ],
    );

    // Physics menu
    let physics_menu = menu_bar_item(
        "Physics",
        vec![
            menu_item("Relax Geometry (FIRE)")
                .shortcut_opt(sc(keybindings::PHYSICS_RELAX))
                .disabled(is_busy)
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_relax();
                        drop(st);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_item("Run 300 K Thermal MD")
                .shortcut_opt(sc(keybindings::PHYSICS_THERMAL_MD))
                .disabled(is_busy)
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_thermal_md();
                        drop(st);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_item("Run Driven Full-Atom MD")
                .disabled(is_busy || !has_mate)
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_driven_md();
                        drop(st);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_separator(),
            menu_item("Measure 6×6 Stiffness")
                .disabled(is_busy)
                .action(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_stiffness_probe();
                        drop(st);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_item("Run Atomic DFM")
                .disabled(is_busy)
                .action(clone!([state, ui], move || {
                    if ui.workspace_profile.get_untracked().is_simple() {
                        ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                    }
                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_dfm();
                        drop(st);
                        ui.drawer_tab.set(3);
                        ui.drawer_open.set(true);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_item("Sweep Kinematic PMF")
                .disabled(is_busy || !has_mate)
                .action(clone!([state, ui], move || {
                    if ui.workspace_profile.get_untracked().is_simple() {
                        ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                    }
                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                    let mut st = state.borrow_mut();
                    if !st.worker.is_busy() {
                        st.request_pmf_sweep(19);
                        drop(st);
                        ui.drawer_tab.set(1);
                        ui.drawer_open.set(true);
                        ui.bump_scene();
                    }
                }))
                .into(),
            menu_item("Design Sweep & Optimizer…")
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    ui.open_design_sweep(&state);
                }))
                .into(),
            menu_item("Reactive Sub-Box Lab")
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    if ui.workspace_profile.get_untracked().is_simple() {
                        ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                    }
                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                    ui.drawer_tab.set(4);
                    ui.drawer_open.set(true);
                    ui.bump_scene();
                }))
                .into(),
            menu_item("Trajectory Player")
                .action(clone!([state, ui], move || {
                    if ui.any_modal_open() {
                        return;
                    }
                    if ui.workspace_profile.get_untracked().is_simple() {
                        ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                    }
                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                    ui.drawer_tab.set(2);
                    ui.drawer_open.set(true);
                    ui.bump_scene();
                }))
                .into(),
            menu_separator(),
            menu_item("Build / Place (Mechanosynthesis)")
                .action(clone!([state, ui], move || {
                    ui.set_workbench_mode(WorkbenchMode::Place, &state);
                }))
                .into(),
            menu_item("Machine Co-Simulator (60 fps)")
                .action(clone!([state, ui], move || {
                    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                }))
                .into(),
            menu_item("Additive Nanofactory (CAM)")
                .action(clone!([state, ui], move || {
                    ui.set_workbench_mode(WorkbenchMode::Factory, &state);
                }))
                .into(),
        ],
    );

    // Help menu (automatically paired with NSApp.helpMenu + macOS Window menu)
    let help_menu = menu_bar_item(
        "Help",
        vec![
            menu_item("Guided Nanomachine Build Playbook")
                .action(clone!([ui], move || {
                    ui.playbook_open.set(!ui.playbook_open.get_untracked());
                }))
                .into(),
            menu_item("Keyboard Shortcuts…")
                .shortcut_opt(sc(keybindings::APP_KEYBOARD_SHORTCUTS))
                .action(clone!([state, ui], move || {
                    ui.toggle_shortcuts_dialog(&state);
                }))
                .into(),
        ],
    );

    vec![file_menu, edit_menu, view_menu, physics_menu, help_menu]
}

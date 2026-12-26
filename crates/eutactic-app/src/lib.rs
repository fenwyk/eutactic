//! Interactive 3D atomic CAD workbench for `eutactic`, built on `lumina-ui` + `wgpu 31`.

pub mod camera;
pub mod dfm_panel;
pub mod drc_panel;
pub mod export_dialog;
pub mod icons;
pub mod inspector;
pub mod platform_io;
pub mod pmf_panel;
pub mod reactive_panel;
pub mod recipe_inspector;
pub mod renderer;
pub mod state;
pub mod theme;
pub mod traj_panel;
pub mod worker;
pub mod workspace;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use lumina::{ColorScheme, ForeignTextureId, Key, PreferenceOverrides, Shortcut, Signal, clone};
use web_time::Instant;

use crate::renderer::AtomicRenderer;
use crate::state::{WorkbenchState, WorkbenchUi};
use crate::theme::LatticeTheme;
use crate::workspace::{build_3d_viewport, build_workbench_shell};

/// Launches the `eutactic` interactive 3D atomic CAD workbench.
pub fn run() {
    let state = Rc::new(RefCell::new(WorkbenchState::new_default()));
    let ui = WorkbenchUi::new();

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
    if let Some(startup_input) = parse_startup_input_arg() {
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
        match state
            .borrow_mut()
            .load_recipe_from_path(startup_recipe, true)
        {
            Ok(rec) => {
                ui.preset_select.selected_signal().set(None);
                ui.sync_recipe_param_inputs(&rec);
            }
            Err(err) => {
                state.borrow_mut().recipe_error = Some(err);
            }
        }
    }

    let foreign_id: Signal<Option<ForeignTextureId>> = Signal::new(None);

    // Unified Lattice visual identity (Light, Dark, and WCAG AAA High Contrast).
    LatticeTheme::install_context();
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(ColorScheme::Dark),
        ..Default::default()
    });

    let app_result = lumina_ui::app("eutactic — Atomic CAD & Nanomechanics Workbench")
        .size(1360, 840)
        .min_size(960, 600)
        .continuous_redraw()
        .shortcut(
            Shortcut::key_only(Key::R),
            "Fit Camera to Assembly",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let mut st = state.borrow_mut();
                if let Some(bb) = st.assembly.posed_bounds()
                    && let Some(r) = st.renderer.as_mut()
                {
                    r.camera.fit_bounds(bb);
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::D),
            "Toggle Analysis Drawer",
            clone!([ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                ui.drawer_open.set(!ui.drawer_open.get_untracked());
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::F),
            "Relax Geometry with FIRE",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let mut st = state.borrow_mut();
                if !st.worker.is_busy() {
                    st.request_relax();
                    drop(st);
                    ui.bump_scene();
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::M),
            "Run 300 K Thermal Dynamics (MD)",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let mut st = state.borrow_mut();
                if !st.worker.is_busy() {
                    st.request_thermal_md();
                    drop(st);
                    ui.bump_scene();
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::C),
            "Toggle 3D Caliper Mode",
            clone!([ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let next = !ui.caliper_mode.get_untracked();
                ui.caliper_mode.set(next);
                ui.bump_scene();
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Z),
            "Undo Last Direct Atomic Edit",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let undone = state.borrow_mut().undo_direct_edit();
                if undone {
                    let _ = ui.toasts.info("Reverted last atomic edit.");
                    ui.bump_scene();
                }
            }),
        )
        .shortcut(
            Shortcut::key_only(Key::Y),
            "Redo Last Direct Atomic Edit",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    return;
                }
                let redone = state.borrow_mut().redo_direct_edit();
                if redone {
                    let _ = ui.toasts.info("Re-applied atomic edit.");
                    ui.bump_scene();
                }
            }),
        )
        .global_shortcut(
            Shortcut::key_only(Key::Escape),
            "Dismiss Modal / Clear Selection",
            clone!([state, ui], move || {
                if ui.export_open.get_untracked() {
                    ui.cancel_export_dialog(&state);
                    return;
                }
                let had_sel = {
                    let mut st = state.borrow_mut();
                    let any = !st.caliper_atoms.is_empty() || st.view.selected_atom.is_some();
                    if any {
                        st.clear_caliper();
                    }
                    any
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
                    let renderer = AtomicRenderer::new(device, queue, 800, 640);
                    let view = renderer.color_view();
                    st.renderer = Some(renderer);
                    st.gpu_solver = Some(Arc::new(gpu_solver));
                    st.gpu_dirty = true;
                    st.pending_refit = true;
                    view
                };
                if let Ok(id) = ctx.register_foreign_texture(Arc::new(view)) {
                    id_sig.set(Some(id));
                    let st_render = Rc::clone(&st_slot);
                    let ui_render = ui_clone.clone();
                    ctx.on_pre_render(move |_device, _queue| {
                        let (cmd, scene_changed, sync_hud, toast_msg, open_traj) = {
                            let mut st = st_render.borrow_mut();
                            let (cmd, changed) = st.tick_and_render();
                            let toast_msg = st.pending_toast.take();
                            let open_traj = std::mem::take(&mut st.pending_open_traj_tab);
                            let now = Instant::now();
                            let sync = if (now - st.last_hud_sync).as_millis() >= 200 {
                                st.last_hud_sync = now;
                                true
                            } else {
                                false
                            };
                            (cmd, changed, sync, toast_msg, open_traj)
                        };
                        if let Some((is_err, msg)) = toast_msg {
                            if is_err {
                                let _ = ui_render.toasts.error(msg);
                            } else {
                                let _ = ui_render.toasts.success(msg);
                            }
                        }
                        if open_traj {
                            ui_render.drawer_open.set(true);
                            ui_render.drawer_tab.set(2);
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
                        } else if sync_hud {
                            ui_render.bump_hud();
                        }
                        cmd
                    });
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
fn parse_startup_delta_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w.first().map(String::as_str) == Some("--delta-potential"))
        .and_then(|w| w.get(1).cloned())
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
        if a == "--delta-potential" || a == "--recipe" || a == "--input" {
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
        if a == "--delta-potential" || a == "--recipe" || a == "--input" {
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

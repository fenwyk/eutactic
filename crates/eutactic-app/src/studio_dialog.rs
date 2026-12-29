//! Studio Still (`F9`) & Deterministic Turntable / Simulation Capture modal (`dialog_shell`).

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{hstack, label, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, dialog_shell, number_input, select_with_state, toggle,
    with_control_size,
};

use crate::clock_overlay::stamp_simulation_clock_rgba;
use crate::icons;
use crate::pathtracer::StudioCaptureMode;
use crate::platform_io;
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{encode_rgba8_apng, encode_rgba8_png};
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};

const CAPTURE_MODE_OPTIONS: &[&str] = &[
    StudioCaptureMode::PathTraced.display_name(),
    StudioCaptureMode::StudioShadows.display_name(),
    StudioCaptureMode::Interactive.display_name(),
];

const RESOLUTION_OPTIONS: &[&str] = &[
    "Viewport (1×)",
    "HD (1280×720)",
    "Full HD (1920×1080)",
    "2× Supersampled (2560×1600)",
];

fn resolve_capture_dimensions(res_idx: usize, vp_w: u32, vp_h: u32) -> (u32, u32) {
    match res_idx {
        1 => (1280, 720),
        2 => (1920, 1080),
        3 => (2560, 1600),
        _ => (vp_w.clamp(320, 3840), vp_h.clamp(240, 2160)),
    }
}

/// Builds the Studio Still & Turntable Capture modal overlay when `ui.studio_open` is `true`.
pub fn build_studio_capture_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.studio_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.studio_open)
        .key("studio-capture-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([ui], move || {
            ui.studio_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_studio_capture_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for Studio Still & Turntable Capture (exposed for headless tests).
pub fn build_studio_capture_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (asm_name, atom_count, can_capture_sim, sim_kind_label) = {
        let st = state.borrow();
        let (has_anim, kind) = if st.trajectory.as_ref().is_some_and(|t| t.frames.len() > 1) {
            (true, "Active Trajectory")
        } else if st.active_mode == WorkbenchMode::Simulate || st.machine_sim.is_some() {
            (true, "Live Machine Simulation")
        } else if st.factory_plan.is_some() {
            (true, "Additive Factory Build")
        } else {
            (false, "No active simulation or trajectory")
        };
        (
            st.assembly.name.clone(),
            st.assembly.atoms.len(),
            has_anim,
            kind,
        )
    };

    let body = with_control_size(ControlSize::Small, || {
        let mut rows: Vec<View> = Vec::new();
        rows.push(
            label(format!(
                "Capture publication-ready stills, 360° turntables, or live simulation animations of {} ({} atoms) directly on GPU.",
                asm_name,
                format_count(atom_count),
            ))
            .body()
            .secondary()
            .build(),
        );

        rows.push(
            vstack([
                Tooltip::new(
                    "Path-Traced Studio uses progressive multi-bounce WGSL ray tracing with soft area shadows and a bench contact shadow; Studio uses real-time 2048² PCF shadows; Interactive uses fast analytical impostors.",
                )
                .trigger(label("Render engine").caption().secondary().build())
                .build(),
                select_with_state(CAPTURE_MODE_OPTIONS, &ui.studio_mode_select)
                    .build()
                    .key("studio-mode-select")
                    .fill_width(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );

        rows.push(
            vstack([
                Tooltip::new(
                    "Output resolution for Path-Traced stills and turntables (Studio/Interactive modes capture at the active viewport resolution).",
                )
                .trigger(label("Output resolution").caption().secondary().build())
                .build(),
                select_with_state(RESOLUTION_OPTIONS, &ui.studio_res_select)
                    .build()
                    .key("studio-res-select")
                    .fill_width(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                Tooltip::new(
                    "Monte Carlo samples per pixel for Path-Traced Studio renders (32 spp is clean and fast; 64–128 spp is publication-grade).",
                )
                .trigger(
                    label("Path-trace samples per pixel (spp)")
                        .caption()
                        .secondary()
                        .build(),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.studio_spp_input)
                    .key("studio-spp-input")
                    .range(8.0, 128.0)
                    .step(8.0)
                    .precision(0)
                    .build()
                    .with_style(|s| s.width(96.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                Tooltip::new(
                    "Number of deterministic frames captured across a full 360° turntable orbit or simulation clip.",
                )
                .trigger(
                    label("Turntable / clip frame count")
                        .caption()
                        .secondary()
                        .build(),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.studio_frames_input)
                    .key("studio-frames-input")
                    .range(12.0, 120.0)
                    .step(6.0)
                    .precision(0)
                    .build()
                    .with_style(|s| s.width(96.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                Tooltip::new("Playback frame rate encoded into the lossless Animated PNG (.apng).")
                    .trigger(
                        label("Animation playback rate (fps)")
                            .caption()
                            .secondary()
                            .build(),
                    )
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.studio_fps_input)
                    .key("studio-fps-input")
                    .range(10.0, 30.0)
                    .step(2.0)
                    .precision(0)
                    .build()
                    .with_style(|s| s.width(96.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                Tooltip::new(
                    "Stamp a crisp bottom-left simulation timestamp (fs / ps / ns) onto every captured simulation PNG frame and Animated PNG (.apng) clip.",
                )
                .trigger(
                    label("Simulation clock overlay (fs / ps)")
                        .caption()
                        .secondary()
                        .build(),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&ui.studio_burn_clock, "")
                    .build()
                    .key("studio-burn-clock-switch"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                Tooltip::new(
                    "Capture a deterministic 360° camera orbit as numbered PNGs + lossless Animated PNG (.apng).",
                )
                .trigger(
                    button("Capture 360° Turntable…")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::ROTATE_CW)
                        .on_click(clone!([state, ui], move || {
                            trigger_turntable_capture(&state, &ui);
                        }))
                        .build()
                        .key("studio-turntable-btn")
                        .with_style(|s| s.flex_grow(1.0)),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0)),
                Tooltip::new(format!(
                    "Capture deterministic frames from {sim_kind_label} as numbered PNGs + lossless Animated PNG (.apng)."
                ))
                .trigger(
                    button("Capture Simulation…")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FILM)
                        .disabled(!can_capture_sim)
                        .on_click(clone!([state, ui], move || {
                            trigger_simulation_capture(&state, &ui);
                        }))
                        .build()
                        .key("studio-sim-capture-btn")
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

        vstack(rows).gap(Space::Sm).build().fill_width()
    });

    dialog_shell("Studio Still & Turntable Capture", body)
        .subtitle(
            "Progressive WGSL path-traced stills (F9), real-time Studio shadows & lossless APNG animations",
        )
        .size(560.0, 476.0)
        .body_padding(Space::Md)
        .cancel_label("Close")
        .confirm_label("Render Still (.png)…")
        .on_cancel(clone!([ui], move || {
            ui.studio_open.set(false);
        }))
        .on_confirm(clone!([state, ui], move || {
            trigger_still_capture(&state, &ui);
        }))
        .build()
}

fn active_sim_clock_fs(st: &WorkbenchState) -> Option<f64> {
    if st.trajectory.as_ref().is_some_and(|t| t.frames.len() > 1) {
        st.trajectory
            .as_ref()
            .and_then(|t| t.frames.get(st.traj_frame))
            .map(|fr| (fr.step as f64) * 0.5)
    } else if st.active_mode == WorkbenchMode::Simulate {
        st.machine_telemetry
            .as_ref()
            .map(|tel| tel.time_ps * 1_000.0)
    } else {
        None
    }
}

/// Captures a single studio still (`.png`) using the modal's active engine & resolution settings.
pub fn trigger_still_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let mode = StudioCaptureMode::from_index(
        ui.studio_mode_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0),
    );
    let res_idx = ui
        .studio_res_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(1);
    let spp = (ui.studio_spp_input.signal().get_untracked().round() as u32).clamp(8, 128);
    let burn_clock = ui.studio_burn_clock.get_untracked();

    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = {
            let mut st = state.borrow_mut();
            let slug = st.active_export_slug();
            let mut view_settings = st.view;
            if mode == StudioCaptureMode::StudioShadows {
                view_settings.studio_shadows = true;
            } else if mode == StudioCaptureMode::Interactive {
                view_settings.studio_shadows = false;
            }
            let still_clock_fs = if burn_clock {
                active_sim_clock_fs(&st)
            } else {
                None
            };
            let Some(renderer) = st.renderer.as_mut() else {
                let _ = ui.toasts.error("3D GPU viewport is not initialized yet.");
                return;
            };
            let (vp_w, vp_h) = renderer.dimensions();
            let (w, h) = resolve_capture_dimensions(res_idx, vp_w, vp_h);
            let t0 = web_time::Instant::now();
            let rgba_res = match mode {
                StudioCaptureMode::PathTraced => {
                    let scene = renderer.build_pathtrace_scene(view_settings);
                    let cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                        view_settings,
                        w,
                        h,
                        spp,
                    );
                    let (dev, q) = renderer.device_queue();
                    crate::pathtracer::StudioPathTracer::new(dev, q).render_still_rgba(
                        &scene,
                        renderer.camera,
                        cfg,
                    )
                }
                StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => {
                    renderer.capture_view_rgba(view_settings, None)
                }
            };
            rgba_res.and_then(|(fw, fh, mut rgba)| {
                if let Some(t_fs) = still_clock_fs {
                    stamp_simulation_clock_rgba(&mut rgba, fw, fh, t_fs, view_settings.is_dark);
                }
                encode_rgba8_png(fw, fh, &rgba)
                    .map(|bytes| (slug, fw, fh, t0.elapsed().as_secs_f64() * 1_000.0, bytes))
            })
        };

        match res {
            Ok((slug, w, h, ms, png_bytes)) => {
                let suffix = match mode {
                    StudioCaptureMode::PathTraced => "pathtraced",
                    StudioCaptureMode::StudioShadows => "studio",
                    StudioCaptureMode::Interactive => "viewport",
                };
                let fname = format!("{slug}_{suffix}.png");
                match platform_io::save_png_file(&fname, &png_bytes) {
                    Ok(Some(dest)) => {
                        ui.studio_open.set(false);
                        let _ = ui.toasts.success(format!(
                            "Saved {w}×{h} {} still ({ms:.0} ms) to {dest}.",
                            mode.display_name()
                        ));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let (dev_q_scene_cam_cfg, slug, still_clock_fs, is_dark) = {
            let st = state.borrow();
            let slug = st.active_export_slug();
            let still_clock_fs = if burn_clock {
                active_sim_clock_fs(&st)
            } else {
                None
            };
            let Some(renderer) = st.renderer.as_ref() else {
                let _ = ui
                    .toasts
                    .error("3D WebGPU viewport is not initialized yet.");
                return;
            };
            let (vp_w, vp_h) = renderer.dimensions();
            let (w, h) = resolve_capture_dimensions(res_idx, vp_w, vp_h);
            let scene = renderer.build_pathtrace_scene(st.view);
            let cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                st.view,
                w,
                h,
                if mode == StudioCaptureMode::PathTraced {
                    spp
                } else {
                    16
                },
            );
            let (dev, q) = renderer.device_queue();
            (
                (dev, q, scene, renderer.camera, cfg),
                slug,
                still_clock_fs,
                st.view.is_dark,
            )
        };
        let ui_clone = ui.clone();
        ui.studio_open.set(false);
        let _ = ui
            .toasts
            .info("Rendering Studio still on WebGPU… download will start automatically.");
        wasm_bindgen_futures::spawn_local(async move {
            let (dev, q, scene, cam, cfg) = dev_q_scene_cam_cfg;
            let pt = crate::pathtracer::StudioPathTracer::new(dev, q);
            match pt.render_still_rgba_async(&scene, cam, cfg).await {
                Ok((w, h, mut rgba)) => {
                    if let Some(t_fs) = still_clock_fs {
                        stamp_simulation_clock_rgba(&mut rgba, w, h, t_fs, is_dark);
                    }
                    match crate::renderer::encode_rgba8_png(w, h, &rgba) {
                        Ok(png) => {
                            let fname = format!("{slug}_studio.png");
                            match platform_io::save_png_file(&fname, &png) {
                                Ok(_) => {
                                    let _ = ui_clone.toasts.success(format!(
                                        "Downloaded {w}×{h} Studio still ({fname})."
                                    ));
                                }
                                Err(err) => {
                                    let _ = ui_clone.toasts.error(err);
                                }
                            }
                        }
                        Err(err) => {
                            let _ = ui_clone.toasts.error(err);
                        }
                    }
                }
                Err(err) => {
                    let _ = ui_clone.toasts.error(err);
                }
            }
        });
    }
}

/// Captures a deterministic 360° camera turntable (`N` PNG frames + lossless Animated PNG `.apng`).
pub fn trigger_turntable_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let mode = StudioCaptureMode::from_index(
        ui.studio_mode_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0),
    );
    let res_idx = ui
        .studio_res_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(1);
    let spp = (ui.studio_spp_input.signal().get_untracked().round() as u32).clamp(8, 128);
    let frames = (ui.studio_frames_input.signal().get_untracked().round() as u32).clamp(12, 120);
    let fps = (ui.studio_fps_input.signal().get_untracked().round() as u16).clamp(10, 30);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(out_dir) = platform_io::pick_capture_folder("Choose Turntable Output Folder")
        else {
            return;
        };
        let res = {
            let mut st = state.borrow_mut();
            let slug = st.active_export_slug();
            let mut view_settings = st.view;
            if mode == StudioCaptureMode::StudioShadows {
                view_settings.studio_shadows = true;
            } else if mode == StudioCaptureMode::Interactive {
                view_settings.studio_shadows = false;
            }
            let Some(renderer) = st.renderer.as_mut() else {
                let _ = ui.toasts.error("3D GPU viewport is not initialized yet.");
                return;
            };
            let base_cam = renderer.camera;
            let (vp_w, vp_h) = renderer.dimensions();
            let (w, h) = match mode {
                StudioCaptureMode::PathTraced => {
                    let (rw, rh) = resolve_capture_dimensions(res_idx, vp_w, vp_h);
                    // Keep multi-frame path-traced turntables crisp yet fast (<= 1280×800).
                    (rw.min(1280), rh.min(800))
                }
                StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => (vp_w, vp_h),
            };
            let t0 = web_time::Instant::now();
            let mut rgba_frames: Vec<Vec<u8>> = Vec::with_capacity(frames as usize);
            let mut actual_w = w;
            let mut actual_h = h;

            if mode == StudioCaptureMode::PathTraced {
                let scene = renderer.build_pathtrace_scene(view_settings);
                let cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                    view_settings,
                    w,
                    h,
                    spp.min(32),
                );
                let (dev, q) = renderer.device_queue();
                let pt = crate::pathtracer::StudioPathTracer::new(dev, q);
                for f in 0..frames {
                    let mut cam = base_cam;
                    cam.yaw = base_cam.yaw + std::f32::consts::TAU * (f as f32) / (frames as f32);
                    let (fw, fh, rgba) = match pt.render_still_rgba(&scene, cam, cfg) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = ui.toasts.error(e);
                            return;
                        }
                    };
                    actual_w = fw;
                    actual_h = fh;
                    if let Ok(png) = encode_rgba8_png(fw, fh, &rgba) {
                        let _ = std::fs::write(out_dir.join(format!("frame_{f:04}.png")), png);
                    }
                    rgba_frames.push(rgba);
                }
            } else {
                for f in 0..frames {
                    let mut cam = base_cam;
                    cam.yaw = base_cam.yaw + std::f32::consts::TAU * (f as f32) / (frames as f32);
                    let (fw, fh, rgba) = match renderer.capture_view_rgba(view_settings, Some(cam))
                    {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = ui.toasts.error(e);
                            return;
                        }
                    };
                    actual_w = fw;
                    actual_h = fh;
                    if let Ok(png) = encode_rgba8_png(fw, fh, &rgba) {
                        let _ = std::fs::write(out_dir.join(format!("frame_{f:04}.png")), png);
                    }
                    rgba_frames.push(rgba);
                }
            }

            let apng = encode_rgba8_apng(actual_w, actual_h, &rgba_frames, fps);
            apng.map(|bytes| (slug, actual_w, actual_h, t0.elapsed().as_secs_f64(), bytes))
        };

        match res {
            Ok((slug, w, h, secs, apng_bytes)) => {
                let apng_path = out_dir.join(format!("{slug}_turntable.apng"));
                match std::fs::write(&apng_path, apng_bytes) {
                    Ok(()) => {
                        ui.studio_open.set(false);
                        let _ = ui.toasts.success(format!(
                            "Captured {frames}-frame {w}×{h} turntable ({secs:.1}s) → {}",
                            apng_path.display()
                        ));
                    }
                    Err(err) => {
                        let _ = ui
                            .toasts
                            .error(format!("Failed writing turntable APNG: {err}"));
                    }
                }
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let (dev_q_scene_cam_cfg, slug) = {
            let st = state.borrow();
            let slug = st.active_export_slug();
            let Some(renderer) = st.renderer.as_ref() else {
                let _ = ui
                    .toasts
                    .error("3D WebGPU viewport is not initialized yet.");
                return;
            };
            let (vp_w, vp_h) = renderer.dimensions();
            let (rw, rh) = resolve_capture_dimensions(res_idx, vp_w, vp_h);
            let scene = renderer.build_pathtrace_scene(st.view);
            let cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                st.view,
                rw.min(960),
                rh.min(640),
                if mode == StudioCaptureMode::PathTraced {
                    spp.min(16)
                } else {
                    8
                },
            );
            let (dev, q) = renderer.device_queue();
            ((dev, q, scene, renderer.camera, cfg), slug)
        };
        let ui_clone = ui.clone();
        ui.studio_open.set(false);
        let _ = ui.toasts.info(format!(
            "Rendering {frames}-frame 360° turntable on WebGPU…"
        ));
        wasm_bindgen_futures::spawn_local(async move {
            let (dev, q, scene, base_cam, cfg) = dev_q_scene_cam_cfg;
            let pt = crate::pathtracer::StudioPathTracer::new(dev, q);
            let mut rgba_frames = Vec::with_capacity(frames as usize);
            for f in 0..frames {
                let mut cam = base_cam;
                cam.yaw = base_cam.yaw + std::f32::consts::TAU * (f as f32) / (frames as f32);
                match pt.render_still_rgba_async(&scene, cam, cfg).await {
                    Ok((_w, _h, rgba)) => rgba_frames.push(rgba),
                    Err(err) => {
                        let _ = ui_clone.toasts.error(err);
                        return;
                    }
                }
            }
            match crate::renderer::encode_rgba8_apng(cfg.width, cfg.height, &rgba_frames, fps) {
                Ok(apng) => {
                    let fname = format!("{slug}_turntable.apng");
                    match platform_io::save_apng_file(&fname, &apng) {
                        Ok(_) => {
                            let _ = ui_clone
                                .toasts
                                .success(format!("Downloaded {frames}-frame turntable ({fname})."));
                        }
                        Err(err) => {
                            let _ = ui_clone.toasts.error(err);
                        }
                    }
                }
                Err(err) => {
                    let _ = ui_clone.toasts.error(err);
                }
            }
        });
    }
}

/// Captures deterministic frames from the active `Trajectory` or `Machine Sim` playback into
/// numbered PNGs + lossless Animated PNG (`.apng`).
pub fn trigger_simulation_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let mode = StudioCaptureMode::from_index(
        ui.studio_mode_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(1),
    );
    let frames = (ui.studio_frames_input.signal().get_untracked().round() as u32).clamp(12, 120);
    let fps = (ui.studio_fps_input.signal().get_untracked().round() as u16).clamp(10, 30);
    let burn_clock = ui.studio_burn_clock.get_untracked();

    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(out_dir) =
            platform_io::pick_capture_folder("Choose Simulation Capture Output Folder")
        else {
            return;
        };

        let mut st_guard = state.borrow_mut();
        let st = &mut *st_guard;
        let slug = st.active_export_slug();
        let mut view_settings = st.view;
        view_settings.studio_shadows = mode != StudioCaptureMode::Interactive;

        let traj_len = st.trajectory.as_ref().map_or(0, |t| t.frames.len());
        let has_machine = st.machine_sim.is_some() || st.active_mode == WorkbenchMode::Simulate;

        if traj_len <= 1 && !has_machine {
            let _ = ui.toasts.error(
                "Run Simulate or load/record a Trajectory first to capture a simulation animation.",
            );
            return;
        }
        if has_machine && st.machine_sim.is_none() {
            st.init_machine_sim();
        }

        let t0 = web_time::Instant::now();
        let mut rgba_frames: Vec<Vec<u8>> = Vec::with_capacity(frames as usize);
        let mut actual_w = 0u32;
        let mut actual_h = 0u32;

        for f in 0..frames {
            if traj_len > 1 {
                let idx =
                    ((f as usize) * (traj_len - 1)) / ((frames as usize).saturating_sub(1).max(1));
                st.apply_trajectory_frame(idx);
                let _ = st.tick_and_render();
            } else if let Some(ref mut sim) = st.machine_sim {
                let sub = st.machine_substeps_per_frame.max(10);
                let _ = sim.step_n(sub);
                st.machine_part_transforms = sim.compute_part_transforms_f32();
                st.machine_fluid_sites = sim.fluid_site_spheres();
                st.machine_telemetry = Some(sim.telemetry());
                if let Some(renderer) = st.renderer.as_mut() {
                    renderer.update_part_transforms(&st.machine_part_transforms);
                    renderer.patch_fluid_sites(&st.machine_fluid_sites, view_settings);
                }
            }
            let Some(renderer) = st.renderer.as_mut() else {
                let _ = ui.toasts.error("3D GPU viewport is not initialized.");
                return;
            };
            let (fw, fh, mut rgba) = match renderer.capture_view_rgba(view_settings, None) {
                Ok(v) => v,
                Err(e) => {
                    let _ = ui.toasts.error(e);
                    return;
                }
            };
            if burn_clock {
                let time_fs = if traj_len > 1 {
                    let idx = ((f as usize) * (traj_len - 1))
                        / ((frames as usize).saturating_sub(1).max(1));
                    st.trajectory
                        .as_ref()
                        .and_then(|t| t.frames.get(idx))
                        .map_or(0.0, |fr| (fr.step as f64) * 0.5)
                } else {
                    st.machine_telemetry
                        .as_ref()
                        .map_or(0.0, |tel| tel.time_ps * 1_000.0)
                };
                stamp_simulation_clock_rgba(&mut rgba, fw, fh, time_fs, view_settings.is_dark);
            }
            actual_w = fw;
            actual_h = fh;
            if let Ok(png) = encode_rgba8_png(fw, fh, &rgba) {
                let _ = std::fs::write(out_dir.join(format!("sim_{f:04}.png")), png);
            }
            rgba_frames.push(rgba);
        }

        match encode_rgba8_apng(actual_w, actual_h, &rgba_frames, fps) {
            Ok(apng) => {
                let apng_path = out_dir.join(format!("{slug}_simulation.apng"));
                match std::fs::write(&apng_path, apng) {
                    Ok(()) => {
                        let secs = t0.elapsed().as_secs_f64();
                        drop(st_guard);
                        ui.studio_open.set(false);
                        ui.bump_scene();
                        let _ = ui.toasts.success(format!(
                            "Captured {frames}-frame simulation ({secs:.1}s) → {}",
                            apng_path.display()
                        ));
                    }
                    Err(err) => {
                        let _ = ui
                            .toasts
                            .error(format!("Failed writing simulation APNG: {err}"));
                    }
                }
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (state, mode, frames, fps, burn_clock);
        let _ = ui.toasts.info(
            "Use 'Capture 360° Turntable…' in the browser, or run desktop eutactic-app for live simulation APNG sequences.",
        );
    }
}

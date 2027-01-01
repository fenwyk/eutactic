//! Studio Still (`F9`) & Non-Blocking Turntable / Simulation Video Capture modal (`dialog_shell`).

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{columns, hstack, label, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, dialog_shell, number_input, scroll_view, select_with_state,
    toggle, with_control_size,
};

use crate::camera_rail::build_camera_rail_section;
use crate::capture_job::{
    CaptureCameraPath, CaptureJobConfig, CaptureJobKind, detect_sim_capture_source,
};
use crate::clock_overlay::stamp_simulation_clock_rgba;
use crate::icons;
use crate::pathtracer::StudioCaptureMode;
use crate::pathtracer_denoiser::{DENOISER_UI_EXPLANATION, DenoiserMode};
use crate::platform_io;
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::encode_rgba8_png;
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};
use crate::video_encoder::VideoExportFormat;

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

/// Builds the Studio Still & Video Capture modal overlay when `ui.studio_open` is `true`.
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
        .on_cancel(clone!([state, ui], move || {
            state.borrow_mut().stop_camera_rail_preview(false);
            ui.studio_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_studio_capture_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for Studio Still & Video Capture (exposed for headless tests).
pub fn build_studio_capture_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (asm_name, atom_count, can_capture_sim, sim_kind_label) = {
        let st = state.borrow();
        let (has_anim, kind) = match detect_sim_capture_source(&st) {
            Some((_, lbl)) => (true, lbl),
            None => (false, "No active simulation or trajectory"),
        };
        (
            st.assembly.name.clone(),
            st.assembly.atoms.len(),
            has_anim,
            kind,
        )
    };

    let mode_idx = ui.studio_mode_select.selected_signal().get().unwrap_or(0);
    let format_idx = ui.studio_format_select.selected_signal().get().unwrap_or(0);
    let motion_idx = ui.studio_motion_select.selected_signal().get().unwrap_or(0);
    let active_tab = ui.studio_tab.get();
    let is_path_traced = mode_idx == 0;
    let is_rail_mode = motion_idx == 1;
    let (rail_ready, rail_count) = {
        let _scene = ui.scene_rev.get();
        let st = state.borrow();
        (st.camera_rail.is_ready(), st.camera_rail.keyframes.len())
    };
    let rail_tab_label = if rail_count > 0 {
        format!("Camera Rail ({rail_count})")
    } else {
        "Camera Rail".to_string()
    };

    let body = with_control_size(ControlSize::Small, || {
        let tab_bar = lumina_ui::widgets::segmented_control_controlled(
            &["Render & Video", rail_tab_label.as_str()],
            Some(active_tab),
            clone!([ui], move |idx| {
                ui.studio_tab.set(idx);
            }),
        )
        .full_width(true)
        .key("studio-tab-select")
        .label("Studio capture section")
        .build()
        .fill_width()
        .no_shrink();

        let mut rows: Vec<View> = Vec::new();
        if active_tab == 0 {
            rows.push(
                label(format!(
                    "Capture publication stills, 360° turntables, keyframed camera rails, or simulation videos of {} ({} atoms) directly on GPU.",
                    asm_name,
                    format_count(atom_count),
                ))
                .body()
                .secondary()
                .wrap()
                .build(),
            );

            rows.push(
                vstack([
                    Tooltip::new(
                        "Path-Traced uses multi-bounce GPU ray tracing with soft area shadows; Studio uses real-time soft shadows; Interactive uses fast analytical spheres.",
                    )
                    .trigger(label("Render engine").caption().secondary().build())
                    .build(),
                    lumina_ui::widgets::segmented_control_controlled(
                        &["Path-Traced", "Studio Shadows", "Interactive"],
                        Some(mode_idx),
                        clone!([ui], move |idx| {
                            ui.studio_mode_select.selected_signal().set(Some(idx));
                        }),
                    )
                    .full_width(true)
                    .key("studio-mode-select")
                    .label("Render engine")
                    .build()
                    .fill_width(),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );

            rows.push(
                columns([
                    vstack([
                        Tooltip::new(
                            "Royalty-free AV1 inside a fast-start MP4 container, lossless animated PNG (APNG), or an individual PNG frame folder.",
                        )
                        .trigger(label("Video format").caption().secondary().build())
                        .build(),
                        lumina_ui::widgets::segmented_control_controlled(
                            &["MP4 (AV1)", "APNG", "PNG Frames"],
                            Some(format_idx),
                            clone!([ui], move |idx| {
                                ui.studio_format_select.selected_signal().set(Some(idx));
                            }),
                        )
                        .full_width(true)
                        .key("studio-format-select")
                        .label("Video format")
                        .build()
                        .fill_width(),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    vstack([
                        Tooltip::new(
                            "Output pixel resolution for stills, turntables, camera rails, and simulation videos across all three render engines.",
                        )
                        .trigger(label("Output resolution").caption().secondary().build())
                        .build(),
                        select_with_state(RESOLUTION_OPTIONS, &ui.studio_res_select)
                            .label("Output resolution")
                            .build()
                            .key("studio-res-select")
                            .fill_width(),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                ])
                .gap(Space::Sm)
                .build()
                .fill_width(),
            );

            rows.push(
                columns([
                    hstack([
                        Tooltip::new(if is_path_traced {
                            "Samples per pixel for Path-Traced renders (4–16 is clean with the neural denoiser; 32–128 for raw Monte Carlo)."
                        } else {
                            "Only applies when Render engine is set to Path-Traced."
                        })
                        .trigger(label("Path-trace samples").caption().secondary().build())
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.studio_spp_input)
                            .key("studio-spp-input")
                            .label("Path-trace samples")
                            .disabled(!is_path_traced)
                            .range(4.0, 128.0)
                            .step(4.0)
                            .precision(0)
                            .build()
                            .with_style(|s| s.width(84.0)),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    hstack([
                        Tooltip::new(
                            "Total deterministic frames rendered for a turntable, camera rail, or simulation clip (up to 600 frames).",
                        )
                        .trigger(label("Clip frames").caption().secondary().build())
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.studio_frames_input)
                            .key("studio-frames-input")
                            .label("Clip frames")
                            .range(12.0, 600.0)
                            .step(12.0)
                            .precision(0)
                            .build()
                            .with_style(|s| s.width(84.0)),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                ])
                .gap(Space::Sm)
                .build()
                .fill_width(),
            );

            rows.push(
                columns([
                    hstack([
                        Tooltip::new("Playback frame rate encoded into the exported MP4 or APNG video.")
                            .trigger(label("Playback rate (fps)").caption().secondary().build())
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.studio_fps_input)
                            .key("studio-fps-input")
                            .label("Playback rate (fps)")
                            .range(10.0, 60.0)
                            .step(2.0)
                            .precision(0)
                            .build()
                            .with_style(|s| s.width(84.0)),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    hstack([
                        Tooltip::new(if is_rail_mode && rail_ready {
                            "Simulation capture will sweep smoothly along your authored Keyframed Camera Rail."
                        } else if can_capture_sim {
                            "Optional smooth camera yaw orbit swept across a simulation capture (0° keeps the camera stationary)."
                        } else {
                            "Switch to Simulate, Factory, or load a Trajectory to configure simulation camera orbit."
                        })
                        .trigger(label("Sim orbit (°)").caption().secondary().build())
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.studio_orbit_input)
                            .key("studio-orbit-input")
                            .label("Simulation orbit degrees")
                            .disabled(!can_capture_sim || (is_rail_mode && rail_ready))
                            .range(0.0, 360.0)
                            .step(15.0)
                            .precision(0)
                            .build()
                            .with_style(|s| s.width(84.0)),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                ])
                .gap(Space::Sm)
                .build()
                .fill_width(),
            );

            rows.push(
                hstack([
                    Tooltip::new(if can_capture_sim {
                        "Stamp a crisp bottom-left simulation timestamp (fs / ps / ns) onto every captured simulation frame and video."
                    } else {
                        "Switch to Simulate, Factory, or load a Trajectory to burn a simulation clock onto captured video frames."
                    })
                    .trigger(
                        label("Simulation clock overlay (fs / ps)")
                            .caption()
                            .secondary()
                            .build(),
                    )
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.studio_burn_clock, "")
                        .a11y_label("Simulation clock overlay")
                        .disabled(!can_capture_sim)
                        .build()
                        .key("studio-burn-clock-switch"),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            rows.push(
                vstack([
                    hstack([
                        Tooltip::new(DENOISER_UI_EXPLANATION)
                            .trigger(
                                label("Neural WGSL denoiser (opt-out for raw Monte Carlo)")
                                    .caption()
                                    .secondary()
                                    .build(),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        toggle(&ui.studio_denoise_toggle, "")
                            .a11y_label("Neural WGSL denoiser")
                            .on_change(clone!([state, ui], move |enabled| {
                                let mut st = state.borrow_mut();
                                st.view.pathtrace_denoiser =
                                    if enabled && cfg!(feature = "bundled-denoiser") {
                                        DenoiserMode::Neural
                                    } else {
                                        DenoiserMode::Off
                                    };
                                st.preferences.pathtrace_denoiser = enabled;
                                st.gpu_dirty = true;
                                drop(st);
                                ui.prefs_denoise_toggle.set(enabled);
                                ui.bump_scene();
                            }))
                            .build()
                            .key("studio-denoise-switch"),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                    label(DENOISER_UI_EXPLANATION)
                        .caption()
                        .tertiary()
                        .wrap()
                        .build()
                        .key("studio-denoise-explanation")
                        .fill_width()
                        .no_shrink()
                        .with_style(|s| s.min_height(28.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );

            rows.push(
                hstack([
                    label(if is_rail_mode && rail_ready {
                        format!("Camera motion: Keyframed Rail ({rail_count} keyframes)")
                    } else if is_rail_mode {
                        "Camera motion: Keyframed Rail (add at least 2 keyframes)".to_string()
                    } else {
                        "Camera motion: 360° Turntable".to_string()
                    })
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button("Configure Rail")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::SPLINE_RAIL)
                        .on_click(clone!([ui], move || {
                            ui.studio_tab.set(1);
                        }))
                        .build()
                        .key("studio-open-rail-tab-btn")
                        .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        } else {
            rows.push(
                vstack([
                    Tooltip::new(
                        "Choose a classic 360° orbit turntable or choreograph a multi-keyframe smooth camera flythrough (also applied to Simulation videos when ready).",
                    )
                    .trigger(label("Camera motion").caption().secondary().build())
                    .build(),
                    lumina_ui::widgets::segmented_control_controlled(
                        &["360° Turntable", "Keyframed Rail"],
                        Some(motion_idx),
                        clone!([state, ui], move |idx| {
                            if idx == 0 {
                                state.borrow_mut().stop_camera_rail_preview(false);
                            }
                            ui.studio_motion_select.selected_signal().set(Some(idx));
                        }),
                    )
                    .full_width(true)
                    .key("studio-motion-select")
                    .label("Camera motion")
                    .build()
                    .fill_width(),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );

            let is_busy_now = ui.capture_progress.get().is_some();
            rows.push(build_camera_rail_section(state, ui, is_busy_now));
        }

        let action_area = component(
            "studio-capture-actions",
            clone!([state, ui], move || {
                let active_prog = ui.capture_progress.get();
                let _scene = ui.scene_rev.get();
                let is_busy = active_prog.is_some();
                let rail_active = ui.studio_motion_select.selected_signal().get().unwrap_or(0) == 1;
                let rail_ok = state.borrow().camera_rail.is_ready();

                let mut block: Vec<View> = Vec::new();
                let primary_clip_btn = if rail_active {
                    Tooltip::new(if rail_ok {
                        "Capture a smooth multi-keyframe camera flythrough video in the selected format (non-blocking)."
                    } else {
                        "Add at least 2 camera keyframes above to capture a Keyframed Camera Rail video."
                    })
                    .trigger(
                        button("Capture Camera Rail…")
                            .variant(if rail_ok {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Ghost
                            })
                            .icon(icons::SPLINE_RAIL)
                            .disabled(is_busy || !rail_ok)
                            .on_click(clone!([state, ui], move || {
                                trigger_camera_rail_capture(&state, &ui);
                            }))
                            .build()
                            .key("studio-rail-capture-btn")
                            .with_style(|s| s.flex_grow(1.0)),
                    )
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                } else {
                    Tooltip::new(
                        "Capture a deterministic 360° camera orbit in the selected video format (non-blocking).",
                    )
                    .trigger(
                        button("Capture 360° Turntable…")
                            .variant(ButtonVariant::Secondary)
                            .icon(icons::ROTATE_CW)
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                trigger_turntable_capture(&state, &ui);
                            }))
                            .build()
                            .key("studio-turntable-btn")
                            .with_style(|s| s.flex_grow(1.0)),
                    )
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                };

                block.push(
                    hstack([
                        primary_clip_btn,
                        Tooltip::new(if can_capture_sim {
                            if rail_active && rail_ok {
                                format!(
                                    "Capture deterministic frames from {sim_kind_label} while flying along your Keyframed Camera Rail."
                                )
                            } else {
                                format!(
                                    "Capture deterministic frames from {sim_kind_label} in the selected video format."
                                )
                            }
                        } else {
                            "Switch to Simulate, Factory, or load/record a Trajectory first to capture a simulation video.".to_string()
                        })
                        .trigger(
                            button("Capture Simulation…")
                                .variant(if can_capture_sim {
                                    ButtonVariant::Secondary
                                } else {
                                    ButtonVariant::Ghost
                                })
                                .icon(icons::FILM)
                                .disabled(!can_capture_sim || is_busy)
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

                if let Some(prog) = active_prog {
                    let secs = prog.started_at.elapsed().as_secs_f64();
                    let status_txt = format!(
                        "{}: frame {} / {} ({}%) · {:.1}s",
                        prog.label,
                        prog.frame_done,
                        prog.frame_total,
                        prog.percent(),
                        secs
                    );
                    block.push(
                        hstack([
                            label(&status_txt)
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .key("studio-capture-progress")
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            button("Cancel Capture")
                                .variant(ButtonVariant::Ghost)
                                .on_click(clone!([state, ui], move || {
                                    if state.borrow_mut().cancel_active_capture() {
                                        ui.capture_progress.set(None);
                                        ui.bump_scene();
                                        let _ = ui.toasts.info("Video capture cancelled.");
                                    }
                                }))
                                .build()
                                .key("studio-capture-cancel-btn"),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
                } else if !can_capture_sim {
                    block.push(
                        label("Switch to Simulate, Factory, or load a Trajectory to capture a simulation video.")
                            .caption()
                            .tertiary()
                            .build()
                            .key("studio-sim-hint"),
                    );
                }

                vstack(block).gap(Space::Xs).build().fill_width()
            }),
        );
        let tab_scroll = View::new()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
            .child(
                scroll_view(vstack(rows).gap(Space::Sm).build().fill_width())
                    .controller(&ui.studio_body_scroll)
                    .key_prefix("studio-capture-body-scroll")
                    .fill()
                    .build(),
            );

        vstack([tab_bar, tab_scroll, action_area.no_shrink()])
            .gap(Space::Sm)
            .build()
            .with_style(|s| s.fill())
    });

    let _actions_rev = ui.actions.revision().get();
    let still_subtitle = format!(
        "{}, keyframed camera rails & AV1 MP4 / APNG video",
        crate::keybindings::label_with_shortcut(
            "Path-traced stills",
            &ui.actions,
            crate::keybindings::FILE_STUDIO_CAPTURE,
        )
    );
    let (dlg_w, dlg_h) = crate::theme::clamped_dialog_size(600.0, 610.0, 800.0, 740.0);
    dialog_shell("Studio Still & Video Capture", body)
        .subtitle(still_subtitle)
        .size(dlg_w, dlg_h)
        .body_padding(Space::Md)
        .cancel_label("Close")
        .confirm_label("Render Still (.png)…")
        .on_cancel(clone!([state, ui], move || {
            state.borrow_mut().stop_camera_rail_preview(false);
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

fn read_capture_job_config(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    kind: CaptureJobKind,
) -> Result<CaptureJobConfig, String> {
    let mode = StudioCaptureMode::from_index(
        ui.studio_mode_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0),
    );
    let format = VideoExportFormat::from_index(
        ui.studio_format_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0),
    );
    let res_idx = ui
        .studio_res_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(1);
    let spp = (ui.studio_spp_input.signal().get_untracked().round() as u32).clamp(4, 128);
    let frames = (ui.studio_frames_input.signal().get_untracked().round() as u32).clamp(12, 600);
    let fps = (ui.studio_fps_input.signal().get_untracked().round() as u16).clamp(10, 60);
    let use_rail = ui
        .studio_motion_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0)
        == 1;
    let orbit_deg_sim = ui
        .studio_orbit_input
        .signal()
        .get_untracked()
        .clamp(0.0, 360.0);
    let burn_clock = ui.studio_burn_clock.get_untracked();
    let denoiser = if ui.studio_denoise_toggle.get_untracked() {
        DenoiserMode::Neural
    } else {
        DenoiserMode::Off
    };

    let (slug, vp_w, vp_h, camera_rail) = {
        let st = state.borrow();
        let Some(renderer) = st.renderer.as_ref() else {
            return Err("3D GPU viewport is not initialized yet.".to_string());
        };
        let (w, h) = renderer.dimensions();
        (st.active_export_slug(), w, h, st.camera_rail.clone())
    };
    let camera_path = match kind {
        CaptureJobKind::Turntable => CaptureCameraPath::Orbit {
            total_deg: 360.0,
            looping: true,
        },
        CaptureJobKind::CameraRail => {
            if !camera_rail.is_ready() {
                return Err(
                    "Add at least 2 camera keyframes to capture a Keyframed Camera Rail."
                        .to_string(),
                );
            }
            CaptureCameraPath::KeyframedRail(camera_rail)
        }
        CaptureJobKind::Simulation(_) => {
            if use_rail && camera_rail.is_ready() {
                CaptureCameraPath::KeyframedRail(camera_rail)
            } else {
                CaptureCameraPath::Orbit {
                    total_deg: orbit_deg_sim,
                    looping: false,
                }
            }
        }
    };
    let (width, height) = resolve_capture_dimensions(res_idx, vp_w, vp_h);

    Ok(CaptureJobConfig {
        kind,
        mode,
        format,
        width,
        height,
        spp,
        denoiser,
        frames,
        fps,
        camera_path,
        burn_clock,
        slug,
    })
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
    let spp = (ui.studio_spp_input.signal().get_untracked().round() as u32).clamp(4, 128);
    let burn_clock = ui.studio_burn_clock.get_untracked();
    let denoiser = if ui.studio_denoise_toggle.get_untracked() {
        DenoiserMode::Neural
    } else {
        DenoiserMode::Off
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = {
            let mut st = state.borrow_mut();
            let slug = st.active_export_slug();
            let mut view_settings = st.view;
            view_settings.pathtrace_denoiser = denoiser;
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
                    renderer.capture_view_rgba_sized(view_settings, None, Some((w, h)))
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
                let ui = ui.clone();
                platform_io::save_png_file(&fname, png_bytes, move |res| match res {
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
                });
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
            let mut vs = st.view;
            vs.pathtrace_denoiser = denoiser;
            let scene = renderer.build_pathtrace_scene(vs);
            let cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                vs,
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
            let mut pt = crate::pathtracer::StudioPathTracer::new(dev, q);
            match pt.render_still_rgba_async(&scene, cam, cfg).await {
                Ok((w, h, mut rgba)) => {
                    if let Some(t_fs) = still_clock_fs {
                        stamp_simulation_clock_rgba(&mut rgba, w, h, t_fs, is_dark);
                    }
                    match crate::renderer::encode_rgba8_png(w, h, &rgba) {
                        Ok(png) => {
                            let fname = format!("{slug}_studio.png");
                            let fname_label = fname.clone();
                            let ui_toast = ui_clone.clone();
                            platform_io::save_png_file(&fname, png, move |res| match res {
                                Ok(_) => {
                                    let _ = ui_toast.toasts.success(format!(
                                        "Downloaded {w}×{h} Studio still ({fname_label})."
                                    ));
                                }
                                Err(err) => {
                                    let _ = ui_toast.toasts.error(err);
                                }
                            });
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

/// Starts a non-blocking deterministic 360° camera turntable video capture.
pub fn trigger_turntable_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let cfg = match read_capture_job_config(state, ui, CaptureJobKind::Turntable) {
        Ok(c) => c,
        Err(err) => {
            let _ = ui.toasts.error(err);
            return;
        }
    };
    launch_capture_job(state, ui, cfg);
}

/// Starts a non-blocking deterministic multi-keyframe camera rail video capture.
pub fn trigger_camera_rail_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let cfg = match read_capture_job_config(state, ui, CaptureJobKind::CameraRail) {
        Ok(c) => c,
        Err(err) => {
            let _ = ui.toasts.error(err);
            return;
        }
    };
    launch_capture_job(state, ui, cfg);
}

/// Starts a non-blocking deterministic simulation video capture (`Trajectory`, `Simulate`, or `Factory`).
pub fn trigger_simulation_capture(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let source = {
        let st = state.borrow();
        detect_sim_capture_source(&st).map(|(src, _)| src)
    };
    let Some(sim_src) = source else {
        let _ = ui.toasts.error(
            "Switch to Simulate, Factory, or load/record a Trajectory first to capture a simulation video.",
        );
        return;
    };
    let cfg = match read_capture_job_config(state, ui, CaptureJobKind::Simulation(sim_src)) {
        Ok(c) => c,
        Err(err) => {
            let _ = ui.toasts.error(err);
            return;
        }
    };
    launch_capture_job(state, ui, cfg);
}

fn launch_capture_job(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    cfg: CaptureJobConfig,
) {
    if ui.capture_progress.get_untracked().is_some() {
        let _ = ui
            .toasts
            .info("A video capture is already running. Cancel it first to start a new one.");
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let kind_slug = match cfg.kind {
            CaptureJobKind::Turntable => "turntable",
            CaptureJobKind::CameraRail => "camera_rail",
            CaptureJobKind::Simulation(_) => "simulation",
        };
        let format = cfg.format;
        let default_mp4 = format!("{}_{kind_slug}.mp4", cfg.slug);
        let default_apng = format!("{}_{kind_slug}.apng", cfg.slug);
        let state = Rc::clone(state);
        let ui = ui.clone();
        let on_picked = move |dest_path: Option<std::path::PathBuf>| {
            let Some(dest_path) = dest_path else {
                return;
            };

            let start_res = {
                let mut st = state.borrow_mut();
                match crate::capture_job::ActiveCaptureJob::start(&mut st, cfg, dest_path) {
                    Ok(job) => {
                        let prog = job.progress();
                        st.active_capture = Some(job);
                        Ok(prog)
                    }
                    Err(err) => Err(err),
                }
            };

            match start_res {
                Ok(prog) => {
                    ui.capture_progress.set(Some(prog));
                    ui.studio_open.set(false);
                    ui.bump_hud();
                    let _ = ui
                        .toasts
                        .info("Capturing video… live progress and Cancel are in the status bar.");
                }
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
        };

        match format {
            VideoExportFormat::Mp4Av1 => platform_io::pick_video_save_file(
                "Save AV1 MP4 Video",
                &default_mp4,
                "MP4 Video (AV1)",
                &["mp4"],
                on_picked,
            ),
            VideoExportFormat::Apng => platform_io::pick_video_save_file(
                "Save Animated PNG (.apng)",
                &default_apng,
                "Animated PNG",
                &["apng", "png"],
                on_picked,
            ),
            VideoExportFormat::PngSequence => {
                platform_io::pick_capture_folder("Choose PNG Frame Sequence Folder", on_picked);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        launch_wasm_capture_job(state, ui, cfg);
    }
}

#[cfg(target_arch = "wasm32")]
fn launch_wasm_capture_job(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    mut cfg: CaptureJobConfig,
) {
    use std::cell::Cell;

    use crate::capture_job::{
        CaptureProgress, advance_state_for_frame, frame_camera_for_path, prepare_state_for_capture,
        yield_browser_frame,
    };
    use crate::video_encoder::{WebCodecsMp4Encoder, even_video_dimensions};

    let cancel_flag = Rc::new(Cell::new(false));
    let (base_cam, view_settings) = {
        let mut st = state.borrow_mut();
        if let Err(err) = prepare_state_for_capture(&mut st, cfg.kind) {
            let _ = ui.toasts.error(err);
            return;
        }
        st.wasm_capture_cancel = Some(Rc::clone(&cancel_flag));
        let mut vs = st.view;
        vs.pathtrace_denoiser = cfg.denoiser;
        match cfg.mode {
            StudioCaptureMode::StudioShadows => vs.studio_shadows = true,
            StudioCaptureMode::Interactive => vs.studio_shadows = false,
            StudioCaptureMode::PathTraced => {}
        }
        let Some(renderer) = st.renderer.as_ref() else {
            let _ = ui
                .toasts
                .error("3D WebGPU viewport is not initialized yet.");
            return;
        };
        (renderer.camera, vs)
    };

    // Keep browser captures brisk and well within WebGPU memory budgets.
    if cfg.mode == StudioCaptureMode::PathTraced {
        cfg.width = cfg.width.min(960);
        cfg.height = cfg.height.min(640);
        cfg.spp = cfg.spp.min(24);
    }
    let (ew, eh) = even_video_dimensions(cfg.width, cfg.height);
    cfg.width = ew;
    cfg.height = eh;

    let kind_slug = match cfg.kind {
        CaptureJobKind::Turntable => "turntable",
        CaptureJobKind::CameraRail => "camera_rail",
        CaptureJobKind::Simulation(_) => "simulation",
    };
    let kind_label = match cfg.kind {
        CaptureJobKind::Turntable => "Turntable",
        CaptureJobKind::CameraRail => "Camera Rail",
        CaptureJobKind::Simulation(_) => "Simulation",
    };
    let started_at = web_time::Instant::now();
    ui.studio_open.set(false);
    ui.capture_progress.set(Some(CaptureProgress {
        label: format!("{kind_label} Video"),
        frame_done: 0,
        frame_total: cfg.frames,
        started_at,
    }));
    let _ = ui
        .toasts
        .info("Capturing video on WebGPU… download will start automatically when complete.");

    let state_clone = Rc::clone(state);
    let ui_clone = ui.clone();

    wasm_bindgen_futures::spawn_local(async move {
        let mut webcodecs = if cfg.format == VideoExportFormat::Mp4Av1 {
            match WebCodecsMp4Encoder::try_new(cfg.width, cfg.height, cfg.fps).await {
                Ok(enc) => enc,
                Err(_) => None,
            }
        } else {
            None
        };
        let use_mp4 = webcodecs.is_some();
        let mut apng_frames: Vec<Vec<u8>> = if use_mp4 {
            Vec::new()
        } else {
            Vec::with_capacity(cfg.frames as usize)
        };

        let cached_turntable_scene = if matches!(
            cfg.kind,
            CaptureJobKind::Turntable | CaptureJobKind::CameraRail
        ) && cfg.mode == StudioCaptureMode::PathTraced
        {
            state_clone
                .borrow()
                .renderer
                .as_ref()
                .map(|r| r.build_pathtrace_scene(view_settings))
        } else {
            None
        };

        for f in 0..cfg.frames {
            if cancel_flag.get() {
                if let Some(r) = state_clone.borrow_mut().renderer.as_mut() {
                    r.camera = base_cam;
                    r.force_dirty();
                }
                ui_clone.capture_progress.set(None);
                return;
            }

            let cam = frame_camera_for_path(base_cam, f, cfg.frames, &cfg.camera_path);
            let sim_clock_fs = {
                let mut st = state_clone.borrow_mut();
                advance_state_for_frame(&mut st, cfg.kind, f, cfg.frames, view_settings)
            };

            let rgba_res = match cfg.mode {
                StudioCaptureMode::PathTraced => {
                    let prep = {
                        let st = state_clone.borrow();
                        st.renderer.as_ref().map(|r| {
                            let (dev, q) = r.device_queue();
                            let pt_cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                                view_settings,
                                cfg.width,
                                cfg.height,
                                cfg.spp,
                            );
                            let owned_scene = if cached_turntable_scene.is_none() {
                                Some(r.build_pathtrace_scene(view_settings))
                            } else {
                                None
                            };
                            (dev, q, pt_cfg, owned_scene)
                        })
                    };
                    match prep {
                        Some((dev, q, pt_cfg, owned_scene)) => {
                            let mut pt = crate::pathtracer::StudioPathTracer::new(dev, q);
                            if let Some(ref scene) = cached_turntable_scene {
                                pt.render_still_rgba_async(scene, cam, pt_cfg).await
                            } else if let Some(ref scene) = owned_scene {
                                pt.render_still_rgba_async(scene, cam, pt_cfg).await
                            } else {
                                Err("Path-trace scene unavailable.".to_string())
                            }
                        }
                        None => Err("3D WebGPU viewport is not initialized.".to_string()),
                    }
                }
                StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => {
                    let staged = {
                        let mut st = state_clone.borrow_mut();
                        st.renderer.as_mut().map(|r| {
                            let (dev, _) = r.device_queue();
                            r.stage_capture_view_rgba(
                                view_settings,
                                Some(cam),
                                Some((cfg.width, cfg.height)),
                            )
                            .map(|s| (dev, s))
                        })
                    };
                    match staged {
                        Some(Ok((dev, (buf, w, h, pbpr, ubpr)))) => {
                            crate::renderer::AtomicRenderer::readback_staged_rgba_async(
                                dev, buf, w, h, pbpr, ubpr,
                            )
                            .await
                        }
                        Some(Err(e)) => Err(e),
                        None => Err("3D WebGPU viewport is not initialized.".to_string()),
                    }
                }
            };

            let (fw, fh, mut rgba) = match rgba_res {
                Ok(v) => v,
                Err(err) => {
                    state_clone.borrow_mut().wasm_capture_cancel = None;
                    ui_clone.capture_progress.set(None);
                    let _ = ui_clone.toasts.error(err);
                    return;
                }
            };

            if cfg.burn_clock
                && let Some(t_fs) = sim_clock_fs
            {
                stamp_simulation_clock_rgba(&mut rgba, fw, fh, t_fs, view_settings.is_dark);
            }

            if let Some(ref mut enc) = webcodecs {
                if let Err(err) = enc.push_rgba_frame(&rgba, fw, fh) {
                    state_clone.borrow_mut().wasm_capture_cancel = None;
                    ui_clone.capture_progress.set(None);
                    let _ = ui_clone.toasts.error(err);
                    return;
                }
            } else {
                apng_frames.push(rgba);
            }

            ui_clone.capture_progress.set(Some(CaptureProgress {
                label: format!("{kind_label} {}", if use_mp4 { "MP4" } else { "APNG" }),
                frame_done: f + 1,
                frame_total: cfg.frames,
                started_at,
            }));
            yield_browser_frame().await;
        }

        {
            let mut st = state_clone.borrow_mut();
            st.wasm_capture_cancel = None;
            if let Some(r) = st.renderer.as_mut() {
                r.camera = base_cam;
                r.force_dirty();
            }
        }
        ui_clone.capture_progress.set(None);
        ui_clone.bump_scene();

        if let Some(enc) = webcodecs {
            match enc.finish().await {
                Ok(mp4) => {
                    let fname = format!("{}_{kind_slug}.mp4", cfg.slug);
                    let fname_label = fname.clone();
                    let mb = (mp4.len() as f64) / (1024.0 * 1024.0);
                    let frames = cfg.frames;
                    let ui_toast = ui_clone.clone();
                    platform_io::save_mp4_file(&fname, mp4, move |res| match res {
                        Ok(_) => {
                            let _ = ui_toast.toasts.success(format!(
                                "Downloaded {frames}-frame MP4 video ({fname_label}, {mb:.2} MB)."
                            ));
                        }
                        Err(err) => {
                            let _ = ui_toast.toasts.error(err);
                        }
                    });
                }
                Err(err) => {
                    let _ = ui_clone.toasts.error(err);
                }
            }
        } else {
            match crate::renderer::encode_rgba8_apng(cfg.width, cfg.height, &apng_frames, cfg.fps) {
                Ok(apng) => {
                    let fname = format!("{}_{kind_slug}.apng", cfg.slug);
                    let fname_label = fname.clone();
                    let frames = cfg.frames;
                    let ui_toast = ui_clone.clone();
                    platform_io::save_apng_file(&fname, apng, move |res| match res {
                        Ok(_) => {
                            let _ = ui_toast.toasts.success(format!(
                                "Downloaded {frames}-frame compressed APNG ({fname_label})."
                            ));
                        }
                        Err(err) => {
                            let _ = ui_toast.toasts.error(err);
                        }
                    });
                }
                Err(err) => {
                    let _ = ui_clone.toasts.error(err);
                }
            }
        }
    });
}

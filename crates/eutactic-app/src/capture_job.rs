//! Non-blocking deterministic Turntable & Simulation video capture state machine.
//!
//! Steps one frame per tick on desktop (so the UI stays responsive, the viewport animates live,
//! and Cancel works immediately) and runs an event-loop-yielding async coroutine on `wasm32`
//! WebGPU backed by WebCodecs (`av01` / `vp09` → pure-Rust `.mp4`, with compressed `.apng` fallback).

use eutactic_cad::CameraRail;
use web_time::Instant;

use crate::camera::OrbitCamera;
use crate::camera_rail::evaluate_camera_rail_frame;
use crate::pathtracer::StudioCaptureMode;
use crate::pathtracer_denoiser::DenoiserMode;
use crate::renderer::ViewportSettings;
use crate::state::{WorkbenchMode, WorkbenchState};
use crate::video_encoder::VideoExportFormat;

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use crate::clock_overlay::stamp_simulation_clock_rgba;
#[cfg(not(target_arch = "wasm32"))]
use crate::pathtracer::{PathTraceScene, StudioPathTracer};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{encode_rgba8_apng, encode_rgba8_png};
#[cfg(not(target_arch = "wasm32"))]
use crate::video_encoder::{Av1Mp4Encoder, even_video_dimensions};

/// Live capture progress snapshot displayed in the Studio Capture modal and status bar.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureProgress {
    /// Human-readable title (e.g., `"Simulation MP4"`, `"360° Turntable MP4"`).
    pub label: String,
    /// Number of frames rendered & encoded so far.
    pub frame_done: u32,
    /// Total frames scheduled for this capture.
    pub frame_total: u32,
    /// Capture start timestamp for elapsed-time readouts.
    pub started_at: Instant,
}

impl CaptureProgress {
    /// Percentage completion in `0..=100`.
    #[must_use]
    pub fn percent(&self) -> u32 {
        if self.frame_total == 0 {
            0
        } else {
            ((u64::from(self.frame_done) * 100) / u64::from(self.frame_total)).min(100) as u32
        }
    }
}

/// Active animation source for a simulation video capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimCaptureSource {
    /// Scrubs a loaded or recorded multi-frame MD/relaxation trajectory.
    Trajectory {
        /// Total frames available in `WorkbenchState::trajectory`.
        traj_len: usize,
    },
    /// Steps the live `MultibodySimulation` forward deterministically.
    MachineSim {
        /// Physics substeps integrated per captured video frame.
        substeps_per_frame: usize,
    },
    /// Steps the M12 additive nanofactory build from seed to final crystal.
    FactoryBuild {
        /// Total CAM steps in `WorkbenchState::factory_plan`.
        total_steps: usize,
    },
}

/// High-level capture workflow kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureJobKind {
    /// Deterministic 360° camera orbit around the current scene.
    Turntable,
    /// Multi-keyframe smooth camera flythrough over the current static scene.
    CameraRail,
    /// Deterministic time-stepped animation of an active simulation, trajectory, or factory build.
    Simulation(SimCaptureSource),
}

/// Camera motion program executed across the frames of a video capture.
#[derive(Debug, Clone)]
pub enum CaptureCameraPath {
    /// Fixed camera (`total_deg == 0`) or constant-rate yaw orbit around the focal target.
    Orbit {
        /// Total yaw sweep in degrees (`360.0` for turntables, `0..=360` for simulations).
        total_deg: f32,
        /// `true` for seamless looping 360° turntables (`f / N`), `false` for inclusive spans (`f / (N - 1)`).
        looping: bool,
    },
    /// Smooth multi-keyframe spline/cubic/linear camera rail (`>= 2` keyframes).
    KeyframedRail(CameraRail),
}

/// Configuration for a single multi-frame capture job.
#[derive(Debug, Clone)]
pub struct CaptureJobConfig {
    /// Turntable, Camera Rail, or Simulation source.
    pub kind: CaptureJobKind,
    /// Render engine (`PathTraced`, `StudioShadows`, `Interactive`).
    pub mode: StudioCaptureMode,
    /// Output container/format (`Mp4Av1`, `Apng`, `PngSequence`).
    pub format: VideoExportFormat,
    /// Target frame width in pixels.
    pub width: u32,
    /// Target frame height in pixels.
    pub height: u32,
    /// Monte Carlo samples per pixel (used when `mode == StudioCaptureMode::PathTraced`).
    pub spp: u32,
    /// Neural WGSL denoiser toggle for path-traced frames (`Off` = raw unbiased Monte Carlo).
    pub denoiser: DenoiserMode,
    /// Total video frames to capture (`12..=600`).
    pub frames: u32,
    /// Playback frame rate (`10..=60` fps).
    pub fps: u16,
    /// Camera trajectory executed across the captured clip (orbit or multi-keyframe rail).
    pub camera_path: CaptureCameraPath,
    /// Burn anti-aliased `fs`/`ps`/`ns` timestamp overlay onto simulation frames.
    pub burn_clock: bool,
    /// Filename-safe slug for exported files.
    pub slug: String,
}

/// Detects the active simulation source on `state`, returning `None` if no trajectory, machine sim,
/// or factory plan is available.
#[must_use]
pub fn detect_sim_capture_source(st: &WorkbenchState) -> Option<(SimCaptureSource, &'static str)> {
    if let Some(ref traj) = st.trajectory
        && traj.frames.len() > 1
    {
        return Some((
            SimCaptureSource::Trajectory {
                traj_len: traj.frames.len(),
            },
            "Active Trajectory",
        ));
    }
    if st.active_mode == WorkbenchMode::Simulate || st.machine_sim.is_some() {
        return Some((
            SimCaptureSource::MachineSim {
                substeps_per_frame: st.machine_substeps_per_frame.max(10),
            },
            "Live Machine Simulation",
        ));
    }
    if let Some(ref plan) = st.factory_plan
        && !plan.steps.is_empty()
    {
        return Some((
            SimCaptureSource::FactoryBuild {
                total_steps: plan.steps.len(),
            },
            "Additive Factory Build",
        ));
    }
    None
}

/// Prepares `WorkbenchState` for a simulation capture (e.g., initializes `machine_sim` or resets
/// `factory` to seed and mounts the workstation scene) and pauses competing real-time playback.
pub fn prepare_state_for_capture(
    st: &mut WorkbenchState,
    kind: CaptureJobKind,
) -> Result<(), String> {
    st.machine_playing = false;
    st.reclaim_machine_sim();
    st.traj_playing = false;
    st.factory_playing = false;
    st.camera_rail_preview_playing = false;

    match kind {
        CaptureJobKind::Turntable | CaptureJobKind::CameraRail => Ok(()),
        CaptureJobKind::Simulation(SimCaptureSource::Trajectory { traj_len }) => {
            if traj_len <= 1 || st.trajectory.as_ref().is_none_or(|t| t.frames.len() <= 1) {
                return Err("Load or record a multi-frame Trajectory first.".to_string());
            }
            Ok(())
        }
        CaptureJobKind::Simulation(SimCaptureSource::MachineSim { .. }) => {
            if st.machine_sim.is_none() {
                st.init_machine_sim();
            }
            if st.machine_sim.is_none() {
                return Err("Active assembly has no kinematic mechanism to simulate.".to_string());
            }
            Ok(())
        }
        CaptureJobKind::Simulation(SimCaptureSource::FactoryBuild { total_steps }) => {
            if total_steps == 0 || st.factory_plan.is_none() {
                return Err("Generate an Additive Factory plan first.".to_string());
            }
            if !st.factory_scene_mounted {
                st.mount_factory_scene(false);
            }
            st.reset_factory_to_seed();
            // Flush initial seed geometry onto GPU before frame 0.
            let _ = st.tick_and_render();
            Ok(())
        }
    }
}

/// Advances the active simulation source to frame `frame_idx` (out of `total_frames`) and returns
/// the simulation clock time in femtoseconds (when applicable for clock overlay stamping).
pub fn advance_state_for_frame(
    st: &mut WorkbenchState,
    kind: CaptureJobKind,
    frame_idx: u32,
    total_frames: u32,
    view_settings: ViewportSettings,
) -> Option<f64> {
    match kind {
        CaptureJobKind::Turntable | CaptureJobKind::CameraRail => None,
        CaptureJobKind::Simulation(SimCaptureSource::Trajectory { traj_len }) => {
            let idx = ((frame_idx as usize) * traj_len.saturating_sub(1))
                / ((total_frames as usize).saturating_sub(1).max(1));
            st.apply_trajectory_frame(idx);
            let _ = st.tick_and_render();
            st.trajectory
                .as_ref()
                .and_then(|t| t.frames.get(idx))
                .map(|fr| (fr.step as f64) * 0.5)
        }
        CaptureJobKind::Simulation(SimCaptureSource::MachineSim { substeps_per_frame }) => {
            if frame_idx > 0
                && let Some(ref mut sim) = st.machine_sim
            {
                let _ = sim.step_n(substeps_per_frame);
                st.machine_part_transforms = sim.compute_part_transforms_f32();
                st.machine_fluid_sites = sim.fluid_site_spheres();
                st.machine_telemetry = Some(sim.telemetry());
            } else if let Some(ref sim) = st.machine_sim {
                st.machine_part_transforms = sim.compute_part_transforms_f32();
                st.machine_fluid_sites = sim.fluid_site_spheres();
                st.machine_telemetry = Some(sim.telemetry());
            }
            if let Some(renderer) = st.renderer.as_mut() {
                renderer.update_part_transforms(&st.machine_part_transforms);
                renderer.patch_fluid_sites(&st.machine_fluid_sites, view_settings);
            }
            st.machine_telemetry
                .as_ref()
                .map(|tel| tel.time_ps * 1_000.0)
        }
        CaptureJobKind::Simulation(SimCaptureSource::FactoryBuild { total_steps }) => {
            let target_step = ((frame_idx as usize) * total_steps)
                / ((total_frames as usize).saturating_sub(1).max(1));
            let delta = target_step.saturating_sub(st.factory_step_idx);
            if delta > 0 {
                st.advance_factory_steps(delta);
            }
            // Push updated workpiece patch + Stewart platform transforms to GPU.
            let _ = st.tick_and_render();
            // Represent factory CAM step progress cleanly (each mechanosynthetic stroke ~100 ps).
            Some((st.factory_step_idx as f64) * 100_000.0)
        }
    }
}

/// Computes the camera pose for `frame_idx` along any [`CaptureCameraPath`].
#[must_use]
pub fn frame_camera_for_path(
    base_cam: OrbitCamera,
    frame_idx: u32,
    total_frames: u32,
    path: &CaptureCameraPath,
) -> OrbitCamera {
    match path {
        CaptureCameraPath::Orbit { total_deg, looping } => {
            frame_camera(base_cam, frame_idx, total_frames, *total_deg, *looping)
        }
        CaptureCameraPath::KeyframedRail(rail) => {
            evaluate_camera_rail_frame(rail, base_cam, frame_idx, total_frames)
        }
    }
}

/// Computes the camera pose for `frame_idx` given the base camera and total orbit angle in degrees.
#[must_use]
pub fn frame_camera(
    base_cam: OrbitCamera,
    frame_idx: u32,
    total_frames: u32,
    orbit_deg_total: f32,
    is_looping_turntable: bool,
) -> OrbitCamera {
    if orbit_deg_total.abs() < 1e-4 {
        return base_cam;
    }
    let denom = if is_looping_turntable {
        total_frames.max(1) as f32
    } else {
        total_frames.saturating_sub(1).max(1) as f32
    };
    let frac = (frame_idx as f32) / denom;
    let mut cam = base_cam;
    cam.yaw = base_cam.yaw + orbit_deg_total.to_radians() * frac;
    cam
}

/// Outcome of stepping one frame of a desktop [`ActiveCaptureJob`].
#[cfg(not(target_arch = "wasm32"))]
pub enum CaptureStepOutcome {
    /// More frames remain; progress has been updated.
    InProgress(CaptureProgress),
    /// Capture finalized cleanly with a user-facing completion message.
    Finished(String),
    /// Capture aborted with an error message.
    Failed(String),
}

#[cfg(not(target_arch = "wasm32"))]
enum DesktopCaptureSink {
    Mp4 {
        encoder: Box<Av1Mp4Encoder>,
        out_path: PathBuf,
    },
    Apng {
        frames_rgba: Vec<Vec<u8>>,
        out_path: PathBuf,
        fps: u16,
    },
    PngSequence {
        out_dir: PathBuf,
        prefix: &'static str,
    },
}

/// Non-blocking desktop multi-frame capture job driven one frame per tick from `on_pre_render`.
#[cfg(not(target_arch = "wasm32"))]
pub struct ActiveCaptureJob {
    cfg: CaptureJobConfig,
    view_settings: ViewportSettings,
    base_cam: OrbitCamera,
    next_frame: u32,
    started_at: Instant,
    label: String,
    cached_turntable_scene: Option<PathTraceScene>,
    cached_pathtracer: Option<StudioPathTracer>,
    sink: Option<DesktopCaptureSink>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ActiveCaptureJob {
    /// Starts a non-blocking capture job targeting `dest_path` (file for `.mp4`/`.apng`, folder
    /// for PNG sequence).
    pub fn start(
        st: &mut WorkbenchState,
        mut cfg: CaptureJobConfig,
        dest_path: PathBuf,
    ) -> Result<Self, String> {
        prepare_state_for_capture(st, cfg.kind)?;

        let mut view_settings = st.view;
        view_settings.pathtrace_denoiser = cfg.denoiser;
        match cfg.mode {
            StudioCaptureMode::StudioShadows => view_settings.studio_shadows = true,
            StudioCaptureMode::Interactive => view_settings.studio_shadows = false,
            StudioCaptureMode::PathTraced => {}
        }

        if cfg.format == VideoExportFormat::Mp4Av1 {
            let (ew, eh) = even_video_dimensions(cfg.width, cfg.height);
            cfg.width = ew;
            cfg.height = eh;
        }

        let (base_cam, cached_turntable_scene, cached_pathtracer) = {
            let Some(renderer) = st.renderer.as_ref() else {
                return Err("3D GPU viewport is not initialized yet.".to_string());
            };
            let scene = if matches!(
                cfg.kind,
                CaptureJobKind::Turntable | CaptureJobKind::CameraRail
            ) && cfg.mode == StudioCaptureMode::PathTraced
            {
                Some(renderer.build_pathtrace_scene(view_settings))
            } else {
                None
            };
            let pt = if cfg.mode == StudioCaptureMode::PathTraced {
                let (dev, q) = renderer.device_queue();
                Some(StudioPathTracer::new(dev, q))
            } else {
                None
            };
            (renderer.camera, scene, pt)
        };

        let sink = match cfg.format {
            VideoExportFormat::Mp4Av1 => DesktopCaptureSink::Mp4 {
                encoder: Box::new(Av1Mp4Encoder::new(cfg.width, cfg.height, cfg.fps)?),
                out_path: dest_path,
            },
            VideoExportFormat::Apng => DesktopCaptureSink::Apng {
                frames_rgba: Vec::with_capacity(cfg.frames as usize),
                out_path: dest_path,
                fps: cfg.fps,
            },
            VideoExportFormat::PngSequence => {
                std::fs::create_dir_all(&dest_path)
                    .map_err(|e| format!("Failed creating output folder: {e}"))?;
                let prefix = match cfg.kind {
                    CaptureJobKind::Turntable => "frame",
                    CaptureJobKind::CameraRail => "rail",
                    CaptureJobKind::Simulation(_) => "sim",
                };
                DesktopCaptureSink::PngSequence {
                    out_dir: dest_path,
                    prefix,
                }
            }
        };

        let kind_word = match cfg.kind {
            CaptureJobKind::Turntable => "Turntable",
            CaptureJobKind::CameraRail => "Camera Rail",
            CaptureJobKind::Simulation(_) => "Simulation",
        };
        let fmt_word = match cfg.format {
            VideoExportFormat::Mp4Av1 => "MP4 (AV1)",
            VideoExportFormat::Apng => "APNG",
            VideoExportFormat::PngSequence => "PNG Sequence",
        };
        let label = format!("{kind_word} {fmt_word}");

        Ok(Self {
            cfg,
            view_settings,
            base_cam,
            next_frame: 0,
            started_at: Instant::now(),
            label,
            cached_turntable_scene,
            cached_pathtracer,
            sink: Some(sink),
        })
    }

    /// Returns the current progress snapshot for UI overlays.
    #[must_use]
    pub fn progress(&self) -> CaptureProgress {
        CaptureProgress {
            label: self.label.clone(),
            frame_done: self.next_frame,
            frame_total: self.cfg.frames,
            started_at: self.started_at,
        }
    }

    /// Restores camera state cleanly when a capture is cancelled mid-flight.
    pub fn cancel(self, st: &mut WorkbenchState) {
        if let Some(renderer) = st.renderer.as_mut() {
            renderer.camera = self.base_cam;
            renderer.force_dirty();
        }
    }

    /// Renders and encodes exactly one frame, finalizing the output file once all frames complete.
    pub fn step_one_frame(&mut self, st: &mut WorkbenchState) -> CaptureStepOutcome {
        let f = self.next_frame;
        if f >= self.cfg.frames {
            return self.finalize(st);
        }

        let sim_clock_fs =
            advance_state_for_frame(st, self.cfg.kind, f, self.cfg.frames, self.view_settings);
        let cam = frame_camera_for_path(self.base_cam, f, self.cfg.frames, &self.cfg.camera_path);

        let rgba_res = {
            let Some(renderer) = st.renderer.as_mut() else {
                return CaptureStepOutcome::Failed(
                    "3D GPU viewport is no longer initialized.".to_string(),
                );
            };
            match self.cfg.mode {
                StudioCaptureMode::PathTraced => {
                    let pt_cfg = crate::renderer::AtomicRenderer::pathtrace_config_for(
                        self.view_settings,
                        self.cfg.width,
                        self.cfg.height,
                        self.cfg.spp,
                    );
                    let (dev, q) = renderer.device_queue();
                    let pt = self
                        .cached_pathtracer
                        .get_or_insert_with(|| StudioPathTracer::new(dev, q));
                    if let Some(ref scene) = self.cached_turntable_scene {
                        pt.render_still_rgba(scene, cam, pt_cfg)
                    } else {
                        let scene = renderer.build_pathtrace_scene(self.view_settings);
                        pt.render_still_rgba(&scene, cam, pt_cfg)
                    }
                }
                StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => renderer
                    .capture_view_rgba_sized(
                        self.view_settings,
                        Some(cam),
                        Some((self.cfg.width, self.cfg.height)),
                    ),
            }
        };

        let (fw, fh, mut rgba) = match rgba_res {
            Ok(v) => v,
            Err(err) => return CaptureStepOutcome::Failed(err),
        };

        if self.cfg.burn_clock
            && let Some(t_fs) = sim_clock_fs
        {
            stamp_simulation_clock_rgba(&mut rgba, fw, fh, t_fs, self.view_settings.is_dark);
        }

        let push_res = match self.sink.as_mut() {
            Some(DesktopCaptureSink::Mp4 { encoder, .. }) => encoder.push_rgba_frame(&rgba, fw, fh),
            Some(DesktopCaptureSink::Apng { frames_rgba, .. }) => {
                frames_rgba.push(rgba);
                Ok(())
            }
            Some(DesktopCaptureSink::PngSequence { out_dir, prefix }) => {
                encode_rgba8_png(fw, fh, &rgba).and_then(|png| {
                    std::fs::write(out_dir.join(format!("{prefix}_{f:04}.png")), png)
                        .map_err(|e| format!("Failed writing PNG frame {f}: {e}"))
                })
            }
            None => Err("Capture sink was already finalized.".to_string()),
        };

        if let Err(err) = push_res {
            return CaptureStepOutcome::Failed(err);
        }

        self.next_frame += 1;
        if self.next_frame >= self.cfg.frames {
            self.finalize(st)
        } else {
            CaptureStepOutcome::InProgress(self.progress())
        }
    }

    fn finalize(&mut self, st: &mut WorkbenchState) -> CaptureStepOutcome {
        if let Some(renderer) = st.renderer.as_mut() {
            renderer.camera = self.base_cam;
            renderer.force_dirty();
        }
        let secs = self.started_at.elapsed().as_secs_f64();
        let frames = self.cfg.frames;
        let w = self.cfg.width;
        let h = self.cfg.height;

        match self.sink.take() {
            Some(DesktopCaptureSink::Mp4 { encoder, out_path }) => match encoder.finish() {
                Ok(mp4_bytes) => {
                    let mb = (mp4_bytes.len() as f64) / (1024.0 * 1024.0);
                    match std::fs::write(&out_path, &mp4_bytes) {
                        Ok(()) => CaptureStepOutcome::Finished(format!(
                            "Saved {frames}-frame {w}×{h} AV1 MP4 ({mb:.2} MB, {secs:.1}s) → {}",
                            out_path.display()
                        )),
                        Err(e) => {
                            CaptureStepOutcome::Failed(format!("Failed writing MP4 video: {e}"))
                        }
                    }
                }
                Err(e) => CaptureStepOutcome::Failed(e),
            },
            Some(DesktopCaptureSink::Apng {
                frames_rgba,
                out_path,
                fps,
            }) => match encode_rgba8_apng(w, h, &frames_rgba, fps) {
                Ok(apng_bytes) => {
                    let mb = (apng_bytes.len() as f64) / (1024.0 * 1024.0);
                    match std::fs::write(&out_path, &apng_bytes) {
                        Ok(()) => CaptureStepOutcome::Finished(format!(
                            "Saved {frames}-frame {w}×{h} APNG ({mb:.2} MB, {secs:.1}s) → {}",
                            out_path.display()
                        )),
                        Err(e) => CaptureStepOutcome::Failed(format!("Failed writing APNG: {e}")),
                    }
                }
                Err(e) => CaptureStepOutcome::Failed(e),
            },
            Some(DesktopCaptureSink::PngSequence { out_dir, .. }) => {
                CaptureStepOutcome::Finished(format!(
                    "Saved {frames} PNG frames ({w}×{h}, {secs:.1}s) → {}",
                    out_dir.display()
                ))
            }
            None => CaptureStepOutcome::Failed("Capture sink already closed.".to_string()),
        }
    }
}

/// Yields once to the browser event loop on `wasm32` so UI progress & Cancel stay responsive.
#[cfg(target_arch = "wasm32")]
pub async fn yield_browser_frame() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen_futures::JsFuture;

    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        if let Some(window) = web_sys::window() {
            let cb = Closure::once(move || {
                let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
            });
            let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(
                cb.as_ref().unchecked_ref(),
                0,
            );
            cb.forget();
        } else {
            let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
        }
    });
    let _ = JsFuture::from(promise).await;
}

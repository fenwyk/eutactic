//! Headless offscreen GPU CLI capture mode (`--render-still <out.png>`,
//! `--render-turntable <out.mp4|out.apng|out_dir>`, and
//! `--render-simulation <out.mp4|out.apng|out_dir>`) for deterministic publication stills and
//! royalty-free AV1 MP4 / APNG videos without opening a window.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use eutactic_cad::{PresetKind, PresetParams, build_preset};
#[cfg(not(target_arch = "wasm32"))]
use eutactic_core::BuildBudget;
#[cfg(not(target_arch = "wasm32"))]
use eutactic_phys::{MachineSpec, MultibodySimulation};

#[cfg(not(target_arch = "wasm32"))]
use crate::cavity_ao::{CavityAoMode, CavityAoWeights};
#[cfg(not(target_arch = "wasm32"))]
use crate::clock_overlay::stamp_simulation_clock_rgba;
#[cfg(not(target_arch = "wasm32"))]
use crate::pathtracer::{StudioCaptureMode, StudioPathTracer};
#[cfg(not(target_arch = "wasm32"))]
use crate::pathtracer_denoiser::{DenoiserMode, PathTraceDenoiserWeights};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{
    AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportSettings, encode_rgba8_apng,
    encode_rgba8_png,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::video_encoder::{Av1Mp4Encoder, VideoExportFormat, even_video_dimensions};

#[cfg(not(target_arch = "wasm32"))]
struct HeadlessCaptureCli {
    still_out: Option<PathBuf>,
    turntable_out: Option<PathBuf>,
    rail_out: Option<PathBuf>,
    simulation_out: Option<PathBuf>,
    camera_rail_path: Option<PathBuf>,
    format: Option<VideoExportFormat>,
    preset: PresetKind,
    recipe_path: Option<PathBuf>,
    mode: StudioCaptureMode,
    width: u32,
    height: u32,
    spp: u32,
    frames: u32,
    fps: u16,
    substeps: usize,
    orbit_deg: f32,
    slice_x: f32,
    cut_housing_only: bool,
    ball_and_stick: bool,
    light_mode: bool,
    clock_fs: Option<f64>,
    burn_clock: bool,
    denoiser: DenoiserMode,
    denoiser_weights: Option<PathBuf>,
    cavity_ao: CavityAoMode,
    cavity_ao_weights: Option<PathBuf>,
    charge_mode: eutactic_phys::PartialChargeMode,
    lens: crate::renderer::ViewportLens,
    element_palette: eutactic_core::ElementPalette,
}

/// Checks `std::env::args()` for `--render-still`, `--render-turntable`, or `--render-simulation`.
/// Returns `None` for normal GUI launches, or `Some(Result)` after executing the offscreen GPU render.
#[cfg(not(target_arch = "wasm32"))]
pub fn maybe_run_headless_cli_capture() -> Option<Result<(), String>> {
    let cli = parse_cli()?;
    Some(run_capture(cli))
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_cli() -> Option<HeadlessCaptureCli> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut still_out = None;
    let mut turntable_out = None;
    let mut rail_out = None;
    let mut simulation_out = None;
    let mut camera_rail_path = None;
    let mut format = None;
    let mut preset = PresetKind::HeteroatomicBearing;
    let mut recipe_path = None;
    let mut mode = StudioCaptureMode::PathTraced;
    let mut width = 1600u32;
    let mut height = 1000u32;
    let mut spp = 32u32;
    let mut frames = 48u32;
    let mut fps = 24u16;
    let mut substeps = 20usize;
    let mut orbit_deg = 0.0f32;
    let mut slice_x = 1.0f32;
    let mut cut_housing_only = true;
    let mut ball_and_stick = false;
    let mut light_mode = false;
    let mut clock_fs = None;
    let mut burn_clock = true;
    let mut denoiser = if cfg!(feature = "bundled-denoiser") {
        DenoiserMode::Neural
    } else {
        DenoiserMode::Off
    };
    let mut denoiser_weights = None;
    let mut cavity_ao = if cfg!(feature = "bundled-cavity-ao") {
        CavityAoMode::Neural
    } else {
        CavityAoMode::ClassicCpu
    };
    let mut cavity_ao_weights = None;
    let mut charge_mode = eutactic_phys::PartialChargeMode::default();
    let mut lens = crate::renderer::ViewportLens::ElementCpk;
    let mut element_palette = eutactic_core::ElementPalette::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--render-still" => {
                if let Some(p) = args.get(i + 1) {
                    still_out = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--render-turntable" => {
                if let Some(p) = args.get(i + 1) {
                    turntable_out = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--render-rail" => {
                if let Some(p) = args.get(i + 1) {
                    rail_out = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--camera-rail" => {
                if let Some(p) = args.get(i + 1) {
                    camera_rail_path = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--render-simulation" => {
                if let Some(p) = args.get(i + 1) {
                    simulation_out = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--format" => {
                if let Some(s) = args.get(i + 1) {
                    format = VideoExportFormat::from_cli_str(s);
                    i += 1;
                }
            }
            "--preset" => {
                if let Some(slug) = args.get(i + 1) {
                    if let Some(k) = PresetKind::from_cli_slug(slug) {
                        preset = k;
                    }
                    i += 1;
                }
            }
            "--recipe" => {
                if let Some(p) = args.get(i + 1) {
                    recipe_path = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            "--pathtrace" => mode = StudioCaptureMode::PathTraced,
            "--studio" => mode = StudioCaptureMode::StudioShadows,
            "--interactive" => mode = StudioCaptureMode::Interactive,
            "--width" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    width = v.clamp(64, 3840);
                    i += 1;
                }
            }
            "--height" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    height = v.clamp(64, 2160);
                    i += 1;
                }
            }
            "--spp" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    spp = v.clamp(1, 256);
                    i += 1;
                }
            }
            "--frames" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    frames = v.clamp(2, 600);
                    i += 1;
                }
            }
            "--fps" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u16>().ok()) {
                    fps = v.clamp(1, 60);
                    i += 1;
                }
            }
            "--substeps" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    substeps = v.clamp(1, 500);
                    i += 1;
                }
            }
            "--orbit-deg" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    orbit_deg = v.clamp(-360.0, 360.0);
                    i += 1;
                }
            }
            "--cutaway-x" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    slice_x = v.clamp(0.05, 1.0);
                    i += 1;
                }
            }
            "--cut-all" => cut_housing_only = false,
            "--ball-and-stick" => ball_and_stick = true,
            "--light" => light_mode = true,
            "--no-clock" => burn_clock = false,
            "--clock" => burn_clock = true,
            "--clock-fs" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    clock_fs = Some(v.max(0.0));
                    i += 1;
                }
            }
            "--denoise" => denoiser = DenoiserMode::Neural,
            "--no-denoise" => denoiser = DenoiserMode::Off,
            "--denoiser-weights" => {
                if let Some(p) = args.get(i + 1) {
                    denoiser_weights = Some(PathBuf::from(p));
                    denoiser = DenoiserMode::Neural;
                    i += 1;
                }
            }
            "--cavity-ao" => {
                if let Some(val) = args.get(i + 1) {
                    cavity_ao = match val.to_ascii_lowercase().as_str() {
                        "neural" | "gpu" | "on" => CavityAoMode::Neural,
                        "classic" | "cpu" => CavityAoMode::ClassicCpu,
                        "off" | "none" => CavityAoMode::Off,
                        _ => cavity_ao,
                    };
                    i += 1;
                }
            }
            "--no-cavity-ao" => cavity_ao = CavityAoMode::ClassicCpu,
            "--cavity-ao-weights" => {
                if let Some(p) = args.get(i + 1) {
                    cavity_ao_weights = Some(PathBuf::from(p));
                    cavity_ao = CavityAoMode::Neural;
                    i += 1;
                }
            }
            "--charges" => {
                if let Some(val) = args.get(i + 1) {
                    if let Some(m) = eutactic_phys::PartialChargeMode::from_cli_str(val) {
                        charge_mode = m;
                    }
                    i += 1;
                }
            }
            "--no-polar-charges" => charge_mode = eutactic_phys::PartialChargeMode::Gasteiger,
            "--lens" => {
                if let Some(val) = args.get(i + 1) {
                    lens = match val.to_ascii_lowercase().as_str() {
                        "parts" | "subassembly" => crate::renderer::ViewportLens::Subassembly,
                        "clearance" => crate::renderer::ViewportLens::ClearanceMap,
                        "drc" => crate::renderer::ViewportLens::AtomicDrc,
                        "strain" => crate::renderer::ViewportLens::StrainEnergy,
                        "force" => crate::renderer::ViewportLens::ResidualForce,
                        "dfm" => crate::renderer::ViewportLens::AtomicDfm,
                        "charge" | "surface-charge" | "polar" => {
                            crate::renderer::ViewportLens::SurfaceCharge
                        }
                        _ => crate::renderer::ViewportLens::ElementCpk,
                    };
                    i += 1;
                }
            }
            "--palette" => {
                if let Some(val) = args.get(i + 1) {
                    if let Some(p) = eutactic_core::ElementPalette::from_cli_slug(val) {
                        element_palette = p;
                    }
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if still_out.is_none()
        && turntable_out.is_none()
        && rail_out.is_none()
        && simulation_out.is_none()
    {
        return None;
    }

    Some(HeadlessCaptureCli {
        still_out,
        turntable_out,
        rail_out,
        simulation_out,
        camera_rail_path,
        format,
        preset,
        recipe_path,
        mode,
        width,
        height,
        spp,
        frames,
        fps,
        substeps,
        orbit_deg,
        slice_x,
        cut_housing_only,
        ball_and_stick,
        light_mode,
        clock_fs,
        burn_clock,
        denoiser,
        denoiser_weights,
        cavity_ao,
        cavity_ao_weights,
        charge_mode,
        lens,
        element_palette,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_cli_format(
    out_path: &std::path::Path,
    explicit: Option<VideoExportFormat>,
) -> VideoExportFormat {
    if let Some(f) = explicit {
        return f;
    }
    match out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp4") => VideoExportFormat::Mp4Av1,
        Some("apng") => VideoExportFormat::Apng,
        _ => VideoExportFormat::PngSequence,
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ThreadWaker(std::thread::Thread);

#[cfg(not(target_arch = "wasm32"))]
impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
    let waker = std::task::Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(out) => return out,
            std::task::Poll::Pending => std::thread::park(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_capture(cli: HeadlessCaptureCli) -> Result<(), String> {
    let budget = BuildBudget::default();
    let (built, loaded_recipe, preset_params) = if let Some(ref rec_path) = cli.recipe_path {
        let rec = eutactic_cad::AssemblyRecipe::from_file(rec_path)
            .map_err(|e| format!("Failed loading recipe '{}': {e}", rec_path.display()))?;
        let b = eutactic_cad::build_recipe(&rec, &budget)
            .map_err(|e| format!("Failed building recipe: {e}"))?;
        (b, Some(rec), PresetParams::default_for(cli.preset))
    } else {
        let params = PresetParams::default_for(cli.preset);
        let b =
            build_preset(&params, &budget).map_err(|e| format!("Failed building preset: {e}"))?;
        (b, None, params)
    };

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("No GPU adapter available for headless capture: {e}"))?;
    let (device, queue) = block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("eutactic-headless-capture"),
        ..Default::default()
    }))
    .map_err(|e| format!("Failed requesting GPU device: {e}"))?;

    let (cap_w, cap_h) = even_video_dimensions(cli.width, cli.height);
    let mut renderer = AtomicRenderer::new(Arc::new(device), Arc::new(queue), cap_w, cap_h);
    if let Some(ref p) = cli.cavity_ao_weights {
        let w = CavityAoWeights::from_file(p)?;
        renderer.set_cavity_ao_weights(Some(w));
    }
    let custom_weights = match cli.denoiser_weights {
        Some(ref p) => Some(PathTraceDenoiserWeights::from_file(p)?),
        None => PathTraceDenoiserWeights::bundled(),
    };
    let settings = ViewportSettings {
        lens: cli.lens,
        element_palette: cli.element_palette,
        is_dark: !cli.light_mode,
        render_style: if cli.ball_and_stick {
            RenderStyle::BallAndStick
        } else {
            RenderStyle::SpaceFilling
        },
        slice_x: cli.slice_x,
        cut_housing_only: cli.cut_housing_only,
        studio_shadows: cli.mode == StudioCaptureMode::StudioShadows,
        pathtrace_denoiser: cli.denoiser,
        cavity_ao: cli.cavity_ao,
        ..ViewportSettings::default()
    };

    let zeros = vec![0.0_f32; built.assembly.atoms.len()];
    let charges_f32: Vec<f32> = if cli.lens == crate::renderer::ViewportLens::SurfaceCharge {
        eutactic_phys::compute_partial_charges(&built.assembly, cli.charge_mode, None)
            .into_iter()
            .map(|q| q as f32)
            .collect()
    } else {
        Vec::new()
    };
    renderer.upload_assembly(
        &built.assembly,
        SceneDiagnostics {
            drc: &built.drc,
            dfm: None,
            subbox_roles: None,
            dynamic_bonds: None,
            formed_bonds: None,
            broken_bonds: None,
            joint_drives: &[],
            approach_cone: None,
            transform_gizmo: None,
            chemistry_zone: None,
            closest_pair: None,
            freehand_ghost: None,
            shape_fill: None,
            per_atom_strain: &zeros,
            per_atom_force: &zeros,
            per_atom_drift_a: &zeros,
            per_atom_charge_e: &charges_f32,
            selected_atoms: &[],
            geometry_rev: 1,
            reuse_cached_ao: false,
        },
        settings,
        true,
    );

    if let Some(ref still_path) = cli.still_out {
        let t0 = web_time::Instant::now();
        let (fw, fh, mut rgba) = match cli.mode {
            StudioCaptureMode::PathTraced => {
                let scene = renderer.build_pathtrace_scene(settings);
                let cfg =
                    AtomicRenderer::pathtrace_config_for(settings, cli.width, cli.height, cli.spp);
                let (dev, q) = renderer.device_queue();
                StudioPathTracer::with_denoiser_weights(dev, q, custom_weights.clone())
                    .render_still_rgba(&scene, renderer.camera, cfg)?
            }
            StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => {
                renderer.capture_view_rgba_sized(settings, None, Some((cli.width, cli.height)))?
            }
        };
        if let Some(t_fs) = cli.clock_fs {
            stamp_simulation_clock_rgba(&mut rgba, fw, fh, t_fs, settings.is_dark);
        }
        let png = encode_rgba8_png(fw, fh, &rgba)?;
        ensure_parent_dir(still_path)?;
        std::fs::write(still_path, png)
            .map_err(|e| format!("Failed writing '{}': {e}", still_path.display()))?;
        eprintln!(
            "Rendered {}x{} {} still ({} atoms) in {:.1} ms -> {}",
            fw,
            fh,
            cli.mode.display_name(),
            built.assembly.atoms.len(),
            t0.elapsed().as_secs_f64() * 1_000.0,
            still_path.display()
        );
    }

    if let Some(ref out_path) = cli.turntable_out {
        let fmt = resolve_cli_format(out_path, cli.format);
        let base_cam = renderer.camera;
        let t0 = web_time::Instant::now();
        let pt_scene = if cli.mode == StudioCaptureMode::PathTraced {
            Some(renderer.build_pathtrace_scene(settings))
        } else {
            None
        };
        let pt_cfg = AtomicRenderer::pathtrace_config_for(settings, cap_w, cap_h, cli.spp);
        let (dev, q) = renderer.device_queue();
        let mut pt = StudioPathTracer::with_denoiser_weights(dev, q, custom_weights.clone());

        run_headless_sequence(
            out_path,
            fmt,
            "turntable",
            "frame",
            cap_w,
            cap_h,
            cli.frames,
            cli.fps,
            |f| {
                let mut cam = base_cam;
                cam.yaw =
                    base_cam.yaw + std::f32::consts::TAU * (f as f32) / (cli.frames.max(1) as f32);
                if let Some(ref scene) = pt_scene {
                    pt.render_still_rgba(scene, cam, pt_cfg)
                } else {
                    renderer.capture_view_rgba_sized(settings, Some(cam), Some((cap_w, cap_h)))
                }
            },
        )?;
        eprintln!(
            "Rendered {}-frame {}x{} {} turntable ({:?}) in {:.2}s -> {}",
            cli.frames,
            cap_w,
            cap_h,
            cli.mode.display_name(),
            fmt,
            t0.elapsed().as_secs_f64(),
            out_path.display()
        );
    }

    let loaded_camera_rail = match cli.camera_rail_path {
        Some(ref p) => Some(crate::camera_rail::load_camera_rail_file(p)?),
        None => None,
    };

    if let Some(ref out_path) = cli.rail_out {
        let Some(ref rail) = loaded_camera_rail else {
            return Err("--render-rail requires --camera-rail <rail.json>.".to_string());
        };
        let fmt = resolve_cli_format(out_path, cli.format);
        let base_cam = renderer.camera;
        let t0 = web_time::Instant::now();
        let pt_scene = if cli.mode == StudioCaptureMode::PathTraced {
            Some(renderer.build_pathtrace_scene(settings))
        } else {
            None
        };
        let pt_cfg = AtomicRenderer::pathtrace_config_for(settings, cap_w, cap_h, cli.spp);
        let (dev, q) = renderer.device_queue();
        let mut pt = StudioPathTracer::with_denoiser_weights(dev, q, custom_weights.clone());

        run_headless_sequence(
            out_path,
            fmt,
            "camera_rail",
            "rail",
            cap_w,
            cap_h,
            cli.frames,
            cli.fps,
            |f| {
                let cam =
                    crate::camera_rail::evaluate_camera_rail_frame(rail, base_cam, f, cli.frames);
                if let Some(ref scene) = pt_scene {
                    pt.render_still_rgba(scene, cam, pt_cfg)
                } else {
                    renderer.capture_view_rgba_sized(settings, Some(cam), Some((cap_w, cap_h)))
                }
            },
        )?;
        eprintln!(
            "Rendered {}-frame {}x{} {} camera rail ({} keyframes, {:?}) in {:.2}s -> {}",
            cli.frames,
            cap_w,
            cap_h,
            cli.mode.display_name(),
            rail.keyframes.len(),
            fmt,
            t0.elapsed().as_secs_f64(),
            out_path.display()
        );
    }

    if let Some(ref out_path) = cli.simulation_out {
        let fmt = resolve_cli_format(out_path, cli.format);
        let spec = if let Some(ref rec) = loaded_recipe {
            match eutactic_cad::compile_recipe_machine_for_assembly(rec, &built.assembly) {
                Ok(Some(s)) => s,
                Ok(None) => MachineSpec::from_assembly_mates(&built.assembly),
                Err(e) => return Err(format!("Failed compiling recipe [machine] section: {e}")),
            }
        } else {
            eutactic_cad::default_machine_spec_for_preset(&preset_params, &built.assembly)
        };
        let mut sim = MultibodySimulation::new_with_options(
            &built.assembly,
            spec,
            eutactic_phys::AtomicContactPotentialKind::AutoDelta,
            None,
            cli.charge_mode,
            None,
        )
        .map_err(|e| format!("Failed initializing multibody simulation: {e}"))?;
        let base_cam = renderer.camera;
        let t0 = web_time::Instant::now();
        let pt_cfg = AtomicRenderer::pathtrace_config_for(settings, cap_w, cap_h, cli.spp);
        let (dev, q) = renderer.device_queue();
        let mut pt = StudioPathTracer::with_denoiser_weights(dev, q, custom_weights.clone());

        run_headless_sequence(
            out_path,
            fmt,
            "simulation",
            "sim",
            cap_w,
            cap_h,
            cli.frames,
            cli.fps,
            |f| {
                if f > 0 {
                    let _ = sim.step_n(cli.substeps);
                }
                let transforms = sim.compute_part_transforms_f32();
                let fluid_sites = sim.fluid_site_spheres();
                let tel = sim.telemetry();
                renderer.update_part_transforms(&transforms);
                renderer.patch_fluid_sites(&fluid_sites, settings);

                let cam = if let Some(ref rail) = loaded_camera_rail {
                    crate::camera_rail::evaluate_camera_rail_frame(rail, base_cam, f, cli.frames)
                } else {
                    crate::capture_job::frame_camera(base_cam, f, cli.frames, cli.orbit_deg, false)
                };
                let (fw, fh, mut rgba) = if cli.mode == StudioCaptureMode::PathTraced {
                    let scene = renderer.build_pathtrace_scene(settings);
                    pt.render_still_rgba(&scene, cam, pt_cfg)?
                } else {
                    renderer.capture_view_rgba_sized(settings, Some(cam), Some((cap_w, cap_h)))?
                };
                if cli.burn_clock {
                    stamp_simulation_clock_rgba(
                        &mut rgba,
                        fw,
                        fh,
                        tel.time_ps * 1_000.0,
                        settings.is_dark,
                    );
                }
                Ok((fw, fh, rgba))
            },
        )?;
        eprintln!(
            "Rendered {}-frame {}x{} {} simulation ({:?}) in {:.2}s -> {}",
            cli.frames,
            cap_w,
            cap_h,
            cli.mode.display_name(),
            fmt,
            t0.elapsed().as_secs_f64(),
            out_path.display()
        );
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn run_headless_sequence<F>(
    out_path: &std::path::Path,
    fmt: VideoExportFormat,
    stem: &str,
    frame_prefix: &str,
    width: u32,
    height: u32,
    frames: u32,
    fps: u16,
    mut render_frame: F,
) -> Result<(), String>
where
    F: FnMut(u32) -> Result<(u32, u32, Vec<u8>), String>,
{
    match fmt {
        VideoExportFormat::Mp4Av1 => {
            let mut enc = Av1Mp4Encoder::new(width, height, fps)?;
            for f in 0..frames {
                let (fw, fh, rgba) = render_frame(f)?;
                enc.push_rgba_frame(&rgba, fw, fh)?;
            }
            let mp4 = enc.finish()?;
            let final_path = if out_path.is_dir() || out_path.extension().is_none() {
                std::fs::create_dir_all(out_path)
                    .map_err(|e| format!("Failed creating '{}': {e}", out_path.display()))?;
                out_path.join(format!("{stem}.mp4"))
            } else {
                ensure_parent_dir(out_path)?;
                out_path.to_path_buf()
            };
            std::fs::write(&final_path, mp4)
                .map_err(|e| format!("Failed writing '{}': {e}", final_path.display()))?;
        }
        VideoExportFormat::Apng => {
            let mut rgba_frames = Vec::with_capacity(frames as usize);
            let mut aw = width;
            let mut ah = height;
            for f in 0..frames {
                let (fw, fh, rgba) = render_frame(f)?;
                aw = fw;
                ah = fh;
                rgba_frames.push(rgba);
            }
            let apng = encode_rgba8_apng(aw, ah, &rgba_frames, fps)?;
            let final_path = if out_path.is_dir() || out_path.extension().is_none() {
                std::fs::create_dir_all(out_path)
                    .map_err(|e| format!("Failed creating '{}': {e}", out_path.display()))?;
                out_path.join(format!("{stem}.apng"))
            } else {
                ensure_parent_dir(out_path)?;
                out_path.to_path_buf()
            };
            std::fs::write(&final_path, apng)
                .map_err(|e| format!("Failed writing '{}': {e}", final_path.display()))?;
        }
        VideoExportFormat::PngSequence => {
            std::fs::create_dir_all(out_path)
                .map_err(|e| format!("Failed creating '{}': {e}", out_path.display()))?;
            let mut rgba_frames = Vec::with_capacity(frames as usize);
            let mut aw = width;
            let mut ah = height;
            for f in 0..frames {
                let (fw, fh, rgba) = render_frame(f)?;
                aw = fw;
                ah = fh;
                let png = encode_rgba8_png(fw, fh, &rgba)?;
                std::fs::write(out_path.join(format!("{frame_prefix}_{f:04}.png")), png)
                    .map_err(|e| format!("Failed writing frame {f}: {e}"))?;
                rgba_frames.push(rgba);
            }
            let apng = encode_rgba8_apng(aw, ah, &rgba_frames, fps)?;
            std::fs::write(out_path.join(format!("{stem}.apng")), apng)
                .map_err(|e| format!("Failed writing APNG summary: {e}"))?;
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_parent_dir(path: &std::path::Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
    }
    Ok(())
}

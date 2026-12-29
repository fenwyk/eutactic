//! Headless offscreen GPU CLI capture mode (`--render-still <out.png>` and
//! `--render-turntable <out_dir>`) for deterministic publication stills and 360° turntables
//! without opening a window.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use eutactic_cad::{PresetKind, PresetParams, build_preset};
#[cfg(not(target_arch = "wasm32"))]
use eutactic_core::BuildBudget;

#[cfg(not(target_arch = "wasm32"))]
use crate::clock_overlay::stamp_simulation_clock_rgba;
#[cfg(not(target_arch = "wasm32"))]
use crate::pathtracer::{StudioCaptureMode, StudioPathTracer};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{
    AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportSettings, encode_rgba8_apng,
    encode_rgba8_png,
};

#[cfg(not(target_arch = "wasm32"))]
struct HeadlessCaptureCli {
    still_out: Option<PathBuf>,
    turntable_dir: Option<PathBuf>,
    preset: PresetKind,
    recipe_path: Option<PathBuf>,
    mode: StudioCaptureMode,
    width: u32,
    height: u32,
    spp: u32,
    frames: u32,
    fps: u16,
    slice_x: f32,
    cut_housing_only: bool,
    ball_and_stick: bool,
    light_mode: bool,
    clock_fs: Option<f64>,
}

/// Checks `std::env::args()` for `--render-still` or `--render-turntable`.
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
    let mut turntable_dir = None;
    let mut preset = PresetKind::HeteroatomicBearing;
    let mut recipe_path = None;
    let mut mode = StudioCaptureMode::PathTraced;
    let mut width = 1600u32;
    let mut height = 1000u32;
    let mut spp = 32u32;
    let mut frames = 36u32;
    let mut fps = 24u16;
    let mut slice_x = 1.0f32;
    let mut cut_housing_only = true;
    let mut ball_and_stick = false;
    let mut light_mode = false;
    let mut clock_fs = None;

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
                    turntable_dir = Some(PathBuf::from(p));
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
                    frames = v.clamp(2, 180);
                    i += 1;
                }
            }
            "--fps" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u16>().ok()) {
                    fps = v.clamp(1, 60);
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
            "--clock-fs" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    clock_fs = Some(v.max(0.0));
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if still_out.is_none() && turntable_dir.is_none() {
        return None;
    }

    Some(HeadlessCaptureCli {
        still_out,
        turntable_dir,
        preset,
        recipe_path,
        mode,
        width,
        height,
        spp,
        frames,
        fps,
        slice_x,
        cut_housing_only,
        ball_and_stick,
        light_mode,
        clock_fs,
    })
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
    let built = if let Some(ref rec_path) = cli.recipe_path {
        let rec = eutactic_cad::AssemblyRecipe::from_file(rec_path)
            .map_err(|e| format!("Failed loading recipe '{}': {e}", rec_path.display()))?;
        eutactic_cad::build_recipe(&rec, &budget)
            .map_err(|e| format!("Failed building recipe: {e}"))?
    } else {
        let params = PresetParams::default_for(cli.preset);
        build_preset(&params, &budget).map_err(|e| format!("Failed building preset: {e}"))?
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

    let mut renderer =
        AtomicRenderer::new(Arc::new(device), Arc::new(queue), cli.width, cli.height);
    let settings = ViewportSettings {
        is_dark: !cli.light_mode,
        render_style: if cli.ball_and_stick {
            RenderStyle::BallAndStick
        } else {
            RenderStyle::SpaceFilling
        },
        slice_x: cli.slice_x,
        cut_housing_only: cli.cut_housing_only,
        studio_shadows: cli.mode == StudioCaptureMode::StudioShadows,
        ..ViewportSettings::default()
    };

    let zeros = vec![0.0_f32; built.assembly.atoms.len()];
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
            per_atom_strain: &zeros,
            per_atom_force: &zeros,
            per_atom_drift_a: &zeros,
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
                StudioPathTracer::new(dev, q).render_still_rgba(&scene, renderer.camera, cfg)?
            }
            StudioCaptureMode::StudioShadows | StudioCaptureMode::Interactive => {
                renderer.capture_view_rgba(settings, None)?
            }
        };
        if let Some(t_fs) = cli.clock_fs {
            stamp_simulation_clock_rgba(&mut rgba, fw, fh, t_fs, settings.is_dark);
        }
        let png = encode_rgba8_png(fw, fh, &rgba)?;
        if let Some(parent) = still_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(still_path, png)
            .map_err(|e| format!("Failed writing '{}': {e}", still_path.display()))?;
        eprintln!(
            "Rendered {}x{} {} still ({} atoms) in {:.1} ms -> {}",
            cli.width,
            cli.height,
            cli.mode.display_name(),
            built.assembly.atoms.len(),
            t0.elapsed().as_secs_f64() * 1_000.0,
            still_path.display()
        );
    }

    if let Some(ref dir) = cli.turntable_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("Failed creating '{}': {e}", dir.display()))?;
        let base_cam = renderer.camera;
        let t0 = web_time::Instant::now();
        let mut rgba_frames = Vec::with_capacity(cli.frames as usize);

        if cli.mode == StudioCaptureMode::PathTraced {
            let scene = renderer.build_pathtrace_scene(settings);
            let cfg =
                AtomicRenderer::pathtrace_config_for(settings, cli.width, cli.height, cli.spp);
            let (dev, q) = renderer.device_queue();
            let pt = StudioPathTracer::new(dev, q);
            for f in 0..cli.frames {
                let mut cam = base_cam;
                cam.yaw = base_cam.yaw + std::f32::consts::TAU * (f as f32) / (cli.frames as f32);
                let (fw, fh, rgba) = pt.render_still_rgba(&scene, cam, cfg)?;
                let png = encode_rgba8_png(fw, fh, &rgba)?;
                std::fs::write(dir.join(format!("frame_{f:04}.png")), png)
                    .map_err(|e| format!("Failed writing frame {f}: {e}"))?;
                rgba_frames.push(rgba);
            }
        } else {
            for f in 0..cli.frames {
                let mut cam = base_cam;
                cam.yaw = base_cam.yaw + std::f32::consts::TAU * (f as f32) / (cli.frames as f32);
                let (fw, fh, rgba) = renderer.capture_view_rgba(settings, Some(cam))?;
                let png = encode_rgba8_png(fw, fh, &rgba)?;
                std::fs::write(dir.join(format!("frame_{f:04}.png")), png)
                    .map_err(|e| format!("Failed writing frame {f}: {e}"))?;
                rgba_frames.push(rgba);
            }
        }
        let apng = encode_rgba8_apng(cli.width, cli.height, &rgba_frames, cli.fps)?;
        let apng_path = dir.join("turntable.apng");
        std::fs::write(&apng_path, apng)
            .map_err(|e| format!("Failed writing '{}': {e}", apng_path.display()))?;
        eprintln!(
            "Rendered {}-frame {}x{} {} turntable in {:.2}s -> {}",
            cli.frames,
            cli.width,
            cli.height,
            cli.mode.display_name(),
            t0.elapsed().as_secs_f64(),
            apng_path.display()
        );
    }

    Ok(())
}

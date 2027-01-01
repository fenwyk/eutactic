//! Headless RTX 5090 / GPU dataset generator for the `eutactic` WGSL studio path-tracer denoiser.
//!
//! Renders multi-preset, multi-style, dark/light, cutaway, and multi-angle scenes with
//! statistically independent power-of-two sample chunks (`1, 1, 2, 4, 8 spp` plus a `512 spp`
//! clean reference) and writes compact `.edat` IEEE-754 `f16` binary tensors to disk.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use eutactic_app::pathtracer::StudioPathTracer;
use eutactic_app::renderer::{
    AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportLens, ViewportSettings,
};
use eutactic_cad::{PresetKind, PresetParams, build_preset};
use eutactic_core::BuildBudget;

struct ThreadWaker(std::thread::Thread);

impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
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

/// Pure-safe IEEE-754 binary32 -> binary16 (round-to-nearest-even) conversion.
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite f16 instead of Inf
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut sub = (full_mant >> shift) as u16;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half_bit = 1u32 << (shift - 1);
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub = sub.saturating_add(1);
        }
        return sign | sub;
    }
    let mut h_exp = (half_exp as u16) << 10;
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 0x0400;
            if h_exp >= 0x7C00 {
                return sign | 0x7BFF;
            }
        }
    }
    sign | h_exp | h_mant
}

#[derive(Clone, Copy)]
struct ViewSpec {
    yaw_offset_deg: f32,
    pitch_rad: f32,
    dist_scale: f32,
    is_dark: bool,
    floor_enabled: bool,
    style: RenderStyle,
    lens: ViewportLens,
    slice_x: f32,
    cut_housing_only: bool,
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) & 0x00FF_FFFF;
    (bits as f32) / 16_777_216.0
}

fn make_views_for_preset(preset_idx: usize, count: usize, heldout: bool) -> Vec<ViewSpec> {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((preset_idx as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
    if heldout {
        rng ^= 0x94D0_49BB_1331_11EB;
    }
    let mut out = Vec::with_capacity(count);
    for v in 0..count {
        if v == 0 {
            // Canonical dark SpaceFilling hero view.
            out.push(ViewSpec {
                yaw_offset_deg: 0.0,
                pitch_rad: 0.42,
                dist_scale: 1.0,
                is_dark: true,
                floor_enabled: true,
                style: RenderStyle::SpaceFilling,
                lens: ViewportLens::ElementCpk,
                slice_x: 1.0,
                cut_housing_only: true,
            });
            continue;
        }
        if v == 1 {
            // Canonical light BallAndStick hero view.
            out.push(ViewSpec {
                yaw_offset_deg: 42.0,
                pitch_rad: 0.36,
                dist_scale: 0.92,
                is_dark: false,
                floor_enabled: true,
                style: RenderStyle::BallAndStick,
                lens: ViewportLens::ElementCpk,
                slice_x: 1.0,
                cut_housing_only: true,
            });
            continue;
        }
        let u_style = lcg(&mut rng);
        let style = if u_style < 0.52 {
            RenderStyle::SpaceFilling
        } else if u_style < 0.84 {
            RenderStyle::BallAndStick
        } else {
            RenderStyle::CovalentLattice
        };
        let is_dark = lcg(&mut rng) < 0.58;
        let floor_enabled = lcg(&mut rng) < 0.86;
        let u_cut = lcg(&mut rng);
        let (slice_x, cut_housing_only) = if u_cut < 0.68 {
            (1.0, true)
        } else {
            (0.42 + lcg(&mut rng) * 0.28, lcg(&mut rng) < 0.6)
        };
        let u_lens = lcg(&mut rng);
        let lens = if u_lens < 0.76 {
            ViewportLens::ElementCpk
        } else if u_lens < 0.90 {
            ViewportLens::Subassembly
        } else {
            ViewportLens::ClearanceMap
        };
        let yaw_offset_deg = lcg(&mut rng) * 360.0;
        let pitch_rad = 0.08 + lcg(&mut rng) * 1.12;
        let u_zoom = lcg(&mut rng);
        let dist_scale = if u_zoom < 0.28 {
            // Macro close-up
            0.46 + lcg(&mut rng) * 0.28
        } else if u_zoom < 0.78 {
            // Standard studio framing
            0.78 + lcg(&mut rng) * 0.42
        } else {
            // Wide bench shot (rich floor contact shadow)
            1.22 + lcg(&mut rng) * 0.55
        };
        out.push(ViewSpec {
            yaw_offset_deg,
            pitch_rad,
            dist_scale,
            is_dark,
            floor_enabled,
            style,
            lens,
            slice_x,
            cut_housing_only,
        });
    }
    out
}

fn write_edat(
    path: &Path,
    width: u32,
    height: u32,
    flags: u32,
    chunks: &[(u32, Vec<u16>)],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
    }
    let file =
        File::create(path).map_err(|e| format!("Failed creating '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(b"EDAT0001").map_err(|e| e.to_string())?;
    w.write_all(&width.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&height.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(chunks.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&flags.to_le_bytes())
        .map_err(|e| e.to_string())?;
    for (spp, data) in chunks {
        w.write_all(&spp.to_le_bytes()).map_err(|e| e.to_string())?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        w.write_all(bytes).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn pack_raw_chunk_f16(
    hdr_rgb: &[f32],
    gbuf_albedo_surface: &[f32],
    gbuf_normal_depth: &[f32],
    pixel_count: usize,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(pixel_count * 11);
    for i in 0..pixel_count {
        let h3 = i * 3;
        let g4 = i * 4;
        out.push(f32_to_f16_bits(hdr_rgb[h3]));
        out.push(f32_to_f16_bits(hdr_rgb[h3 + 1]));
        out.push(f32_to_f16_bits(hdr_rgb[h3 + 2]));
        out.push(f32_to_f16_bits(gbuf_albedo_surface[g4]));
        out.push(f32_to_f16_bits(gbuf_albedo_surface[g4 + 1]));
        out.push(f32_to_f16_bits(gbuf_albedo_surface[g4 + 2]));
        out.push(f32_to_f16_bits(gbuf_albedo_surface[g4 + 3]));
        out.push(f32_to_f16_bits(gbuf_normal_depth[g4]));
        out.push(f32_to_f16_bits(gbuf_normal_depth[g4 + 1]));
        out.push(f32_to_f16_bits(gbuf_normal_depth[g4 + 2]));
        out.push(f32_to_f16_bits(gbuf_normal_depth[g4 + 3]));
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir = PathBuf::from("training/data_denoise");
    let mut train_w = 512u32;
    let mut train_h = 320u32;
    let mut val_w = 800u32;
    let mut val_h = 500u32;
    let mut views_per_train = 14usize;
    let mut views_per_val = 8usize;
    let mut ref_spp = 512u32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                if let Some(p) = args.get(i + 1) {
                    out_dir = PathBuf::from(p);
                    i += 1;
                }
            }
            "--train-size" => {
                if let (Some(ws), Some(hs)) = (args.get(i + 1), args.get(i + 2)) {
                    train_w = ws.parse().unwrap_or(train_w);
                    train_h = hs.parse().unwrap_or(train_h);
                    i += 2;
                }
            }
            "--val-size" => {
                if let (Some(ws), Some(hs)) = (args.get(i + 1), args.get(i + 2)) {
                    val_w = ws.parse().unwrap_or(val_w);
                    val_h = hs.parse().unwrap_or(val_h);
                    i += 2;
                }
            }
            "--train-views" => {
                if let Some(v) = args.get(i + 1) {
                    views_per_train = v.parse().unwrap_or(views_per_train);
                    i += 1;
                }
            }
            "--val-views" => {
                if let Some(v) = args.get(i + 1) {
                    views_per_val = v.parse().unwrap_or(views_per_val);
                    i += 1;
                }
            }
            "--ref-spp" => {
                if let Some(v) = args.get(i + 1) {
                    ref_spp = v.parse().unwrap_or(ref_spp);
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("No GPU adapter found: {e}"))?;
    let info = adapter.get_info();
    eprintln!("GPU adapter: {} ({:?})", info.name, info.backend);
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("eutactic-denoise-dataset"),
        ..Default::default()
    }))
    .map_err(|e| format!("Failed requesting device: {e}"))?;
    let device = Arc::new(device);
    let queue = Arc::new(queue);
    let pt = StudioPathTracer::new(Arc::clone(&device), Arc::clone(&queue));

    // Strictly disjoint preset split: 11 train presets, 3 strictly held-out test presets.
    let train_presets: &[(&str, PresetKind)] = &[
        ("heteroatomic_bearing", PresetKind::HeteroatomicBearing),
        ("sleeve_bearing", PresetKind::SleeveBearing),
        ("telescoping_strut", PresetKind::TelescopingStrut),
        ("reactive_subbox", PresetKind::ReactiveSubbox),
        ("diamond_100_seed", PresetKind::Diamond100Seed),
        ("stewart_workstation", PresetKind::StewartWorkstation),
        ("pdk0_interlock", PresetKind::Pdk0Interlock),
        ("pdk1_rotary", PresetKind::Pdk1Rotary),
        ("flexure_hinge", PresetKind::FlexureHinge),
        ("orthogonal_gears", PresetKind::OrthogonalGears),
        ("concave_channel", PresetKind::ConcaveChannel),
    ];
    let heldout_presets: &[(&str, PresetKind)] = &[
        ("planetary_reducer", PresetKind::PlanetaryReducer),
        ("stewart_arm", PresetKind::StewartArm),
        ("involute_gear", PresetKind::InvoluteGear),
    ];

    // Disjoint power-of-two low-spp chunks + statistically independent clean reference.
    // On-the-fly combinations yield exact 1, 2, 3, 4, 6, 8, 12, 16 spp inputs.
    let chunk_plan: &[(u32, u32)] = &[
        (0, 1),          // 1 spp (a)
        (1, 1),          // 1 spp (b)
        (2, 2),          // 2 spp
        (4, 4),          // 4 spp
        (8, 8),          // 8 spp
        (1024, ref_spp), // independent high-spp clean reference
    ];

    let t_global = Instant::now();
    let budget = BuildBudget::default();

    let run_split = |split_name: &str,
                     presets: &[(&str, PresetKind)],
                     w: u32,
                     h: u32,
                     views_per: usize,
                     heldout: bool|
     -> Result<(), String> {
        let split_dir = out_dir.join(split_name);
        let mut renderer = AtomicRenderer::new(Arc::clone(&device), Arc::clone(&queue), w, h);
        let mut total_views = 0usize;

        for (p_idx, &(slug, kind)) in presets.iter().enumerate() {
            let t_p = Instant::now();
            let params = PresetParams::default_for(kind);
            let built = build_preset(&params, &budget)
                .map_err(|e| format!("Preset {slug} build failed: {e}"))?;
            let zeros = vec![0.0_f32; built.assembly.atoms.len()];
            let views = make_views_for_preset(p_idx, views_per, heldout);

            for (v_idx, spec) in views.iter().enumerate() {
                let out_path = split_dir.join(format!("{slug}_v{v_idx:02}.edat"));
                if out_path.exists() {
                    total_views += 1;
                    continue;
                }
                let settings = ViewportSettings {
                    is_dark: spec.is_dark,
                    render_style: spec.style,
                    lens: spec.lens,
                    slice_x: spec.slice_x,
                    cut_housing_only: spec.cut_housing_only,
                    ..ViewportSettings::default()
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
                        per_atom_charge_e: &[],
                        selected_atoms: &[],
                        geometry_rev: (p_idx as u64) * 100 + (v_idx as u64) + 1,
                        reuse_cached_ao: false,
                    },
                    settings,
                    true,
                );
                let mut cam = renderer.camera;
                cam.yaw += spec.yaw_offset_deg.to_radians();
                cam.pitch = spec.pitch_rad;
                cam.distance = (cam.distance * spec.dist_scale).max(5.0);

                let scene = renderer.build_pathtrace_scene(settings);
                let pixel_count = (w as usize) * (h as usize);
                let mut packed_chunks: Vec<(u32, Vec<u16>)> = Vec::with_capacity(chunk_plan.len());

                for &(offset, spp) in chunk_plan {
                    let mut cfg = AtomicRenderer::pathtrace_config_for(settings, w, h, spp);
                    cfg.floor_enabled = spec.floor_enabled;
                    cfg.samples_per_pass = spp.min(16);
                    let raw = pt
                        .render_raw_buffers(&scene, cam, cfg, offset)
                        .map_err(|e| format!("Render failed on {slug} v{v_idx}: {e}"))?;
                    packed_chunks.push((
                        spp,
                        pack_raw_chunk_f16(
                            &raw.hdr_rgb,
                            &raw.gbuf_albedo_surface,
                            &raw.gbuf_normal_depth,
                            pixel_count,
                        ),
                    ));
                }

                let flags = u32::from(spec.is_dark)
                    | (u32::from(spec.floor_enabled) << 1)
                    | ((spec.style as u32) << 2)
                    | ((spec.lens as u32) << 4);
                write_edat(&out_path, w, h, flags, &packed_chunks)?;
                total_views += 1;
            }

            eprintln!(
                "[{split_name}] {slug:<22} ({:>6} atoms) -> {} views @ {}x{} ({:.2}s)",
                built.assembly.atoms.len(),
                views.len(),
                w,
                h,
                t_p.elapsed().as_secs_f64()
            );
        }
        eprintln!(
            "[{split_name}] finished {total_views} views total in {:.1}s",
            t_global.elapsed().as_secs_f64()
        );
        Ok(())
    };

    run_split(
        "train",
        train_presets,
        train_w,
        train_h,
        views_per_train,
        false,
    )?;
    run_split(
        "heldout",
        heldout_presets,
        val_w,
        val_h,
        views_per_val,
        true,
    )?;
    eprintln!(
        "All dataset generation completed in {:.1}s -> {}",
        t_global.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

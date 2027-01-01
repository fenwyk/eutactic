//! On-demand progressive WGSL ray/path-traced studio still renderer (`F9` / `Render Studio Still…`).
//!
//! Builds a compact 3D uniform spatial acceleration grid from the active atomic scene and runs
//! multi-bounce Monte Carlo path tracing with soft area-light shadows, studio optical-bench
//! contact shadows, and ACES Filmic tone mapping directly on `wgpu 31` (native Metal/Vulkan/DX12
//! and browser WebGPU `wasm32`, zero external dependencies).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::camera::OrbitCamera;
use crate::pathtracer_denoiser::{DenoiserMode, GpuPathTraceDenoiser, PathTraceDenoiserWeights};

/// Embedded WGSL path-tracer compute shader (`cs_pathtrace`).
pub const PATHTRACER_WGSL: &str = include_str!("pathtracer.wgsl");

/// Standalone raw ACES Filmic tonemap compute shader (`2` storage buffers, used when denoising is Off).
pub const PATHTRACER_TONEMAP_WGSL: &str = r"
struct TonemapUniforms {
    dims: vec4<u32>, // x = width, y = height, z = out_row_stride_pixels, w = unused
}

@group(0) @binding(0) var<uniform> u: TonemapUniforms;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_pixels: array<u32>;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8, 1)
fn cs_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let pix_idx = gid.y * w + gid.x;
    let out_idx = gid.y * u.dims.z + gid.x;
    let acc = accum[pix_idx];
    let inv_n = 1.0 / max(acc.w, 1.0);
    let hdr = acc.rgb * inv_n * 1.05;
    let mapped = linear_to_srgb(aces_filmic(hdr));
    let r = u32(clamp(mapped.r * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(mapped.g * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(mapped.b * 255.0 + 0.5, 0.0, 255.0));
    out_pixels[out_idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
";

/// Resolution and sample-quality preset for studio still & turntable captures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StudioCaptureMode {
    /// Fast analytical ray-impostors (`Interactive` baseline, `60–120 fps`).
    Interactive,
    /// Analytical impostors + 2048² 9-tap PCF directional cast shadows + studio hemisphere fill.
    StudioShadows,
    /// Progressive multi-bounce WGSL path tracer (soft area shadows, GI, bench contact shadow).
    PathTraced,
}

impl StudioCaptureMode {
    /// Ordered list for UI selectors.
    pub const ALL: [Self; 3] = [Self::PathTraced, Self::StudioShadows, Self::Interactive];

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::PathTraced => "Path-Traced Studio (WGSL GI)",
            Self::StudioShadows => "Studio (Real-Time PCF Shadows)",
            Self::Interactive => "Interactive (Fast Impostors)",
        }
    }

    /// Converts a dropdown index into a [`StudioCaptureMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::StudioShadows,
            2 => Self::Interactive,
            _ => Self::PathTraced,
        }
    }
}

/// Configuration for a single progressive WGSL path-traced studio still render.
#[derive(Debug, Clone, Copy)]
pub struct PathTraceConfig {
    /// Output width in pixels (clamped to `64..=3840`).
    pub width: u32,
    /// Output height in pixels (clamped to `64..=2160`).
    pub height: u32,
    /// Total Monte Carlo samples per pixel (`8..=128`, default `32`).
    pub samples_per_pixel: u32,
    /// Samples accumulated per compute dispatch (`4` keeps every GPU pass `< 40 ms`).
    pub samples_per_pass: u32,
    /// Maximum path bounces (`1..=4`, default `2`).
    pub max_bounces: u32,
    /// Dark vs. light studio backdrop polarity.
    pub is_dark: bool,
    /// Linear RGB backdrop color matching the active theme.
    pub backdrop_linear_rgb: [f32; 3],
    /// Render subtle soft-shadow optical bench floor underneath the machine.
    pub floor_enabled: bool,
    /// Neural WGSL denoiser toggle (`Off` produces raw unbiased Monte Carlo radiance).
    pub denoiser: DenoiserMode,
}

impl Default for PathTraceConfig {
    fn default() -> Self {
        Self {
            width: 1600,
            height: 1000,
            samples_per_pixel: 32,
            samples_per_pass: 4,
            max_bounces: 2,
            is_dark: true,
            backdrop_linear_rgb: [0.005, 0.008, 0.013],
            floor_enabled: true,
            denoiser: if cfg!(feature = "bundled-denoiser") {
                DenoiserMode::Neural
            } else {
                DenoiserMode::Off
            },
        }
    }
}

/// World-space atomic sphere primitive uploaded to `pathtracer.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RtSphere {
    /// `xyz` = world center (`Å`), `w` = radius (`Å`).
    pub pos_r: [f32; 4],
    /// `xyz` = linear RGB albedo, `w` = roughness.
    pub color_rough: [f32; 4],
}

/// World-space covalent bond cylinder primitive uploaded to `pathtracer.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RtBond {
    /// `xyz` = start endpoint (`Å`), `w` = radius (`Å`).
    pub a_r: [f32; 4],
    /// `xyz` = end endpoint (`Å`), `w` = unused.
    pub b_pad: [f32; 4],
    /// `xyz` = linear RGB albedo, `w` = roughness.
    pub color_rough: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PtUniforms {
    cam_eye: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_forward: [f32; 4],
    grid_min: [f32; 4],
    grid_dims: [u32; 4],
    img_params: [u32; 4],
    scene_params: [f32; 4],
    backdrop_rgb: [f32; 4],
    out_params: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TonemapUniforms {
    dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<RtSphere>() == 32);
const _: () = assert!(std::mem::size_of::<RtBond>() == 48);
const _: () = assert!(std::mem::size_of::<PtUniforms>() == 160);
const _: () = assert!(std::mem::size_of::<TonemapUniforms>() == 16);

/// Raw averaged linear HDR radiance and analytical G-buffer readback from a path-traced pass
/// (used for offline denoiser dataset generation and GPU parity verification).
#[cfg(not(target_arch = "wasm32"))]
pub struct RawPathTraceBuffers {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Number of Monte Carlo samples accumulated.
    pub spp: u32,
    /// Averaged linear HDR radiance `[r, g, b]` per pixel (`width * height * 3`).
    pub hdr_rgb: Vec<f32>,
    /// Averaged primary linear albedo `[r, g, b]` and atom/bond surface mask (`width * height * 4`).
    pub gbuf_albedo_surface: Vec<f32>,
    /// Averaged camera-space normal `[nx, ny, nz]` and normalized linear depth (`width * height * 4`).
    pub gbuf_normal_depth: Vec<f32>,
}

/// Pre-built 3D uniform spatial grid ready for instant WGSL path-tracing (can be reused across
/// all frames of a 360° camera turntable with zero grid rebuild!).
pub struct PathTraceScene {
    /// World-space visible atomic spheres.
    pub spheres: Vec<RtSphere>,
    /// World-space visible covalent bonds.
    pub bonds: Vec<RtBond>,
    /// Minimum grid AABB corner (`Å`).
    pub grid_min: Vec3,
    /// Grid cell edge length (`Å`).
    pub cell_size: f32,
    /// Grid cell dimensions `(nx, ny, nz)`.
    pub grid_dims: [u32; 3],
    /// CSR `(start, count)` range per cell.
    pub cell_ranges: Vec<[u32; 2]>,
    /// Flattened primitive indices (`< spheres.len()` = sphere, `>= spheres.len()` = bond).
    pub cell_prims: Vec<u32>,
    /// Lowest world Z across all primitives (for studio optical-bench floor placement).
    pub floor_z: f32,
    /// Suggested optical-bench disk radius (`Å`).
    pub floor_radius: f32,
}

impl PathTraceScene {
    /// Builds a tightly bounded 3D uniform spatial acceleration grid from world-space spheres and bonds.
    #[must_use]
    pub fn build(spheres: Vec<RtSphere>, bonds: Vec<RtBond>) -> Self {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);

        for s in &spheres {
            let p = Vec3::new(s.pos_r[0], s.pos_r[1], s.pos_r[2]);
            let r = Vec3::splat(s.pos_r[3].max(0.05));
            bmin = bmin.min(p - r);
            bmax = bmax.max(p + r);
        }
        for b in &bonds {
            let pa = Vec3::new(b.a_r[0], b.a_r[1], b.a_r[2]);
            let pb = Vec3::new(b.b_pad[0], b.b_pad[1], b.b_pad[2]);
            let r = Vec3::splat(b.a_r[3].max(0.05));
            bmin = bmin.min(pa - r).min(pb - r);
            bmax = bmax.max(pa + r).max(pb + r);
        }

        if !bmin.is_finite() || !bmax.is_finite() {
            bmin = Vec3::splat(-10.0);
            bmax = Vec3::splat(10.0);
        }

        let floor_z = bmin.z - 0.12;
        let pad = Vec3::splat(0.35);
        bmin -= pad;
        bmax += pad;
        let span = (bmax - bmin).max(Vec3::splat(2.0));
        let floor_radius = (span.x.max(span.y) * 1.45).max(18.0);

        // Choose uniform cell size keeping total cells <= 96,000 and max axis <= 64.
        let max_axis = span.x.max(span.y).max(span.z);
        let mut cell_size = (max_axis / 48.0).clamp(2.4, 8.0);
        let mut nx = ((span.x / cell_size).ceil() as u32).clamp(1, 64);
        let mut ny = ((span.y / cell_size).ceil() as u32).clamp(1, 64);
        let mut nz = ((span.z / cell_size).ceil() as u32).clamp(1, 64);
        while u64::from(nx) * u64::from(ny) * u64::from(nz) > 96_000 {
            cell_size *= 1.15;
            nx = ((span.x / cell_size).ceil() as u32).clamp(1, 64);
            ny = ((span.y / cell_size).ceil() as u32).clamp(1, 64);
            nz = ((span.z / cell_size).ceil() as u32).clamp(1, 64);
        }

        let total_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let mut counts = vec![0u32; total_cells];
        let inv_cell = 1.0 / cell_size;

        let cell_bounds = |pmin: Vec3, pmax: Vec3| -> (usize, usize, usize, usize, usize, usize) {
            let min_c = ((pmin - bmin) * inv_cell).floor();
            let max_c = ((pmax - bmin) * inv_cell).floor();
            let x0 = (min_c.x as i32).clamp(0, (nx as i32) - 1) as usize;
            let y0 = (min_c.y as i32).clamp(0, (ny as i32) - 1) as usize;
            let z0 = (min_c.z as i32).clamp(0, (nz as i32) - 1) as usize;
            let x1 = (max_c.x as i32).clamp(0, (nx as i32) - 1) as usize;
            let y1 = (max_c.y as i32).clamp(0, (ny as i32) - 1) as usize;
            let z1 = (max_c.z as i32).clamp(0, (nz as i32) - 1) as usize;
            (x0, x1, y0, y1, z0, z1)
        };

        let nx_u = nx as usize;
        let ny_u = ny as usize;

        for s in &spheres {
            let p = Vec3::new(s.pos_r[0], s.pos_r[1], s.pos_r[2]);
            let r = Vec3::splat(s.pos_r[3]);
            let (x0, x1, y0, y1, z0, z1) = cell_bounds(p - r, p + r);
            for z in z0..=z1 {
                for y in y0..=y1 {
                    let row = (z * ny_u + y) * nx_u;
                    for x in x0..=x1 {
                        counts[row + x] = counts[row + x].saturating_add(1);
                    }
                }
            }
        }
        for b in &bonds {
            let pa = Vec3::new(b.a_r[0], b.a_r[1], b.a_r[2]);
            let pb = Vec3::new(b.b_pad[0], b.b_pad[1], b.b_pad[2]);
            let r = Vec3::splat(b.a_r[3]);
            let (x0, x1, y0, y1, z0, z1) = cell_bounds(pa.min(pb) - r, pa.max(pb) + r);
            for z in z0..=z1 {
                for y in y0..=y1 {
                    let row = (z * ny_u + y) * nx_u;
                    for x in x0..=x1 {
                        counts[row + x] = counts[row + x].saturating_add(1);
                    }
                }
            }
        }

        let mut cell_ranges = Vec::with_capacity(total_cells);
        let mut cursor = 0u32;
        for &c in &counts {
            cell_ranges.push([cursor, c]);
            cursor = cursor.saturating_add(c);
        }

        let mut cell_prims = vec![0u32; (cursor as usize).max(1)];
        let mut write_cursor: Vec<u32> = cell_ranges.iter().map(|r| r[0]).collect();

        for (idx, s) in spheres.iter().enumerate() {
            let pid = idx as u32;
            let p = Vec3::new(s.pos_r[0], s.pos_r[1], s.pos_r[2]);
            let r = Vec3::splat(s.pos_r[3]);
            let (x0, x1, y0, y1, z0, z1) = cell_bounds(p - r, p + r);
            for z in z0..=z1 {
                for y in y0..=y1 {
                    let row = (z * ny_u + y) * nx_u;
                    for x in x0..=x1 {
                        let ci = row + x;
                        let dst = write_cursor[ci] as usize;
                        if let Some(slot) = cell_prims.get_mut(dst) {
                            *slot = pid;
                        }
                        write_cursor[ci] = write_cursor[ci].saturating_add(1);
                    }
                }
            }
        }
        let sphere_base = spheres.len() as u32;
        for (idx, b) in bonds.iter().enumerate() {
            let pid = sphere_base + (idx as u32);
            let pa = Vec3::new(b.a_r[0], b.a_r[1], b.a_r[2]);
            let pb = Vec3::new(b.b_pad[0], b.b_pad[1], b.b_pad[2]);
            let r = Vec3::splat(b.a_r[3]);
            let (x0, x1, y0, y1, z0, z1) = cell_bounds(pa.min(pb) - r, pa.max(pb) + r);
            for z in z0..=z1 {
                for y in y0..=y1 {
                    let row = (z * ny_u + y) * nx_u;
                    for x in x0..=x1 {
                        let ci = row + x;
                        let dst = write_cursor[ci] as usize;
                        if let Some(slot) = cell_prims.get_mut(dst) {
                            *slot = pid;
                        }
                        write_cursor[ci] = write_cursor[ci].saturating_add(1);
                    }
                }
            }
        }

        Self {
            spheres,
            bonds,
            grid_min: bmin,
            cell_size,
            grid_dims: [nx, ny, nz],
            cell_ranges,
            cell_prims,
            floor_z,
            floor_radius,
        }
    }
}

struct CachedGpuScene {
    scene_key: u64,
    grid_min: Vec3,
    cell_size: f32,
    grid_dims: [u32; 3],
    sphere_count: u32,
    floor_z: f32,
    floor_radius: f32,
    sphere_buf: wgpu::Buffer,
    bond_buf: wgpu::Buffer,
    range_buf: wgpu::Buffer,
    prim_buf: wgpu::Buffer,
}

struct LiveAccumTargets {
    width: u32,
    height: u32,
    out_stride_pixels: u32,
    uniform_buf: wgpu::Buffer,
    tm_uniform_buf: wgpu::Buffer,
    accum_buf: wgpu::Buffer,
    gbuf_albedo: wgpu::Buffer,
    gbuf_normal: wgpu::Buffer,
    out_buf: wgpu::Buffer,
}

/// Shared-device `wgpu 31` progressive WGSL studio path-tracer (lazy-compiled on first use)
/// with optional real-time neural denoising and zero-readback live viewport streaming.
pub struct StudioPathTracer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    trace_bgl: wgpu::BindGroupLayout,
    tonemap_bgl: wgpu::BindGroupLayout,
    trace_pipeline: wgpu::ComputePipeline,
    tonemap_pipeline: wgpu::ComputePipeline,
    denoiser_weights: Option<PathTraceDenoiserWeights>,
    denoiser_gpu: Option<GpuPathTraceDenoiser>,
    live_scene: Option<CachedGpuScene>,
    live_targets: Option<LiveAccumTargets>,
}

impl StudioPathTracer {
    /// Compiles the progressive path-tracer compute pipelines on `device`, loading bundled
    /// denoiser weights when compiled with the `bundled-denoiser` feature.
    #[must_use]
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self::with_denoiser_weights(device, queue, PathTraceDenoiserWeights::bundled())
    }

    /// Compiles the path-tracer pipelines with an explicit optional denoiser weight pack.
    #[must_use]
    pub fn with_denoiser_weights(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        denoiser_weights: Option<PathTraceDenoiserWeights>,
    ) -> Self {
        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-pathtracer-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PATHTRACER_WGSL.into()),
        });
        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-pathtracer-tonemap-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PATHTRACER_TONEMAP_WGSL.into()),
        });

        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-pt-trace-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-pt-tonemap-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });

        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-pt-trace-pl"),
            bind_group_layouts: &[Some(&trace_bgl)],
            immediate_size: 0,
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-pt-tonemap-pl"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-pt-trace"),
            layout: Some(&trace_pl),
            module: &trace_shader,
            entry_point: Some("cs_pathtrace"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let tonemap_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-pt-tonemap"),
            layout: Some(&tonemap_pl),
            module: &tonemap_shader,
            entry_point: Some("cs_tonemap"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            device,
            queue,
            trace_bgl,
            tonemap_bgl,
            trace_pipeline,
            tonemap_pipeline,
            denoiser_weights,
            denoiser_gpu: None,
            live_scene: None,
            live_targets: None,
        }
    }

    /// Returns `true` if denoiser weights are loaded and ready for `DenoiserMode::Neural`.
    #[must_use]
    pub fn has_denoiser(&self) -> bool {
        self.denoiser_weights.is_some()
    }

    /// Replaces the loaded denoiser weights (e.g., from `--denoiser-weights <path>`).
    pub fn set_denoiser_weights(&mut self, weights: Option<PathTraceDenoiserWeights>) {
        self.denoiser_weights = weights;
        self.denoiser_gpu = None;
    }

    fn ensure_denoiser_gpu(&mut self) -> Option<&mut GpuPathTraceDenoiser> {
        if self.denoiser_gpu.is_none()
            && let Some(ref weights) = self.denoiser_weights
        {
            self.denoiser_gpu = Some(GpuPathTraceDenoiser::new(
                Arc::clone(&self.device),
                Arc::clone(&self.queue),
                weights,
            ));
        }
        self.denoiser_gpu.as_mut()
    }

    /// Uploads or refreshes the cached GPU spatial grid used by live progressive viewport tracing.
    pub fn upload_live_scene(&mut self, scene: &PathTraceScene, scene_key: u64) {
        if self
            .live_scene
            .as_ref()
            .is_some_and(|s| s.scene_key == scene_key)
        {
            return;
        }
        let dummy_sphere = [RtSphere::zeroed()];
        let sphere_slice: &[RtSphere] = if scene.spheres.is_empty() {
            &dummy_sphere
        } else {
            &scene.spheres
        };
        let dummy_bond = [RtBond::zeroed()];
        let bond_slice: &[RtBond] = if scene.bonds.is_empty() {
            &dummy_bond
        } else {
            &scene.bonds
        };
        self.live_scene = Some(CachedGpuScene {
            scene_key,
            grid_min: scene.grid_min,
            cell_size: scene.cell_size,
            grid_dims: scene.grid_dims,
            sphere_count: scene.spheres.len() as u32,
            floor_z: scene.floor_z,
            floor_radius: scene.floor_radius,
            sphere_buf: upload_storage_ro(
                &self.device,
                &self.queue,
                "eutactic-pt-live-spheres",
                bytemuck::cast_slice(sphere_slice),
            ),
            bond_buf: upload_storage_ro(
                &self.device,
                &self.queue,
                "eutactic-pt-live-bonds",
                bytemuck::cast_slice(bond_slice),
            ),
            range_buf: upload_storage_ro(
                &self.device,
                &self.queue,
                "eutactic-pt-live-ranges",
                bytemuck::cast_slice(&scene.cell_ranges),
            ),
            prim_buf: upload_storage_ro(
                &self.device,
                &self.queue,
                "eutactic-pt-live-prims",
                bytemuck::cast_slice(&scene.cell_prims),
            ),
        });
    }

    /// Traces one progressive sample chunk for the live interactive viewport, optionally runs the
    /// WGSL neural denoiser, and copies sRGB `RGBA8` pixels directly into `target_texture` with
    /// zero CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn step_live_to_texture(
        &mut self,
        camera: OrbitCamera,
        config: PathTraceConfig,
        target_texture: &wgpu::Texture,
        reset_accum: bool,
        sample_offset: u32,
        chunk_spp: u32,
    ) -> Option<wgpu::CommandBuffer> {
        let tex_size = target_texture.size();
        if tex_size.width == 0 || tex_size.height == 0 {
            return None;
        }
        let w = config.width.clamp(1, 3840).min(tex_size.width);
        let h = config.height.clamp(1, 2160).min(tex_size.height);
        let out_stride_pixels = w.div_ceil(64) * 64; // 256-byte row alignment for copy_buffer_to_texture

        let limits = self.device.limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let buf_bytes = u64::from(w) * u64::from(h) * 16;
        let out_bytes = u64::from(out_stride_pixels) * u64::from(h) * 4;
        if buf_bytes > max_binding || out_bytes > max_binding {
            return None;
        }

        let needs_targets = self
            .live_targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if needs_targets {
            self.live_targets = Some(LiveAccumTargets {
                width: w,
                height: h,
                out_stride_pixels,
                uniform_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-uniforms"),
                    size: std::mem::size_of::<PtUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                tm_uniform_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-tm-uniforms"),
                    size: std::mem::size_of::<TonemapUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                accum_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-accum"),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                gbuf_albedo: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-gbuf-alb"),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                gbuf_normal: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-gbuf-nrm"),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                out_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("eutactic-pt-live-out"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
            });
        }

        let use_denoiser =
            config.denoiser == DenoiserMode::Neural && self.denoiser_weights.is_some();
        if use_denoiser {
            let _ = self.ensure_denoiser_gpu();
        }

        let scene = self.live_scene.as_ref()?;
        let targets = self.live_targets.as_ref()?;

        let eye = camera.eye();
        let (right, up, forward) = camera.basis();
        let aspect = (w as f32) / (h.max(1) as f32);
        let tan_half_fov = (camera.fov_y * 0.5).tan();
        let grid_extent = Vec3::new(
            scene.grid_dims[0] as f32,
            scene.grid_dims[1] as f32,
            scene.grid_dims[2] as f32,
        ) * scene.cell_size;
        let grid_center = scene.grid_min + grid_extent * 0.5;
        let cam_dist = (eye - grid_center).length().max(1.0);

        let uniforms = PtUniforms {
            cam_eye: [eye.x, eye.y, eye.z, tan_half_fov],
            cam_right: [right.x, right.y, right.z, aspect],
            cam_up: [up.x, up.y, up.z, scene.floor_z],
            cam_forward: [forward.x, forward.y, forward.z, scene.floor_radius],
            grid_min: [
                scene.grid_min.x,
                scene.grid_min.y,
                scene.grid_min.z,
                scene.cell_size,
            ],
            grid_dims: [
                scene.grid_dims[0],
                scene.grid_dims[1],
                scene.grid_dims[2],
                scene.sphere_count,
            ],
            img_params: [w, h, sample_offset, chunk_spp.clamp(1, 16)],
            scene_params: [
                if config.is_dark { 1.0 } else { 0.0 },
                if config.floor_enabled { 1.0 } else { 0.0 },
                if config.is_dark { 2.15 } else { 1.95 },
                config.max_bounces.clamp(1, 4) as f32,
            ],
            backdrop_rgb: [
                config.backdrop_linear_rgb[0],
                config.backdrop_linear_rgb[1],
                config.backdrop_linear_rgb[2],
                cam_dist,
            ],
            out_params: [targets.out_stride_pixels, u32::from(reset_accum), 0, 0],
        };
        self.queue
            .write_buffer(&targets.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let trace_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-pt-live-trace-bg"),
            layout: &self.trace_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: targets.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.sphere_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.bond_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.range_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.prim_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: targets.accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: targets.gbuf_albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: targets.gbuf_normal.as_entire_binding(),
                },
            ],
        });

        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-pt-live-enc"),
            });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-pt-live-trace"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.trace_pipeline);
            cpass.set_bind_group(0, &trace_bg, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if use_denoiser
            && let Some(den) = self.denoiser_gpu.as_mut()
            && let Some(targets) = self.live_targets.as_ref()
        {
            den.encode_denoise_to_pixels(
                &mut enc,
                &targets.accum_buf,
                &targets.gbuf_albedo,
                &targets.gbuf_normal,
                &targets.out_buf,
                w,
                h,
                targets.out_stride_pixels,
            );
        } else if let Some(targets) = self.live_targets.as_ref() {
            let tm_u = TonemapUniforms {
                dims: [w, h, targets.out_stride_pixels, 0],
            };
            self.queue
                .write_buffer(&targets.tm_uniform_buf, 0, bytemuck::bytes_of(&tm_u));
            let tm_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eutactic-pt-live-tm-bg"),
                layout: &self.tonemap_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: targets.tm_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: targets.accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: targets.out_buf.as_entire_binding(),
                    },
                ],
            });
            let mut tpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-pt-live-tonemap"),
                timestamp_writes: None,
            });
            tpass.set_pipeline(&self.tonemap_pipeline);
            tpass.set_bind_group(0, &tm_bg, &[]);
            tpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if let Some(targets) = self.live_targets.as_ref() {
            enc.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &targets.out_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(targets.out_stride_pixels * 4),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }

        Some(enc.finish())
    }

    fn dispatch_trace_buffers(
        &self,
        scene: &PathTraceScene,
        camera: OrbitCamera,
        config: PathTraceConfig,
        initial_sample_offset: u32,
        accum_usage: wgpu::BufferUsages,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, u32, u32, u32), String> {
        let w = config.width.clamp(64, 3840);
        let h = config.height.clamp(64, 2160);
        let total_spp = config.samples_per_pixel.clamp(1, 2048);
        let pass_spp = config.samples_per_pass.clamp(1, 32);
        let buf_bytes = u64::from(w) * u64::from(h) * 16;
        let limits = self.device.limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if buf_bytes > max_binding {
            return Err(format!(
                "Path-tracer target {w}x{h} requires {buf_bytes} B per accumulation buffer, \
                 exceeding GPU storage buffer binding limit ({max_binding} B)."
            ));
        }

        let dummy_sphere = [RtSphere::zeroed()];
        let sphere_slice: &[RtSphere] = if scene.spheres.is_empty() {
            &dummy_sphere
        } else {
            &scene.spheres
        };
        let dummy_bond = [RtBond::zeroed()];
        let bond_slice: &[RtBond] = if scene.bonds.is_empty() {
            &dummy_bond
        } else {
            &scene.bonds
        };

        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-uniforms"),
            size: std::mem::size_of::<PtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sphere_buf = upload_storage_ro(
            &self.device,
            &self.queue,
            "eutactic-pt-spheres",
            bytemuck::cast_slice(sphere_slice),
        );
        let bond_buf = upload_storage_ro(
            &self.device,
            &self.queue,
            "eutactic-pt-bonds",
            bytemuck::cast_slice(bond_slice),
        );
        let range_buf = upload_storage_ro(
            &self.device,
            &self.queue,
            "eutactic-pt-ranges",
            bytemuck::cast_slice(&scene.cell_ranges),
        );
        let prim_buf = upload_storage_ro(
            &self.device,
            &self.queue,
            "eutactic-pt-prims",
            bytemuck::cast_slice(&scene.cell_prims),
        );
        let accum_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-accum"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | accum_usage,
            mapped_at_creation: false,
        });
        let gbuf_albedo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-gbuf-albedo"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | accum_usage,
            mapped_at_creation: false,
        });
        let gbuf_normal = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-gbuf-normal"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | accum_usage,
            mapped_at_creation: false,
        });

        let trace_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-pt-trace-bg"),
            layout: &self.trace_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sphere_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bond_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: range_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: prim_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gbuf_albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: gbuf_normal.as_entire_binding(),
                },
            ],
        });

        let eye = camera.eye();
        let (right, up, forward) = camera.basis();
        let aspect = (w as f32) / (h.max(1) as f32);
        let tan_half_fov = (camera.fov_y * 0.5).tan();
        let grid_extent = Vec3::new(
            scene.grid_dims[0] as f32,
            scene.grid_dims[1] as f32,
            scene.grid_dims[2] as f32,
        ) * scene.cell_size;
        let grid_center = scene.grid_min + grid_extent * 0.5;
        let cam_dist = (eye - grid_center).length().max(1.0);
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);

        let mut done_spp = 0u32;
        while done_spp < total_spp {
            let chunk = (total_spp - done_spp).min(pass_spp);
            let uniforms = PtUniforms {
                cam_eye: [eye.x, eye.y, eye.z, tan_half_fov],
                cam_right: [right.x, right.y, right.z, aspect],
                cam_up: [up.x, up.y, up.z, scene.floor_z],
                cam_forward: [forward.x, forward.y, forward.z, scene.floor_radius],
                grid_min: [
                    scene.grid_min.x,
                    scene.grid_min.y,
                    scene.grid_min.z,
                    scene.cell_size,
                ],
                grid_dims: [
                    scene.grid_dims[0],
                    scene.grid_dims[1],
                    scene.grid_dims[2],
                    scene.spheres.len() as u32,
                ],
                img_params: [w, h, initial_sample_offset + done_spp, chunk],
                scene_params: [
                    if config.is_dark { 1.0 } else { 0.0 },
                    if config.floor_enabled { 1.0 } else { 0.0 },
                    if config.is_dark { 2.15 } else { 1.95 },
                    config.max_bounces.clamp(1, 4) as f32,
                ],
                backdrop_rgb: [
                    config.backdrop_linear_rgb[0],
                    config.backdrop_linear_rgb[1],
                    config.backdrop_linear_rgb[2],
                    cam_dist,
                ],
                out_params: [w, u32::from(done_spp == 0), 0, 0],
            };
            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("eutactic-pt-pass"),
                });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("eutactic-pt-trace-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.trace_pipeline);
                cpass.set_bind_group(0, &trace_bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            done_spp += chunk;
            self.queue.submit([enc.finish()]);
        }

        Ok((accum_buf, gbuf_albedo, gbuf_normal, w, h, total_spp))
    }

    fn dispatch_and_stage(
        &mut self,
        scene: &PathTraceScene,
        camera: OrbitCamera,
        config: PathTraceConfig,
    ) -> Result<(wgpu::Buffer, u32, u32), String> {
        let (accum_buf, gbuf_albedo, gbuf_normal, w, h, _total_spp) =
            self.dispatch_trace_buffers(scene, camera, config, 0, wgpu::BufferUsages::empty())?;
        let pixel_count = (w as usize) * (h as usize);
        let out_bytes = (pixel_count * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let use_denoiser =
            config.denoiser == DenoiserMode::Neural && self.denoiser_weights.is_some();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-pt-post-enc"),
            });

        if use_denoiser && let Some(den) = self.ensure_denoiser_gpu() {
            den.encode_denoise_to_pixels(
                &mut enc,
                &accum_buf,
                &gbuf_albedo,
                &gbuf_normal,
                &out_buf,
                w,
                h,
                w,
            );
        } else {
            let tm_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("eutactic-pt-tm-uniforms"),
                size: std::mem::size_of::<TonemapUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let tm_u = TonemapUniforms { dims: [w, h, w, 0] };
            self.queue
                .write_buffer(&tm_uniform_buf, 0, bytemuck::bytes_of(&tm_u));

            let tm_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eutactic-pt-tm-bg"),
                layout: &self.tonemap_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tm_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

            let wg_x = w.div_ceil(8);
            let wg_y = h.div_ceil(8);
            let mut tpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eutactic-pt-tonemap-pass"),
                timestamp_writes: None,
            });
            tpass.set_pipeline(&self.tonemap_pipeline);
            tpass.set_bind_group(0, &tm_bg, &[]);
            tpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        self.queue.submit([enc.finish()]);

        Ok((staging, w, h))
    }

    /// Synchronously renders averaged linear HDR radiance and primary analytical G-buffers
    /// starting at `sample_offset` (native desktop GPU; used for dataset generation and parity tests).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_raw_buffers(
        &self,
        scene: &PathTraceScene,
        camera: OrbitCamera,
        config: PathTraceConfig,
        sample_offset: u32,
    ) -> Result<RawPathTraceBuffers, String> {
        let (accum_buf, gbuf_albedo, gbuf_normal, w, h, total_spp) = self.dispatch_trace_buffers(
            scene,
            camera,
            config,
            sample_offset,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let pixel_count = (w as usize) * (h as usize);
        let buf_bytes = (pixel_count * 16) as u64;
        let st_acc = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-stage-acc"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_alb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-stage-alb"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_nrm = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-pt-stage-nrm"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-pt-raw-copy"),
            });
        enc.copy_buffer_to_buffer(&accum_buf, 0, &st_acc, 0, buf_bytes);
        enc.copy_buffer_to_buffer(&gbuf_albedo, 0, &st_alb, 0, buf_bytes);
        enc.copy_buffer_to_buffer(&gbuf_normal, 0, &st_nrm, 0, buf_bytes);
        self.queue.submit([enc.finish()]);

        let read_vec4 = |staging: &wgpu::Buffer| -> Result<Vec<[f32; 4]>, String> {
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| "Raw path-tracer readback channel closed.".to_string())?
                .map_err(|e| format!("Raw path-tracer readback map failed: {e}"))?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("Raw path-tracer readback range failed: {e}"))?;
            let out: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            staging.unmap();
            Ok(out)
        };

        let acc_v = read_vec4(&st_acc)?;
        let alb_v = read_vec4(&st_alb)?;
        let nrm_v = read_vec4(&st_nrm)?;

        let mut hdr_rgb = Vec::with_capacity(pixel_count * 3);
        let mut gbuf_albedo_surface = Vec::with_capacity(pixel_count * 4);
        let mut gbuf_normal_depth = Vec::with_capacity(pixel_count * 4);

        for i in 0..pixel_count {
            let a = acc_v[i];
            let inv_n = 1.0 / a[3].max(1.0);
            hdr_rgb.push(a[0] * inv_n);
            hdr_rgb.push(a[1] * inv_n);
            hdr_rgb.push(a[2] * inv_n);

            let g0 = alb_v[i];
            gbuf_albedo_surface.push(g0[0] * inv_n);
            gbuf_albedo_surface.push(g0[1] * inv_n);
            gbuf_albedo_surface.push(g0[2] * inv_n);
            gbuf_albedo_surface.push(g0[3] * inv_n);

            let g1 = nrm_v[i];
            gbuf_normal_depth.push(g1[0] * inv_n);
            gbuf_normal_depth.push(g1[1] * inv_n);
            gbuf_normal_depth.push(g1[2] * inv_n);
            gbuf_normal_depth.push(g1[3] * inv_n);
        }

        Ok(RawPathTraceBuffers {
            width: w,
            height: h,
            spp: total_spp,
            hdr_rgb,
            gbuf_albedo_surface,
            gbuf_normal_depth,
        })
    }

    /// Synchronously renders a progressive path-traced studio still on native desktop GPU,
    /// returning `(width, height, rgba8_bytes)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_still_rgba(
        &mut self,
        scene: &PathTraceScene,
        camera: OrbitCamera,
        config: PathTraceConfig,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (staging, w, h) = self.dispatch_and_stage(scene, camera, config)?;
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "Studio path-tracer readback channel closed.".to_string())?
            .map_err(|e| format!("Studio path-tracer readback map failed: {e}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Studio path-tracer readback range failed: {e}"))?;
        let rgba = mapped.to_vec();
        drop(mapped);
        staging.unmap();
        Ok((w, h, rgba))
    }

    /// Asynchronously renders a progressive path-traced studio still on browser WebGPU `wasm32`
    /// without blocking the UI thread.
    #[cfg(target_arch = "wasm32")]
    pub async fn render_still_rgba_async(
        &mut self,
        scene: &PathTraceScene,
        camera: OrbitCamera,
        config: PathTraceConfig,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        use std::cell::RefCell;
        use std::future::Future;
        use std::pin::Pin;
        use std::rc::Rc;
        use std::task::{Context, Poll, Waker};

        type Slot = Rc<RefCell<(Option<Result<(), wgpu::BufferAsyncError>>, Option<Waker>)>>;
        struct MapFuture(Slot);
        impl Future for MapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                let mut slot = self.0.borrow_mut();
                if let Some(res) = slot.0.take() {
                    Poll::Ready(res)
                } else {
                    slot.1 = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        let (staging, w, h) = self.dispatch_and_stage(scene, camera, config)?;
        let slice = staging.slice(..);
        let state: Slot = Rc::new(RefCell::new((None, None)));
        let cb_state = Rc::clone(&state);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut slot = cb_state.borrow_mut();
            slot.0 = Some(res);
            if let Some(waker) = slot.1.take() {
                waker.wake();
            }
        });
        let _ = self.device.poll(wgpu::PollType::Poll);
        MapFuture(state)
            .await
            .map_err(|e| format!("Studio path-tracer async readback map failed: {e}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Studio path-tracer readback range failed: {e}"))?;
        let rgba = mapped.to_vec();
        drop(mapped);
        staging.unmap();
        Ok((w, h, rgba))
    }
}

/// Converts sRGB `[0..1]` color component to linear light.
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn upload_storage_ro(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).div_ceil(16) * 16;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_pathtracer_shader_validates_with_naga() {
        for (name, src) in [
            ("pathtracer.wgsl", PATHTRACER_WGSL),
            ("pathtracer_tonemap.wgsl", PATHTRACER_TONEMAP_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} must parse cleanly with naga: {e:?}"));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            validator.validate(&module).unwrap_or_else(|e| {
                panic!("{name} must pass strict WebGPU naga validation: {e:?}")
            });
        }
    }

    #[test]
    fn pathtrace_grid_indexes_spheres_and_bonds_without_overflow() {
        let spheres = vec![
            RtSphere {
                pos_r: [0.0, 0.0, 0.0, 1.7],
                color_rough: [0.3, 0.3, 0.3, 0.25],
            },
            RtSphere {
                pos_r: [1.54, 0.0, 0.0, 1.7],
                color_rough: [0.3, 0.3, 0.3, 0.25],
            },
        ];
        let bonds = vec![RtBond {
            a_r: [0.0, 0.0, 0.0, 0.16],
            b_pad: [1.54, 0.0, 0.0, 0.0],
            color_rough: [0.4, 0.4, 0.4, 0.3],
        }];
        let scene = PathTraceScene::build(spheres, bonds);
        assert!(scene.grid_dims[0] >= 1 && scene.grid_dims[1] >= 1 && scene.grid_dims[2] >= 1);
        let non_empty: u32 = scene.cell_ranges.iter().map(|r| r[1]).sum();
        assert!(non_empty >= 3, "expected indexed spheres and bond");
        assert!(scene.floor_z < -1.7);
    }
}

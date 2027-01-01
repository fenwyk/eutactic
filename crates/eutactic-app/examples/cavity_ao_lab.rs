//! Self-supervised exact multi-bounce ray-traced dataset generator & benchmark harness for
//! `eutactic`'s Learned Multi-Bounce Cavity AO (`ECAO0001`).
//!
//! Subcommands:
//! - `generate <out_dir>`: traces exact 128-ray 3-bounce neutral-albedo hemispherical sky
//!   visibility across 14 training + 4 strictly held-out validation scenes (all 3 render styles,
//!   cutaways, dynamic poses, 1 nm to 25 nm scales) and writes `dataset.bin`.
//! - `benchmark <weights.ecao>`: evaluates trained `.ecao` weights vs. legacy static CPU 5.6 Å
//!   cavity AO against exact 3-bounce ray-traced ground truth on strictly unseen presets.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use eutactic_app::cavity_ao::{
    AO_IN_DIM, AO_MAX_VALUE, AO_MIN_VALUE, CavityAoMode, CavityAoWeights, CpuOccupancyVolume,
    f16_to_f32, f32_to_f16,
};
use eutactic_app::renderer::{AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportSettings};
use eutactic_cad::{PresetKind, PresetParams, build_preset};
use eutactic_core::{BuildBudget, DrcReport, Element, KinematicMate};
use glam::{Mat4, Vec3};

const SAMPLES_PER_RAY_BOUNCE: usize = 128;
const MAX_BOUNCES: usize = 3;
const NEUTRAL_ALBEDO: f32 = 0.52;

struct SceneSpec {
    name: &'static str,
    preset: PresetKind,
    style: RenderStyle,
    slice: [f32; 3],
    cut_housing_only: bool,
    hide_h: bool,
    mate_override_deg: Option<f64>,
    /// Optional artificial bounding-box scale multiplier (`1.0` = default) so the MLP sees
    /// coarse `h = 3.5–5.5 Å` grids (matching 100k–200k machines) during training.
    bounds_scale: f32,
    sample_count: usize,
}

fn training_specs() -> Vec<SceneSpec> {
    vec![
        SceneSpec {
            name: "sleeve-bearing (vdW)",
            preset: PresetKind::SleeveBearing,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 6_000,
        },
        SceneSpec {
            name: "sleeve-bearing (cutaway X)",
            preset: PresetKind::SleeveBearing,
            style: RenderStyle::SpaceFilling,
            slice: [0.52, 1.0, 1.0],
            cut_housing_only: true,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 6_000,
        },
        SceneSpec {
            name: "sleeve-bearing (Ball & Stick)",
            preset: PresetKind::SleeveBearing,
            style: RenderStyle::BallAndStick,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "heteroatomic-bearing (vdW)",
            preset: PresetKind::HeteroatomicBearing,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 6_000,
        },
        SceneSpec {
            name: "heteroatomic-bearing (coarse 2.2x)",
            preset: PresetKind::HeteroatomicBearing,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 2.2,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "heteroatomic-bearing (cutaway Y)",
            preset: PresetKind::HeteroatomicBearing,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 0.52, 1.0],
            cut_housing_only: true,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 6_000,
        },
        SceneSpec {
            name: "heteroatomic-bearing (Ball & Stick)",
            preset: PresetKind::HeteroatomicBearing,
            style: RenderStyle::BallAndStick,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "orthogonal-gears (vdW)",
            preset: PresetKind::OrthogonalGears,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 6_000,
        },
        SceneSpec {
            name: "orthogonal-gears (coarse 2.0x)",
            preset: PresetKind::OrthogonalGears,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: Some(22.5),
            bounds_scale: 2.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "concave-channel (vdW)",
            preset: PresetKind::ConcaveChannel,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "flexure-hinge (vdW)",
            preset: PresetKind::FlexureHinge,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "diamond-100-seed (tiny 2nm)",
            preset: PresetKind::Diamond100Seed,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
        SceneSpec {
            name: "telescoping-strut (vdW)",
            preset: PresetKind::TelescopingStrut,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "pdk0-interlock (vdW)",
            preset: PresetKind::Pdk0Interlock,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 5_000,
        },
        SceneSpec {
            name: "pdk1-rotary (Covalent Lattice)",
            preset: PresetKind::Pdk1Rotary,
            style: RenderStyle::CovalentLattice,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
    ]
}

fn heldout_specs() -> Vec<SceneSpec> {
    vec![
        SceneSpec {
            name: "planetary-reducer (unseen vdW)",
            preset: PresetKind::PlanetaryReducer,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
        SceneSpec {
            name: "planetary-reducer (unseen cutaway Z)",
            preset: PresetKind::PlanetaryReducer,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 0.55],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
        SceneSpec {
            name: "stewart-arm (unseen 32k hexapod)",
            preset: PresetKind::StewartArm,
            style: RenderStyle::SpaceFilling,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
        SceneSpec {
            name: "involute-gear (unseen Ball & Stick)",
            preset: PresetKind::InvoluteGear,
            style: RenderStyle::BallAndStick,
            slice: [1.0, 1.0, 1.0],
            cut_housing_only: false,
            hide_h: false,
            mate_override_deg: None,
            bounds_scale: 1.0,
            sample_count: 4_000,
        },
    ]
}

/// Fast uniform 3D DDA ray-sphere grid for exact multi-bounce hemispherical ray tracing.
struct SphereGrid {
    spheres: Vec<(Vec3, f32)>,
    origin: Vec3,
    cell_size: f32,
    inv_cell: f32,
    dims: [usize; 3],
    offsets: Vec<u32>,
    indices: Vec<u32>,
}

impl SphereGrid {
    fn build(spheres: Vec<(Vec3, f32)>, bmin: Vec3, bmax: Vec3) -> Self {
        let cell_size = 3.6_f32;
        let inv_cell = 1.0 / cell_size;
        let pad = Vec3::splat(2.5);
        let origin = bmin - pad;
        let span = (bmax + pad - origin).max(Vec3::splat(cell_size));
        let dims = [
            ((span.x * inv_cell).ceil() as usize).clamp(1, 96),
            ((span.y * inv_cell).ceil() as usize).clamp(1, 96),
            ((span.z * inv_cell).ceil() as usize).clamp(1, 96),
        ];
        let total = dims[0] * dims[1] * dims[2];
        let mut counts = vec![0u32; total];
        let cell_idx = |x: usize, y: usize, z: usize| (z * dims[1] + y) * dims[0] + x;

        for &(c, r) in &spheres {
            let lo = ((c - Vec3::splat(r) - origin) * inv_cell).floor();
            let hi = ((c + Vec3::splat(r) - origin) * inv_cell).floor();
            let x0 = (lo.x as i32).clamp(0, dims[0] as i32 - 1) as usize;
            let y0 = (lo.y as i32).clamp(0, dims[1] as i32 - 1) as usize;
            let z0 = (lo.z as i32).clamp(0, dims[2] as i32 - 1) as usize;
            let x1 = (hi.x as i32).clamp(0, dims[0] as i32 - 1) as usize;
            let y1 = (hi.y as i32).clamp(0, dims[1] as i32 - 1) as usize;
            let z1 = (hi.z as i32).clamp(0, dims[2] as i32 - 1) as usize;
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        counts[cell_idx(x, y, z)] += 1;
                    }
                }
            }
        }

        let mut offsets = vec![0u32; total + 1];
        for i in 0..total {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut indices = vec![0u32; offsets[total] as usize];
        let mut cursor = offsets[..total].to_vec();

        for (si, &(c, r)) in spheres.iter().enumerate() {
            let lo = ((c - Vec3::splat(r) - origin) * inv_cell).floor();
            let hi = ((c + Vec3::splat(r) - origin) * inv_cell).floor();
            let x0 = (lo.x as i32).clamp(0, dims[0] as i32 - 1) as usize;
            let y0 = (lo.y as i32).clamp(0, dims[1] as i32 - 1) as usize;
            let z0 = (lo.z as i32).clamp(0, dims[2] as i32 - 1) as usize;
            let x1 = (hi.x as i32).clamp(0, dims[0] as i32 - 1) as usize;
            let y1 = (hi.y as i32).clamp(0, dims[1] as i32 - 1) as usize;
            let z1 = (hi.z as i32).clamp(0, dims[2] as i32 - 1) as usize;
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let ci = cell_idx(x, y, z);
                        let slot = cursor[ci] as usize;
                        indices[slot] = si as u32;
                        cursor[ci] += 1;
                    }
                }
            }
        }

        Self {
            spheres,
            origin,
            cell_size,
            inv_cell,
            dims,
            offsets,
            indices,
        }
    }

    fn is_buried(&self, p: Vec3, ignore_idx: usize) -> bool {
        let g = ((p - self.origin) * self.inv_cell).floor();
        let gx = g.x as i32;
        let gy = g.y as i32;
        let gz = g.z as i32;
        if gx < 0
            || gy < 0
            || gz < 0
            || gx >= self.dims[0] as i32
            || gy >= self.dims[1] as i32
            || gz >= self.dims[2] as i32
        {
            return false;
        }
        let ci = ((gz as usize) * self.dims[1] + (gy as usize)) * self.dims[0] + (gx as usize);
        let s = self.offsets[ci] as usize;
        let e = self.offsets[ci + 1] as usize;
        for &idx_u in &self.indices[s..e] {
            let idx = idx_u as usize;
            if idx == ignore_idx {
                continue;
            }
            let (c, r) = self.spheres[idx];
            if p.distance_squared(c) < (r - 0.025).max(0.01).powi(2) {
                return true;
            }
        }
        false
    }

    /// Exact closest ray-sphere intersection via 3D Amanatides–Woo DDA.
    fn trace_closest(&self, ro: Vec3, rd: Vec3, t_max: f32) -> Option<(f32, Vec3, Vec3)> {
        let bmax = self.origin
            + Vec3::new(
                self.dims[0] as f32 * self.cell_size,
                self.dims[1] as f32 * self.cell_size,
                self.dims[2] as f32 * self.cell_size,
            );
        let inv_d = Vec3::new(
            if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e9 },
            if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e9 },
            if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e9 },
        );
        let t0s = (self.origin - ro) * inv_d;
        let t1s = (bmax - ro) * inv_d;
        let tmin_v = t0s.min(t1s);
        let tmax_v = t0s.max(t1s);
        let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(0.0);
        let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(t_max);
        if t_enter > t_exit {
            return None;
        }

        let start = ro + rd * (t_enter + 1e-4);
        let mut ix = (((start.x - self.origin.x) * self.inv_cell).floor() as i32)
            .clamp(0, self.dims[0] as i32 - 1);
        let mut iy = (((start.y - self.origin.y) * self.inv_cell).floor() as i32)
            .clamp(0, self.dims[1] as i32 - 1);
        let mut iz = (((start.z - self.origin.z) * self.inv_cell).floor() as i32)
            .clamp(0, self.dims[2] as i32 - 1);

        let step_x = if rd.x >= 0.0 { 1 } else { -1 };
        let step_y = if rd.y >= 0.0 { 1 } else { -1 };
        let step_z = if rd.z >= 0.0 { 1 } else { -1 };

        let next_bx = self.origin.x + (ix + i32::from(step_x > 0)) as f32 * self.cell_size;
        let next_by = self.origin.y + (iy + i32::from(step_y > 0)) as f32 * self.cell_size;
        let next_bz = self.origin.z + (iz + i32::from(step_z > 0)) as f32 * self.cell_size;

        let mut t_max_x = if rd.x.abs() > 1e-8 {
            (next_bx - ro.x) * inv_d.x
        } else {
            f32::INFINITY
        };
        let mut t_max_y = if rd.y.abs() > 1e-8 {
            (next_by - ro.y) * inv_d.y
        } else {
            f32::INFINITY
        };
        let mut t_max_z = if rd.z.abs() > 1e-8 {
            (next_bz - ro.z) * inv_d.z
        } else {
            f32::INFINITY
        };

        let t_delta_x = if rd.x.abs() > 1e-8 {
            self.cell_size * inv_d.x.abs()
        } else {
            f32::INFINITY
        };
        let t_delta_y = if rd.y.abs() > 1e-8 {
            self.cell_size * inv_d.y.abs()
        } else {
            f32::INFINITY
        };
        let t_delta_z = if rd.z.abs() > 1e-8 {
            self.cell_size * inv_d.z.abs()
        } else {
            f32::INFINITY
        };

        let mut best_t = t_exit;
        let mut best_hit: Option<(Vec3, Vec3)> = None;

        for _ in 0..256 {
            let ci = ((iz as usize) * self.dims[1] + (iy as usize)) * self.dims[0] + (ix as usize);
            let s = self.offsets[ci] as usize;
            let e = self.offsets[ci + 1] as usize;
            for &idx_u in &self.indices[s..e] {
                let (c, r) = self.spheres[idx_u as usize];
                let oc = ro - c;
                let b = oc.dot(rd);
                let c_term = oc.dot(oc) - r * r;
                let disc = b * b - c_term;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 1e-4 && t < best_t {
                        best_t = t;
                        let hit = ro + rd * t;
                        let n = (hit - c) / r;
                        best_hit = Some((hit, n));
                    }
                }
            }

            let cell_exit = t_max_x.min(t_max_y).min(t_max_z);
            if best_hit.is_some() && best_t <= cell_exit + 1e-4 {
                break;
            }
            if cell_exit > t_exit {
                break;
            }

            if t_max_x <= t_max_y && t_max_x <= t_max_z {
                ix += step_x;
                t_max_x += t_delta_x;
                if ix < 0 || ix >= self.dims[0] as i32 {
                    break;
                }
            } else if t_max_y <= t_max_z {
                iy += step_y;
                t_max_y += t_delta_y;
                if iy < 0 || iy >= self.dims[1] as i32 {
                    break;
                }
            } else {
                iz += step_z;
                t_max_z += t_delta_z;
                if iz < 0 || iz >= self.dims[2] as i32 {
                    break;
                }
            }
        }

        best_hit.map(|(h, n)| (best_t, h, n))
    }

    /// Traces `SAMPLES_PER_RAY_BOUNCE` cosine-weighted 3-bounce neutral-albedo rays from `(hit, n)`.
    fn eval_multibounce_ao(&self, hit: Vec3, n: Vec3, seed: u64) -> f32 {
        let mut rng = seed ^ 0xA076_1D64_78BD_642F;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((rng >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
        };

        let mut acc = 0.0_f32;
        let inv_n = 1.0 / (SAMPLES_PER_RAY_BOUNCE as f32);
        // Golden-ratio stratified quasi-random primary hemisphere sampling for ultra-low variance.
        let jitter_a = next_u();
        let jitter_b = next_u();

        for s in 0..SAMPLES_PER_RAY_BOUNCE {
            let u1 = ((s as f32 + 0.5) * inv_n + jitter_a).fract();
            let u2 = ((s as f32 * 0.618_034) + jitter_b).fract();

            let mut ro = hit + n * 0.015;
            let mut rd = sample_cosine_hemisphere(n, u1, u2);
            let mut throughput = 1.0_f32;

            for _bounce in 0..MAX_BOUNCES {
                if let Some((_t, h2, n2)) = self.trace_closest(ro, rd, 150.0) {
                    throughput *= NEUTRAL_ALBEDO;
                    ro = h2 + n2 * 0.015;
                    let r1 = next_u();
                    let r2 = next_u();
                    rd = sample_cosine_hemisphere(n2, r1, r2);
                } else {
                    acc += throughput;
                    break;
                }
            }
        }

        (acc * inv_n).clamp(AO_MIN_VALUE, AO_MAX_VALUE)
    }
}

fn sample_cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = std::f32::consts::TAU * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1.clamp(0.0, 1.0)).max(0.0).sqrt();
    let up = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t = up.cross(n).normalize();
    let b = n.cross(t);
    (t * x + b * y + n * z).normalize()
}

type SceneSpheres = (Vec<(Vec3, f32)>, Vec3, Vec3);

fn build_scene_spheres(spec: &SceneSpec) -> Result<SceneSpheres, String> {
    let params = PresetParams::default_for(spec.preset);
    let mut out = build_preset(&params, &BuildBudget::default())
        .map_err(|e| format!("failed to build preset '{}': {e}", spec.name))?;
    if let Some(deg) = spec.mate_override_deg
        && let Some(KinematicMate::Revolute { angle_deg, .. }) = out.assembly.mates.first_mut()
    {
        *angle_deg = deg;
    }

    let posed = out.assembly.posed_positions();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in &posed {
        let v = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    let cutaway_active = spec.slice[0] < 0.999 || spec.slice[1] < 0.999 || spec.slice[2] < 0.999;
    let clip_max = Vec3::new(
        bmin.x + (bmax.x - bmin.x + 4.0) * spec.slice[0] - 2.0,
        bmin.y + (bmax.y - bmin.y + 4.0) * spec.slice[1] - 2.0,
        bmin.z + (bmax.z - bmin.z + 4.0) * spec.slice[2] - 2.0,
    );

    let mut spheres = Vec::with_capacity(out.assembly.atoms.len());
    for (atom, p) in out.assembly.atoms.iter().zip(&posed) {
        if spec.hide_h && atom.element == Element::H {
            continue;
        }
        let v = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        let exempt = spec.cut_housing_only && atom.part_id != 0;
        if cutaway_active && !exempt && (v.x > clip_max.x || v.y > clip_max.y || v.z > clip_max.z) {
            continue;
        }
        let r = match spec.style {
            RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
            RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
            RenderStyle::CovalentLattice => 0.21,
        };
        spheres.push((v, r));
    }
    Ok((spheres, bmin, bmax))
}

/// Legacy static 5.6 Å CPU AO heuristic (copied verbatim from `renderer.rs`) for apples-to-apples
/// benchmark comparison against our neural multi-bounce AO.
fn eval_classic_cpu_ao(spheres: &[(Vec3, f32)], atom_idx: usize) -> f32 {
    let (pi, _) = spheres[atom_idx];
    let ao_r = 5.6_f32;
    let ao_r2 = ao_r * ao_r;
    let mut occ_sum = 0.0_f32;
    let mut occ_vec = Vec3::ZERO;
    for (j, &(pj, rj)) in spheres.iter().enumerate() {
        if j == atom_idx {
            continue;
        }
        let d = pj - pi;
        let d2 = d.length_squared();
        if d2 < 0.25 || d2 > ao_r2 {
            continue;
        }
        let dist = d2.sqrt();
        let falloff = (1.0 - dist / ao_r).max(0.0);
        let w = (rj * rj * falloff) / (d2 + 1.4);
        occ_sum += w;
        occ_vec += (d / dist) * w;
    }
    let cavity = (occ_sum - 0.58 * occ_vec.length()).max(0.0);
    (1.0 / (1.0 + 0.16 * cavity)).clamp(0.24, 1.0)
}

type SceneSampleBatch = (Vec<[f32; AO_IN_DIM + 1]>, Vec<f32>, Vec<f32>);

fn sample_scene(
    spec: &SceneSpec,
    scene_seed: u64,
    include_classic: bool,
    cube_weights: Option<&CavityAoWeights>,
) -> Result<SceneSampleBatch, String> {
    let (spheres, bmin, bmax) = build_scene_spheres(spec)?;
    let center = (bmin + bmax) * 0.5;
    let half = (bmax - bmin) * (0.5 * spec.bounds_scale);
    let vol = CpuOccupancyVolume::build(&spheres, Some((center - half, center + half)));
    let grid = SphereGrid::build(spheres, bmin, bmax);

    let n_spheres = grid.spheres.len();
    if n_spheres == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    // Generate candidate unburied surface points (hit, n, center, r, atom_idx).
    let mut rng = scene_seed ^ 0x517C_C1B7_2722_0A95;
    let next_u64 = |state: &mut u64| -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *state
    };
    let next_f32 = |state: &mut u64| -> f32 {
        ((next_u64(state) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    };

    let mut targets: Vec<(Vec3, Vec3, Vec3, f32, usize, u64)> =
        Vec::with_capacity(spec.sample_count);
    let max_tries = spec.sample_count * 24;
    for _ in 0..max_tries {
        if targets.len() >= spec.sample_count {
            break;
        }
        let idx = (next_u64(&mut rng) as usize) % n_spheres;
        let (c, r) = grid.spheres[idx];
        let z = 2.0 * next_f32(&mut rng) - 1.0;
        let phi = std::f32::consts::TAU * next_f32(&mut rng);
        let xy = (1.0 - z * z).max(0.0).sqrt();
        let n = Vec3::new(xy * phi.cos(), xy * phi.sin(), z).normalize();
        let hit = c + n * r;
        if !grid.is_buried(hit, idx) {
            targets.push((hit, n, c, r, idx, next_u64(&mut rng)));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .min(10);
    let chunk_size = targets.len().div_ceil(n_threads).max(1);

    let mut rows = vec![[0.0_f32; AO_IN_DIM + 1]; targets.len()];
    let mut cube_vals = if cube_weights.is_some() {
        vec![1.0_f32; targets.len()]
    } else {
        Vec::new()
    };
    let mut classic_vals = if include_classic {
        vec![1.0_f32; targets.len()]
    } else {
        Vec::new()
    };

    std::thread::scope(|scope| {
        let mut row_chunks = rows.chunks_mut(chunk_size);
        let mut cube_chunks = if cube_weights.is_some() {
            Some(cube_vals.chunks_mut(chunk_size))
        } else {
            None
        };
        for target_chunk in targets.chunks(chunk_size) {
            let Some(out_rows) = row_chunks.next() else {
                break;
            };
            let out_cube = cube_chunks.as_mut().and_then(Iterator::next);
            let grid_ref = &grid;
            let vol_ref = &vol;
            scope.spawn(move || {
                let poles = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
                let mut out_cube = out_cube;
                for (local_i, &(hit, n, c, r, _atom_idx, seed)) in target_chunk.iter().enumerate() {
                    let feat = vol_ref.extract_features(hit, n, c, r);
                    let ao_gt = grid_ref.eval_multibounce_ao(hit, n, seed);
                    out_rows[local_i][..AO_IN_DIM].copy_from_slice(&feat);
                    out_rows[local_i][AO_IN_DIM] = ao_gt;
                    if let (Some(w), Some(cube_slice)) = (cube_weights, out_cube.as_deref_mut()) {
                        let mut pvals = [0.0_f32; 6];
                        for (pi, &pn) in poles.iter().enumerate() {
                            let pf = vol_ref.extract_features(c + pn * r, pn, c, r);
                            pvals[pi] = f16_to_f32(f32_to_f16(w.eval_cpu(&pf)));
                        }
                        let ax = if n.x >= 0.0 { pvals[0] } else { pvals[1] };
                        let ay = if n.y >= 0.0 { pvals[2] } else { pvals[3] };
                        let az = if n.z >= 0.0 { pvals[4] } else { pvals[5] };
                        cube_slice[local_i] = n.x * n.x * ax + n.y * n.y * ay + n.z * n.z * az;
                    }
                }
            });
        }
    });

    if include_classic {
        for (i, &(_, _, _, _, atom_idx, _)) in targets.iter().enumerate() {
            classic_vals[i] = eval_classic_cpu_ao(&grid.spheres, atom_idx);
        }
    }

    Ok((rows, classic_vals, cube_vals))
}

fn run_generate(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create '{}': {e}", out_dir.display()))?;
    let t0 = Instant::now();
    let train_specs = training_specs();
    let val_specs = heldout_specs();

    let mut train_rows = Vec::new();
    for (idx, spec) in train_specs.iter().enumerate() {
        let ts = Instant::now();
        let (rows, _, _) = sample_scene(spec, 0x1000 + idx as u64 * 997, false, None)?;
        let mean_ao: f32 =
            rows.iter().map(|r| r[AO_IN_DIM]).sum::<f32>() / (rows.len().max(1) as f32);
        let dark_frac =
            rows.iter().filter(|r| r[AO_IN_DIM] < 0.45).count() as f32 / (rows.len().max(1) as f32);
        println!(
            "[train {:2}/{}] {:38} samples={:5} mean_ao={:.3} cavity(<0.45)={:4.1}% ({:.2}s)",
            idx + 1,
            train_specs.len(),
            spec.name,
            rows.len(),
            mean_ao,
            dark_frac * 100.0,
            ts.elapsed().as_secs_f32()
        );
        train_rows.extend(rows);
    }

    let mut val_rows = Vec::new();
    for (idx, spec) in val_specs.iter().enumerate() {
        let ts = Instant::now();
        let (rows, _, _) = sample_scene(spec, 0x9000 + idx as u64 * 1009, false, None)?;
        let mean_ao: f32 =
            rows.iter().map(|r| r[AO_IN_DIM]).sum::<f32>() / (rows.len().max(1) as f32);
        let dark_frac =
            rows.iter().filter(|r| r[AO_IN_DIM] < 0.45).count() as f32 / (rows.len().max(1) as f32);
        println!(
            "[val   {:2}/{}] {:38} samples={:5} mean_ao={:.3} cavity(<0.45)={:4.1}% ({:.2}s)",
            idx + 1,
            val_specs.len(),
            spec.name,
            rows.len(),
            mean_ao,
            dark_frac * 100.0,
            ts.elapsed().as_secs_f32()
        );
        val_rows.extend(rows);
    }

    let bin_path = out_dir.join("dataset.bin");
    let file = File::create(&bin_path)
        .map_err(|e| format!("failed to create '{}': {e}", bin_path.display()))?;
    let mut w = BufWriter::new(file);
    let n_train = u32::try_from(train_rows.len()).map_err(|_| "train count overflow")?;
    let n_val = u32::try_from(val_rows.len()).map_err(|_| "val count overflow")?;
    w.write_all(&n_train.to_le_bytes())
        .and_then(|()| w.write_all(&n_val.to_le_bytes()))
        .map_err(|e| format!("write header failed: {e}"))?;
    for row in train_rows.iter().chain(val_rows.iter()) {
        for &v in row {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write row failed: {e}"))?;
        }
    }
    w.flush().map_err(|e| format!("flush failed: {e}"))?;
    println!(
        "Wrote {} ({} train + {} held-out val samples) in {:.1}s",
        bin_path.display(),
        n_train,
        n_val,
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn stats(gt: &[f32], pred: &[f32]) -> (f32, f32, f32) {
    let n = gt.len().max(1) as f32;
    let mut mae = 0.0_f32;
    let mut mse = 0.0_f32;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for (&y, &p) in gt.iter().zip(pred) {
        let d = p - y;
        mae += d.abs();
        mse += d * d;
        sum_x += f64::from(y);
        sum_y += f64::from(p);
    }
    let mx = sum_x / f64::from(n);
    let my = sum_y / f64::from(n);
    let mut cov = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for (&y, &p) in gt.iter().zip(pred) {
        let dx = f64::from(y) - mx;
        let dy = f64::from(p) - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let r = if vx > 1e-12 && vy > 1e-12 {
        (cov / (vx * vy).sqrt()) as f32
    } else {
        0.0
    };
    (mae / n, (mse / n).sqrt(), r)
}

fn run_benchmark(weights_path: &Path) -> Result<(), String> {
    let weights = CavityAoWeights::from_file(weights_path)?;
    let specs = heldout_specs();
    println!(
        "Loaded {} ({} params, dtype={})",
        weights.header.architecture,
        eutactic_app::cavity_ao::AO_TOTAL_PARAMS,
        weights.header.weight_dtype
    );
    println!(
        "{:<38} | {:>14} | {:>14} | {:>14} | {:>8}",
        "Strictly Held-Out Preset", "Classic CPU AO", "Neural 6-Pole", "Neural Full", "CubeGain"
    );
    println!("{}", "-".repeat(102));

    let mut all_gt = Vec::new();
    let mut all_classic = Vec::new();
    let mut all_cube = Vec::new();
    let mut all_neural = Vec::new();

    for (idx, spec) in specs.iter().enumerate() {
        let (rows, classic, cube) =
            sample_scene(spec, 0xBEEF + idx as u64 * 1337, true, Some(&weights))?;
        let gt: Vec<f32> = rows.iter().map(|r| r[AO_IN_DIM]).collect();
        let neural: Vec<f32> = rows
            .iter()
            .map(|r| {
                let mut f = [0.0_f32; AO_IN_DIM];
                f.copy_from_slice(&r[..AO_IN_DIM]);
                weights.eval_cpu(&f)
            })
            .collect();
        let (c_mae, _c_rmse, c_r) = stats(&gt, &classic);
        let (q_mae, _q_rmse, q_r) = stats(&gt, &cube);
        let (n_mae, _n_rmse, n_r) = stats(&gt, &neural);
        println!(
            "{:<38} | {:.3} (r={:.3}) | {:.3} (r={:.3}) | {:.3} (r={:.3}) | {:>7.2}×",
            spec.name,
            c_mae,
            c_r,
            q_mae,
            q_r,
            n_mae,
            n_r,
            c_mae / q_mae.max(1e-5)
        );
        all_gt.extend(gt);
        all_classic.extend(classic);
        all_cube.extend(cube);
        all_neural.extend(neural);
    }

    let (c_mae, _c_rmse, c_r) = stats(&all_gt, &all_classic);
    let (q_mae, q_rmse, q_r) = stats(&all_gt, &all_cube);
    let (n_mae, n_rmse, n_r) = stats(&all_gt, &all_neural);
    println!("{}", "-".repeat(102));
    println!(
        "OVERALL ({} unseen samples): Classic MAE={:.4} (r={:.3}) -> 6-Pole Ambient Cube MAE={:.4} RMSE={:.4} (r={:.3}, {:.2}× vs Classic) | Full-Pixel MAE={:.4} RMSE={:.4} (r={:.3})",
        all_gt.len(),
        c_mae,
        c_r,
        q_mae,
        q_rmse,
        q_r,
        c_mae / q_mae.max(1e-5),
        n_mae,
        n_rmse,
        n_r
    );
    Ok(())
}

fn block_on_future<F: std::future::Future>(fut: F) -> F::Output {
    struct ThreadWaker(std::thread::Thread);
    impl std::task::Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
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

fn run_gpu_bench(width: u32, height: u32) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no GPU adapter: {e}"))?;
    let info = adapter.get_info();
    let (device, queue) = block_on_future(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cavity-ao-gpu-bench"),
        ..Default::default()
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    println!(
        "GPU Bench on {} ({:?}) at {}×{}",
        info.name, info.backend, width, height
    );
    println!(
        "{:<24} | {:>7} | {:>14} | {:>14} | {:>14} | {:>14}",
        "Preset", "Atoms", "Off Orbit", "Classic Orbit", "Neural Orbit", "Neural Sim"
    );
    println!("{}", "-".repeat(102));

    let presets = [
        ("heteroatomic-bearing", PresetKind::HeteroatomicBearing),
        ("planetary-reducer", PresetKind::PlanetaryReducer),
        ("stewart-workstation", PresetKind::StewartWorkstation),
    ];

    let empty_drc = DrcReport {
        findings: Vec::new(),
        error_count: 0,
        warning_count: 0,
        advisory_count: 0,
        min_inter_part_clearance_angstrom: None,
        per_atom_clearance_angstrom: Vec::new(),
    };
    let base_diag = SceneDiagnostics {
        drc: &empty_drc,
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
        per_atom_strain: &[],
        per_atom_force: &[],
        per_atom_drift_a: &[],
        per_atom_charge_e: &[],
        selected_atoms: &[],
        geometry_rev: 1,
        reuse_cached_ao: false,
    };

    let mut renderer = AtomicRenderer::new(Arc::clone(&device), Arc::clone(&queue), width, height);
    let wait_gpu = |dev: &wgpu::Device| {
        let _ = dev.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    };

    for (name, kind) in presets {
        let built = build_preset(&PresetParams::default_for(kind), &BuildBudget::default())
            .map_err(|e| format!("preset '{name}' failed: {e}"))?;
        let n_atoms = built.assembly.atoms.len();
        let n_parts = built.assembly.parts.len().max(1);

        let measure_orbit = |renderer: &mut AtomicRenderer, mode: CavityAoMode| -> f64 {
            let settings = ViewportSettings {
                cavity_ao: mode,
                ..ViewportSettings::default()
            };
            renderer.upload_assembly(&built.assembly, base_diag, settings, true);
            // Warmup frame (includes initial 64^3 compute build for Neural)
            let cmd = renderer.render(settings);
            queue.submit(Some(cmd));
            wait_gpu(&device);

            let base_dist = renderer.camera.distance;
            let n_frames = 30u32;
            let t0 = Instant::now();
            for f in 0..n_frames {
                renderer.camera.yaw += 0.08;
                renderer.camera.distance = base_dist * (1.0 + 0.08 * (f as f32 * 0.25).sin());
                let cmd = renderer.render(settings);
                queue.submit(Some(cmd));
                wait_gpu(&device);
            }
            t0.elapsed().as_secs_f64() * 1000.0 / f64::from(n_frames)
        };

        let off_ms = measure_orbit(&mut renderer, CavityAoMode::Off);
        let classic_ms = measure_orbit(&mut renderer, CavityAoMode::ClassicCpu);
        let neural_orbit_ms = measure_orbit(&mut renderer, CavityAoMode::Neural);

        // Live Simulate animation: rotate part 1 every single frame -> full 6-pass GPU compute
        // rebuild + Ambient Cube eval + full-res impostor rasterization every frame!
        let settings = ViewportSettings {
            cavity_ao: CavityAoMode::Neural,
            ..ViewportSettings::default()
        };
        renderer.upload_assembly(&built.assembly, base_diag, settings, true);
        let mut tfs = vec![Mat4::IDENTITY.to_cols_array_2d(); n_parts.max(2)];
        let cmd = renderer.render(settings);
        queue.submit(Some(cmd));
        wait_gpu(&device);
        let n_frames = 30u32;
        let t0 = Instant::now();
        for f in 0..n_frames {
            let ang = (f as f32 + 1.0) * 0.05;
            tfs[1] = Mat4::from_rotation_z(ang).to_cols_array_2d();
            renderer.update_part_transforms(&tfs);
            let cmd = renderer.render(settings);
            queue.submit(Some(cmd));
            wait_gpu(&device);
        }
        let neural_sim_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(n_frames);

        println!(
            "{:<24} | {:>7} | {:>5.2}ms ({:>3.0}f) | {:>5.2}ms ({:>3.0}f) | {:>5.2}ms ({:>3.0}f) | {:>5.2}ms ({:>3.0}f)",
            name,
            n_atoms,
            off_ms,
            1000.0 / off_ms.max(0.01),
            classic_ms,
            1000.0 / classic_ms.max(0.01),
            neural_orbit_ms,
            1000.0 / neural_orbit_ms.max(0.01),
            neural_sim_ms,
            1000.0 / neural_sim_ms.max(0.01),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  cavity_ao_lab generate <out_dir>");
        eprintln!("  cavity_ao_lab benchmark <weights.ecao>");
        eprintln!("  cavity_ao_lab gpu-bench [width] [height]");
        return ExitCode::FAILURE;
    }
    let res = match args[1].as_str() {
        "generate" if args.len() >= 3 => run_generate(&PathBuf::from(&args[2])),
        "benchmark" if args.len() >= 3 => run_benchmark(&PathBuf::from(&args[2])),
        "gpu-bench" => {
            let w = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2560);
            let h = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1600);
            run_gpu_bench(w, h)
        }
        other => Err(format!("unknown subcommand or missing args for '{other}'")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

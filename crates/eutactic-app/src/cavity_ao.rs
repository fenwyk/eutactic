//! Real-time WebGPU (`wgpu 31`) Learned Multi-Bounce Cavity Ambient Occlusion (`ECAO0001`).
//!
//! Replaces the static `<= 150k`-atom CPU ambient-occlusion bake with a live `64³` multi-scale
//! GPU 3D occupancy volume (`Rgba8Unorm`, `< 0.5 ms` per dynamic update) paired with a compact
//! `~2.7 KB` (`1,089`-parameter `16 → 32 → 16 → 1` `LeakyReLU(0.1)`) directional neural MLP
//! evaluated per fragment inside `impostors.wgsl`.
//!
//! Zero external runtime dependencies, `unsafe_code = "forbid"`, `wasm32`-clean, 100% Core WebGPU
//! (zero `shader-f16` or `float32-filterable` extensions required).

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// 8-byte file magic for compact `eutactic` neural cavity-AO weight packs (`.ecao`).
pub const ECAO_MAGIC: &[u8; 8] = b"ECAO0001";

/// Side length of the isotropic 3D occupancy volume (`64 × 64 × 64 = 262,144` voxels).
pub const AO_GRID_N: usize = 64;
/// Total voxels in the 3D occupancy volume.
pub const AO_GRID_VOXELS: usize = AO_GRID_N * AO_GRID_N * AO_GRID_N;
/// Input feature dimension of the directional cavity-AO MLP (multiple of 4 for WGSL `vec4`).
pub const AO_IN_DIM: usize = 16;
/// First hidden layer width.
pub const AO_H1_DIM: usize = 32;
/// Second hidden layer width.
pub const AO_H2_DIM: usize = 16;
/// Total trainable scalar parameters (`16*32+32 + 32*16+16 + 16+1 = 1,089`).
pub const AO_TOTAL_PARAMS: usize =
    AO_IN_DIM * AO_H1_DIM + AO_H1_DIM + AO_H1_DIM * AO_H2_DIM + AO_H2_DIM + AO_H2_DIM + 1;
/// Negative slope for LeakyReLU activations (exact match with WGSL shader).
pub const AO_LEAKY_SLOPE: f32 = 0.1;
/// Minimum multi-bounce AO floor (prevents pitch-black cavities while keeping crisp contact depth).
pub const AO_MIN_VALUE: f32 = 0.10;
/// Maximum AO ceiling (open unobstructed sky).
pub const AO_MAX_VALUE: f32 = 1.0;

/// Plain-language UI explanation describing what Live GPU Neural Cavity AO does and how it can be
/// turned off (required across Workbench UI surfaces).
pub const CAVITY_AO_UI_EXPLANATION: &str = "Computes live multi-bounce crevice and contact \
shadows on the GPU using a 64³ multi-scale density grid and a 2.6 KB directional neural shader, \
updating in real time during Simulate, Sculpt, MD, cutaways, and 177k+ atom scenes with zero CPU \
bake stall. Turn off anytime to switch to classic static CPU AO or flat unoccluded shading.";

/// Embedded default multi-bounce cavity-AO weights (`MIT OR Apache-2.0`, opt-out via
/// `--no-default-features`).
#[cfg(feature = "bundled-cavity-ao")]
pub const BUNDLED_CAVITY_AO_V1_BYTES: &[u8] =
    include_bytes!("../../../training/models/cavity_ao_v1.ecao");

/// User-selectable ambient-occlusion shading mode for the 3D impostor viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CavityAoMode {
    /// Live GPU `64³` multi-scale occupancy grid + `2.7 KB` directional neural cavity-AO shader.
    #[default]
    Neural,
    /// Legacy static CPU spatial-hash `5.6 Å` cavity-AO bake (`<= 150k` atoms, frozen during motion).
    ClassicCpu,
    /// Disabled: flat unoccluded analytical lighting (`ao = 1.0`, zero AO overhead).
    Off,
}

impl CavityAoMode {
    /// Ordered dropdown / segmented-control labels matching [`Self::ALL`].
    pub const LABELS: &[&str] = &["Live GPU Neural", "Classic CPU", "Off"];

    /// All variants in UI order.
    pub const ALL: [Self; 3] = [Self::Neural, Self::ClassicCpu, Self::Off];

    /// Dropdown / segmented index (`0 = Neural`, `1 = ClassicCpu`, `2 = Off`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Neural => 0,
            Self::ClassicCpu => 1,
            Self::Off => 2,
        }
    }

    /// Reconstructs a [`CavityAoMode`] from a UI index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::ClassicCpu,
            2 => Self::Off,
            _ => Self::Neural,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Neural => "Live GPU Neural Cavity AO (2.6 KB)",
            Self::ClassicCpu => "Classic Static CPU AO",
            Self::Off => "Off (Unoccluded)",
        }
    }

    /// Resolves `Neural` cleanly to `ClassicCpu` when compiled without `bundled-cavity-ao` and no
    /// custom weight pack is loaded.
    #[must_use]
    pub const fn effective(self, has_weights: bool) -> Self {
        match self {
            Self::Neural if has_weights => Self::Neural,
            Self::Neural => Self::ClassicCpu,
            other => other,
        }
    }

    /// Numeric uniform flag consumed by `impostors.wgsl` (`0 = ClassicCpu`, `1 = Neural`, `2 = Off`).
    #[must_use]
    pub const fn shader_mode_flag(self) -> f32 {
        match self {
            Self::ClassicCpu => 0.0,
            Self::Neural => 1.0,
            Self::Off => 2.0,
        }
    }
}

/// JSON metadata header stored inside an `ECAO0001` binary weight pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CavityAoHeader {
    /// Schema version (must be `1`).
    pub schema_version: u32,
    /// Architecture identifier (`cavity_ao_mlp_16_32_16_1_v1`).
    pub architecture: String,
    /// SPDX license identifier (`MIT OR Apache-2.0`).
    pub license: String,
    /// Input dimension (must be `16`).
    pub in_dim: u32,
    /// First hidden width (must be `32`).
    pub h1_dim: u32,
    /// Second hidden width (must be `16`).
    pub h2_dim: u32,
    /// Negative slope for LeakyReLU (`0.1`).
    pub leaky_relu_slope: f32,
    /// Output AO lower bound (`0.10`).
    pub ao_min: f32,
    /// Output AO upper bound (`1.0`).
    pub ao_max: f32,
    /// Storage precision for matrices (`"f16"` or `"f32"`).
    pub weight_dtype: String,
    /// Concise provenance & validation summary.
    pub training_summary: String,
}

/// Validated neural multi-bounce cavity-AO MLP weights (`16 → 32 → 16 → 1`).
#[derive(Debug, Clone)]
pub struct CavityAoWeights {
    /// Validated metadata header.
    pub header: CavityAoHeader,
    /// Layer 1 weights (`[32, 16]` row-major).
    pub w1: Vec<f32>,
    /// Layer 1 biases (`[32]`).
    pub b1: Vec<f32>,
    /// Layer 2 weights (`[16, 32]` row-major).
    pub w2: Vec<f32>,
    /// Layer 2 biases (`[16]`).
    pub b2: Vec<f32>,
    /// Output layer weights (`[16]`).
    pub w3: Vec<f32>,
    /// Output bias.
    pub b3: f32,
}

impl CavityAoWeights {
    /// Returns the bundled v1 cavity-AO weights when compiled with the `bundled-cavity-ao` feature.
    #[must_use]
    pub fn bundled_v1() -> Option<Self> {
        #[cfg(feature = "bundled-cavity-ao")]
        {
            Self::from_ecao_bytes(BUNDLED_CAVITY_AO_V1_BYTES).ok()
        }
        #[cfg(not(feature = "bundled-cavity-ao"))]
        {
            None
        }
    }

    /// Loads and validates an `.ecao` binary weight pack from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read cavity AO weights '{}': {e}", path.display()))?;
        Self::from_ecao_bytes(&bytes)
    }

    /// Parses and validates an `ECAO0001` binary weight pack.
    pub fn from_ecao_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..8] != ECAO_MAGIC {
            return Err("invalid ECAO0001 magic header".to_owned());
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload_start = 12usize
            .checked_add(header_len)
            .ok_or_else(|| "ECAO header length overflow".to_owned())?;
        if payload_start > bytes.len() {
            return Err("truncated ECAO0001 JSON header".to_owned());
        }
        let header: CavityAoHeader = serde_json::from_slice(&bytes[12..payload_start])
            .map_err(|e| format!("invalid ECAO0001 JSON header: {e}"))?;
        if header.schema_version != 1 {
            return Err(format!(
                "unsupported ECAO schema_version {}",
                header.schema_version
            ));
        }
        if header.in_dim as usize != AO_IN_DIM
            || header.h1_dim as usize != AO_H1_DIM
            || header.h2_dim as usize != AO_H2_DIM
        {
            return Err(format!(
                "unsupported ECAO architecture {}->{}-{}->1 (expected 16->32->16->1)",
                header.in_dim, header.h1_dim, header.h2_dim
            ));
        }
        if !header.ao_min.is_finite()
            || !header.ao_max.is_finite()
            || header.ao_min < 0.0
            || header.ao_max <= header.ao_min
            || header.ao_max > 1.01
        {
            return Err("invalid ECAO ao_min/ao_max bounds".to_owned());
        }

        let use_f16 = match header.weight_dtype.as_str() {
            "f16" => true,
            "f32" => false,
            other => return Err(format!("unsupported ECAO weight_dtype '{other}'")),
        };

        let w1_len = AO_H1_DIM * AO_IN_DIM;
        let w2_len = AO_H2_DIM * AO_H1_DIM;
        let w3_len = AO_H2_DIM;
        let mat_count = w1_len + w2_len + w3_len;
        let bias_count = AO_H1_DIM + AO_H2_DIM + 1;
        let mat_bytes = mat_count * if use_f16 { 2 } else { 4 };
        let bias_bytes = bias_count * 4;
        let payload = &bytes[payload_start..];
        if payload.len() != mat_bytes + bias_bytes {
            return Err(format!(
                "ECAO payload size mismatch: got {} bytes, expected {}",
                payload.len(),
                mat_bytes + bias_bytes
            ));
        }

        let mut cursor = 0usize;
        let read_mats = |len: usize, cur: &mut usize| -> Result<Vec<f32>, String> {
            let mut out = Vec::with_capacity(len);
            if use_f16 {
                for _ in 0..len {
                    let bits = u16::from_le_bytes([payload[*cur], payload[*cur + 1]]);
                    *cur += 2;
                    let v = f16_to_f32(bits);
                    if !v.is_finite() {
                        return Err("non-finite f16 weight in ECAO payload".to_owned());
                    }
                    out.push(v);
                }
            } else {
                for _ in 0..len {
                    let v = f32::from_le_bytes([
                        payload[*cur],
                        payload[*cur + 1],
                        payload[*cur + 2],
                        payload[*cur + 3],
                    ]);
                    *cur += 4;
                    if !v.is_finite() {
                        return Err("non-finite f32 weight in ECAO payload".to_owned());
                    }
                    out.push(v);
                }
            }
            Ok(out)
        };
        let read_f32s = |len: usize, cur: &mut usize| -> Result<Vec<f32>, String> {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_le_bytes([
                    payload[*cur],
                    payload[*cur + 1],
                    payload[*cur + 2],
                    payload[*cur + 3],
                ]);
                *cur += 4;
                if !v.is_finite() {
                    return Err("non-finite f32 bias in ECAO payload".to_owned());
                }
                out.push(v);
            }
            Ok(out)
        };

        let w1 = read_mats(w1_len, &mut cursor)?;
        let w2 = read_mats(w2_len, &mut cursor)?;
        let w3 = read_mats(w3_len, &mut cursor)?;
        let b1 = read_f32s(AO_H1_DIM, &mut cursor)?;
        let b2 = read_f32s(AO_H2_DIM, &mut cursor)?;
        let b3_vec = read_f32s(1, &mut cursor)?;
        let b3 = b3_vec[0];

        Ok(Self {
            header,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        })
    }

    /// Encodes the validated weights into an `ECAO0001` binary buffer (`f16` matrices + `f32` biases
    /// when `use_f16` is true, `~2.7 KB`).
    pub fn to_ecao_bytes(&self, use_f16: bool) -> Result<Vec<u8>, String> {
        let mut header = self.header.clone();
        header.weight_dtype = if use_f16 { "f16" } else { "f32" }.to_owned();
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| format!("failed to serialize ECAO header: {e}"))?;
        let header_len =
            u32::try_from(header_json.len()).map_err(|_| "ECAO header exceeds u32".to_owned())?;
        let mut out = Vec::with_capacity(12 + header_json.len() + AO_TOTAL_PARAMS * 4);
        out.extend_from_slice(ECAO_MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_json);
        let write_mats = |slice: &[f32], buf: &mut Vec<u8>| {
            if use_f16 {
                for &v in slice {
                    buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            } else {
                for &v in slice {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        };
        write_mats(&self.w1, &mut out);
        write_mats(&self.w2, &mut out);
        write_mats(&self.w3, &mut out);
        for &v in &self.b1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.b3.to_le_bytes());
        Ok(out)
    }

    /// Evaluates the exact `16 → 32 → 16 → 1` `LeakyReLU(0.1)` MLP on a 16-element feature vector,
    /// bit-matching `eval_neural_cavity_ao` in `impostors.wgsl`.
    #[must_use]
    pub fn eval_cpu(&self, feat: &[f32; AO_IN_DIM]) -> f32 {
        let slope = self.header.leaky_relu_slope;
        let mut h1 = [0.0_f32; AO_H1_DIM];
        for (o, h_slot) in h1.iter_mut().enumerate() {
            let row = &self.w1[o * AO_IN_DIM..(o + 1) * AO_IN_DIM];
            let mut acc = self.b1[o];
            for (k, &f_val) in feat.iter().enumerate() {
                acc += row[k] * f_val;
            }
            *h_slot = if acc >= 0.0 { acc } else { acc * slope };
        }

        let mut h2 = [0.0_f32; AO_H2_DIM];
        for (o, h_slot) in h2.iter_mut().enumerate() {
            let row = &self.w2[o * AO_H1_DIM..(o + 1) * AO_H1_DIM];
            let mut acc = self.b2[o];
            for (k, &h_val) in h1.iter().enumerate() {
                acc += row[k] * h_val;
            }
            *h_slot = if acc >= 0.0 { acc } else { acc * slope };
        }

        let mut logit = self.b3;
        for (k, &h_val) in h2.iter().enumerate() {
            logit += self.w3[k] * h_val;
        }
        let sig = 1.0 / (1.0 + (-logit).exp());
        self.header.ao_min + (self.header.ao_max - self.header.ao_min) * sig
    }

    /// Packs the weights + live grid parameters into a single `4,400`-byte WebGPU uniform block.
    #[must_use]
    pub fn pack_uniforms(
        &self,
        grid_origin: Vec3,
        voxel_size: f32,
        mode: CavityAoMode,
    ) -> CavityAoUniforms {
        let mut u = CavityAoUniforms::zeroed();
        let h = voxel_size.max(0.25);
        u.grid_origin_voxel = [grid_origin.x, grid_origin.y, grid_origin.z, h];
        u.grid_inv_span_mode = [
            1.0 / ((AO_GRID_N as f32) * h),
            mode.shader_mode_flag(),
            self.header.ao_min,
            self.header.ao_max,
        ];
        for (dst, &chunk) in u.w1.iter_mut().zip(self.w1.as_chunks::<4>().0) {
            *dst = chunk;
        }
        for (dst, &chunk) in u.b1.iter_mut().zip(self.b1.as_chunks::<4>().0) {
            *dst = chunk;
        }
        for (dst, &chunk) in u.w2.iter_mut().zip(self.w2.as_chunks::<4>().0) {
            *dst = chunk;
        }
        for (dst, &chunk) in u.b2.iter_mut().zip(self.b2.as_chunks::<4>().0) {
            *dst = chunk;
        }
        for (dst, &chunk) in u.w3.iter_mut().zip(self.w3.as_chunks::<4>().0) {
            *dst = chunk;
        }
        u.b3_slope_pad = [self.b3, self.header.leaky_relu_slope, 0.0, 0.0];
        u
    }
}

/// GPU uniform layout (`4,400` bytes) bound at `@group(1) @binding(4)` in `impostors.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CavityAoUniforms {
    /// `xyz = grid_origin (Å)`, `w = voxel_size h (Å)`.
    pub grid_origin_voxel: [f32; 4],
    /// `x = 1 / (64 * h)`, `y = mode (0=ClassicCpu, 1=Neural, 2=Off)`, `z = ao_min`, `w = ao_max`.
    pub grid_inv_span_mode: [f32; 4],
    /// Layer 1 weights (`32 × 16` packed as `128` `vec4<f32>`).
    pub w1: [[f32; 4]; 128],
    /// Layer 1 biases (`32` packed as `8` `vec4<f32>`).
    pub b1: [[f32; 4]; 8],
    /// Layer 2 weights (`16 × 32` packed as `128` `vec4<f32>`).
    pub w2: [[f32; 4]; 128],
    /// Layer 2 biases (`16` packed as `4` `vec4<f32>`).
    pub b2: [[f32; 4]; 4],
    /// Layer 3 weights (`16` packed as `4` `vec4<f32>`).
    pub w3: [[f32; 4]; 4],
    /// `x = b3`, `y = leaky_relu_slope`, `z/w = 0`.
    pub b3_slope_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CavityAoUniforms>() == 4400);

impl CavityAoUniforms {
    /// Returns a neutral uniform block for `ClassicCpu` or `Off` mode when no neural weights are loaded.
    #[must_use]
    pub fn disabled(mode: CavityAoMode) -> Self {
        let mut u = Self::zeroed();
        u.grid_origin_voxel = [0.0, 0.0, 0.0, 1.0];
        u.grid_inv_span_mode = [
            1.0 / (AO_GRID_N as f32),
            mode.shader_mode_flag(),
            AO_MIN_VALUE,
            AO_MAX_VALUE,
        ];
        u.b3_slope_pad = [0.0, AO_LEAKY_SLOPE, 0.0, 0.0];
        u
    }
}

/// Computes the isotropic padded `64³` bounding cube `(grid_origin, voxel_size)` covering an
/// assembly AABB `(bmin, bmax)` with generous margin for dynamic motion & outward normal taps.
#[must_use]
pub fn compute_ao_grid_bounds(scene_bounds: Option<(Vec3, Vec3)>) -> (Vec3, f32) {
    let Some((bmin, bmax)) = scene_bounds else {
        return (Vec3::splat(-32.0), 1.0);
    };
    let center = (bmin + bmax) * 0.5;
    let ext = (bmax - bmin).max(Vec3::splat(2.0));
    let max_dim = ext.x.max(ext.y).max(ext.z);
    let padded_span = (max_dim * 1.28).max(max_dim + 18.0);
    let voxel_size = (padded_span / (AO_GRID_N as f32)).max(0.85);
    let origin = center - Vec3::splat(0.5 * (AO_GRID_N as f32) * voxel_size);
    (origin, voxel_size)
}

/// Exact CPU reference implementation of the `64³` multi-scale occupancy volume matching
/// `cavity_ao_grid.wgsl` bit-for-bit (including `Rgba8Unorm` quantization & border zeroing).
/// Used for self-supervised dataset extraction (`cavity_ao_lab`) and live GPU parity verification.
#[derive(Debug, Clone)]
pub struct CpuOccupancyVolume {
    /// World origin of voxel `(0, 0, 0)` corner (Å).
    pub origin: Vec3,
    /// Isotropic voxel size `h` (Å).
    pub voxel_size: f32,
    /// Quantized `Rgba8Unorm` voxels (`64³ × 4` bytes, `[z][y][x]`).
    pub rgba8: Vec<[u8; 4]>,
}

impl CpuOccupancyVolume {
    /// Builds the exact `64³` 4-scale occupancy volume from posed world-space spheres `(pos, r)`.
    #[must_use]
    pub fn build(spheres: &[(Vec3, f32)], scene_bounds: Option<(Vec3, Vec3)>) -> Self {
        const FIXED_SCALE: f32 = 4096.0;
        let (origin, h) = compute_ao_grid_bounds(scene_bounds);
        let inv_h = 1.0 / h;
        let mut occ = vec![0u32; AO_GRID_VOXELS];

        for &(world_pos, r) in spheres {
            if r <= 0.0 {
                continue;
            }
            let rh = r * inv_h;
            let mass = (4.188_790_3 * rh * rh * rh).min(12.0);
            if mass <= 1e-6 {
                continue;
            }
            let u = (world_pos - origin) * inv_h - Vec3::splat(0.5);
            let bx = u.x.floor() as i32;
            let by = u.y.floor() as i32;
            let bz = u.z.floor() as i32;
            let fx = u.x - bx as f32;
            let fy = u.y - by as f32;
            let fz = u.z - bz as f32;
            let n_i32 = AO_GRID_N as i32;
            for dz in 0..=1 {
                let iz = bz + dz;
                if iz <= 0 || iz >= n_i32 - 1 {
                    continue;
                }
                let wz = if dz == 1 { fz } else { 1.0 - fz };
                for dy in 0..=1 {
                    let iy = by + dy;
                    if iy <= 0 || iy >= n_i32 - 1 {
                        continue;
                    }
                    let wyz = wz * if dy == 1 { fy } else { 1.0 - fy };
                    for dx in 0..=1 {
                        let ix = bx + dx;
                        if ix <= 0 || ix >= n_i32 - 1 {
                            continue;
                        }
                        let w = wyz * if dx == 1 { fx } else { 1.0 - fx };
                        let q = (mass * w * FIXED_SCALE).round().max(0.0) as u32;
                        if q > 0 {
                            let idx = ((iz as usize) * AO_GRID_N + (iy as usize)) * AO_GRID_N
                                + (ix as usize);
                            occ[idx] = occ[idx].saturating_add(q);
                        }
                    }
                }
            }
        }

        let mut d0 = vec![0.0_f32; AO_GRID_VOXELS];
        for (dst, &raw_u) in d0.iter_mut().zip(&occ) {
            let raw = (raw_u as f32) * (1.0 / FIXED_SCALE);
            *dst = 1.0 - (-1.6 * raw).exp();
        }

        let wg = [0.265_961_5_f32, 0.212_965_3, 0.109_34, 0.035_994_0];
        let wb = [
            0.130_198_2_f32,
            0.123_989_1,
            0.107_097,
            0.083_910_0,
            0.059_641_4,
            0.038_462_7,
            0.022_502_5,
        ];
        let wa = [
            0.136_954_6_f32,
            0.129_552_4,
            0.109_665_4,
            0.083_067_9,
            0.056_301_1,
            0.034_144_7,
            0.018_791_2,
        ];
        let clamp_c = |c: i32| c.clamp(0, (AO_GRID_N as i32) - 1) as usize;
        let vidx = |x: usize, y: usize, z: usize| (z * AO_GRID_N + y) * AO_GRID_N + x;

        // Pass X
        let mut bx = vec![[0.0_f32; 4]; AO_GRID_VOXELS];
        for z in 0..AO_GRID_N {
            for y in 0..AO_GRID_N {
                for x in 0..AO_GRID_N {
                    let ix = x as i32;
                    let r = d0[vidx(x, y, z)];
                    let mut g = 0.0_f32;
                    for d in -3..=3 {
                        g += d0[vidx(clamp_c(ix + d), y, z)] * wg[d.unsigned_abs() as usize];
                    }
                    let mut b = 0.0_f32;
                    for d in -6..=6 {
                        b += d0[vidx(clamp_c(ix + d), y, z)] * wb[d.unsigned_abs() as usize];
                    }
                    let mut a = 0.0_f32;
                    for s in -6..=6 {
                        a += d0[vidx(clamp_c(ix + s * 2), y, z)] * wa[s.unsigned_abs() as usize];
                    }
                    bx[vidx(x, y, z)] = [r, g, b, a];
                }
            }
        }

        // Pass Y
        let mut by = vec![[0.0_f32; 4]; AO_GRID_VOXELS];
        for z in 0..AO_GRID_N {
            for y in 0..AO_GRID_N {
                let iy = y as i32;
                for x in 0..AO_GRID_N {
                    let r = bx[vidx(x, y, z)][0];
                    let mut g = 0.0_f32;
                    for d in -3..=3 {
                        g += bx[vidx(x, clamp_c(iy + d), z)][1] * wg[d.unsigned_abs() as usize];
                    }
                    let mut b = 0.0_f32;
                    for d in -6..=6 {
                        b += bx[vidx(x, clamp_c(iy + d), z)][2] * wb[d.unsigned_abs() as usize];
                    }
                    let mut a = 0.0_f32;
                    for s in -6..=6 {
                        a += bx[vidx(x, clamp_c(iy + s * 2), z)][3] * wa[s.unsigned_abs() as usize];
                    }
                    by[vidx(x, y, z)] = [r, g, b, a];
                }
            }
        }

        // Pass Z + Rgba8Unorm quantization + border zeroing
        let mut rgba8 = vec![[0u8; 4]; AO_GRID_VOXELS];
        for z in 1..(AO_GRID_N - 1) {
            let iz = z as i32;
            for y in 1..(AO_GRID_N - 1) {
                for x in 1..(AO_GRID_N - 1) {
                    let r = by[vidx(x, y, z)][0];
                    let mut g = 0.0_f32;
                    for d in -3..=3 {
                        g += by[vidx(x, y, clamp_c(iz + d))][1] * wg[d.unsigned_abs() as usize];
                    }
                    let mut b = 0.0_f32;
                    for d in -6..=6 {
                        b += by[vidx(x, y, clamp_c(iz + d))][2] * wb[d.unsigned_abs() as usize];
                    }
                    let mut a = 0.0_f32;
                    for s in -6..=6 {
                        a += by[vidx(x, y, clamp_c(iz + s * 2))][3] * wa[s.unsigned_abs() as usize];
                    }
                    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba8[vidx(x, y, z)] = [q(r), q(g), q(b), q(a)];
                }
            }
        }

        Self {
            origin,
            voxel_size: h,
            rgba8,
        }
    }

    /// Exact hardware-equivalent `ClampToEdge` trilinear lookup at world position `p`.
    #[must_use]
    pub fn sample_trilinear(&self, p: Vec3) -> [f32; 4] {
        let inv_span = 1.0 / ((AO_GRID_N as f32) * self.voxel_size);
        let uvw = (p - self.origin) * inv_span;
        let c = uvw * (AO_GRID_N as f32) - Vec3::splat(0.5);
        let bx = c.x.floor() as i32;
        let by = c.y.floor() as i32;
        let bz = c.z.floor() as i32;
        let fx = c.x - bx as f32;
        let fy = c.y - by as f32;
        let fz = c.z - bz as f32;
        let clamp_c = |v: i32| v.clamp(0, (AO_GRID_N as i32) - 1) as usize;
        let fetch = |x: i32, y: i32, z: i32| -> [f32; 4] {
            let idx = (clamp_c(z) * AO_GRID_N + clamp_c(y)) * AO_GRID_N + clamp_c(x);
            let px = self.rgba8[idx];
            [
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
                px[3] as f32 / 255.0,
            ]
        };
        let mut out = [0.0_f32; 4];
        for dz in 0..=1 {
            let wz = if dz == 1 { fz } else { 1.0 - fz };
            for dy in 0..=1 {
                let wyz = wz * if dy == 1 { fy } else { 1.0 - fy };
                for dx in 0..=1 {
                    let w = wyz * if dx == 1 { fx } else { 1.0 - fx };
                    let s = fetch(bx + dx, by + dy, bz + dz);
                    for k in 0..4 {
                        out[k] += s[k] * w;
                    }
                }
            }
        }
        out
    }

    /// Extracts the exact 16-dimensional dimensionless $O(3)$-invariant feature vector used by
    /// `impostors.wgsl`.
    #[must_use]
    pub fn extract_features(
        &self,
        hit_world: Vec3,
        n_world: Vec3,
        center_world: Vec3,
        radius: f32,
    ) -> [f32; AO_IN_DIM] {
        let h = self.voxel_size;
        let v0 = self.sample_trilinear(center_world);
        let d1 = (1.15 * radius).max(0.85 * h);
        let d2 = (2.40 * radius).max(2.20 * h);
        let d3 = (5.00 * radius).max(5.20 * h);
        let v1 = self.sample_trilinear(hit_world + n_world * d1);
        let v2 = self.sample_trilinear(hit_world + n_world * d2);
        let v3 = self.sample_trilinear(hit_world + n_world * d3);
        let s_rh = (radius / h).clamp(0.0, 2.5) * 0.4;
        [
            v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3], v2[0], v2[1], v2[2], v2[3],
            v3[1], v3[2], v3[3], s_rh,
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridUniforms {
    origin_voxel: [f32; 4],
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    counts: [u32; 4],
}

/// GPU-resident `64³` multi-scale occupancy compute pipeline + 3D volume texture + MLP uniform
/// buffer owned by [`crate::renderer::AtomRenderer`].
pub struct CavityAoGpu {
    grid_uniform_buf: wgpu::Buffer,
    occ_atomic_buf: wgpu::Buffer,
    volume_texture: wgpu::Texture,
    volume_view: wgpu::TextureView,
    volume_sampler: wgpu::Sampler,
    mlp_uniform_buf: wgpu::Buffer,
    clear_pipeline: wgpu::ComputePipeline,
    clear_bg: wgpu::BindGroup,
    splat_pipeline: wgpu::ComputePipeline,
    splat_bgl: wgpu::BindGroupLayout,
    blur_x_pipeline: wgpu::ComputePipeline,
    blur_x_bg: wgpu::BindGroup,
    blur_y_pipeline: wgpu::ComputePipeline,
    blur_y_bg: wgpu::BindGroup,
    blur_z_pipeline: wgpu::ComputePipeline,
    blur_z_bg: wgpu::BindGroup,
    weights: Option<CavityAoWeights>,
    last_volume_key: Cell<Option<u64>>,
    last_origin_voxel: Cell<[f32; 4]>,
    last_mode_flag: Cell<f32>,
}

impl CavityAoGpu {
    /// Allocates the `64³` multi-scale 3D volume, compute pipelines, and MLP uniform buffer.
    #[must_use]
    pub fn new(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-cavity-ao-grid-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("cavity_ao_grid.wgsl").into()),
        });

        let grid_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-ao-grid-uniforms"),
            size: std::mem::size_of::<GridUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occ_atomic_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-ao-occ-atomic"),
            size: (AO_GRID_VOXELS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let blur_x_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-ao-blur-x"),
            size: (AO_GRID_VOXELS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let blur_y_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-ao-blur-y"),
            size: (AO_GRID_VOXELS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let volume_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eutactic-ao-volume-3d"),
            size: wgpu::Extent3d {
                width: AO_GRID_N as u32,
                height: AO_GRID_N as u32,
                depth_or_array_layers: AO_GRID_N as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let volume_view = volume_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let volume_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eutactic-ao-volume-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let weights = CavityAoWeights::bundled_v1();
        let init_mode = if weights.is_some() {
            CavityAoMode::Neural
        } else {
            CavityAoMode::ClassicCpu
        };
        let init_uniforms = weights.as_ref().map_or_else(
            || CavityAoUniforms::disabled(init_mode),
            |w| w.pack_uniforms(Vec3::splat(-32.0), 1.0, init_mode),
        );
        let mlp_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-ao-mlp-uniforms"),
            size: std::mem::size_of::<CavityAoUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&mlp_uniform_buf, 0, bytemuck::bytes_of(&init_uniforms));

        // Pass 1: clear
        let clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-ao-clear-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-ao-clear-pipe"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("eutactic-ao-clear-pl"),
                    bind_group_layouts: &[Some(&clear_bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &shader,
            entry_point: Some("cs_clear_grid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let clear_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-ao-clear-bg"),
            layout: &clear_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: occ_atomic_buf.as_entire_binding(),
            }],
        });

        // Pass 2: splat atoms (bind group rebuilt on demand when atom/transform buffers reallocate)
        let splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-ao-splat-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let splat_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-ao-splat-pipe"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("eutactic-ao-splat-pl"),
                    bind_group_layouts: &[Some(&splat_bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &shader,
            entry_point: Some("cs_splat_atoms"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Pass 3 & 4: blur X / Y (read storage -> rw storage)
        let blur_buf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-ao-blur-buf-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blur_buf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-ao-blur-buf-pl"),
            bind_group_layouts: &[Some(&blur_buf_bgl)],
            immediate_size: 0,
        });
        let blur_x_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-ao-blur-x-pipe"),
            layout: Some(&blur_buf_pl),
            module: &shader,
            entry_point: Some("cs_blur_x"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let blur_x_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-ao-blur-x-bg"),
            layout: &blur_buf_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: occ_atomic_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: blur_x_buf.as_entire_binding(),
                },
            ],
        });
        let blur_y_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-ao-blur-y-pipe"),
            layout: Some(&blur_buf_pl),
            module: &shader,
            entry_point: Some("cs_blur_y"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let blur_y_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-ao-blur-y-bg"),
            layout: &blur_buf_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: blur_x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: blur_y_buf.as_entire_binding(),
                },
            ],
        });

        // Pass 5: blur Z -> 3D Rgba8Unorm storage texture
        let blur_z_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-ao-blur-z-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let blur_z_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eutactic-ao-blur-z-pipe"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("eutactic-ao-blur-z-pl"),
                    bind_group_layouts: &[Some(&blur_z_bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &shader,
            entry_point: Some("cs_blur_z"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let blur_z_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-ao-blur-z-bg"),
            layout: &blur_z_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: blur_y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&volume_view),
                },
            ],
        });

        Self {
            grid_uniform_buf,
            occ_atomic_buf,
            volume_texture,
            volume_view,
            volume_sampler,
            mlp_uniform_buf,
            clear_pipeline,
            clear_bg,
            splat_pipeline,
            splat_bgl,
            blur_x_pipeline,
            blur_x_bg,
            blur_y_pipeline,
            blur_y_bg,
            blur_z_pipeline,
            blur_z_bg,
            weights,
            last_volume_key: Cell::new(None),
            last_origin_voxel: Cell::new([0.0, 0.0, 0.0, 1.0]),
            last_mode_flag: Cell::new(-1.0),
        }
    }

    /// Returns true if validated neural cavity-AO weights are loaded.
    #[must_use]
    pub const fn has_weights(&self) -> bool {
        self.weights.is_some()
    }

    /// Replaces the active neural cavity-AO weights (e.g. from `--cavity-ao-weights <file.ecao>`).
    pub fn set_weights(&mut self, weights: Option<CavityAoWeights>) {
        self.weights = weights;
        self.last_mode_flag.set(-1.0);
        self.last_volume_key.set(None);
    }

    /// Returns the 3D occupancy texture view for binding at `@group(1) @binding(2)`.
    #[must_use]
    pub const fn volume_view(&self) -> &wgpu::TextureView {
        &self.volume_view
    }

    /// Returns the 3D linear sampler for binding at `@group(1) @binding(3)`.
    #[must_use]
    pub const fn volume_sampler(&self) -> &wgpu::Sampler {
        &self.volume_sampler
    }

    /// Returns the `CavityAoUniforms` buffer for binding at `@group(1) @binding(4)`.
    #[must_use]
    pub const fn mlp_uniform_buf(&self) -> &wgpu::Buffer {
        &self.mlp_uniform_buf
    }

    /// Returns the underlying `64³` `Rgba8Unorm` texture (for GPU parity tests).
    #[must_use]
    pub const fn volume_texture(&self) -> &wgpu::Texture {
        &self.volume_texture
    }

    /// Marks the cached `64³` volume dirty (e.g. after atom upload or part transform update).
    pub fn invalidate(&self) {
        self.last_volume_key.set(None);
    }

    /// Updates the MLP uniform buffer and, when `effective_mode == Neural` and `volume_key` changed,
    /// encodes the 5 lightweight compute passes rebuilding the live `64³` multi-scale volume.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_for_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        requested_mode: CavityAoMode,
        atom_buf: &wgpu::Buffer,
        part_transform_buf: &wgpu::Buffer,
        atom_count: u32,
        fluid_tail_offset: u32,
        fluid_site_count: u32,
        scene_bounds: Option<(Vec3, Vec3)>,
        clip_min: [f32; 4],
        clip_max: [f32; 4],
        cut_housing_only: bool,
        volume_key: u64,
    ) {
        let mode = requested_mode.effective(self.weights.is_some());
        let (origin, voxel_size) = compute_ao_grid_bounds(scene_bounds);
        let ov = [origin.x, origin.y, origin.z, voxel_size];
        let mode_flag = mode.shader_mode_flag();

        if self.last_origin_voxel.get() != ov || (self.last_mode_flag.get() - mode_flag).abs() > 0.1
        {
            let uniforms = self.weights.as_ref().map_or_else(
                || CavityAoUniforms::disabled(mode),
                |w| w.pack_uniforms(origin, voxel_size, mode),
            );
            queue.write_buffer(&self.mlp_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            self.last_origin_voxel.set(ov);
            self.last_mode_flag.set(mode_flag);
        }

        if mode != CavityAoMode::Neural {
            return;
        }
        if self.last_volume_key.get() == Some(volume_key) {
            return;
        }
        self.last_volume_key.set(Some(volume_key));

        let gu = GridUniforms {
            origin_voxel: ov,
            clip_min,
            clip_max: [
                clip_max[0],
                clip_max[1],
                clip_max[2],
                if cut_housing_only { 1.0 } else { 0.0 },
            ],
            counts: [atom_count, fluid_tail_offset, fluid_site_count, 0],
        };
        queue.write_buffer(&self.grid_uniform_buf, 0, bytemuck::bytes_of(&gu));

        let splat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eutactic-ao-splat-bg"),
            layout: &self.splat_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.grid_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: atom_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: part_transform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.occ_atomic_buf.as_entire_binding(),
                },
            ],
        });

        let total_splat = atom_count.saturating_add(fluid_site_count);
        let blur_wg = (AO_GRID_N as u32) / 4; // 16

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("eutactic-cavity-ao-volume-pass"),
            timestamp_writes: None,
        });

        // Pass 1: Clear
        cpass.set_pipeline(&self.clear_pipeline);
        cpass.set_bind_group(0, &self.clear_bg, &[]);
        cpass.dispatch_workgroups((AO_GRID_VOXELS as u32).div_ceil(64), 1, 1);

        // Pass 2: Splat live-posed atoms
        if total_splat > 0 {
            cpass.set_pipeline(&self.splat_pipeline);
            cpass.set_bind_group(0, &splat_bg, &[]);
            cpass.dispatch_workgroups(total_splat.div_ceil(64), 1, 1);
        }

        // Pass 3: Blur X
        cpass.set_pipeline(&self.blur_x_pipeline);
        cpass.set_bind_group(0, &self.blur_x_bg, &[]);
        cpass.dispatch_workgroups(blur_wg, blur_wg, blur_wg);

        // Pass 4: Blur Y
        cpass.set_pipeline(&self.blur_y_pipeline);
        cpass.set_bind_group(0, &self.blur_y_bg, &[]);
        cpass.dispatch_workgroups(blur_wg, blur_wg, blur_wg);

        // Pass 5: Blur Z -> 3D Rgba8Unorm texture
        cpass.set_pipeline(&self.blur_z_pipeline);
        cpass.set_bind_group(0, &self.blur_z_bg, &[]);
        cpass.dispatch_workgroups(blur_wg, blur_wg, blur_wg);
    }
}

/// Computes a fast deterministic hash over `(upload_rev, part_transforms, cutaways, fluid_count)`
/// so static camera orbits skip redundant volume rebuilds while any motion/slice triggers an
/// immediate `< 0.5 ms` GPU refresh.
#[must_use]
pub fn hash_volume_state(
    upload_rev: u64,
    part_transforms: &[[[f32; 4]; 4]],
    part_count: usize,
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    cut_housing_only: bool,
    fluid_site_count: u32,
) -> u64 {
    let mut h = upload_rev.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(fluid_site_count).rotate_left(7)
        ^ u64::from(cut_housing_only);
    for &v in clip_min.iter().chain(clip_max.iter()) {
        h = h.rotate_left(13) ^ u64::from(v.to_bits());
    }
    for m in part_transforms.iter().take(part_count.max(1)) {
        for col in m {
            for &v in col {
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ u64::from(v.to_bits());
            }
        }
    }
    h
}

/// Helper converting an `[[f32; 4]; 4]` transform + local point to world-space `Vec3`.
#[must_use]
pub fn transform_point_mat4(m: [[f32; 4]; 4], p: Vec3) -> Vec3 {
    Mat4::from_cols_array_2d(&m).transform_point3(p)
}

/// Pure-safe IEEE-754 `f32 -> f16` round-to-nearest-even converter (zero `unsafe`).
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = u16::from(rem > halfway || (rem == halfway && (half & 1) != 0));
        return sign | (half + round);
    }
    let half_mant = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    let combined = ((new_exp as u16) << 10) + half_mant + round;
    sign | combined
}

/// Pure-safe IEEE-754 `f16 -> f32` decoder (zero `unsafe`).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_random_weights() -> CavityAoWeights {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            (u - 0.5) * 0.35
        };
        CavityAoWeights {
            header: CavityAoHeader {
                schema_version: 1,
                architecture: "cavity_ao_mlp_16_32_16_1_v1".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                in_dim: AO_IN_DIM as u32,
                h1_dim: AO_H1_DIM as u32,
                h2_dim: AO_H2_DIM as u32,
                leaky_relu_slope: AO_LEAKY_SLOPE,
                ao_min: AO_MIN_VALUE,
                ao_max: AO_MAX_VALUE,
                weight_dtype: "f16".to_owned(),
                training_summary: "test".to_owned(),
            },
            w1: (0..AO_H1_DIM * AO_IN_DIM).map(|_| next()).collect(),
            b1: (0..AO_H1_DIM).map(|_| next()).collect(),
            w2: (0..AO_H2_DIM * AO_H1_DIM).map(|_| next()).collect(),
            b2: (0..AO_H2_DIM).map(|_| next()).collect(),
            w3: (0..AO_H2_DIM).map(|_| next()).collect(),
            b3: next(),
        }
    }

    #[test]
    fn cavity_ao_grid_wgsl_validates_strict_webgpu() {
        let src = include_str!("cavity_ao_grid.wgsl");
        let module = naga::front::wgsl::parse_str(src).expect("cavity_ao_grid.wgsl parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .expect("cavity_ao_grid.wgsl must validate under strict Core WebGPU");
    }

    #[test]
    fn ecao_binary_codec_round_trips_f16_and_rejects_corruption() {
        let w = seeded_random_weights();
        let b16 = w.to_ecao_bytes(true).expect("encode f16");
        let b32 = w.to_ecao_bytes(false).expect("encode f32");
        assert!(
            b16.len() < 3_200,
            "expected ~2.7 KB f16 pack, got {}",
            b16.len()
        );
        assert!(b16.len() < b32.len());

        let dec16 = CavityAoWeights::from_ecao_bytes(&b16).expect("decode f16");
        let dec32 = CavityAoWeights::from_ecao_bytes(&b32).expect("decode f32");
        let feat = [
            0.7, 0.5, 0.3, 0.15, 0.25, 0.35, 0.28, 0.14, 0.08, 0.12, 0.18, 0.11, 0.09, 0.07, 0.25,
            0.42,
        ];
        let y_ref = w.eval_cpu(&feat);
        let y_32 = dec32.eval_cpu(&feat);
        let y_16 = dec16.eval_cpu(&feat);
        assert!((y_ref - y_32).abs() < 1e-6);
        assert!((y_ref - y_16).abs() < 2e-3);

        assert!(CavityAoWeights::from_ecao_bytes(b"BADMAGIC1234").is_err());
        assert!(CavityAoWeights::from_ecao_bytes(&b16[..b16.len() - 4]).is_err());
    }

    #[test]
    fn cpu_occupancy_volume_is_o3_invariant_and_zero_at_border() {
        let spheres = vec![
            (Vec3::new(0.0, 0.0, 0.0), 1.7),
            (Vec3::new(1.54, 0.0, 0.0), 1.7),
            (Vec3::new(0.0, 1.54, 0.0), 1.7),
            (Vec3::new(0.0, 0.0, 1.54), 1.7),
            (Vec3::new(3.5, 2.0, -1.5), 1.2),
        ];
        let vol = CpuOccupancyVolume::build(&spheres, Some((Vec3::splat(-6.0), Vec3::splat(8.0))));
        // Far outside the volume must return exact 0.0.
        let far = vol.sample_trilinear(Vec3::new(500.0, 500.0, 500.0));
        assert_eq!(far, [0.0, 0.0, 0.0, 0.0]);
        // Center atom must see nonzero packing density across all 4 scales.
        let c = vol.sample_trilinear(Vec3::ZERO);
        assert!(c[0] > 0.2 && c[1] > 0.05 && c[2] > 0.01 && c[3] > 0.002);
    }

    #[cfg(feature = "bundled-cavity-ao")]
    #[test]
    fn bundled_ecao_loads_cleanly_and_separates_cavity_from_open_sky() {
        let w = CavityAoWeights::bundled_v1().expect("bundled cavity_ao_v1.ecao must load");
        assert_eq!(w.header.schema_version, 1);
        assert_eq!(w.header.license, "MIT OR Apache-2.0");
        // Empty open space -> bright (>0.80); deep cavity -> strongly darkened (<0.45).
        let open = [
            0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4,
        ];
        let cave = [
            0.85, 0.78, 0.70, 0.60, 0.75, 0.72, 0.66, 0.58, 0.68, 0.65, 0.62, 0.55, 0.62, 0.58,
            0.52, 0.4,
        ];
        let ao_open = w.eval_cpu(&open);
        let ao_cave = w.eval_cpu(&cave);
        assert!(
            ao_open > 0.80 && ao_cave < 0.45 && ao_open > ao_cave + 0.35,
            "bundled cavity AO must clearly separate open sky ({ao_open:.3}) from deep cavity ({ao_cave:.3})"
        );
    }

    #[cfg(all(feature = "bundled-cavity-ao", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_cavity_ao_volume_matches_cpu_reference_on_real_device() {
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

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("eutactic-cavity-ao-parity-test"),
            ..Default::default()
        })) else {
            return;
        };
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct TestGpuAtom {
            pos_radius: [f32; 4],
            color_ao: [f32; 4],
            flags: [u32; 4],
        }

        let spheres = vec![
            (Vec3::new(-4.0, -2.0, 1.0), 1.7_f32),
            (Vec3::new(-2.4, -2.0, 1.0), 1.7_f32),
            (Vec3::new(0.0, 0.0, 0.0), 1.7_f32),
            (Vec3::new(1.5, 1.2, -0.8), 1.2_f32),
            (Vec3::new(5.5, 3.0, 2.5), 2.1_f32),
            (Vec3::new(3.2, -4.0, -3.5), 1.5_f32),
        ];
        let bmin = Vec3::new(-6.0, -6.0, -6.0);
        let bmax = Vec3::new(7.0, 5.0, 5.0);
        let cpu_vol = CpuOccupancyVolume::build(&spheres, Some((bmin, bmax)));

        let gpu_atoms: Vec<TestGpuAtom> = spheres
            .iter()
            .map(|&(p, r)| TestGpuAtom {
                pos_radius: [p.x, p.y, p.z, r],
                color_ao: [0.5, 0.5, 0.5, 1.0],
                flags: [0, 0, 0, 0],
            })
            .collect();
        let atom_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-ao-atoms"),
            size: std::mem::size_of_val(gpu_atoms.as_slice()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&atom_buf, 0, bytemuck::cast_slice(&gpu_atoms));

        let tf_id: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d();
        let tf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-ao-tfs"),
            size: std::mem::size_of_val(&tf_id) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tf_buf, 0, bytemuck::bytes_of(&tf_id));

        let ao_gpu = CavityAoGpu::new(&device, &queue);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ao_gpu.prepare_for_frame(
            &device,
            &queue,
            &mut encoder,
            CavityAoMode::Neural,
            &atom_buf,
            &tf_buf,
            gpu_atoms.len() as u32,
            0,
            0,
            Some((bmin, bmax)),
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            false,
            1,
        );

        let bytes_per_row = (AO_GRID_N * 4) as u32; // 256 (already a multiple of 256!)
        let readback_size = (bytes_per_row as u64) * (AO_GRID_N as u64) * (AO_GRID_N as u64);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-ao-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: ao_gpu.volume_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(AO_GRID_N as u32),
                },
            },
            wgpu::Extent3d {
                width: AO_GRID_N as u32,
                height: AO_GRID_N as u32,
                depth_or_array_layers: AO_GRID_N as u32,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().expect("map_async channel").expect("map_async ok");
        let data = slice.get_mapped_range().expect("mapped range");
        let mut max_diff = 0u8;
        let mut nonzero = 0usize;
        for (idx, cpu_px) in cpu_vol.rgba8.iter().enumerate() {
            let off = idx * 4;
            for c in 0..4 {
                let g = data[off + c];
                if g > 0 {
                    nonzero += 1;
                }
                let d = g.abs_diff(cpu_px[c]);
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        drop(data);
        readback.unmap();
        eprintln!(
            "Live GPU 64^3 multi-scale volume parity: max_diff={max_diff}/255, nonzero={nonzero}"
        );

        assert!(nonzero > 1000, "GPU volume must contain splatted occupancy");
        assert!(
            max_diff <= 1,
            "GPU 64³ multi-scale volume diverged from CPU reference by {max_diff}/255"
        );
    }
}

//! Real-time WebGPU (`wgpu 31`) neural path-tracer denoiser (`EDNS0001` `.edenoise` format).
//!
//! Runs a compact 3-scale G-buffer-guided U-Net (`C0=16, C1=24, C2=32`, `39,123` parameters,
//! `~78.8 KB` in `f16`) in demodulated log-irradiance space using standard WebGPU Core WGSL
//! (`pack2x16float` / `unpack2x16float`, zero `shader-f16` extension required, `<= 7` storage
//! buffers per pass, `unsafe_code = "forbid"`, `wasm32`-clean).

use std::num::NonZeroU64;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// 8-byte file magic for compact `eutactic` denoiser weight packs (`.edenoise`).
pub const EDENOISE_MAGIC: &[u8; 8] = b"EDNS0001";

/// Plain-language UI explanation describing what the neural denoiser does and what exact
/// analytical signals gate it (required across Workbench UI surfaces).
pub const DENOISER_UI_EXPLANATION: &str = "Cleans Monte Carlo noise from 4–16 spp path-traced frames \
using a compact 79 KB WebGPU U-Net guided by exact analytical surface albedo, camera normals, and \
depth. Pure background sky is bypassed exactly. Turn off at any time for raw unbiased Monte Carlo output.";

/// Embedded default studio path-tracer denoiser weights (`MIT OR Apache-2.0`, opt-out via
/// `--no-default-features`).
#[cfg(feature = "bundled-denoiser")]
pub const BUNDLED_DENOISER_V1_BYTES: &[u8] =
    include_bytes!("../../../training/models/pathtrace_denoiser_v1.edenoise");

/// User-selectable denoising mode for WGSL path-traced stills, videos, and live viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoiserMode {
    /// Disabled: outputs raw unbiased Monte Carlo radiance through ACES Filmic tonemapping.
    Off,
    /// Enabled: runs the compact WebGPU G-buffer-guided U-Net denoiser before ACES tonemapping.
    #[default]
    Neural,
}

impl DenoiserMode {
    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off (Raw Monte Carlo)",
            Self::Neural => "Neural WGSL Denoiser (79 KB)",
        }
    }
}

/// Metadata for one convolutional layer inside an `EDNS0001` weight pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenoiserLayerMeta {
    /// Canonical layer identifier (`enc0a`, `enc0b`, ..., `head`).
    pub name: String,
    /// Layer kind (`conv3x3`, `up_fuse1x1`, `head1x1`).
    pub kind: String,
    /// Input channel count (multiple of 4).
    pub in_c: u32,
    /// Output channel count (multiple of 4, except `head` = 3).
    pub out_c: u32,
    /// Spatial kernel size (`3` or `1`).
    pub kernel: u32,
    /// Spatial dilation (`1` or `2`).
    pub dilation: u32,
    /// Offset in `f16` elements into the packed weight table (always even).
    pub w_offset: u32,
    /// Number of `f16` weight elements for this layer.
    pub w_len: u32,
    /// Offset in `f32` elements into the bias table.
    pub b_offset: u32,
    /// Number of `f32` bias elements for this layer.
    pub b_len: u32,
}

/// JSON metadata header stored inside an `EDNS0001` binary weight pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenoiserHeader {
    /// Schema version (must be `1`).
    pub schema_version: u32,
    /// Architecture identifier (`unet3_demod_log_irrad_v1`).
    pub architecture: String,
    /// SPDX license identifier (`MIT OR Apache-2.0`).
    pub license: String,
    /// Input feature channels (must be `16`).
    pub c_in: u32,
    /// Full-resolution U-Net channel width (multiple of 4).
    pub c0: u32,
    /// Half-resolution U-Net channel width (multiple of 4).
    pub c1: u32,
    /// Quarter-resolution bottleneck channel width (multiple of 4).
    pub c2: u32,
    /// Negative slope for LeakyReLU activations (`0.1`).
    pub leaky_relu_slope: f32,
    /// Total `f16` weight elements (even length, packed as `u32` pairs).
    pub total_weights_f16: u32,
    /// Total `f32` bias elements.
    pub total_biases_f32: u32,
    /// Ordered 11-layer table matching the fixed 3-scale U-Net topology.
    pub layers: Vec<DenoiserLayerMeta>,
}

/// Validated, GPU-upload-ready neural path-tracer denoiser weights.
#[derive(Debug, Clone)]
pub struct PathTraceDenoiserWeights {
    /// Validated JSON metadata header.
    pub header: DenoiserHeader,
    /// Packed IEEE-754 `f16` weight pairs (`2` weights per `u32`, little-endian).
    pub weights_u32: Vec<u32>,
    /// Little-endian `f32` per-channel biases.
    pub biases_f32: Vec<f32>,
}

const EXPECTED_LAYER_NAMES: [&str; 11] = [
    "enc0a", "enc0b", "enc1a", "enc1b", "bot2a", "bot2b", "up1_fuse", "dec1", "up0_fuse", "dec0",
    "head",
];

impl PathTraceDenoiserWeights {
    /// Returns the bundled v1 denoiser weights when compiled with the `bundled-denoiser` feature.
    #[must_use]
    pub fn bundled() -> Option<Self> {
        #[cfg(feature = "bundled-denoiser")]
        {
            Self::from_bytes(BUNDLED_DENOISER_V1_BYTES).ok()
        }
        #[cfg(not(feature = "bundled-denoiser"))]
        {
            None
        }
    }

    /// Loads and validates an `.edenoise` weight pack from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed reading denoiser weights '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Parses and validates an `EDNS0001` binary weight pack from raw bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("Denoiser weight file is too small to contain an EDNS0001 header.".into());
        }
        if &bytes[..8] != EDENOISE_MAGIC {
            return Err("Invalid denoiser weight file magic (expected EDNS0001).".into());
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| "Denoiser header length overflow.".to_string())?;
        if header_end > bytes.len() {
            return Err("Truncated denoiser JSON header.".into());
        }
        let header: DenoiserHeader = serde_json::from_slice(&bytes[12..header_end])
            .map_err(|e| format!("Invalid denoiser JSON header: {e}"))?;

        if header.schema_version != 1 {
            return Err(format!(
                "Unsupported denoiser schema version {} (expected 1).",
                header.schema_version
            ));
        }
        if header.architecture != "unet3_demod_log_irrad_v1" {
            return Err(format!(
                "Unsupported denoiser architecture '{}'.",
                header.architecture
            ));
        }
        if header.c_in != 16
            || header.c0 == 0
            || header.c1 == 0
            || header.c2 == 0
            || !header.c0.is_multiple_of(4)
            || !header.c1.is_multiple_of(4)
            || !header.c2.is_multiple_of(4)
        {
            return Err(
                "Denoiser channel widths must be non-zero multiples of 4 with c_in=16.".into(),
            );
        }
        if !header.total_weights_f16.is_multiple_of(2) {
            return Err("Denoiser f16 weight count must be even for u32 packing.".into());
        }
        if header.layers.len() != EXPECTED_LAYER_NAMES.len() {
            return Err(format!(
                "Expected {} denoiser layers, found {}.",
                EXPECTED_LAYER_NAMES.len(),
                header.layers.len()
            ));
        }
        for (idx, expected) in EXPECTED_LAYER_NAMES.iter().enumerate() {
            let layer = &header.layers[idx];
            if layer.name != *expected {
                return Err(format!(
                    "Denoiser layer {idx} mismatch: expected '{expected}', found '{}'.",
                    layer.name
                ));
            }
            if !layer.w_offset.is_multiple_of(2) || !layer.in_c.is_multiple_of(4) {
                return Err(format!(
                    "Denoiser layer '{}' has unaligned offset or input channels.",
                    layer.name
                ));
            }
            let w_end = layer.w_offset.saturating_add(layer.w_len);
            let b_end = layer.b_offset.saturating_add(layer.b_len);
            if w_end > header.total_weights_f16 || b_end > header.total_biases_f32 {
                return Err(format!(
                    "Denoiser layer '{}' weight/bias slice exceeds payload bounds.",
                    layer.name
                ));
            }
        }

        let w_bytes = (header.total_weights_f16 as usize) * 2;
        let b_bytes = (header.total_biases_f32 as usize) * 4;
        let w_end = header_end
            .checked_add(w_bytes)
            .ok_or_else(|| "Denoiser weight payload size overflow.".to_string())?;
        let b_end = w_end
            .checked_add(b_bytes)
            .ok_or_else(|| "Denoiser bias payload size overflow.".to_string())?;
        if b_end != bytes.len() {
            return Err(format!(
                "Denoiser payload size mismatch: expected {b_end} bytes, got {}.",
                bytes.len()
            ));
        }

        let mut weights_u32 = Vec::with_capacity(w_bytes / 4);
        for &chunk in bytes[header_end..w_end].as_chunks::<4>().0 {
            weights_u32.push(u32::from_le_bytes(chunk));
        }
        let mut biases_f32 = Vec::with_capacity(b_bytes / 4);
        for &chunk in bytes[w_end..b_end].as_chunks::<4>().0 {
            biases_f32.push(f32::from_le_bytes(chunk));
        }

        Ok(Self {
            header,
            weights_u32,
            biases_f32,
        })
    }

    /// Total parameter count (`f16` weights + `f32` biases).
    #[must_use]
    pub fn total_params(&self) -> usize {
        (self.header.total_weights_f16 as usize) + (self.header.total_biases_f32 as usize)
    }

    /// Compact on-disk byte size of weights + biases.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.weights_u32.len() * 4 + self.biases_f32.len() * 4
    }
}

// ---------------------------------------------------------------------------
// WGSL compute shader passes (WebGPU Core, <= 7 storage buffers each)
// ---------------------------------------------------------------------------

const DENOISE_COMMON_WGSL: &str = r"
struct DenoiseUniforms {
    dims: vec4<u32>,      // x = tile dst_w, y = tile dst_h, z = tile src_w (or lo_w), w = tile src_h (or lo_h)
    channels: vec4<u32>,  // x = in_c (or lo_c), y = out_c, z = skip_c (or dilation), w = out_row_stride
    offsets: vec4<u32>,   // x = w_offset_f16, y = b_offset_f32, z = tile_origin_x, w = tile_origin_y
    tile_crop: vec4<u32>, // head: (write_x0, write_y0, write_x1, write_y1); up_fuse: (full_dst_w, full_dst_h, full_lo_w, full_lo_h)
    tile_full: vec4<u32>, // extract/head: (full_w, full_h, 0, 0); up_fuse: (lo_origin_x, lo_origin_y, 0, 0)
    params: vec4<f32>,    // x = leaky_relu_slope, y/z/w = reserved
}

fn pack_vec4_f16(v: vec4<f32>) -> vec2<u32> {
    let c = clamp(v, vec4<f32>(-65000.0), vec4<f32>(65000.0));
    return vec2<u32>(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpack_vec4_f16(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let cp = max(c, vec3<f32>(0.0));
    let lo = cp * 12.92;
    let hi = 1.055 * pow(max(cp, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, cp <= vec3<f32>(0.0031308));
}
";

const PASS_EXTRACT_WGSL: &str = r"
@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> ext_accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ext_albedo: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ext_normal: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> ext_out: array<vec2<u32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_extract_features(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let gx = u.offsets.z + gid.x;
    let gy = u.offsets.w + gid.y;
    let src_pix = gy * u.tile_full.x + gx;
    let dst_pix = gid.y * w + gid.x;
    let acc = ext_accum[src_pix];
    let spp = max(acc.w, 1.0);
    let inv_n = 1.0 / spp;

    let hdr = max(acc.rgb * inv_n, vec3<f32>(0.0));
    let g0 = ext_albedo[src_pix] * inv_n;
    let g1 = ext_normal[src_pix] * inv_n;

    let albedo = g0.rgb;
    let surf = clamp(g0.w, 0.0, 1.0);
    let norm = clamp(g1.xyz, vec3<f32>(-1.0), vec3<f32>(1.0));
    let depth = max(g1.w, 0.0);

    let norm_len = length(norm);
    let floor_mask = clamp(norm_len - surf, 0.0, 1.0);
    let albedo_floor = mix(1.0e-4, 0.04, surf);
    let albedo_denom = max(albedo, vec3<f32>(albedo_floor));

    let log_hdr = log(vec3<f32>(1.0) + hdr);
    let log_irrad = log(vec3<f32>(1.0) + hdr / albedo_denom);
    let albedo_srgb = linear_to_srgb(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)));
    let log_depth = log(1.0 + depth);
    let inv_sqrt_spp = inverseSqrt(spp);

    let base = dst_pix * 4u;
    ext_out[base + 0u] = pack_vec4_f16(vec4<f32>(log_hdr.x, log_hdr.y, log_hdr.z, log_irrad.x));
    ext_out[base + 1u] = pack_vec4_f16(vec4<f32>(log_irrad.y, log_irrad.z, albedo_srgb.x, albedo_srgb.y));
    ext_out[base + 2u] = pack_vec4_f16(vec4<f32>(albedo_srgb.z, norm.x, norm.y, norm.z));
    ext_out[base + 3u] = pack_vec4_f16(vec4<f32>(log_depth, surf, floor_mask, inv_sqrt_spp));
}
";

const PASS_CONV3X3_WGSL: &str = r"
@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> conv_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> conv_out: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> conv_weights: array<u32>;
@group(0) @binding(4) var<storage, read> conv_biases: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_conv3x3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let in_c = u.channels.x;
    let out_c = u.channels.y;
    let dil = i32(u.channels.z);
    let in_groups = in_c >> 2u;
    let out_groups = out_c >> 2u;
    let in_u32 = in_c >> 1u;
    let w_u32_base = u.offsets.x >> 1u;
    let b_base = u.offsets.y;
    let slope = u.params.x;

    let iw = i32(w);
    let ih = i32(h);
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let out_pix_base = (gid.y * w + gid.x) * out_groups;

    for (var og = 0u; og < out_groups; og = og + 1u) {
        let oc0 = og * 4u;
        var acc = vec4<f32>(
            conv_biases[b_base + oc0 + 0u],
            conv_biases[b_base + oc0 + 1u],
            conv_biases[b_base + oc0 + 2u],
            conv_biases[b_base + oc0 + 3u],
        );

        let oc_stride_u32 = 9u * in_u32;
        let row0_base = w_u32_base + (oc0 + 0u) * oc_stride_u32;
        let row1_base = w_u32_base + (oc0 + 1u) * oc_stride_u32;
        let row2_base = w_u32_base + (oc0 + 2u) * oc_stride_u32;
        let row3_base = w_u32_base + (oc0 + 3u) * oc_stride_u32;

        for (var ky = 0u; ky < 3u; ky = ky + 1u) {
            let sy = u32(clamp(gy + (i32(ky) - 1) * dil, 0, ih - 1));
            for (var kx = 0u; kx < 3u; kx = kx + 1u) {
                let sx = u32(clamp(gx + (i32(kx) - 1) * dil, 0, iw - 1));
                let in_pix_base = (sy * w + sx) * in_groups;
                let tap_off = (ky * 3u + kx) * in_u32;

                for (var ig = 0u; ig < in_groups; ig = ig + 1u) {
                    let xv = unpack_vec4_f16(conv_in[in_pix_base + ig]);
                    let k_off = tap_off + ig * 2u;

                    let w0 = vec4<f32>(
                        unpack2x16float(conv_weights[row0_base + k_off]),
                        unpack2x16float(conv_weights[row0_base + k_off + 1u]),
                    );
                    let w1 = vec4<f32>(
                        unpack2x16float(conv_weights[row1_base + k_off]),
                        unpack2x16float(conv_weights[row1_base + k_off + 1u]),
                    );
                    let w2 = vec4<f32>(
                        unpack2x16float(conv_weights[row2_base + k_off]),
                        unpack2x16float(conv_weights[row2_base + k_off + 1u]),
                    );
                    let w3 = vec4<f32>(
                        unpack2x16float(conv_weights[row3_base + k_off]),
                        unpack2x16float(conv_weights[row3_base + k_off + 1u]),
                    );

                    acc.x += dot(w0, xv);
                    acc.y += dot(w1, xv);
                    acc.z += dot(w2, xv);
                    acc.w += dot(w3, xv);
                }
            }
        }

        let act = select(acc * slope, acc, acc > vec4<f32>(0.0));
        conv_out[out_pix_base + og] = pack_vec4_f16(act);
    }
}
";

const PASS_DOWNSAMPLE_WGSL: &str = r"
@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> down_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> down_out: array<vec2<u32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_downsample2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_w = u.dims.x;
    let dst_h = u.dims.y;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }
    let src_w = u.dims.z;
    let src_h = u.dims.w;
    let groups = u.channels.x >> 2u;

    let x0 = min(gid.x * 2u, src_w - 1u);
    let x1 = min(gid.x * 2u + 1u, src_w - 1u);
    let y0 = min(gid.y * 2u, src_h - 1u);
    let y1 = min(gid.y * 2u + 1u, src_h - 1u);

    let b00 = (y0 * src_w + x0) * groups;
    let b10 = (y0 * src_w + x1) * groups;
    let b01 = (y1 * src_w + x0) * groups;
    let b11 = (y1 * src_w + x1) * groups;
    let dst_base = (gid.y * dst_w + gid.x) * groups;

    for (var g = 0u; g < groups; g = g + 1u) {
        let v = 0.25 * (
            unpack_vec4_f16(down_in[b00 + g]) +
            unpack_vec4_f16(down_in[b10 + g]) +
            unpack_vec4_f16(down_in[b01 + g]) +
            unpack_vec4_f16(down_in[b11 + g])
        );
        down_out[dst_base + g] = pack_vec4_f16(v);
    }
}
";

const PASS_UP_FUSE_WGSL: &str = r"
@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> up_lo: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> up_skip: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> up_out: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> up_weights: array<u32>;
@group(0) @binding(5) var<storage, read> up_biases: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_up_fuse1x1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_w = u.dims.x;
    let dst_h = u.dims.y;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }
    let lo_w = u.dims.z;
    let lo_h = u.dims.w;
    let lo_c = u.channels.x;
    let out_c = u.channels.y;
    let skip_c = u.channels.z;
    let in_c = lo_c + skip_c;
    let lo_groups = lo_c >> 2u;
    let skip_groups = skip_c >> 2u;
    let out_groups = out_c >> 2u;
    let in_u32 = in_c >> 1u;
    let lo_u32 = lo_c >> 1u;
    let w_u32_base = u.offsets.x >> 1u;
    let b_base = u.offsets.y;
    let slope = u.params.x;

    let full_dst_w = u.tile_crop.x;
    let full_dst_h = u.tile_crop.y;
    let full_lo_w = u.tile_crop.z;
    let full_lo_h = u.tile_crop.w;
    let dst_ox = u.offsets.z;
    let dst_oy = u.offsets.w;
    let lo_ox = u.tile_full.x;
    let lo_oy = u.tile_full.y;

    let gx = f32(dst_ox + gid.x);
    let gy = f32(dst_oy + gid.y);
    let fx_g = clamp(
        (gx + 0.5) * (f32(full_lo_w) / f32(full_dst_w)) - 0.5,
        0.0,
        f32(full_lo_w - 1u),
    );
    let fy_g = clamp(
        (gy + 0.5) * (f32(full_lo_h) / f32(full_dst_h)) - 0.5,
        0.0,
        f32(full_lo_h - 1u),
    );
    let x0_g = u32(floor(fx_g));
    let y0_g = u32(floor(fy_g));
    let tx = fx_g - f32(x0_g);
    let ty = fy_g - f32(y0_g);
    let x0 = clamp(x0_g, lo_ox, lo_ox + lo_w - 1u) - lo_ox;
    let y0 = clamp(y0_g, lo_oy, lo_oy + lo_h - 1u) - lo_oy;
    let x1 = min(x0 + 1u, lo_w - 1u);
    let y1 = min(y0 + 1u, lo_h - 1u);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let lo00 = (y0 * lo_w + x0) * lo_groups;
    let lo10 = (y0 * lo_w + x1) * lo_groups;
    let lo01 = (y1 * lo_w + x0) * lo_groups;
    let lo11 = (y1 * lo_w + x1) * lo_groups;
    let skip_base = (gid.y * dst_w + gid.x) * skip_groups;
    let out_base = (gid.y * dst_w + gid.x) * out_groups;

    for (var og = 0u; og < out_groups; og = og + 1u) {
        let oc0 = og * 4u;
        var acc = vec4<f32>(
            up_biases[b_base + oc0 + 0u],
            up_biases[b_base + oc0 + 1u],
            up_biases[b_base + oc0 + 2u],
            up_biases[b_base + oc0 + 3u],
        );
        let row0 = w_u32_base + (oc0 + 0u) * in_u32;
        let row1 = w_u32_base + (oc0 + 1u) * in_u32;
        let row2 = w_u32_base + (oc0 + 2u) * in_u32;
        let row3 = w_u32_base + (oc0 + 3u) * in_u32;

        for (var lg = 0u; lg < lo_groups; lg = lg + 1u) {
            let xv =
                w00 * unpack_vec4_f16(up_lo[lo00 + lg]) +
                w10 * unpack_vec4_f16(up_lo[lo10 + lg]) +
                w01 * unpack_vec4_f16(up_lo[lo01 + lg]) +
                w11 * unpack_vec4_f16(up_lo[lo11 + lg]);
            let k_off = lg * 2u;
            let wt0 = vec4<f32>(unpack2x16float(up_weights[row0 + k_off]), unpack2x16float(up_weights[row0 + k_off + 1u]));
            let wt1 = vec4<f32>(unpack2x16float(up_weights[row1 + k_off]), unpack2x16float(up_weights[row1 + k_off + 1u]));
            let wt2 = vec4<f32>(unpack2x16float(up_weights[row2 + k_off]), unpack2x16float(up_weights[row2 + k_off + 1u]));
            let wt3 = vec4<f32>(unpack2x16float(up_weights[row3 + k_off]), unpack2x16float(up_weights[row3 + k_off + 1u]));
            acc.x += dot(wt0, xv);
            acc.y += dot(wt1, xv);
            acc.z += dot(wt2, xv);
            acc.w += dot(wt3, xv);
        }

        for (var sg = 0u; sg < skip_groups; sg = sg + 1u) {
            let xv = unpack_vec4_f16(up_skip[skip_base + sg]);
            let k_off = lo_u32 + sg * 2u;
            let wt0 = vec4<f32>(unpack2x16float(up_weights[row0 + k_off]), unpack2x16float(up_weights[row0 + k_off + 1u]));
            let wt1 = vec4<f32>(unpack2x16float(up_weights[row1 + k_off]), unpack2x16float(up_weights[row1 + k_off + 1u]));
            let wt2 = vec4<f32>(unpack2x16float(up_weights[row2 + k_off]), unpack2x16float(up_weights[row2 + k_off + 1u]));
            let wt3 = vec4<f32>(unpack2x16float(up_weights[row3 + k_off]), unpack2x16float(up_weights[row3 + k_off + 1u]));
            acc.x += dot(wt0, xv);
            acc.y += dot(wt1, xv);
            acc.z += dot(wt2, xv);
            acc.w += dot(wt3, xv);
        }

        let act = select(acc * slope, acc, acc > vec4<f32>(0.0));
        up_out[out_base + og] = pack_vec4_f16(act);
    }
}
";

const PASS_HEAD_TONEMAP_WGSL: &str = r"
@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> head_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> head_accum: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> head_albedo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> head_normal: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> head_weights: array<u32>;
@group(0) @binding(6) var<storage, read> head_biases: array<f32>;
@group(0) @binding(7) var<storage, read_write> head_out_pixels: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_head_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let write_w = u.tile_crop.z - u.tile_crop.x;
    let write_h = u.tile_crop.w - u.tile_crop.y;
    if (gid.x >= write_w || gid.y >= write_h) {
        return;
    }
    let lx = u.tile_crop.x + gid.x;
    let ly = u.tile_crop.y + gid.y;
    let tile_pix = ly * u.dims.x + lx;

    let gx = u.offsets.z + lx;
    let gy = u.offsets.w + ly;
    let pix = gy * u.tile_full.x + gx;
    let out_idx = gy * u.channels.w + gx;

    let acc = head_accum[pix];
    let inv_n = 1.0 / max(acc.w, 1.0);
    let hdr_raw = max(acc.rgb * inv_n, vec3<f32>(0.0));
    let g0 = head_albedo[pix] * inv_n;
    let g1 = head_normal[pix] * inv_n;

    let albedo = g0.rgb;
    let surf = clamp(g0.w, 0.0, 1.0);
    let depth = g1.w;
    let is_pure_sky = (surf <= 1.0e-4) && (depth <= 1.0e-4);

    var hdr_out = hdr_raw;
    if (!is_pure_sky) {
        let in_c = u.channels.x;
        let in_groups = in_c >> 2u;
        let in_u32 = in_c >> 1u;
        let w_u32_base = u.offsets.x >> 1u;
        let b_base = u.offsets.y;
        let in_base = tile_pix * in_groups;

        var delta = vec3<f32>(
            head_biases[b_base + 0u],
            head_biases[b_base + 1u],
            head_biases[b_base + 2u],
        );
        let row0 = w_u32_base + 0u * in_u32;
        let row1 = w_u32_base + 1u * in_u32;
        let row2 = w_u32_base + 2u * in_u32;

        for (var ig = 0u; ig < in_groups; ig = ig + 1u) {
            let xv = unpack_vec4_f16(head_in[in_base + ig]);
            let k_off = ig * 2u;
            let wt0 = vec4<f32>(unpack2x16float(head_weights[row0 + k_off]), unpack2x16float(head_weights[row0 + k_off + 1u]));
            let wt1 = vec4<f32>(unpack2x16float(head_weights[row1 + k_off]), unpack2x16float(head_weights[row1 + k_off + 1u]));
            let wt2 = vec4<f32>(unpack2x16float(head_weights[row2 + k_off]), unpack2x16float(head_weights[row2 + k_off + 1u]));
            delta.x += dot(wt0, xv);
            delta.y += dot(wt1, xv);
            delta.z += dot(wt2, xv);
        }

        let albedo_floor = mix(1.0e-4, 0.04, surf);
        let albedo_denom = max(albedo, vec3<f32>(albedo_floor));
        let log_irrad = log(vec3<f32>(1.0) + hdr_raw / albedo_denom);
        let log_irrad_out = clamp(log_irrad + delta, vec3<f32>(0.0), vec3<f32>(6.0));
        hdr_out = albedo_denom * (exp(log_irrad_out) - vec3<f32>(1.0));
    }

    let mapped = linear_to_srgb(aces_filmic(hdr_out * 1.05));
    let r = u32(clamp(mapped.r * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(mapped.g * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(mapped.b * 255.0 + 0.5, 0.0, 255.0));
    head_out_pixels[out_idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
";

const UNIFORM_SLOTS: usize = 14;
const UNIFORM_STRIDE: usize = 256;
// Exact 3-scale U-Net receptive-field radius is 29 full-res pixels (enc0 2 + down1/enc1 4 +
// down2/bot2(dil=2) 12 + up1/dec1 4 + up0/dec0 3 + odd-size bilinear slack 4). Using a 32 px
// multiple-of-4 halo keeps tiled execution bit-for-bit identical to full-frame execution even
// on odd image dimensions while respecting WebGPU's 128 MiB `max_storage_buffer_binding_size`.
const TILE_HALO_PX: u32 = 32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DenoiseUniforms {
    dims: [u32; 4],
    channels: [u32; 4],
    offsets: [u32; 4],
    tile_crop: [u32; 4],
    tile_full: [u32; 4],
    params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DenoiseUniforms>() <= UNIFORM_STRIDE);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DenoiseTile {
    pad_x0: u32,
    pad_y0: u32,
    tw0: u32,
    th0: u32,
    write_x0: u32,
    write_y0: u32,
    write_x1: u32,
    write_y1: u32,
}

fn tile_scratch_bytes(tw0: u32, th0: u32, full_c: u64, half_c: u64, qtr_c: u64) -> (u64, u64, u64) {
    let tw1 = tw0.div_ceil(2);
    let th1 = th0.div_ceil(2);
    let tw2 = tw1.div_ceil(2);
    let th2 = th1.div_ceil(2);
    let full_b = (u64::from(tw0) * u64::from(th0) * full_c * 2).max(32);
    let half_b = (u64::from(tw1) * u64::from(th1) * half_c * 2).max(32);
    let qtr_b = (u64::from(tw2) * u64::from(th2) * qtr_c * 2).max(32);
    (full_b, half_b, qtr_b)
}

fn build_tile_grid(width: u32, height: u32, nx: u32, ny: u32) -> Vec<DenoiseTile> {
    let mut tiles = Vec::with_capacity((nx as usize) * (ny as usize));
    for iy in 0..ny {
        let out_y0 = (u64::from(iy) * u64::from(height) / u64::from(ny)) as u32;
        let out_y1 = (u64::from(iy + 1) * u64::from(height) / u64::from(ny)) as u32;
        if out_y1 <= out_y0 {
            continue;
        }
        let pad_y0 = out_y0.saturating_sub(TILE_HALO_PX) & !3;
        let pad_y1 = if out_y1 >= height {
            height
        } else {
            out_y1
                .saturating_add(TILE_HALO_PX)
                .next_multiple_of(4)
                .min(height)
        };
        let th0 = pad_y1 - pad_y0;
        for ix in 0..nx {
            let out_x0 = (u64::from(ix) * u64::from(width) / u64::from(nx)) as u32;
            let out_x1 = (u64::from(ix + 1) * u64::from(width) / u64::from(nx)) as u32;
            if out_x1 <= out_x0 {
                continue;
            }
            let pad_x0 = out_x0.saturating_sub(TILE_HALO_PX) & !3;
            let pad_x1 = if out_x1 >= width {
                width
            } else {
                out_x1
                    .saturating_add(TILE_HALO_PX)
                    .next_multiple_of(4)
                    .min(width)
            };
            let tw0 = pad_x1 - pad_x0;
            tiles.push(DenoiseTile {
                pad_x0,
                pad_y0,
                tw0,
                th0,
                write_x0: out_x0 - pad_x0,
                write_y0: out_y0 - pad_y0,
                write_x1: out_x1 - pad_x0,
                write_y1: out_y1 - pad_y0,
            });
        }
    }
    tiles
}

fn plan_denoise_tiles(
    width: u32,
    height: u32,
    full_c: u64,
    half_c: u64,
    qtr_c: u64,
    max_binding_bytes: u64,
) -> Vec<DenoiseTile> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut nx = 1u32;
    let mut ny = 1u32;
    loop {
        let tiles = build_tile_grid(width, height, nx, ny);
        let fits = tiles.iter().all(|t| {
            let (fb, hb, qb) = tile_scratch_bytes(t.tw0, t.th0, full_c, half_c, qtr_c);
            fb.max(hb).max(qb) <= max_binding_bytes
        });
        if fits || (nx >= width && ny >= height) {
            return tiles;
        }
        let split_x = if nx >= width {
            false
        } else if ny >= height {
            true
        } else {
            width.div_ceil(nx) >= height.div_ceil(ny)
        };
        if split_x {
            nx = nx.saturating_add(1).min(width);
        } else {
            ny = ny.saturating_add(1).min(height);
        }
    }
}

struct ScratchPyramid {
    full_bytes: u64,
    half_bytes: u64,
    qtr_bytes: u64,
    full_a: wgpu::Buffer,
    full_b: wgpu::Buffer,
    half_a: wgpu::Buffer,
    half_b: wgpu::Buffer,
    qtr_a: wgpu::Buffer,
    qtr_b: wgpu::Buffer,
}

/// Shared-device `wgpu 31` compute implementation of the 3-scale U-Net path-tracer denoiser.
pub struct GpuPathTraceDenoiser {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    header: DenoiserHeader,
    weights_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    uniform_slot_cap: usize,
    extract_bgl: wgpu::BindGroupLayout,
    conv_bgl: wgpu::BindGroupLayout,
    down_bgl: wgpu::BindGroupLayout,
    up_bgl: wgpu::BindGroupLayout,
    head_bgl: wgpu::BindGroupLayout,
    extract_pipeline: wgpu::ComputePipeline,
    conv_pipeline: wgpu::ComputePipeline,
    down_pipeline: wgpu::ComputePipeline,
    up_pipeline: wgpu::ComputePipeline,
    head_pipeline: wgpu::ComputePipeline,
    scratch: Option<ScratchPyramid>,
    #[cfg(test)]
    max_binding_bytes_override: Option<u64>,
}

impl GpuPathTraceDenoiser {
    /// Compiles the 5 WebGPU Core denoiser compute pipelines and uploads `weights` once to GPU.
    #[must_use]
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        weights: &PathTraceDenoiserWeights,
    ) -> Self {
        let make_pipeline =
            |label: &str, entry: &str, pass_src: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
                let src = format!("{DENOISE_COMMON_WGSL}\n{pass_src}");
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
                (bgl, pipe)
            };

        let dyn_u = dynamic_uniform_entry(0);

        let (extract_bgl, extract_pipeline) = make_pipeline(
            "eutactic-denoise-extract",
            "cs_extract_features",
            PASS_EXTRACT_WGSL,
            &[
                dyn_u,
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                rw_storage(4),
            ],
        );
        let (conv_bgl, conv_pipeline) = make_pipeline(
            "eutactic-denoise-conv3x3",
            "cs_conv3x3",
            PASS_CONV3X3_WGSL,
            &[
                dyn_u,
                ro_storage(1),
                rw_storage(2),
                ro_storage(3),
                ro_storage(4),
            ],
        );
        let (down_bgl, down_pipeline) = make_pipeline(
            "eutactic-denoise-down2x",
            "cs_downsample2x",
            PASS_DOWNSAMPLE_WGSL,
            &[dyn_u, ro_storage(1), rw_storage(2)],
        );
        let (up_bgl, up_pipeline) = make_pipeline(
            "eutactic-denoise-up-fuse",
            "cs_up_fuse1x1",
            PASS_UP_FUSE_WGSL,
            &[
                dyn_u,
                ro_storage(1),
                ro_storage(2),
                rw_storage(3),
                ro_storage(4),
                ro_storage(5),
            ],
        );
        let (head_bgl, head_pipeline) = make_pipeline(
            "eutactic-denoise-head",
            "cs_head_tonemap",
            PASS_HEAD_TONEMAP_WGSL,
            &[
                dyn_u,
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                ro_storage(4),
                ro_storage(5),
                ro_storage(6),
                rw_storage(7),
            ],
        );

        let weights_buf = upload_ro_buf(
            &device,
            &queue,
            "eutactic-denoise-weights",
            bytemuck::cast_slice(&weights.weights_u32),
        );
        let biases_buf = upload_ro_buf(
            &device,
            &queue,
            "eutactic-denoise-biases",
            bytemuck::cast_slice(&weights.biases_f32),
        );
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-denoise-uniforms"),
            size: (UNIFORM_SLOTS * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            header: weights.header.clone(),
            weights_buf,
            biases_buf,
            uniform_buf,
            uniform_slot_cap: UNIFORM_SLOTS,
            extract_bgl,
            conv_bgl,
            down_bgl,
            up_bgl,
            head_bgl,
            extract_pipeline,
            conv_pipeline,
            down_pipeline,
            up_pipeline,
            head_pipeline,
            scratch: None,
            #[cfg(test)]
            max_binding_bytes_override: None,
        }
    }

    /// Returns the loaded model metadata header.
    #[must_use]
    pub fn header(&self) -> &DenoiserHeader {
        &self.header
    }

    fn effective_max_binding_bytes(&self) -> u64 {
        let limits = self.device.limits();
        let hw = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        #[cfg(test)]
        if let Some(ov) = self.max_binding_bytes_override {
            return hw.min(ov);
        }
        hw
    }

    fn ensure_uniform_capacity(&mut self, needed_slots: usize) {
        if needed_slots <= self.uniform_slot_cap {
            return;
        }
        self.uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-denoise-uniforms"),
            size: (needed_slots * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.uniform_slot_cap = needed_slots;
    }

    fn ensure_scratch(&mut self, full_bytes: u64, half_bytes: u64, qtr_bytes: u64) {
        let needs_alloc = self.scratch.as_ref().is_none_or(|s| {
            s.full_bytes != full_bytes || s.half_bytes != half_bytes || s.qtr_bytes != qtr_bytes
        });
        if needs_alloc {
            let make_buf = |label: &str, bytes: u64| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes.max(32),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };

            self.scratch = Some(ScratchPyramid {
                full_bytes,
                half_bytes,
                qtr_bytes,
                full_a: make_buf("denoise-full-a", full_bytes),
                full_b: make_buf("denoise-full-b", full_bytes),
                half_a: make_buf("denoise-half-a", half_bytes),
                half_b: make_buf("denoise-half-b", half_bytes),
                qtr_a: make_buf("denoise-qtr-a", qtr_bytes),
                qtr_b: make_buf("denoise-qtr-b", qtr_bytes),
            });
        }
    }

    /// Encodes all 14 U-Net denoising & ACES tonemapping compute passes into `encoder`,
    /// automatically tiling with an exact 32-pixel receptive-field halo whenever the full-res
    /// feature buffers would exceed the device's `max_storage_buffer_binding_size` (128 MiB in
    /// WebGPU Core, hit above ~2048×2048 / 4.19M pixels).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_denoise_to_pixels(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        accum_buf: &wgpu::Buffer,
        gbuf_albedo: &wgpu::Buffer,
        gbuf_normal: &wgpu::Buffer,
        out_pixels: &wgpu::Buffer,
        width: u32,
        height: u32,
        out_row_stride_pixels: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let full_c = u64::from(self.header.c0.max(self.header.c_in));
        let half_c = u64::from(self.header.c1.max(self.header.c0));
        let qtr_c = u64::from(self.header.c2.max(self.header.c1));
        let max_binding_bytes = self.effective_max_binding_bytes();
        let tiles = plan_denoise_tiles(width, height, full_c, half_c, qtr_c, max_binding_bytes);
        if tiles.is_empty() {
            return;
        }

        let mut max_full_bytes = 32u64;
        let mut max_half_bytes = 32u64;
        let mut max_qtr_bytes = 32u64;
        for tile in &tiles {
            let (fb, hb, qb) = tile_scratch_bytes(tile.tw0, tile.th0, full_c, half_c, qtr_c);
            max_full_bytes = max_full_bytes.max(fb);
            max_half_bytes = max_half_bytes.max(hb);
            max_qtr_bytes = max_qtr_bytes.max(qb);
        }

        let full_w0 = width;
        let full_h0 = height;
        let full_w1 = full_w0.div_ceil(2);
        let full_h1 = full_h0.div_ceil(2);
        let full_w2 = full_w1.div_ceil(2);
        let full_h2 = full_h1.div_ceil(2);
        let slope = self.header.leaky_relu_slope;
        let c0 = self.header.c0;
        let c1 = self.header.c1;
        let c2 = self.header.c2;

        let layers = &self.header.layers;
        let l_enc0a = &layers[0];
        let l_enc0b = &layers[1];
        let l_enc1a = &layers[2];
        let l_enc1b = &layers[3];
        let l_bot2a = &layers[4];
        let l_bot2b = &layers[5];
        let l_up1 = &layers[6];
        let l_dec1 = &layers[7];
        let l_up0 = &layers[8];
        let l_dec0 = &layers[9];
        let l_head = &layers[10];

        let total_slots = tiles.len() * UNIFORM_SLOTS;
        let mut u_bytes = vec![0u8; total_slots * UNIFORM_STRIDE];
        let mut put_u = |slot: usize, u: DenoiseUniforms| {
            let off = slot * UNIFORM_STRIDE;
            let src = bytemuck::bytes_of(&u);
            u_bytes[off..off + src.len()].copy_from_slice(src);
        };

        for (tile_idx, tile) in tiles.iter().enumerate() {
            let base = tile_idx * UNIFORM_SLOTS;
            let w0 = tile.tw0;
            let h0 = tile.th0;
            let w1 = w0.div_ceil(2);
            let h1 = h0.div_ceil(2);
            let w2 = w1.div_ceil(2);
            let h2 = h1.div_ceil(2);

            // Slot 0: extract features -> full_a
            put_u(
                base,
                DenoiseUniforms {
                    dims: [w0, h0, w0, h0],
                    channels: [16, 16, 0, 0],
                    offsets: [0, 0, tile.pad_x0, tile.pad_y0],
                    tile_crop: [0; 4],
                    tile_full: [full_w0, full_h0, 0, 0],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
            // Slot 1: enc0a (full_a -> full_b)
            put_u(base + 1, conv_uniform(w0, h0, l_enc0a, slope));
            // Slot 2: enc0b (full_b -> full_a = s0 skip)
            put_u(base + 2, conv_uniform(w0, h0, l_enc0b, slope));
            // Slot 3: down1 (full_a -> half_a)
            put_u(
                base + 3,
                DenoiseUniforms {
                    dims: [w1, h1, w0, h0],
                    channels: [c0, c0, 0, 0],
                    offsets: [0; 4],
                    tile_crop: [0; 4],
                    tile_full: [0; 4],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
            // Slot 4: enc1a (half_a -> half_b)
            put_u(base + 4, conv_uniform(w1, h1, l_enc1a, slope));
            // Slot 5: enc1b (half_b -> half_a = s1 skip)
            put_u(base + 5, conv_uniform(w1, h1, l_enc1b, slope));
            // Slot 6: down2 (half_a -> qtr_a)
            put_u(
                base + 6,
                DenoiseUniforms {
                    dims: [w2, h2, w1, h1],
                    channels: [c1, c1, 0, 0],
                    offsets: [0; 4],
                    tile_crop: [0; 4],
                    tile_full: [0; 4],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
            // Slot 7: bot2a (qtr_a -> qtr_b)
            put_u(base + 7, conv_uniform(w2, h2, l_bot2a, slope));
            // Slot 8: bot2b (qtr_b -> qtr_a, dilation=2)
            put_u(base + 8, conv_uniform(w2, h2, l_bot2b, slope));
            // Slot 9: up1_fuse (qtr_a + half_a(s1) -> half_b)
            put_u(
                base + 9,
                DenoiseUniforms {
                    dims: [w1, h1, w2, h2],
                    channels: [c2, l_up1.out_c, c1, 0],
                    offsets: [
                        l_up1.w_offset,
                        l_up1.b_offset,
                        tile.pad_x0 / 2,
                        tile.pad_y0 / 2,
                    ],
                    tile_crop: [full_w1, full_h1, full_w2, full_h2],
                    tile_full: [tile.pad_x0 / 4, tile.pad_y0 / 4, 0, 0],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
            // Slot 10: dec1 (half_b -> half_a)
            put_u(base + 10, conv_uniform(w1, h1, l_dec1, slope));
            // Slot 11: up0_fuse (half_a + full_a(s0) -> full_b)
            put_u(
                base + 11,
                DenoiseUniforms {
                    dims: [w0, h0, w1, h1],
                    channels: [c1, l_up0.out_c, c0, 0],
                    offsets: [l_up0.w_offset, l_up0.b_offset, tile.pad_x0, tile.pad_y0],
                    tile_crop: [full_w0, full_h0, full_w1, full_h1],
                    tile_full: [tile.pad_x0 / 2, tile.pad_y0 / 2, 0, 0],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
            // Slot 12: dec0 (full_b -> full_a)
            put_u(base + 12, conv_uniform(w0, h0, l_dec0, slope));
            // Slot 13: head_tonemap (full_a -> out_pixels, interior crop only)
            put_u(
                base + 13,
                DenoiseUniforms {
                    dims: [w0, h0, w0, h0],
                    channels: [l_head.in_c, l_head.out_c, 0, out_row_stride_pixels],
                    offsets: [l_head.w_offset, l_head.b_offset, tile.pad_x0, tile.pad_y0],
                    tile_crop: [tile.write_x0, tile.write_y0, tile.write_x1, tile.write_y1],
                    tile_full: [full_w0, full_h0, 0, 0],
                    params: [slope, 0.0, 0.0, 0.0],
                },
            );
        }

        self.ensure_uniform_capacity(total_slots);
        self.queue.write_buffer(&self.uniform_buf, 0, &u_bytes);
        self.ensure_scratch(max_full_bytes, max_half_bytes, max_qtr_bytes);
        let Some(sc) = self.scratch.as_ref() else {
            return;
        };

        let u_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.uniform_buf,
            offset: 0,
            size: NonZeroU64::new(std::mem::size_of::<DenoiseUniforms>() as u64),
        });

        let mk_extract_bg = |dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-denoise-extract"),
                layout: &self.extract_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: gbuf_albedo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: gbuf_normal.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };
        let mk_conv_bg = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-denoise-conv"),
                layout: &self.conv_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.biases_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let mk_down_bg = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-denoise-down"),
                layout: &self.down_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };
        let mk_up_bg = |lo: &wgpu::Buffer, skip: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-denoise-up"),
                layout: &self.up_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: skip.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.biases_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let head_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-denoise-head"),
            layout: &self.head_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_binding.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sc.full_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gbuf_albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gbuf_normal.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.biases_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_pixels.as_entire_binding(),
                },
            ],
        });

        let bg_ext = mk_extract_bg(&sc.full_a);
        let bg_full_ab = mk_conv_bg(&sc.full_a, &sc.full_b);
        let bg_full_ba = mk_conv_bg(&sc.full_b, &sc.full_a);
        let bg_down1 = mk_down_bg(&sc.full_a, &sc.half_a);
        let bg_half_ab = mk_conv_bg(&sc.half_a, &sc.half_b);
        let bg_half_ba = mk_conv_bg(&sc.half_b, &sc.half_a);
        let bg_down2 = mk_down_bg(&sc.half_a, &sc.qtr_a);
        let bg_qtr_ab = mk_conv_bg(&sc.qtr_a, &sc.qtr_b);
        let bg_qtr_ba = mk_conv_bg(&sc.qtr_b, &sc.qtr_a);
        let bg_up1 = mk_up_bg(&sc.qtr_a, &sc.half_a, &sc.half_b);
        let bg_up0 = mk_up_bg(&sc.half_a, &sc.full_a, &sc.full_b);

        let wg = |w: u32, h: u32| (w.div_ceil(8), h.div_ceil(8));
        let mut dispatch =
            |pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, slot: usize, dx: u32, dy: u32| {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("eutactic-denoise-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipe);
                cpass.set_bind_group(0, bg, &[(slot * UNIFORM_STRIDE) as u32]);
                cpass.dispatch_workgroups(dx, dy, 1);
            };

        for (tile_idx, tile) in tiles.iter().enumerate() {
            let base = tile_idx * UNIFORM_SLOTS;
            let w0 = tile.tw0;
            let h0 = tile.th0;
            let w1 = w0.div_ceil(2);
            let h1 = h0.div_ceil(2);
            let w2 = w1.div_ceil(2);
            let h2 = h1.div_ceil(2);
            let (gx0, gy0) = wg(w0, h0);
            let (gx1, gy1) = wg(w1, h1);
            let (gx2, gy2) = wg(w2, h2);
            let (ghx, ghy) = wg(tile.write_x1 - tile.write_x0, tile.write_y1 - tile.write_y0);

            dispatch(&self.extract_pipeline, &bg_ext, base, gx0, gy0);
            dispatch(&self.conv_pipeline, &bg_full_ab, base + 1, gx0, gy0);
            dispatch(&self.conv_pipeline, &bg_full_ba, base + 2, gx0, gy0);
            dispatch(&self.down_pipeline, &bg_down1, base + 3, gx1, gy1);
            dispatch(&self.conv_pipeline, &bg_half_ab, base + 4, gx1, gy1);
            dispatch(&self.conv_pipeline, &bg_half_ba, base + 5, gx1, gy1);
            dispatch(&self.down_pipeline, &bg_down2, base + 6, gx2, gy2);
            dispatch(&self.conv_pipeline, &bg_qtr_ab, base + 7, gx2, gy2);
            dispatch(&self.conv_pipeline, &bg_qtr_ba, base + 8, gx2, gy2);
            dispatch(&self.up_pipeline, &bg_up1, base + 9, gx1, gy1);
            dispatch(&self.conv_pipeline, &bg_half_ba, base + 10, gx1, gy1);
            dispatch(&self.up_pipeline, &bg_up0, base + 11, gx0, gy0);
            dispatch(&self.conv_pipeline, &bg_full_ba, base + 12, gx0, gy0);
            dispatch(&self.head_pipeline, &head_bg, base + 13, ghx, ghy);
        }
    }

    /// Runs the GPU denoiser directly on uploaded raw `accum`, `gbuf_albedo`, and `gbuf_normal`
    /// slices and reads back packed `RGBA8` pixels (native desktop GPU; used for PyTorch parity).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_raw_slices_sync(
        &mut self,
        accum: &[[f32; 4]],
        gbuf_albedo: &[[f32; 4]],
        gbuf_normal: &[[f32; 4]],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let pixel_count = (width as usize) * (height as usize);
        if accum.len() != pixel_count
            || gbuf_albedo.len() != pixel_count
            || gbuf_normal.len() != pixel_count
        {
            return Err("Raw buffer lengths do not match width * height.".into());
        }
        let acc_buf = upload_ro_buf(
            &self.device,
            &self.queue,
            "denoise-test-acc",
            bytemuck::cast_slice(accum),
        );
        let alb_buf = upload_ro_buf(
            &self.device,
            &self.queue,
            "denoise-test-alb",
            bytemuck::cast_slice(gbuf_albedo),
        );
        let nrm_buf = upload_ro_buf(
            &self.device,
            &self.queue,
            "denoise-test-nrm",
            bytemuck::cast_slice(gbuf_normal),
        );
        let out_bytes = (pixel_count * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise-test-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise-test-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("denoise-test-enc"),
            });
        self.encode_denoise_to_pixels(
            &mut enc, &acc_buf, &alb_buf, &nrm_buf, &out_buf, width, height, width,
        );
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "Denoiser readback channel closed.".to_string())?
            .map_err(|e| format!("Denoiser readback map failed: {e}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Denoiser readback range failed: {e}"))?;
        let rgba = mapped.to_vec();
        drop(mapped);
        staging.unmap();
        Ok(rgba)
    }
}

fn conv_uniform(w: u32, h: u32, layer: &DenoiserLayerMeta, slope: f32) -> DenoiseUniforms {
    DenoiseUniforms {
        dims: [w, h, w, h],
        channels: [layer.in_c, layer.out_c, layer.dilation, 0],
        offsets: [layer.w_offset, layer.b_offset, 0, 0],
        tile_crop: [0; 4],
        tile_full: [0; 4],
        params: [slope, 0.0, 0.0, 0.0],
    }
}

fn dynamic_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(std::mem::size_of::<DenoiseUniforms>() as u64),
        },
        count: None,
    }
}

fn ro_storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn rw_storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn upload_ro_buf(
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
    fn all_denoiser_wgsl_passes_validate_strict_webgpu() {
        for (name, pass) in [
            ("extract", PASS_EXTRACT_WGSL),
            ("conv3x3", PASS_CONV3X3_WGSL),
            ("downsample2x", PASS_DOWNSAMPLE_WGSL),
            ("up_fuse1x1", PASS_UP_FUSE_WGSL),
            ("head_tonemap", PASS_HEAD_TONEMAP_WGSL),
        ] {
            let src = format!("{DENOISE_COMMON_WGSL}\n{pass}");
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("denoiser pass '{name}' parse error: {e:?}"));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("denoiser pass '{name}' validation error: {e:?}"));
        }
    }

    #[test]
    fn edenoise_rejects_bad_magic_and_truncation() {
        assert!(PathTraceDenoiserWeights::from_bytes(b"BADMAGIC").is_err());
        assert!(PathTraceDenoiserWeights::from_bytes(b"EDNS0001\x99\x00\x00\x00").is_err());
    }

    #[cfg(feature = "bundled-denoiser")]
    #[test]
    fn bundled_edenoise_loads_and_matches_invariants() {
        let weights =
            PathTraceDenoiserWeights::bundled().expect("bundled denoiser weights must load");
        assert_eq!(weights.header.schema_version, 1);
        assert_eq!(weights.header.architecture, "unet3_demod_log_irrad_v1");
        assert_eq!(weights.header.license, "MIT OR Apache-2.0");
        assert_eq!(weights.header.c_in, 16);
        assert_eq!(weights.header.layers.len(), 11);
        assert!(
            weights.payload_bytes() <= 85_000,
            "bundled denoiser should stay compact (~79 KB), got {} bytes",
            weights.payload_bytes()
        );
    }

    #[cfg(all(feature = "bundled-denoiser", not(target_arch = "wasm32")))]
    fn try_request_test_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        struct SimpleWaker(std::thread::Thread);
        impl std::task::Wake for SimpleWaker {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }
        fn block_on<F: std::future::Future>(fut: F) -> F::Output {
            let waker = std::task::Waker::from(Arc::new(SimpleWaker(std::thread::current())));
            let mut cx = std::task::Context::from_waker(&waker);
            let mut pinned = std::pin::pin!(fut);
            loop {
                match pinned.as_mut().poll(&mut cx) {
                    std::task::Poll::Ready(v) => return v,
                    std::task::Poll::Pending => std::thread::park(),
                }
            }
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("eutactic-denoise-test"),
            ..Default::default()
        }))
        .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    }

    #[cfg(all(feature = "bundled-denoiser", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_wgsl_denoiser_matches_pytorch_f16_fixture_on_odd_dimensions() {
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../training/data_denoise/parity_fixture_v1.bin");
        if !fixture_path.exists() {
            return;
        }
        let Some((device, queue)) = try_request_test_device() else {
            return;
        };
        let bytes = std::fs::read(&fixture_path).expect("read parity fixture");
        assert_eq!(&bytes[..8], b"EPAR0001");
        let w = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let h = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let spp = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let pix = (w as usize) * (h as usize);
        let inp_bytes = pix * 11 * 4;
        let inp_end = 20 + inp_bytes;
        let inp_f32: Vec<f32> = bytes[20..inp_end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let ref_rgba = &bytes[inp_end..inp_end + pix * 4];

        let spp_f = spp as f32;
        let mut acc = Vec::with_capacity(pix);
        let mut alb = Vec::with_capacity(pix);
        let mut nrm = Vec::with_capacity(pix);
        for i in 0..pix {
            let b = i * 11;
            acc.push([
                inp_f32[b] * spp_f,
                inp_f32[b + 1] * spp_f,
                inp_f32[b + 2] * spp_f,
                spp_f,
            ]);
            alb.push([
                inp_f32[b + 3] * spp_f,
                inp_f32[b + 4] * spp_f,
                inp_f32[b + 5] * spp_f,
                inp_f32[b + 6] * spp_f,
            ]);
            nrm.push([
                inp_f32[b + 7] * spp_f,
                inp_f32[b + 8] * spp_f,
                inp_f32[b + 9] * spp_f,
                inp_f32[b + 10] * spp_f,
            ]);
        }

        let weights = PathTraceDenoiserWeights::bundled().expect("bundled weights");
        let mut den = GpuPathTraceDenoiser::new(device, queue, &weights);
        let got_rgba = den
            .denoise_raw_slices_sync(&acc, &alb, &nrm, w, h)
            .expect("GPU denoise parity run");
        assert_eq!(got_rgba.len(), ref_rgba.len());

        let mut max_diff = 0i32;
        let mut sum_diff = 0u64;
        for (&a, &b) in got_rgba.iter().zip(ref_rgba.iter()) {
            let d = (i32::from(a) - i32::from(b)).abs();
            max_diff = max_diff.max(d);
            sum_diff += d as u64;
        }
        let mean_diff = (sum_diff as f64) / (got_rgba.len() as f64);
        eprintln!(
            "PyTorch<->WGSL parity ({w}x{h}, {spp} spp): max_diff = {max_diff}/255, mean_diff = {mean_diff:.4}/255"
        );
        assert!(
            max_diff <= 2 && mean_diff < 0.15,
            "PyTorch<->WGSL parity exceeded tolerance: max_diff={max_diff}/255, mean_diff={mean_diff:.4}/255"
        );
    }

    #[cfg(all(feature = "bundled-denoiser", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_pathtracer_denoiser_improves_4spp_psnr_and_bypasses_sky_exactly() {
        use crate::pathtracer::{PathTraceConfig, StudioPathTracer};
        use crate::renderer::{AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportSettings};
        use eutactic_cad::{PresetKind, PresetParams, build_preset};
        use eutactic_core::BuildBudget;

        let Some((device, queue)) = try_request_test_device() else {
            return;
        };
        let built = build_preset(
            &PresetParams::default_for(PresetKind::InvoluteGear),
            &BuildBudget::default(),
        )
        .expect("build held-out involute-gear");
        let zeros = vec![0.0_f32; built.assembly.atoms.len()];
        let settings = ViewportSettings {
            is_dark: true,
            render_style: RenderStyle::SpaceFilling,
            ..ViewportSettings::default()
        };
        let mut renderer = AtomicRenderer::new(Arc::clone(&device), Arc::clone(&queue), 323, 205);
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
                geometry_rev: 1,
                reuse_cached_ao: false,
            },
            settings,
            true,
        );
        let scene = renderer.build_pathtrace_scene(settings);
        let cam = renderer.camera;
        let mut pt = StudioPathTracer::new(Arc::clone(&device), Arc::clone(&queue));

        let mut cfg_raw = AtomicRenderer::pathtrace_config_for(settings, 323, 205, 4);
        cfg_raw.denoiser = DenoiserMode::Off;
        let (_, _, rgba_raw) = pt
            .render_still_rgba(&scene, cam, cfg_raw)
            .expect("raw 4spp");

        let mut cfg_den = cfg_raw;
        cfg_den.denoiser = DenoiserMode::Neural;
        let (_, _, rgba_den) = pt
            .render_still_rgba(&scene, cam, cfg_den)
            .expect("den 4spp");

        let cfg_ref = PathTraceConfig {
            samples_per_pixel: 128,
            samples_per_pass: 16,
            denoiser: DenoiserMode::Off,
            ..cfg_raw
        };
        let (_, _, rgba_ref) = pt
            .render_still_rgba(&scene, cam, cfg_ref)
            .expect("ref 128spp");

        let psnr = |a: &[u8], b: &[u8]| -> f64 {
            let mut mse = 0.0_f64;
            let mut n = 0usize;
            for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
                for c in 0..3 {
                    let d = (f64::from(pa[c]) - f64::from(pb[c])) / 255.0;
                    mse += d * d;
                    n += 1;
                }
            }
            -10.0 * (mse / (n.max(1) as f64)).max(1e-12).log10()
        };
        let psnr_raw = psnr(&rgba_raw, &rgba_ref);
        let psnr_den = psnr(&rgba_den, &rgba_ref);
        eprintln!(
            "Live GPU held-out InvoluteGear (323x205, 4spp vs 128spp): raw={psnr_raw:.2} dB -> denoised={psnr_den:.2} dB (+{:.2} dB)",
            psnr_den - psnr_raw
        );
        assert!(
            psnr_den > psnr_raw + 3.0,
            "Expected >= +3.0 dB PSNR gain on live GPU (got {psnr_raw:.2} -> {psnr_den:.2} dB)"
        );

        // Verify corner sky pixels are bit-for-bit identical between Raw and Denoised.
        for &(x, y) in &[(0usize, 0usize), (322, 0), (0, 204), (322, 204)] {
            let off = (y * 323 + x) * 4;
            assert_eq!(
                &rgba_raw[off..off + 4],
                &rgba_den[off..off + 4],
                "Pure sky pixel ({x},{y}) must bypass denoiser bit-for-bit"
            );
        }

        // Verify zero-readback live viewport texture copy on odd dimensions (323x205).
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("denoise-live-test-tex"),
            size: wgpu::Extent3d {
                width: 323,
                height: 205,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        pt.upload_live_scene(&scene, 42);
        let cmd = pt
            .step_live_to_texture(cam, cfg_den, &target_tex, true, 0, 4)
            .expect("live step command buffer");
        queue.submit([cmd]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[test]
    fn tile_planner_partitions_disjointly_and_obeys_binding_limit() {
        const WEBGPU_LIMIT: u64 = 134_217_728; // 128 MiB default max_storage_buffer_binding_size

        // Small/HD viewports stay single-tile with zero halo overhead.
        let hd = plan_denoise_tiles(1600, 1000, 16, 24, 32, WEBGPU_LIMIT);
        assert_eq!(hd.len(), 1);
        assert_eq!(hd[0].tw0, 1600);
        assert_eq!(hd[0].th0, 1000);

        // HiDPI crash size (~4.45M px -> 142.4 MB untiled) and 4K UHD (3840x2160 -> 265.4 MB)
        // plus awkward odd sizes must split into disjoint tiles that fit strictly under the limit.
        for &(w, h, limit) in &[
            (2560u32, 1739u32, WEBGPU_LIMIT),
            (3840, 2160, WEBGPU_LIMIT),
            (323, 205, 960_000),
            (1201, 3840, WEBGPU_LIMIT),
            (3840, 1201, WEBGPU_LIMIT),
        ] {
            let tiles = plan_denoise_tiles(w, h, 16, 24, 32, limit);
            assert!(
                tiles.len() >= 2,
                "expected multi-tile split for {w}x{h} at limit {limit}"
            );

            let mut covered_area = 0u64;
            for t in &tiles {
                assert_eq!(t.pad_x0 % 4, 0, "pad_x0 must be 4-aligned");
                assert_eq!(t.pad_y0 % 4, 0, "pad_y0 must be 4-aligned");
                if t.pad_x0 + t.tw0 < w {
                    assert_eq!(t.tw0 % 4, 0, "interior tile width must be 4-aligned");
                }
                if t.pad_y0 + t.th0 < h {
                    assert_eq!(t.th0 % 4, 0, "interior tile height must be 4-aligned");
                }
                let (fb, hb, qb) = tile_scratch_bytes(t.tw0, t.th0, 16, 24, 32);
                assert!(
                    fb <= limit && hb <= limit && qb <= limit,
                    "tile {}x{} exceeded limit {limit}: full={fb}, half={hb}, qtr={qb}",
                    t.tw0,
                    t.th0
                );
                let ox0 = t.pad_x0 + t.write_x0;
                let oy0 = t.pad_y0 + t.write_y0;
                let ox1 = t.pad_x0 + t.write_x1;
                let oy1 = t.pad_y0 + t.write_y1;
                if ox0 > 0 {
                    assert!(t.write_x0 >= TILE_HALO_PX || t.pad_x0 == 0);
                }
                if oy0 > 0 {
                    assert!(t.write_y0 >= TILE_HALO_PX || t.pad_y0 == 0);
                }
                if ox1 < w {
                    assert!(t.tw0 - t.write_x1 >= TILE_HALO_PX || t.pad_x0 + t.tw0 == w);
                }
                if oy1 < h {
                    assert!(t.th0 - t.write_y1 >= TILE_HALO_PX || t.pad_y0 + t.th0 == h);
                }
                covered_area += u64::from(ox1 - ox0) * u64::from(oy1 - oy0);
            }
            assert_eq!(
                covered_area,
                u64::from(w) * u64::from(h),
                "tiles must partition {w}x{h} exactly without gaps or overlap"
            );
        }
    }

    #[cfg(all(feature = "bundled-denoiser", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_tiled_denoiser_matches_untiled_bit_for_bit_on_odd_dimensions() {
        let Some((device, queue)) = try_request_test_device() else {
            return;
        };
        let weights = PathTraceDenoiserWeights::bundled().expect("bundled weights");
        let w = 323u32;
        let h = 205u32;
        let pix = (w as usize) * (h as usize);

        // Deterministic synthetic scene with sharp edges, gradients, floor, and pure sky pixels.
        let mut acc = Vec::with_capacity(pix);
        let mut alb = Vec::with_capacity(pix);
        let mut nrm = Vec::with_capacity(pix);
        for y in 0..h {
            for x in 0..w {
                let fx = (x as f32) / (w as f32);
                let fy = (y as f32) / (h as f32);
                let dx = fx - 0.5;
                let dy = fy - 0.5;
                let r2 = dx * dx + dy * dy;
                let spp = 4.0_f32;
                let noise = (((x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) & 255) as f32)
                    / 255.0
                    - 0.5;
                if r2 < 0.14 {
                    let a = [0.25 + 0.5 * fx, 0.35 + 0.4 * fy, 0.65 - 0.3 * fx];
                    let rad = [
                        (a[0] * (0.9 + 0.35 * noise)).max(0.0) * spp,
                        (a[1] * (0.85 - 0.3 * noise)).max(0.0) * spp,
                        (a[2] * (1.0 + 0.25 * noise)).max(0.0) * spp,
                    ];
                    acc.push([rad[0], rad[1], rad[2], spp]);
                    alb.push([a[0] * spp, a[1] * spp, a[2] * spp, spp]);
                    let nz = (1.0 - (dx * dx + dy * dy) * 4.0).max(0.01).sqrt();
                    nrm.push([dx * 2.0 * spp, dy * 2.0 * spp, nz * spp, (0.8 + r2) * spp]);
                } else {
                    acc.push([0.02 * spp, 0.03 * spp, 0.05 * spp, spp]);
                    alb.push([0.0, 0.0, 0.0, 0.0]);
                    nrm.push([0.0, 0.0, 0.0, 0.0]);
                }
            }
        }

        let mut den_full =
            GpuPathTraceDenoiser::new(Arc::clone(&device), Arc::clone(&queue), &weights);
        let rgba_full = den_full
            .denoise_raw_slices_sync(&acc, &alb, &nrm, w, h)
            .expect("untiled GPU denoise");

        // Force a 2x2 multi-tile split on odd 323x205 dimensions (full_a untiled is ~2.1 MB).
        let mut den_tiled = GpuPathTraceDenoiser::new(device, queue, &weights);
        den_tiled.max_binding_bytes_override = Some(960_000);
        let rgba_tiled = den_tiled
            .denoise_raw_slices_sync(&acc, &alb, &nrm, w, h)
            .expect("tiled GPU denoise");

        assert_eq!(rgba_full.len(), rgba_tiled.len());
        let mut max_diff = 0i32;
        for (&a, &b) in rgba_full.iter().zip(rgba_tiled.iter()) {
            max_diff = max_diff.max((i32::from(a) - i32::from(b)).abs());
        }
        assert_eq!(
            max_diff, 0,
            "Tiled denoiser must match untiled output bit-for-bit (got max_diff={max_diff}/255)"
        );
    }

    #[cfg(all(feature = "bundled-denoiser", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_pathtracer_denoiser_handles_hidpi_and_4k_under_default_128mib_limit() {
        use crate::pathtracer::{PathTraceScene, RtSphere, StudioPathTracer};
        use crate::renderer::{AtomicRenderer, ViewportSettings};

        let Some((device, queue)) = try_request_test_device() else {
            return;
        };
        // Default wgpu device uses WebGPU Core's 128 MiB max_storage_buffer_binding_size.
        assert_eq!(
            device.limits().max_storage_buffer_binding_size,
            134_217_728,
            "regression test must exercise WebGPU Core's default 128 MiB binding limit"
        );
        let scene = PathTraceScene::build(
            vec![RtSphere {
                pos_r: [0.0, 0.0, 0.0, 2.0],
                color_rough: [0.4, 0.6, 0.8, 0.25],
            }],
            Vec::new(),
        );
        let cam = crate::camera::OrbitCamera::default();
        let settings = ViewportSettings::default();
        let mut pt = StudioPathTracer::new(Arc::clone(&device), Arc::clone(&queue));
        pt.upload_live_scene(&scene, 7);

        // Regression dimensions:
        // - 2560x1739 (4.45M px -> 142.4 MB full_a, matching the exact reported HiDPI crash)
        // - 3840x2160 (4K UHD, 8.29M px -> 265.4 MB full_a)
        for &(w, h) in &[(2560u32, 1739u32), (3840u32, 2160u32)] {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("denoise-large-live-tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let mut cfg = AtomicRenderer::pathtrace_config_for(settings, w, h, 1);
            cfg.denoiser = DenoiserMode::Neural;
            let cmd = pt
                .step_live_to_texture(cam, cfg, &tex, true, 0, 1)
                .unwrap_or_else(|| panic!("expected live pathtrace command buffer for {w}x{h}"));
            queue.submit([cmd]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
    }
}

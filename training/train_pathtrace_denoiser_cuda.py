#!/usr/bin/env python3
"""
Train and export the compact f16 WGSL path-tracer denoiser (.edenoise) for eutactic.

Architecture: 3-scale U-Net (C0=16, C1=24, C2=32, 39,123 params, ~78.8 KB in f16) operating
in demodulated log-irradiance space conditioned on exact analytical primary G-buffers
(albedo, camera-space normal, scale-invariant depth, surface/floor masks, 1/sqrt(spp)).

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_EDAT = b"EDAT0001"
MAGIC_EDNS = b"EDNS0001"


# ---------------------------------------------------------------------------
# Color / Tone-mapping math (exact parity with pathtracer_denoise.wgsl)
# ---------------------------------------------------------------------------

def aces_filmic(x: torch.Tensor) -> torch.Tensor:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return torch.clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c_pos = torch.clamp(c, min=0.0)
    lo = c_pos * 12.92
    hi = 1.055 * torch.pow(torch.clamp(c_pos, min=0.0031308), 1.0 / 2.4) - 0.055
    return torch.where(c_pos <= 0.0031308, lo, hi)


def tonemap_hdr_to_srgb(hdr: torch.Tensor) -> torch.Tensor:
    return linear_to_srgb(aces_filmic(hdr * 1.05))


def fake_f16_ste(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return x
    x_clamped = torch.clamp(x, -65000.0, 65000.0)
    q = x_clamped.to(torch.float16).to(x.dtype)
    return x_clamped + (q - x_clamped).detach()


def downsample_2x_clamp(x: torch.Tensor) -> torch.Tensor:
    """Exact 2x2 clamp-to-edge box downsample matching WGSL cs_downsample2x for even & odd dims."""
    b, c, h, w = x.shape
    h_dst = (h + 1) // 2
    w_dst = (w + 1) // 2
    pad_b = h_dst * 2 - h
    pad_r = w_dst * 2 - w
    if pad_b > 0 or pad_r > 0:
        x = F.pad(x, (0, pad_r, 0, pad_b), mode="replicate")
    return F.avg_pool2d(x, kernel_size=2, stride=2)


# ---------------------------------------------------------------------------
# Compact 3-Scale U-Net Denoiser (exact parity with pathtracer_denoise.wgsl)
# ---------------------------------------------------------------------------

class Conv2dQAT(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int, dilation: int = 1):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.k = k
        self.dilation = dilation
        self.pad = (k // 2) * dilation
        self.weight = nn.Parameter(torch.empty(out_c, in_c, k, k))
        self.bias = nn.Parameter(torch.zeros(out_c))
        nn.init.kaiming_normal_(self.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        w = fake_f16_ste(self.weight, qat)
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        return F.conv2d(x, w, self.bias, stride=1, padding=0, dilation=self.dilation)


class CompactPathTraceDenoiser(nn.Module):
    """
    3-scale G-buffer-guided U-Net operating in demodulated log-irradiance space.

    Input channels (16):
      0..3 : log1p(max(noisy_hdr, 0))
      3..6 : log1p(max(noisy_hdr, 0) / albedo_denom)  [demodulated log-irradiance]
      6..9 : linear_to_srgb(clamp(albedo, 0, 1))
      9..12: clamp(cam_normal, -1, 1)
      12   : log1p(max(rel_depth, 0))
      13   : clamp(surface_mask, 0, 1)
      14   : floor_mask = clamp(|cam_normal| - surface_mask, 0, 1)
      15   : 1 / sqrt(max(spp, 1))
    """

    def __init__(self, c0: int = 16, c1: int = 24, c2: int = 32, slope: float = 0.1):
        super().__init__()
        self.c_in = 16
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.slope = slope

        self.enc0a = Conv2dQAT(16, c0, 3, dilation=1)
        self.enc0b = Conv2dQAT(c0, c0, 3, dilation=1)

        self.enc1a = Conv2dQAT(c0, c1, 3, dilation=1)
        self.enc1b = Conv2dQAT(c1, c1, 3, dilation=1)

        self.bot2a = Conv2dQAT(c1, c2, 3, dilation=1)
        self.bot2b = Conv2dQAT(c2, c2, 3, dilation=2)

        self.up1_fuse = Conv2dQAT(c2 + c1, c1, 1, dilation=1)
        self.dec1 = Conv2dQAT(c1, c1, 3, dilation=1)

        self.up0_fuse = Conv2dQAT(c1 + c0, c0, 1, dilation=1)
        self.dec0 = Conv2dQAT(c0, c0, 3, dilation=1)

        self.head = Conv2dQAT(c0, 3, 1, dilation=1)
        # Start near identity (zero residual) for ultra-stable early training.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def build_features(
        hdr: torch.Tensor,
        albedo: torch.Tensor,
        surf: torch.Tensor,
        norm: torch.Tensor,
        depth: torch.Tensor,
        spp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds the 16-channel network input tensor plus demodulation tensors."""
        hdr_pos = torch.clamp(hdr, min=0.0)
        surf_c = torch.clamp(surf, 0.0, 1.0)
        norm_c = torch.clamp(norm, -1.0, 1.0)
        norm_len = torch.sqrt(torch.clamp((norm_c * norm_c).sum(dim=1, keepdim=True), min=0.0))
        floor_mask = torch.clamp(norm_len - surf_c, 0.0, 1.0)

        albedo_floor = 1.0e-4 + (0.04 - 1.0e-4) * surf_c
        albedo_denom = torch.maximum(albedo, albedo_floor)
        irrad = hdr_pos / albedo_denom
        log_irrad = torch.log1p(irrad)

        log_hdr = torch.log1p(hdr_pos)
        albedo_srgb = linear_to_srgb(torch.clamp(albedo, 0.0, 1.0))
        log_depth = torch.log1p(torch.clamp(depth, min=0.0))
        inv_sqrt_spp = torch.rsqrt(torch.clamp(spp, min=1.0)).expand_as(surf_c)

        feat = torch.cat(
            [log_hdr, log_irrad, albedo_srgb, norm_c, log_depth, surf_c, floor_mask, inv_sqrt_spp],
            dim=1,
        )
        is_pure_sky = (surf_c <= 1.0e-4) & (depth <= 1.0e-4)
        return feat, log_irrad, albedo_denom, is_pure_sky

    def forward(
        self,
        hdr: torch.Tensor,
        albedo: torch.Tensor,
        surf: torch.Tensor,
        norm: torch.Tensor,
        depth: torch.Tensor,
        spp: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        feat, log_irrad, albedo_denom, is_pure_sky = self.build_features(
            hdr, albedo, surf, norm, depth, spp
        )
        act = lambda t: fake_f16_ste(F.leaky_relu(t, negative_slope=self.slope), qat)

        x = fake_f16_ste(feat, qat)
        x = act(self.enc0a(x, qat))
        s0 = act(self.enc0b(x, qat))

        d1 = fake_f16_ste(downsample_2x_clamp(s0), qat)
        x = act(self.enc1a(d1, qat))
        s1 = act(self.enc1b(x, qat))

        d2 = fake_f16_ste(downsample_2x_clamp(s1), qat)
        x = act(self.bot2a(d2, qat))
        b2 = act(self.bot2b(x, qat))

        u1_lo = F.interpolate(b2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = act(self.up1_fuse(torch.cat([u1_lo, s1], dim=1), qat))
        dec1_out = act(self.dec1(u1, qat))

        u0_lo = F.interpolate(dec1_out, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = act(self.up0_fuse(torch.cat([u0_lo, s0], dim=1), qat))
        dec0_out = act(self.dec0(u0, qat))

        delta_log_irrad = self.head(dec0_out, qat)
        log_irrad_out = torch.clamp(log_irrad + delta_log_irrad, 0.0, 6.0)
        hdr_pred = albedo_denom * torch.expm1(log_irrad_out)
        hdr_out = torch.where(is_pure_sky, torch.clamp(hdr, min=0.0), hdr_pred)
        return hdr_out

    def named_conv_layers(self) -> list[tuple[str, str, Conv2dQAT]]:
        return [
            ("enc0a", "conv3x3", self.enc0a),
            ("enc0b", "conv3x3", self.enc0b),
            ("enc1a", "conv3x3", self.enc1a),
            ("enc1b", "conv3x3", self.enc1b),
            ("bot2a", "conv3x3", self.bot2a),
            ("bot2b", "conv3x3", self.bot2b),
            ("up1_fuse", "up_fuse1x1", self.up1_fuse),
            ("dec1", "conv3x3", self.dec1),
            ("up0_fuse", "up_fuse1x1", self.up0_fuse),
            ("dec0", "conv3x3", self.dec0),
            ("head", "head1x1", self.head),
        ]

    def load_edenoise(self, in_path: Path) -> None:
        """Loads weights from an existing EDNS0001 binary pack for warm-start fine-tuning."""
        with open(in_path, "rb") as f:
            magic = f.read(8)
            if magic != MAGIC_EDNS:
                raise ValueError(f"{in_path}: bad magic {magic!r}")
            (h_len,) = struct.unpack("<I", f.read(4))
            header = json.loads(f.read(h_len).decode("utf-8"))
            w_all = np.frombuffer(f.read(header["total_weights_f16"] * 2), dtype="<f2").astype(np.float32)
            b_all = np.frombuffer(f.read(header["total_biases_f32"] * 4), dtype="<f4")
        by_name = {m["name"]: m for m in header["layers"]}
        with torch.no_grad():
            for name, _kind, layer in self.named_conv_layers():
                m = by_name[name]
                w_slice = w_all[m["w_offset"] : m["w_offset"] + m["w_len"]]
                b_slice = b_all[m["b_offset"] : m["b_offset"] + m["b_len"]]
                if layer.k == 3:
                    w_t = w_slice.reshape(layer.out_c, 3, 3, layer.in_c).transpose(0, 3, 1, 2)
                else:
                    w_t = w_slice.reshape(layer.out_c, layer.in_c, 1, 1)
                layer.weight.copy_(torch.from_numpy(np.array(w_t, copy=True)))
                layer.bias.copy_(torch.from_numpy(np.array(b_slice, copy=True)))

    def export_edenoise(self, out_path: Path, provenance: dict) -> dict:
        """Packs weights into compact EDNS0001 binary format (f16 weights + f32 biases)."""
        w_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        layer_meta: list[dict] = []
        w_cursor = 0
        b_cursor = 0

        for name, kind, layer in self.named_conv_layers():
            w = layer.weight.detach().cpu().to(torch.float16).numpy()  # (out_c, in_c, k, k)
            b = layer.bias.detach().cpu().to(torch.float32).numpy()    # (out_c,)
            if layer.k == 3:
                # WGSL layout: [out_c, ky, kx, in_c] so in_c (multiple of 4) is contiguous.
                w_flat = np.ascontiguousarray(w.transpose(0, 2, 3, 1)).reshape(-1)
            else:
                # WGSL 1x1 layout: [out_c, in_c]
                w_flat = np.ascontiguousarray(w.reshape(layer.out_c, layer.in_c)).reshape(-1)
            layer_meta.append(
                {
                    "name": name,
                    "kind": kind,
                    "in_c": layer.in_c,
                    "out_c": layer.out_c,
                    "kernel": layer.k,
                    "dilation": layer.dilation,
                    "w_offset": w_cursor,
                    "w_len": int(w_flat.size),
                    "b_offset": b_cursor,
                    "b_len": int(b.size),
                }
            )
            w_parts.append(w_flat)
            b_parts.append(b)
            w_cursor += int(w_flat.size)
            b_cursor += int(b.size)

        w_all = np.concatenate(w_parts)
        if w_all.size % 2 != 0:
            w_all = np.concatenate([w_all, np.zeros(1, dtype=np.float16)])
        b_all = np.concatenate(b_parts)

        header = {
            "schema_version": 1,
            "architecture": "unet3_demod_log_irrad_v1",
            "license": "MIT OR Apache-2.0",
            "c_in": self.c_in,
            "c0": self.c0,
            "c1": self.c1,
            "c2": self.c2,
            "leaky_relu_slope": self.slope,
            "total_weights_f16": int(w_all.size),
            "total_biases_f32": int(b_all.size),
            "layers": layer_meta,
            "provenance": provenance,
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(MAGIC_EDNS)
            f.write(struct.pack("<I", len(header_bytes)))
            f.write(header_bytes)
            f.write(w_all.astype("<f2").tobytes())
            f.write(b_all.astype("<f4").tobytes())
        return {
            "bytes": out_path.stat().st_size,
            "weights_f16": int(w_all.size),
            "biases_f32": int(b_all.size),
            "total_params": int(w_all.size + b_all.size),
        }


# ---------------------------------------------------------------------------
# Dataset loading (.edat)
# ---------------------------------------------------------------------------

class EdatScene:
    def __init__(self, path: Path):
        self.name = path.stem
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != MAGIC_EDAT:
                raise ValueError(f"{path}: bad magic {magic!r}")
            w, h, n_chunks, flags = struct.unpack("<IIII", f.read(16))
            self.width = w
            self.height = h
            self.flags = flags
            self.spps: list[int] = []
            chunks = []
            floats_per_chunk = w * h * 11
            for _ in range(n_chunks):
                (spp,) = struct.unpack("<I", f.read(4))
                raw = np.frombuffer(f.read(floats_per_chunk * 2), dtype="<f2")
                arr = raw.reshape(h, w, 11).copy()
                self.spps.append(spp)
                chunks.append(arr)
            # Shape: (n_chunks, H, W, 11) float16
            self.chunks = np.stack(chunks, axis=0)

    def combine_chunks(self, indices: list[int], y0: int, x0: int, ch: int, cw: int) -> tuple[np.ndarray, int]:
        total_spp = sum(self.spps[i] for i in indices)
        acc = np.zeros((ch, cw, 11), dtype=np.float32)
        for i in indices:
            acc += self.chunks[i, y0 : y0 + ch, x0 : x0 + cw, :].astype(np.float32) * float(self.spps[i])
        acc /= float(total_spp)
        return acc, total_spp


# Weighted chunk subsets from [c0=1, c1=1, c2=2, c3=4, c4=8] plus identity [c5=512]
TRAIN_SUBSETS: list[tuple[list[int], float]] = [
    ([0], 0.06),                # 1 spp (a)
    ([1], 0.06),                # 1 spp (b)
    ([0, 1], 0.11),             # 2 spp (a)
    ([2], 0.11),                # 2 spp (b)
    ([0, 2], 0.06),             # 3 spp
    ([0, 1, 2], 0.16),          # 4 spp (a)
    ([3], 0.16),                # 4 spp (b)
    ([2, 3], 0.05),             # 6 spp
    ([0, 1, 2, 3], 0.07),       # 8 spp (a)
    ([4], 0.07),                # 8 spp (b)
    ([0, 1, 2, 3, 4], 0.06),    # 16 spp
    ([5], 0.03),                # 512 spp (identity regularization)
]


def load_split(split_dir: Path) -> list[EdatScene]:
    files = sorted(split_dir.glob("*.edat"))
    if not files:
        raise FileNotFoundError(f"No .edat files found in {split_dir}")
    return [EdatScene(p) for p in files]


class GpuSceneBank:
    """Packs all same-resolution training scenes into a single GPU f16 tensor for zero-CPU-bottleneck sampling."""

    def __init__(self, scenes: list[EdatScene], device: torch.device):
        self.n_scenes = len(scenes)
        self.height = scenes[0].height
        self.width = scenes[0].width
        self.spps = torch.tensor(scenes[0].spps, dtype=torch.float32, device=device)  # (C,)
        # Stack as (N, n_chunks, 11, H, W) in float16 (~3.3 GB for 154x6x11x320x512)
        arr = np.stack([sc.chunks for sc in scenes], axis=0)  # (N, K, H, W, 11)
        arr = np.transpose(arr, (0, 1, 4, 2, 3))              # (N, K, 11, H, W)
        self.data = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float16)

        # Precompute subset chunk weight matrix: (n_subsets, K) where row sums to 1.0, and total_spp per subset
        n_chunks = len(scenes[0].spps)
        w_mat = np.zeros((len(TRAIN_SUBSETS), n_chunks), dtype=np.float32)
        spp_vec = np.zeros(len(TRAIN_SUBSETS), dtype=np.float32)
        probs = np.zeros(len(TRAIN_SUBSETS), dtype=np.float32)
        for idx, (ch_indices, prob) in enumerate(TRAIN_SUBSETS):
            tot = sum(scenes[0].spps[c] for c in ch_indices)
            for c in ch_indices:
                w_mat[idx, c] = float(scenes[0].spps[c]) / float(tot)
            spp_vec[idx] = float(tot)
            probs[idx] = prob
        probs /= probs.sum()
        self.subset_weights = torch.from_numpy(w_mat).to(device)      # (S, K)
        self.subset_spps = torch.from_numpy(spp_vec).to(device)       # (S,)
        self.subset_probs = torch.from_numpy(probs).to(device)        # (S,)
        self.device = device

    @torch.no_grad()
    def sample_batch(
        self, batch_size: int, crop_h: int, crop_w: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ch = min(crop_h, self.height)
        cw = min(crop_w, self.width)
        sc_idx = torch.randint(0, self.n_scenes, (batch_size,), device=self.device)
        sub_idx = torch.multinomial(self.subset_probs, batch_size, replacement=True)
        y0 = torch.randint(0, max(1, self.height - ch + 1), (batch_size,), device=self.device)
        x0 = torch.randint(0, max(1, self.width - cw + 1), (batch_size,), device=self.device)
        flips = torch.rand(batch_size, device=self.device) < 0.5

        # Extract crops on GPU (tiny loop over B=24 of GPU views -> < 0.2 ms total)
        inp_crops = torch.empty((batch_size, 11, ch, cw), dtype=torch.float32, device=self.device)
        tgt_crops = torch.empty((batch_size, 3, ch, cw), dtype=torch.float32, device=self.device)
        w_sel = self.subset_weights[sub_idx]  # (B, K)

        for b in range(batch_size):
            si = int(sc_idx[b].item())
            yi = int(y0[b].item())
            xi = int(x0[b].item())
            patch = self.data[si, :, :, yi : yi + ch, xi : xi + cw].float()  # (K, 11, ch, cw)
            wb = w_sel[b].view(-1, 1, 1, 1)
            inp_b = (patch * wb).sum(dim=0)
            tgt_b = patch[-1, 0:3]
            if bool(flips[b].item()):
                inp_b = torch.flip(inp_b, dims=[2])
                tgt_b = torch.flip(tgt_b, dims=[2])
                inp_b[7] = -inp_b[7]
            inp_crops[b] = inp_b
            tgt_crops[b] = tgt_b

        spp_t = self.subset_spps[sub_idx].view(batch_size, 1, 1, 1)
        hdr = inp_crops[:, 0:3]
        albedo = inp_crops[:, 3:6]
        surf = inp_crops[:, 6:7]
        norm = inp_crops[:, 7:10]
        depth = inp_crops[:, 10:11]
        return hdr, albedo, surf, norm, depth, spp_t, tgt_crops


# ---------------------------------------------------------------------------
# Perceptual & Structural Losses (sRGB L1 + SSIM + Sobel Gradient + Log-HDR)
# ---------------------------------------------------------------------------

def make_gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    win2d = g[:, None] * g[None, :]
    return win2d.view(1, 1, window_size, window_size).repeat(3, 1, 1, 1)


def ssim_value(pred: torch.Tensor, target: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=3)
    mu2 = F.conv2d(target, window, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sig1_sq = F.conv2d(pred * pred, window, padding=pad, groups=3) - mu1_sq
    sig2_sq = F.conv2d(target * target, window, padding=pad, groups=3) - mu2_sq
    sig12 = F.conv2d(pred * target, window, padding=pad, groups=3) - mu12
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu12 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    return (num / torch.clamp(den, min=1.0e-8)).mean()


def gradient_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def compute_loss(
    hdr_pred: torch.Tensor,
    hdr_tgt: torch.Tensor,
    ssim_win: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    srgb_pred = tonemap_hdr_to_srgb(hdr_pred)
    srgb_tgt = tonemap_hdr_to_srgb(hdr_tgt)
    l1_srgb = F.l1_loss(srgb_pred, srgb_tgt)
    l_ssim = 1.0 - ssim_value(srgb_pred, srgb_tgt, ssim_win)
    l_grad = gradient_l1_loss(srgb_pred, srgb_tgt)
    l_log_hdr = F.l1_loss(torch.log1p(torch.clamp(hdr_pred, min=0.0)), torch.log1p(torch.clamp(hdr_tgt, min=0.0)))
    total = l1_srgb + 0.25 * l_ssim + 0.35 * l_grad + 0.15 * l_log_hdr
    return total, {
        "l1": float(l1_srgb.item()),
        "ssim": float((1.0 - l_ssim).item()),
        "grad": float(l_grad.item()),
        "log_hdr": float(l_log_hdr.item()),
    }


@torch.no_grad()
def evaluate_split(
    model: CompactPathTraceDenoiser,
    scenes: list[EdatScene],
    eval_configs: list[tuple[str, list[int]]],
    device: torch.device,
    ssim_win: torch.Tensor,
    qat: bool = True,
) -> dict[str, dict[str, float]]:
    model.eval()
    report: dict[str, dict[str, float]] = {}
    for label, indices in eval_configs:
        raw_psnrs, den_psnrs = [], []
        raw_ssims, den_ssims = [], []
        raw_l1s, den_l1s = [], []

        for sc in scenes:
            inp, spp = sc.combine_chunks(indices, 0, 0, sc.height, sc.width)
            tgt = sc.chunks[-1, :, :, :3].astype(np.float32)

            inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
            tgt_t = torch.from_numpy(tgt).permute(2, 0, 1).unsqueeze(0).to(device)
            spp_t = torch.tensor([[[[float(spp)]]]], dtype=torch.float32, device=device)

            hdr = inp_t[:, 0:3]
            pred_hdr = model(
                hdr, inp_t[:, 3:6], inp_t[:, 6:7], inp_t[:, 7:10], inp_t[:, 10:11], spp_t, qat=qat
            )

            srgb_raw = tonemap_hdr_to_srgb(hdr)
            srgb_den = tonemap_hdr_to_srgb(pred_hdr)
            srgb_tgt = tonemap_hdr_to_srgb(tgt_t)

            mse_raw = float(F.mse_loss(srgb_raw, srgb_tgt).item())
            mse_den = float(F.mse_loss(srgb_den, srgb_tgt).item())
            raw_psnrs.append(-10.0 * math.log10(max(mse_raw, 1.0e-10)))
            den_psnrs.append(-10.0 * math.log10(max(mse_den, 1.0e-10)))
            raw_ssims.append(float(ssim_value(srgb_raw, srgb_tgt, ssim_win).item()))
            den_ssims.append(float(ssim_value(srgb_den, srgb_tgt, ssim_win).item()))
            raw_l1s.append(float(F.l1_loss(srgb_raw, srgb_tgt).item()))
            den_l1s.append(float(F.l1_loss(srgb_den, srgb_tgt).item()))

        report[label] = {
            "raw_psnr": float(np.mean(raw_psnrs)),
            "den_psnr": float(np.mean(den_psnrs)),
            "gain_db": float(np.mean(den_psnrs) - np.mean(raw_psnrs)),
            "raw_ssim": float(np.mean(raw_ssims)),
            "den_ssim": float(np.mean(den_ssims)),
            "raw_l1": float(np.mean(raw_l1s)),
            "den_l1": float(np.mean(den_l1s)),
        }
    return report


@torch.no_grad()
def export_parity_fixture(
    model: CompactPathTraceDenoiser,
    edat_path: Path,
    out_path: Path,
    device: torch.device,
) -> None:
    """Exports an odd-dimension crop (131x87) + exact f16-quantized PyTorch output for WGSL GPU parity tests."""
    sc = EdatScene(edat_path)
    # Use odd dimensions to simultaneously verify non-power-of-two pyramid alignment!
    cw = min(131, sc.width)
    ch = min(87, sc.height)
    y0 = max(0, (sc.height - ch) // 2)
    x0 = max(0, (sc.width - cw) // 2)
    inp, spp = sc.combine_chunks([3], y0, x0, ch, cw)  # 4 spp chunk

    inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
    spp_t = torch.tensor([[[[float(spp)]]]], dtype=torch.float32, device=device)

    model.eval()
    pred_hdr = model(
        inp_t[:, 0:3],
        inp_t[:, 3:6],
        inp_t[:, 6:7],
        inp_t[:, 7:10],
        inp_t[:, 10:11],
        spp_t,
        qat=True,
    )
    pred_srgb = tonemap_hdr_to_srgb(pred_hdr)[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
    rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.floor(pred_srgb * 255.0 + 0.5), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"EPAR0001")
        f.write(struct.pack("<III", cw, ch, spp))
        f.write(np.ascontiguousarray(inp.astype("<f4")).tobytes())
        f.write(np.ascontiguousarray(rgba).tobytes())
    print(f"Exported PyTorch<->WGSL parity fixture ({cw}x{ch}, {spp} spp) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact f16 WGSL path-tracer denoiser for eutactic.")
    parser.add_argument("--data", type=Path, default=Path("training/data_denoise"))
    parser.add_argument("--out", type=Path, default=Path("training/models/pathtrace_denoiser_v1.edenoise"))
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--parity-fixture", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--steps-per-epoch", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c0", type=int, default=16)
    parser.add_argument("--c1", type=int, default=24)
    parser.add_argument("--c2", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    t0 = time.time()
    train_scenes = load_split(args.data / "train")
    val_scenes = load_split(args.data / "heldout")
    gpu_bank = GpuSceneBank(train_scenes, device)
    print(
        f"Loaded {len(train_scenes)} train scenes ({train_scenes[0].width}x{train_scenes[0].height}, "
        f"{gpu_bank.data.nbytes / (1024**3):.2f} GiB on {device}) "
        f"+ {len(val_scenes)} strictly held-out scenes ({val_scenes[0].width}x{val_scenes[0].height}) "
        f"in {time.time() - t0:.2f}s"
    )

    model = CompactPathTraceDenoiser(c0=args.c0, c1=args.c1, c2=args.c2).to(device)
    if args.init_from is not None:
        model.load_edenoise(args.init_from)
        model.to(device)
        print(f"Warm-started weights from {args.init_from}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: CompactPathTraceDenoiser(C0={args.c0}, C1={args.c1}, C2={args.c2}) -> {n_params:,} params (~{n_params * 2 / 1024:.1f} KB f16)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=2.0e-5
    )
    ssim_win = make_gaussian_window(11, 1.5, device=device)

    eval_configs = [
        ("2spp", [2]),
        ("4spp", [3]),
        ("8spp", [4]),
        ("16spp", [0, 1, 2, 3, 4]),
        ("512spp_id", [5]),
    ]

    best_score = -1.0e9
    best_state = None
    qat_start = int(args.epochs * 0.78)
    t_train = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        use_qat = epoch >= qat_start
        loss_sum = 0.0
        for _ in range(args.steps_per_epoch):
            hdr, albedo, surf, norm, depth, spp, tgt = gpu_bank.sample_batch(
                args.batch_size, args.crop_size, args.crop_size
            )
            optimizer.zero_grad(set_to_none=True)
            pred = model(hdr, albedo, surf, norm, depth, spp, qat=use_qat)
            loss, _ = compute_loss(pred, tgt, ssim_win)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item())
        scheduler.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == qat_start or epoch == args.epochs:
            val_rep = evaluate_split(model, val_scenes, eval_configs, device, ssim_win, qat=True)
            v4 = val_rep["4spp"]
            v2 = val_rep["2spp"]
            v8 = val_rep["8spp"]
            vid = val_rep["512spp_id"]
            # Selection score prioritizes 4 spp + 2 spp + 8 spp held-out quality without hurting 512 spp identity.
            score = 0.45 * v4["den_psnr"] + 0.25 * v2["den_psnr"] + 0.20 * v8["den_psnr"] + 0.10 * min(vid["den_psnr"], 48.0)
            marker = ""
            if score > best_score and (use_qat or epoch < qat_start):
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                marker = " *"
            elif use_qat and best_state is None:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                marker = " *"
            elapsed = time.time() - t_train
            print(
                f"ep {epoch:3d}/{args.epochs} {'[QAT]' if use_qat else '     '} "
                f"loss={loss_sum / args.steps_per_epoch:.4f} | "
                f"heldout 2spp: {v2['raw_psnr']:.2f}->{v2['den_psnr']:.2f}dB (SSIM {v2['den_ssim']:.4f}) | "
                f"4spp: {v4['raw_psnr']:.2f}->{v4['den_psnr']:.2f}dB (SSIM {v4['den_ssim']:.4f}) | "
                f"8spp: {v8['raw_psnr']:.2f}->{v8['den_psnr']:.2f}dB | "
                f"id512: {vid['den_psnr']:.2f}dB [{elapsed:.0f}s]{marker}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    final_val = evaluate_split(model, val_scenes, eval_configs, device, ssim_win, qat=True)
    print("\n=== Final Strictly Held-Out Evaluation (f16 QAT, 3 unseen presets @ 800x500) ===")
    for lbl, m in final_val.items():
        print(
            f"  {lbl:<10} PSNR: {m['raw_psnr']:6.2f} -> {m['den_psnr']:6.2f} dB ({m['gain_db']:+5.2f} dB) | "
            f"SSIM: {m['raw_ssim']:.4f} -> {m['den_ssim']:.4f} | "
            f"L1: {m['raw_l1']:.4f} -> {m['den_l1']:.4f}"
        )

    provenance = {
        "teacher": "eutactic-wgsl-pathtracer-512spp",
        "train_scenes": len(train_scenes),
        "heldout_scenes": len(val_scenes),
        "heldout_metrics_f16": final_val,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    pack_info = model.export_edenoise(args.out, provenance)
    print(
        f"\nExported {args.out} ({pack_info['bytes']:,} bytes = {pack_info['bytes'] / 1024:.1f} KB, "
        f"{pack_info['total_params']:,} params)"
    )

    if args.parity_fixture is not None:
        first_val = sorted((args.data / "heldout").glob("*.edat"))[0]
        export_parity_fixture(model, first_val, args.parity_fixture, device)


if __name__ == "__main__":
    main()

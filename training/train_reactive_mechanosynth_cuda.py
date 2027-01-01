#!/usr/bin/env python3
"""
Train the Offline Reactive Mechanosynthesis Specialist (`ZBL + 1-hop Cartesian ACE-MLP`
on `{C, H, Ge}`) on NVIDIA CUDA (RTX 5090) and export a compact `EREACT01` mixed `f16`/`f32`
binary weight pack (`~170 KB`) for `eutactic-phys/src/reactive_nn.rs`.

Teacher provenance:
  - `orb-v3-conservative-inf-omat` (Apache-2.0, trained on CC-BY-4.0 OMat24)
  - Analytical PBE-D3(BJ) dispersion (`AlchemiDFTD3`)

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIES = ["C", "H", "Ge"]
SPECIES_Z = [6, 1, 32]
SPECIES_MAP = {s: i for i, s in enumerate(SPECIES)}
S = len(SPECIES)
PAIRS = [(sa, sb) for sa in range(S) for sb in range(sa, S)]
P = len(PAIRS)

PAIR_LUT = np.zeros((S, S), dtype=np.int64)
for _pid, (_sa, _sb) in enumerate(PAIRS):
    PAIR_LUT[_sa, _sb] = _pid
    PAIR_LUT[_sb, _sa] = _pid

# Exact ZBL constants matching `eutactic-phys/src/reactive_nn.rs`.
ZBL_KE_EV_A = 14.39964547842567
ZBL_BOHR_A = 0.529177210903
ZBL_COEFFS = (
    (0.1818, 3.2),
    (0.5099, 0.9423),
    (0.2802, 0.4029),
    (0.02817, 0.2016),
)

# Model architecture hyperparameters (~85k params -> ~173 KB EREACT01 f16/f32 pack).
R_ZBL = 2.4
R_CUT_PAIR = 5.5
PAIR_RBF_CENTERS = np.linspace(0.75, 5.10, 16, dtype=np.float64)
PAIR_RBF_SIGMA = 0.40

R_CUT_ENV = 3.2
ENV_RBF0_CENTERS = np.array([0.75, 1.00, 1.25, 1.52, 1.82, 2.15, 2.52, 2.90], dtype=np.float64)
ENV_RBF0_SIGMA = 0.28
ENV_RBF1_CENTERS = np.array([1.05, 1.55, 2.15, 2.75], dtype=np.float64)
ENV_RBF1_SIGMA = 0.45
ENV_RBF2_CENTERS = np.array([1.05, 1.55, 2.15, 2.75], dtype=np.float64)
ENV_RBF2_SIGMA = 0.45
ENV_HIDDEN_DIM = 32
MSG_DIM = 8

R_CUT_S2 = 5.0
S2_RBF_CENTERS = np.linspace(0.75, 4.65, 12, dtype=np.float64)
S2_RBF_SIGMA = 0.42
K0 = 24
K1 = 12
K2 = 8
K_TOT = K0 + K1 + K2
K_CROSS = min(K1, K2)
HIDDEN_DIM = 96

D_ENV = S * len(ENV_RBF0_CENTERS) + P * len(ENV_RBF1_CENTERS) + P * len(ENV_RBF2_CENTERS)
D_S2 = K0 + (K1 * (K1 + 1)) // 2 + (K2 * (K2 + 1)) // 2 + K_CROSS + MSG_DIM


def quintic_cutoff_np(r: np.ndarray, r_cut: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(r / r_cut, 0.0, 1.0)
    x2 = x * x
    x3 = x2 * x
    x4 = x3 * x
    x5 = x4 * x
    fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5
    omx = 1.0 - x
    dfc_dr = -30.0 * x2 * (omx * omx) / r_cut
    mask = r < r_cut
    return np.where(mask, fc, 0.0), np.where(mask, dfc_dr, 0.0)


def quintic_cutoff_torch(r: torch.Tensor, r_cut: float) -> torch.Tensor:
    x = torch.clamp(r / r_cut, min=0.0, max=1.0)
    x2 = x * x
    x3 = x2 * x
    x4 = x3 * x
    x5 = x4 * x
    fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5
    return torch.where(r < r_cut, fc, torch.zeros_like(fc))


def build_directed_edges_np(pos: np.ndarray, r_cut: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (src_i, dst_j, r_ij) for all directed pairs i != j with r_ij < r_cut."""
    diff = pos[None, :, :] - pos[:, None, :]  # [N, N, 3] = r_j - r_i
    dist2 = np.sum(diff * diff, axis=-1)
    mask = (dist2 > 1e-16) & (dist2 < r_cut * r_cut)
    src_i, dst_j = np.nonzero(mask)
    r = np.sqrt(dist2[src_i, dst_j])
    return src_i.astype(np.int64), dst_j.astype(np.int64), r


def eval_zbl_np(pos: np.ndarray, sp: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact universal ZBL energy (eV) and forces (eV/Å) matching Rust `evaluate_zbl_pair`."""
    n = pos.shape[0]
    forces = np.zeros((n, 3), dtype=np.float64)
    z_arr = np.array([SPECIES_Z[s] for s in sp], dtype=np.float64)
    src, dst, r = build_directed_edges_np(pos, R_ZBL)
    keep = src < dst
    src, dst, r = src[keep], dst[keep], r[keep]
    if len(src) == 0:
        return 0.0, forces
    zi = z_arr[src]
    zj = z_arr[dst]
    a_u = (0.8854 * ZBL_BOHR_A) / (np.power(zi, 0.23) + np.power(zj, 0.23))
    x = r / a_u
    phi = np.zeros_like(r)
    dphi_dx = np.zeros_like(r)
    for c, d in ZBL_COEFFS:
        term = c * np.exp(-d * x)
        phi += term
        dphi_dx -= d * term
    fc, dfc_dr = quintic_cutoff_np(r, R_ZBL)
    pre = ZBL_KE_EV_A * zi * zj / r
    v = pre * phi * fc
    dv_dr = pre * ((-phi / r + dphi_dx / a_u) * fc + phi * dfc_dr)
    u = (pos[dst] - pos[src]) / r[:, None]
    f_on_j = -dv_dr[:, None] * u
    np.add.at(forces, dst, f_on_j)
    np.add.at(forces, src, -f_on_j)
    return float(np.sum(v)), forces


def eval_pair_design_np(pos: np.ndarray, sp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build linear design matrices for (atomic_e0[S], pair_weights[P * B_pair]):
      - row_e: [S + P*B_pair] such that E_pair = row_e @ theta
      - mat_f: [N, 3, S + P*B_pair] such that F_pair = mat_f @ theta
    """
    n = pos.shape[0]
    b_p = len(PAIR_RBF_CENTERS)
    m_dim = S + P * b_p
    row_e = np.zeros(m_dim, dtype=np.float64)
    for s_idx in range(S):
        row_e[s_idx] = float(np.sum(sp == s_idx))
    mat_f = np.zeros((n, 3, m_dim), dtype=np.float64)

    src, dst, r = build_directed_edges_np(pos, R_CUT_PAIR)
    keep = src < dst
    src, dst, r = src[keep], dst[keep], r[keep]
    if len(src) == 0:
        return row_e, mat_f

    pids = PAIR_LUT[sp[src], sp[dst]]
    fc, dfc_dr = quintic_cutoff_np(r, R_CUT_PAIR)
    inv_sig2 = 1.0 / (PAIR_RBF_SIGMA * PAIR_RBF_SIGMA)
    diff = r[:, None] - PAIR_RBF_CENTERS[None, :]  # [E, B]
    g = np.exp(-diff * diff * inv_sig2)
    dg = g * (-2.0 * diff * inv_sig2)
    phi = g * fc[:, None]
    dphi = dg * fc[:, None] + g * dfc_dr[:, None]
    u = (pos[dst] - pos[src]) / r[:, None]  # [E, 3]

    for p_idx in range(P):
        pmask = pids == p_idx
        if not np.any(pmask):
            continue
        col0 = S + p_idx * b_p
        row_e[col0 : col0 + b_p] = np.sum(phi[pmask], axis=0)
        e_src = src[pmask]
        e_dst = dst[pmask]
        # Force on dst is -dphi * u; force on src is +dphi * u
        df_edge = -u[pmask, :, None] * dphi[pmask, None, :]  # [Ep, 3, B]
        for idx_e in range(len(e_src)):
            mat_f[e_dst[idx_e], :, col0 : col0 + b_p] += df_edge[idx_e]
            mat_f[e_src[idx_e], :, col0 : col0 + b_p] -= df_edge[idx_e]

    return row_e, mat_f


def eval_pair_np(
    pos: np.ndarray, sp: np.ndarray, atomic_e0: np.ndarray, pair_weights: np.ndarray
) -> tuple[float, np.ndarray]:
    n = pos.shape[0]
    b_p = len(PAIR_RBF_CENTERS)
    e = float(np.sum(atomic_e0[sp]))
    forces = np.zeros((n, 3), dtype=np.float64)
    src, dst, r = build_directed_edges_np(pos, R_CUT_PAIR)
    keep = src < dst
    src, dst, r = src[keep], dst[keep], r[keep]
    if len(src) == 0:
        return e, forces
    pids = PAIR_LUT[sp[src], sp[dst]]
    fc, dfc_dr = quintic_cutoff_np(r, R_CUT_PAIR)
    inv_sig2 = 1.0 / (PAIR_RBF_SIGMA * PAIR_RBF_SIGMA)
    diff = r[:, None] - PAIR_RBF_CENTERS[None, :]
    g = np.exp(-diff * diff * inv_sig2)
    dg = g * (-2.0 * diff * inv_sig2)
    phi = g * fc[:, None]
    dphi = dg * fc[:, None] + g * dfc_dr[:, None]
    w_edge = pair_weights.reshape(P, b_p)[pids]  # [E, B]
    v = np.sum(w_edge * phi, axis=-1)
    dv = np.sum(w_edge * dphi, axis=-1)
    e += float(np.sum(v))
    u = (pos[dst] - pos[src]) / r[:, None]
    f_on_j = -dv[:, None] * u
    np.add.at(forces, dst, f_on_j)
    np.add.at(forces, src, -f_on_j)
    return e, forces


def load_frames(
    data_dirs: list[Path],
    max_force_filter: float = 250.0,
    anchor_mode: bool = False,
    anchor_weight: float = 0.15,
    start_traj_id: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_frames: list[dict[str, Any]] = []
    val_frames: list[dict[str, Any]] = []
    files: list[Path] = []
    for d in data_dirs:
        files.extend(sorted(Path(p) for p in glob.glob(str(d / "*.json"))))
    if not files:
        if anchor_mode:
            return [], []
        raise FileNotFoundError(f"No dataset JSON files found in {[str(d) for d in data_dirs]}")

    traj_id = start_traj_id
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            ds = json.load(f)
        if "elements" not in ds or "frames" not in ds:
            continue
        sp = np.array([SPECIES_MAP[s] for s in ds["elements"]], dtype=np.int64)
        n = len(sp)
        active_mask = np.zeros(n, dtype=np.float32)
        for idx in ds.get("active_indices", range(n)):
            if 0 <= idx < n:
                active_mask[idx] = 1.0
        if anchor_mode:
            # Anchor mode: supervise ONLY non-active spectator/bulk/shank atoms (zero weight on reactive core!)
            atom_w = np.where(active_mask > 0.5, 0.0, float(anchor_weight)).astype(np.float32)
        else:
            # Weight active + spring-coupled atoms 3x higher than frozen substrate boundary atoms.
            atom_w = np.where(active_mask > 0.5, 3.0, 1.0).astype(np.float32)
        split = ds.get("split", "train")
        is_pair_scan = "pair_scan" in ds["name"]
        for fr in ds["frames"]:
            pos = np.asarray(fr["positions"], dtype=np.float64)
            e_tot = float(fr["energy_ev"])
            f_tot = np.asarray(fr["forces_ev_a"], dtype=np.float64)
            if not math.isfinite(e_tot) or not np.all(np.isfinite(f_tot)):
                continue
            # Filter any extreme unphysical nuclear overlap (> max_force_filter eV/Å)
            if float(np.max(np.linalg.norm(f_tot, axis=-1))) > max_force_filter:
                continue
            fr_atom_w = atom_w.copy()
            if not anchor_mode:
                # Class-balance rare Ge atoms (<0.5% of dataset) and their immediate bonded shell (<2.4 Å)
                ge_idx = np.nonzero(sp == 2)[0]
                if len(ge_idx) > 0:
                    d_ge = np.linalg.norm(pos[:, None, :] - pos[None, ge_idx, :], axis=-1)
                    near_ge = np.any(d_ge < 2.4, axis=-1)
                    fr_atom_w = np.where(near_ge, fr_atom_w * 3.0, fr_atom_w)
            rec = {
                "traj_id": -1 if anchor_mode else traj_id,
                "name": ds["name"],
                "tag": fr["tag"],
                "sp": sp,
                "pos": pos,
                "e_tot": e_tot,
                "f_tot": f_tot,
                "atom_w": fr_atom_w,
                "active_mask": active_mask,
                "is_pair_scan": is_pair_scan or anchor_mode,
                "is_anchor": anchor_mode,
            }
            if split == "val" and not anchor_mode:
                val_frames.append(rec)
            else:
                train_frames.append(rec)
        traj_id += 1
    return train_frames, val_frames


def fit_analytical_pair_floor(train_frames: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-species e0 + smooth 2-body radial spline to (E - E_ZBL, F - F_ZBL)."""
    b_p = len(PAIR_RBF_CENTERS)
    m_dim = S + P * b_p
    ata = np.zeros((m_dim, m_dim), dtype=np.float64)
    atb = np.zeros(m_dim, dtype=np.float64)

    for fr in train_frames:
        row_e, mat_f = eval_pair_design_np(fr["pos"], fr["sp"])
        n = len(fr["sp"])
        e_res = fr["e_zbl_res"]
        f_res = fr["f_zbl_res"]

        # Energy equation (skip 2-atom open-shell gas-phase dimers from absolute e0 fit; keep their forces!)
        if not fr["is_pair_scan"]:
            w_e = 1.0 / math.sqrt(max(n, 1))
            ata += (w_e * w_e) * np.outer(row_e, row_e)
            atb += (w_e * w_e) * e_res * row_e

        # Force equations (clip extreme forces > 30 eV/Å from influencing smooth 2-body spline)
        f_norm = np.linalg.norm(f_res, axis=-1)
        valid = f_norm < 30.0
        if np.any(valid):
            mf = mat_f[valid].reshape(-1, m_dim)
            ft = f_res[valid].reshape(-1)
            w_f = 0.35 / math.sqrt(max(len(ft), 1))
            ata += (w_f * w_f) * (mf.T @ mf)
            atb += (w_f * w_f) * (mf.T @ ft)

    # Regularization: tiny ridge on e0, smooth D2 + ridge on pair spline weights
    reg = np.zeros((m_dim, m_dim), dtype=np.float64)
    for s_idx in range(S):
        reg[s_idx, s_idx] = 1e-6
    for p_idx in range(P):
        c0 = S + p_idx * b_p
        for k in range(b_p):
            reg[c0 + k, c0 + k] += 0.25
        for k in range(1, b_p - 1):
            d2 = np.zeros(m_dim, dtype=np.float64)
            d2[c0 + k - 1] = 1.0
            d2[c0 + k] = -2.0
            d2[c0 + k + 1] = 1.0
            reg += 2.0 * np.outer(d2, d2)

    theta = np.linalg.solve(ata + reg, atb)
    atomic_e0 = theta[:S].copy()
    pair_weights = theta[S:].copy()
    return atomic_e0, pair_weights


def fake_quant_f16(t: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return t
    q = t.half().float()
    return t + (q - t).detach()


class ReactiveAceTorch(nn.Module):
    """Exact differentiable PyTorch mirror of `eutactic-phys/src/reactive_nn.rs`."""

    def __init__(self, env_mean: np.ndarray, env_inv_std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("env_rbf0_c", torch.tensor(ENV_RBF0_CENTERS, dtype=torch.float32))
        self.register_buffer("env_rbf1_c", torch.tensor(ENV_RBF1_CENTERS, dtype=torch.float32))
        self.register_buffer("env_rbf2_c", torch.tensor(ENV_RBF2_CENTERS, dtype=torch.float32))
        self.register_buffer("s2_rbf_c", torch.tensor(S2_RBF_CENTERS, dtype=torch.float32))
        self.register_buffer("env_mean", torch.tensor(env_mean, dtype=torch.float32))
        self.register_buffer("env_inv_std", torch.tensor(env_inv_std, dtype=torch.float32))
        self.register_buffer("s2_mean", torch.zeros((S, D_S2), dtype=torch.float32))
        self.register_buffer("s2_inv_std", torch.ones((S, D_S2), dtype=torch.float32))

        # Precompute upper-triangular index pairs for L=1 and L=2 contractions
        tri1_a, tri1_b = [], []
        for a in range(K1):
            for b in range(a, K1):
                tri1_a.append(a)
                tri1_b.append(b)
        self.register_buffer("tri1_a", torch.tensor(tri1_a, dtype=torch.long))
        self.register_buffer("tri1_b", torch.tensor(tri1_b, dtype=torch.long))

        tri2_a, tri2_b = [], []
        for a in range(K2):
            for b in range(a, K2):
                tri2_a.append(a)
                tri2_b.append(b)
        self.register_buffer("tri2_a", torch.tensor(tri2_a, dtype=torch.long))
        self.register_buffer("tri2_b", torch.tensor(tri2_b, dtype=torch.long))

        # Stage 1 per-species MLP: [S, H_env, D_env], [S, H_env], [S, C_msg, H_env], [S, C_msg]
        self.env_w1 = nn.Parameter(torch.empty(S, ENV_HIDDEN_DIM, D_ENV))
        self.env_b1 = nn.Parameter(torch.zeros(S, ENV_HIDDEN_DIM))
        self.env_w2 = nn.Parameter(torch.empty(S, MSG_DIM, ENV_HIDDEN_DIM))
        self.env_b2 = nn.Parameter(torch.zeros(S, MSG_DIM))

        # Stage 2 factorized neighbor channel embeddings
        self.w_rad = nn.Parameter(torch.empty(S, K_TOT, len(S2_RBF_CENTERS)))
        self.w_msg = nn.Parameter(torch.empty(S, K_TOT, MSG_DIM))
        self.b_msg = nn.Parameter(torch.empty(S, K_TOT))

        # Stage 2 per-species energy MLP: [S, H2, D_S2] -> [S, H2, H2] -> [S, H2]
        self.e_w1 = nn.Parameter(torch.empty(S, HIDDEN_DIM, D_S2))
        self.e_b1 = nn.Parameter(torch.zeros(S, HIDDEN_DIM))
        self.e_w2 = nn.Parameter(torch.empty(S, HIDDEN_DIM, HIDDEN_DIM))
        self.e_b2 = nn.Parameter(torch.zeros(S, HIDDEN_DIM))
        self.e_wout = nn.Parameter(torch.empty(S, HIDDEN_DIM))
        self.e_bout = nn.Parameter(torch.zeros(S))

        self._init_weights()

    def _init_weights(self) -> None:
        for s_idx in range(S):
            nn.init.xavier_uniform_(self.env_w1[s_idx], gain=1.0)
            nn.init.xavier_uniform_(self.env_w2[s_idx], gain=0.8)
            nn.init.xavier_uniform_(self.w_rad[s_idx], gain=0.6)
            nn.init.xavier_uniform_(self.w_msg[s_idx], gain=0.5)
            nn.init.uniform_(self.b_msg[s_idx], -0.4, 0.4)
            nn.init.xavier_uniform_(self.e_w1[s_idx], gain=1.0)
            nn.init.xavier_uniform_(self.e_w2[s_idx], gain=1.0)
            nn.init.normal_(self.e_wout[s_idx], mean=0.0, std=0.05)

    def compute_stage1_desc(
        self,
        pos: torch.Tensor,
        sp: torch.Tensor,
        env_src: torch.Tensor,
        env_dst: torch.Tensor,
    ) -> torch.Tensor:
        n = pos.shape[0]
        device = pos.device
        dtype = pos.dtype
        b0 = len(ENV_RBF0_CENTERS)
        b1 = len(ENV_RBF1_CENTERS)
        b2 = len(ENV_RBF2_CENTERS)

        delta = pos[env_dst] - pos[env_src]
        r2 = torch.sum(delta * delta, dim=-1)
        r = torch.sqrt(torch.clamp(r2, min=1e-16))
        u = delta / r.unsqueeze(-1)
        fc = quintic_cutoff_torch(r, R_CUT_ENV)

        phi0 = torch.exp(-((r.unsqueeze(-1) - self.env_rbf0_c) ** 2) / (ENV_RBF0_SIGMA**2)) * fc.unsqueeze(-1)
        phi1 = torch.exp(-((r.unsqueeze(-1) - self.env_rbf1_c) ** 2) / (ENV_RBF1_SIGMA**2)) * fc.unsqueeze(-1)
        phi2 = torch.exp(-((r.unsqueeze(-1) - self.env_rbf2_c) ** 2) / (ENV_RBF2_SIGMA**2)) * fc.unsqueeze(-1)

        sj = sp[env_dst]  # [E]
        a0 = torch.zeros((n, S, b0), device=device, dtype=dtype)
        a1 = torch.zeros((n, S, b1, 3), device=device, dtype=dtype)
        a2 = torch.zeros((n, S, b2, 6), device=device, dtype=dtype)

        # Quadrupole components (xx, yy, zz, xy, xz, yz)
        third = 1.0 / 3.0
        q_edge = torch.stack(
            [
                u[:, 0] * u[:, 0] - third,
                u[:, 1] * u[:, 1] - third,
                u[:, 2] * u[:, 2] - third,
                u[:, 0] * u[:, 1],
                u[:, 0] * u[:, 2],
                u[:, 1] * u[:, 2],
            ],
            dim=-1,
        )  # [E, 6]

        for s_idx in range(S):
            mask = sj == s_idx
            if not torch.any(mask):
                continue
            ei = env_src[mask]
            a0[:, s_idx, :].index_add_(0, ei, phi0[mask])
            a1[:, s_idx, :, :].index_add_(0, ei, phi1[mask].unsqueeze(-1) * u[mask].unsqueeze(1))
            a2[:, s_idx, :, :].index_add_(0, ei, phi2[mask].unsqueeze(-1) * q_edge[mask].unsqueeze(1))

        parts = [a0.reshape(n, S * b0)]
        l1_list = []
        l2_list = []
        # Frobenius weights for symmetric 3x3 stored as (xx, yy, zz, xy, xz, yz)
        frob_w = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], device=device, dtype=dtype)
        for sa, sb in PAIRS:
            l1_list.append(torch.sum(a1[:, sa] * a1[:, sb], dim=-1))
            l2_list.append(torch.sum(a2[:, sa] * a2[:, sb] * frob_w, dim=-1))
        parts.append(torch.cat(l1_list, dim=-1))
        parts.append(torch.cat(l2_list, dim=-1))
        return torch.cat(parts, dim=-1)  # [N, D_ENV]

    def compute_stage2_desc(
        self,
        pos: torch.Tensor,
        sp: torch.Tensor,
        env_src: torch.Tensor,
        env_dst: torch.Tensor,
        s2_src: torch.Tensor,
        s2_dst: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        n = pos.shape[0]
        device = pos.device
        dtype = pos.dtype

        # Stage 1: local chemical-state embedding `m` [N, MSG_DIM]
        g_env = self.compute_stage1_desc(pos, sp, env_src, env_dst)
        m = torch.zeros((n, MSG_DIM), device=device, dtype=dtype)
        env_w1 = fake_quant_f16(self.env_w1, qat)
        env_w2 = fake_quant_f16(self.env_w2, qat)
        for s_idx in range(S):
            mask = sp == s_idx
            if not torch.any(mask):
                continue
            x = (g_env[mask] - self.env_mean[s_idx]) * self.env_inv_std[s_idx]
            h1 = torch.tanh(F.linear(x, env_w1[s_idx], self.env_b1[s_idx]))
            m[mask] = torch.tanh(F.linear(h1, env_w2[s_idx], self.env_b2[s_idx]))

        # Precompute neighbor state embeddings `s_emb[j] = W_msg[s_j] m_j + b_msg[s_j]`
        w_msg = fake_quant_f16(self.w_msg, qat)
        w_rad = fake_quant_f16(self.w_rad, qat)
        s_emb = torch.zeros((n, K_TOT), device=device, dtype=dtype)
        for s_idx in range(S):
            mask = sp == s_idx
            if not torch.any(mask):
                continue
            s_emb[mask] = F.linear(m[mask], w_msg[s_idx], self.b_msg[s_idx])

        # Stage 2 edges
        delta = pos[s2_dst] - pos[s2_src]
        r2 = torch.sum(delta * delta, dim=-1)
        r = torch.sqrt(torch.clamp(r2, min=1e-16))
        u = delta / r.unsqueeze(-1)
        fc = quintic_cutoff_torch(r, R_CUT_S2)
        phi = torch.exp(-((r.unsqueeze(-1) - self.s2_rbf_c) ** 2) / (S2_RBF_SIGMA**2)) * fc.unsqueeze(-1)

        sj = sp[s2_dst]
        r_emb = torch.zeros((len(s2_src), K_TOT), device=device, dtype=dtype)
        for s_idx in range(S):
            mask = sj == s_idx
            if not torch.any(mask):
                continue
            r_emb[mask] = F.linear(phi[mask], w_rad[s_idx])

        w_edge = r_emb * s_emb[s2_dst]  # [E, K_TOT]
        w0 = w_edge[:, :K0]
        w1 = w_edge[:, K0 : K0 + K1]
        w2 = w_edge[:, K0 + K1 :]

        a0 = torch.zeros((n, K0), device=device, dtype=dtype)
        a1 = torch.zeros((n, K1, 3), device=device, dtype=dtype)
        a2 = torch.zeros((n, K2, 6), device=device, dtype=dtype)

        third = 1.0 / 3.0
        q_edge = torch.stack(
            [
                u[:, 0] * u[:, 0] - third,
                u[:, 1] * u[:, 1] - third,
                u[:, 2] * u[:, 2] - third,
                u[:, 0] * u[:, 1],
                u[:, 0] * u[:, 2],
                u[:, 1] * u[:, 2],
            ],
            dim=-1,
        )

        a0.index_add_(0, s2_src, w0)
        a1.index_add_(0, s2_src, w1.unsqueeze(-1) * u.unsqueeze(1))
        a2.index_add_(0, s2_src, w2.unsqueeze(-1) * q_edge.unsqueeze(1))

        # Assemble O(3) invariants: [a0, tri(a1.a1), tri(tr(a2 a2)), a1^T a2 a1, own m]
        inv1 = torch.sum(a1[:, self.tri1_a, :] * a1[:, self.tri1_b, :], dim=-1)  # [N, 78]
        frob_w = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], device=device, dtype=dtype)
        inv2 = torch.sum(a2[:, self.tri2_a, :] * a2[:, self.tri2_b, :] * frob_w, dim=-1)  # [N, 36]

        # Cross invariants v_k^T Q_k v_k for k = 0..K_CROSS
        vk = a1[:, :K_CROSS, :]  # [N, K_CROSS, 3]
        qk = a2[:, :K_CROSS, :]  # [N, K_CROSS, 6] = (xx, yy, zz, xy, xz, yz)
        vx, vy, vz = vk[..., 0], vk[..., 1], vk[..., 2]
        qv_x = qk[..., 0] * vx + qk[..., 3] * vy + qk[..., 4] * vz
        qv_y = qk[..., 3] * vx + qk[..., 1] * vy + qk[..., 5] * vz
        qv_z = qk[..., 4] * vx + qk[..., 5] * vy + qk[..., 2] * vz
        inv_cross = vx * qv_x + vy * qv_y + vz * qv_z  # [N, K_CROSS]

        return torch.cat([a0, inv1, inv2, inv_cross, m], dim=-1)  # [N, D_S2]

    def forward_per_atom_energy(
        self,
        pos: torch.Tensor,
        sp: torch.Tensor,
        env_src: torch.Tensor,
        env_dst: torch.Tensor,
        s2_src: torch.Tensor,
        s2_dst: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        g2 = self.compute_stage2_desc(pos, sp, env_src, env_dst, s2_src, s2_dst, qat=qat)
        e_w1 = fake_quant_f16(self.e_w1, qat)
        e_w2 = fake_quant_f16(self.e_w2, qat)
        e_wout = fake_quant_f16(self.e_wout, qat)
        e_atom = torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)
        for s_idx in range(S):
            mask = sp == s_idx
            if not torch.any(mask):
                continue
            x = (g2[mask] - self.s2_mean[s_idx]) * self.s2_inv_std[s_idx]
            h1 = torch.tanh(F.linear(x, e_w1[s_idx], self.e_b1[s_idx]))
            h2 = torch.tanh(F.linear(h1, e_w2[s_idx], self.e_b2[s_idx]))
            e_atom[mask] = torch.matmul(h2, e_wout[s_idx]) + self.e_bout[s_idx]
        return e_atom


def pack_supergraph(
    batch_frames: list[dict[str, Any]], device: torch.device
) -> dict[str, torch.Tensor]:
    pos_list, sp_list, f_res_list, aw_list = [], [], [], []
    env_src_list, env_dst_list, s2_src_list, s2_dst_list = [], [], [], []
    batch_idx_list = []
    e_res_list, n_atoms_list, traj_ids, is_pair_list = [], [], [], []
    offset = 0
    for b_idx, fr in enumerate(batch_frames):
        n = len(fr["sp"])
        pos_list.append(fr["pos_t"])
        sp_list.append(fr["sp_t"])
        f_res_list.append(fr["f_ace_t"])
        aw_list.append(fr["atom_w_t"])
        env_src_list.append(fr["env_src_t"] + offset)
        env_dst_list.append(fr["env_dst_t"] + offset)
        s2_src_list.append(fr["s2_src_t"] + offset)
        s2_dst_list.append(fr["s2_dst_t"] + offset)
        batch_idx_list.append(torch.full((n,), b_idx, dtype=torch.long))
        e_res_list.append(fr["e_ace_res"])
        n_atoms_list.append(n)
        traj_ids.append(fr["traj_id"])
        is_pair_list.append(0.05 if fr["is_pair_scan"] else 1.0)
        offset += n

    return {
        "pos": torch.cat(pos_list, dim=0).to(device),
        "sp": torch.cat(sp_list, dim=0).to(device),
        "f_target": torch.cat(f_res_list, dim=0).to(device),
        "atom_w": torch.cat(aw_list, dim=0).to(device),
        "env_src": torch.cat(env_src_list, dim=0).to(device),
        "env_dst": torch.cat(env_dst_list, dim=0).to(device),
        "s2_src": torch.cat(s2_src_list, dim=0).to(device),
        "s2_dst": torch.cat(s2_dst_list, dim=0).to(device),
        "batch_idx": torch.cat(batch_idx_list, dim=0).to(device),
        "e_target": torch.tensor(e_res_list, dtype=torch.float32, device=device),
        "n_atoms": torch.tensor(n_atoms_list, dtype=torch.float32, device=device),
        "traj_ids": torch.tensor(traj_ids, dtype=torch.long, device=device),
        "e_w": torch.tensor(is_pair_list, dtype=torch.float32, device=device),
    }


def load_ereact_into_model(
    path: Path, model: ReactiveAceTorch, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Load an existing EREACT01 binary pack into `model` for warm-started DAgger fine-tuning."""
    raw = path.read_bytes()
    if len(raw) < 12 or raw[:8] != b"EREACT01":
        raise ValueError(f"Not a valid EREACT01 file: {path}")
    hdr_len = struct.unpack_from("<I", raw, 8)[0]
    hdr = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
    use_f16 = hdr["weight_dtype"] == "f16"
    cursor = 12 + hdr_len

    def read_f32(count: int) -> np.ndarray:
        nonlocal cursor
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=cursor).astype(np.float64).copy()
        cursor += count * 4
        return arr

    def read_w(count: int) -> np.ndarray:
        nonlocal cursor
        if use_f16:
            arr = np.frombuffer(raw, dtype="<f2", count=count, offset=cursor).astype(np.float32).copy()
            cursor += count * 2
            return arr
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=cursor).astype(np.float32).copy()
        cursor += count * 4
        return arr

    atomic_e0 = read_f32(S)
    pair_weights = read_f32(P * len(PAIR_RBF_CENTERS))

    with torch.no_grad():
        for s_idx in range(S):
            model.env_mean[s_idx].copy_(torch.tensor(read_f32(D_ENV), dtype=torch.float32, device=device))
            model.env_inv_std[s_idx].copy_(torch.tensor(read_f32(D_ENV), dtype=torch.float32, device=device))
            model.env_b1[s_idx].copy_(torch.tensor(read_f32(ENV_HIDDEN_DIM), dtype=torch.float32, device=device))
            model.env_b2[s_idx].copy_(torch.tensor(read_f32(MSG_DIM), dtype=torch.float32, device=device))
            model.env_w1[s_idx].copy_(torch.tensor(read_w(ENV_HIDDEN_DIM * D_ENV).reshape(ENV_HIDDEN_DIM, D_ENV), device=device))
            model.env_w2[s_idx].copy_(torch.tensor(read_w(MSG_DIM * ENV_HIDDEN_DIM).reshape(MSG_DIM, ENV_HIDDEN_DIM), device=device))

        b2 = len(S2_RBF_CENTERS)
        for s_idx in range(S):
            model.w_rad[s_idx].copy_(torch.tensor(read_w(K_TOT * b2).reshape(K_TOT, b2), device=device))
        for s_idx in range(S):
            model.w_msg[s_idx].copy_(torch.tensor(read_w(K_TOT * MSG_DIM).reshape(K_TOT, MSG_DIM), device=device))
        for s_idx in range(S):
            model.b_msg[s_idx].copy_(torch.tensor(read_f32(K_TOT), dtype=torch.float32, device=device))

        for s_idx in range(S):
            model.s2_mean[s_idx].copy_(torch.tensor(read_f32(D_S2), dtype=torch.float32, device=device))
            model.s2_inv_std[s_idx].copy_(torch.tensor(read_f32(D_S2), dtype=torch.float32, device=device))
            model.e_b1[s_idx].copy_(torch.tensor(read_f32(HIDDEN_DIM), dtype=torch.float32, device=device))
            model.e_b2[s_idx].copy_(torch.tensor(read_f32(HIDDEN_DIM), dtype=torch.float32, device=device))
            model.e_bout[s_idx].fill_(float(read_f32(1)[0]))
            model.e_w1[s_idx].copy_(torch.tensor(read_w(HIDDEN_DIM * D_S2).reshape(HIDDEN_DIM, D_S2), device=device))
            model.e_w2[s_idx].copy_(torch.tensor(read_w(HIDDEN_DIM * HIDDEN_DIM).reshape(HIDDEN_DIM, HIDDEN_DIM), device=device))
            model.e_wout[s_idx].copy_(torch.tensor(read_w(HIDDEN_DIM), device=device))

    ood_hdr = hdr.get("ood_guard")
    if ood_hdr is not None:
        r_ood = int(ood_hdr["rank"])
        w_bytes = 2 if use_f16 else 4
        cursor += S * (D_S2 * 4 + r_ood * 4 + 3 * 4 + r_ood * D_S2 * w_bytes)

    if cursor != len(raw):
        raise ValueError(f"EREACT01 cursor mismatch: {cursor} != {len(raw)}")
    return atomic_e0, pair_weights


def export_ereact(
    model: ReactiveAceTorch,
    atomic_e0: np.ndarray,
    pair_weights: np.ndarray,
    out_path: Path,
    mixed_f16: bool,
    notes: str,
    model_name: str = "reactive-mechanosynth-chge-v1",
    teacher: str = "orb-v3-conservative-inf-omat + PBE-D3(BJ)",
) -> int:
    header = {
        "metadata": {
            "schema_version": 1,
            "name": model_name,
            "license": "MIT OR Apache-2.0",
            "teacher": teacher,
            "notes": notes,
        },
        "species": SPECIES,
        "r_zbl": float(R_ZBL),
        "r_cut_pair": float(R_CUT_PAIR),
        "pair_rbf_centers": [float(x) for x in PAIR_RBF_CENTERS],
        "pair_rbf_sigma": float(PAIR_RBF_SIGMA),
        "r_cut_env": float(R_CUT_ENV),
        "env_rbf0_centers": [float(x) for x in ENV_RBF0_CENTERS],
        "env_rbf0_sigma": float(ENV_RBF0_SIGMA),
        "env_rbf1_centers": [float(x) for x in ENV_RBF1_CENTERS],
        "env_rbf1_sigma": float(ENV_RBF1_SIGMA),
        "env_rbf2_centers": [float(x) for x in ENV_RBF2_CENTERS],
        "env_rbf2_sigma": float(ENV_RBF2_SIGMA),
        "env_hidden_dim": int(ENV_HIDDEN_DIM),
        "msg_dim": int(MSG_DIM),
        "r_cut": float(R_CUT_S2),
        "rbf_centers": [float(x) for x in S2_RBF_CENTERS],
        "rbf_sigma": float(S2_RBF_SIGMA),
        "k0": int(K0),
        "k1": int(K1),
        "k2": int(K2),
        "hidden_dim": int(HIDDEN_DIM),
        "weight_dtype": "f16" if mixed_f16 else "f32",
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    def to_f32(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    def to_w(arr: np.ndarray) -> bytes:
        if mixed_f16:
            return np.ascontiguousarray(arr, dtype="<f2").tobytes()
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    buf = bytearray()
    buf.extend(b"EREACT01")
    buf.extend(struct.pack("<I", len(hdr_bytes)))
    buf.extend(hdr_bytes)

    buf.extend(to_f32(atomic_e0))
    buf.extend(to_f32(pair_weights))

    env_mean = model.env_mean.detach().cpu().numpy()
    env_inv = model.env_inv_std.detach().cpu().numpy()
    env_w1 = model.env_w1.detach().cpu().numpy()
    env_b1 = model.env_b1.detach().cpu().numpy()
    env_w2 = model.env_w2.detach().cpu().numpy()
    env_b2 = model.env_b2.detach().cpu().numpy()
    for s_idx in range(S):
        buf.extend(to_f32(env_mean[s_idx]))
        buf.extend(to_f32(env_inv[s_idx]))
        buf.extend(to_f32(env_b1[s_idx]))
        buf.extend(to_f32(env_b2[s_idx]))
        buf.extend(to_w(env_w1[s_idx]))
        buf.extend(to_w(env_w2[s_idx]))

    w_rad = model.w_rad.detach().cpu().numpy()
    w_msg = model.w_msg.detach().cpu().numpy()
    b_msg = model.b_msg.detach().cpu().numpy()
    for s_idx in range(S):
        buf.extend(to_w(w_rad[s_idx]))
    for s_idx in range(S):
        buf.extend(to_w(w_msg[s_idx]))
    for s_idx in range(S):
        buf.extend(to_f32(b_msg[s_idx]))

    s2_mean = model.s2_mean.detach().cpu().numpy()
    s2_inv = model.s2_inv_std.detach().cpu().numpy()
    e_w1 = model.e_w1.detach().cpu().numpy()
    e_b1 = model.e_b1.detach().cpu().numpy()
    e_w2 = model.e_w2.detach().cpu().numpy()
    e_b2 = model.e_b2.detach().cpu().numpy()
    e_wout = model.e_wout.detach().cpu().numpy()
    e_bout = model.e_bout.detach().cpu().numpy()
    for s_idx in range(S):
        buf.extend(to_f32(s2_mean[s_idx]))
        buf.extend(to_f32(s2_inv[s_idx]))
        buf.extend(to_f32(e_b1[s_idx]))
        buf.extend(to_f32(e_b2[s_idx]))
        buf.extend(struct.pack("<f", float(e_bout[s_idx])))
        buf.extend(to_w(e_w1[s_idx]))
        buf.extend(to_w(e_w2[s_idx]))
        buf.extend(to_w(e_wout[s_idx]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return len(buf)


def evaluate_split(
    model: ReactiveAceTorch,
    frames: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
    qat: bool = False,
) -> dict[str, float]:
    model.eval()
    f_abs_all, f_abs_act = 0.0, 0.0
    f_sq_all, f_cnt_all, f_cnt_act = 0.0, 0, 0
    e_per_atom_abs = []
    rel_e_err = []

    by_traj_pred: dict[int, list[float]] = {}
    by_traj_true: dict[int, list[float]] = {}

    for i0 in range(0, len(frames), batch_size):
        chunk = frames[i0 : i0 + batch_size]
        bg = pack_supergraph(chunk, device)
        pos = bg["pos"].detach().requires_grad_(True)
        e_atom = model.forward_per_atom_energy(
            pos, bg["sp"], bg["env_src"], bg["env_dst"], bg["s2_src"], bg["s2_dst"], qat=qat
        )
        e_sum = torch.zeros(len(chunk), device=device, dtype=e_atom.dtype)
        e_sum.index_add_(0, bg["batch_idx"], e_atom)
        f_pred = -torch.autograd.grad(e_sum.sum(), pos, create_graph=False)[0]

        df = (f_pred - bg["f_target"]).detach().cpu().numpy()
        f_abs_all += float(np.sum(np.abs(df)))
        f_sq_all += float(np.sum(df * df))
        f_cnt_all += df.size

        aw = bg["atom_w"].detach().cpu().numpy()
        act = aw > 1.5
        if np.any(act):
            df_a = df[act]
            f_abs_act += float(np.sum(np.abs(df_a)))
            f_cnt_act += df_a.size

        ep = e_sum.detach().cpu().numpy()
        et = bg["e_target"].detach().cpu().numpy()
        na = bg["n_atoms"].detach().cpu().numpy()
        tids = bg["traj_ids"].detach().cpu().numpy()
        for k in range(len(chunk)):
            e_per_atom_abs.append(abs(float(ep[k] - et[k])) / max(float(na[k]), 1.0))
            tid = int(tids[k])
            by_traj_pred.setdefault(tid, []).append(float(ep[k]))
            by_traj_true.setdefault(tid, []).append(float(et[k]))

    for tid, ps in by_traj_pred.items():
        ts = by_traj_true[tid]
        if len(ps) >= 2:
            p_arr = np.asarray(ps) - np.mean(ps)
            t_arr = np.asarray(ts) - np.mean(ts)
            rel_e_err.extend(np.abs(p_arr - t_arr).tolist())

    return {
        "f_mae_mev_a": 1000.0 * f_abs_all / max(f_cnt_all, 1),
        "f_act_mae_mev_a": 1000.0 * f_abs_act / max(f_cnt_act, 1),
        "f_rmse_mev_a": 1000.0 * math.sqrt(f_sq_all / max(f_cnt_all, 1)),
        "e_mae_mev_at": 1000.0 * float(np.mean(e_per_atom_abs)) if e_per_atom_abs else 0.0,
        "rel_e_mae_mev": 1000.0 * float(np.mean(rel_e_err)) if rel_e_err else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Offline Reactive Mechanosynthesis ZBL+ACE specialist.")
    parser.add_argument("--data", nargs="+", required=True, help="One or more dataset directories")
    parser.add_argument("--out", required=True, help="Output .ereact file path")
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--max-force-filter", type=float, default=250.0, help="Skip frames with max|F| above threshold (eV/A)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--init-from", default=None, help="Warm-start weights and pair floor from an existing .ereact pack")
    parser.add_argument("--refit-pair-floor", action="store_true", help="Refit analytical e0 + pair spline to the new teacher when warm-starting with --init-from")
    parser.add_argument("--anchor-data", nargs="*", default=[], help="Optional full-subbox spectator/bulk force-only anchor dirs (zero energy or active-core weight)")
    parser.add_argument("--anchor-weight", type=float, default=0.15, help="Force weight multiplier for spectator/bulk anchor frames")
    parser.add_argument("--name", default="reactive-mechanosynth-chge-v1", help="Model metadata name")
    parser.add_argument("--teacher", default=None, help="Teacher metadata string (auto-detected from dataset if omitted)")
    parser.add_argument("--no-f16", action="store_true", help="Export f32 weights instead of mixed f16/f32")
    parser.add_argument("--no-zbl", action="store_true", help="Skip ZBL core subtraction (for training Δ-correction teachers)")
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | D_env={D_ENV}, D_s2={D_S2}, H_env={ENV_HIDDEN_DIM}, H2={HIDDEN_DIM}", flush=True)

    train_frames, val_frames = load_frames([Path(d) for d in args.data], max_force_filter=args.max_force_filter)
    anchor_frames: list[dict[str, Any]] = []
    if args.anchor_data:
        anchor_frames, _ = load_frames(
            [Path(d) for d in args.anchor_data],
            max_force_filter=args.max_force_filter,
            anchor_mode=True,
            anchor_weight=args.anchor_weight,
            start_traj_id=100000,
        )
        print(
            f"Loaded {len(anchor_frames)} spectator/bulk force-anchor frames "
            f"({sum(len(f['sp']) for f in anchor_frames):,} atoms, weight={args.anchor_weight}, zero energy/core weight).",
            flush=True,
        )
    all_train_frames = train_frames + anchor_frames
    print(
        f"Loaded {len(train_frames)} pure-teacher train frames ({sum(len(f['sp']) for f in train_frames):,} atoms) "
        f"and {len(val_frames)} strictly held-out val frames ({sum(len(f['sp']) for f in val_frames):,} atoms).",
        flush=True,
    )

    # Step 1: Subtract exact analytical ZBL core from all frames (unless --no-zbl for Δ-teacher)
    t0 = time.perf_counter()
    for fr in all_train_frames + val_frames:
        if args.no_zbl:
            fr["e_zbl_res"] = fr["e_tot"]
            fr["f_zbl_res"] = fr["f_tot"]
        else:
            e_zbl, f_zbl = eval_zbl_np(fr["pos"], fr["sp"])
            fr["e_zbl_res"] = fr["e_tot"] - e_zbl
            fr["f_zbl_res"] = fr["f_tot"] - f_zbl
    print(f"{'Skipped' if args.no_zbl else 'Subtracted'} analytical ZBL core in {time.perf_counter() - t0:.2f} s.", flush=True)

    # Step 2: Fit analytical e0 + 2-body radial pair baseline (or load from --init-from)
    t0 = time.perf_counter()
    init_model = ReactiveAceTorch(np.zeros((S, D_ENV)), np.ones((S, D_ENV))).to(device)
    if args.init_from:
        atomic_e0, pair_weights = load_ereact_into_model(Path(args.init_from), init_model, device)
        if args.refit_pair_floor:
            atomic_e0, pair_weights = fit_analytical_pair_floor(train_frames)
            print(
                f"Warm-started neural weights from {args.init_from} + refitted pair floor on new teacher "
                f"(e0={np.round(atomic_e0, 3)}, max|w|={np.max(np.abs(pair_weights)):.2f} eV).",
                flush=True,
            )
        else:
            print(f"Warm-started pair floor + weights from {args.init_from} (e0={np.round(atomic_e0, 3)}).", flush=True)
    else:
        atomic_e0, pair_weights = fit_analytical_pair_floor(train_frames)
        print(f"Fitted e0={np.round(atomic_e0, 3)} + 2-body pair spline (max|w|={np.max(np.abs(pair_weights)):.2f} eV) in {time.perf_counter() - t0:.2f} s.", flush=True)

    # Step 3: Subtract pair baseline & prebuild edge lists + torch tensors
    t0 = time.perf_counter()
    pair_f_errs = []
    for fr in all_train_frames + val_frames:
        e_p, f_p = eval_pair_np(fr["pos"], fr["sp"], atomic_e0, pair_weights)
        fr["e_ace_res"] = fr["e_zbl_res"] - e_p
        fr["f_ace_res"] = fr["f_zbl_res"] - f_p
        if fr in val_frames:
            pair_f_errs.append(float(np.mean(np.abs(fr["f_ace_res"]))) * 1000.0)
        esrc, edst, _ = build_directed_edges_np(fr["pos"], R_CUT_ENV)
        ssrc, sdst, _ = build_directed_edges_np(fr["pos"], R_CUT_S2)
        fr["pos_t"] = torch.tensor(fr["pos"], dtype=torch.float32)
        fr["sp_t"] = torch.tensor(fr["sp"], dtype=torch.long)
        fr["f_ace_t"] = torch.tensor(fr["f_ace_res"], dtype=torch.float32)
        fr["atom_w_t"] = torch.tensor(fr["atom_w"], dtype=torch.float32)
        fr["env_src_t"] = torch.tensor(esrc, dtype=torch.long)
        fr["env_dst_t"] = torch.tensor(edst, dtype=torch.long)
        fr["s2_src_t"] = torch.tensor(ssrc, dtype=torch.long)
        fr["s2_dst_t"] = torch.tensor(sdst, dtype=torch.long)
    train_frames = all_train_frames
    print(
        f"Prebuilt neighbor graphs in {time.perf_counter() - t0:.2f} s | "
        f"ZBL+Pair baseline val |F_res| MAE = {np.mean(pair_f_errs) if pair_f_errs else 0.0:.1f} meV/Å.",
        flush=True,
    )

    if args.init_from:
        model = init_model
    else:
        # Step 4: Compute Stage-1 per-species standardization on training split
        dummy = ReactiveAceTorch(np.zeros((S, D_ENV)), np.ones((S, D_ENV))).to(device)
        env_sums = np.zeros((S, D_ENV), dtype=np.float64)
        env_sq = np.zeros((S, D_ENV), dtype=np.float64)
        env_cnt = np.zeros(S, dtype=np.int64)
        with torch.no_grad():
            for i0 in range(0, len(train_frames), 32):
                bg = pack_supergraph(train_frames[i0 : i0 + 32], device)
                g = dummy.compute_stage1_desc(bg["pos"], bg["sp"], bg["env_src"], bg["env_dst"]).cpu().numpy()
                sp_np = bg["sp"].cpu().numpy()
                for s_idx in range(S):
                    m = sp_np == s_idx
                    if np.any(m):
                        env_sums[s_idx] += np.sum(g[m], axis=0)
                        env_sq[s_idx] += np.sum(g[m] * g[m], axis=0)
                        env_cnt[s_idx] += int(np.sum(m))
        env_mean = np.zeros((S, D_ENV), dtype=np.float64)
        env_inv_std = np.ones((S, D_ENV), dtype=np.float64)
        for s_idx in range(S):
            if env_cnt[s_idx] > 0:
                mu = env_sums[s_idx] / env_cnt[s_idx]
                var = np.maximum(env_sq[s_idx] / env_cnt[s_idx] - mu * mu, 0.0)
                std = np.sqrt(var)
                env_mean[s_idx] = mu
                env_inv_std[s_idx] = np.where(std > 1e-4, 1.0 / np.maximum(std, 0.05), 0.0)

        model = ReactiveAceTorch(env_mean, env_inv_std).to(device)

        # Calibrate initial Stage-2 standardization so initial activations sit cleanly in (-1, 1)
        s2_sums = np.zeros((S, D_S2), dtype=np.float64)
        s2_sq = np.zeros((S, D_S2), dtype=np.float64)
        s2_cnt = np.zeros(S, dtype=np.int64)
        with torch.no_grad():
            for i0 in range(0, min(len(train_frames), 256), 32):
                bg = pack_supergraph(train_frames[i0 : i0 + 32], device)
                g2 = model.compute_stage2_desc(
                    bg["pos"], bg["sp"], bg["env_src"], bg["env_dst"], bg["s2_src"], bg["s2_dst"]
                ).cpu().numpy()
                sp_np = bg["sp"].cpu().numpy()
                for s_idx in range(S):
                    m = sp_np == s_idx
                    if np.any(m):
                        s2_sums[s_idx] += np.sum(g2[m], axis=0)
                        s2_sq[s_idx] += np.sum(g2[m] * g2[m], axis=0)
                        s2_cnt[s_idx] += int(np.sum(m))
        s2_mean = np.zeros((S, D_S2), dtype=np.float32)
        s2_inv = np.ones((S, D_S2), dtype=np.float32)
        for s_idx in range(S):
            if s2_cnt[s_idx] > 0:
                mu = s2_sums[s_idx] / s2_cnt[s_idx]
                std = np.sqrt(np.maximum(s2_sq[s_idx] / s2_cnt[s_idx] - mu * mu, 0.0))
                s2_mean[s_idx] = mu.astype(np.float32)
                s2_inv[s_idx] = (1.0 / np.maximum(std, 0.15)).astype(np.float32)
        model.s2_mean.copy_(torch.tensor(s2_mean, device=device))
        model.s2_inv_std.copy_(torch.tensor(s2_inv, device=device))

    n_params = sum(p.numel() for p in model.parameters()) + len(atomic_e0) + len(pair_weights)
    print(f"Total trainable parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    rng = np.random.default_rng(args.seed)
    qat_start = int(args.epochs * 0.85) if not args.no_f16 else args.epochs + 1
    best_val_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        use_qat = epoch >= qat_start
        perm = rng.permutation(len(train_frames))
        ep_loss = 0.0
        ep_batches = 0

        for i0 in range(0, len(train_frames), args.batch_size):
            idxs = perm[i0 : i0 + args.batch_size]
            chunk = [train_frames[int(k)] for k in idxs]
            bg = pack_supergraph(chunk, device)
            pos = bg["pos"].detach().requires_grad_(True)

            e_atom = model.forward_per_atom_energy(
                pos, bg["sp"], bg["env_src"], bg["env_dst"], bg["s2_src"], bg["s2_dst"], qat=use_qat
            )
            e_pred = torch.zeros(len(chunk), device=device, dtype=e_atom.dtype)
            e_pred.index_add_(0, bg["batch_idx"], e_atom)
            f_pred = -torch.autograd.grad(e_pred.sum(), pos, create_graph=True)[0]

            # Reactive-core & force-magnitude weighted Huber loss (delta=3.0 keeps exact quadratic
            # supervision across 1-3 eV/Å covalent transition states while guarding >10 eV/Å spikes)
            f_huber = F.huber_loss(f_pred, bg["f_target"], reduction="none", delta=3.0).mean(dim=-1)
            f_mag = torch.linalg.norm(bg["f_target"], dim=-1)
            core_boost = torch.where(
                bg["atom_w"] > 1.5,
                1.0 + 1.2 * torch.clamp(f_mag, min=0.0, max=5.0),
                torch.ones_like(f_mag),
            )
            eff_w = bg["atom_w"] * core_boost
            w_norm = eff_w / (eff_w.mean() + 1e-8)
            loss_f = torch.mean(f_huber * w_norm)

            # Per-atom absolute energy loss (downweight open-shell 2-atom gas-phase pair scans)
            e_err_at = (e_pred - bg["e_target"]) / torch.clamp(bg["n_atoms"], min=1.0)
            loss_e = torch.mean(F.huber_loss(e_err_at, torch.zeros_like(e_err_at), reduction="none", delta=0.05) * bg["e_w"])

            # Vectorized within-trajectory relative reaction energy loss (nails barriers & reaction ΔE!)
            tids = bg["traj_ids"]
            valid_t = (tids[:, None] >= 0) & (tids[None, :] >= 0)
            same_traj = valid_t & (tids[:, None] == tids[None, :]) & torch.triu(
                torch.ones((len(chunk), len(chunk)), dtype=torch.bool, device=device), diagonal=1
            )
            if torch.any(same_traj):
                de_pred = e_pred[:, None] - e_pred[None, :]
                de_true = bg["e_target"][:, None] - bg["e_target"][None, :]
                loss_rel = F.huber_loss(de_pred[same_traj], de_true[same_traj], delta=0.25)
            else:
                loss_rel = torch.zeros((), device=device)

            loss = 1.0 * loss_f + 35.0 * loss_e + 0.50 * loss_rel
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            ep_loss += float(loss.item())
            ep_batches += 1

        scheduler.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == qat_start or epoch == args.epochs:
            tr_m = evaluate_split(model, train_frames[:256], device, batch_size=24, qat=use_qat)
            va_m = evaluate_split(model, val_frames, device, batch_size=24, qat=use_qat) if val_frames else tr_m
            score = va_m["f_act_mae_mev_a"] + 0.3 * va_m["rel_e_mae_mev"]
            tag = " [QAT]" if use_qat else ""
            if score < best_val_score and (epoch >= qat_start or args.no_f16 or epoch < qat_start):
                # Prefer best QAT checkpoint once QAT begins
                if not use_qat or best_state is None or score < best_val_score:
                    best_val_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"Epoch {epoch:3d}/{args.epochs}{tag} | loss={ep_loss / max(ep_batches, 1):.4f} | "
                f"tr F_act={tr_m['f_act_mae_mev_a']:5.1f} meV/Å | "
                f"val F_all={va_m['f_mae_mev_a']:5.1f} F_act={va_m['f_act_mae_mev_a']:5.1f} meV/Å | "
                f"val E={va_m['e_mae_mev_at']:4.2f} meV/at relΔE={va_m['rel_e_mae_mev']:5.1f} meV",
                flush=True,
            )
            if epoch == qat_start - 1:
                # Reset best tracker at QAT transition so final exported weights are QAT-optimal
                best_val_score = float("inf")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    final_val = evaluate_split(model, val_frames, device, batch_size=24, qat=not args.no_f16) if val_frames else {}
    notes = (
        f"ZBL + 2-body pair + 1-hop state-coupled Cartesian ACE-MLP (C, H, Ge); "
        f"heldout F_act={final_val.get('f_act_mae_mev_a', 0.0):.1f} meV/A, "
        f"rel_dE={final_val.get('rel_e_mae_mev', 0.0):.1f} meV."
    )
    teacher_str = args.teacher
    if not teacher_str:
        # Auto-detect teacher label from first dataset JSON
        teacher_str = "orb-v3-conservative-inf-omat + PBE-D3(BJ)"
        for d in args.data:
            for jp in sorted(Path(d).glob("*.json")):
                try:
                    tval = json.loads(jp.read_text(encoding="utf-8")).get("teacher")
                    if tval:
                        teacher_str = str(tval)
                        break
                except Exception:
                    continue
            if teacher_str != "orb-v3-conservative-inf-omat + PBE-D3(BJ)":
                break
    out_path = Path(args.out)
    n_bytes = export_ereact(
        model,
        atomic_e0,
        pair_weights,
        out_path,
        mixed_f16=not args.no_f16,
        notes=notes,
        model_name=args.name,
        teacher=teacher_str,
    )
    print(
        f"\nExported {out_path} ({n_bytes / 1024.0:.2f} KB, {'mixed f16/f32' if not args.no_f16 else 'f32'}) "
        f"in {time.perf_counter() - t_start:.1f} s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

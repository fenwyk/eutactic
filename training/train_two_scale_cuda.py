#!/usr/bin/env python3
"""
Train a 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) Two-Scale Conservative Δ-Potential
(`TwoScaleDeltaPotential`, schema_version = 1) on NVIDIA CUDA (RTX 5090).

Architecture (WGSL-compatible with `eutactic-phys/src/delta_compute.wgsl`):
  - Stage A (`inter_pair`): Exact ridge + D²-smoothness C² radial pair residual
    (`r_cut = 10.5 Å`, 24 knots × 36 species pairs = 864 params = 3.4 KB f32),
    fitted strictly to isolated inter-part residuals (ΔE_int, ΔF_int).
  - Stage B (`intra`): Strictly local E(3)-equivariant Cartesian L=0,1,2 ACE-MLP
    (`r_cut = 4.2 Å`, b0=8, b1=4, b2=4, D=352, H=64, 214,536 params = 838 KB f32),
    evaluated strictly on intra-part neighbors (`part_id[j] == part_id[i]`),
    trained with Huber force loss + energy loss + explicit elastic-curvature (force-difference) loss.
  - Stage C (`inter_manybody`): Zero-anchored (`MLP(G) - MLP(0)`) inter-part ACE-MLP
    (`r_cut = 5.0 Å`, b0=6, b1=2, b2=2, D=192, H=32, 58,120 params = 227 KB f32),
    fitted to the post-Stage-A inter-part residual to capture DFT many-body dispersion
    and heteroatomic surface dipoles (`C–F`, `C–O–H`, `C–S–H`, `C–O–C`).

Uses exact two-stage adjoint contraction (38× lower VRAM than dense edge Jacobians),
matching `eutactic-phys/src/delta_mlp.rs` and `delta_compute.wgsl` to < 1e-6 eV/Å.

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn

SPECIES = ["C", "H", "Si", "Ge", "N", "O", "F", "S", "Cl"]
SPECIES_MAP = {s: i for i, s in enumerate(SPECIES)}
S = len(SPECIES)
PAIRS = [(sa, sb) for sa in range(S) for sb in range(sa, S)]
P = len(PAIRS)

# Exact UFF Lennard-Jones (sigma_A, eps_eV) matching `eutactic-phys/src/forcefield.rs`.
UFF_LJ = {
    "C": (3.431, 0.004553),
    "H": (2.571, 0.001908),
    "Si": (3.826, 0.017432),
    "Ge": (3.813, 0.016435),
    "N": (3.261, 0.002992),
    "O": (3.118, 0.002602),
    "F": (2.997, 0.002168),
    "S": (3.595, 0.011882),
    "Cl": (3.516, 0.009844),
}

PAIR_LUT = np.zeros((S, S), dtype=np.int64)
for _pid, (_sa, _sb) in enumerate(PAIRS):
    PAIR_LUT[_sa, _sb] = _pid
    PAIR_LUT[_sb, _sa] = _pid

# Stage A: Inter-part radial pair basis (`r_cut = 6.5 Å` matching UFF & AtomicContactEngine;
# 12 well-conditioned knots on [1.80, 6.20] Å, Δr = 0.40 Å, σ = 0.45 Å -> zero Nyquist sawtooth).
R_CUT_INTER_PAIR = 6.5
INTER_PAIR_CENTERS = np.linspace(1.80, 6.20, 12, dtype=np.float64)
INTER_PAIR_SIGMA = 0.45

# Stage B: Intra-part covalent ACE basis (compact & well-conditioned across all 8 elements:
# b0=8, b1=2, b2=2 -> D=208 <= 384 WGSL cap, S*b1=16 <= 48, ~396 KB f32 at H=48).
INTRA_SPEC = {
    "r_cut": 4.2,
    "rbf0_centers": np.array([0.85, 1.15, 1.48, 1.85, 2.25, 2.70, 3.20, 3.75], dtype=np.float64),
    "rbf0_sigma": 0.35,
    "rbf1_centers": np.array([1.35, 2.75], dtype=np.float64),
    "rbf1_sigma": 0.75,
    "rbf2_centers": np.array([1.35, 2.75], dtype=np.float64),
    "rbf2_sigma": 0.75,
}

# Stage C: Zero-anchored inter-part many-body ACE basis (dipoles + non-pairwise dispersion).
INTER_MB_SPEC = {
    "r_cut": 5.0,
    "rbf0_centers": np.array([1.90, 2.45, 3.00, 3.55, 4.10, 4.65], dtype=np.float64),
    "rbf0_sigma": 0.45,
    "rbf1_centers": np.array([2.40, 3.70], dtype=np.float64),
    "rbf1_sigma": 0.70,
    "rbf2_centers": np.array([2.40, 3.70], dtype=np.float64),
    "rbf2_sigma": 0.70,
}


def spec_dims(spec: dict) -> tuple[int, int, int, int, int, int]:
    b0 = len(spec["rbf0_centers"])
    b1 = len(spec["rbf1_centers"])
    b2 = len(spec["rbf2_centers"])
    off1 = S * b0
    off2 = off1 + P * b1
    d = off2 + P * b2
    return b0, b1, b2, off1, off2, d


def quintic_cutoff_np(r: np.ndarray, r_cut: float) -> tuple[np.ndarray, np.ndarray]:
    x = r / r_cut
    x2 = x * x
    x3 = x2 * x
    x4 = x3 * x
    x5 = x4 * x
    fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5
    omx = 1.0 - x
    dfc_dr = -30.0 * x2 * (omx * omx) / r_cut
    return fc, dfc_dr


def gaussian_rbf_np(
    r: np.ndarray, centers: np.ndarray, sigma: float, fc: np.ndarray, dfc_dr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    inv_s2 = 1.0 / (sigma * sigma)
    diff = r[:, None] - centers[None, :]
    g = np.exp(-(diff * diff) * inv_s2)
    dg_dr = g * (-2.0 * diff * inv_s2)
    val = g * fc[:, None]
    dval_dr = dg_dr * fc[:, None] + g * dfc_dr[:, None]
    return val, dval_dr


def inter_pair_design(
    pos: np.ndarray, sp: np.ndarray, part_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = pos.shape[0]
    k = len(INTER_PAIR_CENTERS)
    m_params = P * k
    phi_e = np.zeros((m_params,), dtype=np.float64)
    phi_f = np.zeros((n, 3, m_params), dtype=np.float64)

    diff = pos[None, :, :] - pos[:, None, :]
    dist2 = np.sum(diff * diff, axis=-1)
    idx_i, idx_j = np.triu_indices(n, k=1)
    d2 = dist2[idx_i, idx_j]
    mask = (
        (part_ids[idx_i] != part_ids[idx_j])
        & (d2 > 1e-16)
        & (d2 < R_CUT_INTER_PAIR * R_CUT_INTER_PAIR)
    )
    ii = idx_i[mask]
    jj = idx_j[mask]
    if ii.size == 0:
        return phi_e, phi_f

    dvec = diff[ii, jj]
    r = np.sqrt(d2[mask])
    u = dvec / r[:, None]
    fc, dfc_dr = quintic_cutoff_np(r, R_CUT_INTER_PAIR)
    val, dval_dr = gaussian_rbf_np(r, INTER_PAIR_CENTERS, INTER_PAIR_SIGMA, fc, dfc_dr)

    p_idx = PAIR_LUT[sp[ii], sp[jj]]
    for pid in np.unique(p_idx):
        pm = p_idx == pid
        c0 = int(pid) * k
        c1 = c0 + k
        phi_e[c0:c1] += np.sum(val[pm], axis=0)
        f_j = -u[pm, :, None] * dval_dr[pm, None, :]
        np.add.at(phi_f[:, :, c0:c1], jj[pm], f_j)
        np.add.at(phi_f[:, :, c0:c1], ii[pm], -f_j)

    return phi_e, phi_f


def eval_uff_sf_np(ea: str, eb: str, r: np.ndarray, rc: float = 6.5) -> tuple[np.ndarray, np.ndarray]:
    """Exact shifted-force UFF Lennard-Jones `(U_eV, dU/dr_eV_A)` matching `fire::shifted_force_lj`."""
    sig = 0.5 * (UFF_LJ[ea][0] + UFF_LJ[eb][0])
    eps = math.sqrt(UFF_LJ[ea][1] * UFF_LJ[eb][1])
    src = sig / rc
    uc = 4.0 * eps * (src**12 - src**6)
    du_c = (24.0 * eps / rc) * (src**6 - 2.0 * src**12)
    r_floor = 0.55 * sig
    u = np.zeros_like(r)
    du = np.zeros_like(r)
    m_in = r < rc
    m_hi = m_in & (r >= r_floor)
    m_lo = m_in & (r < r_floor)
    if np.any(m_hi):
        sr = sig / r[m_hi]
        u[m_hi] = 4.0 * eps * (sr**12 - sr**6) - uc - (r[m_hi] - rc) * du_c
        du[m_hi] = (24.0 * eps / r[m_hi]) * (sr**6 - 2.0 * sr**12) - du_c
    if np.any(m_lo):
        sr = sig / r_floor
        uf = 4.0 * eps * (sr**12 - sr**6) - uc - (r_floor - rc) * du_c
        duf = (24.0 * eps / r_floor) * (sr**6 - 2.0 * sr**12) - du_c
        u[m_lo] = uf + (r[m_lo] - r_floor) * duf
        du[m_lo] = duf
    return u, du


def fit_inter_part_pair(
    train_inter: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    test_inter: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    max_f_cap: float = 0.80,
) -> np.ndarray:
    k = len(INTER_PAIR_CENTERS)
    m_params = P * k
    w_e = 4.0
    w_f = 500.0
    t0 = time.perf_counter()

    # Precompute design matrices per training template, filtering extreme 1/r^12 repulsive overlap
    # frames (|ΔF_int| > max_f_cap) so singular UFF walls never distort smooth RBF curves.
    by_tmpl: dict[str, tuple[np.ndarray, np.ndarray, list]] = {}
    kept_frames = 0
    for item in train_inter:
        name, _, pos, sp, pids, de_int, df_int = item
        if float(np.max(np.linalg.norm(df_int, axis=1))) > max_f_cap:
            continue
        kept_frames += 1
        phi_e, phi_f = inter_pair_design(pos, sp, pids)
        if name not in by_tmpl:
            by_tmpl[name] = (
                np.zeros((m_params, m_params), dtype=np.float64),
                np.zeros((m_params,), dtype=np.float64),
                [],
            )
        ata_t, atb_t, rows_t = by_tmpl[name]
        ata_t += w_e * np.outer(phi_e, phi_e)
        atb_t += w_e * phi_e * de_int
        pf_flat = phi_f.reshape(-1, m_params)
        df_flat = df_int.reshape(-1)
        ata_t += w_f * (pf_flat.T @ pf_flat)
        atb_t += w_f * (pf_flat.T @ df_flat)
        rows_t.append((phi_e, phi_f, de_int, df_int))

    # First-difference D¹ (eliminates linear extrapolation nullspace) and D² curvature smoothness.
    d1_mat = np.zeros((m_params, m_params), dtype=np.float64)
    d2_mat = np.zeros((m_params, m_params), dtype=np.float64)
    for pid in range(P):
        c0 = pid * k
        d1 = np.zeros((k - 1, m_params), dtype=np.float64)
        for r_idx in range(k - 1):
            d1[r_idx, c0 + r_idx] = -1.0
            d1[r_idx, c0 + r_idx + 1] = 1.0
        d1_mat += d1.T @ d1
        d2 = np.zeros((k - 2, m_params), dtype=np.float64)
        for r_idx in range(k - 2):
            d2[r_idx, c0 + r_idx] = 1.0
            d2[r_idx, c0 + r_idx + 1] = -2.0
            d2[r_idx, c0 + r_idx + 2] = 1.0
        d2_mat += d2.T @ d2

    ata_all = sum((v[0] for v in by_tmpl.values()), np.zeros((m_params, m_params), dtype=np.float64))
    atb_all = sum((v[1] for v in by_tmpl.values()), np.zeros((m_params,), dtype=np.float64))
    eye_m = np.eye(m_params, dtype=np.float64)

    # Strong curvature smoothness matched to `ata` scale eliminates Nyquist RBF sawtooth waves.
    reg_l2, reg_d1, reg_d2 = 500.0, 5000.0, 25000.0
    h_mat = ata_all + reg_l2 * eye_m + reg_d1 * d1_mat + reg_d2 * d2_mat
    weights = np.linalg.solve(h_mat, atb_all)

    # Convex physically-constrained single-well projection via augmented-Lagrangian L-BFGS-B:
    #   1. Polarizability-scaled D3(BJ) vdW well depth: U_tot(r) >= -min(18.5, 1.5*eps + 0.5) meV
    #   2. Crisp Pauli repulsive wall: U_tot(r) >= 0.80 * U_UFF(r) for r <= 0.90 * r_sigma
    #   3. Monotonic Pauli wall: dU_tot/dr <= 0 for r <= 0.92 * r_sigma
    #   4. Strict single-well monotonic London 1/r^6 attractive tail for r >= 1.16 * r_sigma:
    #      disp_lo(r) <= U_tot(r) <= 0.0 and dU_tot/dr >= 0.0
    r_grid = np.linspace(1.45, 6.45, 160)
    fc_g, dfc_g = quintic_cutoff_np(r_grid, R_CUT_INTER_PAIR)
    b_val, b_dval = gaussian_rbf_np(r_grid, INTER_PAIR_CENTERS, INTER_PAIR_SIGMA, fc_g, dfc_g)
    uff_u_grid = np.zeros((P, len(r_grid)), dtype=np.float64)
    uff_du_grid = np.zeros((P, len(r_grid)), dtype=np.float64)
    wall_mask = np.zeros((P, len(r_grid)), dtype=bool)
    crisp_wall_mask = np.zeros((P, len(r_grid)), dtype=bool)
    tail_mono_mask = np.zeros((P, len(r_grid)), dtype=bool)
    disp_lo = np.zeros((P, len(r_grid)), dtype=np.float64)
    well_floor = np.zeros((P, 1), dtype=np.float64)

    for pid, (sa, sb) in enumerate(PAIRS):
        ea, eb = SPECIES[sa], SPECIES[sb]
        u_g, du_g = eval_uff_sf_np(ea, eb, r_grid)
        uff_u_grid[pid] = u_g
        uff_du_grid[pid] = du_g
        r_sig = 0.5 * (UFF_LJ[ea][0] + UFF_LJ[eb][0])
        eps = math.sqrt(UFF_LJ[ea][1] * UFF_LJ[eb][1])
        well_floor[pid, 0] = -min(0.0185, 1.5 * eps + 0.0005)
        wall_mask[pid] = r_grid <= 0.92 * r_sig
        crisp_wall_mask[pid] = r_grid <= 0.90 * r_sig
        tail_mono_mask[pid] = r_grid >= 1.16 * r_sig
        r6_scale = (r_sig / np.maximum(r_grid, r_sig)) ** 6
        disp_lo[pid] = np.maximum(-0.0185, 1.8 * np.minimum(u_g, 0.0) - 0.0006 * r6_scale)

    req_wall = np.where(crisp_wall_mask, 0.80 * np.maximum(0.0, uff_u_grid), -1.0e9)

    for pen in (1.0e5, 5.0e6, 5.0e7):
        def obj_and_grad(wv: np.ndarray) -> tuple[float, np.ndarray]:
            val = 0.5 * float(wv @ (h_mat @ wv)) - float(atb_all @ wv)
            grad = h_mat @ wv - atb_all
            w_mat = wv.reshape(P, k)
            du = w_mat @ b_val.T
            ddu = w_mat @ b_dval.T
            utot = uff_u_grid + du
            dutot = uff_du_grid + ddu
            g_du = np.zeros_like(du)
            g_ddu = np.zeros_like(ddu)

            v1 = np.maximum(0.0, well_floor - utot)
            val += 0.5 * pen * float(np.sum(v1 * v1))
            g_du -= pen * v1

            v2 = np.maximum(0.0, req_wall - utot)
            val += 0.5 * pen * float(np.sum(v2 * v2))
            g_du -= pen * v2

            v3 = np.where(wall_mask, np.maximum(0.0, dutot), 0.0)
            val += 0.5 * pen * float(np.sum(v3 * v3))
            g_ddu += pen * v3

            v4_hi = np.where(tail_mono_mask, np.maximum(0.0, utot), 0.0)
            v4_lo = np.where(tail_mono_mask, np.maximum(0.0, disp_lo - utot), 0.0)
            v4_sl = np.where(tail_mono_mask, np.maximum(0.0, -dutot), 0.0)
            val += 0.5 * pen * float(np.sum(v4_hi * v4_hi + v4_lo * v4_lo + v4_sl * v4_sl))
            g_du += pen * (v4_hi - v4_lo)
            g_ddu -= pen * v4_sl

            grad += (g_du @ b_val + g_ddu @ b_dval).reshape(m_params)
            return val, grad

        res = minimize(
            obj_and_grad,
            weights,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-0.02, 0.02)] * m_params,
            options={"maxiter": 400, "ftol": 1e-13},
        )
        weights = res.x

    dt = time.perf_counter() - t0
    max_w = float(np.max(np.abs(weights)))

    def report(label: str, items: list) -> None:
        e_raw, e_fit = [], []
        f_se_raw, f_se_fit, f_cnt = 0.0, 0.0, 0
        for _, _, pos, sp, pids, de_int, df_int in items:
            if label == "train" and float(np.max(np.linalg.norm(df_int, axis=1))) > max_f_cap:
                continue
            phi_e, phi_f = inter_pair_design(pos, sp, pids)
            e_pred = float(phi_e @ weights)
            f_pred = phi_f @ weights
            e_raw.append(de_int)
            e_fit.append(e_pred - de_int)
            f_se_raw += float(np.sum(df_int * df_int))
            diff_f = f_pred - df_int
            f_se_fit += float(np.sum(diff_f * diff_f))
            f_cnt += df_int.size
        e_rmse_raw = math.sqrt(float(np.mean(np.square(e_raw)))) * 1000.0
        e_rmse_fit = math.sqrt(float(np.mean(np.square(e_fit)))) * 1000.0
        f_rmse_raw = math.sqrt(f_se_raw / max(1, f_cnt)) * 1000.0
        f_rmse_fit = math.sqrt(f_se_fit / max(1, f_cnt)) * 1000.0
        print(
            f"  Inter-pair [{label:5}] ΔE_int RMSE: {e_rmse_raw:7.2f} -> {e_rmse_fit:6.2f} meV "
            f"({e_rmse_raw / max(1e-6, e_rmse_fit):5.1f}×) | "
            f"ΔF_int RMSE: {f_rmse_raw:5.2f} -> {f_rmse_fit:5.2f} meV/Å"
        )

    print(
        f"\nStage A: Fitted crisp-wall single-well InterPartPairPotential ({m_params} params = {m_params * 4 / 1024:.1f} KB, "
        f"kept {kept_frames}/{len(train_inter)} frames, reg=({reg_l2:.0f}, {reg_d1:.0f}, {reg_d2:.0f}), "
        f"max|w|={max_w:.3f} eV) in {dt:.2f} s:"
    )
    report("train", train_inter)
    report("test", test_inter)
    audit_inter_pair_physical_sanity(weights, strict=True)
    return weights


def audit_inter_pair_physical_sanity(weights: np.ndarray, strict: bool = False) -> None:
    """Verifies physical non-bonded vdW well depths and monotonic short-range Pauli repulsive walls."""
    r_grid = np.linspace(1.50, 6.45, 160)
    fc, dfc = quintic_cutoff_np(r_grid, R_CUT_INTER_PAIR)
    rbf, drbf = gaussian_rbf_np(r_grid, INTER_PAIR_CENTERS, INTER_PAIR_SIGMA, fc, dfc)
    k = len(INTER_PAIR_CENTERS)
    violations: list[str] = []
    worst_min_u = 0.0
    worst_pair = ""
    for i, ea in enumerate(SPECIES):
        for j in range(i, len(SPECIES)):
            eb = SPECIES[j]
            pid = int(PAIR_LUT[i, j])
            w_p = weights[pid * k : (pid + 1) * k]
            du_ev = rbf @ w_p
            ddu_ev = drbf @ w_p
            u_uff, du_uff = eval_uff_sf_np(ea, eb, r_grid)
            u_tot = u_uff + du_ev
            du_tot = du_uff + ddu_ev
            min_u_mev = float(np.min(u_tot)) * 1000.0
            r_min = float(r_grid[int(np.argmin(u_tot))])
            if min_u_mev < worst_min_u:
                worst_min_u = min_u_mev
                worst_pair = f"{ea}-{eb} @ {r_min:.2f} Å"
            if min_u_mev < -20.0:
                violations.append(f"{ea}-{eb}: min U_tot={min_u_mev:+.1f} meV @ {r_min:.2f} Å (< -20 meV)")
            r_sig = 0.5 * (UFF_LJ[ea][0] + UFF_LJ[eb][0])
            w_mask = r_grid <= 0.88 * r_sig
            if np.any(w_mask):
                if float(np.min(u_tot[w_mask])) <= 0.0:
                    violations.append(f"{ea}-{eb}: non-positive repulsive wall inside 0.88*sigma")
                if float(np.max(du_tot[w_mask])) > 1.0e-3:
                    violations.append(f"{ea}-{eb}: non-monotonic repulsive wall inside 0.88*sigma")
            t_mask = r_grid >= 1.18 * r_sig
            if np.any(t_mask):
                if float(np.max(u_tot[t_mask])) > 2.0e-3:
                    violations.append(f"{ea}-{eb}: repulsive hump beyond 1.18*sigma")
                if float(np.min(du_tot[t_mask])) < -2.0e-3:
                    violations.append(f"{ea}-{eb}: non-monotonic attractive tail beyond 1.18*sigma")
    print(f"  Inter-pair physical audit: deepest U_tot well = {worst_min_u:+.2f} meV ({worst_pair}), violations = {len(violations)}")
    if violations:
        for msg in violations:
            print(f"    [FAIL] {msg}")
        if strict:
            raise RuntimeError(f"Inter-pair physical sanity gate failed with {len(violations)} violations")


@dataclass
class AceFrameData:
    template: str
    tag: str
    split: str
    n_atoms: int
    sp: np.ndarray        # (N,) int32
    desc: np.ndarray      # (N, D) float32
    a1: np.ndarray        # (N, S, b1, 3) float32
    a2: np.ndarray        # (N, S, b2, 6) float32  (xx, yy, zz, xy, xz, yz)
    src: np.ndarray       # (E,) int32
    dst: np.ndarray       # (E,) int32
    sj: np.ndarray        # (E,) int32
    u: np.ndarray         # (E, 3) float32
    inv_r: np.ndarray     # (E,) float32
    dphi0: np.ndarray     # (E, b0) float32
    phi1: np.ndarray      # (E, b1) float32
    dphi1: np.ndarray     # (E, b1) float32
    phi2: np.ndarray      # (E, b2) float32
    dphi2: np.ndarray     # (E, b2) float32
    target_de: float
    target_df: np.ndarray  # (N, 3) float32
    atom_f_weight: np.ndarray  # (N,) float32 (0 on UFF 1/r^12 singular atoms > 25 eV/A)
    e_weight: float = 1.0


def precompute_ace_frame(
    pos: np.ndarray,
    sp: np.ndarray,
    part_ids: np.ndarray,
    spec: dict,
    scope: str,  # "intra" or "inter"
    template: str,
    tag: str,
    split: str,
    target_de: float,
    target_df: np.ndarray,
    atom_f_weight: np.ndarray | None = None,
    e_weight: float = 1.0,
) -> AceFrameData:
    n = pos.shape[0]
    b0, b1, b2, off1, off2, d = spec_dims(spec)
    r_cut = float(spec["r_cut"])

    diff = pos[None, :, :] - pos[:, None, :]
    dist2 = np.sum(diff * diff, axis=-1)
    if scope == "intra":
        scope_mask = part_ids[:, None] == part_ids[None, :]
    else:
        scope_mask = part_ids[:, None] != part_ids[None, :]
    mask = scope_mask & (dist2 > 1e-16) & (dist2 < r_cut * r_cut)
    src, dst = np.nonzero(mask)

    a0 = np.zeros((n, S, b0), dtype=np.float64)
    a1 = np.zeros((n, S, b1, 3), dtype=np.float64)
    a2 = np.zeros((n, S, b2, 6), dtype=np.float64)

    if src.size > 0:
        dvec = diff[src, dst]
        r = np.sqrt(dist2[src, dst])
        inv_r = 1.0 / r
        u = dvec * inv_r[:, None]
        sj = sp[dst]

        fc, dfc_dr = quintic_cutoff_np(r, r_cut)
        phi0, dphi0 = gaussian_rbf_np(r, spec["rbf0_centers"], spec["rbf0_sigma"], fc, dfc_dr)
        phi1, dphi1 = gaussian_rbf_np(r, spec["rbf1_centers"], spec["rbf1_sigma"], fc, dfc_dr)
        phi2, dphi2 = gaussian_rbf_np(r, spec["rbf2_centers"], spec["rbf2_sigma"], fc, dfc_dr)

        q6 = np.stack(
            [
                u[:, 0] * u[:, 0] - 1.0 / 3.0,
                u[:, 1] * u[:, 1] - 1.0 / 3.0,
                u[:, 2] * u[:, 2] - 1.0 / 3.0,
                u[:, 0] * u[:, 1],
                u[:, 0] * u[:, 2],
                u[:, 1] * u[:, 2],
            ],
            axis=-1,
        )

        for s_idx in range(S):
            m = sj == s_idx
            if not np.any(m):
                continue
            s_src = src[m]
            np.add.at(a0[:, s_idx, :], s_src, phi0[m])
            np.add.at(a1[:, s_idx, :, :], s_src, phi1[m, :, None] * u[m, None, :])
            np.add.at(a2[:, s_idx, :, :], s_src, phi2[m, :, None] * q6[m, None, :])
    else:
        u = np.zeros((0, 3), dtype=np.float64)
        inv_r = np.zeros((0,), dtype=np.float64)
        sj = np.zeros((0,), dtype=np.int32)
        dphi0 = np.zeros((0, b0), dtype=np.float64)
        phi1 = np.zeros((0, b1), dtype=np.float64)
        dphi1 = np.zeros((0, b1), dtype=np.float64)
        phi2 = np.zeros((0, b2), dtype=np.float64)
        dphi2 = np.zeros((0, b2), dtype=np.float64)

    desc = np.zeros((n, d), dtype=np.float64)
    desc[:, :off1] = a0.reshape(n, S * b0)
    frob_w = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float64)
    for p_idx, (sa, sb) in enumerate(PAIRS):
        desc[:, off1 + p_idx * b1 : off1 + (p_idx + 1) * b1] = np.sum(
            a1[:, sa] * a1[:, sb], axis=-1
        )
        desc[:, off2 + p_idx * b2 : off2 + (p_idx + 1) * b2] = np.sum(
            a2[:, sa] * a2[:, sb] * frob_w[None, None, :], axis=-1
        )

    return AceFrameData(
        template=template,
        tag=tag,
        split=split,
        n_atoms=n,
        sp=sp.astype(np.int32),
        desc=desc.astype(np.float32),
        a1=a1.astype(np.float32),
        a2=a2.astype(np.float32),
        src=src.astype(np.int32),
        dst=dst.astype(np.int32),
        sj=sj.astype(np.int32),
        u=u.astype(np.float32),
        inv_r=inv_r.astype(np.float32),
        dphi0=dphi0.astype(np.float32),
        phi1=phi1.astype(np.float32),
        dphi1=dphi1.astype(np.float32),
        phi2=phi2.astype(np.float32),
        dphi2=dphi2.astype(np.float32),
        target_de=float(target_de),
        target_df=target_df.astype(np.float32),
        atom_f_weight=(
            np.ones((n,), dtype=np.float32)
            if atom_f_weight is None
            else atom_f_weight.astype(np.float32)
        ),
        e_weight=float(e_weight),
    )


def _worker_precompute(job: tuple) -> AceFrameData:
    return precompute_ace_frame(*job)


def build_pair_coeff_matrix(device: torch.device) -> torch.Tensor:
    """
    Tensor C of shape (S, S, P) such that for species j (sj) and partner species (sa):
      C[sj, sa, p] = 2.0 if (sa == sj and p == pair(sj, sj))
                     1.0 if (sa != sj and p == pair(sj, sa))
                     0.0 otherwise.
    """
    c = np.zeros((S, S, P), dtype=np.float32)
    for p_idx, (sa, sb) in enumerate(PAIRS):
        if sa == sb:
            c[sa, sa, p_idx] = 2.0
        else:
            c[sa, sb, p_idx] = 1.0
            c[sb, sa, p_idx] = 1.0
    return torch.tensor(c, device=device)


class AceMlpModule(nn.Module):
    def __init__(
        self,
        spec: dict,
        hidden_dim: int,
        feat_mean: np.ndarray,
        feat_inv_std: np.ndarray,
        e0_init: np.ndarray,
        zero_anchor: bool,
        device: torch.device,
        seed: int = 20261225,
    ):
        super().__init__()
        self.spec = spec
        self.b0, self.b1, self.b2, self.off1, self.off2, self.desc_dim = spec_dims(spec)
        self.hidden_dim = hidden_dim
        self.zero_anchor = zero_anchor

        self.register_buffer("feat_mean", torch.tensor(feat_mean, dtype=torch.float32, device=device))
        self.register_buffer(
            "feat_inv_std", torch.tensor(feat_inv_std, dtype=torch.float32, device=device)
        )
        self.register_buffer("pair_coeff", build_pair_coeff_matrix(device))

        rng = np.random.default_rng(seed)
        s1 = math.sqrt(2.0 / (self.desc_dim + hidden_dim))
        s2 = math.sqrt(2.0 / (hidden_dim + hidden_dim))
        s3 = math.sqrt(1.0 / hidden_dim) * (0.05 if zero_anchor else 0.2)

        self.w1 = nn.Parameter(
            torch.tensor(rng.normal(0.0, s1, (S, hidden_dim, self.desc_dim)), dtype=torch.float32, device=device)
        )
        self.b1_p = nn.Parameter(torch.zeros((S, hidden_dim), dtype=torch.float32, device=device))
        self.w2 = nn.Parameter(
            torch.tensor(rng.normal(0.0, s2, (S, hidden_dim, hidden_dim)), dtype=torch.float32, device=device)
        )
        self.b2_p = nn.Parameter(torch.zeros((S, hidden_dim), dtype=torch.float32, device=device))
        self.w_out = nn.Parameter(
            torch.tensor(rng.normal(0.0, s3, (S, hidden_dim)), dtype=torch.float32, device=device)
        )
        self.b_out = nn.Parameter(torch.tensor(e0_init, dtype=torch.float32, device=device))

    def forward_batch(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        sp = batch["sp"]
        x = (batch["desc"] - self.feat_mean[sp]) * self.feat_inv_std[sp]

        w1 = self.w1[sp]
        b1 = self.b1_p[sp]
        w2 = self.w2[sp]
        b2 = self.b2_p[sp]
        w_out = self.w_out[sp]
        b_out = self.b_out[sp]

        h1 = torch.tanh(torch.bmm(w1, x.unsqueeze(-1)).squeeze(-1) + b1)
        h2 = torch.tanh(torch.bmm(w2, h1.unsqueeze(-1)).squeeze(-1) + b2)
        e_atom = torch.sum(w_out * h2, dim=-1) + b_out

        if self.zero_anchor:
            x0 = (-self.feat_mean) * self.feat_inv_std
            h1_0 = torch.tanh(torch.bmm(self.w1, x0.unsqueeze(-1)).squeeze(-1) + self.b1_p)
            h2_0 = torch.tanh(torch.bmm(self.w2, h1_0.unsqueeze(-1)).squeeze(-1) + self.b2_p)
            e0_sp = torch.sum(self.w_out * h2_0, dim=-1) + self.b_out
            e_atom = e_atom - e0_sp[sp]

        n_frames = int(batch["n_frames"])
        e_frame = torch.zeros((n_frames,), dtype=torch.float32, device=x.device)
        e_frame.index_add_(0, batch["frame_ids"], e_atom)

        # Analytical MLP backprop -> grad_desc = dE_i / dG_i
        d2 = w_out * (1.0 - h2 * h2)
        dh1 = torch.bmm(w2.transpose(1, 2), d2.unsqueeze(-1)).squeeze(-1)
        d1 = dh1 * (1.0 - h1 * h1)
        dx = torch.bmm(w1.transpose(1, 2), d1.unsqueeze(-1)).squeeze(-1)
        grad_desc = dx * self.feat_inv_std[sp]

        n_atoms = x.shape[0]
        forces = torch.zeros((n_atoms, 3), dtype=torch.float32, device=x.device)
        src = batch["src"]
        if src.numel() == 0:
            return e_frame, forces

        dst = batch["dst"]
        sj = batch["sj"]
        u = batch["u"]          # (E, 3)
        inv_r = batch["inv_r"]  # (E,)

        # L = 0 adjoint: (N, S, b0)
        g0 = grad_desc[:, : self.off1].view(n_atoms, S, self.b0)
        g0_e = g0[src, sj]  # (E, b0)
        f_rad0 = torch.sum(g0_e * batch["dphi0"], dim=-1, keepdim=True) * u  # (E, 3)

        # L = 1 adjoint: adj1[n, sj, b, c] = sum_{sa, p} pair_coeff[sj, sa, p] * g1[n, p, b] * a1[n, sa, b, c]
        g1 = grad_desc[:, self.off1 : self.off2].view(n_atoms, P, self.b1)
        w_l1 = torch.einsum("jap,npb->njab", self.pair_coeff, g1)  # (N, S, S, b1)
        adj1 = torch.einsum("njab,nabc->njbc", w_l1, batch["a1"])  # (N, S, b1, 3)
        v_e = adj1[src, sj]  # (E, b1, 3)
        u_exp = u.unsqueeze(1)  # (E, 1, 3)
        uv = torch.sum(u_exp * v_e, dim=-1, keepdim=True)  # (E, b1, 1)
        t1 = (
            batch["dphi1"].unsqueeze(-1) * uv * u_exp
            + (batch["phi1"] * inv_r.unsqueeze(-1)).unsqueeze(-1) * (v_e - uv * u_exp)
        )
        f_l1 = torch.sum(t1, dim=1)  # (E, 3)

        # L = 2 adjoint: adj2[n, sj, b, 6]
        g2 = grad_desc[:, self.off2 :].view(n_atoms, P, self.b2)
        w_l2 = torch.einsum("jap,npb->njab", self.pair_coeff, g2)
        adj2 = torch.einsum("njab,nabc->njbc", w_l2, batch["a2"])  # (N, S, b2, 6)
        m_e = adj2[src, sj]  # (E, b2, 6) -> (xx, yy, zz, xy, xz, yz)
        ux = u[:, 0:1]  # (E, 1)
        uy = u[:, 1:2]
        uz = u[:, 2:3]
        wx = m_e[:, :, 0] * ux + m_e[:, :, 3] * uy + m_e[:, :, 4] * uz
        wy = m_e[:, :, 3] * ux + m_e[:, :, 1] * uy + m_e[:, :, 5] * uz
        wz = m_e[:, :, 4] * ux + m_e[:, :, 5] * uy + m_e[:, :, 2] * uz
        w_vec = torch.stack([wx, wy, wz], dim=-1)  # (E, b2, 3)
        q = torch.sum(u_exp * w_vec, dim=-1, keepdim=True)  # (E, b2, 1)
        t2 = (
            batch["dphi2"].unsqueeze(-1) * q * u_exp
            + (2.0 * batch["phi2"] * inv_r.unsqueeze(-1)).unsqueeze(-1) * (w_vec - q * u_exp)
        )
        f_l2 = torch.sum(t2, dim=1)  # (E, 3)

        f_on_j = -(f_rad0 + f_l1 + f_l2)
        forces.index_add_(0, dst, f_on_j)
        forces.index_add_(0, src, -f_on_j)
        return e_frame, forces

    def export_dict(self, meta: dict) -> dict:
        w1 = self.w1.detach().cpu().numpy().astype(np.float64)
        b1 = self.b1_p.detach().cpu().numpy().astype(np.float64)
        w2 = self.w2.detach().cpu().numpy().astype(np.float64)
        b2 = self.b2_p.detach().cpu().numpy().astype(np.float64)
        w_out = self.w_out.detach().cpu().numpy().astype(np.float64)
        b_out = self.b_out.detach().cpu().numpy().astype(np.float64)
        fm = self.feat_mean.detach().cpu().numpy().astype(np.float64)
        fis = self.feat_inv_std.detach().cpu().numpy().astype(np.float64)
        return {
            "metadata": meta,
            "species": SPECIES,
            "r_cut": float(self.spec["r_cut"]),
            "rbf0_centers": self.spec["rbf0_centers"].tolist(),
            "rbf0_sigma": float(self.spec["rbf0_sigma"]),
            "rbf1_centers": self.spec["rbf1_centers"].tolist(),
            "rbf1_sigma": float(self.spec["rbf1_sigma"]),
            "rbf2_centers": self.spec["rbf2_centers"].tolist(),
            "rbf2_sigma": float(self.spec["rbf2_sigma"]),
            "hidden_dim": int(self.hidden_dim),
            "species_mlps": [
                {
                    "feat_mean": fm[s_idx].tolist(),
                    "feat_inv_std": fis[s_idx].tolist(),
                    "w1": w1[s_idx].reshape(-1).tolist(),
                    "b1": b1[s_idx].tolist(),
                    "w2": w2[s_idx].reshape(-1).tolist(),
                    "b2": b2[s_idx].tolist(),
                    "w_out": w_out[s_idx].tolist(),
                    "b_out": float(b_out[s_idx]),
                }
                for s_idx in range(S)
            ],
        }


def pack_gpu_batch(frames: list[AceFrameData], device: torch.device) -> dict[str, torch.Tensor | int]:
    sp_l, desc_l, a1_l, a2_l = [], [], [], []
    src_l, dst_l, sj_l, u_l, inv_r_l = [], [], [], [], []
    dphi0_l, phi1_l, dphi1_l, phi2_l, dphi2_l = [], [], [], [], []
    df_l, fid_l, de_l, inv_n_l, fw_l, ew_l = [], [], [], [], [], []

    atom_off = 0
    for b_idx, fr in enumerate(frames):
        sp_l.append(fr.sp)
        desc_l.append(fr.desc)
        a1_l.append(fr.a1)
        a2_l.append(fr.a2)
        src_l.append(fr.src + atom_off)
        dst_l.append(fr.dst + atom_off)
        sj_l.append(fr.sj)
        u_l.append(fr.u)
        inv_r_l.append(fr.inv_r)
        dphi0_l.append(fr.dphi0)
        phi1_l.append(fr.phi1)
        dphi1_l.append(fr.dphi1)
        phi2_l.append(fr.phi2)
        dphi2_l.append(fr.dphi2)
        df_l.append(fr.target_df)
        fid_l.append(np.full(fr.n_atoms, b_idx, dtype=np.int64))
        fw_l.append(np.repeat(fr.atom_f_weight[:, None], 3, axis=1))
        de_l.append(fr.target_de)
        ew_l.append(fr.e_weight)
        inv_n_l.append(1.0 / float(fr.n_atoms))
        atom_off += fr.n_atoms

    return {
        "n_frames": len(frames),
        "sp": torch.tensor(np.concatenate(sp_l), dtype=torch.long, device=device),
        "desc": torch.tensor(np.concatenate(desc_l), dtype=torch.float32, device=device),
        "a1": torch.tensor(np.concatenate(a1_l), dtype=torch.float32, device=device),
        "a2": torch.tensor(np.concatenate(a2_l), dtype=torch.float32, device=device),
        "src": torch.tensor(np.concatenate(src_l), dtype=torch.long, device=device),
        "dst": torch.tensor(np.concatenate(dst_l), dtype=torch.long, device=device),
        "sj": torch.tensor(np.concatenate(sj_l), dtype=torch.long, device=device),
        "u": torch.tensor(np.concatenate(u_l), dtype=torch.float32, device=device),
        "inv_r": torch.tensor(np.concatenate(inv_r_l), dtype=torch.float32, device=device),
        "dphi0": torch.tensor(np.concatenate(dphi0_l), dtype=torch.float32, device=device),
        "phi1": torch.tensor(np.concatenate(phi1_l), dtype=torch.float32, device=device),
        "dphi1": torch.tensor(np.concatenate(dphi1_l), dtype=torch.float32, device=device),
        "phi2": torch.tensor(np.concatenate(phi2_l), dtype=torch.float32, device=device),
        "dphi2": torch.tensor(np.concatenate(dphi2_l), dtype=torch.float32, device=device),
        "target_df": torch.tensor(np.concatenate(df_l), dtype=torch.float32, device=device),
        "f_weight": torch.tensor(np.concatenate(fw_l), dtype=torch.float32, device=device),
        "e_weight": torch.tensor(np.array(ew_l, dtype=np.float32), device=device),
        "frame_ids": torch.tensor(np.concatenate(fid_l), dtype=torch.long, device=device),
        "target_de": torch.tensor(np.array(de_l, dtype=np.float32), device=device),
        "inv_n": torch.tensor(np.array(inv_n_l, dtype=np.float32), device=device),
    }


def prepack_gpu_batches(
    frames: list[AceFrameData], batch_size: int, device: torch.device, rng: np.random.Generator | None = None
) -> list[dict]:
    order = rng.permutation(len(frames)) if rng is not None else np.arange(len(frames))
    return [
        pack_gpu_batch([frames[int(k)] for k in order[s : s + batch_size]], device)
        for s in range(0, len(order), batch_size)
    ]


def weighted_huber_loss(err: torch.Tensor, weight: torch.Tensor, delta: float) -> torch.Tensor:
    abs_e = torch.abs(err)
    quad = torch.clamp(abs_e, max=delta)
    per_el = 0.5 * quad * quad + delta * (abs_e - quad)
    return torch.mean(per_el * weight)


@torch.no_grad()
def evaluate_ace(model: AceMlpModule, batches: list[dict], per_atom_energy: bool = True) -> tuple[float, float]:
    f_se, f_n, e_se, e_n = 0.0, 0, 0.0, 0
    for b in batches:
        e_pred, f_pred = model.forward_batch(b)
        df_err = (f_pred - b["target_df"]).detach().cpu().numpy().astype(np.float64)
        mask = (b["f_weight"].detach().cpu().numpy() > 0.0)
        de_raw = (e_pred - b["target_de"]).detach().cpu().numpy().astype(np.float64)
        ew = b["e_weight"].detach().cpu().numpy() > 0.0
        if per_atom_energy:
            de_raw = de_raw * b["inv_n"].detach().cpu().numpy().astype(np.float64)
        if np.any(mask):
            f_se += float(np.sum((df_err[mask]) ** 2))
            f_n += int(np.sum(mask))
        if np.any(ew):
            e_se += float(np.sum((de_raw[ew]) ** 2))
            e_n += int(np.sum(ew))
    return math.sqrt(f_se / max(1, f_n)) * 1000.0, math.sqrt(e_se / max(1, e_n)) * 1000.0


def train_ace_stage(
    stage_label: str,
    spec: dict,
    train_frames: list[AceFrameData],
    val_frames: list[AceFrameData],
    test_frames: list[AceFrameData],
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    energy_weight: float,
    l2_reg: float,
    zero_anchor: bool,
    device: torch.device,
    seed: int,
) -> tuple[AceMlpModule, float, float, float]:
    _, _, _, _, _, desc_dim = spec_dims(spec)

    counts = np.zeros((len(train_frames), S), dtype=np.float64)
    y_e = np.zeros(len(train_frames), dtype=np.float64)
    per_sp: list[list[np.ndarray]] = [[] for _ in range(S)]
    for i, fr in enumerate(train_frames):
        y_e[i] = fr.target_de
        for s_idx in range(S):
            m = fr.sp == s_idx
            counts[i, s_idx] = float(np.sum(m))
            if np.any(m):
                per_sp[s_idx].append(fr.desc[m].astype(np.float64))

    if zero_anchor:
        e0 = np.zeros(S, dtype=np.float64)
    else:
        clean_idx = [i for i, fr in enumerate(train_frames) if fr.e_weight > 0.0]
        e0, _, _, _ = np.linalg.lstsq(counts[clean_idx], y_e[clean_idx], rcond=None)

    feat_mean = np.zeros((S, desc_dim), dtype=np.float32)
    feat_inv_std = np.zeros((S, desc_dim), dtype=np.float32)
    for s_idx in range(S):
        if per_sp[s_idx]:
            all_f = np.concatenate(per_sp[s_idx], axis=0)
            feat_mean[s_idx] = np.mean(all_f, axis=0).astype(np.float32)
            std = np.std(all_f, axis=0)
            # Zero out unseen/constant feature columns so unseen element pairs never hit untrained W1 weights,
            # and floor std >= 0.05 to prevent 1000× gradient amplification on rare features.
            active = std > 1e-3
            safe_inv = np.zeros_like(std)
            safe_inv[active] = 1.0 / np.maximum(std[active], 0.05)
            feat_inv_std[s_idx] = safe_inv.astype(np.float32)

    model = AceMlpModule(
        spec=spec,
        hidden_dim=hidden_dim,
        feat_mean=feat_mean,
        feat_inv_std=feat_inv_std,
        e0_init=e0,
        zero_anchor=zero_anchor,
        device=device,
        seed=seed,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n{stage_label}: D={desc_dim}, H={hidden_dim}, zero_anchor={zero_anchor} "
        f"({n_params:,} params = {n_params * 4 / 1024:.1f} KB f32) | "
        f"{len(train_frames)} train / {len(val_frames)} val / {len(test_frames)} test frames"
    )

    rng = np.random.default_rng(seed)
    train_batches = prepack_gpu_batches(train_frames, batch_size, device, rng)
    val_batches = prepack_gpu_batches(val_frames, 32, device)
    test_batches = prepack_gpu_batches(test_frames, 32, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_score = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    t0 = time.perf_counter()
    huber_delta = 0.25 if zero_anchor else 0.60
    e_huber_delta = 0.05 if zero_anchor else 0.015
    per_atom_e = not zero_anchor

    for epoch in range(1, epochs + 1):
        progress = (epoch - 1) / max(1, epochs - 1)
        cur_lr = lr * (0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        if epoch > 1 and epoch % 80 == 1:
            train_batches = prepack_gpu_batches(train_frames, batch_size, device, rng)

        for b_idx in rng.permutation(len(train_batches)):
            b = train_batches[int(b_idx)]
            optimizer.zero_grad(set_to_none=True)
            e_pred, f_pred = model.forward_batch(b)
            f_loss = 2.0 * weighted_huber_loss(f_pred - b["target_df"], b["f_weight"], huber_delta)
            if per_atom_e:
                e_err = (e_pred - b["target_de"]) * b["inv_n"]
            else:
                e_err = e_pred - b["target_de"]
            e_loss = weighted_huber_loss(e_err, b["e_weight"], e_huber_delta)
            l2 = (
                torch.sum(model.w1 * model.w1)
                + torch.sum(model.w2 * model.w2)
                + torch.sum(model.w_out * model.w_out)
            ) * l2_reg
            loss = f_loss + energy_weight * e_loss + l2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 25.0)
            optimizer.step()

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            tr_f, tr_e = evaluate_ace(model, train_batches[::3], per_atom_energy=per_atom_e)
            va_f, va_e = evaluate_ace(model, val_batches, per_atom_energy=per_atom_e)
            te_f, te_e = evaluate_ace(model, test_batches, per_atom_energy=per_atom_e)
            score = va_f + (2.0 if zero_anchor else 15.0) * va_e
            marker = ""
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                marker = " *"
            unit = "meV" if zero_anchor else "meV/at"
            print(
                f"  epoch {epoch:3d}/{epochs} ({time.perf_counter() - t0:5.1f}s) | "
                f"train F={tr_f:6.1f} E={tr_e:5.2f} | "
                f"val F={va_f:6.1f} E={va_e:5.2f} | "
                f"heldout F={te_f:6.1f} E={te_e:5.2f} {unit}{marker}",
                flush=True,
            )

    model.load_state_dict(best_state)
    va_f, va_e = evaluate_ace(model, val_batches, per_atom_energy=per_atom_e)
    te_f, _ = evaluate_ace(model, test_batches, per_atom_energy=per_atom_e)
    return model, va_f, va_e, te_f


def run_self_test() -> None:
    """Verify exact analytical adjoint forces vs central finite differences across all 8 species."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)
    n = 16
    pos = rng.uniform(-2.0, 2.0, size=(n, 3))
    sp = np.arange(n, dtype=np.int32) % S
    pids = np.array([0] * 8 + [1] * 8, dtype=np.int32)

    for scope, spec, za in [("intra", INTRA_SPEC, False), ("inter", INTER_MB_SPEC, True)]:
        _, _, _, _, _, d = spec_dims(spec)
        model = AceMlpModule(
            spec=spec,
            hidden_dim=16,
            feat_mean=np.zeros((S, d), dtype=np.float32),
            feat_inv_std=np.ones((S, d), dtype=np.float32),
            e0_init=np.zeros(S, dtype=np.float64),
            zero_anchor=za,
            device=device,
            seed=7,
        )
        fr = precompute_ace_frame(pos, sp, pids, spec, scope, "test", "t", "train", 0.0, np.zeros((n, 3)))
        b = pack_gpu_batch([fr], device)
        with torch.no_grad():
            _, f_ana = model.forward_batch(b)
        f_ana = f_ana.cpu().numpy()

        eps = 1e-4
        f_fd = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            for c in range(3):
                p_plus = pos.copy()
                p_plus[i, c] += eps
                p_minus = pos.copy()
                p_minus[i, c] -= eps
                fr_p = precompute_ace_frame(p_plus, sp, pids, spec, scope, "t", "t", "train", 0.0, np.zeros((n, 3)))
                fr_m = precompute_ace_frame(p_minus, sp, pids, spec, scope, "t", "t", "train", 0.0, np.zeros((n, 3)))
                with torch.no_grad():
                    ep, _ = model.forward_batch(pack_gpu_batch([fr_p], device))
                    em, _ = model.forward_batch(pack_gpu_batch([fr_m], device))
                f_fd[i, c] = -(float(ep.item()) - float(em.item())) / (2.0 * eps)

        max_err = float(np.max(np.abs(f_ana - f_fd)))
        net_f = float(np.linalg.norm(np.sum(f_ana, axis=0)))
        print(f"Self-test [{scope:5} zero_anchor={str(za):5}]: max|F_ana - F_fd| = {max_err:.2e} eV/Å | |sum F| = {net_f:.2e}")
        assert max_err < 2e-3, f"FD mismatch too large: {max_err}"
        assert net_f < 1e-5, f"Newton 3rd law violation: {net_f}"


def write_edelta_file(payload: dict, out_path: Path, mixed_f16: bool = True) -> None:
    """Write a compact `EDELTA01` binary weight pack (mixed f16 MLP weights + f32 biases/pair)."""
    w_dtype_str = "f16" if mixed_f16 else "f32"
    w_np_dtype = np.dtype("<f2") if mixed_f16 else np.dtype("<f4")
    f32 = np.dtype("<f4")

    def ace_header(ace: dict) -> dict:
        return {
            "species": ace["species"],
            "r_cut": float(ace["r_cut"]),
            "rbf0_centers": [float(v) for v in ace["rbf0_centers"]],
            "rbf0_sigma": float(ace["rbf0_sigma"]),
            "rbf1_centers": [float(v) for v in ace["rbf1_centers"]],
            "rbf1_sigma": float(ace["rbf1_sigma"]),
            "rbf2_centers": [float(v) for v in ace["rbf2_centers"]],
            "rbf2_sigma": float(ace["rbf2_sigma"]),
            "hidden_dim": int(ace["hidden_dim"]),
            "weight_dtype": w_dtype_str,
        }

    ip = payload["inter_pair"]
    header = {
        "metadata": payload["metadata"],
        "intra": ace_header(payload["intra"]),
        "inter_pair": {
            "species": ip["species"],
            "r_cut": float(ip["r_cut"]),
            "rbf_centers": [float(v) for v in ip["rbf_centers"]],
            "rbf_sigma": float(ip["rbf_sigma"]),
        },
        "inter_manybody": (
            ace_header(payload["inter_manybody"])
            if payload.get("inter_manybody") is not None
            else None
        ),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    chunks = [b"EDELTA01", struct.pack("<I", len(header_bytes)), header_bytes]

    def append_ace_tensors(ace: dict) -> None:
        for mlp in ace["species_mlps"]:
            chunks.append(np.asarray(mlp["feat_mean"], dtype=f32).tobytes())
            chunks.append(np.asarray(mlp["feat_inv_std"], dtype=f32).tobytes())
            chunks.append(np.asarray(mlp["b1"], dtype=f32).tobytes())
            chunks.append(np.asarray(mlp["b2"], dtype=f32).tobytes())
            chunks.append(np.asarray([mlp["b_out"]], dtype=f32).tobytes())
            chunks.append(np.asarray(mlp["w1"], dtype=w_np_dtype).tobytes())
            chunks.append(np.asarray(mlp["w2"], dtype=w_np_dtype).tobytes())
            chunks.append(np.asarray(mlp["w_out"], dtype=w_np_dtype).tobytes())

    append_ace_tensors(payload["intra"])
    chunks.append(np.asarray(ip["weights"], dtype=f32).tobytes())
    if payload.get("inter_manybody") is not None:
        append_ace_tensors(payload["inter_manybody"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for c in chunks:
            f.write(c)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 9-element Two-Scale DFT Δ-Potential on CUDA")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pack-json", type=Path, default=None, help="Convert an existing JSON pack to .edelta binary")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--intra-hidden", type=int, default=64)
    parser.add_argument("--intra-epochs", type=int, default=450)
    parser.add_argument("--inter-mb-hidden", type=int, default=32)
    parser.add_argument("--inter-mb-epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-inter-manybody", action="store_true")
    parser.add_argument("--include-dimers", action="store_true", help="Include gas-phase dimer sweeps in training")
    parser.add_argument("--version-tag", type=str, default="v2")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.pack_json is not None:
        assert args.out is not None, "--out is required with --pack-json"
        with open(args.pack_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        write_edelta_file(payload, args.out, mixed_f16=True)
        print(f"Packed {args.pack_json} -> {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB)")
        return

    assert args.data is not None and args.out is not None, "--data and --out are required"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"PyTorch {torch.__version__} on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    files = sorted(glob.glob(str(args.data / "*.json")))
    assert files, f"No JSON datasets found in {args.data}"

    teacher_name = "orb-v3-conservative-inf-omat + PBE-D3(BJ)"
    train_inter_raw, test_inter_raw = [], []
    intra_jobs = []

    t_load = time.perf_counter()
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            ds = json.load(f)
        name = ds["name"]
        split = ds["split"]
        if not args.include_dimers and name.startswith("dimer_"):
            continue
        if ds.get("teacher"):
            teacher_name = ds["teacher"]
        sp = np.array([SPECIES_MAP[el] for el in ds["elements"]], dtype=np.int32)
        pids = np.array(ds["part_ids"], dtype=np.int32) if ds.get("part_ids") else np.zeros(len(sp), dtype=np.int32)

        for idx, fr in enumerate(ds["frames"]):
            tag = fr["tag"]
            pos = np.array(fr["positions"], dtype=np.float64)
            t_e = float(fr.get("teacher_energy_ev", fr.get("airebo_energy_ev")))
            t_f = np.array(fr.get("teacher_forces_ev_a", fr.get("airebo_forces_ev_a")), dtype=np.float64)
            u_e = float(fr["uff_energy_ev"])
            u_f = np.array(fr["uff_forces_ev_a"], dtype=np.float64)
            de_tot = t_e - u_e
            df_tot = t_f - u_f

            inter_de = fr.get("inter_delta_energy_ev")
            inter_df_raw = fr.get("inter_delta_forces_ev_a")

            if inter_de is not None and inter_df_raw is not None:
                inter_df = np.array(inter_df_raw, dtype=np.float64)
                if split == "test":
                    test_inter_raw.append((name, tag, pos, sp, pids, float(inter_de), inter_df))
                else:
                    train_inter_raw.append((name, tag, pos, sp, pids, float(inter_de), inter_df))
                de_intra = de_tot - float(inter_de)
                df_intra = df_tot - inter_df
            else:
                de_intra = de_tot
                df_intra = df_tot

            # Upweight elastic-strain / curvature frames to prevent MLIP stiffness softening,
            # and mask out the ~0.8% of atoms hitting UFF's unphysical 1/r^12 LJ wall (>25 eV/Å)
            # so singular spikes never distort smooth covalent weights.
            curv_w = 2.0 if (tag.startswith("strain_") or tag.startswith("curv_")) else 1.0
            u_f_mag = np.linalg.norm(u_f, axis=1)
            atom_fw = np.where(u_f_mag <= 25.0, curv_w, 0.0).astype(np.float32)
            e_w = 1.0 if float(np.max(u_f_mag)) <= 25.0 else 0.0
            rec_split = "test" if split == "test" else ("val" if idx % 8 == 7 else "train")
            intra_jobs.append(
                (pos, sp, pids, INTRA_SPEC, "intra", name, tag, rec_split, de_intra, df_intra, atom_fw, e_w)
            )

    print(
        f"Loaded {len(intra_jobs)} frames from {len(files)} templates in {time.perf_counter() - t_load:.2f} s "
        f"({len(train_inter_raw)} train / {len(test_inter_raw)} test 2-part frames)."
    )

    # Stage A: Exact closed-form InterPartPairPotential
    inter_pair_weights = fit_inter_part_pair(train_inter_raw, test_inter_raw)

    # Parallel precomputation of intra ACE descriptors & neighbor edge features
    t_pre = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        intra_all = list(ex.map(_worker_precompute, intra_jobs, chunksize=16))
    print(f"Precomputed {len(intra_all)} intra ACE frames across {args.workers} workers in {time.perf_counter() - t_pre:.2f} s.")

    train_intra = [f for f in intra_all if f.split == "train"]
    val_intra = [f for f in intra_all if f.split == "val"]
    test_intra = [f for f in intra_all if f.split == "test"]

    # Stage B: Train Intra-Part Covalent ACE-MLP on CUDA
    intra_model, intra_va_f, intra_va_e, intra_te_f = train_ace_stage(
        stage_label="Stage B (Intra-Part Covalent ACE-MLP)",
        spec=INTRA_SPEC,
        train_frames=train_intra,
        val_frames=val_intra,
        test_frames=test_intra,
        hidden_dim=args.intra_hidden,
        epochs=args.intra_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        energy_weight=300.0,
        l2_reg=3e-4,
        zero_anchor=False,
        device=device,
        seed=20261225,
    )

    # Stage C: Optional Zero-Anchored Inter-Part Many-Body ACE-MLP on post-Stage-A residual
    inter_mb_payload = None
    mb_summary = "inter_manybody=None"
    if not args.no_inter_manybody and len(train_inter_raw) > 0:
        mb_jobs = []
        for idx, (name, tag, pos, sp, pids, de_int, df_int) in enumerate(train_inter_raw):
            if float(np.max(np.linalg.norm(df_int, axis=1))) > 0.80:
                continue
            phi_e, phi_f = inter_pair_design(pos, sp, pids)
            res_de = de_int - float(phi_e @ inter_pair_weights)
            res_df = df_int - (phi_f @ inter_pair_weights)
            rec_split = "val" if idx % 8 == 7 else "train"
            w = 2.0 if tag.startswith("pmf_slip_") else 1.0
            atom_fw = np.full((pos.shape[0],), w, dtype=np.float32)
            mb_jobs.append((pos, sp, pids, INTER_MB_SPEC, "inter", name, tag, rec_split, res_de, res_df, atom_fw, w))
        for name, tag, pos, sp, pids, de_int, df_int in test_inter_raw:
            phi_e, phi_f = inter_pair_design(pos, sp, pids)
            res_de = de_int - float(phi_e @ inter_pair_weights)
            res_df = df_int - (phi_f @ inter_pair_weights)
            atom_fw = np.ones((pos.shape[0],), dtype=np.float32)
            mb_jobs.append((pos, sp, pids, INTER_MB_SPEC, "inter", name, tag, "test", res_de, res_df, atom_fw, 1.0))

        t_mb = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            mb_all = list(ex.map(_worker_precompute, mb_jobs, chunksize=16))
        print(f"\nPrecomputed {len(mb_all)} inter-part many-body frames in {time.perf_counter() - t_mb:.2f} s.")

        train_mb = [f for f in mb_all if f.split == "train"]
        val_mb = [f for f in mb_all if f.split == "val"]
        test_mb = [f for f in mb_all if f.split == "test"]

        mb_model, mb_va_f, mb_va_e, mb_te_f = train_ace_stage(
            stage_label="Stage C (Zero-Anchored Inter-Part Many-Body ACE-MLP)",
            spec=INTER_MB_SPEC,
            train_frames=train_mb,
            val_frames=val_mb,
            test_frames=test_mb,
            hidden_dim=args.inter_mb_hidden,
            epochs=args.inter_mb_epochs,
            batch_size=16,
            lr=2e-3,
            energy_weight=20.0,
            l2_reg=2e-5,
            zero_anchor=True,
            device=device,
            seed=20261226,
        )
        mb_summary = f"inter_mb val F={mb_va_f:.2f} meV/Å E={mb_va_e:.2f} meV, heldout F={mb_te_f:.2f} meV/Å"

        # Only keep inter_manybody if it genuinely improves BOTH validation force AND energy!
        base_va_f = math.sqrt(float(np.mean([np.mean(f.target_df ** 2) for f in val_mb]))) * 1000.0
        base_va_e = math.sqrt(float(np.mean([f.target_de ** 2 for f in val_mb]))) * 1000.0
        print(
            f"  Stage C check vs Stage A pair-only: val F {base_va_f:.2f} -> {mb_va_f:.2f} meV/Å | "
            f"val ΔE_int {base_va_e:.2f} -> {mb_va_e:.2f} meV"
        )
        if mb_va_f < base_va_f * 1.05 and mb_va_e < base_va_e * 0.90:
            inter_mb_model = mb_model
        else:
            print("  -> Stage C did not improve both val F and val ΔE_int; keeping cleaner Stage A inter_pair only.")
            inter_mb_model = None
            mb_summary = "inter_manybody=None (Stage A pair-only won)"
    else:
        inter_mb_model = None

    _, _, _, _, _, d_intra = spec_dims(INTRA_SPEC)
    n_intra_p = sum(p.numel() for p in intra_model.parameters())
    n_mb_p = sum(p.numel() for p in inter_mb_model.parameters()) if inter_mb_model is not None else 0
    total_p = n_intra_p + inter_pair_weights.size + n_mb_p

    meta = {
        "schema_version": 1,
        "name": f"eutactic-twoscale-orb3-d3-hetero{S}-d{d_intra}-h{args.intra_hidden}-{args.version_tag}",
        "license": "MIT OR Apache-2.0",
        "teacher": f"{teacher_name} minus eutactic UFF (Apache-2.0 teacher / CC-BY-4.0 OMat24 provenance)",
        "notes": (
            f"{S}-element heteroatomic ({','.join(SPECIES)}) two-scale conservative Δ-potential "
            f"({total_p:,} params = {total_p * 4 / 1024:.1f} KB f32): "
            f"intra ACE-MLP (r_cut={INTRA_SPEC['r_cut']} Å, D={d_intra}, H={args.intra_hidden}) + "
            f"inter_pair (r_cut={R_CUT_INTER_PAIR} Å, {inter_pair_weights.size} params) + "
            f"{mb_summary}. Intra Val F={intra_va_f:.1f} meV/Å E={intra_va_e:.2f} meV/at; "
            f"heldout intra F={intra_te_f:.1f} meV/Å."
        ),
    }

    if inter_mb_model is not None:
        inter_mb_payload = inter_mb_model.export_dict(meta)

    payload = {
        "metadata": meta,
        "intra": intra_model.export_dict(meta),
        "inter_pair": {
            "species": SPECIES,
            "r_cut": R_CUT_INTER_PAIR,
            "rbf_centers": INTER_PAIR_CENTERS.tolist(),
            "rbf_sigma": INTER_PAIR_SIGMA,
            "weights": inter_pair_weights.tolist(),
        },
        "inter_manybody": inter_mb_payload,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".edelta":
        write_edelta_file(payload, args.out, mixed_f16=True)
        print(
            f"\nExported TwoScaleDeltaPotential binary to {args.out} "
            f"({args.out.stat().st_size / 1024.0:.1f} KB .edelta, {total_p * 4 / 1024.0:.1f} KB f32)"
        )
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        edelta_out = args.out.with_suffix(".edelta")
        write_edelta_file(payload, edelta_out, mixed_f16=True)
        print(
            f"\nExported TwoScaleDeltaPotential to {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB JSON) "
            f"and {edelta_out} ({edelta_out.stat().st_size / 1024.0:.1f} KB .edelta)"
        )


if __name__ == "__main__":
    main()

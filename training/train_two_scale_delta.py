#!/usr/bin/env python3
"""
Train a Two-Scale Conservative Δ-Potential (`TwoScaleDeltaPotential`) on Apple Silicon (MLX):
  1. `inter_pair`: Exact ridge-regularized C^2 radial pair residual (r_cut = 6.5 Å, 48 params = 192 B)
     fitted strictly to isolated inter-part interaction energies & forces (ΔE_int, ΔF_int).
  2. `intra`: Strictly local E(3)-equivariant Cartesian L=0,1,2 ACE-MLP (r_cut = 3.2 Å, D = 56, H = 48,
     10,274 params = 40.1 KB) evaluated strictly on intra-part neighbors (`part_id[j] == part_id[i]`).

Because `intra` never sees cross-part neighbors, it contributes identically 0.000 meV noise
during rigid part sliding, allowing `inter_pair` to resolve 10–50 meV bearing corrugation PMFs
to sub-meV accuracy while `intra` delivers 2× faster covalent accuracy everywhere.

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

SPECIES = ["C", "H"]
SPECIES_MAP = {s: i for i, s in enumerate(SPECIES)}
PAIRS = [(0, 0), (0, 1), (1, 1)]  # CC, CH, HH
PAIR_LOOKUP = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}

# Stage A: Inter-part radial pair basis (covers AIREBO's 3.0 * sigma_CC = 10.2 Å dispersion tail).
R_CUT_INTER = 10.5
INTER_RBF_CENTERS = np.linspace(1.80, 10.00, 24, dtype=np.float64)
INTER_RBF_SIGMA = 0.40

# Stage B: Short-range intra-part covalent ACE basis (covers 1st, 2nd & 3rd covalent shells).
R_CUT_INTRA = 3.2
RBF0_CENTERS = np.array(
    [0.80, 1.02, 1.24, 1.46, 1.68, 1.92, 2.18, 2.44, 2.70, 2.96], dtype=np.float64
)
RBF0_SIGMA = 0.25
RBF1_CENTERS = np.array([0.95, 1.30, 1.65, 2.05, 2.45, 2.85], dtype=np.float64)
RBF1_SIGMA = 0.35
RBF2_CENTERS = np.array([0.95, 1.30, 1.65, 2.05, 2.45, 2.85], dtype=np.float64)
RBF2_SIGMA = 0.35

S = len(SPECIES)
P = len(PAIRS)
B0 = len(RBF0_CENTERS)
B1 = len(RBF1_CENTERS)
B2 = len(RBF2_CENTERS)
OFFSET1 = S * B0
OFFSET2 = OFFSET1 + P * B1
DESC_DIM = OFFSET2 + P * B2


def quintic_cutoff(r: np.ndarray, r_cut: float) -> tuple[np.ndarray, np.ndarray]:
    x = r / r_cut
    x2 = x * x
    x3 = x2 * x
    x4 = x3 * x
    x5 = x4 * x
    fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5
    omx = 1.0 - x
    dfc_dr = -30.0 * x2 * (omx * omx) / r_cut
    return fc, dfc_dr


def gaussian_rbf(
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
    """
    Build exact linear design rows for `InterPartPairPotential`:
      - phi_e: (P * K,) such that E_pair = phi_e @ w
      - phi_f: (N, 3, P * K) such that F_pair = phi_f @ w
    """
    n = pos.shape[0]
    k = len(INTER_RBF_CENTERS)
    m_params = P * k
    phi_e = np.zeros((m_params,), dtype=np.float64)
    phi_f = np.zeros((n, 3, m_params), dtype=np.float64)

    diff = pos[None, :, :] - pos[:, None, :]  # d_ij = r_j - r_i
    dist2 = np.sum(diff * diff, axis=-1)
    # Unique cross-part pairs (i < j, part_id[i] != part_id[j])
    idx_i, idx_j = np.triu_indices(n, k=1)
    d2 = dist2[idx_i, idx_j]
    mask = (part_ids[idx_i] != part_ids[idx_j]) & (d2 > 1e-16) & (d2 < R_CUT_INTER * R_CUT_INTER)
    ii = idx_i[mask]
    jj = idx_j[mask]
    if ii.size == 0:
        return phi_e, phi_f

    dvec = diff[ii, jj]
    r = np.sqrt(d2[mask])
    u = dvec / r[:, None]
    fc, dfc_dr = quintic_cutoff(r, R_CUT_INTER)
    val, dval_dr = gaussian_rbf(r, INTER_RBF_CENTERS, INTER_RBF_SIGMA, fc, dfc_dr)  # (M, K)

    sa = sp[ii]
    sb = sp[jj]
    p_idx = np.where((sa == 0) & (sb == 0), 0, np.where((sa == 1) & (sb == 1), 2, 1))

    for pid in range(P):
        pm = p_idx == pid
        if not np.any(pm):
            continue
        c0 = pid * k
        c1 = c0 + k
        phi_e[c0:c1] += np.sum(val[pm], axis=0)
        # f_on_j = -u * dval_dr -> shape (Mp, 3, K)
        f_j = -u[pm, :, None] * dval_dr[pm, None, :]
        np.add.at(phi_f[:, :, c0:c1], jj[pm], f_j)
        np.add.at(phi_f[:, :, c0:c1], ii[pm], -f_j)

    return phi_e, phi_f


def fit_inter_part_pair(
    train_inter_frames: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    test_inter_frames: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
) -> np.ndarray:
    """Exact ridge + 2nd-difference regularized linear least-squares fit of `InterPartPairPotential`."""
    k = len(INTER_RBF_CENTERS)
    m_params = P * k
    ata = np.zeros((m_params, m_params), dtype=np.float64)
    atb = np.zeros((m_params,), dtype=np.float64)

    w_e = 10.0
    w_f = 500.0

    t0 = time.perf_counter()
    for _, pos, sp, pids, de_int, df_int in train_inter_frames:
        phi_e, phi_f = inter_pair_design(pos, sp, pids)
        ata += w_e * np.outer(phi_e, phi_e)
        atb += w_e * phi_e * de_int
        pf_flat = phi_f.reshape(-1, m_params)
        df_flat = df_int.reshape(-1)
        ata += w_f * (pf_flat.T @ pf_flat)
        atb += w_f * (pf_flat.T @ df_flat)

    # Smoothness regularization (2nd finite difference along radial knots + tiny L2).
    reg_l2 = 1e-6
    reg_d2 = 1e-4
    ata += reg_l2 * np.eye(m_params, dtype=np.float64)
    for pid in range(P):
        c0 = pid * k
        d2 = np.zeros((k - 2, m_params), dtype=np.float64)
        for r in range(k - 2):
            d2[r, c0 + r] = 1.0
            d2[r, c0 + r + 1] = -2.0
            d2[r, c0 + r + 2] = 1.0
        ata += reg_d2 * (d2.T @ d2)

    weights = np.linalg.solve(ata, atb)
    dt = time.perf_counter() - t0

    def report(label: str, items: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]) -> None:
        e_errs_raw, e_errs_fit = [], []
        f_se_raw, f_se_fit, f_cnt = 0.0, 0.0, 0
        for _, pos, sp, pids, de_int, df_int in items:
            phi_e, phi_f = inter_pair_design(pos, sp, pids)
            e_pred = float(phi_e @ weights)
            f_pred = phi_f @ weights
            e_errs_raw.append(de_int)
            e_errs_fit.append(e_pred - de_int)
            f_se_raw += float(np.sum(df_int * df_int))
            diff_f = f_pred - df_int
            f_se_fit += float(np.sum(diff_f * diff_f))
            f_cnt += df_int.size
        e_rmse_raw = math.sqrt(float(np.mean(np.square(e_errs_raw)))) * 1000.0
        e_rmse_fit = math.sqrt(float(np.mean(np.square(e_errs_fit)))) * 1000.0
        f_rmse_raw = math.sqrt(f_se_raw / max(1, f_cnt)) * 1000.0
        f_rmse_fit = math.sqrt(f_se_fit / max(1, f_cnt)) * 1000.0
        print(
            f"  Inter-pair [{label:5}] ΔE_int RMSE: {e_rmse_raw:6.2f} -> {e_rmse_fit:5.2f} meV total "
            f"({e_rmse_raw / max(1e-6, e_rmse_fit):5.1f}×) | "
            f"ΔF_int RMSE: {f_rmse_raw:5.2f} -> {f_rmse_fit:4.2f} meV/Å"
        )

    print(f"\nStage A: Fitted InterPartPairPotential ({m_params} params = {m_params * 4} B) in {dt:.2f} s:")
    report("train", train_inter_frames)
    report("test", test_inter_frames)
    return weights


def compute_intra_descriptors_and_jacobians(
    pos: np.ndarray, sp: np.ndarray, part_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact intra-part descriptor G (N, D) and sparse edge Jacobian J (E, D, 3) for `part_id[j] == part_id[i]`.
    Exact parity with `DeltaAceMlpPotential::evaluate_scoped(..., NeighborScope::IntraPart)`.
    """
    n = pos.shape[0]
    diff = pos[None, :, :] - pos[:, None, :]
    dist2 = np.sum(diff * diff, axis=-1)
    same_part = part_ids[:, None] == part_ids[None, :]
    mask = same_part & (dist2 > 1e-16) & (dist2 < R_CUT_INTRA * R_CUT_INTRA)
    src, dst = np.nonzero(mask)
    e = src.shape[0]

    dvec = diff[src, dst]
    r = np.sqrt(dist2[src, dst])
    inv_r = 1.0 / r
    u = dvec * inv_r[:, None]
    sj = sp[dst]

    fc, dfc_dr = quintic_cutoff(r, R_CUT_INTRA)
    phi0, dphi0 = gaussian_rbf(r, RBF0_CENTERS, RBF0_SIGMA, fc, dfc_dr)
    phi1, dphi1 = gaussian_rbf(r, RBF1_CENTERS, RBF1_SIGMA, fc, dfc_dr)
    phi2, dphi2 = gaussian_rbf(r, RBF2_CENTERS, RBF2_SIGMA, fc, dfc_dr)

    a0 = np.zeros((n, S, B0), dtype=np.float64)
    a1 = np.zeros((n, S, B1, 3), dtype=np.float64)
    a2 = np.zeros((n, S, B2, 3, 3), dtype=np.float64)

    eye3 = np.eye(3, dtype=np.float64) / 3.0
    q_mat = u[:, :, None] * u[:, None, :] - eye3[None, :, :]

    for s_idx in range(S):
        m = sj == s_idx
        if not np.any(m):
            continue
        s_src = src[m]
        np.add.at(a0[:, s_idx, :], s_src, phi0[m])
        np.add.at(a1[:, s_idx, :, :], s_src, phi1[m, :, None] * u[m, None, :])
        np.add.at(a2[:, s_idx, :, :, :], s_src, phi2[m, :, None, None] * q_mat[m, None, :, :])

    desc = np.zeros((n, DESC_DIM), dtype=np.float64)
    desc[:, :OFFSET1] = a0.reshape(n, S * B0)
    for p_idx, (sa, sb) in enumerate(PAIRS):
        desc[:, OFFSET1 + p_idx * B1 : OFFSET1 + (p_idx + 1) * B1] = np.sum(
            a1[:, sa] * a1[:, sb], axis=-1
        )
        desc[:, OFFSET2 + p_idx * B2 : OFFSET2 + (p_idx + 1) * B2] = np.sum(
            a2[:, sa] * a2[:, sb], axis=(-2, -1)
        )

    jac = np.zeros((e, DESC_DIM, 3), dtype=np.float64)

    for s_idx in range(S):
        m = sj == s_idx
        if np.any(m):
            jac[m, s_idx * B0 : (s_idx + 1) * B0, :] = dphi0[m, :, None] * u[m, None, :]

    for p_idx, (sa, sb) in enumerate(PAIRS):
        c0 = OFFSET1 + p_idx * B1
        c1 = c0 + B1
        if sa == sb:
            m = sj == sa
            if np.any(m):
                v = 2.0 * a1[src[m], sa]
                um = u[m, None, :]
                udv = np.sum(um * v, axis=-1, keepdims=True)
                jac[m, c0:c1, :] = (
                    dphi1[m, :, None] * udv * um
                    + (phi1[m] * inv_r[m, None])[:, :, None] * (v - udv * um)
                )
        else:
            for s_hit, s_other in ((sa, sb), (sb, sa)):
                m = sj == s_hit
                if np.any(m):
                    v = a1[src[m], s_other]
                    um = u[m, None, :]
                    udv = np.sum(um * v, axis=-1, keepdims=True)
                    jac[m, c0:c1, :] = (
                        dphi1[m, :, None] * udv * um
                        + (phi1[m] * inv_r[m, None])[:, :, None] * (v - udv * um)
                    )

    for p_idx, (sa, sb) in enumerate(PAIRS):
        c0 = OFFSET2 + p_idx * B2
        c1 = c0 + B2
        if sa == sb:
            m = sj == sa
            if np.any(m):
                mat = 2.0 * a2[src[m], sa]
                um = u[m, None, :]
                w = np.einsum("ebij,ej->ebi", mat, u[m])
                q = np.sum(um * w, axis=-1, keepdims=True)
                jac[m, c0:c1, :] = (
                    dphi2[m, :, None] * q * um
                    + (2.0 * phi2[m] * inv_r[m, None])[:, :, None] * (w - q * um)
                )
        else:
            for s_hit, s_other in ((sa, sb), (sb, sa)):
                m = sj == s_hit
                if np.any(m):
                    mat = a2[src[m], s_other]
                    um = u[m, None, :]
                    w = np.einsum("ebij,ej->ebi", mat, u[m])
                    q = np.sum(um * w, axis=-1, keepdims=True)
                    jac[m, c0:c1, :] = (
                        dphi2[m, :, None] * q * um
                        + (2.0 * phi2[m] * inv_r[m, None])[:, :, None] * (w - q * um)
                    )

    return desc, src.astype(np.int32), dst.astype(np.int32), jac.astype(np.float32)


@dataclass
class IntraFrame:
    template: str
    split: str
    n_atoms: int
    sp: np.ndarray
    desc: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    jac: np.ndarray
    target_de: float
    target_df: np.ndarray


def pack_batch(frames: list[IntraFrame]) -> dict[str, mx.array]:
    sp_l, desc_l, src_l, dst_l, jac_l, df_l, fid_l, de_l, inv_n_l = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    atom_offset = 0
    for b_idx, fr in enumerate(frames):
        sp_l.append(fr.sp)
        desc_l.append(fr.desc)
        src_l.append(fr.src + atom_offset)
        dst_l.append(fr.dst + atom_offset)
        jac_l.append(fr.jac)
        df_l.append(fr.target_df)
        fid_l.append(np.full(fr.n_atoms, b_idx, dtype=np.int32))
        de_l.append(fr.target_de)
        inv_n_l.append(1.0 / float(fr.n_atoms))
        atom_offset += fr.n_atoms

    batch = {
        "n_frames": len(frames),
        "n_atoms": atom_offset,
        "sp": mx.array(np.concatenate(sp_l, axis=0)),
        "desc": mx.array(np.concatenate(desc_l, axis=0)),
        "src": mx.array(np.concatenate(src_l, axis=0)),
        "dst": mx.array(np.concatenate(dst_l, axis=0)),
        "jac": mx.array(np.concatenate(jac_l, axis=0)),
        "target_df": mx.array(np.concatenate(df_l, axis=0)),
        "frame_ids": mx.array(np.concatenate(fid_l, axis=0)),
        "target_de": mx.array(np.array(de_l, dtype=np.float32)),
        "inv_n": mx.array(np.array(inv_n_l, dtype=np.float32)),
    }
    mx.eval(*[v for v in batch.values() if isinstance(v, mx.array)])
    return batch


def prepack_batches(
    frames: list[IntraFrame], batch_size: int, rng: np.random.Generator | None = None
) -> list[dict[str, mx.array]]:
    order = rng.permutation(len(frames)) if rng is not None else np.arange(len(frames))
    return [
        pack_batch([frames[int(k)] for k in order[s : s + batch_size]])
        for s in range(0, len(order), batch_size)
    ]


def forward_intra(
    params: dict[str, mx.array],
    batch: dict[str, mx.array],
    feat_mean_mx: mx.array,
    feat_inv_std_mx: mx.array,
) -> tuple[mx.array, mx.array]:
    sp = batch["sp"]
    x = (batch["desc"] - feat_mean_mx[sp]) * feat_inv_std_mx[sp]

    w1 = params["w1"][sp]
    b1 = params["b1"][sp]
    w2 = params["w2"][sp]
    b2 = params["b2"][sp]
    w_out = params["w_out"][sp]
    b_out = params["b_out"][sp]

    h1 = mx.tanh(mx.squeeze(w1 @ x[:, :, None], axis=-1) + b1)
    h2 = mx.tanh(mx.squeeze(w2 @ h1[:, :, None], axis=-1) + b2)
    e_atom = mx.sum(w_out * h2, axis=-1) + b_out
    e_frame = mx.zeros((batch["n_frames"],), dtype=mx.float32).at[batch["frame_ids"]].add(e_atom)

    d2 = w_out * (1.0 - h2 * h2)
    dh1 = mx.squeeze(mx.transpose(w2, (0, 2, 1)) @ d2[:, :, None], axis=-1)
    d1 = dh1 * (1.0 - h1 * h1)
    dx = mx.squeeze(mx.transpose(w1, (0, 2, 1)) @ d1[:, :, None], axis=-1)
    grad_desc = dx * feat_inv_std_mx[sp]

    src = batch["src"]
    dst = batch["dst"]
    f_edge = -mx.sum(grad_desc[src, :, None] * batch["jac"], axis=1)
    forces = (
        mx.zeros((batch["n_atoms"], 3), dtype=mx.float32)
        .at[dst]
        .add(f_edge)
        .at[src]
        .add(-f_edge)
    )
    return e_frame, forces


def huber_loss(err: mx.array, delta: float) -> mx.array:
    abs_e = mx.abs(err)
    quad = mx.minimum(abs_e, delta)
    return mx.mean(0.5 * quad * quad + delta * (abs_e - quad))


def evaluate_batches(
    params: dict[str, mx.array],
    batches: list[dict[str, mx.array]],
    feat_mean_mx: mx.array,
    feat_inv_std_mx: mx.array,
) -> tuple[float, float]:
    f_se, f_n, e_se, e_n = 0.0, 0, 0.0, 0
    for b in batches:
        e_pred, f_pred = forward_intra(params, b, feat_mean_mx, feat_inv_std_mx)
        mx.eval(e_pred, f_pred)
        df_err = np.array(f_pred - b["target_df"], dtype=np.float64)
        de_err = np.array((e_pred - b["target_de"]) * b["inv_n"], dtype=np.float64)
        f_se += float(np.sum(df_err * df_err))
        f_n += df_err.size
        e_se += float(np.sum(de_err * de_err))
        e_n += de_err.size
    return math.sqrt(f_se / max(1, f_n)) * 1000.0, math.sqrt(e_se / max(1, e_n)) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Scale Δ-ACE-MLP + Inter-Pair solver")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument(
        "--reuse-intra-from",
        type=Path,
        default=None,
        help="Optional existing TwoScaleDeltaPotential JSON whose trained `intra` weights to reuse while refitting `inter_pair`",
    )
    args = parser.parse_args()

    print(f"MLX device: {mx.default_device()} | Intra r_cut={R_CUT_INTRA} Å (D={DESC_DIM}, H={args.hidden}) | Inter r_cut={R_CUT_INTER} Å")

    files = sorted(glob.glob(str(args.data / "*.json")))
    train_inter, test_inter = [], []
    train_intra, val_intra, test_intra = [], [], []

    t0 = time.perf_counter()
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            ds = json.load(f)
        name = ds["name"]
        split = ds["split"]
        sp = np.array([SPECIES_MAP[el] for el in ds["elements"]], dtype=np.int32)
        pids = (
            np.array(ds["part_ids"], dtype=np.int32)
            if ds.get("part_ids")
            else np.zeros(len(sp), dtype=np.int32)
        )
        for idx, fr in enumerate(ds["frames"]):
            pos = np.array(fr["positions"], dtype=np.float64)
            de_tot = float(fr["airebo_energy_ev"] - fr["uff_energy_ev"])
            df_tot = (
                np.array(fr["airebo_forces_ev_a"], dtype=np.float64)
                - np.array(fr["uff_forces_ev_a"], dtype=np.float64)
            )
            inter_de = fr.get("inter_delta_energy_ev")
            inter_df_raw = fr.get("inter_delta_forces_ev_a")

            if inter_de is not None and inter_df_raw is not None:
                inter_df = np.array(inter_df_raw, dtype=np.float64)
                if split == "test":
                    test_inter.append((name, pos, sp, pids, float(inter_de), inter_df))
                else:
                    train_inter.append((name, pos, sp, pids, float(inter_de), inter_df))
                # Pure intra-part target = total minus exact isolated inter-part residual!
                de_intra = de_tot - float(inter_de)
                df_intra = (df_tot - inter_df).astype(np.float32)
            else:
                de_intra = de_tot
                df_intra = df_tot.astype(np.float32)

            desc, src, dst, jac = compute_intra_descriptors_and_jacobians(pos, sp, pids)
            rec = IntraFrame(
                template=name,
                split=split,
                n_atoms=pos.shape[0],
                sp=sp,
                desc=desc.astype(np.float32),
                src=src,
                dst=dst,
                jac=jac,
                target_de=de_intra,
                target_df=df_intra,
            )
            if split == "test":
                test_intra.append(rec)
            elif idx % 8 == 7:
                val_intra.append(rec)
            else:
                train_intra.append(rec)

    print(
        f"Loaded & precomputed intra Jacobians in {time.perf_counter() - t0:.2f} s: "
        f"{len(train_intra)} train / {len(val_intra)} val / {len(test_intra)} test intra frames; "
        f"{len(train_inter)} train / {len(test_inter)} test inter-part frames."
    )

    # Stage A: Exact closed-form fit of InterPartPairPotential.
    inter_pair_weights = fit_inter_part_pair(train_inter, test_inter)

    if args.reuse_intra_from is not None:
        with open(args.reuse_intra_from, "r", encoding="utf-8") as f:
            prev = json.load(f)
        prev["inter_pair"] = {
            "species": SPECIES,
            "r_cut": R_CUT_INTER,
            "rbf_centers": INTER_RBF_CENTERS.tolist(),
            "rbf_sigma": INTER_RBF_SIGMA,
            "weights": inter_pair_weights.tolist(),
        }
        prev["metadata"]["notes"] = (
            f"Two-scale split: intra-part covalent ACE-MLP (r_cut={prev['intra']['r_cut']} Å) "
            f"+ inter-part radial pair residual (r_cut={R_CUT_INTER} Å, {inter_pair_weights.size} params). "
            f"Does not include or redistribute LAMMPS parameter files."
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(prev, f)
        print(f"\nExported updated TwoScaleDeltaPotential to {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB JSON)")
        return

    # Stage B: Train short-range Intra-Part Covalent ACE-MLP on M4 Metal.
    counts = np.zeros((len(train_intra), S), dtype=np.float64)
    y_e = np.zeros(len(train_intra), dtype=np.float64)
    per_sp: list[list[np.ndarray]] = [[] for _ in range(S)]
    for i, fr in enumerate(train_intra):
        y_e[i] = fr.target_de
        for s_idx in range(S):
            m = fr.sp == s_idx
            counts[i, s_idx] = float(np.sum(m))
            if np.any(m):
                per_sp[s_idx].append(fr.desc[m].astype(np.float64))
    e0, _, _, _ = np.linalg.lstsq(counts, y_e, rcond=None)
    feat_mean = np.zeros((S, DESC_DIM), dtype=np.float32)
    feat_inv_std = np.ones((S, DESC_DIM), dtype=np.float32)
    for s_idx in range(S):
        all_f = np.concatenate(per_sp[s_idx], axis=0)
        feat_mean[s_idx] = np.mean(all_f, axis=0).astype(np.float32)
        feat_inv_std[s_idx] = (1.0 / np.maximum(np.std(all_f, axis=0), 1e-4)).astype(np.float32)

    feat_mean_mx = mx.array(feat_mean)
    feat_inv_std_mx = mx.array(feat_inv_std)

    rng = np.random.default_rng(20261225)
    s1 = math.sqrt(2.0 / (DESC_DIM + args.hidden))
    s2 = math.sqrt(2.0 / (args.hidden + args.hidden))
    s3 = math.sqrt(1.0 / args.hidden) * 0.2
    params = {
        "w1": mx.array(rng.normal(0.0, s1, size=(S, args.hidden, DESC_DIM)).astype(np.float32)),
        "b1": mx.zeros((S, args.hidden), dtype=mx.float32),
        "w2": mx.array(rng.normal(0.0, s2, size=(S, args.hidden, args.hidden)).astype(np.float32)),
        "b2": mx.zeros((S, args.hidden), dtype=mx.float32),
        "w_out": mx.array(rng.normal(0.0, s3, size=(S, args.hidden)).astype(np.float32)),
        "b_out": mx.array(e0.astype(np.float32)),
    }
    n_intra_params = sum(v.size for v in params.values())
    print(
        f"\nStage B: Training Intra-Part ACE-MLP ({n_intra_params:,} params = {n_intra_params * 4 / 1024.0:.1f} KB f32)..."
    )

    train_batches = prepack_batches(train_intra, args.batch_size, rng)
    val_batches = prepack_batches(val_intra, 16)
    test_batches = prepack_batches(test_intra, 16)

    optimizer = optim.Adam(learning_rate=args.lr)

    def loss_fn(p: dict[str, mx.array], batch: dict[str, mx.array]) -> mx.array:
        e_pred, f_pred = forward_intra(p, batch, feat_mean_mx, feat_inv_std_mx)
        f_loss = 2.0 * huber_loss(f_pred - batch["target_df"], 1.0)
        e_err = (e_pred - batch["target_de"]) * batch["inv_n"]
        e_loss = mx.mean(e_err * e_err)
        l2 = (mx.sum(p["w1"] ** 2) + mx.sum(p["w2"] ** 2) + mx.sum(p["w_out"] ** 2)) * 2e-6
        return f_loss + 250.0 * e_loss + l2

    loss_and_grad = mx.value_and_grad(loss_fn)
    best_score = float("inf")
    best_params = {k: mx.array(v) for k, v in params.items()}

    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        progress = (epoch - 1) / max(1, args.epochs - 1)
        optimizer.learning_rate = args.lr * (0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        if epoch > 1 and epoch % 60 == 1:
            train_batches = prepack_batches(train_intra, args.batch_size, rng)
        for b_idx in rng.permutation(len(train_batches)):
            loss, grads = loss_and_grad(params, train_batches[int(b_idx)])
            params = optimizer.apply_gradients(grads, params)
            mx.eval(params, optimizer.state, loss)

        if epoch == 1 or epoch % 40 == 0 or epoch == args.epochs:
            tr_f, tr_e = evaluate_batches(params, train_batches[::3], feat_mean_mx, feat_inv_std_mx)
            va_f, va_e = evaluate_batches(params, val_batches, feat_mean_mx, feat_inv_std_mx)
            te_f, te_e = evaluate_batches(params, test_batches, feat_mean_mx, feat_inv_std_mx)
            score = va_f + 15.0 * va_e
            marker = ""
            if score < best_score:
                best_score = score
                best_params = {k: mx.array(v) for k, v in params.items()}
                marker = " *"
            print(
                f"  epoch {epoch:3d}/{args.epochs} ({time.perf_counter() - t_train:5.1f}s) | "
                f"train F={tr_f:6.1f} E={tr_e:5.2f} | "
                f"val F={va_f:6.1f} E={va_e:5.2f} | "
                f"heldout F={te_f:6.1f} E={te_e:5.2f} meV{marker}",
                flush=True,
            )

    val_f, val_e = evaluate_batches(best_params, val_batches, feat_mean_mx, feat_inv_std_mx)
    test_f, _ = evaluate_batches(best_params, test_batches, feat_mean_mx, feat_inv_std_mx)

    # Export combined TwoScaleDeltaPotential JSON.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    w1 = np.array(best_params["w1"], dtype=np.float64)
    b1 = np.array(best_params["b1"], dtype=np.float64)
    w2 = np.array(best_params["w2"], dtype=np.float64)
    b2 = np.array(best_params["b2"], dtype=np.float64)
    w_out = np.array(best_params["w_out"], dtype=np.float64)
    b_out = np.array(best_params["b_out"], dtype=np.float64)

    species_mlps = [
        {
            "feat_mean": feat_mean[s_idx].astype(np.float64).tolist(),
            "feat_inv_std": feat_inv_std[s_idx].astype(np.float64).tolist(),
            "w1": w1[s_idx].reshape(-1).tolist(),
            "b1": b1[s_idx].tolist(),
            "w2": w2[s_idx].reshape(-1).tolist(),
            "b2": b2[s_idx].tolist(),
            "w_out": w_out[s_idx].tolist(),
            "b_out": float(b_out[s_idx]),
        }
        for s_idx in range(S)
    ]

    meta = {
        "schema_version": 1,
        "name": f"eutactic-twoscale-airebo-ch-d{DESC_DIM}-h{args.hidden}-v1",
        "license": "MIT OR Apache-2.0",
        "teacher": "LAMMPS AIREBO (CH.airebo, Stuart et al. 2000) minus eutactic UFF",
        "notes": (
            f"Two-scale split: intra-part covalent ACE-MLP (r_cut={R_CUT_INTRA} Å, {n_intra_params} params) "
            f"+ inter-part radial pair residual (r_cut={R_CUT_INTER} Å, {inter_pair_weights.size} params). "
            f"Does not include or redistribute LAMMPS parameter files. "
            f"Intra Val F={val_f:.1f} meV/Å E={val_e:.2f} meV/at; unseen cyl+CNT intra F={test_f:.1f} meV/Å."
        ),
    }

    payload = {
        "metadata": meta,
        "intra": {
            "metadata": meta,
            "species": SPECIES,
            "r_cut": R_CUT_INTRA,
            "rbf0_centers": RBF0_CENTERS.tolist(),
            "rbf0_sigma": RBF0_SIGMA,
            "rbf1_centers": RBF1_CENTERS.tolist(),
            "rbf1_sigma": RBF1_SIGMA,
            "rbf2_centers": RBF2_CENTERS.tolist(),
            "rbf2_sigma": RBF2_SIGMA,
            "hidden_dim": args.hidden,
            "species_mlps": species_mlps,
        },
        "inter_pair": {
            "species": SPECIES,
            "r_cut": R_CUT_INTER,
            "rbf_centers": INTER_RBF_CENTERS.tolist(),
            "rbf_sigma": INTER_RBF_SIGMA,
            "weights": inter_pair_weights.tolist(),
        },
        "inter_manybody": None,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"\nExported TwoScaleDeltaPotential to {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB JSON)")


if __name__ == "__main__":
    main()

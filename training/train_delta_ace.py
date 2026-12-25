#!/usr/bin/env python3
"""
Train a compact, conservative E(3)-equivariant Cartesian L=0,1,2 ACE-MLP
Δ-potential (ΔE = E_AIREBO - E_UFF, ΔF = F_AIREBO - F_UFF) on Apple Silicon (MLX).

Architecture matches `crates/eutactic-phys/src/delta_mlp.rs` bit-for-bit:
  - C^2 quintic cutoff envelope (r_cut = 4.5 Å)
  - High-resolution L=0 (10 radial), L=1 (6 vector), L=2 (6 traceless quadrupole) invariants (D = 56)
  - Per-species 2-hidden-layer tanh MLP (56 -> H -> H -> 1; 10,274 params ≈ 40.1 KB in f32 for H=48)
  - Precomputed sparse geometric Jacobians ∂G_i / ∂d_ij pre-packed into MLX unified memory
    for blazing-fast 1st-order autodiff training without thermal throttling.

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
PAIRS = [(0, 0), (0, 1), (1, 1)]  # lexicographic 0 <= sa <= sb < S

R_CUT = 4.5
RBF0_CENTERS = np.array(
    [0.78, 1.02, 1.26, 1.52, 1.82, 2.18, 2.58, 3.02, 3.50, 4.00], dtype=np.float64
)
RBF0_SIGMA = 0.35
RBF1_CENTERS = np.array([0.95, 1.35, 1.75, 2.25, 2.85, 3.55], dtype=np.float64)
RBF1_SIGMA = 0.45
RBF2_CENTERS = np.array([0.95, 1.35, 1.75, 2.25, 2.85, 3.55], dtype=np.float64)
RBF2_SIGMA = 0.45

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


def compute_descriptors_and_jacobians(
    pos: np.ndarray, sp: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact descriptor G (N, D) and edge Jacobian J (E, D, 3) = ∂G_src / ∂d_{src->dst}.
    Exact parity with `crates/eutactic-phys/src/delta_mlp.rs`.
    """
    n = pos.shape[0]
    diff = pos[None, :, :] - pos[:, None, :]  # (N, N, 3), d_ij = r_j - r_i
    dist2 = np.sum(diff * diff, axis=-1)
    mask = (dist2 > 1e-16) & (dist2 < R_CUT * R_CUT)
    src, dst = np.nonzero(mask)
    e = src.shape[0]

    dvec = diff[src, dst]
    r = np.sqrt(dist2[src, dst])
    inv_r = 1.0 / r
    u = dvec * inv_r[:, None]
    sj = sp[dst]

    fc, dfc_dr = quintic_cutoff(r, R_CUT)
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


def verify_jacobians_finite_diff(pos: np.ndarray, sp: np.ndarray) -> float:
    rng = np.random.default_rng(42)
    w_rand = rng.normal(size=(pos.shape[0], DESC_DIM))
    desc, src, dst, jac = compute_descriptors_and_jacobians(pos, sp)
    f_edge = -np.sum(w_rand[src, :, None] * jac.astype(np.float64), axis=1)
    f_ana = np.zeros_like(pos)
    np.add.at(f_ana, dst, f_edge)
    np.add.at(f_ana, src, -f_edge)

    eps = 1e-6
    max_err = 0.0
    for i in range(min(5, pos.shape[0])):
        for ax in range(3):
            p_plus = pos.copy()
            p_plus[i, ax] += eps
            p_minus = pos.copy()
            p_minus[i, ax] -= eps
            d_plus, _, _, _ = compute_descriptors_and_jacobians(p_plus, sp)
            d_minus, _, _, _ = compute_descriptors_and_jacobians(p_minus, sp)
            e_plus = float(np.sum(w_rand * d_plus))
            e_minus = float(np.sum(w_rand * d_minus))
            f_fd = -(e_plus - e_minus) / (2.0 * eps)
            max_err = max(max_err, abs(f_ana[i, ax] - f_fd))
    return max_err


@dataclass
class PrecomputedFrame:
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


def load_dataset(data_dir: Path) -> tuple[list[PrecomputedFrame], list[PrecomputedFrame], list[PrecomputedFrame]]:
    train_frames: list[PrecomputedFrame] = []
    val_frames: list[PrecomputedFrame] = []
    test_frames: list[PrecomputedFrame] = []

    files = sorted(glob.glob(str(data_dir / "*.json")))
    if not files:
        raise FileNotFoundError(f"No JSON dataset files found in {data_dir}")

    t0 = time.perf_counter()
    checked_fd = False
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            ds = json.load(f)
        name = ds["name"]
        split = ds["split"]
        sp = np.array([SPECIES_MAP[el] for el in ds["elements"]], dtype=np.int32)
        for idx, fr in enumerate(ds["frames"]):
            pos = np.array(fr["positions"], dtype=np.float64)
            if not checked_fd:
                fd_err = verify_jacobians_finite_diff(pos[:16], sp[:16])
                print(f"Jacobian finite-difference self-test: max |ΔF| = {fd_err:.3e} eV/Å")
                if fd_err > 1e-4:
                    raise RuntimeError(f"Jacobian mismatch: {fd_err}")
                checked_fd = True

            desc, src, dst, jac = compute_descriptors_and_jacobians(pos, sp)
            de = float(fr["airebo_energy_ev"] - fr["uff_energy_ev"])
            df = (
                np.array(fr["airebo_forces_ev_a"], dtype=np.float32)
                - np.array(fr["uff_forces_ev_a"], dtype=np.float32)
            )
            rec = PrecomputedFrame(
                template=name,
                split=split,
                n_atoms=pos.shape[0],
                sp=sp,
                desc=desc.astype(np.float32),
                src=src,
                dst=dst,
                jac=jac,
                target_de=de,
                target_df=df,
            )
            if split == "test":
                test_frames.append(rec)
            elif idx % 8 == 7:
                val_frames.append(rec)
            else:
                train_frames.append(rec)

    dt = time.perf_counter() - t0
    print(
        f"Precomputed descriptors & Jacobians in {dt:.2f} s: "
        f"{len(train_frames)} train, {len(val_frames)} val, {len(test_frames)} held-out test frames."
    )
    return train_frames, val_frames, test_frames


def compute_stats_and_e0(
    frames: list[PrecomputedFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros((len(frames), S), dtype=np.float64)
    y_e = np.zeros(len(frames), dtype=np.float64)
    per_sp_feats: list[list[np.ndarray]] = [[] for _ in range(S)]

    for i, fr in enumerate(frames):
        y_e[i] = fr.target_de
        for s_idx in range(S):
            m = fr.sp == s_idx
            counts[i, s_idx] = float(np.sum(m))
            if np.any(m):
                per_sp_feats[s_idx].append(fr.desc[m].astype(np.float64))

    e0, _, _, _ = np.linalg.lstsq(counts, y_e, rcond=None)
    feat_mean = np.zeros((S, DESC_DIM), dtype=np.float32)
    feat_inv_std = np.ones((S, DESC_DIM), dtype=np.float32)
    for s_idx in range(S):
        all_f = np.concatenate(per_sp_feats[s_idx], axis=0)
        mean = np.mean(all_f, axis=0)
        std = np.std(all_f, axis=0)
        feat_mean[s_idx] = mean.astype(np.float32)
        feat_inv_std[s_idx] = (1.0 / np.maximum(std, 1e-4)).astype(np.float32)

    print(f"Initial species atomic energy offsets: e0_C = {e0[0]:.4f} eV, e0_H = {e0[1]:.4f} eV")
    return feat_mean, feat_inv_std, e0.astype(np.float32)


def pack_batch(frames: list[PrecomputedFrame]) -> dict[str, mx.array]:
    sp_list, desc_list, src_list, dst_list, jac_list, df_list = [], [], [], [], [], []
    frame_ids = []
    de_list = []
    inv_n_list = []
    atom_offset = 0

    for b_idx, fr in enumerate(frames):
        sp_list.append(fr.sp)
        desc_list.append(fr.desc)
        src_list.append(fr.src + atom_offset)
        dst_list.append(fr.dst + atom_offset)
        jac_list.append(fr.jac)
        df_list.append(fr.target_df)
        frame_ids.append(np.full(fr.n_atoms, b_idx, dtype=np.int32))
        de_list.append(fr.target_de)
        inv_n_list.append(1.0 / float(fr.n_atoms))
        atom_offset += fr.n_atoms

    batch = {
        "n_frames": len(frames),
        "n_atoms": atom_offset,
        "sp": mx.array(np.concatenate(sp_list, axis=0)),
        "desc": mx.array(np.concatenate(desc_list, axis=0)),
        "src": mx.array(np.concatenate(src_list, axis=0)),
        "dst": mx.array(np.concatenate(dst_list, axis=0)),
        "jac": mx.array(np.concatenate(jac_list, axis=0)),
        "target_df": mx.array(np.concatenate(df_list, axis=0)),
        "frame_ids": mx.array(np.concatenate(frame_ids, axis=0)),
        "target_de": mx.array(np.array(de_list, dtype=np.float32)),
        "inv_n": mx.array(np.array(inv_n_list, dtype=np.float32)),
    }
    mx.eval(*[v for v in batch.values() if isinstance(v, mx.array)])
    return batch


def prepack_batches(
    frames: list[PrecomputedFrame], batch_size: int, rng: np.random.Generator | None = None
) -> list[dict[str, mx.array]]:
    order = rng.permutation(len(frames)) if rng is not None else np.arange(len(frames))
    return [
        pack_batch([frames[int(k)] for k in order[s : s + batch_size]])
        for s in range(0, len(order), batch_size)
    ]


def init_params(hidden_dim: int, e0: np.ndarray, seed: int = 2026) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    s1 = math.sqrt(2.0 / (DESC_DIM + hidden_dim))
    s2 = math.sqrt(2.0 / (hidden_dim + hidden_dim))
    s3 = math.sqrt(1.0 / hidden_dim) * 0.2
    return {
        "w1": mx.array(rng.normal(0.0, s1, size=(S, hidden_dim, DESC_DIM)).astype(np.float32)),
        "b1": mx.zeros((S, hidden_dim), dtype=mx.float32),
        "w2": mx.array(rng.normal(0.0, s2, size=(S, hidden_dim, hidden_dim)).astype(np.float32)),
        "b2": mx.zeros((S, hidden_dim), dtype=mx.float32),
        "w_out": mx.array(rng.normal(0.0, s3, size=(S, hidden_dim)).astype(np.float32)),
        "b_out": mx.array(e0.astype(np.float32)),
    }


def forward_energy_and_forces(
    params: dict[str, mx.array],
    batch: dict[str, mx.array],
    feat_mean_mx: mx.array,
    feat_inv_std_mx: mx.array,
) -> tuple[mx.array, mx.array]:
    sp = batch["sp"]
    desc = batch["desc"]
    n_atoms = batch["n_atoms"]
    n_frames = batch["n_frames"]

    mean = feat_mean_mx[sp]
    inv_std = feat_inv_std_mx[sp]
    x = (desc - mean) * inv_std

    w1 = params["w1"][sp]
    b1 = params["b1"][sp]
    w2 = params["w2"][sp]
    b2 = params["b2"][sp]
    w_out = params["w_out"][sp]
    b_out = params["b_out"][sp]

    z1 = mx.squeeze(w1 @ x[:, :, None], axis=-1) + b1
    h1 = mx.tanh(z1)
    z2 = mx.squeeze(w2 @ h1[:, :, None], axis=-1) + b2
    h2 = mx.tanh(z2)
    e_atom = mx.sum(w_out * h2, axis=-1) + b_out

    e_frame = mx.zeros((n_frames,), dtype=mx.float32).at[batch["frame_ids"]].add(e_atom)

    d2 = w_out * (1.0 - h2 * h2)
    dh1 = mx.squeeze(mx.transpose(w2, (0, 2, 1)) @ d2[:, :, None], axis=-1)
    d1 = dh1 * (1.0 - h1 * h1)
    dx = mx.squeeze(mx.transpose(w1, (0, 2, 1)) @ d1[:, :, None], axis=-1)
    grad_desc = dx * inv_std

    src = batch["src"]
    dst = batch["dst"]
    f_edge = -mx.sum(grad_desc[src, :, None] * batch["jac"], axis=1)
    forces = (
        mx.zeros((n_atoms, 3), dtype=mx.float32)
        .at[dst]
        .add(f_edge)
        .at[src]
        .add(-f_edge)
    )
    return e_frame, forces


def huber_loss(err: mx.array, delta: float) -> mx.array:
    abs_e = mx.abs(err)
    quad = mx.minimum(abs_e, delta)
    lin = abs_e - quad
    return mx.mean(0.5 * quad * quad + delta * lin)


def evaluate_batches(
    params: dict[str, mx.array],
    batches: list[dict[str, mx.array]],
    feat_mean_mx: mx.array,
    feat_inv_std_mx: mx.array,
) -> tuple[float, float]:
    f_se = 0.0
    f_n = 0
    e_se = 0.0
    e_n = 0
    for b in batches:
        e_pred, f_pred = forward_energy_and_forces(params, b, feat_mean_mx, feat_inv_std_mx)
        mx.eval(e_pred, f_pred)
        df_err = np.array(f_pred - b["target_df"], dtype=np.float64)
        de_err = np.array((e_pred - b["target_de"]) * b["inv_n"], dtype=np.float64)
        f_se += float(np.sum(df_err * df_err))
        f_n += df_err.size
        e_se += float(np.sum(de_err * de_err))
        e_n += de_err.size
    return math.sqrt(f_se / max(1, f_n)) * 1000.0, math.sqrt(e_se / max(1, e_n)) * 1000.0


def export_rust_json(
    out_path: Path,
    params: dict[str, mx.array],
    feat_mean: np.ndarray,
    feat_inv_std: np.ndarray,
    hidden_dim: int,
    val_f_rmse: float,
    val_e_rmse: float,
    test_f_rmse: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w1 = np.array(params["w1"], dtype=np.float64)
    b1 = np.array(params["b1"], dtype=np.float64)
    w2 = np.array(params["w2"], dtype=np.float64)
    b2 = np.array(params["b2"], dtype=np.float64)
    w_out = np.array(params["w_out"], dtype=np.float64)
    b_out = np.array(params["b_out"], dtype=np.float64)

    species_mlps = []
    for s_idx in range(S):
        species_mlps.append(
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
        )

    payload = {
        "metadata": {
            "schema_version": 1,
            "name": f"eutactic-delta-airebo-ch-d{DESC_DIM}-h{hidden_dim}-v2",
            "license": "MIT OR Apache-2.0",
            "teacher": "LAMMPS AIREBO (CH.airebo, Stuart et al. 2000) minus eutactic UFF",
            "notes": (
                f"Trained on 300-600 K AIREBO NVT MD + elastic strain + sliding-slab trajectories "
                f"on Apple M4 (MLX) with Huber+energy conservative loss. Does not include or redistribute "
                f"LAMMPS parameter files. Val F={val_f_rmse:.1f} meV/Å E={val_e_rmse:.2f} meV/at; "
                f"unseen cyl+CNT F={test_f_rmse:.1f} meV/Å."
            ),
        },
        "species": SPECIES,
        "r_cut": R_CUT,
        "rbf0_centers": RBF0_CENTERS.tolist(),
        "rbf0_sigma": RBF0_SIGMA,
        "rbf1_centers": RBF1_CENTERS.tolist(),
        "rbf1_sigma": RBF1_SIGMA,
        "rbf2_centers": RBF2_CENTERS.tolist(),
        "rbf2_sigma": RBF2_SIGMA,
        "hidden_dim": hidden_dim,
        "species_mlps": species_mlps,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Exported weights to {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB JSON)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact Δ-ACE-MLP in MLX")
    parser.add_argument("--data", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON weights path")
    parser.add_argument("--hidden", type=int, default=48, help="Hidden layer width (default 48)")
    parser.add_argument("--epochs", type=int, default=320, help="Training epochs (default 320)")
    parser.add_argument("--batch-size", type=int, default=14, help="Frames per mini-batch")
    parser.add_argument("--lr", type=float, default=5e-3, help="Peak learning rate")
    parser.add_argument("--energy-weight", type=float, default=250.0, help="Per-atom energy loss weight")
    parser.add_argument("--huber-delta", type=float, default=1.0, help="Huber delta on forces (eV/Å)")
    parser.add_argument("--weight-decay", type=float, default=2e-6, help="L2 weight decay")
    args = parser.parse_args()

    print(f"MLX device: {mx.default_device()} | D = {DESC_DIM} | H = {args.hidden}")
    train_frames, val_frames, test_frames = load_dataset(args.data)
    feat_mean, feat_inv_std, e0 = compute_stats_and_e0(train_frames)
    feat_mean_mx = mx.array(feat_mean)
    feat_inv_std_mx = mx.array(feat_inv_std)

    params = init_params(args.hidden, e0)
    n_params = sum(v.size for v in params.values())
    print(f"Trainable parameters: {n_params:,} ({n_params * 4 / 1024.0:.1f} KB in f32)")

    t_pack = time.perf_counter()
    rng = np.random.default_rng(20261225)
    train_batches = prepack_batches(train_frames, args.batch_size, rng)
    val_batches = prepack_batches(val_frames, 16)
    test_batches = prepack_batches(test_frames, 16)
    print(
        f"Pre-packed {len(train_batches)} train / {len(val_batches)} val / {len(test_batches)} test "
        f"MLX GPU batches in {time.perf_counter() - t_pack:.2f} s."
    )

    optimizer = optim.Adam(learning_rate=args.lr)

    def loss_fn(p: dict[str, mx.array], batch: dict[str, mx.array]) -> mx.array:
        e_pred, f_pred = forward_energy_and_forces(p, batch, feat_mean_mx, feat_inv_std_mx)
        f_err = f_pred - batch["target_df"]
        f_loss = 2.0 * huber_loss(f_err, args.huber_delta)
        e_err_per_atom = (e_pred - batch["target_de"]) * batch["inv_n"]
        e_loss = mx.mean(e_err_per_atom * e_err_per_atom)
        l2 = (
            mx.sum(p["w1"] ** 2) + mx.sum(p["w2"] ** 2) + mx.sum(p["w_out"] ** 2)
        ) * args.weight_decay
        return f_loss + args.energy_weight * e_loss + l2

    loss_and_grad = mx.value_and_grad(loss_fn)

    best_score = float("inf")
    best_params = {k: mx.array(v) for k, v in params.items()}

    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        progress = (epoch - 1) / max(1, args.epochs - 1)
        lr_now = args.lr * (0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        optimizer.learning_rate = lr_now

        # Re-pack fresh random mini-batches periodically without copying every epoch.
        if epoch > 1 and epoch % 50 == 1:
            train_batches = prepack_batches(train_frames, args.batch_size, rng)

        b_order = rng.permutation(len(train_batches))
        for b_idx in b_order:
            loss, grads = loss_and_grad(params, train_batches[int(b_idx)])
            params = optimizer.apply_gradients(grads, params)
            mx.eval(params, optimizer.state, loss)

        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            tr_f, tr_e = evaluate_batches(params, train_batches[::3], feat_mean_mx, feat_inv_std_mx)
            va_f, va_e = evaluate_batches(params, val_batches, feat_mean_mx, feat_inv_std_mx)
            te_f, te_e = evaluate_batches(params, test_batches, feat_mean_mx, feat_inv_std_mx)
            score = va_f + 15.0 * va_e
            marker = ""
            if score < best_score:
                best_score = score
                best_params = {k: mx.array(v) for k, v in params.items()}
                marker = " *"
            elapsed = time.perf_counter() - t_train
            print(
                f"epoch {epoch:3d}/{args.epochs} ({elapsed:5.1f}s) lr={lr_now:.1e} | "
                f"train F={tr_f:6.1f} E={tr_e:5.2f} | "
                f"val F={va_f:6.1f} E={va_e:5.2f} | "
                f"heldout-test F={te_f:6.1f} E={te_e:5.2f} meV{marker}",
                flush=True,
            )

    final_val_f, final_val_e = evaluate_batches(best_params, val_batches, feat_mean_mx, feat_inv_std_mx)
    final_test_f, final_test_e = evaluate_batches(best_params, test_batches, feat_mean_mx, feat_inv_std_mx)
    print(
        f"\nBest checkpoint -> Val: F-RMSE = {final_val_f:.1f} meV/Å, E-RMSE = {final_val_e:.2f} meV/at | "
        f"Held-out unseen cyl+CNT: F-RMSE = {final_test_f:.1f} meV/Å, E-RMSE = {final_test_e:.2f} meV/at"
    )
    export_rust_json(
        args.out,
        best_params,
        feat_mean,
        feat_inv_std,
        args.hidden,
        final_val_f,
        final_val_e,
        final_test_f,
    )


if __name__ == "__main__":
    main()

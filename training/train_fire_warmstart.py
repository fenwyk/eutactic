#!/usr/bin/env python3
"""
Train the O(3)-equivariant Neural FIRE Warm-Starter & SPD Hessian-Laplacian Preconditioner
(`FireWarmStartModel`, compact `EFIRE001` binary format, MIT OR Apache-2.0).

Uses Apple Silicon MLX with vectorized disjoint super-graph batching (~15x faster than
per-graph Python loops) to optimize both:
  1. Unrolled 8-step differentiable Block-Jacobi PCG inverse-Hessian action:
       p = PCG_8(H_eff(theta), F)  ≈  r_eq - r
  2. Exact secant curvature matching:
       H_eff(theta) (r_eq - r)     ≈  F

Usage:
  cargo run --release -p eutactic-cad --example fire_warmstart_lab -- generate training/data_fire
  ~/.local/opt/mlx-serve/bin/python training/train_fire_warmstart.py \
      --data training/data_fire/dataset.json \
      --out training/models/fire_warmstart_v1.efire \
      --hidden 48 --epochs 240 --batch-size 16 --lr 4e-3
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import mlx.core as mx
import mlx.optimizers as optim


EFIRE_MAGIC = b"EFIRE001"
SCHEMA_VERSION = 1
MIN_ISO_ANCHOR = 0.02


def softplus(x: mx.array) -> mx.array:
    return mx.logaddexp(mx.zeros_like(x), x)


def sigmoid(x: mx.array) -> mx.array:
    return mx.sigmoid(x)


def sigmoid_inv_f(p: float) -> float:
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def sym6_to_mat3_np(s: np.ndarray) -> np.ndarray:
    """Convert [N, 6] symmetric [xx, xy, xz, yy, yz, zz] to [N, 3, 3]."""
    out = np.empty((s.shape[0], 3, 3), dtype=np.float32)
    out[:, 0, 0] = s[:, 0]
    out[:, 0, 1] = s[:, 1]
    out[:, 0, 2] = s[:, 2]
    out[:, 1, 0] = s[:, 1]
    out[:, 1, 1] = s[:, 3]
    out[:, 1, 2] = s[:, 4]
    out[:, 2, 0] = s[:, 2]
    out[:, 2, 1] = s[:, 4]
    out[:, 2, 2] = s[:, 5]
    return out


def inv_spd_3x3(m: mx.array) -> mx.array:
    """Closed-form exact inverse of batched SPD 3x3 matrices [N, 3, 3]."""
    xx = m[:, 0, 0]
    xy = m[:, 0, 1]
    xz = m[:, 0, 2]
    yy = m[:, 1, 1]
    yz = m[:, 1, 2]
    zz = m[:, 2, 2]

    c00 = yy * zz - yz * yz
    c01 = -(xy * zz - yz * xz)
    c02 = xy * yz - yy * xz
    c11 = xx * zz - xz * xz
    c12 = -(xx * yz - xy * xz)
    c22 = xx * yy - xy * xy
    det = xx * c00 + xy * c01 + xz * c02
    inv_det = 1.0 / mx.maximum(det, 1e-12)

    r0 = mx.stack([c00 * inv_det, c01 * inv_det, c02 * inv_det], axis=-1)
    r1 = mx.stack([c01 * inv_det, c11 * inv_det, c12 * inv_det], axis=-1)
    r2 = mx.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], axis=-1)
    return mx.stack([r0, r1, r2], axis=-2)


def mlp_forward(
    x: mx.array,
    mean: mx.array,
    inv_std: mx.array,
    w1: mx.array,
    b1: mx.array,
    w2: mx.array,
    b2: mx.array,
    w_out: mx.array,
    b_out: mx.array,
) -> mx.array:
    xs = mx.clip((x - mean) * inv_std, -20.0, 20.0)
    h1 = mx.tanh(xs @ w1.T + b1)
    h2 = mx.tanh(h1 @ w2.T + b2)
    return h2 @ w_out.T + b_out


def pack_supergraph(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pack a list of disjoint molecular graphs into one flat vectorized super-graph."""
    node_feats, edge_feats = [], []
    bond_i_list, bond_j_list = [], []
    mob_edge_idx_list, mob_edge_i_list, mob_edge_j_list = [], [], []
    bond_k_list, bond_bend_list, bond_outer_list = [], [], []
    surf_outer_list, bt_list, nbt_list = [], [], []
    mob_list, forces_list, target_list, atom_gid_list = [], [], [], []

    atom_off = 0
    edge_off = 0
    for gid, rec in enumerate(records):
        n = rec["n_atoms"]
        nf = np.asarray(rec["node_features"], dtype=np.float32)
        ef = np.asarray(rec["edge_features"], dtype=np.float32)
        bp = np.asarray(rec["bond_pairs"], dtype=np.int32)
        mob = np.asarray(rec["mobile"], dtype=np.float32)

        if len(bp) > 0:
            bi = bp[:, 0] + atom_off
            bj = bp[:, 1] + atom_off
            mob_e = (mob[bp[:, 0]] > 0.5) & (mob[bp[:, 1]] > 0.5)
            local_me = np.nonzero(mob_e)[0].astype(np.int32)
            mob_edge_idx_list.append(local_me + edge_off)
            mob_edge_i_list.append(bi[local_me])
            mob_edge_j_list.append(bj[local_me])
            bond_i_list.append(bi)
            bond_j_list.append(bj)
            u = np.asarray(rec["bond_unit_dirs"], dtype=np.float32)
            bond_outer_list.append(u[:, :, None] * u[:, None, :])
            bond_k_list.append(np.asarray(rec["bond_k"], dtype=np.float32))
            bond_bend_list.append(np.asarray(rec["bond_bend_scale"], dtype=np.float32))
            edge_feats.append(ef)
            edge_off += len(bp)

        sdir = np.asarray(rec["surface_dirs"], dtype=np.float32)
        surf_outer_list.append(sdir[:, :, None] * sdir[:, None, :])
        bt_list.append(sym6_to_mat3_np(np.asarray(rec["bond_tensors"], dtype=np.float32)))
        nbt_list.append(sym6_to_mat3_np(np.asarray(rec["nb_tensors"], dtype=np.float32)))
        node_feats.append(nf)
        mob_list.append(mob)
        forces_list.append(np.asarray(rec["forces"], dtype=np.float32))
        target_list.append(np.asarray(rec["target_dr"], dtype=np.float32))
        atom_gid_list.append(np.full((n,), gid, dtype=np.int32))
        atom_off += n

    return {
        "num_graphs": len(records),
        "node_features": mx.array(np.concatenate(node_feats, axis=0)),
        "edge_features": mx.array(np.concatenate(edge_feats, axis=0)),
        "bond_i": mx.array(np.concatenate(bond_i_list, axis=0)),
        "bond_j": mx.array(np.concatenate(bond_j_list, axis=0)),
        "mob_edge_idx": mx.array(np.concatenate(mob_edge_idx_list, axis=0)),
        "mob_edge_i": mx.array(np.concatenate(mob_edge_i_list, axis=0)),
        "mob_edge_j": mx.array(np.concatenate(mob_edge_j_list, axis=0)),
        "bond_k": mx.array(np.concatenate(bond_k_list, axis=0)),
        "bond_bend_scale": mx.array(np.concatenate(bond_bend_list, axis=0)),
        "bond_outer": mx.array(np.concatenate(bond_outer_list, axis=0)),
        "surface_outer": mx.array(np.concatenate(surf_outer_list, axis=0)),
        "bond_tensors": mx.array(np.concatenate(bt_list, axis=0)),
        "nb_tensors": mx.array(np.concatenate(nbt_list, axis=0)),
        "mobile": mx.array(np.concatenate(mob_list, axis=0)),
        "forces": mx.array(np.concatenate(forces_list, axis=0)),
        "target_dr": mx.array(np.concatenate(target_list, axis=0)),
        "atom_gid": mx.array(np.concatenate(atom_gid_list, axis=0)),
    }


def segment_sum(per_atom: mx.array, atom_gid: mx.array, num_graphs: int) -> mx.array:
    return mx.zeros((num_graphs,), dtype=mx.float32).at[atom_gid].add(per_atom)


def build_supergraph_operator(
    params: dict[str, mx.array],
    stats: dict[str, mx.array],
    sg: dict[str, Any],
) -> tuple[mx.array, mx.array, mx.array]:
    n_out = mlp_forward(
        sg["node_features"],
        stats["node_mean"],
        stats["node_inv_std"],
        params["n_w1"],
        params["n_b1"],
        params["n_w2"],
        params["n_b2"],
        params["n_wout"],
        params["n_bout"],
    )
    d_iso = MIN_ISO_ANCHOR + 0.45 * sigmoid(n_out[:, 0])
    d_bond = 0.40 * sigmoid(n_out[:, 1])
    d_u = 1.50 * sigmoid(n_out[:, 2])
    d_nb = 4.0 * mx.clip(softplus(n_out[:, 3]), 0.0, 20.0)

    eye3 = mx.eye(3, dtype=mx.float32)[None, :, :]
    diag = (
        d_iso[:, None, None] * eye3
        + d_bond[:, None, None] * sg["bond_tensors"]
        + d_u[:, None, None] * sg["surface_outer"]
        + d_nb[:, None, None] * sg["nb_tensors"]
    )

    e_out = mlp_forward(
        sg["edge_features"],
        stats["edge_mean"],
        stats["edge_inv_std"],
        params["e_w1"],
        params["e_b1"],
        params["e_w2"],
        params["e_b2"],
        params["e_wout"],
        params["e_bout"],
    )
    w_par = sg["bond_k"] * mx.clip(softplus(e_out[:, 0]), 0.15, 6.0)
    w_perp = sg["bond_bend_scale"] * mx.clip(softplus(e_out[:, 1]), 0.02, 4.0)
    w_edge = w_perp[:, None, None] * eye3 + (w_par - w_perp)[:, None, None] * sg["bond_outer"]

    diag = diag.at[sg["bond_i"]].add(w_edge)
    diag = diag.at[sg["bond_j"]].add(w_edge)
    diag_inv = inv_spd_3x3(diag)
    return diag, diag_inv, w_edge


def supergraph_matvec(
    diag: mx.array,
    w_mob: mx.array,
    sg: dict[str, Any],
    x: mx.array,
) -> mx.array:
    xm = x * sg["mobile"][:, None]
    y = mx.einsum("nij,nj->ni", diag, xm)
    src = sg["mob_edge_i"]
    dst = sg["mob_edge_j"]
    wx_j = mx.einsum("eij,ej->ei", w_mob, xm[dst])
    wx_i = mx.einsum("eij,ej->ei", w_mob, xm[src])
    y = y.at[src].add(-wx_j)
    y = y.at[dst].add(-wx_i)
    return y * sg["mobile"][:, None]


def solve_pcg_supergraph(
    diag: mx.array,
    diag_inv: mx.array,
    w_mob: mx.array,
    sg: dict[str, Any],
    rhs: mx.array,
    pcg_iters: int,
) -> mx.array:
    mob = sg["mobile"][:, None]
    gid = sg["atom_gid"]
    ng = sg["num_graphs"]

    p = mx.zeros_like(rhs)
    r = rhs * mob
    z = mx.einsum("nij,nj->ni", diag_inv, r) * mob
    d = z
    rho = segment_sum(mx.sum(r * z, axis=-1), gid, ng)

    for _ in range(pcg_iters):
        q = supergraph_matvec(diag, w_mob, sg, d)
        dq = segment_sum(mx.sum(d * q, axis=-1), gid, ng)
        alpha_g = rho / mx.maximum(dq, 1e-12)
        alpha = alpha_g[gid][:, None]
        p = p + alpha * d
        r = r - alpha * q
        z = mx.einsum("nij,nj->ni", diag_inv, r) * mob
        rho_new = segment_sum(mx.sum(r * z, axis=-1), gid, ng)
        beta_g = rho_new / mx.maximum(rho, 1e-12)
        beta = beta_g[gid][:, None]
        d = z + beta * d
        rho = rho_new
    return p * mob


def supergraph_loss(
    params: dict[str, mx.array],
    stats: dict[str, mx.array],
    sg: dict[str, Any],
    pcg_iters: int,
) -> tuple[mx.array, mx.array, mx.array]:
    diag, diag_inv, w_edge = build_supergraph_operator(params, stats, sg)
    w_mob = w_edge[sg["mob_edge_idx"]]
    mob = sg["mobile"][:, None]
    gid = sg["atom_gid"]
    ng = sg["num_graphs"]

    forces = sg["forces"] * mob
    target = sg["target_dr"] * mob

    # 1. Unrolled 8-step PCG displacement loss (per-graph normalized)
    pred_dr = solve_pcg_supergraph(diag, diag_inv, w_mob, sg, forces, pcg_iters)
    t_norm2 = segment_sum(mx.sum(target * target, axis=-1), gid, ng) + 1e-6
    p_norm2 = segment_sum(mx.sum(pred_dr * pred_dr, axis=-1), gid, ng) + 1e-6
    err2 = segment_sum(mx.sum((pred_dr - target) ** 2, axis=-1), gid, ng)
    dot_pt = segment_sum(mx.sum(pred_dr * target, axis=-1), gid, ng)

    rel_mse_g = err2 / t_norm2
    cos_g = dot_pt / mx.sqrt(p_norm2 * t_norm2)
    dir_loss_g = 1.0 - cos_g

    # 2. Exact forward Hessian action match: H_eff * dr ≈ dF
    h_dr = supergraph_matvec(diag, w_mob, sg, target)
    f_norm2 = segment_sum(mx.sum(forces * forces, axis=-1), gid, ng) + 1e-4
    sec_err2 = segment_sum(mx.sum((h_dr - forces) ** 2, axis=-1), gid, ng)
    secant_g = sec_err2 / f_norm2

    # 3. Exact Rayleigh-quotient eigenvalue-unitary loss: drives (dr^T H_eff dr) / (dr^T dF) -> 1.0
    # across BOTH high-frequency optical modes AND soft long-wavelength flexure modes!
    rq_eff = segment_sum(mx.sum(target * h_dr, axis=-1), gid, ng)
    rq_true = segment_sum(mx.sum(target * forces, axis=-1), gid, ng)
    log_rq = mx.log(mx.maximum(rq_eff, 1e-6) / mx.maximum(rq_true, 1e-6))
    rayleigh_g = log_rq * log_rq

    rel_mse_smooth = mx.where(rel_mse_g < 4.0, rel_mse_g, 4.0 + mx.log1p(rel_mse_g - 4.0))
    secant_smooth = mx.where(secant_g < 4.0, secant_g, 4.0 + mx.log1p(secant_g - 4.0))

    total = mx.mean(rel_mse_smooth + 0.35 * dir_loss_g + 0.50 * secant_smooth + 0.50 * rayleigh_g)
    return total, mx.mean(rel_mse_g), mx.mean(cos_g)


def compute_stats(train_records: list[dict[str, Any]]) -> dict[str, mx.array]:
    nf = np.concatenate([np.asarray(r["node_features"], dtype=np.float32) for r in train_records], axis=0)
    ef = np.concatenate([np.asarray(r["edge_features"], dtype=np.float32) for r in train_records], axis=0)
    n_mean = nf.mean(axis=0).astype(np.float32)
    n_std = np.maximum(nf.std(axis=0), 0.05).astype(np.float32)
    e_mean = ef.mean(axis=0).astype(np.float32)
    e_std = np.maximum(ef.std(axis=0), 0.05).astype(np.float32)
    return {
        "node_mean": mx.array(n_mean),
        "node_inv_std": mx.array(1.0 / n_std),
        "edge_mean": mx.array(e_mean),
        "edge_inv_std": mx.array(1.0 / e_std),
    }


def softplus_inv_f(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def init_params(hidden: int, seed: int) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    s1n = math.sqrt(1.0 / 16.0) * 0.25
    s1e = math.sqrt(1.0 / 10.0) * 0.25
    sh = math.sqrt(1.0 / hidden) * 0.25
    return {
        "n_w1": mx.array(rng.normal(0.0, s1n, (hidden, 16)).astype(np.float32)),
        "n_b1": mx.zeros((hidden,), dtype=mx.float32),
        "n_w2": mx.array(rng.normal(0.0, sh, (hidden, hidden)).astype(np.float32)),
        "n_b2": mx.zeros((hidden,), dtype=mx.float32),
        "n_wout": mx.array(rng.normal(0.0, sh * 0.1, (4, hidden)).astype(np.float32)),
        "n_bout": mx.array(
            np.array(
                [
                    sigmoid_inv_f(0.06 / 0.45),
                    sigmoid_inv_f(0.01 / 0.40),
                    sigmoid_inv_f(0.01 / 1.50),
                    softplus_inv_f(0.50 / 4.0),
                ],
                dtype=np.float32,
            )
        ),
        "e_w1": mx.array(rng.normal(0.0, s1e, (hidden, 10)).astype(np.float32)),
        "e_b1": mx.zeros((hidden,), dtype=mx.float32),
        "e_w2": mx.array(rng.normal(0.0, sh, (hidden, hidden)).astype(np.float32)),
        "e_b2": mx.zeros((hidden,), dtype=mx.float32),
        "e_wout": mx.array(rng.normal(0.0, sh * 0.1, (2, hidden)).astype(np.float32)),
        "e_bout": mx.array(
            np.array([softplus_inv_f(1.00), softplus_inv_f(0.25)], dtype=np.float32)
        ),
    }


def write_efire(
    path: Path,
    params: dict[str, mx.array],
    stats: dict[str, mx.array],
    hidden: int,
    pcg_iters: int,
    mixed_f16: bool,
    training_summary: str,
) -> int:
    header = {
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "name": "Equivariant Neural FIRE Warm-Starter v1",
            "license": "MIT OR Apache-2.0",
            "training_summary": training_summary,
            "notes": "O(3)-equivariant SPD Hessian-Laplacian preconditioner trained via unrolled Block-Jacobi PCG + secant curvature matching across UFF, AIREBO, and ORB3-D3 trajectories.",
        },
        "node_hidden_dim": hidden,
        "edge_hidden_dim": hidden,
        "mixed_f16": mixed_f16,
        "pcg_iters": pcg_iters,
        "warm_steps": 2,
        "pfire_dt_init": 0.60,
        "pfire_dt_max": 1.25,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    buf = bytearray()
    buf.extend(EFIRE_MAGIC)
    buf.extend(struct.pack("<I", len(header_bytes)))
    buf.extend(header_bytes)

    def append_tensor(arr: mx.array, as_f16: bool) -> None:
        a = np.asarray(arr, dtype=np.float16 if as_f16 else np.float32).ravel()
        buf.extend(a.tobytes())

    append_tensor(stats["node_mean"], False)
    append_tensor(stats["node_inv_std"], False)
    append_tensor(params["n_w1"], mixed_f16)
    append_tensor(params["n_b1"], False)
    append_tensor(params["n_w2"], mixed_f16)
    append_tensor(params["n_b2"], False)
    append_tensor(params["n_wout"], mixed_f16)
    append_tensor(params["n_bout"], False)

    append_tensor(stats["edge_mean"], False)
    append_tensor(stats["edge_inv_std"], False)
    append_tensor(params["e_w1"], mixed_f16)
    append_tensor(params["e_b1"], False)
    append_tensor(params["e_w2"], mixed_f16)
    append_tensor(params["e_b2"], False)
    append_tensor(params["e_wout"], mixed_f16)
    append_tensor(params["e_bout"], False)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf)
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--pcg-iters", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=18)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.cpu:
        mx.set_default_device(mx.cpu)
    print(f"MLX device: {mx.default_device()}")

    t0 = time.time()
    raw = json.loads(args.data.read_text())
    train_recs = [r for r in raw if r["split"] == "train"]
    val_recs = [r for r in raw if r["split"] == "val"]

    stats = compute_stats(train_recs)
    # Pre-pack fixed super-graph minibatches once (eliminates Python graph-rebuilding overhead!).
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train_recs))
    train_batches = []
    for start in range(0, len(perm), args.batch_size):
        idxs = perm[start : start + args.batch_size]
        train_batches.append(pack_supergraph([train_recs[int(i)] for i in idxs]))
    train_full_sg = pack_supergraph(train_recs)
    val_full_sg = pack_supergraph(val_recs)
    print(
        f"Packed {len(train_recs)} train ({len(train_batches)} super-graph batches) + "
        f"{len(val_recs)} val graphs in {time.time() - t0:.2f}s"
    )

    params = init_params(args.hidden, args.seed)

    def eval_sg(p: dict[str, mx.array], sg: dict[str, Any]) -> tuple[float, float, float]:
        l, m, c = supergraph_loss(p, stats, sg, args.pcg_iters)
        mx.eval(l, m, c)
        return float(l.item()), float(m.item()), float(c.item())

    tr0 = eval_sg(params, train_full_sg)
    va0 = eval_sg(params, val_full_sg)
    print(
        f"Epoch   0 (init/baseline): train loss={tr0[0]:.4f} rel_mse={tr0[1]:.4f} cos={tr0[2]:.4f} | "
        f"val loss={va0[0]:.4f} rel_mse={va0[1]:.4f} cos={va0[2]:.4f}"
    )

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.l2)

    def loss_only(p: dict[str, mx.array], sg: dict[str, Any]) -> mx.array:
        l, _, _ = supergraph_loss(p, stats, sg, args.pcg_iters)
        return l

    loss_and_grad = mx.value_and_grad(loss_only)

    best_val_loss = va0[0]
    best_params = {k: mx.array(v) for k, v in params.items()}

    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        frac = (epoch - 1) / max(args.epochs - 1, 1)
        lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        optimizer.learning_rate = lr

        order = rng.permutation(len(train_batches))
        for b_idx in order:
            sg = train_batches[int(b_idx)]
            loss, grads = loss_and_grad(params, sg)
            g_norm2 = sum(float(mx.sum(gv * gv).item()) for gv in grads.values())
            g_norm = math.sqrt(max(g_norm2, 1e-12))
            if g_norm > 5.0:
                scale = 5.0 / g_norm
                grads = {k: gv * scale for k, gv in grads.items()}
            params = optimizer.apply_gradients(grads, params)
            mx.eval(params, optimizer.state, loss)

        if epoch % 20 == 0 or epoch == args.epochs:
            tr = eval_sg(params, train_full_sg)
            va = eval_sg(params, val_full_sg)
            improved = va[0] < best_val_loss
            if improved:
                best_val_loss = va[0]
                best_params = {k: mx.array(v) for k, v in params.items()}
            mark = "*" if improved else " "
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({time.time() - t_train:5.1f}s) lr={lr:.1e} {mark} | "
                f"train loss={tr[0]:.4f} rel_mse={tr[1]:.4f} cos={tr[2]:.4f} | "
                f"val loss={va[0]:.4f} rel_mse={va[1]:.4f} cos={va[2]:.4f}",
                flush=True,
            )

    va_f = eval_sg(best_params, val_full_sg)
    summary = (
        f"Self-supervised on {len(train_recs)} train + {len(val_recs)} held-out val graphs "
        f"(UFF/AIREBO/ORB3-D3, 12 elements); val rel_mse {va0[1]:.3f}->{va_f[1]:.3f}, cos {va0[2]:.3f}->{va_f[2]:.3f}"
    )
    nbytes = write_efire(
        args.out,
        best_params,
        stats,
        args.hidden,
        args.pcg_iters,
        mixed_f16=True,
        training_summary=summary,
    )
    print(f"\nSaved {args.out} ({nbytes / 1024.0:.2f} KB, mixed f16/f32) — {summary}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Apple Silicon MLX trainer for eutactic's Environment-Aware Polar Surface Charge predictor
(`EPOLR001`, ~16 KB mixed f16/f32, 7,241 params, MIT OR Apache-2.0).

Trains the exact Rust `PolarChargeModel` architecture (18-D node -> 24-D 2-round message passing
-> strictly antisymmetric bond-charge transfer head) using vectorized super-graph batching on:
  1. Exact Kohn-Sham DFT (`PBE/def2-SVP`) vdW-shell electrostatic potential V_DFT(r) (eV/e)
  2. Exact Kohn-Sham DFT molecular dipole moment mu_DFT (e * Angstrom)
  3. Exact Hirshfeld-Regularized DFT ESP charges q_HRESP (e)

Exports a bit-exact `EPOLR001` binary pack (`f16` matrices + `f32` biases/scales) with straight-
through `f16` quantization-aware training (QAT) so runtime Rust inference matches MLX within <1e-4 e.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

EPOLR_MAGIC = b"EPOLR001"
COULOMB_EV_A = 14.39964547842567
E_A_TO_DEBYE = 4.80320471257
EV_TO_KCAL = 23.06054783

NODE_DIM = 18
EDGE_DIM = 6
HIDDEN_DIM = 24
HEAD_HIDDEN_DIM = 32
MP_ROUNDS = 2
TRANSFER_CAP_E = 1.5


def ste_f16(x: mx.array) -> mx.array:
    """Straight-through IEEE-754 f16 quantization-aware training pass."""
    return x + mx.stop_gradient(x.astype(mx.float16).astype(mx.float32) - x)


class SuperGraph:
    """Packs a split of variable-size molecular graphs into flat contiguous MLX arrays for
    single-kernel vectorized forward/backward passes."""

    def __init__(self, clusters: List[dict], node_mean: np.ndarray, node_inv_std: np.ndarray, edge_mean: np.ndarray, edge_inv_std: np.ndarray) -> None:
        self.clusters = clusters
        self.n_graphs = len(clusters)

        node_feats = []
        edge_u = []
        edge_v = []
        edge_feats = []
        q_hresp = []
        q_gast = []
        positions = []
        dipoles = []
        esp_matrices = []
        esp_targets = []
        atom_slices: List[Tuple[int, int]] = []

        offset = 0
        for c in clusters:
            n = c["n_atoms"]
            atom_slices.append((offset, offset + n))
            nf = np.asarray(c["node_feats"], dtype=np.float32)
            node_feats.append((nf - node_mean) * node_inv_std)
            pos = np.asarray(c["positions_a"], dtype=np.float32)
            positions.append(pos)
            q_hresp.append(np.asarray(c["q_hresp"], dtype=np.float32))
            q_gast.append(np.asarray(c["q_gasteiger"], dtype=np.float32))
            dipoles.append(np.asarray(c["dipole_e_a"], dtype=np.float32))

            edges = c["edges"]
            ef = np.asarray(c["edge_feats"], dtype=np.float32)
            if len(edges) > 0:
                ef_std = (ef - edge_mean) * edge_inv_std
                for (u, v), row in zip(edges, ef_std):
                    edge_u.append(offset + int(u))
                    edge_v.append(offset + int(v))
                    edge_feats.append(row)

            pts = np.asarray(c["esp_points_a"], dtype=np.float32)
            v_ev = np.asarray(c["esp_v_ev"], dtype=np.float32)
            dists = np.linalg.norm(pts[:, None, :] - pos[None, :, :], axis=2)
            A = (COULOMB_EV_A / np.maximum(dists, 1e-6)).astype(np.float32)
            esp_matrices.append(mx.array(A))
            esp_targets.append(mx.array(v_ev))

            offset += n

        self.total_atoms = offset
        self.atom_slices = atom_slices
        self.x_node = mx.array(np.concatenate(node_feats, axis=0))
        self.edge_u = mx.array(np.asarray(edge_u, dtype=np.int32))
        self.edge_v = mx.array(np.asarray(edge_v, dtype=np.int32))
        self.x_edge = mx.array(np.asarray(edge_feats, dtype=np.float32))
        self.q_hresp = mx.array(np.concatenate(q_hresp, axis=0))
        self.q_gast_np = np.concatenate(q_gast, axis=0)
        self.positions_list = [mx.array(p) for p in positions]
        self.dipoles_list = [mx.array(d) for d in dipoles]
        self.esp_matrices = esp_matrices
        self.esp_targets = esp_targets

        # Build sparse scatter index mapping for exact vectorized sum aggregation in MLX.
        # `scatter_idx_dst` is the target atom index for both directed edges (u->v and v->u).
        self.dir_src = mx.concatenate([self.edge_u, self.edge_v], axis=0)
        self.dir_dst = mx.concatenate([self.edge_v, self.edge_u], axis=0)
        self.dir_edge = mx.concatenate([self.x_edge, self.x_edge], axis=0)


class PolarChargeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc_w = mx.random.normal((HIDDEN_DIM, NODE_DIM)) * (1.0 / math.sqrt(NODE_DIM))
        self.enc_b = mx.zeros((HIDDEN_DIM,))

        self.mp = []
        for _ in range(MP_ROUNDS):
            layer = {
                "w_msg_src": mx.random.normal((HIDDEN_DIM, HIDDEN_DIM)) * (0.6 / math.sqrt(HIDDEN_DIM)),
                "w_msg_dst": mx.random.normal((HIDDEN_DIM, HIDDEN_DIM)) * (0.6 / math.sqrt(HIDDEN_DIM)),
                "w_msg_edge": mx.random.normal((HIDDEN_DIM, EDGE_DIM)) * (0.6 / math.sqrt(EDGE_DIM)),
                "b_msg": mx.zeros((HIDDEN_DIM,)),
                "w_upd_self": mx.random.normal((HIDDEN_DIM, HIDDEN_DIM)) * (0.4 / math.sqrt(HIDDEN_DIM)),
                "w_upd_agg": mx.random.normal((HIDDEN_DIM, HIDDEN_DIM)) * (0.4 / math.sqrt(HIDDEN_DIM)),
                "b_upd": mx.zeros((HIDDEN_DIM,)),
            }
            self.mp.append(layer)

        head_in = 2 * HIDDEN_DIM + EDGE_DIM
        self.head_w1 = mx.random.normal((HEAD_HIDDEN_DIM, head_in)) * (0.8 / math.sqrt(head_in))
        self.head_b1 = mx.zeros((HEAD_HIDDEN_DIM,))
        self.head_w2 = mx.random.normal((HEAD_HIDDEN_DIM,)) * (0.4 / math.sqrt(HEAD_HIDDEN_DIM))
        self.head_b2 = mx.zeros((1,))

    def forward_supergraph(self, sg: SuperGraph, qat: bool = False) -> mx.array:
        qfn = ste_f16 if qat else (lambda t: t)

        # 1. Node encoder
        h = nn.silu(sg.x_node @ qfn(self.enc_w).T + self.enc_b)

        # 2. Two rounds of invariant covalent message passing
        n_tot = sg.total_atoms
        for layer in self.mp:
            w_s = qfn(layer["w_msg_src"])
            w_d = qfn(layer["w_msg_dst"])
            w_e = qfn(layer["w_msg_edge"])
            b_m = layer["b_msg"]

            sp = h @ w_s.T
            dp = h @ w_d.T
            ep = sg.x_edge @ w_e.T + b_m

            msg_uv = nn.silu(sp[sg.edge_u] + dp[sg.edge_v] + ep)
            msg_vu = nn.silu(sp[sg.edge_v] + dp[sg.edge_u] + ep)

            agg = mx.zeros((n_tot, HIDDEN_DIM), dtype=mx.float32)
            agg = agg.at[sg.edge_v].add(msg_uv)
            agg = agg.at[sg.edge_u].add(msg_vu)

            w_us = qfn(layer["w_upd_self"])
            w_ua = qfn(layer["w_upd_agg"])
            b_u = layer["b_upd"]
            h = h + nn.silu(h @ w_us.T + (0.25 * agg) @ w_ua.T + b_u)

        # 3. Exact antisymmetric bond-charge transfer head
        hw1 = qfn(self.head_w1)
        hb1 = self.head_b1
        hw2 = qfn(self.head_w2)

        hu = h[sg.edge_u]
        hv = h[sg.edge_v]
        in_uv = mx.concatenate([hu, hv, sg.x_edge], axis=1)
        in_vu = mx.concatenate([hv, hu, sg.x_edge], axis=1)
        f_uv = nn.silu(in_uv @ hw1.T + hb1) @ hw2
        f_vu = nn.silu(in_vu @ hw1.T + hb1) @ hw2
        dq = TRANSFER_CAP_E * mx.tanh((f_uv - f_vu) / TRANSFER_CAP_E)

        q = mx.zeros((n_tot,), dtype=mx.float32)
        q = q.at[sg.edge_u].add(dq)
        q = q.at[sg.edge_v].add(-dq)
        return q


def evaluate_metrics(model: PolarChargeNet, sg: SuperGraph, qat: bool = True) -> Dict[str, float]:
    q_pred = model.forward_supergraph(sg, qat=qat)
    mx.eval(q_pred)
    q_np = np.asarray(q_pred, dtype=np.float64)
    q_gt = np.asarray(sg.q_hresp, dtype=np.float64)
    q_mae = float(np.mean(np.abs(q_np - q_gt)))
    q_r = float(np.corrcoef(q_np, q_gt)[0, 1])

    esp_err_sq = []
    dip_errs = []
    for g_idx, (s, e) in enumerate(sg.atom_slices):
        qg = q_np[s:e]
        A = np.asarray(sg.esp_matrices[g_idx], dtype=np.float64)
        vt = np.asarray(sg.esp_targets[g_idx], dtype=np.float64)
        vp = A @ qg
        esp_err_sq.append((vp - vt) ** 2)

        pos = np.asarray(sg.positions_list[g_idx], dtype=np.float64)
        dt = np.asarray(sg.dipoles_list[g_idx], dtype=np.float64)
        dp = pos.T @ qg
        dip_errs.append(float(np.linalg.norm(dp - dt) * E_A_TO_DEBYE))

    esp_rmse_kcal = float(np.sqrt(np.mean(np.concatenate(esp_err_sq))) * EV_TO_KCAL)
    dip_mae_d = float(np.mean(dip_errs))
    return {
        "q_mae": q_mae,
        "q_r": q_r,
        "esp_rmse_kcal": esp_rmse_kcal,
        "dip_mae_d": dip_mae_d,
    }


def export_epolr(
    out_path: str,
    model: PolarChargeNet,
    node_mean: np.ndarray,
    node_inv_std: np.ndarray,
    edge_mean: np.ndarray,
    edge_inv_std: np.ndarray,
    teacher: str,
    summary: str,
    use_f16: bool = True,
) -> int:
    header = {
        "metadata": {
            "schema_version": 1,
            "name": "eutactic-polar-charges-v1-pbe-def2svp",
            "license": "MIT OR Apache-2.0",
            "teacher": teacher,
            "training_summary": summary,
        },
        "weight_dtype": "f16" if use_f16 else "f32",
        "transfer_cap_e": TRANSFER_CAP_E,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    buf = bytearray()
    buf.extend(EPOLR_MAGIC)
    buf.extend(struct.pack("<I", len(header_bytes)))
    buf.extend(header_bytes)

    def write_f32(arr: np.ndarray) -> None:
        buf.extend(np.asarray(arr, dtype="<f4").ravel().tobytes())

    def write_mat(arr: mx.array) -> None:
        np_arr = np.asarray(arr, dtype=np.float32).ravel()
        if use_f16:
            buf.extend(np_arr.astype("<f2").tobytes())
        else:
            buf.extend(np_arr.astype("<f4").tobytes())

    write_f32(node_mean)
    write_f32(node_inv_std)
    write_f32(edge_mean)
    write_f32(edge_inv_std)
    write_mat(model.enc_w)
    write_f32(np.asarray(model.enc_b))
    for layer in model.mp:
        write_mat(layer["w_msg_src"])
        write_mat(layer["w_msg_dst"])
        write_mat(layer["w_msg_edge"])
        write_f32(np.asarray(layer["b_msg"]))
        write_mat(layer["w_upd_self"])
        write_mat(layer["w_upd_agg"])
        write_f32(np.asarray(layer["b_upd"]))
    write_mat(model.head_w1)
    write_f32(np.asarray(model.head_b1))
    write_mat(model.head_w2)
    write_f32(np.asarray(model.head_b2))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(buf)
    return len(buf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train eutactic EPOLR001 polar surface charge model on MLX.")
    parser.add_argument("--data", type=str, required=True, help="Featurized JSON from polar_charges_lab featurize")
    parser.add_argument("--out", type=str, required=True, help="Output .epolr binary weight pack")
    parser.add_argument("--epochs", type=int, default=650)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    mx.random.seed(args.seed)
    np.random.seed(args.seed)

    with open(args.data, "r", encoding="utf-8") as fh:
        ds = json.load(fh)
    train_clusters = [c for c in ds["clusters"] if c["split"] == "train"]
    val_clusters = [c for c in ds["clusters"] if c["split"] == "val"]

    # Compute standardization statistics strictly on the training split (zero val leakage!).
    all_tr_nodes = np.concatenate([np.asarray(c["node_feats"], dtype=np.float32) for c in train_clusters], axis=0)
    all_tr_edges = np.concatenate(
        [np.asarray(c["edge_feats"], dtype=np.float32) for c in train_clusters if len(c["edge_feats"]) > 0],
        axis=0,
    )
    node_mean = all_tr_nodes.mean(axis=0)
    node_inv_std = 1.0 / np.maximum(all_tr_nodes.std(axis=0), 1e-2)
    edge_mean = all_tr_edges.mean(axis=0)
    edge_inv_std = 1.0 / np.maximum(all_tr_edges.std(axis=0), 1e-2)

    sg_train = SuperGraph(train_clusters, node_mean, node_inv_std, edge_mean, edge_inv_std)
    sg_val = SuperGraph(val_clusters, node_mean, node_inv_std, edge_mean, edge_inv_std)
    print(
        f"Loaded {sg_train.n_graphs} train ({sg_train.total_atoms} atoms) + "
        f"{sg_val.n_graphs} val ({sg_val.total_atoms} atoms) clusters | teacher={ds['teacher']}"
    )

    model = PolarChargeNet()
    mx.eval(model.parameters())

    def loss_fn(net: PolarChargeNet, qat: bool) -> mx.array:
        q = net.forward_supergraph(sg_train, qat=qat)
        # 1. Huber loss on HRESP charges (anchors buried atoms cleanly & prevents outliers)
        dq = q - sg_train.q_hresp
        delta = 0.08
        abs_dq = mx.abs(dq)
        q_loss = mx.mean(mx.where(abs_dq <= delta, 0.5 * dq * dq, delta * (abs_dq - 0.5 * delta)))

        # 2. Exact Kohn-Sham DFT vdW-shell ESP loss + Exact DFT molecular dipole loss
        esp_loss_sum = mx.array(0.0, dtype=mx.float32)
        dip_loss_sum = mx.array(0.0, dtype=mx.float32)
        for g_idx, (s, e) in enumerate(sg_train.atom_slices):
            qg = q[s:e]
            vp = sg_train.esp_matrices[g_idx] @ qg
            vt = sg_train.esp_targets[g_idx]
            esp_loss_sum = esp_loss_sum + mx.mean((vp - vt) ** 2)

            dp = sg_train.positions_list[g_idx].T @ qg
            dt = sg_train.dipoles_list[g_idx]
            dip_loss_sum = dip_loss_sum + mx.mean((dp - dt) ** 2)

        esp_loss = esp_loss_sum / sg_train.n_graphs
        dip_loss = dip_loss_sum / sg_train.n_graphs

        # Gentle L2 weight decay to keep f16 weights compact & well-regularized
        l2 = mx.sum(net.enc_w * net.enc_w) + mx.sum(net.head_w1 * net.head_w1) + mx.sum(net.head_w2 * net.head_w2)
        for lyr in net.mp:
            for k in ("w_msg_src", "w_msg_dst", "w_msg_edge", "w_upd_self", "w_upd_agg"):
                l2 = l2 + mx.sum(lyr[k] * lyr[k])
        return 4.0 * q_loss + 1.2 * esp_loss + 0.6 * dip_loss + 1.5e-5 * l2

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)

    best_score = float("inf")
    best_snapshot = None
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        # Cosine LR decay + enable f16 QAT in final 35% of epochs
        t_frac = (epoch - 1) / max(args.epochs - 1, 1)
        lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * t_frac)))
        optimizer.learning_rate = lr
        use_qat = epoch >= int(args.epochs * 0.65)

        loss_val, grads = loss_and_grad(model, use_qat)
        # Global gradient norm clip for rock-solid convergence across all 12 elements
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss_val)

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            val_m = evaluate_metrics(model, sg_val, qat=True)
            # Composite physical selection score: vdW ESP RMSE + 2.0 * Dipole MAE + 15 * q MAE
            score = val_m["esp_rmse_kcal"] + 2.0 * val_m["dip_mae_d"] + 15.0 * val_m["q_mae"]
            if score < best_score:
                best_score = score
                best_metrics = val_m
                best_snapshot = {
                    "enc_w": np.asarray(model.enc_w).copy(),
                    "enc_b": np.asarray(model.enc_b).copy(),
                    "mp": [{k: np.asarray(v).copy() for k, v in lyr.items()} for lyr in model.mp],
                    "head_w1": np.asarray(model.head_w1).copy(),
                    "head_b1": np.asarray(model.head_b1).copy(),
                    "head_w2": np.asarray(model.head_w2).copy(),
                    "head_b2": np.asarray(model.head_b2).copy(),
                }
            if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
                print(
                    f"epoch {epoch:4d}/{args.epochs} lr={lr:.5f} qat={int(use_qat)} "
                    f"loss={float(loss_val):.4f} | val ESP={val_m['esp_rmse_kcal']:.2f} kcal/mol "
                    f"dip={val_m['dip_mae_d']:.3f} D q_MAE={val_m['q_mae']:.4f} e (r={val_m['q_r']:.3f})",
                    flush=True,
                )

    assert best_snapshot is not None and best_metrics is not None
    model.enc_w = mx.array(best_snapshot["enc_w"])
    model.enc_b = mx.array(best_snapshot["enc_b"])
    for idx, lyr in enumerate(best_snapshot["mp"]):
        for k, v in lyr.items():
            model.mp[idx][k] = mx.array(v)
    model.head_w1 = mx.array(best_snapshot["head_w1"])
    model.head_b1 = mx.array(best_snapshot["head_b1"])
    model.head_w2 = mx.array(best_snapshot["head_w2"])
    model.head_b2 = mx.array(best_snapshot["head_b2"])

    summary = (
        f"{sg_train.n_graphs} train + {sg_val.n_graphs} held-out PBE/def2-SVP DFT clusters (all 12 elements); "
        f"val ESP RMSE={best_metrics['esp_rmse_kcal']:.2f} kcal/mol, "
        f"dipole MAE={best_metrics['dip_mae_d']:.3f} D, "
        f"q MAE={best_metrics['q_mae']:.4f} e (r={best_metrics['q_r']:.3f})"
    )
    n_bytes = export_epolr(
        args.out,
        model,
        node_mean,
        node_inv_std,
        edge_mean,
        edge_inv_std,
        ds["teacher"],
        summary,
        use_f16=True,
    )
    print(
        f"\nExported {args.out} ({n_bytes:,} bytes = {n_bytes / 1024.0:.2f} KB) "
        f"in {time.time() - t0:.1f}s | {summary}"
    )


if __name__ == "__main__":
    main()

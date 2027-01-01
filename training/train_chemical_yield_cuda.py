#!/usr/bin/env python3
"""
CUDA / PyTorch multi-task trainer and `EYIELD01` mixed `f16`/`f32` packer for the
`eutactic` Chemical Yield & Side-Reaction Risk DFM/CAM Predictor.

Trains a compact 80 -> 96 -> 64 -> 32 -> 6 SiLU MLP (`16,262` params, `~34 KB` packed `EYIELD01`)
on live `ORB-v3 + PBE-D3(BJ)` reactive mechanosynthesis trajectory outcomes recorded by
`crates/eutactic-cad/examples/yield_dataset_lab.rs`:
  - 3-class calibrated reaction verdict (`TransferSucceeded`, `TransferFailed`, `SideReaction | TipDamaged`)
  - Effective forward activation barrier `ΔE‡` (`eV`)
  - Peak tool-tip force `F_peak` (`nN`)
  - Freitas–Merkle per-step defect probability `log10(p_err)`

Includes straight-through `f16` Quantization-Aware Training (QAT) and post-hoc validation
temperature scaling for calibrated probabilities.

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

EYIELD_MAGIC = b"EYIELD01"
EYIELD_SCHEMA_VERSION = 1
FEATURE_DIM = 80
OUTPUT_DIM = 6
FORCE_SCALE_NN = 10.0


def fake_f16(w: torch.Tensor) -> torch.Tensor:
    """Straight-through IEEE-754 float16 quantization for QAT."""
    w_clamped = torch.clamp(w, -65504.0, 65504.0)
    w_q = w_clamped.to(torch.float16).to(w.dtype)
    return w + (w_q - w).detach()


class QatLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        bound = 1.0 / math.sqrt(max(in_features, 1))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor, quantize: bool = False) -> torch.Tensor:
        w = fake_f16(self.weight) if quantize else self.weight
        return F.linear(x, w, self.bias)


class ChemicalYieldNet(nn.Module):
    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        h1: int = 96,
        h2: int = 64,
        h3: int = 32,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.h1 = h1
        self.h2 = h2
        self.h3 = h3
        self.fc1 = QatLinear(feature_dim, h1)
        self.fc2 = QatLinear(h1, h2)
        self.fc3 = QatLinear(h2, h3)
        self.fc_out = QatLinear(h3, OUTPUT_DIM)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, quantize: bool = False) -> torch.Tensor:
        a1 = self.drop(F.silu(self.fc1(x, quantize=quantize)))
        a2 = self.drop(F.silu(self.fc2(a1, quantize=quantize)))
        a3 = self.drop(F.silu(self.fc3(a2, quantize=quantize)))
        return self.fc_out(a3, quantize=quantize)


def pack_eyield(
    model: ChemicalYieldNet,
    feat_mean: np.ndarray,
    feat_inv_std: np.ndarray,
    logit_temperature: float,
    teacher: str,
    version_tag: str,
    weights_f16: bool = True,
) -> bytes:
    header = {
        "schema_version": EYIELD_SCHEMA_VERSION,
        "version_tag": version_tag,
        "teacher": teacher,
        "license": "MIT OR Apache-2.0",
        "feature_dim": model.feature_dim,
        "hidden1": model.h1,
        "hidden2": model.h2,
        "hidden3": model.h3,
        "output_dim": OUTPUT_DIM,
        "weights_f16": weights_f16,
        "logit_temperature": float(logit_temperature),
        "force_scale_nn": float(FORCE_SCALE_NN),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    def enc_f32(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    def enc_w(arr: np.ndarray) -> bytes:
        if weights_f16:
            clipped = np.clip(arr, -65504.0, 65504.0)
            return np.ascontiguousarray(clipped, dtype="<f2").tobytes()
        return enc_f32(arr)

    parts = [
        EYIELD_MAGIC,
        struct.pack("<I", len(header_bytes)),
        header_bytes,
        enc_f32(feat_mean),
        enc_f32(feat_inv_std),
    ]
    for layer in (model.fc1, model.fc2, model.fc3, model.fc_out):
        w = layer.weight.detach().cpu().numpy()
        b = layer.bias.detach().cpu().numpy()
        parts.append(enc_w(w))
        parts.append(enc_f32(b))
    return b"".join(parts)


def load_dataset(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    teacher = "orb-v3-conservative-inf-omat + PBE-D3(BJ)"
    for path in sorted(data_dir.glob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("teacher"):
            teacher = str(obj["teacher"])
        split = obj.get("split", "train")
        recs = obj.get("records", [])
        if split == "val":
            val_recs.extend(recs)
        else:
            train_recs.extend(recs)
    if not train_recs:
        raise RuntimeError(f"No training records found in {data_dir}")
    if not val_recs:
        raise RuntimeError(f"No validation records found in {data_dir}")
    return train_recs, val_recs, teacher


def records_to_arrays(recs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    x = np.asarray([r["features"] for r in recs], dtype=np.float32)
    y_cls = np.asarray([int(r["verdict_class"]) for r in recs], dtype=np.int64)
    y_bar = np.asarray([float(r["barrier_ev"]) for r in recs], dtype=np.float32)
    y_f = np.asarray([float(r["peak_force_nn"]) for r in recs], dtype=np.float32)
    y_lp = np.asarray([float(r["log10_perr"]) for r in recs], dtype=np.float32)
    return {
        "x": x,
        "y_cls": y_cls,
        "y_bar": y_bar,
        "y_f": y_f,
        "y_lp": y_lp,
    }


def compute_standardization(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0).astype(np.float32)
    std = x_train.std(axis=0).astype(np.float32)
    inv_std = np.where(std < 1e-6, 0.0, 1.0 / np.maximum(std, 0.25)).astype(np.float32)
    return mean, inv_std


def normalize_x(x: np.ndarray, mean: np.ndarray, inv_std: np.ndarray) -> np.ndarray:
    return np.clip((x - mean) * inv_std, -12.0, 12.0).astype(np.float32)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(np.abs(diff) < 1e-12))
    return wins / float(len(pos) * len(neg))


def eval_metrics(
    model: ChemicalYieldNet,
    arrs: dict[str, np.ndarray],
    x_norm: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
    quantize: bool = True,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(x_norm).to(device)
        out = model(xt, quantize=quantize).cpu().numpy()
    logits = out[:, :3] / max(temperature, 0.05)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-30)

    pred_cls = probs.argmax(axis=1)
    y_cls = arrs["y_cls"]
    acc = float((pred_cls == y_cls).mean())
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_cls)), y_cls], 1e-12, 1.0))))
    auroc_ok = compute_auroc(probs[:, 0], (y_cls == 0).astype(np.int64))
    auroc_side = compute_auroc(probs[:, 2], (y_cls == 2).astype(np.int64))
    brier = float(np.mean((probs[:, 0] - (y_cls == 0).astype(np.float64)) ** 2))

    # 5-bin ECE
    ece = 0.0
    for b in range(5):
        lo, hi = b * 0.2, (b + 1) * 0.2 + (1e-6 if b == 4 else 0.0)
        mask = (probs[:, 0] >= lo) & (probs[:, 0] < hi)
        if np.any(mask):
            ece += float(mask.mean()) * abs(
                float(probs[mask, 0].mean()) - float((y_cls[mask] == 0).mean())
            )

    bar_pred = np.log1p(np.exp(np.clip(out[:, 3], -20.0, 20.0)))
    f_pred = np.log1p(np.exp(np.clip(out[:, 4], -20.0, 20.0))) * FORCE_SCALE_NN
    lp_pred = np.clip(out[:, 5], -15.0, 0.0)

    bar_mae = float(np.mean(np.abs(bar_pred - arrs["y_bar"])))
    f_mae = float(np.mean(np.abs(f_pred - arrs["y_f"])))
    lp_mae = float(np.mean(np.abs(lp_pred - arrs["y_lp"])))

    return {
        "acc": acc,
        "nll": nll,
        "auroc_ok": auroc_ok,
        "auroc_side": auroc_side,
        "brier": brier,
        "ece": ece,
        "bar_mae": bar_mae,
        "f_mae": f_mae,
        "lp_mae": lp_mae,
    }


def calibrate_temperature(
    model: ChemicalYieldNet,
    x_val_norm: np.ndarray,
    y_val_cls: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_val_norm).to(device), quantize=True).cpu().numpy()[:, :3]

    def nll_of_t(temp: float) -> float:
        scaled = logits / temp
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-30)
        return float(
            -np.mean(np.log(np.clip(probs[np.arange(len(y_val_cls)), y_val_cls], 1e-12, 1.0)))
        )

    res = minimize_scalar(nll_of_t, bounds=(0.35, 3.5), method="bounded")
    return float(res.x) if res.success and math.isfinite(res.x) else 1.0


def train_single_seed(
    seed: int,
    train_arr: dict[str, np.ndarray],
    val_arr: dict[str, np.ndarray],
    x_train_norm: np.ndarray,
    x_val_norm: np.ndarray,
    class_weights: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[ChemicalYieldNet, float, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ChemicalYieldNet(
        feature_dim=FEATURE_DIM,
        h1=args.h1,
        h2=args.h2,
        h3=args.h3,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    xt_all = torch.from_numpy(x_train_norm).to(device)
    yc_all = torch.from_numpy(train_arr["y_cls"]).to(device)
    yb_all = torch.from_numpy(train_arr["y_bar"]).to(device)
    yf_all = torch.from_numpy(train_arr["y_f"]).to(device)
    ylp_all = torch.from_numpy(train_arr["y_lp"]).to(device)

    n_train = len(x_train_norm)
    qat_start = int(args.epochs * 0.55)
    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        use_qat = epoch >= qat_start
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = xt_all[idx]
            if args.feat_noise > 0.0:
                xb = xb + torch.randn_like(xb) * args.feat_noise
            out = model(xb, quantize=use_qat)
            logits = out[:, :3]
            bar_pred = F.softplus(out[:, 3])
            f_pred = F.softplus(out[:, 4]) * FORCE_SCALE_NN
            lp_pred = torch.clamp(out[:, 5], -15.0, 0.0)

            loss_cls = F.cross_entropy(
                logits, yc_all[idx], weight=class_weights, label_smoothing=0.02
            )
            loss_bar = F.huber_loss(bar_pred, yb_all[idx], delta=0.35)
            loss_f = F.huber_loss(f_pred, yf_all[idx], delta=6.0) / 10.0
            loss_lp = F.huber_loss(lp_pred, ylp_all[idx], delta=0.80) / 3.0
            loss = 1.6 * loss_cls + 0.8 * loss_bar + 0.5 * loss_f + 0.6 * loss_lp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if epoch >= qat_start and (epoch % 10 == 0 or epoch == args.epochs):
            val_m = eval_metrics(model, val_arr, x_val_norm, device, temperature=1.0, quantize=True)
            # Composite validation selection score balancing calibrated NLL, barrier, force, and p_err.
            score = (
                1.5 * val_m["nll"]
                + 0.7 * val_m["bar_mae"]
                + 0.04 * val_m["f_mae"]
                + 0.25 * val_m["lp_mae"]
            )
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    temp = calibrate_temperature(model, x_val_norm, val_arr["y_cls"], device)
    final_m = eval_metrics(model, val_arr, x_val_norm, device, temperature=temp, quantize=True)
    return model, temp, final_m


def run_self_test() -> None:
    model = ChemicalYieldNet()
    mean = np.zeros(FEATURE_DIM, dtype=np.float32)
    inv_std = np.ones(FEATURE_DIM, dtype=np.float32)
    packed = pack_eyield(model, mean, inv_std, 1.15, "self-test", "v1", weights_f16=True)
    assert packed[:8] == EYIELD_MAGIC
    hdr_len = struct.unpack("<I", packed[8:12])[0]
    hdr = json.loads(packed[12 : 12 + hdr_len].decode("utf-8"))
    assert hdr["feature_dim"] == FEATURE_DIM
    assert hdr["output_dim"] == OUTPUT_DIM
    print(f"Self-test passed: EYIELD01 pack size = {len(packed) / 1024.0:.2f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and pack the EYIELD01 Chemical Yield & Side-Reaction Risk Predictor."
    )
    parser.add_argument("--self-test", action="store_true", help="Run packing self-test and exit")
    parser.add_argument("--data", type=Path, default=Path("training/data_yield"))
    parser.add_argument("--out", type=Path, default=Path("training/models/chemical_yield_v2.eyield"))
    parser.add_argument("--h1", type=int, default=96)
    parser.add_argument("--h2", type=int, default=64)
    parser.add_argument("--h3", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=360)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--dropout", type=float, default=0.14)
    parser.add_argument("--feat-noise", type=float, default=0.025)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--version-tag", type=str, default="v1")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    device = torch.device(args.device)
    train_recs, val_recs, teacher = load_dataset(args.data)
    train_arr = records_to_arrays(train_recs)
    val_arr = records_to_arrays(val_recs)

    mean, inv_std = compute_standardization(train_arr["x"])
    x_train_norm = normalize_x(train_arr["x"], mean, inv_std)
    x_val_norm = normalize_x(val_arr["x"], mean, inv_std)

    counts = np.bincount(train_arr["y_cls"], minlength=3).astype(np.float64)
    val_counts = np.bincount(val_arr["y_cls"], minlength=3).astype(np.int64)
    print(
        f"Loaded {len(train_recs)} train (cls={counts.astype(int).tolist()}) + "
        f"{len(val_recs)} unseen val (cls={val_counts.tolist()}) | teacher='{teacher}' | device={device}",
        flush=True,
    )
    # Mild inverse-sqrt class weighting (clamped to [1.0, 2.5]) to lift SideReaction recall
    # without distorting baseline calibration.
    inv_sqrt = np.where(counts > 0, np.sqrt(counts.max() / np.maximum(counts, 1.0)), 1.0)
    inv_sqrt = np.clip(inv_sqrt, 1.0, 2.5)
    class_weights = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)
    print(f"Class weights: {inv_sqrt.round(3).tolist()}", flush=True)

    best_model: ChemicalYieldNet | None = None
    best_temp = 1.0
    best_val_m: dict[str, float] | None = None
    best_rank = float("inf")

    for s_idx in range(args.seeds):
        seed = 20261231 + s_idx * 137
        model, temp, val_m = train_single_seed(
            seed, train_arr, val_arr, x_train_norm, x_val_norm, class_weights, args, device
        )
        rank = (
            1.4 * val_m["nll"]
            + 0.7 * val_m["bar_mae"]
            + 0.04 * val_m["f_mae"]
            + 0.25 * val_m["lp_mae"]
        )
        print(
            f"  [seed {s_idx+1}/{args.seeds}] T={temp:.3f} | val Acc={val_m['acc']*100:.1f}% "
            f"AUROC(ok)={val_m['auroc_ok']:.3f} AUROC(side)={val_m['auroc_side']:.3f} "
            f"ECE={val_m['ece']:.4f} Brier={val_m['brier']:.4f} | "
            f"dE‡={val_m['bar_mae']:.3f}eV F={val_m['f_mae']:.2f}nN lp={val_m['lp_mae']:.2f}",
            flush=True,
        )
        if rank < best_rank:
            best_rank = rank
            best_model = model
            best_temp = temp
            best_val_m = val_m

    assert best_model is not None and best_val_m is not None
    train_m = eval_metrics(
        best_model, train_arr, x_train_norm, device, temperature=best_temp, quantize=True
    )
    print("\nSelected best checkpoint:")
    print(
        f"  [train] Acc={train_m['acc']*100:.1f}% AUROC(ok)={train_m['auroc_ok']:.3f} "
        f"AUROC(side)={train_m['auroc_side']:.3f} ECE={train_m['ece']:.4f} "
        f"dE‡={train_m['bar_mae']:.3f}eV F={train_m['f_mae']:.2f}nN lp={train_m['lp_mae']:.2f}"
    )
    print(
        f"  [val  ] Acc={best_val_m['acc']*100:.1f}% AUROC(ok)={best_val_m['auroc_ok']:.3f} "
        f"AUROC(side)={best_val_m['auroc_side']:.3f} ECE={best_val_m['ece']:.4f} "
        f"dE‡={best_val_m['bar_mae']:.3f}eV F={best_val_m['f_mae']:.2f}nN lp={best_val_m['lp_mae']:.2f}"
    )

    packed = pack_eyield(
        best_model,
        mean,
        inv_std,
        logit_temperature=best_temp,
        teacher=teacher,
        version_tag=args.version_tag,
        weights_f16=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(packed)
    param_cnt = sum(p.numel() for p in best_model.parameters())
    print(
        f"Wrote {args.out} ({len(packed) / 1024.0:.2f} KB, {param_cnt:,} params, T={best_temp:.3f})"
    )


if __name__ == "__main__":
    main()

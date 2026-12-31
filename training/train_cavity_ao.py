#!/usr/bin/env python3
"""Self-supervised Apple Silicon MLX trainer for eutactic's Learned Multi-Bounce Cavity AO.

Trains a compact 16 -> 32 -> 16 -> 1 LeakyReLU(0.1) MLP (1,089 params) with f16 QAT on exact
multi-bounce ray-traced ground truth from `cavity_ao_lab generate`, and exports a ~2.7 KB
`ECAO0001` binary weight pack (`MIT OR Apache-2.0`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ECAO_MAGIC = b"ECAO0001"
AO_MIN = 0.10
AO_MAX = 1.00
LEAKY_SLOPE = 0.1


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n_train, n_val = struct.unpack_from("<II", raw, 0)
    arr = np.frombuffer(raw, dtype=np.float32, offset=8).reshape(n_train + n_val, 17)
    x_train = arr[:n_train, :16].copy()
    y_train = arr[:n_train, 16:17].copy()
    x_val = arr[n_train:, :16].copy()
    y_val = arr[n_train:, 16:17].copy()
    return x_train, y_train, x_val, y_val


def ste_f16(w: mx.array) -> mx.array:
    """Straight-through IEEE-754 float16 quantization-aware training."""
    wq = w.astype(mx.float16).astype(mx.float32)
    return w + mx.stop_gradient(wq - w)


class CavityAoMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(16, 32)
        self.l2 = nn.Linear(32, 16)
        self.l3 = nn.Linear(16, 1)

    def __call__(self, x: mx.array, qat: bool = False) -> mx.array:
        w1 = ste_f16(self.l1.weight) if qat else self.l1.weight
        w2 = ste_f16(self.l2.weight) if qat else self.l2.weight
        w3 = ste_f16(self.l3.weight) if qat else self.l3.weight
        h1 = nn.leaky_relu(x @ w1.T + self.l1.bias, negative_slope=LEAKY_SLOPE)
        h2 = nn.leaky_relu(h1 @ w2.T + self.l2.bias, negative_slope=LEAKY_SLOPE)
        logit = h2 @ w3.T + self.l3.bias
        return AO_MIN + (AO_MAX - AO_MIN) * mx.sigmoid(logit)


def export_ecao(model: CavityAoMlp, out_path: Path, summary: str) -> None:
    w1 = np.array(model.l1.weight, dtype=np.float32).reshape(32 * 16)
    b1 = np.array(model.l1.bias, dtype=np.float32).reshape(32)
    w2 = np.array(model.l2.weight, dtype=np.float32).reshape(16 * 32)
    b2 = np.array(model.l2.bias, dtype=np.float32).reshape(16)
    w3 = np.array(model.l3.weight, dtype=np.float32).reshape(16)
    b3 = np.array(model.l3.bias, dtype=np.float32).reshape(1)

    header = {
        "schema_version": 1,
        "architecture": "cavity_ao_mlp_16_32_16_1_v1",
        "license": "MIT OR Apache-2.0",
        "in_dim": 16,
        "h1_dim": 32,
        "h2_dim": 16,
        "leaky_relu_slope": LEAKY_SLOPE,
        "ao_min": AO_MIN,
        "ao_max": AO_MAX,
        "weight_dtype": "f16",
        "training_summary": summary,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    payload = bytearray()
    payload.extend(ECAO_MAGIC)
    payload.extend(struct.pack("<I", len(header_bytes)))
    payload.extend(header_bytes)
    for mat in (w1, w2, w3):
        payload.extend(mat.astype("<f2").tobytes())
    for vec in (b1, b2, b3):
        payload.extend(vec.astype("<f4").tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    print(f"Exported {out_path} ({len(payload)} bytes = {len(payload) / 1024.0:.2f} KB)")


def eval_metrics(model: CavityAoMlp, x: mx.array, y: mx.array, qat: bool = True) -> tuple[float, float, float]:
    pred = model(x, qat=qat)
    diff = pred - y
    mae = float(mx.mean(mx.abs(diff)).item())
    rmse = float(mx.sqrt(mx.mean(diff * diff)).item())
    p_np = np.array(pred, dtype=np.float64).ravel()
    y_np = np.array(y, dtype=np.float64).ravel()
    r = float(np.corrcoef(p_np, y_np)[0, 1])
    return mae, rmse, r


def main() -> None:
    parser = argparse.ArgumentParser(description="Train eutactic Neural Multi-Bounce Cavity AO (MLX)")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    x_tr_np, y_tr_np, x_va_np, y_va_np = load_dataset(args.data)
    print(f"Loaded dataset: train={len(x_tr_np)}, held-out val={len(x_va_np)}")
    x_va = mx.array(x_va_np)
    y_va = mx.array(y_va_np)

    model = CavityAoMlp()
    mx.eval(model.parameters())
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=5e-4)

    def loss_fn(m: CavityAoMlp, xb: mx.array, yb: mx.array, qat: bool) -> mx.array:
        pred = m(xb, qat=qat)
        diff = pred - yb
        # Smooth L1 + MSE hybrid emphasizes crisp dark cavities while preserving smooth gradients.
        l1 = mx.mean(mx.abs(diff))
        l2 = mx.mean(diff * diff)
        return 0.65 * l1 + 0.35 * l2

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    t0 = time.perf_counter()
    n_train = len(x_tr_np)
    best_mae = 1e9
    best_state = None
    qat_start = int(args.epochs * 0.78)

    for epoch in range(1, args.epochs + 1):
        qat = epoch >= qat_start
        # Cosine LR decay
        frac = (epoch - 1) / max(args.epochs - 1, 1)
        lr = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        optimizer.learning_rate = lr

        perm = np.random.permutation(n_train)
        noise = np.random.normal(0.0, 0.004, size=x_tr_np.shape).astype(np.float32)
        x_shuf = mx.array(np.clip(x_tr_np[perm] + noise, 0.0, 1.5))
        y_shuf = mx.array(y_tr_np[perm])

        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            loss, grads = loss_and_grad(model, xb, yb, qat)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)

        if epoch == 1 or epoch % 5 == 0 or epoch >= qat_start:
            val_mae, val_rmse, val_r = eval_metrics(model, x_va, y_va, qat=True)
            if val_mae < best_mae:
                best_mae = val_mae
                best_state = {
                    "l1_w": np.array(model.l1.weight),
                    "l1_b": np.array(model.l1.bias),
                    "l2_w": np.array(model.l2.weight),
                    "l2_b": np.array(model.l2.bias),
                    "l3_w": np.array(model.l3.weight),
                    "l3_b": np.array(model.l3.bias),
                }
            if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
                print(
                    f"epoch {epoch:3d}/{args.epochs} (qat={int(qat)}, lr={lr:.4g}) "
                    f"val_mae={val_mae:.4f} val_rmse={val_rmse:.4f} val_r={val_r:.4f}"
                )

    if best_state is not None:
        model.l1.weight = mx.array(best_state["l1_w"])
        model.l1.bias = mx.array(best_state["l1_b"])
        model.l2.weight = mx.array(best_state["l2_w"])
        model.l2.bias = mx.array(best_state["l2_b"])
        model.l3.weight = mx.array(best_state["l3_w"])
        model.l3.bias = mx.array(best_state["l3_b"])
        mx.eval(model.parameters())

    tr_mae, tr_rmse, tr_r = eval_metrics(model, mx.array(x_tr_np), mx.array(y_tr_np), qat=True)
    va_mae, va_rmse, va_r = eval_metrics(model, x_va, y_va, qat=True)
    elapsed = time.perf_counter() - t0
    summary = (
        f"Self-supervised 3-bounce neutral-albedo RT ({len(x_tr_np)} train / {len(x_va_np)} unseen val); "
        f"f16 QAT held-out MAE={va_mae:.4f}, RMSE={va_rmse:.4f}, r={va_r:.4f}"
    )
    print(f"Done in {elapsed:.1f}s | train MAE={tr_mae:.4f} r={tr_r:.4f} | unseen val MAE={va_mae:.4f} RMSE={va_rmse:.4f} r={va_r:.4f}")
    export_ecao(model, args.out, summary)


if __name__ == "__main__":
    main()

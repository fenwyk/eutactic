#!/usr/bin/env python3
"""Fit and embed compact Spectral Mahalanobis epistemic OOD guards into EREACT01 and EYIELD01 packs.

Appends strictly O(3)- and permutation-invariant low-rank + isotropic residual Mahalanobis
statistics into existing `.ereact` and `.eyield` binary packs without altering any model weights,
energies, forces, or predictions. Idempotent: re-running replaces any existing `ood_guard` suffix.

Usage:
  training/.venv/bin/python training/fit_ood_guards.py \
      --ereact training/models/reactive_mechanosynth_chge_v2.ereact \
      --ereact-data training/data_hybrid_dft/distill_r2 training/data_hybrid_dft/dagger_distill_r2 \
                    training/data_hybrid_dft/full training/data_hybrid_dft/dagger_r1 \
                    training/data_hybrid_dft/bulk_nd training/data_hybrid_dft/motifs_i \
      --eyield training/models/chemical_yield_v2.eyield \
      --eyield-data training/data_yield_v2_thyb
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from train_chemical_yield_cuda import (  # noqa: E402
    EYIELD_MAGIC,
    FEATURE_DIM,
    load_dataset as load_yield_dataset,
    normalize_x,
    records_to_arrays,
)
from train_reactive_mechanosynth_cuda import (  # noqa: E402
    D_ENV,
    D_S2,
    R_CUT_ENV,
    R_CUT_S2,
    S,
    SPECIES_MAP,
    ReactiveAceTorch,
    build_directed_edges_np,
    load_ereact_into_model,
)


def fit_spectral_mahalanobis(
    x: np.ndarray, rank: int, eps: float
) -> dict[str, Any]:
    """Fit rank-r PCA + isotropic residual inverse-covariance metric on standardized features."""
    x64 = np.asarray(x, dtype=np.float64)
    n, d = x64.shape
    r = min(rank, d)
    mean = x64.mean(axis=0)
    xc = x64 - mean
    cov = (xc.T @ xc) / max(n - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    basis = eigvecs[:, :r].T.copy()  # [r, d]
    inv_eigvals = 1.0 / (eigvals[:r] + eps)
    res_var = float(np.mean(eigvals[r:])) if d > r else 0.0
    inv_res_var = 1.0 / (res_var + eps)

    # Evaluate using the exact f16-quantized basis that Rust will load so thresholds match bit-for-bit.
    basis_q = basis.astype(np.float16).astype(np.float64)
    mean_q = mean.astype(np.float32).astype(np.float64)
    inv_eig_q = inv_eigvals.astype(np.float32).astype(np.float64)
    inv_res_q = float(np.float32(inv_res_var))

    dists = eval_spectral_mahalanobis(x64, mean_q, basis_q, inv_eig_q, inv_res_q)
    return {
        "rank": r,
        "mean": mean.astype(np.float32),
        "basis": basis.astype(np.float32),
        "inv_eigvals": inv_eigvals.astype(np.float32),
        "inv_residual_var": float(inv_res_var),
        "dists": dists,
        "p50": float(np.percentile(dists, 50.0)),
        "p95": float(np.percentile(dists, 95.0)),
        "p99": float(np.percentile(dists, 99.0)),
        "p999": float(np.percentile(dists, 99.9)),
    }


def eval_spectral_mahalanobis(
    x: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
    inv_eigvals: np.ndarray,
    inv_res_var: float,
) -> np.ndarray:
    xc = x - mean[None, :]
    proj = xc @ basis.T
    norm2 = np.sum(xc * xc, axis=1)
    proj2 = np.sum(proj * proj, axis=1)
    res2 = np.maximum(norm2 - proj2, 0.0)
    d2 = np.sum((proj * proj) * inv_eigvals[None, :], axis=1) + res2 * inv_res_var
    return np.sqrt(np.maximum(d2, 0.0) / float(x.shape[1]))


def make_c3v_h_ge_me3_samples() -> list[tuple[list[str], np.ndarray]]:
    """Generate clean + thermally rattled C3v H-Ge(CH3)3 H-donation tooltip poses for manifold coverage."""
    sin_t = math.sqrt(8.0) / 3.0
    cos_t = 1.0 / 3.0
    base_el = ["H", "Ge"]
    base_pos = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.53]]
    for leg_k in range(3):
        la = leg_k * 2.0 * math.pi / 3.0
        ug = np.array([sin_t * math.cos(la), sin_t * math.sin(la), cos_t])
        ap = np.array([0.0, 0.0, 1.53]) + ug * 1.95
        base_el.append("C")
        base_pos.append(ap.tolist())
        p1 = np.array([-cos_t * math.cos(la), -cos_t * math.sin(la), sin_t])
        p2 = np.array([-math.sin(la), math.cos(la), 0.0])
        for k in range(3):
            a = k * 2.0 * math.pi / 3.0 + math.pi / 3.0
            uch = ug * cos_t + (p1 * math.cos(a) + p2 * math.sin(a)) * sin_t
            base_el.append("H")
            base_pos.append((ap + uch * 1.09).tolist())
    base_arr = np.array(base_pos, dtype=np.float64)
    rng = np.random.default_rng(20270101)
    out = [(base_el, base_arr)]
    for _ in range(18):
        out.append((base_el, base_arr + rng.normal(0.0, 0.04, size=base_arr.shape)))
    # Also include slightly stretched Ge-H transfer poses (1.53 -> 2.15 A)
    for dh in [0.15, 0.30, 0.45, 0.60]:
        p = base_arr.copy()
        p[0, 2] -= dh
        out.append((base_el, p))
    return out


def strip_ereact_base_payload(raw: bytes) -> tuple[dict[str, Any], bytes]:
    """Read an EREACT01 pack and return (header_without_ood, base_weight_payload_bytes)."""
    if len(raw) < 12 or raw[:8] != b"EREACT01":
        raise ValueError("Invalid EREACT01 magic header")
    hdr_len = struct.unpack("<I", raw[8:12])[0]
    hdr = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
    payload = raw[12 + hdr_len :]
    old_ood = hdr.pop("ood_guard", None)
    if old_ood is not None:
        s = len(hdr["species"])
        k0, k1, k2 = int(hdr["k0"]), int(hdr["k1"]), int(hdr["k2"])
        c_msg = int(hdr["msg_dim"])
        d2 = k0 + k1 * (k1 + 1) // 2 + k2 * (k2 + 1) // 2 + min(k1, k2) + c_msg
        r_old = int(old_ood["rank"])
        w_bytes = 2 if hdr.get("weight_dtype", "f16") == "f16" else 4
        per_sp = d2 * 4 + r_old * 4 + 3 * 4 + r_old * d2 * w_bytes
        ood_bytes = s * per_sp
        if len(payload) < ood_bytes:
            raise ValueError("Corrupt EREACT01 payload length for existing ood_guard")
        payload = payload[: len(payload) - ood_bytes]
    return hdr, payload


def fit_ereact_ood(
    ereact_path: Path,
    data_dirs: list[Path],
    rank: int,
    device_str: str,
) -> None:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    raw = ereact_path.read_bytes()
    hdr, base_payload = strip_ereact_base_payload(raw)
    mixed_f16 = hdr.get("weight_dtype", "f16") == "f16"

    # Load model weights (strip ood first by writing base buffer to temp or loading cleanly).
    tmp_path = ereact_path.with_suffix(".tmp_base_ereact")
    try:
        tmp_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        tmp_path.write_bytes(b"EREACT01" + struct.pack("<I", len(tmp_hdr)) + tmp_hdr + base_payload)
        model = ReactiveAceTorch(np.zeros((S, D_ENV)), np.ones((S, D_ENV))).to(device)
        load_ereact_into_model(tmp_path, model, device)
        model.eval()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    @torch.no_grad()
    def extract_z2(elems: list[str], pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp = np.array([SPECIES_MAP[e] for e in elems], dtype=np.int64)
        esrc, edst, _ = build_directed_edges_np(pos, R_CUT_ENV)
        ssrc, sdst, _ = build_directed_edges_np(pos, R_CUT_S2)
        pt = torch.tensor(pos, dtype=torch.float32, device=device)
        spt = torch.tensor(sp, dtype=torch.long, device=device)
        g2 = model.compute_stage2_desc(
            pt,
            spt,
            torch.tensor(esrc, dtype=torch.long, device=device),
            torch.tensor(edst, dtype=torch.long, device=device),
            torch.tensor(ssrc, dtype=torch.long, device=device),
            torch.tensor(sdst, dtype=torch.long, device=device),
            qat=False,
        )
        z2 = (g2 - model.s2_mean[spt]) * model.s2_inv_std[spt]
        return sp, z2.cpu().numpy()

    tr_z2: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
    va_frames: list[tuple[str, np.ndarray, np.ndarray]] = []
    for ddir in data_dirs:
        if not ddir.is_dir():
            print(f"  [skip missing] {ddir}")
            continue
        for p in sorted(ddir.glob("*.json")):
            if "pair_scan" in p.stem or "rattle" in p.stem:
                continue
            ds = json.loads(p.read_text(encoding="utf-8"))
            elems = ds["elements"]
            frames = ds["frames"]
            is_val = ds.get("split") == "val" or "val_" in p.stem
            stride = 1 if len(frames) <= 30 else 3
            for fr in frames[::stride]:
                pos = np.array(fr["positions"], dtype=np.float64)
                sp, z2 = extract_z2(elems, pos)
                if is_val:
                    va_frames.append((p.stem, sp, z2))
                else:
                    for s_id in range(S):
                        mk = sp == s_id
                        if mk.any():
                            tr_z2[s_id].append(z2[mk])

    # Include C3v H-Ge(CH3)3 poses in the manifold fit so the upgraded Ge H-donation tooltip is in-domain.
    for elems, pos in make_c3v_h_ge_me3_samples():
        sp, z2 = extract_z2(elems, pos)
        for s_id in range(S):
            mk = sp == s_id
            if mk.any():
                tr_z2[s_id].append(z2[mk])

    per_species = []
    for s_id in range(S):
        X = np.concatenate(tr_z2[s_id], axis=0)
        eps = 0.10 if s_id == 2 else 0.02
        stats = fit_spectral_mahalanobis(X, rank=rank, eps=eps)
        per_species.append(stats)
        print(
            f"  [EREACT01 sp={s_id}] N={len(X):6d} | p50={stats['p50']:.4f} "
            f"p99={stats['p99']:.4f} p99.9={stats['p999']:.4f}"
        )

    # Calibrated thresholds:
    # - Dual-channel: flags whole-structure shift (mean_i d_i/p50) OR single-atom outlier (max_i d_i/p99.9).
    warn_mean_ratio = 1.90
    ood_mean_ratio = 2.50
    warn_atom_ratio = 1.15
    ood_atom_ratio = 1.50

    if va_frames:
        by_ds: dict[str, tuple[float, float]] = {}
        for name, sp, z2 in va_frames:
            rel50, rel999 = [], []
            for s_id in range(S):
                mk = sp == s_id
                if mk.any():
                    st = per_species[s_id]
                    bq = st["basis"].astype(np.float16).astype(np.float64) if mixed_f16 else st["basis"].astype(np.float64)
                    d = eval_spectral_mahalanobis(
                        z2[mk].astype(np.float64),
                        st["mean"].astype(np.float64),
                        bq,
                        st["inv_eigvals"].astype(np.float64),
                        float(np.float32(st["inv_residual_var"])),
                    )
                    rel50.append(d / st["p50"])
                    rel999.append(d / st["p999"])
            m50 = float(np.mean(np.concatenate(rel50)))
            x999 = float(np.max(np.concatenate(rel999)))
            pm, px = by_ds.get(name, (0.0, 0.0))
            by_ds[name] = (max(pm, m50), max(px, x999))
        print("  Held-out VAL check (mean/p50 vs warn=1.90/ood=2.50, max/p99.9 vs warn=1.15/ood=1.50):")
        for n, (m50, x999) in sorted(by_ds.items()):
            print(f"    {n:<28} mean/p50={m50:5.2f} | max/p99.9={x999:5.2f}")

    hdr["ood_guard"] = {
        "rank": int(rank),
        "warn_mean_ratio": float(warn_mean_ratio),
        "ood_mean_ratio": float(ood_mean_ratio),
        "warn_atom_ratio": float(warn_atom_ratio),
        "ood_atom_ratio": float(ood_atom_ratio),
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")

    def to_f32(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    def to_w(arr: np.ndarray) -> bytes:
        if mixed_f16:
            return np.ascontiguousarray(arr, dtype="<f2").tobytes()
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    out = bytearray()
    out.extend(b"EREACT01")
    out.extend(struct.pack("<I", len(hdr_bytes)))
    out.extend(hdr_bytes)
    out.extend(base_payload)
    for st in per_species:
        assert st["mean"].shape == (D_S2,)
        assert st["basis"].shape == (rank, D_S2)
        out.extend(to_f32(st["mean"]))
        out.extend(to_f32(st["inv_eigvals"]))
        out.extend(
            struct.pack(
                "<fff",
                float(st["inv_residual_var"]),
                float(st["p50"]),
                float(st["p999"]),
            )
        )
        out.extend(to_w(st["basis"]))

    ereact_path.write_bytes(bytes(out))
    print(
        f"Updated {ereact_path} with Spectral Mahalanobis OOD guard "
        f"(rank={rank}, {len(base_payload)/1024:.2f} -> {len(out)/1024:.2f} KB, "
        f"+{(len(out)-len(base_payload)-12-len(hdr_bytes))/1024:.2f} KB payload)."
    )


def strip_eyield_base_payload(raw: bytes) -> tuple[dict[str, Any], bytes, np.ndarray, np.ndarray]:
    """Read an EYIELD01 pack and return (meta_without_ood, base_payload, feat_mean, feat_inv_std)."""
    if len(raw) < 12 or raw[:8] != EYIELD_MAGIC:
        raise ValueError("Invalid EYIELD01 magic header")
    hdr_len = struct.unpack("<I", raw[8:12])[0]
    meta = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
    payload = raw[12 + hdr_len :]
    old_ood = meta.pop("ood_guard", None)
    d = int(meta["feature_dim"])
    use_f16 = bool(meta.get("weights_f16", True))
    if old_ood is not None:
        r_old = int(old_ood["rank"])
        w_bytes = 2 if use_f16 else 4
        ood_bytes = d * 4 + r_old * 4 + r_old * d * w_bytes
        if len(payload) < ood_bytes:
            raise ValueError("Corrupt EYIELD01 payload length for existing ood_guard")
        payload = payload[: len(payload) - ood_bytes]
    feat_mean = np.frombuffer(payload[: d * 4], dtype="<f4").copy()
    feat_inv_std = np.frombuffer(payload[d * 4 : d * 8], dtype="<f4").copy()
    return meta, payload, feat_mean, feat_inv_std


def fit_eyield_ood(eyield_path: Path, data_dir: Path, rank: int) -> None:
    raw = eyield_path.read_bytes()
    meta, base_payload, feat_mean, feat_inv_std = strip_eyield_base_payload(raw)
    use_f16 = bool(meta.get("weights_f16", True))

    tr_recs, va_recs, _ = load_yield_dataset(data_dir)
    x_tr = records_to_arrays(tr_recs)["x"]
    x_va = records_to_arrays(va_recs)["x"]
    z_tr = normalize_x(x_tr, feat_mean, feat_inv_std)
    z_va = normalize_x(x_va, feat_mean, feat_inv_std)

    stats = fit_spectral_mahalanobis(z_tr, rank=rank, eps=0.50)
    bq = stats["basis"].astype(np.float16).astype(np.float64) if use_f16 else stats["basis"].astype(np.float64)
    d_va = eval_spectral_mahalanobis(
        z_va.astype(np.float64),
        stats["mean"].astype(np.float64),
        bq,
        stats["inv_eigvals"].astype(np.float64),
        float(np.float32(stats["inv_residual_var"])),
    )

    warn_threshold = 1.65
    ood_threshold = 2.25
    print(
        f"  [EYIELD01] N_tr={len(z_tr)} | tr p50={stats['p50']:.3f} p99={stats['p99']:.3f} | "
        f"val med={np.median(d_va):.3f} p95={np.percentile(d_va, 95):.3f} max={d_va.max():.3f} | "
        f"thresholds warn={warn_threshold:.2f} ood={ood_threshold:.2f}"
    )

    meta["ood_guard"] = {
        "rank": int(rank),
        "warn_threshold": float(warn_threshold),
        "ood_threshold": float(ood_threshold),
        "inv_residual_var": float(stats["inv_residual_var"]),
    }
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    def to_f32(arr: np.ndarray) -> bytes:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    def to_w(arr: np.ndarray) -> bytes:
        if use_f16:
            return np.ascontiguousarray(arr, dtype="<f2").tobytes()
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()

    assert stats["mean"].shape == (FEATURE_DIM,)
    assert stats["basis"].shape == (rank, FEATURE_DIM)
    out = bytearray()
    out.extend(EYIELD_MAGIC)
    out.extend(struct.pack("<I", len(hdr_bytes)))
    out.extend(hdr_bytes)
    out.extend(base_payload)
    out.extend(to_f32(stats["mean"]))
    out.extend(to_f32(stats["inv_eigvals"]))
    out.extend(to_w(stats["basis"]))

    eyield_path.write_bytes(bytes(out))
    print(
        f"Updated {eyield_path} with Spectral Mahalanobis OOD guard "
        f"(rank={rank}, {len(out)/1024:.2f} KB)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and embed epistemic OOD guards into EREACT01/EYIELD01 packs.")
    parser.add_argument("--ereact", type=Path, default=None)
    parser.add_argument("--ereact-data", type=Path, nargs="*", default=[])
    parser.add_argument("--ereact-rank", type=int, default=8)
    parser.add_argument("--eyield", type=Path, default=None)
    parser.add_argument("--eyield-data", type=Path, default=None)
    parser.add_argument("--eyield-rank", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.ereact is not None:
        if not args.ereact_data:
            raise SystemExit("--ereact requires --ereact-data directories")
        fit_ereact_ood(args.ereact, args.ereact_data, args.ereact_rank, args.device)
    if args.eyield is not None:
        if args.eyield_data is None:
            raise SystemExit("--eyield requires --eyield-data directory")
        fit_eyield_ood(args.eyield, args.eyield_data, args.eyield_rank)


if __name__ == "__main__":
    main()

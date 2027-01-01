#!/usr/bin/env python3
"""Reproducible head-to-head benchmark scorecard runner for `eutactic`.

Measures pure-Rust throughput, physical parity gates, FIRE warm-start speedups,
reactive mechanosynthesis acceptance, advisory chemical-yield speed, multibody
Atomic Contact step latency, preset DRC audit, and exact embedded weight-pack
byte/gzip footprints on the local machine.

Optional `--with-orb3` also benchmarks `orb-v3-conservative-inf-omat + PBE-D3(BJ)`
on CUDA and/or CPU if `training/.venv` (or active Python) has `orb_models` installed.

Usage:
  python3 training/run_benchmark_scorecard.py
  python3 training/run_benchmark_scorecard.py --json /tmp/eutactic_scorecard.json
  training/.venv/bin/python training/run_benchmark_scorecard.py --with-orb3
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "training" / "models"


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> tuple[int, str, float]:
    env = os.environ.copy()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = time.perf_counter() - t0
    return proc.returncode, proc.stdout, dt


def measure_weight_packs() -> dict[str, Any]:
    packs = []
    tot_raw = 0
    tot_gz = 0
    if MODELS_DIR.is_dir():
        for p in sorted(MODELS_DIR.iterdir()):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            gz = gzip.compress(raw, compresslevel=9)
            tot_raw += len(raw)
            tot_gz += len(gz)
            packs.append(
                {
                    "file": p.name,
                    "raw_bytes": len(raw),
                    "raw_kb": round(len(raw) / 1024.0, 2),
                    "gz_bytes": len(gz),
                    "gz_kb": round(len(gz) / 1024.0, 2),
                }
            )
    return {
        "count": len(packs),
        "total_raw_bytes": tot_raw,
        "total_raw_kb": round(tot_raw / 1024.0, 2),
        "total_gz_bytes": tot_gz,
        "total_gz_kb": round(tot_gz / 1024.0, 2),
        "packs": packs,
    }


def detect_hardware() -> dict[str, str]:
    hw = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": platform.processor() or "unknown",
        "gpu": "none detected",
    }
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                hw["cpu"] = line.split(":", 1)[1].strip()
                break
    rc, out, _ = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    )
    if rc == 0 and out.strip():
        hw["gpu"] = out.strip().splitlines()[0].strip()
    return hw


def parse_reactive_bench(out: str) -> dict[str, Any]:
    res: dict[str, Any] = {"passed": "Overall Functional Acceptance Scorecard: ALL PASSED" in out}
    m = re.search(r"Throughput \((\d+) atoms\):\s*([\d.]+) ms/eval \(([\d.]+) µs/atom\)", out)
    if m:
        res["atoms"] = int(m.group(1))
        res["ms_per_eval"] = float(m.group(2))
        res["us_per_atom"] = float(m.group(3))
    m2 = re.search(r"M10 Ge 5-stroke growth:\s*(\d+) -> (\d+) atoms, DRC errors = (\d+), wall = ([\d.]+)s", out)
    if m2:
        res["m10_atoms_before"] = int(m2.group(1))
        res["m10_atoms_after"] = int(m2.group(2))
        res["m10_drc_errors"] = int(m2.group(3))
        res["m10_wall_s"] = float(m2.group(4))
    return res


def parse_physics_gates(out: str) -> list[dict[str, Any]]:
    rows = []
    pat = re.compile(
        r"\[THROUGHPUT\]\s+(.+?)\s+atoms=(\d+)\s+pairs=(\d+).*?1stLaw=([0-9.eE+-]+)\s+([\d.]+) us/step"
    )
    for line in out.splitlines():
        m = pat.search(line)
        if m:
            rows.append(
                {
                    "scenario": m.group(1).strip(),
                    "atoms": int(m.group(2)),
                    "pairs": int(m.group(3)),
                    "first_law": m.group(4),
                    "us_per_step": float(m.group(5)),
                }
            )
    return rows


def run_machine_benchmarks(bin_path: Path) -> list[dict[str, Any]]:
    rows = []
    for preset in ["sleeve-bearing", "heteroatomic-bearing", "orthogonal-gears", "planetary-reducer"]:
        rc, out, _ = run_cmd(
            [str(bin_path), "machine", "--preset", preset, "--steps", "400", "--dt-fs", "5.0", "--json"]
        )
        if rc != 0:
            rows.append({"preset": preset, "error": out.strip()[-200:]})
            continue
        data = json.loads(out)
        telem = data["telemetry"]
        steps = max(int(telem["step_count"]), 1)
        wall_ms = float(data["wall_ms"])
        rows.append(
            {
                "preset": preset,
                "atoms": int(data["atoms"]),
                "potential": telem["contact_potential_kind"],
                "steps": steps,
                "wall_ms": round(wall_ms, 2),
                "us_per_step": round(wall_ms * 1000.0 / steps, 1),
                "steps_per_sec": round(steps * 1000.0 / max(wall_ms, 1e-6), 0),
                "first_law": telem["first_law_residual"],
                "passed": bool(data["passed"]),
            }
        )
    return rows


def run_factory_and_cam(bin_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rc, txt, _ = run_cmd([str(bin_path), "cam", "--target", "stepped-anvil", "--json"])
    if rc == 0:
        d = json.loads(txt)
        out["cam_stepped_anvil"] = {
            "seed_atoms": d["seed_atoms"],
            "target_atoms": d["target_atoms"],
            "total_steps": d["total_steps"],
            "advisory_yield_pct": round(d["advisory_expected_yield"] * 100.0, 2)
            if d.get("advisory_expected_yield") is not None
            else None,
            "raster_yield_pct": round(d["advisory_raster_baseline_yield"] * 100.0, 2)
            if d.get("advisory_raster_baseline_yield") is not None
            else None,
            "ood_steps": d.get("advisory_ood_steps", 0),
            "compile_ms": round(float(d["compile_ms"]), 1),
        }
    rc, txt, _ = run_cmd(
        [str(bin_path), "factory", "--target", "diamond-rod", "--backend", "neural", "--json"]
    )
    if rc == 0:
        d = json.loads(txt)
        out["factory_diamond_rod"] = {
            "seed_atoms": d["seed_atoms"],
            "final_atoms": d["final_atoms"],
            "live_steps": d["live_reactive_steps"],
            "cached_steps": d["cached_motif_steps"],
            "cache_hit_pct": round(d["cache_hit_rate"] * 100.0, 1),
            "defects": d["defect_count"],
            "final_drc_errors": d["final_drc_errors"],
            "ood_status": (d.get("ood_report") or {}).get("status", "none"),
            "wall_ms": round(float(d["wall_ms"]), 0),
        }
    return out


def run_optional_orb3() -> dict[str, Any]:
    import numpy as np
    import torch
    from ase import Atoms

    sys.path.insert(0, str(ROOT / "training"))
    from label_orb3_d3 import build_teacher_calculator, find_cached_orb_weights

    # Build a representative 141-atom C/H diamond (100) + ethynyl cluster if no cached JSON is passed.
    rng = np.random.default_rng(42)
    a = 3.567
    pts = []
    elems = []
    basis = [
        (0.0, 0.0, 0.0), (0.25, 0.25, 0.25),
        (0.0, 0.5, 0.5), (0.25, 0.75, 0.75),
        (0.5, 0.0, 0.5), (0.75, 0.25, 0.75),
        (0.5, 0.5, 0.0), (0.75, 0.75, 0.25),
    ]
    for ix in range(3):
        for iy in range(3):
            for iz in range(2):
                for bx, by, bz in basis:
                    pts.append([(ix + bx) * a, (iy + by) * a, (iz + bz) * a])
                    elems.append("C")
    pos = np.array(pts[:141], dtype=np.float64) + rng.normal(0.0, 0.02, size=(141, 3))
    elems = elems[:141]

    wp = find_cached_orb_weights()
    ckpt_mb = round(Path(wp).stat().st_size / (1024 * 1024), 2) if wp and Path(wp).exists() else None
    results: dict[str, Any] = {"ckpt_mb": ckpt_mb, "atoms": len(elems), "devices": {}}

    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    for dev in devices:
        calc = build_teacher_calculator(dev)
        orb_calc = getattr(calc, "orb", None) or (calc.calcs[0] if hasattr(calc, "calcs") else calc)
        model = getattr(orb_calc, "model", None)
        if model is not None:
            results["params"] = int(sum(p.numel() for p in model.parameters()))
        atoms = Atoms(symbols=elems, positions=pos.copy(), pbc=False)
        atoms.calc = calc
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            atoms.positions += 1e-4
            _ = atoms.get_forces()
        if dev == "cuda":
            torch.cuda.synchronize()
        n_iters = 20 if dev == "cuda" else 5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            atoms.positions += 1e-5
            _ = atoms.get_forces()
        if dev == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if dev == "cuda" else 0.0
        results["devices"][dev] = {
            "ms_per_eval": round(ms, 2),
            "us_per_atom": round(ms * 1000.0 / len(elems), 1),
            "peak_vram_mib": vram,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible eutactic head-to-head benchmark scorecard.")
    parser.add_argument("--with-orb3", action="store_true", help="Also benchmark ORB-v3 + PBE-D3(BJ) via Python/PyTorch.")
    parser.add_argument("--skip-fire", action="store_true", help="Skip the 8-preset FIRE warm-start comparison.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON results.")
    args = parser.parse_args()

    print("=== eutactic Reproducible Benchmark Scorecard ===")
    hw = detect_hardware()
    print(f"Hardware: {hw['cpu']} | GPU: {hw['gpu']} | OS: {hw['os']} ({hw['arch']})")

    weights = measure_weight_packs()
    print(
        f"Embedded Weights: {weights['count']} packs = {weights['total_raw_kb']:.2f} KB raw "
        f"({weights['total_gz_kb']:.2f} KB gzipped)"
    )

    print("\n[1/5] Building release eutactic CLI & examples...")
    rc, out, dt = run_cmd(
        [
            "cargo", "build", "--release", "-p", "eutactic-cad",
            "--bin", "eutactic",
            "--example", "reactive_mechanosynth_lab",
            "--example", "fire_warmstart_lab",
        ]
    )
    if rc != 0:
        print(out)
        raise SystemExit("cargo build --release failed")
    print(f"  Built in {dt:.1f}s")

    bin_path = ROOT / "target" / "release" / "eutactic"
    react_bin = ROOT / "target" / "release" / "examples" / "reactive_mechanosynth_lab"
    fire_bin = ROOT / "target" / "release" / "examples" / "fire_warmstart_lab"

    print("\n[2/5] Reactive mechanosynthesis specialist (EREACT01 v2)...")
    rc, out, _ = run_cmd([str(react_bin), "benchmark", str(MODELS_DIR / "reactive_mechanosynth_chge_v2.ereact")])
    reactive = parse_reactive_bench(out)
    print(f"  EREACT01 v2: {reactive}")

    print("\n[3/5] Multibody Atomic Contact & release physics gates...")
    machines = run_machine_benchmarks(bin_path)
    for row in machines:
        print(
            f"  {row['preset']:<22} {row.get('atoms', 0):6d} at | "
            f"{row.get('us_per_step', 0):6.1f} us/step ({row.get('steps_per_sec', 0):.0f} steps/s) | "
            f"1stLaw={row.get('first_law', 0):.2e}"
        )

    rc, out, _ = run_cmd(
        ["cargo", "test", "--release", "-p", "eutactic-phys", "--test", "physics_gates", "--", "--ignored", "--nocapture"]
    )
    gates = parse_physics_gates(out)
    for g in gates:
        print(
            f"  [gate] {g['scenario']:<34} {g['atoms']:5d} at | "
            f"{g['us_per_step']:6.1f} us/step | 1stLaw={g['first_law']}"
        )

    print("\n[4/5] Atomic CAM (EYIELD01 v2) & M12 Offline Neural Factory...")
    cam_factory = run_factory_and_cam(bin_path)
    print(f"  CAM SteppedAnvil:    {cam_factory.get('cam_stepped_anvil')}")
    print(f"  Factory DiamondRod:  {cam_factory.get('factory_diamond_rod')}")

    fire_summary = None
    if not args.skip_fire:
        print("\n[5/5] Equivariant FIRE Warm-Starter (EFIRE001) 8-preset benchmark...")
        rc, out, _ = run_cmd([str(fire_bin), "benchmark", str(MODELS_DIR / "fire_warmstart_v1.efire")])
        for line in out.splitlines():
            if "TOTAL steps:" in line or "diamond-100-seed" in line or "telescoping-strut (UFF)" in line:
                print(f"  {line}")
        fire_summary = [ln for ln in out.splitlines() if "TOTAL steps:" in ln]

    orb3_res = None
    if args.with_orb3:
        print("\n[Optional] Benchmarking ORB-v3 + PBE-D3(BJ)...")
        orb3_res = run_optional_orb3()
        print(f"  ORB-v3: {orb3_res}")

    payload = {
        "hardware": hw,
        "weights": weights,
        "reactive_ereact_v2": reactive,
        "machines": machines,
        "physics_gates": gates,
        "cam_and_factory": cam_factory,
        "fire_summary": fire_summary,
        "orb3_optional": orb3_res,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved scorecard JSON to {args.json}")


if __name__ == "__main__":
    main()

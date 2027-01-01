#!/usr/bin/env python3
"""
Compute exact Δ-teacher targets:
    ΔE(R) = E_{UKS wB97M-D3(BJ)/def2-SVP}(R) - E_{ORB-v3 + PBE-D3(BJ)}(R)
    ΔF(R) = F_{UKS wB97M-D3(BJ)/def2-SVP}(R) - F_{ORB-v3 + PBE-D3(BJ)}(R)
across all labeled UKS wB97M-D3(BJ) datasets so we can train a smooth, ultra-accurate
Δ-hybrid-DFT correction model `Δ_hyb(R)` and build the fast hybrid teacher
`T_hyb(R) = ORB-v3(R) + Δ_hyb(R)` for full-subbox distillation into `EREACT01 v2`.

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from label_orb3_d3 import build_teacher_calculator


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute UKS wB97M-D3(BJ) - ORB-v3 delta datasets.")
    parser.add_argument("--dft-dirs", nargs="+", required=True, help="Directories with UKS wB97M-D3(BJ) JSONs")
    parser.add_argument("--out", required=True, help="Output directory for Δ-target JSONs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="float32-high")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    calc = build_teacher_calculator(device=args.device, precision=args.precision)
    print(f"Loaded ORB-v3 + PBE-D3(BJ) in {time.perf_counter() - t0:.1f} s.", flush=True)

    files: list[Path] = []
    for d in args.dft_dirs:
        files.extend(sorted(Path(p) for p in glob.glob(str(Path(d) / "*.json"))))

    n_train, n_val = 0, 0
    val_df_all, val_df_act = [], []
    for fpath in files:
        ds = json.loads(fpath.read_text(encoding="utf-8"))
        if "elements" not in ds or "frames" not in ds:
            continue
        elems = ds["elements"]
        act = set(ds.get("active_indices", range(len(elems))))
        out_frames = []
        for fr in ds["frames"]:
            pos = np.asarray(fr["positions"], dtype=np.float64)
            e_dft = float(fr["energy_ev"])
            f_dft = np.asarray(fr["forces_ev_a"], dtype=np.float64)

            atoms = Atoms(symbols=elems, positions=pos, cell=np.diag([35.0, 35.0, 35.0]), pbc=[False, False, False])
            atoms.calc = calc
            e_orb = float(atoms.get_potential_energy())
            f_orb = np.asarray(atoms.get_forces(), dtype=np.float64)

            de = e_dft - e_orb
            df = f_dft - f_orb
            # Guard against extreme spin-contaminated / unphysical outliers
            if float(np.max(np.linalg.norm(df, axis=-1))) > 15.0 and "pair_scan" not in ds["name"]:
                continue

            out_frames.append(
                {
                    "tag": fr["tag"],
                    "positions": fr["positions"],
                    "energy_ev": float(de),
                    "forces_ev_a": np.round(df, 7).tolist(),
                    "energy_dft_ev": e_dft,
                    "energy_orb_ev": e_orb,
                }
            )
            if ds.get("split") == "val":
                val_df_all.append(float(np.mean(np.abs(df))) * 1000.0)
                if act:
                    val_df_act.append(float(np.mean(np.abs(df[list(act)]))) * 1000.0)

        if not out_frames:
            continue
        out_ds = {
            "name": ds["name"],
            "split": ds.get("split", "train"),
            "teacher": "delta(UKS wB97M-D3(BJ)/def2-SVP - ORB-v3+PBE-D3(BJ))",
            "elements": elems,
            "active_indices": ds.get("active_indices", list(range(len(elems)))),
            "frames": out_frames,
        }
        (out_dir / f"{ds['name']}.json").write_text(json.dumps(out_ds), encoding="utf-8")
        if out_ds["split"] == "val":
            n_val += len(out_frames)
        else:
            n_train += len(out_frames)

    print(
        f"Exported {n_train} train + {n_val} val Δ-hybrid-DFT frames -> {out_dir} in {time.perf_counter() - t0:.1f} s | "
        f"raw val |ΔF_all|={np.mean(val_df_all):.1f} meV/Å, |ΔF_act|={np.mean(val_df_act):.1f} meV/Å",
        flush=True,
    )


if __name__ == "__main__":
    main()

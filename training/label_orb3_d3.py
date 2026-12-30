#!/usr/bin/env python3
"""
Generate DFT-grade (`orb-v3-conservative-inf-omat` + analytical PBE-D3(BJ) via `AlchemiDFTD3`)
thermalized MD, elastic strain, and two-part sliding PMF labels on NVIDIA CUDA for `eutactic`.

Teacher provenance:
  - `orb-v3-conservative-inf-omat` (Apache-2.0, trained on CC-BY-4.0 OMat24)
  - Analytical PBE-D3(BJ) dispersion (`AlchemiDFTD3` / `nvalchemiops`)

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import BFGS
from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.inference.d3_model import AlchemiDFTD3, D3SumModel

TEACHER_LABEL = "orb-v3-conservative-inf-omat + PBE-D3(BJ)"


def find_cached_orb_weights() -> str | None:
    """Locate the locally cached orb-v3-conservative-inf-omat checkpoint to skip network ETag checks."""
    cache_dir = Path.home() / ".cache" / "cached_path"
    if not cache_dir.exists():
        return None
    for meta in cache_dir.glob("*.json"):
        try:
            with open(meta, "r", encoding="utf-8") as f:
                info = json.load(f)
            if "orb-v3-conservative-inf-omat-20250404.ckpt" in str(info.get("resource", "")):
                ckpt = meta.with_suffix("")
                if ckpt.exists():
                    return str(ckpt)
        except Exception:
            continue
    return None


def build_teacher_calculator(device: str = "cuda", precision: str = "float32-high") -> ORBCalculator:
    cached = find_cached_orb_weights()
    if cached is not None:
        print(f"Using cached ORB-v3 checkpoint: {cached}", flush=True)
        orbff, adapter = pretrained.orb_v3_conservative_inf_omat(
            weights_path=cached, device=device, precision=precision
        )
    else:
        orbff, adapter = pretrained.orb_v3_conservative_inf_omat(device=device, precision=precision)
    d3 = AlchemiDFTD3(functional="PBE", damping="BJ").to(device)
    sum_model = D3SumModel(orbff, d3)
    return ORBCalculator(sum_model, atoms_adapter=adapter, device=device)


def eval_single(calc: ORBCalculator, symbols: list[str], positions: np.ndarray) -> tuple[float, np.ndarray]:
    atoms = Atoms(symbols=symbols, positions=positions, pbc=[False, False, False])
    atoms.calc = calc
    e = float(atoms.get_potential_energy())
    f = np.asarray(atoms.get_forces(), dtype=np.float64)
    return e, f


def relax_structure(
    calc: ORBCalculator, symbols: list[str], positions: np.ndarray, max_steps: int = 60, fmax: float = 0.025
) -> tuple[np.ndarray, float, np.ndarray]:
    atoms = Atoms(symbols=symbols, positions=positions.copy(), pbc=[False, False, False])
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    e = float(atoms.get_potential_energy())
    f = np.asarray(atoms.get_forces(), dtype=np.float64)
    return pos, e, f


def sample_langevin_md(
    calc: ORBCalculator,
    symbols: list[str],
    start_pos: np.ndarray,
    temp_k: float,
    n_frames: int,
    eq_steps: int,
    stride: int,
    seed: int,
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    rng = np.random.default_rng(seed)
    atoms = Atoms(symbols=symbols, positions=start_pos.copy(), pbc=[False, False, False])
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)
    dyn = Langevin(
        atoms,
        timestep=0.5 * units.fs,
        temperature_K=temp_k,
        friction=0.02 / units.fs,
        rng=rng,
    )
    dyn.run(eq_steps)
    out = []
    for _ in range(n_frames):
        dyn.run(stride)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces(), dtype=np.float64)
        out.append((pos, e, f))
    return out


def deform_bulk(
    base: np.ndarray, scale: np.ndarray, shear_xy: float, shear_xz: float, rattle_sigma: float, rng: np.random.Generator
) -> np.ndarray:
    c = np.mean(base, axis=0, keepdims=True)
    rel = base - c
    out = np.empty_like(rel)
    out[:, 0] = rel[:, 0] * scale[0] + shear_xy * rel[:, 1] + shear_xz * rel[:, 2]
    out[:, 1] = rel[:, 1] * scale[1]
    out[:, 2] = rel[:, 2] * scale[2]
    if rattle_sigma > 0.0:
        out += rng.normal(0.0, rattle_sigma, size=out.shape)
    return c + out


def deform_cnt(
    base: np.ndarray,
    axial: float,
    rx: float,
    ry: float,
    twist_rad_a: float,
    rattle_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    c = np.mean(base, axis=0, keepdims=True)
    rel = base - c
    z = rel[:, 2] * axial
    ang = twist_rad_a * z
    ca, sa = np.cos(ang), np.sin(ang)
    x0 = rel[:, 0] * rx
    y0 = rel[:, 1] * ry
    out = np.stack([ca * x0 - sa * y0, sa * x0 + ca * y0, z], axis=-1)
    if rattle_sigma > 0.0:
        out += rng.normal(0.0, rattle_sigma, size=out.shape)
    return c + out


def label_single_part(calc: ORBCalculator, tmpl: dict, rng: np.random.Generator) -> dict:
    name = tmpl["name"]
    split = tmpl["split"]
    kind = tmpl["kind"]
    symbols = tmpl["elements"]
    part_ids = tmpl["part_ids"]
    pos0 = np.asarray(tmpl["positions"], dtype=np.float64)

    t0 = time.perf_counter()
    eq_pos, eq_e, eq_f = relax_structure(calc, symbols, pos0, max_steps=60, fmax=0.025)
    md300 = sample_langevin_md(calc, symbols, eq_pos, 300.0, n_frames=28, eq_steps=120, stride=15, seed=int(rng.integers(1, 100000)))
    md600 = sample_langevin_md(calc, symbols, eq_pos, 600.0, n_frames=28, eq_steps=120, stride=15, seed=int(rng.integers(1, 100000)))

    frames = []
    frames.append(
        {
            "tag": "eq_teacher",
            "positions": eq_pos.tolist(),
            "teacher_energy_ev": eq_e,
            "teacher_forces_ev_a": eq_f.tolist(),
        }
    )
    for k, (p, e, f) in enumerate(md300):
        frames.append({"tag": f"md300_{k:02d}", "positions": p.tolist(), "teacher_energy_ev": e, "teacher_forces_ev_a": f.tolist()})
    for k, (p, e, f) in enumerate(md600):
        frames.append({"tag": f"md600_{k:02d}", "positions": p.tolist(), "teacher_energy_ev": e, "teacher_forces_ev_a": f.tolist()})

    # Clean elastic strains + symmetric +/- curvature probes to match exact DFT elastic moduli!
    strain_specs = []
    if kind == "cnt":
        for eps in (-0.03, -0.015, 0.015, 0.03):
            strain_specs.append((f"curv_ax_{eps:+.3f}", deform_cnt(eq_pos, 1.0 + eps, 1.0, 1.0, 0.0, 0.0, rng)))
        for eps in (-0.025, 0.025):
            strain_specs.append((f"curv_rad_{eps:+.3f}", deform_cnt(eq_pos, 1.0, 1.0 + eps, 1.0 - eps, 0.0, 0.0, rng)))
        for tw in (-0.015, 0.015):
            strain_specs.append((f"curv_tw_{tw:+.3f}", deform_cnt(eq_pos, 1.0, 1.0, 1.0, tw, 0.0, rng)))
        for k in range(20):
            ax = float(rng.uniform(0.955, 1.045))
            rx = float(rng.uniform(0.96, 1.04))
            ry = float(rng.uniform(0.96, 1.04))
            tw = float(rng.uniform(-0.02, 0.02))
            sig = 0.0 if k < 6 else 0.012
            strain_specs.append((f"strain_{k:02d}", deform_cnt(eq_pos, ax, rx, ry, tw, sig, rng)))
    else:
        for eps in (-0.035, -0.018, 0.018, 0.035):
            strain_specs.append((f"curv_vol_{eps:+.3f}", deform_bulk(eq_pos, np.full(3, 1.0 + eps), 0.0, 0.0, 0.0, rng)))
        for eps in (-0.03, 0.03):
            strain_specs.append((f"curv_shxy_{eps:+.3f}", deform_bulk(eq_pos, np.ones(3), eps, 0.0, 0.0, rng)))
            strain_specs.append((f"curv_shxz_{eps:+.3f}", deform_bulk(eq_pos, np.ones(3), 0.0, eps, 0.0, rng)))
        for k in range(20):
            sc = np.full(3, rng.uniform(0.955, 1.045)) if k < 6 else rng.uniform(0.96, 1.04, size=3)
            sxy = 0.0 if k < 6 else float(rng.uniform(-0.04, 0.04))
            sxz = 0.0 if k < 6 else float(rng.uniform(-0.04, 0.04))
            sig = 0.0 if k < 6 else 0.012
            strain_specs.append((f"strain_{k:02d}", deform_bulk(eq_pos, sc, sxy, sxz, sig, rng)))

    for tag, p in strain_specs:
        e, f = eval_single(calc, symbols, p)
        frames.append({"tag": tag, "positions": p.tolist(), "teacher_energy_ev": e, "teacher_forces_ev_a": f.tolist()})

    dt = time.perf_counter() - t0
    print(f"  [{split:5}] {name:<25} {len(symbols):>3} atoms × {len(frames):>3} frames ({dt:5.1f} s)", flush=True)
    return {
        "name": name,
        "split": split,
        "teacher": TEACHER_LABEL,
        "elements": symbols,
        "part_ids": part_ids,
        "frames": frames,
    }


def ortho_tangent_basis(normal: np.ndarray, pmf_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = normal / np.linalg.norm(normal)
    t1 = pmf_dir - np.dot(pmf_dir, n) * n
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    t2 = t2 / np.linalg.norm(t2)
    return t1, t2


def label_two_part(calc: ORBCalculator, tmpl: dict, rng: np.random.Generator) -> dict:
    name = tmpl["name"]
    split = tmpl["split"]
    symbols = tmpl["elements"]
    part_ids = np.asarray(tmpl["part_ids"], dtype=np.int32)
    pos0 = np.asarray(tmpl["positions"], dtype=np.float64)
    slide_axis = np.asarray(tmpl["slide_axis"], dtype=np.float64)
    slide_axis = slide_axis / np.linalg.norm(slide_axis)
    pmf_dir = np.asarray(tmpl["pmf_dir"], dtype=np.float64)
    t1, t2 = ortho_tangent_basis(slide_axis, pmf_dir)
    pmf_span = float(tmpl["pmf_span"])
    base_gap = float(tmpl["base_gap"])

    idx_a = np.nonzero(part_ids == 0)[0]
    idx_b = np.nonzero(part_ids != 0)[0]
    sym_a = [symbols[i] for i in idx_a]
    sym_b = [symbols[i] for i in idx_b]

    t0 = time.perf_counter()
    # Relax and sample 300 K MD on each part in isolation, caching exact iso energies/forces!
    eq_a, ea_eq, fa_eq = relax_structure(calc, sym_a, pos0[idx_a], max_steps=60, fmax=0.025)
    eq_b, eb_eq, fb_eq = relax_structure(calc, sym_b, pos0[idx_b], max_steps=60, fmax=0.025)

    md_a = sample_langevin_md(calc, sym_a, eq_a, 300.0, n_frames=22, eq_steps=100, stride=15, seed=int(rng.integers(1, 100000)))
    md_b = sample_langevin_md(calc, sym_b, eq_b, 300.0, n_frames=22, eq_steps=100, stride=15, seed=int(rng.integers(1, 100000)))

    # Align Part B so its surface sits at `gap = 0` relative to Part A along `slide_axis`.
    proj_a_max = float(np.max(eq_a @ slide_axis))
    proj_b_min = float(np.min(eq_b @ slide_axis))
    zero_gap_shift = (proj_a_max - proj_b_min) * slide_axis

    def assemble(pa: np.ndarray, pb: np.ndarray, shift_b: np.ndarray) -> np.ndarray:
        pos = np.empty_like(pos0)
        pos[idx_a] = pa
        pos[idx_b] = pb + shift_b[None, :]
        return pos

    frames = []

    # 1. Clean 20-step PMF slip curve at `base_gap` (rigid parts -> exact iso reuse!)
    n_pmf = 20
    for step in range(n_pmf):
        s1 = (step / float(n_pmf)) * pmf_span
        shift = zero_gap_shift + base_gap * slide_axis + s1 * t1
        pos = assemble(eq_a, eq_b, shift)
        e, f = eval_single(calc, symbols, pos)
        frames.append(
            {
                "tag": f"pmf_slip_{step:02d}",
                "positions": pos.tolist(),
                "teacher_energy_ev": e,
                "teacher_forces_ev_a": f.tolist(),
                "teacher_iso_a_energy_ev": ea_eq,
                "teacher_iso_a_forces_ev_a": fa_eq.tolist(),
                "teacher_iso_b_energy_ev": eb_eq,
                "teacher_iso_b_forces_ev_a": fb_eq.tolist(),
            }
        )

    # 2. Clean clearance + 2D slip grid (32 frames: repulsive wall -> vdW minimum -> long-range tail)
    for k in range(32):
        gap = float(rng.uniform(max(2.15, base_gap - 0.45), base_gap + 2.6))
        s1 = float(rng.uniform(-0.5 * pmf_span, 0.5 * pmf_span))
        s2 = float(rng.uniform(-1.8, 1.8))
        shift = zero_gap_shift + gap * slide_axis + s1 * t1 + s2 * t2
        pos = assemble(eq_a, eq_b, shift)
        e, f = eval_single(calc, symbols, pos)
        frames.append(
            {
                "tag": f"clean_slide_{k:02d}",
                "positions": pos.tolist(),
                "teacher_energy_ev": e,
                "teacher_forces_ev_a": f.tolist(),
                "teacher_iso_a_energy_ev": ea_eq,
                "teacher_iso_a_forces_ev_a": fa_eq.tolist(),
                "teacher_iso_b_energy_ev": eb_eq,
                "teacher_iso_b_forces_ev_a": fb_eq.tolist(),
            }
        )

    # 2b. Direct short-range Pauli repulsive-wall compression sweeps for training templates
    #     (prevents linear RBF extrapolation artifacts below equilibrium vdW clearance).
    if split == "train":
        min_wall_gap = max(1.65, base_gap - 0.95)
        wall_gaps = np.linspace(min_wall_gap, max(min_wall_gap + 0.35, base_gap - 0.15), 10)
        for k, gap in enumerate(wall_gaps):
            s1 = float(rng.uniform(-0.5 * pmf_span, 0.5 * pmf_span))
            s2 = float(rng.uniform(-1.2, 1.2))
            shift = zero_gap_shift + float(gap) * slide_axis + s1 * t1 + s2 * t2
            pos = assemble(eq_a, eq_b, shift)
            e, f = eval_single(calc, symbols, pos)
            frames.append(
                {
                    "tag": f"wall_push_{k:02d}",
                    "positions": pos.tolist(),
                    "teacher_energy_ev": e,
                    "teacher_forces_ev_a": f.tolist(),
                    "teacher_iso_a_energy_ev": ea_eq,
                    "teacher_iso_a_forces_ev_a": fa_eq.tolist(),
                    "teacher_iso_b_energy_ev": eb_eq,
                    "teacher_iso_b_forces_ev_a": fb_eq.tolist(),
                }
            )

    # 3. 300 K thermalized sliding contact frames (36 frames using exact cached MD iso energies/forces!)
    for k in range(36):
        pa, ea, fa = md_a[k % len(md_a)]
        pb, eb, fb = md_b[(k * 7 + 3) % len(md_b)]
        gap = float(rng.uniform(max(2.25, base_gap - 0.30), base_gap + 2.2))
        s1 = float(rng.uniform(-0.5 * pmf_span, 0.5 * pmf_span))
        s2 = float(rng.uniform(-1.8, 1.8))
        shift = zero_gap_shift + gap * slide_axis + s1 * t1 + s2 * t2
        pos = assemble(pa, pb, shift)
        e, f = eval_single(calc, symbols, pos)
        frames.append(
            {
                "tag": f"md_slide_{k:02d}",
                "positions": pos.tolist(),
                "teacher_energy_ev": e,
                "teacher_forces_ev_a": f.tolist(),
                "teacher_iso_a_energy_ev": ea,
                "teacher_iso_a_forces_ev_a": fa.tolist(),
                "teacher_iso_b_energy_ev": eb,
                "teacher_iso_b_forces_ev_a": fb.tolist(),
            }
        )

    dt = time.perf_counter() - t0
    print(
        f"  [{split:5}] {name:<25} {len(symbols):>3} atoms × {len(frames):>3} frames "
        f"(2-part + iso A/B, {dt:5.1f} s)",
        flush=True,
    )
    return {
        "name": name,
        "split": split,
        "teacher": TEACHER_LABEL,
        "elements": symbols,
        "part_ids": part_ids.tolist(),
        "frames": frames,
    }


def label_dimer_sweep(
    calc: ORBCalculator,
    tmpl: dict,
    iso_cache: dict[tuple, tuple[np.ndarray, float, np.ndarray]],
) -> dict:
    """
    Label a rigid 2-molecule radial distance sweep (`r_min -> 7.5 Å`) along `slide_axis`
    where atom 0 of Part A and atom 0 of Part B are the target exposed species pair.
    """
    name = tmpl["name"]
    split = tmpl["split"]
    symbols = tmpl["elements"]
    part_ids = np.asarray(tmpl["part_ids"], dtype=np.int32)
    pos0 = np.asarray(tmpl["positions"], dtype=np.float64)
    axis = np.asarray(tmpl.get("slide_axis", [0.0, 0.0, 1.0]), dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    r_min = float(tmpl.get("base_gap", 1.70))
    r_max = float(tmpl.get("pmf_span", 7.50))

    idx_a = np.nonzero(part_ids == 0)[0]
    idx_b = np.nonzero(part_ids != 0)[0]
    sym_a = [symbols[i] for i in idx_a]
    sym_b = [symbols[i] for i in idx_b]

    # Relax each probe monomer once in isolation (centered at its exposed apex atom 0) and cache.
    def get_iso(syms: list[str], p_raw: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        rel = p_raw - p_raw[0:1]
        key = (tuple(syms), tuple(np.round(rel.reshape(-1), 2)))
        if key not in iso_cache:
            eq_p, eq_e, eq_f = relax_structure(calc, syms, rel, max_steps=50, fmax=0.015)
            # Re-center relaxed monomer so its exposed apex atom 0 stays at the origin.
            eq_p = eq_p - eq_p[0:1]
            iso_cache[key] = (eq_p, eq_e, eq_f)
        return iso_cache[key]

    t0 = time.perf_counter()
    eq_a, ea_eq, fa_eq = get_iso(sym_a, pos0[idx_a])
    eq_b, eb_eq, fb_eq = get_iso(sym_b, pos0[idx_b])

    # Dense radial grid on repulsive wall & vdW well + sparser dispersion tail out to r_max.
    r_wall = np.linspace(r_min, min(r_min + 1.6, 3.8), 9)
    r_well = np.linspace(r_wall[-1] + 0.25, min(5.2, r_max), 5)
    r_tail = np.linspace(max(r_well[-1] + 0.5, 5.6), r_max, 4)
    r_grid = np.concatenate([r_wall, r_well, r_tail])

    frames = []
    for step, dist in enumerate(r_grid):
        pos = np.empty_like(pos0)
        pos[idx_a] = eq_a
        pos[idx_b] = eq_b + float(dist) * axis[None, :]
        e, f = eval_single(calc, symbols, pos)
        frames.append(
            {
                "tag": f"dimer_r_{step:02d}_{dist:.2f}",
                "positions": pos.tolist(),
                "teacher_energy_ev": e,
                "teacher_forces_ev_a": f.tolist(),
                "teacher_iso_a_energy_ev": ea_eq,
                "teacher_iso_a_forces_ev_a": fa_eq.tolist(),
                "teacher_iso_b_energy_ev": eb_eq,
                "teacher_iso_b_forces_ev_a": fb_eq.tolist(),
            }
        )

    dt = time.perf_counter() - t0
    print(
        f"  [{split:5}] {name:<25} {len(symbols):>3} atoms × {len(frames):>3} frames "
        f"(dimer r={r_min:.2f}..{r_max:.1f} Å, {dt:4.2f} s)",
        flush=True,
    )
    return {
        "name": name,
        "split": split,
        "teacher": TEACHER_LABEL,
        "elements": symbols,
        "part_ids": part_ids.tolist(),
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Label eutactic templates with ORB-v3 + PBE-D3(BJ) on CUDA")
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--precision", type=str, default="float32-high")
    parser.add_argument("--resume", action="store_true", help="Skip templates whose output JSON already exists")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    t_files = sorted(glob.glob(str(args.templates / "*.json")))
    assert t_files, f"No template JSONs found in {args.templates}"

    print(f"Loading teacher {TEACHER_LABEL} on {args.device} ({args.precision})...", flush=True)
    calc = build_teacher_calculator(device=args.device, precision=args.precision)
    rng = np.random.default_rng(20261225)
    iso_cache: dict[tuple, tuple[np.ndarray, float, np.ndarray]] = {}

    t_all = time.perf_counter()
    total_envs = 0
    for fpath in t_files:
        with open(fpath, "r", encoding="utf-8") as f:
            tmpl = json.load(f)
        out_path = args.out / f"{tmpl['name']}.json"
        if args.resume and out_path.exists():
            continue
        if tmpl["kind"] == "dimer_sweep":
            ds = label_dimer_sweep(calc, tmpl, iso_cache)
        elif tmpl["kind"] == "slide":
            ds = label_two_part(calc, tmpl, rng)
        else:
            ds = label_single_part(calc, tmpl, rng)
        total_envs += len(ds["elements"]) * len(ds["frames"])
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ds, f)

    print(
        f"\nDone: labeled {total_envs:,} atomic force environments across {len(t_files)} templates "
        f"in {time.perf_counter() - t_all:.1f} s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

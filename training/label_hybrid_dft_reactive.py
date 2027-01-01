#!/usr/bin/env python3
"""
Ab-initio spin-unrestricted range-separated hybrid meta-GGA DFT teacher labeler
(`UKS ωB97M-D3(BJ)/def2-SVP` via GPU4PySCF + exact analytical Najibi-Goerigk D3(BJ))
for `eutactic`'s Offline Reactive Mechanosynthesis Specialist (`EREACT01 v2`, `{C, H, Ge}`).

Generates and labels a 100% single-level ab-initio hybrid-DFT training & strictly held-out
validation corpus covering:
  - Group A: 6 {C, H, Ge} pair dissociation curves (broken-symmetry UKS)
  - Group B: Bulk diamondoid cages, (100) 2x1 dimer & (111) surface patches, Ge-doped cages,
             elastic strains (+/-4%), mono-/di-radicals, and 300-600 K rattles
  - Group C: Isolated tooltips (ethynyl -C≡C•, DCB6Ge, DCB6, H3Ge-CH3, loaded & spent)
  - Group D: Dense reactive TS & approach/retract/off-axis scans (H-Abs, GeH3, DCB6Ge, DCB6,
             CH4+•CH3 & tertiary C-H radical barrier anchors, steric clash probes)
  - Group E: Real carved M10/M5b DFT cores exported by `reactive_mechanosynth_lab export-dft-cores`
  - Group F: Strictly held-out unseen validation benchmarks (diamantane C14H19 H-Abs & GeH3,
             C2H6 + •CH3 radical barrier, unseen dimer #1 @ 20 nm carved cores)

Teacher provenance (100% permissive):
  - PySCF + GPU4PySCF (Apache-2.0) `UKS wB97M` (`HYB_MGGA_XC_WB97M_V`, DF `def2-universal-jkfit`)
  - Analytical Grimme D3(BJ) (`dft_d3bj.py`, Najibi & Goerigk JCTC 2018: s6=1.0, s8=0.3908, a1=0.5660, a2=3.1280)

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Auto-bootstrap CUDA 13 shared-library paths inside `.venv-dft` before importing CuPy/GPU4PySCF.
def _ensure_cuda_ld_path() -> None:
    if os.environ.get("_EUTACTIC_DFT_LD_READY") == "1":
        return
    venv_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    cand_dirs = [
        venv_site / "nvidia" / "cu13" / "lib",
        venv_site / "nvidia" / "cublas" / "lib",
        venv_site / "nvidia" / "cusolver" / "lib",
        venv_site / "nvidia" / "cusparse" / "lib",
        venv_site / "nvidia" / "cuda_nvrtc" / "lib",
        venv_site / "nvidia" / "cuda_runtime" / "lib",
        venv_site / "nvidia" / "nvjitlink" / "lib",
        venv_site / "nvidia" / "cufft" / "lib",
        venv_site / "nvidia" / "curand" / "lib",
        venv_site / "cutensor" / "lib",
    ]
    existing = [str(d) for d in cand_dirs if d.is_dir()]
    if existing:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        if existing[0] not in cur:
            os.environ["LD_LIBRARY_PATH"] = ":".join(existing) + (f":{cur}" if cur else "")
            os.environ["_EUTACTIC_DFT_LD_READY"] = "1"
            os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_cuda_ld_path()

import numpy as np
from pyscf import gto
from gpu4pyscf.dft import uks

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from dft_d3bj import BOHR_TO_ANGSTROM, FORCE_HA_BOHR_TO_EV_A, HARTREE_TO_EV, compute_d3bj

TEACHER_LABEL = "UKS wB97M-D3(BJ)/def2-SVP (GPU4PySCF)"
ELEM_Z = {"H": 1, "C": 6, "Ge": 32}
# Ground-state neutral free-atom spins (2S): H=doublet(1), C=triplet(2), Ge=triplet(2).
ATOM_GROUND_SPIN = {"H": 1, "C": 2, "Ge": 2}
_FREE_ATOM_E_EV: dict[tuple[str, str], float] = {}


def get_free_atom_energies(basis: str = "def2-SVP", grids_level: int = 3) -> dict[str, float]:
    """
    Compute exact isolated ground-state free-atom energies (eV) for {H, C, Ge} at the exact same
    UKS wB97M-D3(BJ)/basis level. Subtracting sum_i E_free(Z_i) converts all-electron total
    energies (~ -56,515 eV per Ge atom) into exact binding/atomization energies (~ -4 eV/atom)
    with zero effect on forces, barriers, or reaction ΔE, eliminating float32 cancellation.
    """
    out: dict[str, float] = {}
    for el, sp in ATOM_GROUND_SPIN.items():
        key = (el, basis)
        if key not in _FREE_ATOM_E_EV:
            mol = gto.M(atom=[(el, (0.0, 0.0, 0.0))], basis=basis, charge=0, spin=sp, unit="Angstrom", verbose=0)
            mf = uks.UKS(mol, xc="wb97m_v").density_fit(auxbasis="def2-universal-jkfit")
            mf.do_nlc = lambda: False
            mf.grids.level = grids_level
            mf.conv_tol = 1e-8
            mf.max_cycle = 100
            e_ha = mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"Free-atom SCF failed to converge for {el}/{basis}")
            _FREE_ATOM_E_EV[key] = float(e_ha) * HARTREE_TO_EV
        out[el] = _FREE_ATOM_E_EV[key]
    return out


# ============================================================================
# GPU4PySCF UKS wB97M-D3(BJ) Single-Point Energy + Analytical Force Engine
# ============================================================================

def eval_uks_wb97m_d3bj(
    elements: list[str],
    positions_a: np.ndarray,
    spin: int,
    broken_symmetry: bool = False,
    radical_indices: list[int] | None = None,
    basis: str = "def2-SVP",
    grids_level: int = 3,
    prev_dm: Any = None,
) -> tuple[float, np.ndarray, float, bool, int, Any]:
    """
    Evaluate exact UKS wB97M-D3(BJ) total energy (eV) and analytical forces (eV/Å).
    Returns: (energy_ev, forces_ev_a, s2, converged, cycles, converged_dm).
    """
    pos = np.asarray(positions_a, dtype=np.float64)
    atom_spec = [(el, tuple(float(c) for c in pos[i])) for i, el in enumerate(elements)]

    # Sanity check electron parity against requested spin
    tot_e = sum(ELEM_Z[el] for el in elements)
    if (tot_e - spin) % 2 != 0:
        raise ValueError(
            f"Electron/spin parity mismatch: {len(elements)} atoms ({tot_e} e-) cannot have spin={spin}"
        )

    mol = gto.M(atom=atom_spec, basis=basis, charge=0, spin=spin, unit="Angstrom", verbose=0)

    def _make_mf(level_shift: float = 0.0, max_cycle: int = 75) -> Any:
        mf = uks.UKS(mol, xc="wb97m_v").density_fit(auxbasis="def2-universal-jkfit")
        mf.do_nlc = lambda: False
        mf.grids.level = grids_level
        mf.conv_tol = 1e-6
        mf.max_cycle = max_cycle
        mf.level_shift = level_shift
        return mf

    def _build_bs_dm0(mf: Any) -> Any:
        dm0 = mf.get_init_guess().copy()
        if broken_symmetry and spin == 0:
            ao_s = mol.aoslice_by_atom()
            idxs = radical_indices if (radical_indices and len(radical_indices) >= 2) else [0, 1]
            ia, ib = idxs[0], idxs[1]
            a0, a1 = ao_s[ia][2], ao_s[ia][3]
            b0, b1 = ao_s[ib][2], ao_s[ib][3]
            dm0[0, a0:a1, a0:a1] *= 1.35
            dm0[1, a0:a1, a0:a1] *= 0.65
            dm0[0, b0:b1, b0:b1] *= 0.65
            dm0[1, b0:b1, b0:b1] *= 1.35
        return dm0

    mf = _make_mf()
    dm_init = prev_dm if (prev_dm is not None and prev_dm.shape == (2, mol.nao, mol.nao)) else _build_bs_dm0(mf)
    e_ha = mf.kernel(dm0=dm_init)

    # Rescue 1: fresh BS/minao guess + mild level shift if warm-started DIIS struggled
    if not mf.converged:
        mf = _make_mf(level_shift=0.25, max_cycle=100)
        e_ha = mf.kernel(dm0=_build_bs_dm0(mf))

    # Rescue 2: stronger level shift
    if not mf.converged:
        mf = _make_mf(level_shift=0.50, max_cycle=120)
        e_ha = mf.kernel(dm0=_build_bs_dm0(mf))

    if not mf.converged or not math.isfinite(float(e_ha)):
        return float("nan"), np.zeros_like(pos), float("nan"), False, int(mf.cycles), None

    g_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    s2, _ = mf.spin_square()
    dm_out = mf.make_rdm1().copy()

    e_dft_ev = float(e_ha) * HARTREE_TO_EV
    f_dft_ev_a = -g_ha_bohr * FORCE_HA_BOHR_TO_EV_A

    # Add exact analytical Najibi-Goerigk 2018 Grimme D3(BJ) dispersion for wB97M-D3(BJ)
    e_d3_ev, f_d3_ev_a = compute_d3bj(elements, pos, functional="wb97m")
    # Subtract exact free-atom reference energies to yield exact binding/atomization energy
    # (forces, barriers, and reaction ΔE are 100% invariant; eliminates float32 Ge core cancellation).
    e_free = get_free_atom_energies(basis=basis, grids_level=grids_level)
    e_ref = sum(e_free[el] for el in elements)
    e_tot = (e_dft_ev + e_d3_ev) - e_ref
    f_tot = f_dft_ev_a + f_d3_ev_a

    if not math.isfinite(e_tot) or not np.all(np.isfinite(f_tot)):
        return float("nan"), np.zeros_like(pos), float(s2), False, int(mf.cycles), None

    return e_tot, f_tot, float(s2), True, int(mf.cycles), dm_out


def label_and_save_dataset(
    out_dir: Path,
    name: str,
    split: str,
    elements: list[str],
    active_indices: list[int],
    snapshots: list[tuple[str, np.ndarray]],
    spin: int,
    broken_symmetry: bool = False,
    radical_indices: list[int] | None = None,
    basis: str = "def2-SVP",
    resume: bool = True,
    warm_start_dm: bool = True,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"
    if resume and out_path.exists():
        print(f"  [SKIP] {name:<32s} (exists -> {out_path.name})", flush=True)
        return out_path

    t0 = time.perf_counter()
    frames: list[dict[str, Any]] = []
    prev_dm = None
    skipped = 0
    s2_vals = []

    for tag, pos in snapshots:
        e_ev, f_ev_a, s2, conv, cyc, dm = eval_uks_wb97m_d3bj(
            elements,
            pos,
            spin=spin,
            broken_symmetry=broken_symmetry,
            radical_indices=radical_indices,
            basis=basis,
            prev_dm=prev_dm if warm_start_dm else None,
        )
        if not conv:
            skipped += 1
            prev_dm = None
            continue
        prev_dm = dm
        s2_vals.append(s2)
        frames.append(
            {
                "tag": tag,
                "positions": np.round(pos, 7).tolist(),
                "energy_ev": float(e_ev),
                "forces_ev_a": np.round(f_ev_a, 7).tolist(),
            }
        )

    if not frames:
        raise RuntimeError(f"Dataset {name} produced 0 converged frames!")

    payload = {
        "name": name,
        "split": split,
        "teacher": TEACHER_LABEL if basis == "def2-SVP" else f"UKS wB97M-D3(BJ)/{basis} (GPU4PySCF)",
        "energy_reference": "atomization_binding_ev",
        "free_atom_energies_ev": get_free_atom_energies(basis=basis),
        "spin": int(spin),
        "broken_symmetry": bool(broken_symmetry),
        "elements": elements,
        "active_indices": active_indices,
        "frames": frames,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    dt = time.perf_counter() - t0
    s2_str = f"{min(s2_vals):.2f}..{max(s2_vals):.2f}" if s2_vals else "n/a"
    print(
        f"  [{split:5s}] {name:<32s} | N={len(elements):2d} | {len(frames):2d}/{len(snapshots):2d} ok "
        f"(skip={skipped}) | S={spin} <S2>={s2_str:<9s} | {dt:5.1f}s ({dt/max(len(frames),1):.2f}s/fr)",
        flush=True,
    )
    return out_path


# ============================================================================
# Clean Procedural {C, H, Ge} Molecular & Diamondoid Builders
# ============================================================================

def _rattle(pos: np.ndarray, rng: np.random.Generator, sigma: float, mask: np.ndarray | None = None) -> np.ndarray:
    out = pos.copy()
    noise = rng.normal(0.0, sigma, size=out.shape)
    if mask is not None:
        noise *= mask[:, None]
    out += noise
    return out


def make_tetra_ch3(z_c: float, pointing_plus_z: bool = True) -> tuple[list[str], np.ndarray]:
    sgn = -1.0 if pointing_plus_z else 1.0
    r_xy = 1.09 * math.sqrt(8.0) / 3.0
    dz = sgn * 1.09 / 3.0
    elems = ["C", "H", "H", "H"]
    pts = [[0.0, 0.0, z_c]]
    for k in range(3):
        a = k * 2.0 * math.pi / 3.0
        pts.append([r_xy * math.cos(a), r_xy * math.sin(a), z_c + dz])
    return elems, np.array(pts, dtype=np.float64)


def make_adamantane(radical: bool = False, substitute_ge_idx: int | None = None) -> tuple[list[str], np.ndarray]:
    """Exact tetrahedral adamantane C10H16 (or bridgehead radical C10H15• aligned along +Z!)."""
    s = 1.54 / math.sqrt(3.0)
    bh = np.array([[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], dtype=np.float64)
    me = np.array(
        [[2 * s, 0, 0], [-2 * s, 0, 0], [0, 2 * s, 0], [0, -2 * s, 0], [0, 0, 2 * s], [0, 0, -2 * s]],
        dtype=np.float64,
    )
    cs = np.vstack([bh, me])
    elems = ["C"] * len(cs)
    pts = list(cs)
    # Apical bridgehead 0 is at (s, s, s); put its H first so index 10 is always apical H!
    apical_dir = bh[0] / np.linalg.norm(bh[0])
    if not radical:
        elems.append("H")
        pts.append(bh[0] + apical_dir * 1.09)
    for i in (1, 2, 3):
        u = bh[i] / np.linalg.norm(bh[i])
        elems.append("H")
        pts.append(bh[i] + u * 1.09)
    c54 = math.cos(math.radians(54.735))
    s54 = math.sin(math.radians(54.735))
    for p in me:
        d = np.linalg.norm(cs - p, axis=1)
        nbs = cs[(d > 0.1) & (d < 1.8)]
        b1 = (nbs[0] - p) / np.linalg.norm(nbs[0] - p)
        b2 = (nbs[1] - p) / np.linalg.norm(nbs[1] - p)
        bis = -(b1 + b2)
        bis /= np.linalg.norm(bis)
        perp = np.cross(b1, b2)
        perp /= np.linalg.norm(perp)
        elems.extend(["H", "H"])
        pts.append(p + (c54 * bis + s54 * perp) * 1.09)
        pts.append(p + (c54 * bis - s54 * perp) * 1.09)

    pos = np.array(pts, dtype=np.float64)
    # Rotate so bridgehead 0 sits at the origin (0,0,0) with its outward axis pointing along +Z!
    z_ax = apical_dir
    ref = np.array([1.0, 0.0, 0.0])
    x_ax = np.cross(ref, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot = np.vstack([x_ax, y_ax, z_ax])  # rows = new basis
    pos = (pos - bh[0]) @ rot.T

    if substitute_ge_idx is not None:
        elems[substitute_ge_idx] = "Ge"
        # Stretch bonds attached to Ge slightly toward Ge-C (1.95 Å) / Ge-H (1.53 Å)
        p_ge = pos[substitute_ge_idx].copy()
        for j in range(len(elems)):
            if j == substitute_ge_idx:
                continue
            v = pos[j] - p_ge
            dist = float(np.linalg.norm(v))
            if elems[j] == "H" and dist < 1.3:
                pos[j] = p_ge + (v / dist) * 1.53
    return elems, pos


def make_diamantane(radical: bool = False) -> tuple[list[str], np.ndarray]:
    """Exact diamantane C14H20 (or apical radical C14H19• aligned at origin pointing +Z)."""
    # Build from cubic diamond lattice (a=3.567 Å) selecting exact 14-carbon diamantane cage
    a = 3.567
    bp = np.array(
        [
            [0, 0, 0], [0.25, 0.25, 0.25],
            [0, 0.5, 0.5], [0.25, 0.75, 0.75],
            [0.5, 0, 0.5], [0.75, 0.25, 0.75],
            [0.5, 0.5, 0], [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    ) * a
    lat = np.array(
        [b + np.array([ix, iy, iz]) * a for ix in range(-2, 3) for iy in range(-2, 3) for iz in range(-2, 3) for b in bp]
    )
    # Diamantane = union of two fused adamantanes centered at (0.5,0.5,0.5)*a and (0.75,0.75,0.75)*a...
    # Actually simplest exact construction: take 2 fused adamantane cages around (0,0,0) and (a/2,a/2,a/2):
    c1 = np.array([0.25, 0.25, 0.25]) * a
    c2 = np.array([0.75, 0.75, 0.75]) * a
    d1 = np.linalg.norm(lat - c1, axis=1)
    d2 = np.linalg.norm(lat - c2, axis=1)
    # Two fused adamantane cages centered at (0.5, 0.5, 0.5)*a and (0.75, 0.75, 0.75)*a share
    # a 6-carbon chair ring -> exact D3d diamantane C14H20 (14 carbons)!
    cent1 = np.array([0.5, 0.5, 0.5]) * a
    cent2 = np.array([0.75, 0.75, 0.75]) * a
    keep = (np.linalg.norm(lat - cent1, axis=1) < 1.95) | (np.linalg.norm(lat - cent2, axis=1) < 1.95)
    cs = lat[keep]
    assert len(cs) == 14, f"Expected 14 carbons for diamantane, got {len(cs)}"

    # Rotate so [1,1,1] points along +Z and topmost apical carbon sits at (0,0,0)
    z_ax = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    x_ax = np.cross(np.array([1.0, 0.0, 0.0]), z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot = np.vstack([x_ax, y_ax, z_ax])

    # Cap every missing diamond bond with exact H at 1.09 Å
    elems = ["C"] * len(cs)
    pts = list(cs)
    # Identify topmost carbon along +[1,1,1]
    proj = cs @ z_ax
    apex_i = int(np.argmax(proj))
    for idx, p in enumerate(cs):
        d = np.linalg.norm(lat - p, axis=1)
        nbs = lat[(d > 1.3) & (d < 1.75)]
        for q in nbs:
            if not np.any(np.linalg.norm(cs - q, axis=1) < 0.2):
                u = (q - p) / np.linalg.norm(q - p)
                if radical and idx == apex_i and float(np.dot(u, z_ax)) > 0.9:
                    continue
                elems.append("H")
                pts.append(p + u * 1.09)
    pos = np.array(pts, dtype=np.float64)
    pos = (pos - cs[apex_i]) @ rot.T
    # Verify exact C14H20 (34) or C14H19 (33)
    expected = 33 if radical else 34
    assert len(elems) == expected, f"Expected {expected} atoms for diamantane, got {len(elems)}"
    return elems, pos


def make_100_dimer_patch(n_radicals: int = 0) -> tuple[list[str], np.ndarray, list[int]]:
    """
    Clean C9H14 diamond (100) 2x1 surface dimer model (2 surface carbons at (+/-1.26, 0, 0)
    bonded to a 2-layer diamondoid base), with 0 (passivated), 1 (mono-radical), or 2 (diradical)
    top surface hydrogens stripped. Returns (elements, positions, surface_carbon_indices).
    """
    # Exact C9 diamond (100) bridge unit extracted from cubic diamond lattice (a=3.567 Å)
    # Surface (001) dimer carbons at z=0: (0,0,0) and (a/2,a/2,0) -> distance 2.522 Å (unreconstructed),
    # bridged by subsurface carbon at (a/4,a/4,-a/4)!
    a = 3.567
    q = a / 4.0
    # 2 surface carbons (dimer row along [110]), 3 2nd-layer carbons, 4 3rd-layer carbons = C9!
    # Wait: let's pull exact C9 cluster directly from diamond lattice around (a/4, a/4, 0)
    bp = np.array(
        [
            [0, 0, 0], [0.25, 0.25, 0.25],
            [0, 0.5, 0.5], [0.25, 0.75, 0.75],
            [0.5, 0, 0.5], [0.75, 0.25, 0.75],
            [0.5, 0.5, 0], [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    ) * a
    lat = np.array(
        [b + np.array([ix, iy, iz]) * a for ix in range(-2, 3) for iy in range(-2, 3) for iz in range(-2, 3) for b in bp]
    )
    # Pick C_a = (0, 0, 0), C_b = (a/2, a/2, 0), plus all z < 0 lattice neighbors of C_a and C_b,
    # plus any z < 0 lattice neighbor bridging two of them (exact C9H14 bicyclo[3.3.1]nonane diamond (100) core!).
    ca = np.array([0.0, 0.0, 0.0])
    cb = np.array([0.5 * a, 0.5 * a, 0.0])
    sel = [ca, cb]

    def _has(arr: list[np.ndarray], pt: np.ndarray) -> bool:
        return any(np.linalg.norm(pt - x) < 0.15 for x in arr)

    # Layer 2 (z = -a/4): neighbors of ca or cb with z < -0.1
    l2 = []
    for p in (ca, cb):
        d = np.linalg.norm(lat - p, axis=1)
        for nb in lat[(d > 1.3) & (d < 1.75)]:
            if nb[2] < -0.1 and not _has(sel, nb):
                sel.append(nb)
                l2.append(nb)
    # Layer 3+: iterative ring-closure on z < 0 so NO two H-caps ever share a dropped bridge carbon!
    while True:
        added = False
        for nb in lat:
            if nb[2] >= -0.1 or _has(sel, nb):
                continue
            cnt = sum(1 for x in sel if 1.3 < np.linalg.norm(nb - x) < 1.75)
            if cnt >= 2:
                sel.append(nb)
                added = True
        if not added:
            break
    cs = np.array(sel, dtype=np.float64)

    # Rotate 45 deg around Z so C_a -> C_b lies along +X, centered at midpoint (0,0,0)!
    mid = 0.5 * (ca + cb)
    u_x = (cb - ca) / np.linalg.norm(cb - ca)
    u_z = np.array([0.0, 0.0, 1.0])
    u_y = np.cross(u_z, u_x)
    rot = np.vstack([u_x, u_y, u_z])

    elems = ["C"] * len(cs)
    pts = list(cs)
    # Cap every missing diamond bond on every C with H at 1.09 Å (skipping surface +Z H on ca/cb per n_radicals)
    for idx, p in enumerate(cs):
        d = np.linalg.norm(lat - p, axis=1)
        nbs = lat[(d > 1.3) & (d < 1.75)]
        # On surface carbons idx 0, 1: there are TWO upward (+z) missing bonds in uncut diamond;
        # on a reconstructed (100) dimer, one inward bond forms the C_a-C_b dimer (or we keep 1 outward H on each).
        # Let's place 1 H along the outward-upward tetrahedral bond, and bring C_a/C_b to dimer distance 2.15 Å (or 1.62 Å passivated)!
        up_dirs = []
        for q_pt in nbs:
            if not np.any(np.linalg.norm(cs - q_pt, axis=1) < 0.2):
                u = (q_pt - p) / np.linalg.norm(q_pt - p)
                if idx in (0, 1) and u[2] > 0.1:
                    up_dirs.append(u)
                else:
                    elems.append("H")
                    pts.append(p + u * 1.09)
        if idx in (0, 1):
            # Keep the outer upward H (pointing away from midpoint), and handle the inner upward bond as the surface site!
            # Actually for a C(100) 2x1 dimer: C_a and C_b are bonded to each other (dimer bond ~1.62 Å),
            # leaving ONE +Z hydrogen on C_a and ONE +Z hydrogen on C_b!
            # Wait: at lattice distance 2.522 Å, keeping BOTH upward H's on C_a and C_b creates dihydride C(100)-(1x1):2H,
            # while stripping 1 H from C_a (and 1 H from C_b) gives a clean sp3 monoradical/diradical!
            # Sort up_dirs by outward dot product with (p - mid)
            up_dirs.sort(key=lambda u: float(np.dot(u, p - mid)), reverse=True)
            # Always keep the outer H so C_a/C_b have 3 bonds when top H is stripped (true radical!)
            if len(up_dirs) >= 1:
                elems.append("H")
                pts.append(p + up_dirs[0] * 1.09)
            # Keep the second (inward/top) H unless stripped by n_radicals!
            strip_this = (idx == 0 and n_radicals >= 1) or (idx == 1 and n_radicals >= 2)
            if len(up_dirs) >= 2 and not strip_this:
                elems.append("H")
                # cant slightly upward (+Z) so the two inner H's don't clash (d_HH > 1.7 Å)
                u_top = up_dirs[1] + np.array([0.0, 0.0, 0.65])
                u_top /= np.linalg.norm(u_top)
                pts.append(p + u_top * 1.09)

    pos = (np.array(pts, dtype=np.float64) - mid) @ rot.T
    # Verify clash-free
    dm = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    np.fill_diagonal(dm, 99.0)
    assert dm.min() > 0.95, f"100 patch clash: min_d={dm.min():.3f}"
    return elems, pos, [0, 1]


def make_dcb6ge_tooltip(use_ge: bool = True, spent: bool = False) -> tuple[list[str], np.ndarray]:
    """Exact eutactic DCB6Ge (or DCB6 C/H) tooltip with payload C2 at z=0 (or spent carrier)."""
    anchor = "Ge" if use_ge else "C"
    tz = 1.96 if use_ge else 1.60
    elems: list[str] = []
    pts: list[list[float]] = []
    if not spent:
        elems.extend(["C", "C"])
        pts.extend([[-0.68, 0.0, 0.0], [0.68, 0.0, 0.0]])
    elems.extend([anchor, anchor, "C", "C", "C", "C", "H", "H", "H", "H"])
    pts.extend(
        [
            [-0.70, 0.0, tz],
            [0.70, 0.0, tz],
            [-1.40, 0.0, tz + 1.21],
            [1.40, 0.0, tz + 1.21],
            [-0.70, 0.0, tz + 2.42],
            [0.70, 0.0, tz + 2.42],
            [-2.49, 0.0, tz + 1.21],
            [2.49, 0.0, tz + 1.21],
            [-1.24, 0.0, tz + 3.36],
            [1.24, 0.0, tz + 3.36],
        ]
    )
    return elems, np.array(pts, dtype=np.float64)


def make_geh3_tooltip(z_ge: float, include_donor_h: bool = True, z_h: float | None = None) -> tuple[list[str], np.ndarray]:
    """Properly tetrahedral closed-shell H3Ge-CH3 (or spent •GeH2-CH3) oriented for collinear transfer along -Z."""
    elems: list[str] = []
    pts: list[list[float]] = []
    if include_donor_h:
        zh = (z_ge - 1.53) if z_h is None else z_h
        elems.append("H")
        pts.append([0.0, 0.0, zh])
    elems.append("Ge")
    pts.append([0.0, 0.0, z_ge])
    r_geh, r_gec = 1.53, 1.95
    for ang_deg in (120.0, 240.0):
        a = math.radians(ang_deg)
        elems.append("H")
        pts.append([r_geh * math.sqrt(8.0) / 3.0 * math.cos(a), r_geh * math.sqrt(8.0) / 3.0 * math.sin(a), z_ge + r_geh / 3.0])
    u_gec = np.array([math.sqrt(8.0) / 3.0, 0.0, 1.0 / 3.0])
    c_pos = np.array([0.0, 0.0, z_ge]) + r_gec * u_gec
    elems.append("C")
    pts.append(c_pos.tolist())
    p1 = np.array([-1.0 / 3.0, 0.0, math.sqrt(8.0) / 3.0])
    p2 = np.array([0.0, 1.0, 0.0])
    for k in range(3):
        a = k * 2.0 * math.pi / 3.0 + math.pi / 3.0
        dh = (1.0 / 3.0) * u_gec + (math.sqrt(8.0) / 3.0) * (math.cos(a) * p1 + math.sin(a) * p2)
        elems.append("H")
        pts.append((c_pos + 1.09 * dh).tolist())
    return elems, np.array(pts, dtype=np.float64)


def make_ethynyl_tip(z_rad: float, hydrogenated: bool = False) -> tuple[list[str], np.ndarray]:
    """Ethynyl radical -C≡C-H (or spent H-C≡C-H) along +Z."""
    elems = ["C", "C", "H"]
    pts = [[0.0, 0.0, z_rad], [0.0, 0.0, z_rad + 1.21], [0.0, 0.0, z_rad + 2.28]]
    if hydrogenated:
        elems.insert(0, "H")
        pts.insert(0, [0.0, 0.0, z_rad - 1.07])
    return elems, np.array(pts, dtype=np.float64)


# ============================================================================
# Dataset Group Orchestration
# ============================================================================

def run_group_a_pair_scans(out_dir: Path, smoke: bool, resume: bool) -> None:
    print("\n=== Group A: 6 {C, H, Ge} Pair Dissociation Curves (BS-UKS) ===", flush=True)
    pairs = [
        ("CC", "C", "C", 0.85, 4.8, 0, True),
        ("CH", "C", "H", 0.72, 4.6, 1, False),
        ("CGe", "C", "Ge", 1.15, 5.0, 0, True),
        ("HH", "H", "H", 0.55, 4.2, 0, True),
        ("HGe", "H", "Ge", 0.95, 4.8, 1, False),
        ("GeGe", "Ge", "Ge", 1.50, 5.2, 0, True),
    ]
    n_pts = 5 if smoke else 20
    for pname, ea, eb, r_min, r_max, spin, bs in pairs:
        snaps = []
        for k in range(n_pts):
            u = k / max(n_pts - 1, 1)
            r = r_min + (r_max - r_min) * (u * u)
            snaps.append((f"r_{r:.3f}", np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=np.float64)))
        label_and_save_dataset(
            out_dir,
            f"train_pair_scan_{pname}",
            "train",
            [ea, eb],
            [0, 1],
            snaps,
            spin=spin,
            broken_symmetry=bs,
            radical_indices=[0, 1] if bs else None,
            resume=resume,
            warm_start_dm=False,  # fresh BS guess per pair distance for exact dissociation
        )


def run_group_b_bulk_surfaces(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group B: Bulk Diamondoid Cages, (100) Dimer Patches & Ge-Doped Cages ===", flush=True)
    # 1. Adamantane closed-shell + strains + rattles
    el_a, pos_a = make_adamantane(radical=False)
    snaps = [("eq", pos_a)]
    for s in (0.96, 1.04) if smoke else (0.95, 0.975, 1.025, 1.05):
        snaps.append((f"iso_{s:.3f}", pos_a * s))
    n_rat = 2 if smoke else 18
    for k in range(n_rat):
        snaps.append((f"rattle_{k:02d}", _rattle(pos_a, rng, 0.04 if k < n_rat // 2 else 0.09)))
    label_and_save_dataset(out_dir, "train_bulk_adamantane", "train", el_a, list(range(len(el_a))), snaps, spin=0, resume=resume)

    # 2. Adamantyl radical C10H15•
    el_ar, pos_ar = make_adamantane(radical=True)
    snaps = [("eq", pos_ar)]
    for k in range(2 if smoke else 14):
        snaps.append((f"rattle_{k:02d}", _rattle(pos_ar, rng, 0.045 if k % 2 == 0 else 0.09)))
    label_and_save_dataset(out_dir, "train_rad_adamantane", "train", el_ar, list(range(len(el_ar))), snaps, spin=1, resume=resume)

    # 3. Ge-substituted adamantane C9GeH16 & radical C9GeH15•
    el_ge, pos_ge = make_adamantane(radical=False, substitute_ge_idx=0)
    snaps = [("eq", pos_ge), ("iso_0.96", pos_ge * 0.96), ("iso_1.04", pos_ge * 1.04)]
    for k in range(2 if smoke else 12):
        snaps.append((f"rattle_{k:02d}", _rattle(pos_ge, rng, 0.05 if k % 2 == 0 else 0.10)))
    label_and_save_dataset(out_dir, "train_bulk_ge_adamantane", "train", el_ge, list(range(len(el_ge))), snaps, spin=0, resume=resume)

    # 4. Diamond (100) dimer patches: passivated (S=0), monoradical (S=1), diradical (S=0 BS)
    for n_rad, slug, sp_val, bs in [
        (0, "train_surf_100_passivated", 0, False),
        (1, "train_surf_100_monorad", 1, False),
        (2, "train_surf_100_dirad", 0, True),
    ]:
        el_p, pos_p, r_idxs = make_100_dimer_patch(n_radicals=n_rad)
        snaps = [("eq", pos_p)]
        if not smoke:
            snaps.append(("iso_0.96", pos_p * 0.96))
            snaps.append(("iso_1.04", pos_p * 1.04))
        for k in range(2 if smoke else 12):
            snaps.append((f"rattle_{k:02d}", _rattle(pos_p, rng, 0.04 if k % 2 == 0 else 0.09)))
        label_and_save_dataset(
            out_dir,
            slug,
            "train",
            el_p,
            list(range(len(el_p))),
            snaps,
            spin=sp_val,
            broken_symmetry=bs,
            radical_indices=r_idxs if bs else None,
            resume=resume,
        )

    if not smoke:
        # 5. Diamantane closed-shell bulk cage C14H20 (keep radical C14H19• TS strictly in val!)
        el_d, pos_d = make_diamantane(radical=False)
        snaps = [("eq", pos_d), ("iso_0.96", pos_d * 0.96), ("iso_1.04", pos_d * 1.04)]
        for k in range(10):
            snaps.append((f"rattle_{k:02d}", _rattle(pos_d, rng, 0.045 if k < 5 else 0.085)))
        label_and_save_dataset(out_dir, "train_bulk_diamantane", "train", el_d, list(range(len(el_d))), snaps, spin=0, resume=resume)


def run_group_c_tooltips(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group C: Isolated Tooltips (Loaded & Spent) ===", flush=True)
    n_rat = 2 if smoke else 12
    specs = [
        ("train_tip_ethynyl_rad", make_ethynyl_tip(0.0, False), 1, False, None),
        ("train_tip_ethynyl_spent", make_ethynyl_tip(0.0, True), 0, False, None),
        ("train_tip_dcb6ge_loaded", make_dcb6ge_tooltip(True, False), 0, False, None),
        ("train_tip_dcb6ge_spent", make_dcb6ge_tooltip(True, True), 0, True, [0, 1]),
        ("train_tip_dcb6_loaded", make_dcb6ge_tooltip(False, False), 0, False, None),
        ("train_tip_dcb6_spent", make_dcb6ge_tooltip(False, True), 0, True, [0, 1]),
        ("train_tip_geh3_loaded", make_geh3_tooltip(1.53, True), 0, False, None),
        ("train_tip_geh3_spent", make_geh3_tooltip(1.53, False), 1, False, None),
    ]
    for slug, (elems, pos), spin, bs, r_idx in specs:
        snaps = [("eq", pos)]
        for k in range(n_rat):
            snaps.append((f"rattle_{k:02d}", _rattle(pos, rng, 0.04 if k < n_rat // 2 else 0.095)))
        label_and_save_dataset(
            out_dir,
            slug,
            "train",
            elems,
            list(range(len(elems))),
            snaps,
            spin=spin,
            broken_symmetry=bs,
            radical_indices=r_idx,
            resume=resume,
        )


def run_group_d_reactive_ts(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group D: Reactive Transition-State & Radical Barrier Scans ===", flush=True)

    # 1. Classic symmetric radical H-transfer anchor: CH4 + •CH3 (CCSD(T) / wB97M-V SIE benchmark!)
    el_c1, _ = make_tetra_ch3(0.0, True)
    el_c2, _ = make_tetra_ch3(3.0, False)
    el_sym = el_c1 + ["H"] + el_c2
    snaps = []
    grid_sym = [(5.5, 1.09, 0.0), (2.68, 1.34, 0.0), (5.5, 4.41, 0.0)] if smoke else [
        (5.5, 1.09, 0.0), (3.40, 1.12, 0.0), (3.00, 1.18, 0.0), (2.80, 1.28, 0.0),
        (2.68, 1.34, 0.0), (2.60, 1.30, 0.0), (2.50, 1.25, 0.0), (2.68, 1.18, 0.0),
        (2.68, 1.50, 0.0), (2.80, 1.40, 0.28), (2.68, 1.34, 0.35), (3.10, 1.55, 0.25),
        (2.40, 1.20, 0.0), (2.90, 1.45, 0.0), (3.20, 1.75, 0.0), (5.5, 4.41, 0.0),
    ]
    for idx, (dcc, zh, bend) in enumerate(grid_sym):
        _, p1 = make_tetra_ch3(0.0, True)
        _, p2 = make_tetra_ch3(dcc, False)
        p = np.vstack([p1, [[bend, 0.0, zh]], p2])
        if idx > 0 and idx < len(grid_sym) - 1 and not smoke:
            p = _rattle(p, rng, 0.02)
        snaps.append((f"sym_d{dcc:.2f}_z{zh:.2f}_b{bend:.2f}", p))
    label_and_save_dataset(out_dir, "train_ts_ch4_ch3_barrier", "train", el_sym, list(range(len(el_sym))), snaps, spin=1, resume=resume)

    # 2. Small H-Abs TS grid: H3C-H + •C≡CH
    el_ha = el_c1 + ["H", "C", "C", "H"]
    snaps = []
    d_list = [4.8, 2.65, 4.8] if smoke else [5.2, 3.60, 3.10, 2.80, 2.60, 2.45, 2.30]
    for dcc in d_list:
        fracs = [0.48] if (smoke and dcc < 3.5) else ([1.09 / dcc] if dcc > 4.0 else [0.38, 0.48, 0.58])
        for fr in fracs:
            bends = [0.0] if (smoke or dcc > 4.0) else [0.0, 0.28]
            for b in bends:
                _, p1 = make_tetra_ch3(0.0, True)
                p_tip = np.array([[0.0, 0.0, dcc], [0.0, 0.0, dcc + 1.21], [0.0, 0.0, dcc + 2.28]])
                p = np.vstack([p1, [[b, 0.0, dcc * fr]], p_tip])
                if not smoke and dcc < 4.0:
                    p = _rattle(p, rng, 0.025)
                snaps.append((f"habs_d{dcc:.2f}_f{fr:.2f}_b{b:.2f}", p))
    if not smoke:
        # Product state H3C• + H-C≡CH
        _, p1 = make_tetra_ch3(0.0, True)
        p_tip = np.array([[0.0, 0.0, 5.2], [0.0, 0.0, 6.41], [0.0, 0.0, 7.48]])
        snaps.append(("habs_prod", np.vstack([p1, [[0.0, 0.0, 5.2 - 1.07]], p_tip])))
    label_and_save_dataset(out_dir, "train_ts_h_abs_small", "train", el_ha, list(range(len(el_ha))), snaps, spin=1, resume=resume)

    # 3. Small proper tetrahedral GeH3 H-Donation TS grid: H3C• + H3Ge-CH3
    el_ge_tip, _ = make_geh3_tooltip(4.8, True)
    el_ge = el_c1 + el_ge_tip
    snaps = []
    d_ge_list = [5.5, 2.85, 5.5] if smoke else [5.8, 3.80, 3.25, 2.95, 2.75, 2.55]
    for dcge in d_ge_list:
        fracs = [0.46] if (smoke and dcge < 4.0) else ([(dcge - 1.53) / dcge] if dcge > 4.5 else [0.35, 0.45, 0.55])
        for fr in fracs:
            bends = [0.0] if (smoke or dcge > 4.5) else [0.0, 0.30]
            for b in bends:
                _, p1 = make_tetra_ch3(0.0, True)
                _, pt = make_geh3_tooltip(dcge, True, z_h=dcge * fr)
                pt[0, 0] += b
                p = np.vstack([p1, pt])
                if not smoke and dcge < 4.5:
                    p = _rattle(p, rng, 0.025)
                snaps.append((f"geh3_d{dcge:.2f}_f{fr:.2f}_b{b:.2f}", p))
    if not smoke:
        _, p1 = make_tetra_ch3(0.0, True)
        _, pt = make_geh3_tooltip(5.8, True, z_h=1.09)
        snaps.append(("geh3_prod", np.vstack([p1, pt])))
    label_and_save_dataset(out_dir, "train_ts_geh3_small", "train", el_ge, list(range(len(el_ge))), snaps, spin=1, resume=resume)

    # 4. Adamantane H-Abstraction reaction path (C10H15-H + •C≡CH, 29 atoms, S=1)
    el_ad, pos_ad = make_adamantane(radical=False)  # index 10 is apical H at (0,0,1.09)
    el_et, _ = make_ethynyl_tip(4.0, hydrogenated=False)
    el_ad_ha = el_ad + el_et
    act_ad_ha = [0, 10, len(el_ad), len(el_ad) + 1, len(el_ad) + 2]
    snaps = []
    ad_ha_pts = [(5.2, 1.09, 0.0), (2.65, 1.28, 0.0), (5.2, 4.13, 0.0)] if smoke else [
        (5.4, 1.09, 0.0), (3.8, 1.10, 0.0), (3.2, 1.14, 0.0), (2.90, 1.20, 0.0),
        (2.70, 1.28, 0.0), (2.55, 1.28, 0.0), (2.40, 1.22, 0.0), (2.55, 1.42, 0.0),
        (2.75, 1.62, 0.0), (3.10, 2.00, 0.0), (3.80, 2.72, 0.0), (5.40, 4.33, 0.0),
        # Off-axis / bent approach & rattled TS
        (2.75, 1.30, 0.45), (2.60, 1.28, 0.70), (2.85, 1.15, 0.90), (2.65, 1.32, 0.25),
    ]
    for idx, (dcc, zh, lat) in enumerate(ad_ha_pts):
        p_surf = pos_ad.copy()
        p_surf[10] = [lat * 0.3, 0.0, zh]
        _, p_tip = make_ethynyl_tip(dcc, hydrogenated=False)
        p_tip[:, 0] += lat
        p = np.vstack([p_surf, p_tip])
        if idx >= 12:
            p = _rattle(p, rng, 0.03)
        snaps.append((f"adam_habs_d{dcc:.2f}_z{zh:.2f}_x{lat:.2f}", p))
    label_and_save_dataset(out_dir, "train_ts_adamantane_h_abs", "train", el_ad_ha, act_ad_ha, snaps, spin=1, resume=resume)

    # 5. Adamantyl GeH3 H-Donation reaction path (C10H15• + H3Ge-CH3, 33 atoms, S=1)
    el_adr, pos_adr = make_adamantane(radical=True)
    el_gt, _ = make_geh3_tooltip(5.0, True)
    el_ad_ge = el_adr + el_gt
    act_ad_ge = [0] + list(range(len(el_adr), len(el_ad_ge)))
    snaps = []
    ad_ge_pts = [(5.6, 4.07, 0.0), (2.85, 1.38, 0.0), (5.6, 1.09, 0.0)] if smoke else [
        (5.8, 4.27, 0.0), (4.2, 2.67, 0.0), (3.5, 1.98, 0.0), (3.15, 1.65, 0.0),
        (2.95, 1.48, 0.0), (2.80, 1.36, 0.0), (2.65, 1.24, 0.0), (2.85, 1.15, 0.0),
        (3.25, 1.10, 0.0), (4.00, 1.09, 0.0), (5.80, 1.09, 0.0),
        # Off-axis & rattled TS
        (2.90, 1.42, 0.45), (2.75, 1.32, 0.75), (3.10, 1.60, 0.90),
    ]
    for idx, (dcge, zh, lat) in enumerate(ad_ge_pts):
        _, p_tip = make_geh3_tooltip(dcge, True, z_h=zh)
        p_tip[:, 0] += lat
        p_tip[0, 0] -= lat * 0.5
        p = np.vstack([pos_adr, p_tip])
        if idx >= 11:
            p = _rattle(p, rng, 0.03)
        snaps.append((f"adam_geh3_d{dcge:.2f}_z{zh:.2f}_x{lat:.2f}", p))
    label_and_save_dataset(out_dir, "train_ts_adamantane_geh3", "train", el_ad_ge, act_ad_ge, snaps, spin=1, resume=resume)

    # 6. DCB6Ge & DCB6 C2 Dimer Deposition on (100) Diradical Patch (broken-symmetry UKS S=0!)
    el_dir, pos_dir, r_idxs = make_100_dimer_patch(n_radicals=2)
    for use_ge, slug in [(True, "train_ts_100_dcb6ge"), (False, "train_ts_100_dcb6_ch")]:
        if smoke and not use_ge:
            continue
        el_tip, pos_tip = make_dcb6ge_tooltip(use_ge=use_ge, spent=False)
        el_comb = el_dir + el_tip
        act_comb = [0, 1] + list(range(len(el_dir), len(el_comb)))
        snaps = []
        # (z_c2, dz_carrier_retract, lateral_x, yaw_deg)
        pts_dep = [(4.2, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), (1.35, 2.2, 0.0, 0.0)] if smoke else [
            (4.50, 0.0, 0.0, 0.0), (3.40, 0.0, 0.0, 0.0), (2.70, 0.0, 0.0, 0.0),
            (2.25, 0.0, 0.0, 0.0), (1.90, 0.0, 0.0, 0.0), (1.60, 0.0, 0.0, 0.0),
            (1.38, 0.0, 0.0, 0.0), (1.35, 0.45, 0.0, 0.0), (1.32, 0.95, 0.0, 0.0),
            (1.30, 1.55, 0.0, 0.0), (1.28, 2.30, 0.0, 0.0), (1.28, 3.40, 0.0, 0.0),
            # Off-axis / twisted deposition & rattled TS
            (1.85, 0.0, 0.55, 0.0), (1.65, 0.25, 0.80, 15.0), (1.45, 0.80, 0.40, 10.0),
            (2.05, 0.0, 0.0, 25.0),
        ]
        for idx, (zc2, dretr, lx, yaw) in enumerate(pts_dep):
            pt = pos_tip.copy()
            # Rotate tip around Z by yaw
            if abs(yaw) > 1e-6:
                th = math.radians(yaw)
                rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
                pt = pt @ rz.T
            # Payload C2 sits at zc2; carrier (atoms 2..) retracts upward by dretr
            pt[:, 2] += zc2
            pt[2:, 2] += dretr
            pt[:, 0] += lx
            p = np.vstack([pos_dir, pt])
            if idx >= 12:
                p = _rattle(p, rng, 0.03)
            snaps.append((f"dep_z{zc2:.2f}_r{dretr:.2f}_x{lx:.2f}", p))
        label_and_save_dataset(
            out_dir,
            slug,
            "train",
            el_comb,
            act_comb,
            snaps,
            spin=0,
            broken_symmetry=True,
            radical_indices=r_idxs,
            resume=resume,
        )


def run_group_e_carved_cores(raw_cores_dir: Path, out_dir: Path, smoke: bool, resume: bool) -> None:
    print(f"\n=== Group E: Real Carved M10 DFT Cores ({raw_cores_dir}) ===", flush=True)
    files = sorted(Path(p) for p in glob.glob(str(raw_cores_dir / "*.json")))
    if not files:
        print("  (no raw carved core JSONs found; skipping Group E)", flush=True)
        return
    for fpath in files:
        ds = json.loads(fpath.read_text(encoding="utf-8"))
        if smoke and ds["name"] not in ("core_train_h_abs_a_nom", "core_train_dcb6ge_nom", "core_val_h_abs_20nm"):
            continue
        frames = ds["frames"][:2] if smoke else ds["frames"]
        snaps = [(fr["tag"], np.asarray(fr["positions"], dtype=np.float64)) for fr in frames]
        label_and_save_dataset(
            out_dir,
            ds["name"],
            ds["split"],
            ds["elements"],
            ds["active_indices"],
            snaps,
            spin=int(ds["spin"]),
            broken_symmetry=bool(ds.get("broken_symmetry", False)),
            radical_indices=ds.get("radical_indices") or None,
            resume=resume,
        )


def run_group_f_val_benchmarks(out_dir: Path, smoke: bool, resume: bool) -> None:
    print("\n=== Group F: Strictly Held-Out Unseen Validation & Barrier Benchmarks ===", flush=True)

    # 1. Unseen radical barrier benchmark: C2H6 + •CH3 -> C2H5• + CH4 (12 atoms, S=1)
    # Build ethane along Z: C0 at (0,0,0), C_back at (0,0,-1.54) with 3 H + 2 H on C0 + transferring H along +Z + •CH3
    el_eth = ["C", "C", "H", "H", "H", "H", "H", "H", "C", "H", "H", "H"]
    snaps = []
    eth_pts = [(5.5, 1.09), (2.68, 1.34), (5.5, 4.41)] if smoke else [
        (5.5, 1.09), (3.60, 1.11), (3.00, 1.18), (2.78, 1.28),
        (2.68, 1.34), (2.58, 1.30), (2.78, 1.44), (3.10, 1.90), (5.5, 4.41),
    ]
    r_xy = 1.09 * math.sqrt(8.0) / 3.0
    dz = 1.09 / 3.0
    for dcc, zh in eth_pts:
        # C0 at (0,0,0), bonded to C_back at (r_xy_cc, 0, -dz_cc) along tetrahedral angle from +Z
        c_back = np.array([1.54 * math.sqrt(8.0) / 3.0, 0.0, -1.54 / 3.0])
        u_cb = c_back / np.linalg.norm(c_back)
        p1 = np.array([-1.0 / 3.0, 0.0, -math.sqrt(8.0) / 3.0])
        p2 = np.array([0.0, 1.0, 0.0])
        pts = [[0.0, 0.0, 0.0], c_back.tolist()]
        for ang_deg in (120.0, 240.0):
            a = math.radians(ang_deg)
            pts.append([r_xy * math.cos(a), r_xy * math.sin(a), -dz])
        for k in range(3):
            a = k * 2.0 * math.pi / 3.0 + math.pi / 3.0
            dh = (1.0 / 3.0) * u_cb + (math.sqrt(8.0) / 3.0) * (math.cos(a) * p1 + math.sin(a) * p2)
            pts.append((c_back + 1.09 * dh).tolist())
        pts.append([0.0, 0.0, zh])
        _, p_ch3 = make_tetra_ch3(dcc, pointing_plus_z=False)
        p = np.vstack([np.array(pts), p_ch3])
        snaps.append((f"eth_d{dcc:.2f}_z{zh:.2f}", p))
    label_and_save_dataset(out_dir, "val_ts_c2h6_ch3_barrier", "val", el_eth, list(range(len(el_eth))), snaps, spin=1, resume=resume)

    # 2. Unseen Diamantane H-Abs TS scan (C14H19-H + •C≡CH, 37 atoms, S=1)
    el_d, pos_d = make_diamantane(radical=False)
    # Find apical H (highest Z > 0.8 near x=y=0)
    apex_h = max(range(len(el_d)), key=lambda i: pos_d[i, 2] if el_d[i] == "H" else -99.0)
    el_et, _ = make_ethynyl_tip(4.0, hydrogenated=False)
    el_dh = el_d + el_et
    act_dh = [apex_h, len(el_d), len(el_d) + 1, len(el_d) + 2]
    snaps = []
    dh_pts = [(5.4, 1.09), (2.65, 1.28), (5.4, 4.33)] if smoke else [
        (5.4, 1.09), (3.50, 1.12), (2.95, 1.20), (2.70, 1.28),
        (2.55, 1.28), (2.65, 1.48), (3.10, 2.02), (5.40, 4.33),
    ]
    for dcc, zh in dh_pts:
        p_surf = pos_d.copy()
        p_surf[apex_h] = [0.0, 0.0, zh]
        _, p_tip = make_ethynyl_tip(dcc, hydrogenated=False)
        snaps.append((f"diam_habs_d{dcc:.2f}_z{zh:.2f}", np.vstack([p_surf, p_tip])))
    label_and_save_dataset(out_dir, "val_ts_diamantane_h_abs", "val", el_dh, act_dh, snaps, spin=1, resume=resume)

    # 3. Unseen Diamantane GeH3 H-Donation TS scan (C14H19• + H3Ge-CH3, 41 atoms, S=1)
    el_dr, pos_dr = make_diamantane(radical=True)
    el_gt, _ = make_geh3_tooltip(5.0, True)
    el_dg = el_dr + el_gt
    act_dg = list(range(len(el_dr), len(el_dg)))
    snaps = []
    dg_pts = [(5.8, 4.27), (2.85, 1.38), (5.8, 1.09)] if smoke else [
        (5.8, 4.27), (3.80, 2.28), (3.15, 1.64), (2.90, 1.42),
        (2.75, 1.30), (2.95, 1.15), (3.60, 1.09), (5.80, 1.09),
    ]
    for dcge, zh in dg_pts:
        _, p_tip = make_geh3_tooltip(dcge, True, z_h=zh)
        snaps.append((f"diam_geh3_d{dcge:.2f}_z{zh:.2f}", np.vstack([pos_dr, p_tip])))
    label_and_save_dataset(out_dir, "val_ts_diamantane_geh3", "val", el_dg, act_dg, snaps, spin=1, resume=resume)


def make_ethynyl_shank_tooltip(hydrogenated: bool = False) -> tuple[list[str], np.ndarray]:
    """Exact 15/16-atom eutactic H-Abs tooltip: •C≡C-C(CH3)3 (or spent H-C≡C-C(CH3)3)."""
    elems = ["C", "C", "C"]
    pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.0, 2.67]]
    if hydrogenated:
        elems.insert(0, "H")
        pts.insert(0, [0.0, 0.0, -1.07])
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0
        dr = np.array([math.cos(ang), math.sin(ang), 0.0])
        dt = np.array([-math.sin(ang), math.cos(ang), 0.0])
        bp = np.array([0.0, 0.0, 2.67]) + dr * 1.45 + np.array([0.0, 0.0, 0.51])
        elems.append("C")
        pts.append(bp.tolist())
        for hoff in (
            dr * 0.48 + dt * 0.85 + np.array([0.0, 0.0, 0.45]),
            dr * 0.48 - dt * 0.85 + np.array([0.0, 0.0, 0.45]),
            np.array([0.0, 0.0, 1.09]),
        ):
            elems.append("H")
            pts.append((bp + hoff).tolist())
    return elems, np.array(pts, dtype=np.float64)


def run_group_g_shank_and_relaxed_tips(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group G: Full 15/16-Atom H-Abs Shank & Relaxed Ge-Ge DCB6Ge Tooltips ===", flush=True)
    # 1. Loaded & spent full 15/16-atom H-Abs tooltip (•C≡C-C(CH3)3 & H-C≡C-C(CH3)3)
    for hyd, slug, sp in [(False, "train_tip_habs_shank_loaded", 1), (True, "train_tip_habs_shank_spent", 0)]:
        elems, pos = make_ethynyl_shank_tooltip(hydrogenated=hyd)
        snaps = [("eq", pos)]
        # Include isotropic/axial strain + mild & strong rattles (prevents shank bond fracture under load!)
        for s in (0.94, 0.97, 1.03, 1.07):
            snaps.append((f"scale_{s:.2f}", pos * s))
        n_rat = 3 if smoke else 16
        for k in range(n_rat):
            sig = 0.045 if k < n_rat // 2 else 0.11
            snaps.append((f"rattle_{k:02d}", _rattle(pos, rng, sig)))
        label_and_save_dataset(out_dir, slug, "train", elems, list(range(len(elems))), snaps, spin=sp, resume=resume)

    # 2. Relaxed Ge-Ge spacing DCB6Ge loaded & spent (Ge-Ge from 1.90 to 2.55 Å + rattles)
    for spent, slug, bs, r_idx in [
        (False, "train_tip_dcb6ge_relaxed_loaded", False, None),
        (True, "train_tip_dcb6ge_relaxed_spent", True, [0, 1]),
    ]:
        elems, pos = make_dcb6ge_tooltip(use_ge=True, spent=spent)
        # Relax Ge x-spacing from +/-0.70 (1.40 Å) to +/-1.18 (2.36 Å) & widen ring slightly
        ge_i0 = 2 if not spent else 0
        pos_rel = pos.copy()
        pos_rel[ge_i0, 0] = -1.18
        pos_rel[ge_i0 + 1, 0] = 1.18
        snaps = [("rel_2.36", pos_rel)]
        for ge_half in (0.95, 1.08, 1.25):
            p = pos_rel.copy()
            p[ge_i0, 0] = -ge_half
            p[ge_i0 + 1, 0] = ge_half
            snaps.append((f"ge_{2*ge_half:.2f}", p))
        n_rat = 2 if smoke else 10
        for k in range(n_rat):
            snaps.append((f"rattle_{k:02d}", _rattle(pos_rel, rng, 0.05 if k < n_rat // 2 else 0.10)))
        label_and_save_dataset(
            out_dir, slug, "train", elems, list(range(len(elems))), snaps, spin=0, broken_symmetry=bs, radical_indices=r_idx, resume=resume
        )


def make_nanodiamond_c35h36(radical: bool = False) -> tuple[list[str], np.ndarray]:
    """Exact Td octahedral nanodiamond C35H36 (or radical C35H35•), 34 C neighbors inside 5.0 Å."""
    a = 3.567
    bp = np.array(
        [
            [0, 0, 0], [0.25, 0.25, 0.25],
            [0, 0.5, 0.5], [0.25, 0.75, 0.75],
            [0.5, 0, 0.5], [0.75, 0.25, 0.75],
            [0.5, 0.5, 0], [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    ) * a
    lat = np.array(
        [b + np.array([ix, iy, iz]) * a for ix in range(-3, 4) for iy in range(-3, 4) for iz in range(-3, 4) for b in bp]
    )
    cs = lat[np.linalg.norm(lat, axis=1) <= 3.1]
    for _ in range(4):
        keep = [
            i
            for i in range(len(cs))
            if np.sum((np.linalg.norm(cs - cs[i], axis=1) > 0.1) & (np.linalg.norm(cs - cs[i], axis=1) < 1.8)) >= 2
        ]
        cs = cs[keep]
    while True:
        added = False
        for p in lat:
            if np.any(np.linalg.norm(cs - p, axis=1) < 0.15):
                continue
            if np.sum((np.linalg.norm(cs - p, axis=1) > 1.3) & (np.linalg.norm(cs - p, axis=1) < 1.75)) >= 2:
                cs = np.vstack([cs, p[None, :]])
                added = True
        if not added:
            break
    elems = ["C"] * len(cs)
    pts = list(cs)
    for p in cs:
        d = np.linalg.norm(lat - p, axis=1)
        for q in lat[(d > 1.3) & (d < 1.75)]:
            if not np.any(np.linalg.norm(cs - q, axis=1) < 0.2):
                elems.append("H")
                pts.append(p + (q - p) / np.linalg.norm(q - p) * 1.09)
    if radical:
        elems.pop()
        pts.pop()
    pos = np.array(pts, dtype=np.float64)
    return elems, pos


def run_group_h_bulk_nanodiamond(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group H: Bulk Nanodiamond C35H36 / C35H35• (Full 3rd-Shell 34-C Bulk Density) ===", flush=True)
    # 1. Closed-shell C35H36 (71 atoms, S=0) — eq + isotropic/shear strains + 300-600K rattles
    el_nd, pos_nd = make_nanodiamond_c35h36(radical=False)
    snaps = [("eq", pos_nd)]
    if not smoke:
        for s in (0.96, 0.98, 1.02, 1.04):
            snaps.append((f"iso_{s:.2f}", pos_nd * s))
        # Uniaxial + shear strain frames for exact bulk elastic tensor
        p_sh = pos_nd.copy()
        p_sh[:, 0] += 0.04 * p_sh[:, 1]
        snaps.append(("shear_xy", p_sh))
    n_rat = 1 if smoke else 6
    for k in range(n_rat):
        snaps.append((f"rattle_{k:02d}", _rattle(pos_nd, rng, 0.04 if k < n_rat // 2 else 0.08)))
    label_and_save_dataset(
        out_dir, "train_bulk_nanodiamond_c35h36", "train", el_nd, list(range(len(el_nd))), snaps, spin=0, resume=resume
    )

    # 2. Radical nanodiamond C35H35• (70 atoms, S=1) — eq + rattles
    el_ndr, pos_ndr = make_nanodiamond_c35h36(radical=True)
    snaps = [("eq", pos_ndr)]
    for k in range(1 if smoke else 5):
        snaps.append((f"rattle_{k:02d}", _rattle(pos_ndr, rng, 0.045 if k % 2 == 0 else 0.085)))
    label_and_save_dataset(
        out_dir, "train_rad_nanodiamond_c35h35", "train", el_ndr, list(range(len(el_ndr))), snaps, spin=1, resume=resume
    )


def make_eutactic_geh3_tooltip(z_ge: float, z_h: float | None = None) -> tuple[list[str], np.ndarray]:
    """Exact eutactic mechanosynthesis.rs GeH3 tooltip geometry (H-Ge-CH3 along Z)."""
    zh = (z_ge - 1.53) if z_h is None else z_h
    elems = ["H", "Ge", "C", "H", "H", "H", "H", "H"]
    pts = [
        [0.0, 0.0, zh],
        [0.0, 0.0, z_ge],
        [0.0, 0.0, z_ge + 1.94],
        [1.44, 0.0, z_ge + 0.51],
        [-1.44, 0.0, z_ge + 0.51],
    ]
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0 + math.pi / 6.0
        pts.append([1.03 * math.cos(ang), 1.03 * math.sin(ang), z_ge + 2.30])
    return elems, np.array(pts, dtype=np.float64)


def run_group_i_exact_mechanosynth_motifs(out_dir: Path, smoke: bool, resume: bool, rng: np.random.Generator) -> None:
    print("\n=== Group I: Exact eutactic GeH3 Geometry & (100) 2x1 Reconstructed Dimer ===", flush=True)
    # 1. Exact eutactic GeH3 H-donation onto CH3• (12 atoms, S=1) + isolated rattled tooltip
    el_c1, _ = make_tetra_ch3(0.0, True)
    el_gt, pos_gt = make_eutactic_geh3_tooltip(1.53)
    snaps_iso = [("eq", pos_gt)]
    for k in range(2 if smoke else 10):
        snaps_iso.append((f"rattle_{k:02d}", _rattle(pos_gt, rng, 0.05 if k < 5 else 0.11)))
    label_and_save_dataset(
        out_dir, "train_tip_geh3_eutactic_iso", "train", el_gt, list(range(len(el_gt))), snaps_iso, spin=0, resume=resume
    )

    el_comb = el_c1 + el_gt
    snaps_ts = []
    for dcge, zh in ([(5.5, 3.97), (2.80, 1.38), (5.5, 1.09)] if smoke else [
        (5.5, 3.97), (3.80, 2.27), (3.20, 1.68), (2.95, 1.48), (2.75, 1.35),
        (2.55, 1.24), (2.40, 1.16), (2.65, 1.12), (3.10, 1.10), (4.00, 1.09), (5.50, 1.09),
        (2.80, 1.40), (2.60, 1.30), (2.90, 1.50),
    ]):
        _, p1 = make_tetra_ch3(0.0, True)
        _, pt = make_eutactic_geh3_tooltip(dcge, z_h=zh)
        p = np.vstack([p1, pt])
        if len(snaps_ts) >= 11:
            p = _rattle(p, rng, 0.04)
        snaps_ts.append((f"euge_d{dcge:.2f}_z{zh:.2f}", p))
    label_and_save_dataset(
        out_dir, "train_ts_geh3_eutactic_exact", "train", el_comb, list(range(len(el_comb))), snaps_ts, spin=1, resume=resume
    )

    # 2. (100) 2x1 reconstructed C-C surface dimer (d_CC = 1.62-1.72 Å, closed-shell & monoradical!)
    el_p, pos_p, _ = make_100_dimer_patch(n_radicals=0)
    # Pull surface carbons 0 and 1 inward along X from +/-1.26 Å to +/-0.82 Å (reconstructed 2x1 dimer bond = 1.64 Å!)
    # and move their top H's cleanly above them.
    pos_2x1 = pos_p.copy()
    for ci, sgn in ((0, -1.0), (1, 1.0)):
        old_x = pos_2x1[ci, 0]
        new_x = sgn * 0.82
        dx = new_x - old_x
        pos_2x1[ci, 0] = new_x
        # shift hydrogens bonded to ci
        for j in range(len(el_p)):
            if el_p[j] == "H" and np.linalg.norm(pos_p[j] - pos_p[ci]) < 1.35:
                pos_2x1[j, 0] += dx
                # push outward-most H slightly upward to avoid clash
                if abs(pos_2x1[j, 0]) < 0.7:
                    pos_2x1[j] = pos_2x1[ci] + np.array([sgn * 0.35, 0.0, 1.03])
    # Wait: on reconstructed (100) 2x1:H monohydride dimer, each surface C has ONLY 1 H (not 2)!
    # Keep only the 1 top H per surface carbon (drop the 2 inner redundant H's -> exact C9H12 2x1:H monohydride!)
    keep_idx = []
    for j in range(len(el_p)):
        if el_p[j] == "H":
            # check if it's one of the two outward H's on C0 or C1 (drop inner if two H's on C0/C1)
            d0 = np.linalg.norm(pos_p[j] - pos_p[0])
            d1 = np.linalg.norm(pos_p[j] - pos_p[1])
            if (d0 < 1.35 and pos_p[j, 0] < pos_p[0, 0] - 0.3) or (d1 < 1.35 and pos_p[j, 0] > pos_p[1, 0] + 0.3):
                continue
        keep_idx.append(j)
    el_2x1 = [el_p[j] for j in keep_idx]
    pos_2x1 = pos_2x1[keep_idx]
    snaps_2x1 = [("eq_1.64", pos_2x1)]
    for d_dim in (1.54, 1.72, 1.85):
        p = pos_2x1.copy()
        delta = 0.5 * d_dim - 0.82
        p[0, 0] -= delta
        p[1, 0] += delta
        snaps_2x1.append((f"dimer_{d_dim:.2f}", p))
    for k in range(2 if smoke else 10):
        snaps_2x1.append((f"rattle_{k:02d}", _rattle(pos_2x1, rng, 0.045 if k < 5 else 0.095)))
    label_and_save_dataset(
        out_dir, "train_surf_100_2x1_reconstructed", "train", el_2x1, list(range(len(el_2x1))), snaps_2x1, spin=0, resume=resume
    )

    # 3. C=C epitaxial dimer (deposited C2 on (100) surface, closed-shell singlet -> teaches C=C 1.36 Å stiffness!)
    el_dir, pos_dir, _ = make_100_dimer_patch(n_radicals=2)
    el_epi = el_dir + ["C", "C"]
    pos_epi = np.vstack([pos_dir, [[-0.68, 0.0, 1.25], [0.68, 0.0, 1.25]]])
    snaps_epi = [("eq_1.36", pos_epi)]
    for dcc in (1.28, 1.46, 1.58):
        p = pos_epi.copy()
        p[-2, 0] = -0.5 * dcc
        p[-1, 0] = 0.5 * dcc
        snaps_epi.append((f"cc_{dcc:.2f}", p))
    for k in range(2 if smoke else 10):
        snaps_epi.append((f"rattle_{k:02d}", _rattle(pos_epi, rng, 0.045 if k < 5 else 0.095)))
    label_and_save_dataset(
        out_dir, "train_surf_100_epitaxial_c2_dimer", "train", el_epi, list(range(len(el_epi))), snaps_epi, spin=0, resume=resume
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate GPU4PySCF UKS wB97M-D3(BJ)/def2-SVP dataset for EREACT01 v2."
    )
    parser.add_argument("--out", required=True, help="Output directory for labeled JSON datasets")
    parser.add_argument("--raw-cores", default=None, help="Directory of unlabeled carved M10 cores")
    parser.add_argument("--groups", default="A,B,C,D,E,F", help="Comma-separated groups to run (default: A,B,C,D,E,F)")
    parser.add_argument("--smoke", action="store_true", help="Fast ~40s smoke run verifying every group end-to-end")
    parser.add_argument("--no-resume", action="store_true", help="Recompute existing JSON files")
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args()

    out_dir = Path(args.out)
    resume = not args.no_resume
    groups = {g.strip().upper() for g in args.groups.split(",") if g.strip()}
    rng = np.random.default_rng(args.seed)

    t_all = time.perf_counter()
    print(f"Teacher: {TEACHER_LABEL} | groups={sorted(groups)} | smoke={args.smoke} | out={out_dir}", flush=True)

    if "A" in groups:
        run_group_a_pair_scans(out_dir, args.smoke, resume)
    if "B" in groups:
        run_group_b_bulk_surfaces(out_dir, args.smoke, resume, rng)
    if "C" in groups:
        run_group_c_tooltips(out_dir, args.smoke, resume, rng)
    if "D" in groups:
        run_group_d_reactive_ts(out_dir, args.smoke, resume, rng)
    if "E" in groups and args.raw_cores:
        run_group_e_carved_cores(Path(args.raw_cores), out_dir, args.smoke, resume)
    if "F" in groups:
        run_group_f_val_benchmarks(out_dir, args.smoke, resume)
    if "G" in groups:
        run_group_g_shank_and_relaxed_tips(out_dir, args.smoke, resume, rng)
    if "H" in groups:
        run_group_h_bulk_nanodiamond(out_dir, args.smoke, resume, rng)
    if "I" in groups:
        run_group_i_exact_mechanosynth_motifs(out_dir, args.smoke, resume, rng)

    print(f"\nAll requested UKS wB97M-D3(BJ) datasets complete in {(time.perf_counter() - t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()

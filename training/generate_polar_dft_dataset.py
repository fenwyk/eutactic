#!/usr/bin/env python3
"""Ab-initio Kohn-Sham DFT (PySCF RKS-DF PBE/def2-SVP) dataset generator for eutactic's
Environment-Aware Polar Surface Physics solver (`EPOLR001`).

Covers all 12 eutactic elements {C, H, Si, Ge, N, O, F, S, P, Al, B, Cl} across:
  - Diamondoid sp3 surface functional groups (-H, -F, -CF2, -CF3, -OH, =O, -COOH, -NH2, -SH, -Cl, -CN, -PH2, -BH2, -AlH2)
  - Aromatic, conjugated sp2, sp, and pyramidalized/curved CNT-cap motifs
  - Silicon / Silicon-Carbide / Silica / Silicon-Nitride heterojunctions (Si, O, N, C, F, Cl)
  - Germanium mechanosynthetic tooltip & Si/Ge/C heterojunction clusters
  - Boron Nitride (h-BN & c-BN) and Aluminum oxide/nitride/carbide interfaces
  - Phosphorus & Sulfur polar groups (thiols, thioethers, sulfoxides, sulfones, phosphines, phosphates)
  - Mechanically strained (+/-6-8% stretch/compression & angular shear) geometries
  - Strictly held-out unseen validation clusters (`split="val"`) spanning all 12 elements

For every converged closed-shell cluster, computes:
  1. Exact Kohn-Sham DFT molecular dipole moment mu_DFT (e * Angstrom)
  2. Exact analytical DFT electrostatic potential V_DFT(r) (eV/e) on 3 vdW shells (1.4x, 1.8x, 2.2x r_vdW)
  3. Exact Hirshfeld atomic charges q_Hirsh (from free-atom PBE/def2-SVP densities)
  4. Exact Hirshfeld-Regularized DFT ESP (HRESP) charges q_HRESP reproducing V_DFT and mu_DFT

All outputs come from Apache-2.0 PySCF PBE/def2-SVP and are clean to license `MIT OR Apache-2.0`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

BOHR_TO_A = 0.529177210903
HA_TO_EV = 27.211386245988
COULOMB_EV_A = 14.39964547842567

COV_RAD = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ge": 1.20,
}

VDW_RAD = {
    "H": 1.20,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "Al": 1.84,
    "Si": 2.10,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Ge": 2.11,
}

ATOMIC_Z = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ge": 32,
}

# Spin multiplicities (2S) of neutral ground-state free atoms for Hirshfeld promolecule densities.
ATOM_SPIN = {
    "H": 1,
    "B": 1,
    "C": 2,
    "N": 3,
    "O": 2,
    "F": 1,
    "Al": 1,
    "Si": 2,
    "P": 3,
    "S": 2,
    "Cl": 1,
    "Ge": 2,
}


@dataclass
class ClusterSpec:
    name: str
    split: str
    family: str
    elements: List[str]
    positions: np.ndarray  # [N, 3] in Angstrom
    bonds: List[Tuple[int, int, int]]  # (u, v, order: 1=single, 2=double, 3=triple, 4=aromatic)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])


def bond_len(e1: str, e2: str, order: int = 1) -> float:
    mult = {1: 1.0, 2: 0.87, 3: 0.78, 4: 0.92}.get(order, 1.0)
    return max(0.74, (COV_RAD[e1] + COV_RAD[e2]) * mult)


def ortho_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    x = unit(np.cross(ref, z))
    y = np.cross(z, x)
    return x, y, z


class MolBuilder:
    """Clean 3D procedural builder generating valid, clash-free covalent clusters."""

    def __init__(self) -> None:
        self.elements: List[str] = []
        self.positions: List[np.ndarray] = []
        self.bonds: List[Tuple[int, int, int]] = []

    def add(self, el: str, pos: np.ndarray) -> int:
        idx = len(self.elements)
        self.elements.append(el)
        self.positions.append(np.array(pos, dtype=np.float64))
        return idx

    def bond(self, u: int, v: int, order: int = 1) -> None:
        if u > v:
            u, v = v, u
        if (u, v, order) not in self.bonds:
            self.bonds.append((u, v, order))

    def attach(self, parent: int, el: str, direction: np.ndarray, order: int = 1, scale: float = 1.0) -> int:
        d = unit(direction)
        r = bond_len(self.elements[parent], el, order) * scale
        idx = self.add(el, self.positions[parent] + d * r)
        self.bond(parent, idx, order)
        return idx

    def attach_group(self, parent: int, group: str, direction: np.ndarray, phi: float = 0.0) -> int:
        """Attaches a complete, closed-shell neutral functional group along `direction`."""
        x, y, z = ortho_basis(direction)
        cos_p, sin_p = math.cos(phi), math.sin(phi)
        u = x * cos_p + y * sin_p
        v = -x * sin_p + y * cos_p

        if group in ("H", "F", "Cl"):
            return self.attach(parent, group, z)
        if group == "OH":
            o = self.attach(parent, "O", z)
            self.attach(o, "H", math.cos(math.radians(70.5)) * z + math.sin(math.radians(70.5)) * u)
            return o
        if group == "SH":
            s = self.attach(parent, "S", z)
            self.attach(s, "H", math.cos(math.radians(82.0)) * z + math.sin(math.radians(82.0)) * u)
            return s
        if group == "NH2":
            n = self.attach(parent, "N", z)
            for ang in (0.0, 2.0 * math.pi / 3.0):
                d = 0.35 * z + 0.936 * (math.cos(ang) * u + math.sin(ang) * v)
                self.attach(n, "H", d)
            return n
        if group == "PH2":
            p = self.attach(parent, "P", z)
            for ang in (0.0, math.pi * 0.62):
                d = 0.20 * z + 0.98 * (math.cos(ang) * u + math.sin(ang) * v)
                self.attach(p, "H", d)
            return p
        if group in ("CH3", "CF3", "CCl3", "SiH3", "SiF3", "GeH3", "GeF3"):
            core_el = "Si" if group.startswith("Si") else ("Ge" if group.startswith("Ge") else "C")
            cap_el = "F" if "F" in group else ("Cl" if "Cl" in group else "H")
            c = self.attach(parent, core_el, z)
            for k in range(3):
                ang = k * (2.0 * math.pi / 3.0) + 0.35
                d = (1.0 / 3.0) * z + (math.sqrt(8.0) / 3.0) * (math.cos(ang) * u + math.sin(ang) * v)
                self.attach(c, cap_el, d)
            return c
        if group == "BH2":
            b = self.attach(parent, "B", z)
            for sgn in (-1.0, 1.0):
                self.attach(b, "H", 0.5 * z + 0.866 * sgn * u)
            return b
        if group == "BF2":
            b = self.attach(parent, "B", z)
            for sgn in (-1.0, 1.0):
                self.attach(b, "F", 0.5 * z + 0.866 * sgn * u)
            return b
        if group == "AlH2":
            al = self.attach(parent, "Al", z)
            for sgn in (-1.0, 1.0):
                self.attach(al, "H", 0.5 * z + 0.866 * sgn * u)
            return al
        if group == "AlF2":
            al = self.attach(parent, "Al", z)
            for sgn in (-1.0, 1.0):
                self.attach(al, "F", 0.5 * z + 0.866 * sgn * u)
            return al
        if group == "CN":
            c = self.attach(parent, "C", z)
            self.attach(c, "N", z, order=3)
            return c
        if group == "CHO":
            c = self.attach(parent, "C", z)
            self.attach(c, "O", 0.5 * z + 0.866 * u, order=2)
            self.attach(c, "H", 0.5 * z - 0.866 * u, order=1)
            return c
        if group == "COOH":
            c = self.attach(parent, "C", z)
            self.attach(c, "O", 0.5 * z + 0.866 * u, order=2)
            o = self.attach(c, "O", 0.5 * z - 0.866 * u, order=1)
            self.attach(o, "H", 0.85 * z - 0.52 * u, order=1)
            return c
        if group == "OCH3":
            o = self.attach(parent, "O", z)
            d_c = math.cos(math.radians(70.5)) * z + math.sin(math.radians(70.5)) * u
            self.attach_group(o, "CH3", d_c, phi + 0.4)
            return o
        if group == "SCH3":
            s = self.attach(parent, "S", z)
            d_c = math.cos(math.radians(80.0)) * z + math.sin(math.radians(80.0)) * u
            self.attach_group(s, "CH3", d_c, phi + 0.4)
            return s
        if group == "OSiH3":
            o = self.attach(parent, "O", z)
            d_s = math.cos(math.radians(45.0)) * z + math.sin(math.radians(45.0)) * u
            self.attach_group(o, "SiH3", d_s, phi + 0.2)
            return o
        if group == "POH2O":  # -P(=O)(OH)H -> closed shell
            p = self.attach(parent, "P", z)
            self.attach(p, "O", (1.0 / 3.0) * z + (math.sqrt(8.0) / 3.0) * u, order=2)
            o = self.attach(p, "O", (1.0 / 3.0) * z + (math.sqrt(8.0) / 3.0) * (-0.5 * u + 0.866 * v), order=1)
            self.attach(o, "H", z - 0.2 * u + 0.5 * v, order=1)
            self.attach(p, "H", (1.0 / 3.0) * z + (math.sqrt(8.0) / 3.0) * (-0.5 * u - 0.866 * v), order=1)
            return p
        raise ValueError(f"unknown group: {group}")

    def build(self, name: str, split: str, family: str) -> ClusterSpec:
        return ClusterSpec(
            name=name,
            split=split,
            family=family,
            elements=list(self.elements),
            positions=np.array(self.positions, dtype=np.float64),
            bonds=list(self.bonds),
        )


def tet_dirs() -> List[np.ndarray]:
    return [
        unit(np.array([1.0, 1.0, 1.0])),
        unit(np.array([1.0, -1.0, -1.0])),
        unit(np.array([-1.0, 1.0, -1.0])),
        unit(np.array([-1.0, -1.0, 1.0])),
    ]


def make_tetrahedral(name: str, split: str, family: str, center: str, ligands: List[str]) -> ClusterSpec:
    b = MolBuilder()
    c = b.add(center, np.zeros(3))
    for k, (d, g) in enumerate(zip(tet_dirs(), ligands)):
        b.attach_group(c, g, d, phi=k * 0.7)
    return b.build(name, split, family)


def make_trigonal(name: str, split: str, family: str, center: str, ligands: List[str], pyramid_z: float = 0.0) -> ClusterSpec:
    b = MolBuilder()
    c = b.add(center, np.zeros(3))
    for k, g in enumerate(ligands):
        ang = k * (2.0 * math.pi / 3.0)
        d = unit(np.array([math.cos(ang), math.sin(ang), pyramid_z]))
        b.attach_group(c, g, d, phi=k * 0.6)
    return b.build(name, split, family)


def make_dimer_chain(
    name: str,
    split: str,
    family: str,
    e1: str,
    e2: str,
    lig1: List[str],
    lig2: List[str],
    order: int = 1,
) -> ClusterSpec:
    b = MolBuilder()
    a1 = b.add(e1, np.zeros(3))
    a2 = b.attach(a1, e2, np.array([1.0, 0.0, 0.0]), order=order)
    if order == 1:
        # Staggered tetrahedral/pyramidal substituents
        for k, g in enumerate(lig1):
            ang = k * (2.0 * math.pi / max(len(lig1), 1))
            d = unit(np.array([-0.34, 0.94 * math.cos(ang), 0.94 * math.sin(ang)]))
            b.attach_group(a1, g, d, phi=0.2 * k)
        for k, g in enumerate(lig2):
            ang = k * (2.0 * math.pi / max(len(lig2), 1)) + math.pi / 3.0
            d = unit(np.array([0.34, 0.94 * math.cos(ang), 0.94 * math.sin(ang)]))
            b.attach_group(a2, g, d, phi=0.2 * k + 0.5)
    elif order == 2:
        for k, g in enumerate(lig1):
            sgn = 1.0 if k == 0 else -1.0
            b.attach_group(a1, g, unit(np.array([-0.5, 0.866 * sgn, 0.0])), phi=0.3 * k)
        for k, g in enumerate(lig2):
            sgn = 1.0 if k == 0 else -1.0
            b.attach_group(a2, g, unit(np.array([0.5, 0.866 * sgn, 0.0])), phi=0.3 * k)
    else:
        if lig1:
            b.attach_group(a1, lig1[0], np.array([-1.0, 0.0, 0.0]))
        if lig2:
            b.attach_group(a2, lig2[0], np.array([1.0, 0.0, 0.0]))
    return b.build(name, split, family)


def make_bridge(
    name: str,
    split: str,
    family: str,
    bridge_el: str,
    left_el: str,
    right_el: str,
    left_ligs: List[str],
    right_ligs: List[str],
    angle_deg: float = 112.0,
) -> ClusterSpec:
    """Creates L3-X-B-Y-R3 (e.g. ethers C-O-C, siloxanes Si-O-Si, thioethers C-S-C, amines C-NH-C)."""
    b = MolBuilder()
    br = b.add(bridge_el, np.zeros(3))
    half = math.radians(angle_deg * 0.5)
    dl = np.array([-math.sin(half), math.cos(half), 0.0])
    dr = np.array([math.sin(half), math.cos(half), 0.0])
    if bridge_el in ("N", "P"):
        b.attach(br, "H", np.array([0.0, -0.75, 0.66]))
    elif bridge_el in ("C", "Si", "Ge"):
        b.attach(br, "H", np.array([0.0, -0.58, 0.81]))
        b.attach(br, "H", np.array([0.0, -0.58, -0.81]))

    for core_el, d_arm, ligs, sign in ((left_el, dl, left_ligs, -1.0), (right_el, dr, right_ligs, 1.0)):
        c = b.attach(br, core_el, d_arm)
        x, y, z = ortho_basis(d_arm)
        for k, g in enumerate(ligs):
            ang = k * (2.0 * math.pi / max(len(ligs), 1)) + (0.3 if sign > 0 else 0.0)
            d = unit(0.35 * z + 0.936 * (math.cos(ang) * x + math.sin(ang) * y))
            b.attach_group(c, g, d, phi=0.25 * k)
    return b.build(name, split, family)


def make_six_ring(
    name: str,
    split: str,
    family: str,
    ring_els: List[str],
    subs: List[str],
    aromatic: bool = True,
    bowl_z: float = 0.0,
) -> ClusterSpec:
    """6-membered aromatic, borazine/AlN, siloxane, or curved CNT-like pyramidalized ring."""
    b = MolBuilder()
    n = 6
    # Estimate ring radius from mean bond length.
    mean_bl = float(np.mean([bond_len(ring_els[i], ring_els[(i + 1) % n], 4 if aromatic else 1) for i in range(n)]))
    rad = mean_bl
    ids = []
    for i in range(n):
        ang = i * (2.0 * math.pi / n)
        z = bowl_z * (1.0 if i % 2 == 0 else -1.0) if not aromatic else bowl_z
        ids.append(b.add(ring_els[i], np.array([rad * math.cos(ang), rad * math.sin(ang), z])))
    for i in range(n):
        j = (i + 1) % n
        b.bond(ids[i], ids[j], 4 if aromatic else 1)
    for i in range(n):
        el = ring_els[i]
        sub = subs[i]
        if sub == "":
            continue
        ang = i * (2.0 * math.pi / n)
        rad_dir = np.array([math.cos(ang), math.sin(ang), 0.0])
        if aromatic:
            # Pyramidalized curved-CNT cap tilts outward normal into +Z.
            d_out = unit(rad_dir + np.array([0.0, 0.0, bowl_z * 1.4]))
            b.attach_group(ids[i], sub, d_out, phi=i * 0.5)
        else:
            # Saturated ring (e.g. siloxane (H2SiO)3 or cyclohexane): attach 2 groups on tetravalent atoms.
            if el in ("C", "Si", "Ge"):
                d_eq = unit(rad_dir * 0.85 + np.array([0.0, 0.0, 0.52 * (1.0 if i % 2 == 0 else -1.0)]))
                d_ax = unit(rad_dir * 0.25 + np.array([0.0, 0.0, -0.96 * (1.0 if i % 2 == 0 else -1.0)]))
                if "," in sub:
                    s1, s2 = sub.split(",")
                else:
                    s1, s2 = sub, "H"
                b.attach_group(ids[i], s1, d_eq, phi=0.2)
                b.attach_group(ids[i], s2, d_ax, phi=0.8)
            elif el in ("N", "P", "B", "Al"):
                b.attach_group(ids[i], sub, unit(rad_dir + np.array([0.0, 0.0, 0.2])))
    return b.build(name, split, family)


def make_adamantane(
    name: str,
    split: str,
    family: str,
    bridgehead_els: List[str],  # len 4
    bridge_els: List[str],  # len 6
    bridgehead_subs: List[str],  # len 4
    bridge_subs: List[Tuple[str, str]],  # len 6
    scale: float = 1.0,
) -> ClusterSpec:
    """Diamondoid adamantane cage (10 cage atoms + 16 surface substituents = 26-35 atoms)
    representing exact diamond / SiC / Ge-doped (111) nanocrystal surface facets!"""
    # Exact tetrahedral diamond lattice coordinates (a = 3.567 A -> C-C = 1.544 A).
    a = 3.567 * scale
    q = a * 0.25
    bh_coords = [
        np.array([q, q, q]),
        np.array([q, -q, -q]),
        np.array([-q, q, -q]),
        np.array([-q, -q, q]),
    ]
    br_coords = [
        np.array([2 * q, 0.0, 0.0]),   # connects 0, 1
        np.array([0.0, 2 * q, 0.0]),   # connects 0, 2
        np.array([0.0, 0.0, 2 * q]),   # connects 0, 3
        np.array([0.0, 0.0, -2 * q]),  # connects 1, 2
        np.array([0.0, -2 * q, 0.0]),  # connects 1, 3
        np.array([-2 * q, 0.0, 0.0]),  # connects 2, 3
    ]
    br_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    b = MolBuilder()
    bh_ids = [b.add(el, pos) for el, pos in zip(bridgehead_els, bh_coords)]
    br_ids = [b.add(el, pos) for el, pos in zip(bridge_els, br_coords)]
    for br_i, (u, v) in enumerate(br_pairs):
        b.bond(br_ids[br_i], bh_ids[u], 1)
        b.bond(br_ids[br_i], bh_ids[v], 1)

    for k, (idx, pos, sub) in enumerate(zip(bh_ids, bh_coords, bridgehead_subs)):
        if sub:
            b.attach_group(idx, sub, unit(pos), phi=k * 0.5)

    for k, (idx, pos, (u, v), (s1, s2)) in enumerate(zip(br_ids, br_coords, br_pairs, bridge_subs)):
        if bridge_els[k] in ("O", "S"):
            continue
        if bridge_els[k] in ("N", "P"):
            if s1:
                b.attach_group(idx, s1, unit(pos), phi=0.2)
            continue
        v1 = unit(bh_coords[u] - pos)
        v2 = unit(bh_coords[v] - pos)
        bis = unit(-(v1 + v2))
        perp = unit(np.cross(v1, v2))
        d1 = unit(math.cos(math.radians(54.7)) * bis + math.sin(math.radians(54.7)) * perp)
        d2 = unit(math.cos(math.radians(54.7)) * bis - math.sin(math.radians(54.7)) * perp)
        if s1:
            b.attach_group(idx, s1, d1, phi=0.2 * k)
        if s2:
            b.attach_group(idx, s2, d2, phi=0.2 * k + 1.0)
    return b.build(name, split, family)


def strain_cluster(spec: ClusterSpec, name_suffix: str, strain_vec: Tuple[float, float, float], jitter: float, seed: int, split: str | None = None) -> ClusterSpec:
    rng = np.random.default_rng(seed)
    pos = spec.positions.copy()
    com = pos.mean(axis=0)
    pos = (pos - com) * np.array(strain_vec)[None, :] + com
    if jitter > 0.0:
        pos += rng.normal(0.0, jitter, size=pos.shape)
    return ClusterSpec(
        name=f"{spec.name}_{name_suffix}",
        split=split or spec.split,
        family=f"{spec.family}_strained",
        elements=list(spec.elements),
        positions=pos,
        bonds=list(spec.bonds),
    )


def build_corpus() -> List[ClusterSpec]:
    specs: List[ClusterSpec] = []

    # =========================================================================
    # 1. TRAINING CLUSTERS: All 12 elements, functional groups, heterojunctions
    # =========================================================================

    # 1A. Substituted sp3 carbons (diamondoid surface motifs)
    c_tets = [
        ("methane", ["H", "H", "H", "H"]),
        ("fluoromethane", ["F", "H", "H", "H"]),
        ("difluoromethane", ["F", "F", "H", "H"]),
        ("trifluoromethane", ["F", "F", "F", "H"]),
        ("tetrafluoromethane", ["F", "F", "F", "F"]),
        ("chloromethane", ["Cl", "H", "H", "H"]),
        ("dichloromethane", ["Cl", "Cl", "H", "H"]),
        ("chlorofluoromethane", ["F", "Cl", "H", "H"]),
        ("methanol", ["OH", "H", "H", "H"]),
        ("fluoromethanol", ["F", "OH", "H", "H"]),
        ("methylamine", ["NH2", "H", "H", "H"]),
        ("methanethiol", ["SH", "H", "H", "H"]),
        ("methylphosphine", ["PH2", "H", "H", "H"]),
        ("acetonitrile", ["CN", "H", "H", "H"]),
        ("fluoroacetonitrile", ["CN", "F", "H", "H"]),
        ("acetic_acid", ["COOH", "H", "H", "H"]),
        ("trifluoroacetic_acid", ["COOH", "F", "F", "F"]),
        ("acetaldehyde", ["CHO", "H", "H", "H"]),
        ("methylborane", ["BH2", "H", "H", "H"]),
        ("methylalane", ["AlH2", "H", "H", "H"]),
        ("methylsilane", ["SiH3", "H", "H", "H"]),
        ("methylgermane", ["GeH3", "H", "H", "H"]),
        ("isobutane", ["CH3", "CH3", "CH3", "H"]),
        ("t_butyl_fluoride", ["CH3", "CH3", "CH3", "F"]),
        ("t_butanol", ["CH3", "CH3", "CH3", "OH"]),
        ("t_butylamine", ["CH3", "CH3", "CH3", "NH2"]),
        ("t_butylthiol", ["CH3", "CH3", "CH3", "SH"]),
        ("t_butylchloride", ["CH3", "CH3", "CH3", "Cl"]),
        ("neopentane_f", ["CH3", "CH3", "CF3", "H"]),
        ("neopentane_oh_f", ["CH3", "CF3", "OH", "H"]),
        ("neopentane_nh2_f", ["CH3", "CF3", "NH2", "H"]),
        ("neopentane_sh_cl", ["CH3", "CH3", "SH", "Cl"]),
        ("neopentane_cn_oh", ["CH3", "CH3", "CN", "OH"]),
        ("methyl_phosphonic", ["CH3", "POH2O", "H", "H"]),
    ]
    for nm, ligs in c_tets:
        specs.append(make_tetrahedral(nm, "train", "sp3_carbon", "C", ligs))

    # 1B. Ethane / ethene / ethyne / carbonyl / imine / thiocarbonyl dimers
    dimers = [
        ("ethane", "C", "C", ["H", "H", "H"], ["H", "H", "H"], 1),
        ("fluoroethane", "C", "C", ["F", "H", "H"], ["H", "H", "H"], 1),
        ("trifluoroethane", "C", "C", ["F", "F", "F"], ["H", "H", "H"], 1),
        ("hexafluoroethane", "C", "C", ["F", "F", "F"], ["F", "F", "F"], 1),
        ("ethanol", "C", "C", ["OH", "H", "H"], ["H", "H", "H"], 1),
        ("trifluoroethanol", "C", "C", ["F", "F", "F"], ["OH", "H", "H"], 1),
        ("ethylamine", "C", "C", ["NH2", "H", "H"], ["H", "H", "H"], 1),
        ("ethanethiol", "C", "C", ["SH", "H", "H"], ["H", "H", "H"], 1),
        ("chloroethane", "C", "C", ["Cl", "H", "H"], ["H", "H", "H"], 1),
        ("glycine_motif", "C", "C", ["NH2", "H", "H"], ["COOH", "H", "H"], 1),
        ("ethene", "C", "C", ["H", "H"], ["H", "H"], 2),
        ("fluoroethene", "C", "C", ["F", "H"], ["H", "H"], 2),
        ("difluoroethene", "C", "C", ["F", "F"], ["H", "H"], 2),
        ("vinyl_alcohol", "C", "C", ["OH", "H"], ["H", "H"], 2),
        ("vinyl_amine", "C", "C", ["NH2", "H"], ["H", "H"], 2),
        ("vinyl_chloride", "C", "C", ["Cl", "H"], ["H", "H"], 2),
        ("acrylonitrile", "C", "C", ["CN", "H"], ["H", "H"], 2),
        ("formaldehyde", "C", "O", ["H", "H"], [], 2),
        ("acetone", "C", "O", ["CH3", "CH3"], [], 2),
        ("hexafluoroacetone", "C", "O", ["CF3", "CF3"], [], 2),
        ("formyl_fluoride", "C", "O", ["F", "H"], [], 2),
        ("formic_acid", "C", "O", ["OH", "H"], [], 2),
        ("formamide", "C", "O", ["NH2", "H"], [], 2),
        ("thioformaldehyde", "C", "S", ["H", "H"], [], 2),
        ("thioacetone", "C", "S", ["CH3", "CH3"], [], 2),
        ("methanimine", "C", "N", ["H", "H"], ["H"], 2),
        ("ethyne", "C", "C", ["H"], ["H"], 3),
        ("fluoroethyne", "C", "C", ["F"], ["H"], 3),
        ("propyne", "C", "C", ["CH3"], ["H"], 3),
        ("hcn", "C", "N", ["H"], [], 3),
        ("cyanogen_f", "C", "N", ["F"], [], 3),
    ]
    for nm, e1, e2, l1, l2, bo in dimers:
        specs.append(make_dimer_chain(nm, "train", "covalent_dimer", e1, e2, l1, l2, bo))

    # 1C. Bridges: ethers, thioethers, amines, siloxanes, germoxanes, alumoxanes, carbosilanes
    bridges = [
        ("dimethyl_ether", "O", "C", "C", ["H", "H", "H"], ["H", "H", "H"], 112.0),
        ("fluoro_dimethyl_ether", "O", "C", "C", ["F", "F", "H"], ["H", "H", "H"], 114.0),
        ("dimethyl_sulfide", "S", "C", "C", ["H", "H", "H"], ["H", "H", "H"], 99.0),
        ("fluoro_dimethyl_sulfide", "S", "C", "C", ["F", "F", "F"], ["H", "H", "H"], 101.0),
        ("dimethyl_amine", "N", "C", "C", ["H", "H", "H"], ["H", "H", "H"], 111.0),
        ("dimethyl_phosphine", "P", "C", "C", ["H", "H", "H"], ["H", "H", "H"], 100.0),
        ("disiloxane", "O", "Si", "Si", ["H", "H", "H"], ["H", "H", "H"], 144.0),
        ("fluoro_disiloxane", "O", "Si", "Si", ["F", "H", "H"], ["H", "H", "H"], 142.0),
        ("methyl_disiloxane", "O", "Si", "Si", ["CH3", "H", "H"], ["OH", "H", "H"], 140.0),
        ("digermoxane", "O", "Ge", "Ge", ["H", "H", "H"], ["H", "H", "H"], 130.0),
        ("si_o_ge_bridge", "O", "Si", "Ge", ["H", "H", "H"], ["H", "H", "H"], 136.0),
        ("si_o_c_methoxy", "O", "Si", "C", ["H", "H", "H"], ["H", "H", "H"], 122.0),
        ("ge_o_c_methoxy", "O", "Ge", "C", ["H", "H", "H"], ["H", "H", "H"], 120.0),
        ("si_s_si_bridge", "S", "Si", "Si", ["H", "H", "H"], ["H", "H", "H"], 100.0),
        ("si_n_si_bridge", "N", "Si", "Si", ["H", "H", "H"], ["H", "H", "H"], 128.0),
        ("si_c_si_carbosilane", "C", "Si", "Si", ["H", "H", "H"], ["H", "H", "H"], 112.0),
        ("ge_c_si_hetero", "C", "Ge", "Si", ["H", "H", "H"], ["F", "H", "H"], 112.0),
        ("al_o_al_bridge", "O", "Al", "Al", ["H", "H"], ["H", "H"], 145.0),
        ("al_o_si_bridge", "O", "Al", "Si", ["H", "H"], ["H", "H", "H"], 138.0),
        ("b_o_b_bridge", "O", "B", "B", ["H", "H"], ["H", "H"], 130.0),
        ("b_o_c_bridge", "O", "B", "C", ["H", "H"], ["H", "H", "H"], 124.0),
    ]
    for nm, br, el1, el2, l1, l2, ang in bridges:
        specs.append(make_bridge(nm, "train", "bridge_hetero", br, el1, el2, l1, l2, ang))

    # 1D. Silicon, Germanium, Boron, Aluminum, Phosphorus, Sulfur specialist clusters
    si_ge_tets = [
        ("silane", "Si", ["H", "H", "H", "H"]),
        ("fluorosilane", "Si", ["F", "H", "H", "H"]),
        ("difluorosilane", "Si", ["F", "F", "H", "H"]),
        ("trifluorosilane", "Si", ["F", "F", "F", "H"]),
        ("tetrafluorosilane", "Si", ["F", "F", "F", "F"]),
        ("chlorosilane", "Si", ["Cl", "H", "H", "H"]),
        ("silanol", "Si", ["OH", "H", "H", "H"]),
        ("silanediol", "Si", ["OH", "OH", "H", "H"]),
        ("silanetriol", "Si", ["OH", "OH", "OH", "H"]),
        ("orthosilicic_acid", "Si", ["OH", "OH", "OH", "OH"]),
        ("silylamine", "Si", ["NH2", "H", "H", "H"]),
        ("silylthiol", "Si", ["SH", "H", "H", "H"]),
        ("silylphosphine", "Si", ["PH2", "H", "H", "H"]),
        ("tetramethylsilane", "Si", ["CH3", "CH3", "CH3", "CH3"]),
        ("trimethylsilanol", "Si", ["CH3", "CH3", "CH3", "OH"]),
        ("trimethylfluorosilane", "Si", ["CH3", "CH3", "CH3", "F"]),
        ("disilane", "Si", ["SiH3", "H", "H", "H"]),
        ("silylgermane", "Si", ["GeH3", "H", "H", "H"]),
        ("germane", "Ge", ["H", "H", "H", "H"]),
        ("fluorogermane", "Ge", ["F", "H", "H", "H"]),
        ("difluorogermane", "Ge", ["F", "F", "H", "H"]),
        ("tetrafluorogermane", "Ge", ["F", "F", "F", "F"]),
        ("chlorogermane", "Ge", ["Cl", "H", "H", "H"]),
        ("germanol", "Ge", ["OH", "H", "H", "H"]),
        ("germylamine", "Ge", ["NH2", "H", "H", "H"]),
        ("germylthiol", "Ge", ["SH", "H", "H", "H"]),
        ("germylphosphine", "Ge", ["PH2", "H", "H", "H"]),
        ("tetramethylgermane", "Ge", ["CH3", "CH3", "CH3", "CH3"]),
        ("digermane", "Ge", ["GeH3", "H", "H", "H"]),
        ("fluoro_silylgermane", "Ge", ["SiH3", "F", "H", "H"]),
        ("methyl_germanol", "Ge", ["CH3", "CH3", "OH", "H"]),
    ]
    for nm, el, ligs in si_ge_tets:
        specs.append(make_tetrahedral(nm, "train", f"{el.lower()}_cluster", el, ligs))

    # Boron & Aluminum trigonal + tetrahedral dative / oxide / nitride / halide clusters
    b_al_trigs = [
        ("borane", "B", ["H", "H", "H"], 0.0),
        ("fluoroborane", "B", ["F", "H", "H"], 0.0),
        ("boron_trifluoride", "B", ["F", "F", "F"], 0.0),
        ("boron_trichloride", "B", ["Cl", "Cl", "Cl"], 0.0),
        ("boric_acid", "B", ["OH", "OH", "OH"], 0.0),
        ("methylboronic_acid", "B", ["CH3", "OH", "OH"], 0.0),
        ("aminoborane", "B", ["NH2", "H", "H"], 0.0),
        ("trimethylborane", "B", ["CH3", "CH3", "CH3"], 0.0),
        ("alane", "Al", ["H", "H", "H"], 0.0),
        ("aluminum_trifluoride", "Al", ["F", "F", "F"], 0.0),
        ("aluminum_trichloride", "Al", ["Cl", "Cl", "Cl"], 0.0),
        ("aluminum_hydroxide", "Al", ["OH", "OH", "OH"], 0.0),
        ("trimethylaluminum", "Al", ["CH3", "CH3", "CH3"], 0.0),
        ("aminoalane", "Al", ["NH2", "H", "H"], 0.0),
        ("fluoro_hydroxy_alane", "Al", ["F", "OH", "H"], 0.0),
        ("silyl_alane", "Al", ["SiH3", "H", "H"], 0.0),
        # Pyramidal P & N & S-oxide species
        ("ammonia", "N", ["H", "H", "H"], -0.45),
        ("trimethylamine", "N", ["CH3", "CH3", "CH3"], -0.42),
        ("nf3", "N", ["F", "F", "F"], -0.52),
        ("phosphine", "P", ["H", "H", "H"], -0.68),
        ("trimethylphosphine", "P", ["CH3", "CH3", "CH3"], -0.55),
        ("pf3", "P", ["F", "F", "F"], -0.62),
        ("pcl3", "P", ["Cl", "Cl", "Cl"], -0.60),
        ("phosphorous_acid_p", "P", ["OH", "OH", "OH"], -0.55),
    ]
    for nm, el, ligs, pz in b_al_trigs:
        specs.append(make_trigonal(nm, "train", "b_al_p_n", el, ligs, pz))

    # Ammonia-borane (c-BN sp3 dative motif), AlH3-NH3 (AlN sp3 motif), DMSO, sulfone, phosphine oxide
    specs.append(make_dimer_chain("ammonia_borane", "train", "bn_aln", "B", "N", ["H", "H", "H"], ["H", "H", "H"], 1))
    specs.append(make_dimer_chain("bf3_nh3", "train", "bn_aln", "B", "N", ["F", "F", "F"], ["H", "H", "H"], 1))
    specs.append(make_dimer_chain("alh3_nh3", "train", "bn_aln", "Al", "N", ["H", "H", "H"], ["H", "H", "H"], 1))
    specs.append(make_dimer_chain("alcl3_nh3", "train", "bn_aln", "Al", "N", ["Cl", "Cl", "Cl"], ["H", "H", "H"], 1))
    specs.append(make_dimer_chain("dmso", "train", "s_p_polar", "S", "O", ["CH3", "CH3"], [], 2))
    specs.append(make_dimer_chain("phosphine_oxide", "train", "s_p_polar", "P", "O", ["CH3", "CH3", "CH3"], [], 2))
    specs.append(make_dimer_chain("pof3", "train", "s_p_polar", "P", "O", ["F", "F", "F"], [], 2))
    specs.append(make_dimer_chain("phosphoric_acid", "train", "s_p_polar", "P", "O", ["OH", "OH", "OH"], [], 2))
    specs.append(make_dimer_chain("h2o", "train", "small_polar", "O", "H", ["H"], [], 1))
    specs.append(make_dimer_chain("h2s", "train", "small_polar", "S", "H", ["H"], [], 1))
    specs.append(make_dimer_chain("hf", "train", "small_polar", "F", "H", [], [], 1))
    specs.append(make_dimer_chain("hcl", "train", "small_polar", "Cl", "H", [], [], 1))

    # 1E. Aromatic, heteroaromatic, borazine (h-BN), Al3N3H6, cyclotrisiloxane, and curved CNT bowls
    rings = [
        ("benzene", ["C"] * 6, ["H"] * 6, True, 0.0),
        ("fluorobenzene", ["C"] * 6, ["F", "H", "H", "H", "H", "H"], True, 0.0),
        ("trifluorobenzene", ["C"] * 6, ["F", "H", "F", "H", "F", "H"], True, 0.0),
        ("hexafluorobenzene", ["C"] * 6, ["F"] * 6, True, 0.0),
        ("chlorobenzene", ["C"] * 6, ["Cl", "H", "H", "H", "H", "H"], True, 0.0),
        ("phenol", ["C"] * 6, ["OH", "H", "H", "H", "H", "H"], True, 0.0),
        ("aniline", ["C"] * 6, ["NH2", "H", "H", "H", "H", "H"], True, 0.0),
        ("thiophenol", ["C"] * 6, ["SH", "H", "H", "H", "H", "H"], True, 0.0),
        ("benzonitrile", ["C"] * 6, ["CN", "H", "H", "H", "H", "H"], True, 0.0),
        ("benzaldehyde", ["C"] * 6, ["CHO", "H", "H", "H", "H", "H"], True, 0.0),
        ("pyridine", ["N", "C", "C", "C", "C", "C"], ["", "H", "H", "H", "H", "H"], True, 0.0),
        ("fluoropyridine", ["N", "C", "C", "C", "C", "C"], ["", "F", "H", "H", "H", "H"], True, 0.0),
        ("pyrimidine", ["N", "C", "N", "C", "C", "C"], ["", "H", "", "H", "H", "H"], True, 0.0),
        ("borazine_hbn", ["B", "N", "B", "N", "B", "N"], ["H", "H", "H", "H", "H", "H"], True, 0.0),
        ("fluoro_borazine", ["B", "N", "B", "N", "B", "N"], ["F", "H", "F", "H", "F", "H"], True, 0.0),
        ("aln_ring", ["Al", "N", "Al", "N", "Al", "N"], ["H", "H", "H", "H", "H", "H"], True, 0.0),
        # Curved pyramidalized sp2 rings (CNT wall curvature!)
        ("curved_cnt_h", ["C"] * 6, ["H"] * 6, True, 0.28),
        ("curved_cnt_f", ["C"] * 6, ["F", "H", "F", "H", "H", "H"], True, 0.30),
        ("curved_cnt_oh", ["C"] * 6, ["OH", "H", "H", "F", "H", "H"], True, 0.26),
        # Saturated rings (silica / siloxane / cyclohexane)
        ("cyclotrisiloxane", ["Si", "O", "Si", "O", "Si", "O"], ["H,H", "", "H,H", "", "H,H", ""], False, 0.12),
        ("fluoro_cyclotrisiloxane", ["Si", "O", "Si", "O", "Si", "O"], ["F,H", "", "OH,H", "", "H,H", ""], False, 0.12),
        ("cyclohexane_f2", ["C"] * 6, ["F,F", "H,H", "H,H", "OH,H", "H,H", "H,H"], False, 0.24),
    ]
    for nm, rels, subs, arom, bz in rings:
        specs.append(make_six_ring(nm, "train", "ring_aromatic", rels, subs, arom, bz))

    # 1F. Diamondoid adamantane cages (exact diamond (111) nanocrystal & SiC / Ge surface facets!)
    hh = ("H", "H")
    adamantanes = [
        ("adamantane_h", ["C"] * 4, ["C"] * 6, ["H", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_1f", ["C"] * 4, ["C"] * 6, ["F", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_4f", ["C"] * 4, ["C"] * 6, ["F", "F", "F", "F"], [hh] * 6, 1.0),
        ("adamantane_1oh", ["C"] * 4, ["C"] * 6, ["OH", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_1nh2", ["C"] * 4, ["C"] * 6, ["NH2", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_1sh", ["C"] * 4, ["C"] * 6, ["SH", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_1cl", ["C"] * 4, ["C"] * 6, ["Cl", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_1cn", ["C"] * 4, ["C"] * 6, ["CN", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_oxa", ["C"] * 4, ["O", "C", "C", "C", "C", "C"], ["H", "H", "H", "H"], [hh] * 6, 0.98),
        ("adamantane_thia", ["C"] * 4, ["S", "C", "C", "C", "C", "C"], ["H", "H", "H", "H"], [hh] * 6, 1.03),
        ("adamantane_aza", ["C"] * 4, ["N", "C", "C", "C", "C", "C"], ["H", "H", "H", "H"], [("H", ""), hh, hh, hh, hh, hh], 0.99),
        ("adamantane_2f_ch2", ["C"] * 4, ["C"] * 6, ["H", "H", "H", "H"], [("F", "F"), hh, hh, hh, hh, hh], 1.0),
        ("adamantane_sih3_tip", ["C"] * 4, ["C"] * 6, ["SiH3", "H", "H", "H"], [hh] * 6, 1.0),
        ("adamantane_geh3_tip", ["C"] * 4, ["C"] * 6, ["GeH3", "H", "H", "H"], [hh] * 6, 1.0),
        ("sila_adamantane", ["Si", "C", "C", "C"], ["C"] * 6, ["H", "H", "H", "H"], [hh] * 6, 1.06),
        ("germa_adamantane", ["Ge", "C", "C", "C"], ["C"] * 6, ["H", "H", "H", "H"], [hh] * 6, 1.08),
    ]
    for nm, bh, br, bhs, brs, sc in adamantanes:
        specs.append(make_adamantane(nm, "train", "diamondoid_cage", bh, br, bhs, brs, sc))

    # 1G. Mechanically strained & sheared training augmentations (+/-6% stretch/compression + jitter)
    strain_seeds = [
        ("adamantane_1f", (1.06, 0.96, 1.00), 0.04, 101),
        ("adamantane_1oh", (0.94, 1.05, 1.00), 0.04, 102),
        ("adamantane_oxa", (1.05, 1.05, 0.95), 0.03, 103),
        ("trifluoroethanol", (1.07, 0.95, 1.02), 0.05, 104),
        ("fluorobenzene", (1.05, 0.97, 1.00), 0.04, 105),
        ("borazine_hbn", (0.95, 1.06, 1.00), 0.04, 106),
        ("disiloxane", (1.06, 0.95, 1.02), 0.04, 107),
        ("fluoro_silylgermane", (0.94, 1.06, 1.00), 0.04, 108),
        ("al_o_si_bridge", (1.06, 0.96, 1.00), 0.04, 109),
        ("dmso", (1.05, 0.96, 1.03), 0.04, 110),
        ("phosphine_oxide", (0.95, 1.05, 1.02), 0.04, 111),
        ("ammonia_borane", (1.07, 0.96, 1.00), 0.04, 112),
        ("t_butyl_fluoride", (0.94, 1.04, 1.02), 0.04, 113),
        ("silanediol", (1.06, 0.95, 1.00), 0.04, 114),
        ("curved_cnt_f", (1.05, 1.02, 0.95), 0.04, 115),
    ]
    by_name = {s.name: s for s in specs}
    for nm, sv, jit, sd in strain_seeds:
        specs.append(strain_cluster(by_name[nm], "strain", sv, jit, sd, split="train"))

    # =========================================================================
    # 2. STRICTLY HELD-OUT UNSEEN VALIDATION CLUSTERS (`split="val"`)
    #    Novel combinations, multi-polar diamondoid facets, unseen heterojunctions
    # =========================================================================
    val_specs: List[ClusterSpec] = [
        # Unseen multi-polar diamondoid cages (simulating real eutactic functionalized bearings/sieves!)
        make_adamantane(
            "val_adamantane_f_oh_nh2",
            "val",
            "unseen_diamondoid",
            ["C"] * 4,
            ["C"] * 6,
            ["F", "OH", "NH2", "H"],
            [hh, hh, hh, hh, hh, hh],
            1.0,
        ),
        make_adamantane(
            "val_adamantane_cf3_sh_cl",
            "val",
            "unseen_diamondoid",
            ["C"] * 4,
            ["C"] * 6,
            ["F", "SH", "Cl", "H"],
            [("F", "H"), hh, hh, hh, hh, hh],
            1.0,
        ),
        make_adamantane(
            "val_adamantane_oxa_f2",
            "val",
            "unseen_diamondoid",
            ["C"] * 4,
            ["O", "O", "C", "C", "C", "C"],
            ["F", "H", "H", "F"],
            [hh] * 6,
            0.97,
        ),
        make_adamantane(
            "val_sic_cage_oh_f",
            "val",
            "unseen_hetero_cage",
            ["Si", "C", "Si", "C"],
            ["C"] * 6,
            ["OH", "F", "H", "H"],
            [hh] * 6,
            1.12,
        ),
        make_adamantane(
            "val_ge_c_tip_f_oh",
            "val",
            "unseen_hetero_cage",
            ["Ge", "C", "C", "C"],
            ["C"] * 6,
            ["F", "OH", "H", "H"],
            [hh] * 6,
            1.08,
        ),
        # Unseen strained multi-polar diamondoid patch
        strain_cluster(
            make_adamantane(
                "val_adamantane_strained_polar",
                "val",
                "unseen_strained",
                ["C"] * 4,
                ["C"] * 6,
                ["F", "OH", "H", "Cl"],
                [("F", "H"), hh, hh, hh, hh, hh],
                1.0,
            ),
            "shear",
            (1.07, 0.94, 1.03),
            0.05,
            901,
            split="val",
        ),
        # Unseen curved polar hetero-CNT / aromatic rings
        make_six_ring(
            "val_curved_polar_cnt",
            "val",
            "unseen_curved_sp2",
            ["N", "C", "C", "C", "C", "C"],
            ["", "F", "H", "OH", "H", "Cl"],
            True,
            0.30,
        ),
        make_six_ring(
            "val_cl_f_phenol",
            "val",
            "unseen_aromatic",
            ["C"] * 6,
            ["OH", "F", "H", "Cl", "H", "CN"],
            True,
            0.0,
        ),
        make_six_ring(
            "val_bn_mixed_ring",
            "val",
            "unseen_bn_aln",
            ["B", "N", "B", "N", "B", "N"],
            ["OH", "H", "F", "CH3", "H", "H"],
            True,
            0.0,
        ),
        make_six_ring(
            "val_aln_f_ring",
            "val",
            "unseen_bn_aln",
            ["Al", "N", "Al", "N", "Al", "N"],
            ["F", "H", "OH", "H", "H", "H"],
            True,
            0.0,
        ),
        # Unseen heterojunction bridges across Si / Ge / Al / B / P / S / F / Cl / O / N
        make_bridge(
            "val_si_o_ge_f_oh",
            "val",
            "unseen_hetero_bridge",
            "O",
            "Si",
            "Ge",
            ["F", "CH3", "H"],
            ["OH", "H", "H"],
            135.0,
        ),
        make_bridge(
            "val_al_o_si_f_ch3",
            "val",
            "unseen_hetero_bridge",
            "O",
            "Al",
            "Si",
            ["F", "H"],
            ["CH3", "OH", "H"],
            138.0,
        ),
        make_bridge(
            "val_b_n_si_f",
            "val",
            "unseen_hetero_bridge",
            "N",
            "B",
            "Si",
            ["F", "H"],
            ["CH3", "H", "H"],
            126.0,
        ),
        make_bridge(
            "val_ge_s_c_f",
            "val",
            "unseen_hetero_bridge",
            "S",
            "Ge",
            "C",
            ["H", "H", "H"],
            ["F", "F", "H"],
            100.0,
        ),
        make_bridge(
            "val_c_o_c_mixed",
            "val",
            "unseen_hetero_bridge",
            "O",
            "C",
            "C",
            ["CF3", "H", "H"],
            ["CH3", "OH", "H"],
            113.0,
        ),
        # Unseen tetrahedral & sp2 mixed polar functional groups covering P, S, B, Al, Si, Ge, Cl, F
        make_tetrahedral("val_c_f_oh_sh_ch3", "val", "unseen_polar_mix", "C", ["F", "OH", "SH", "CH3"]),
        make_tetrahedral("val_c_cl_nh2_cn_h", "val", "unseen_polar_mix", "C", ["Cl", "NH2", "CN", "H"]),
        make_tetrahedral("val_c_cf3_cooh_nh2_h", "val", "unseen_polar_mix", "C", ["CF3", "COOH", "NH2", "H"]),
        make_tetrahedral("val_si_f_oh_nh2_ch3", "val", "unseen_polar_mix", "Si", ["F", "OH", "NH2", "CH3"]),
        make_tetrahedral("val_si_cl_sh_sih3_h", "val", "unseen_polar_mix", "Si", ["Cl", "SH", "SiH3", "H"]),
        make_tetrahedral("val_ge_f_cl_oh_ch3", "val", "unseen_polar_mix", "Ge", ["F", "Cl", "OH", "CH3"]),
        make_tetrahedral("val_ge_nh2_sh_geh3_h", "val", "unseen_polar_mix", "Ge", ["NH2", "SH", "GeH3", "H"]),
        make_trigonal("val_b_f_oh_ch3", "val", "unseen_polar_mix", "B", ["F", "OH", "CH3"], 0.0),
        make_trigonal("val_al_cl_oh_ch3", "val", "unseen_polar_mix", "Al", ["Cl", "OH", "CH3"], 0.0),
        make_dimer_chain("val_dimethyl_phosphinic", "val", "unseen_s_p", "P", "O", ["CH3", "CH3", "OH"], [], 2),
        make_dimer_chain("val_f_dmso", "val", "unseen_s_p", "S", "O", ["CF3", "CH3"], [], 2),
        make_dimer_chain("val_alkene_f_cn_oh", "val", "unseen_sp2", "C", "C", ["F", "CN"], ["OH", "CH3"], 2),
        make_dimer_chain("val_al_f_nh3", "val", "unseen_bn_aln", "Al", "N", ["F", "F", "H"], ["CH3", "H", "H"], 1),
        make_dimer_chain("val_b_oh_nh3", "val", "unseen_bn_aln", "B", "N", ["OH", "F", "H"], ["H", "H", "H"], 1),
        make_dimer_chain("val_fluoro_propyne", "val", "unseen_sp", "C", "C", ["CF3"], ["H"], 3),
        strain_cluster(
            make_tetrahedral("val_si_f_oh_strain_base", "val", "unseen_strained", "Si", ["F", "OH", "CH3", "GeH3"]),
            "comp",
            (0.93, 1.07, 0.98),
            0.05,
            902,
            split="val",
        ),
        strain_cluster(
            make_dimer_chain("val_dmso_strain_base", "val", "unseen_strained", "S", "O", ["CH3", "F"], [], 2),
            "stretch",
            (1.07, 0.95, 1.02),
            0.04,
            903,
            split="val",
        ),
    ]
    specs.extend(val_specs)
    return specs


def precompute_free_atom_radial_densities() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Precomputes spherical PBE/def2-SVP free-atom electron densities rho_a(r) on a dense
    radial grid (0..12 Bohr) for exact Hirshfeld promolecule partitioning."""
    from pyscf import dft, gto

    r_grid = np.concatenate([
        np.linspace(0.0, 0.5, 250, endpoint=False),
        np.linspace(0.5, 3.0, 500, endpoint=False),
        np.linspace(3.0, 12.0, 451),
    ])
    pts = np.zeros((len(r_grid), 3), dtype=np.float64)
    pts[:, 0] = r_grid

    # Spherical average over 6 cardinal directions to make p-shell open-shell atoms isotropic.
    dirs = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ])

    table: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for el, spin in ATOM_SPIN.items():
        mol = gto.M(atom=f"{el} 0 0 0", basis="def2-svp", spin=spin, verbose=0)
        mf = dft.UKS(mol)
        mf.xc = "pbe"
        mf.conv_tol = 1e-8
        mf.max_cycle = 100
        mf.kernel()
        dm = mf.make_rdm1()
        dm_tot = dm[0] + dm[1] if dm.ndim == 3 else dm
        rho_avg = np.zeros(len(r_grid), dtype=np.float64)
        for d in dirs:
            coords = r_grid[:, None] * d[None, :]
            ao = dft.numint.eval_ao(mol, coords)
            rho_avg += dft.numint.eval_rho(mol, ao, dm_tot)
        rho_avg = np.maximum(rho_avg / len(dirs), 0.0)
        table[el] = (r_grid, rho_avg)
    return table


def build_vdw_esp_grid(elements: List[str], positions_a: np.ndarray, seed: int) -> np.ndarray:
    """Builds a clean Connolly/vdW multi-shell surface grid (1.4x, 1.8x, 2.2x r_vdW) around the
    cluster, excluding points closer than 1.32x r_vdW to any atom."""
    rng = np.random.default_rng(seed)
    # Golden-spiral Fibonacci sphere directions (24 directions per shell per atom)
    n_dir = 22
    idx = np.arange(n_dir, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_dir)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    base_dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)

    vdw = np.array([VDW_RAD[e] for e in elements], dtype=np.float64)
    min_excl = 1.32 * vdw
    pts = []
    for scale in (1.45, 1.85, 2.25):
        for i, (pos, r_v) in enumerate(zip(positions_a, vdw)):
            # Slight deterministic per-atom rotation so grid points don't alias across symmetric cages.
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            ca, sa = math.cos(ang), math.sin(ang)
            rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            cand = pos[None, :] + (base_dirs @ rot.T) * (r_v * scale)
            dists = np.linalg.norm(cand[:, None, :] - positions_a[None, :, :], axis=2)
            ok = np.all(dists >= min_excl[None, :], axis=1)
            if np.any(ok):
                pts.append(cand[ok])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    all_pts = np.concatenate(pts, axis=0)
    # Cap at 280 well-distributed surface points per cluster so ESP fit & training stay fast and balanced.
    if len(all_pts) > 280:
        keep = rng.choice(len(all_pts), size=280, replace=False)
        all_pts = all_pts[np.sort(keep)]
    return all_pts


def solve_hresp(
    positions_a: np.ndarray,
    esp_pts_a: np.ndarray,
    esp_v_ev: np.ndarray,
    dipole_e_a: np.ndarray,
    q_hirsh: np.ndarray,
) -> np.ndarray:
    """Computes exact Hirshfeld-Regularized DFT ESP (HRESP) charges via KKT linear solve:
    minimizes (1/M)||A q - V_DFT||^2 + w_dip ||R q - mu_DFT||^2 + w_h ||q - q_Hirsh||^2
    subject to sum(q) = 0."""
    n = len(q_hirsh)
    m = len(esp_pts_a)
    dists = np.linalg.norm(esp_pts_a[:, None, :] - positions_a[None, :, :], axis=2)
    A = COULOMB_EV_A / np.maximum(dists, 1e-6)  # [M, N]

    w_esp = 1.0 / max(m, 1)
    w_dip = 0.35
    w_hirsh = 0.025

    R = positions_a.T  # [3, N]
    H = w_esp * (A.T @ A) + w_dip * (R.T @ R) + w_hirsh * np.eye(n)
    rhs = w_esp * (A.T @ esp_v_ev) + w_dip * (R.T @ dipole_e_a) + w_hirsh * q_hirsh

    # KKT system enforcing exact sum(q) = 0
    K = np.zeros((n + 1, n + 1), dtype=np.float64)
    K[:n, :n] = H
    K[:n, n] = 1.0
    K[n, :n] = 1.0
    b = np.zeros(n + 1, dtype=np.float64)
    b[:n] = rhs
    sol = np.linalg.solve(K, b)
    return sol[:n]


_ATOM_PRO_DENSITIES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _init_worker(atom_table: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
    global _ATOM_PRO_DENSITIES
    _ATOM_PRO_DENSITIES = atom_table
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def evaluate_cluster_dft(args: Tuple[int, ClusterSpec]) -> Tuple[int, dict | None, str]:
    idx, spec = args
    from pyscf import dft, gto

    tot_z = sum(ATOMIC_Z[e] for e in spec.elements)
    if tot_z % 2 != 0:
        return idx, None, f"SKIP {spec.name}: odd electron count {tot_z}"

    # Reject accidental severe steric clashes before invoking DFT.
    n = len(spec.elements)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(spec.positions[i] - spec.positions[j]))
            if d < 0.65:
                return idx, None, f"SKIP {spec.name}: clash {i}-{j} d={d:.3f} A"

    t0 = time.time()
    atom_str = [(el, tuple(pos.tolist())) for el, pos in zip(spec.elements, spec.positions)]
    try:
        mol = gto.M(atom=atom_str, basis="def2-svp", charge=0, spin=0, verbose=0)
        mf = dft.RKS(mol).density_fit()
        mf.xc = "pbe"
        mf.conv_tol = 1e-7
        mf.max_cycle = 90
        mf.level_shift = 0.05
        mf.kernel()
        if not mf.converged:
            mf.level_shift = 0.25
            mf = mf.newton()
            mf.kernel()
        if not mf.converged:
            return idx, None, f"FAIL {spec.name}: SCF did not converge"

        dm = mf.make_rdm1()
        dip_au = mf.dip_moment(unit="A.U.", verbose=0)
        dip_e_a = (dip_au * BOHR_TO_A).astype(np.float64)

        # 1. Exact Hirshfeld charges via Becke integration grid (level 2).
        grids = dft.gen_grid.Grids(mol)
        grids.level = 2
        grids.build()
        ao = dft.numint.eval_ao(mol, grids.coords)
        rho_mol = np.maximum(dft.numint.eval_rho(mol, ao, dm), 0.0)
        coords_bohr = grids.coords  # [G, 3]
        weights = grids.weights     # [G]
        atom_coords_bohr = mol.atom_coords()  # [N, 3]

        rho_pro_atoms = np.zeros((n, len(weights)), dtype=np.float64)
        for i, el in enumerate(spec.elements):
            r_ref, rho_ref = _ATOM_PRO_DENSITIES[el]
            dist_b = np.linalg.norm(coords_bohr - atom_coords_bohr[i][None, :], axis=1)
            rho_pro_atoms[i] = np.interp(dist_b, r_ref, rho_ref, left=rho_ref[0], right=0.0)
        rho_pro_sum = np.maximum(np.sum(rho_pro_atoms, axis=0), 1e-18)
        n_elec_hirsh = np.sum((rho_pro_atoms / rho_pro_sum[None, :]) * (rho_mol * weights)[None, :], axis=1)
        z_arr = np.array([ATOMIC_Z[e] for e in spec.elements], dtype=np.float64)
        q_hirsh = z_arr - n_elec_hirsh
        # Tiny quadrature neutrality polish (< 1e-3 e)
        q_hirsh -= q_hirsh.mean()

        # 2. Exact analytical DFT electrostatic potential on vdW surface shells.
        esp_pts_a = build_vdw_esp_grid(spec.elements, spec.positions, seed=10_000 + idx)
        esp_pts_bohr = esp_pts_a / BOHR_TO_A
        v_nuc = np.zeros(len(esp_pts_bohr), dtype=np.float64)
        for i in range(n):
            dist_b = np.linalg.norm(esp_pts_bohr - atom_coords_bohr[i][None, :], axis=1)
            v_nuc += mol.atom_charge(i) / np.maximum(dist_b, 1e-8)
        # int1e_grids returns <i | 1/|r - R_grid| | j>
        v_elec = np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=esp_pts_bohr), dm)
        v_esp_ev = (v_nuc - v_elec) * HA_TO_EV

        # 3. Exact Hirshfeld-Regularized DFT ESP charges.
        q_hresp = solve_hresp(spec.positions, esp_pts_a, v_esp_ev, dip_e_a, q_hirsh)

        # Quality diagnostics
        dists = np.linalg.norm(esp_pts_a[:, None, :] - spec.positions[None, :, :], axis=2)
        v_fit_ev = (COULOMB_EV_A / np.maximum(dists, 1e-6)) @ q_hresp
        esp_rmse_kcal = float(np.sqrt(np.mean((v_fit_ev - v_esp_ev) ** 2)) * 23.06054783)
        dip_fit = spec.positions.T @ q_hresp
        dip_err_d = float(np.linalg.norm(dip_fit - dip_e_a) * 4.80320471257)

        dt = time.time() - t0
        rec = {
            "name": spec.name,
            "split": spec.split,
            "family": spec.family,
            "elements": spec.elements,
            "positions_a": [[round(float(x), 6) for x in p] for p in spec.positions],
            "bonds": [[int(u), int(v), int(o)] for (u, v, o) in spec.bonds],
            "dipole_e_a": [round(float(x), 6) for x in dip_e_a],
            "q_hirshfeld": [round(float(x), 6) for x in q_hirsh],
            "q_hresp": [round(float(x), 6) for x in q_hresp],
            "esp_points_a": [[round(float(x), 5) for x in p] for p in esp_pts_a],
            "esp_v_ev": [round(float(x), 6) for x in v_esp_ev],
        }
        msg = (
            f"OK  [{spec.split:5s}] {spec.name:30s} N={n:2d} "
            f"q=[{q_hresp.min():+.2f},{q_hresp.max():+.2f}] "
            f"ESP_fit={esp_rmse_kcal:4.2f} kcal/mol dip_err={dip_err_d:.3f}D ({dt:.2f}s)"
        )
        return idx, rec, msg
    except Exception as exc:
        return idx, None, f"ERR {spec.name}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PySCF PBE/def2-SVP polar surface charge dataset.")
    parser.add_argument("--out", type=str, required=True, help="Output JSON dataset path")
    parser.add_argument("--workers", type=int, default=8, help="Parallel PySCF worker processes")
    args = parser.parse_args()

    t_start = time.time()
    specs = build_corpus()
    n_train_spec = sum(1 for s in specs if s.split == "train")
    n_val_spec = sum(1 for s in specs if s.split == "val")
    print(f"Built corpus: {len(specs)} clusters ({n_train_spec} train + {n_val_spec} held-out val)")

    print("Precomputing free-atom spherical PBE/def2-SVP densities for all 12 elements...")
    atom_table = precompute_free_atom_radial_densities()
    print(f"Free-atom promolecule table ready in {time.time() - t_start:.2f}s")

    results: List[Tuple[int, dict]] = []
    skipped = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(atom_table,),
    ) as pool:
        futures = [pool.submit(evaluate_cluster_dft, (i, sp)) for i, sp in enumerate(specs)]
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            done += 1
            idx, rec, msg = fut.result()
            if rec is not None:
                results.append((idx, rec))
            else:
                skipped += 1
            if done % 10 == 0 or rec is None or done == len(specs):
                print(f"[{done:3d}/{len(specs)}] {msg}", flush=True)

    results.sort(key=lambda pair: pair[0])
    clusters = [r for _, r in results]
    n_tr = sum(1 for c in clusters if c["split"] == "train")
    n_va = sum(1 for c in clusters if c["split"] == "val")
    el_counts: Dict[str, int] = {}
    for c in clusters:
        for e in c["elements"]:
            el_counts[e] = el_counts.get(e, 0) + 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "teacher": "PySCF RKS-DF PBE/def2-SVP (HRESP + vdW-ESP + Exact Dipole)",
        "clusters": clusters,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    print(
        f"\nSaved {len(clusters)} converged DFT clusters ({n_tr} train + {n_va} val, {skipped} skipped) "
        f"in {time.time() - t_start:.1f}s -> {args.out}"
    )
    print("Element atom coverage:", dict(sorted(el_counts.items())))


if __name__ == "__main__":
    main()

//! Automated UFF/MM3-class covalent force-field typing and zero-scatter CSR topology builder.
//!
//! Covers the diamondoid nanomechanics element palette (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`)
//! with harmonic bond stretches, singularity-free cosine angle bends, and `C¹`-smooth
//! shifted-force Lennard-Jones 12-6 non-bonded steric interactions.

use eutactic_core::{Assembly, AtomFlags, BondOrder, Element, Hybridization};
use serde::{Deserialize, Serialize};

/// Non-bonded Lennard-Jones cutoff radius in Ångströms (`0.65 nm`).
pub const LJ_CUTOFF_ANGSTROM: f64 = 6.5;

/// Single covalent bond stretch term (`U = 0.5 * k * (r - r0)^2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondTerm {
    /// First atom index.
    pub i: u32,
    /// Second atom index.
    pub j: u32,
    /// Equilibrium bond length `r0` in Ångströms.
    pub r0_angstrom: f64,
    /// Force constant `k_b` in `eV / Å²`.
    pub k_ev_per_a2: f64,
}

/// Single cosine angle-bend term (`U = 0.5 * k * (cos(theta) - cos(theta0))^2`) for `i - j - k`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AngleTerm {
    /// First endpoint atom index.
    pub i: u32,
    /// Center vertex atom index.
    pub j: u32,
    /// Second endpoint atom index.
    pub k: u32,
    /// Target `cos(theta0)`.
    pub cos_theta0: f64,
    /// Cosine angle stiffness `k_theta` in `eV`.
    pub k_ev: f64,
}

/// CSR bond incidence entry stored per atom for zero-scatter force gather.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrBondEntry {
    /// Neighbor atom index.
    pub other: u32,
    /// Equilibrium length `r0` in Ångströms.
    pub r0: f64,
    /// Force constant `k_b` in `eV / Å²`.
    pub k: f64,
}

/// Role of an atom inside an angle triplet `i - j - k`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngleRole {
    /// First endpoint `i`.
    EndI = 0,
    /// Central vertex `j`.
    VertexJ = 1,
    /// Second endpoint `k`.
    EndK = 2,
}

/// CSR angle incidence entry stored per atom for zero-scatter force gather.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrAngleEntry {
    /// Endpoint `i`.
    pub i: u32,
    /// Vertex `j`.
    pub j: u32,
    /// Endpoint `k`.
    pub k: u32,
    /// Role of the owning atom (`0 = i`, `1 = j`, `2 = k`).
    pub role: AngleRole,
    /// Target `cos(theta0)`.
    pub cos_theta0: f64,
    /// Cosine stiffness `k_theta` in `eV`.
    pub k_ev: f64,
}

/// Single periodic proper dihedral / torsion term for `i - j - k - l`:
/// `U(phi) = k_ev * (1 + d_sign * cos(multiplicity * phi))`.
///
/// Matches both LAMMPS `dihedral_style harmonic` (`K d n`) and GROMACS `[ dihedrals ]` `funct = 1`
/// (`phi_s = 0°` for `d_sign = +1`, `phi_s = 180°` for `d_sign = -1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DihedralTerm {
    /// First terminal atom index `i`.
    pub i: u32,
    /// Central bond atom index `j` (`j < k`).
    pub j: u32,
    /// Central bond atom index `k` (`j < k`).
    pub k: u32,
    /// Second terminal atom index `l`.
    pub l: u32,
    /// Torsion energy amplitude `K` in `eV` (`>= 0`).
    pub k_ev: f64,
    /// Phase sign `d` (`+1` for `0°` phase / staggered minima; `-1` for `180°` phase / planar minima).
    pub d_sign: i8,
    /// Rotational periodicity `n` (`2`, `3`, or `6`).
    pub multiplicity: u8,
}

/// Exact topology term counts across an [`Assembly`] computed in `O(N)` with zero heap allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyCounts {
    /// Number of atoms.
    pub atoms: usize,
    /// Number of unique covalent bonds (`i < j`).
    pub bonds: usize,
    /// Number of unique covalent angles (`i < k` around `j`).
    pub angles: usize,
    /// Number of unique proper covalent dihedrals (`j < k`).
    pub dihedrals: usize,
}

/// Zero-allocation streaming iterator over all unique covalent bonds (`i < j`) in `assembly`.
pub fn for_each_bond<E>(
    assembly: &Assembly,
    mut f: impl FnMut(BondTerm) -> Result<(), E>,
) -> Result<(), E> {
    for (i, atom) in assembly.atoms.iter().enumerate() {
        let Ok(i_u32) = u32::try_from(i) else {
            continue;
        };
        for b in &atom.bonds {
            let j = b.target();
            if j <= i {
                continue;
            }
            let Some(aj) = assembly.atoms.get(j) else {
                continue;
            };
            let Ok(j_u32) = u32::try_from(j) else {
                continue;
            };
            let (r0, k) = bond_params(
                atom.element,
                atom.hybridization,
                aj.element,
                aj.hybridization,
                b.order(),
            );
            f(BondTerm {
                i: i_u32,
                j: j_u32,
                r0_angstrom: r0,
                k_ev_per_a2: k,
            })?;
        }
    }
    Ok(())
}

/// Zero-allocation streaming iterator over all unique covalent angles (`i < k` around `j`).
pub fn for_each_angle<E>(
    assembly: &Assembly,
    mut f: impl FnMut(AngleTerm) -> Result<(), E>,
) -> Result<(), E> {
    for (j, atom) in assembly.atoms.iter().enumerate() {
        let deg = atom.bonds.len();
        if deg < 2 {
            continue;
        }
        let Ok(j_u32) = u32::try_from(j) else {
            continue;
        };
        for a_pos in 0..deg {
            let n1 = atom.bonds[a_pos].target();
            let Some(a1) = assembly.atoms.get(n1) else {
                continue;
            };
            for b_pos in (a_pos + 1)..deg {
                let n2 = atom.bonds[b_pos].target();
                let Some(a2) = assembly.atoms.get(n2) else {
                    continue;
                };
                let (Ok(u1), Ok(u2)) = (u32::try_from(n1), u32::try_from(n2)) else {
                    continue;
                };
                let (lo, hi) = if u1 < u2 { (u1, u2) } else { (u2, u1) };
                let (cos_t0, k_ang) =
                    angle_params(atom.element, atom.hybridization, a1.element, a2.element);
                f(AngleTerm {
                    i: lo,
                    j: j_u32,
                    k: hi,
                    cos_theta0: cos_t0,
                    k_ev: k_ang,
                })?;
            }
        }
    }
    Ok(())
}

/// Zero-allocation streaming iterator over all unique proper covalent dihedrals (`j < k`).
pub fn for_each_dihedral<E>(
    assembly: &Assembly,
    mut f: impl FnMut(DihedralTerm) -> Result<(), E>,
) -> Result<(), E> {
    for (j, aj) in assembly.atoms.iter().enumerate() {
        if aj.bonds.len() < 2 {
            continue;
        }
        let Ok(j_u32) = u32::try_from(j) else {
            continue;
        };
        for bond_jk in &aj.bonds {
            let k = bond_jk.target();
            if k <= j {
                continue;
            }
            let Some(ak) = assembly.atoms.get(k) else {
                continue;
            };
            if ak.bonds.len() < 2 {
                continue;
            }
            let Ok(k_u32) = u32::try_from(k) else {
                continue;
            };
            // Count valid `(i, l)` proper torsion pairs around central bond `j - k`.
            let mut n_torsions = 0usize;
            for bi in &aj.bonds {
                let i = bi.target();
                if i == k {
                    continue;
                }
                for bl in &ak.bonds {
                    let l = bl.target();
                    if l != j && l != i {
                        n_torsions += 1;
                    }
                }
            }
            let Some((k_ev, d_sign, multiplicity)) = dihedral_params(
                aj.element,
                aj.hybridization,
                ak.element,
                ak.hybridization,
                bond_jk.order(),
                n_torsions,
            ) else {
                continue;
            };
            for bi in &aj.bonds {
                let i = bi.target();
                if i == k {
                    continue;
                }
                let Ok(i_u32) = u32::try_from(i) else {
                    continue;
                };
                for bl in &ak.bonds {
                    let l = bl.target();
                    if l == j || l == i {
                        continue;
                    }
                    let Ok(l_u32) = u32::try_from(l) else {
                        continue;
                    };
                    f(DihedralTerm {
                        i: i_u32,
                        j: j_u32,
                        k: k_u32,
                        l: l_u32,
                        k_ev,
                        d_sign,
                        multiplicity,
                    })?;
                }
            }
        }
    }
    Ok(())
}

/// Counts exact bond, angle, and proper dihedral terms in `assembly` with zero heap allocation.
#[must_use]
pub fn count_topology_terms(assembly: &Assembly) -> TopologyCounts {
    let mut counts = TopologyCounts {
        atoms: assembly.atoms.len(),
        ..TopologyCounts::default()
    };
    let _ = for_each_bond::<()>(assembly, |_| {
        counts.bonds += 1;
        Ok(())
    });
    let _ = for_each_angle::<()>(assembly, |_| {
        counts.angles += 1;
        Ok(())
    });
    let _ = for_each_dihedral::<()>(assembly, |_| {
        counts.dihedrals += 1;
        Ok(())
    });
    counts
}

/// Collects all proper dihedral terms into a vector (intended for tests and small assemblies;
/// prefer [`for_each_dihedral`] for million-atom streaming exports).
#[must_use]
pub fn extract_dihedrals(assembly: &Assembly) -> Vec<DihedralTerm> {
    let mut out = Vec::new();
    let _ = for_each_dihedral::<()>(assembly, |d| {
        out.push(d);
        Ok(())
    });
    out
}

/// Typed fixed-topology force field compiled from an [`Assembly`].
#[derive(Debug, Clone)]
pub struct ForceFieldTopology {
    /// Number of atoms.
    pub atom_count: usize,
    /// Unique covalent bond terms (`i < j`).
    pub bonds: Vec<BondTerm>,
    /// Unique covalent angle terms (`i < k` around `j`).
    pub angles: Vec<AngleTerm>,
    /// Per-atom CSR offsets into `bond_csr_entries` (`len == atom_count + 1`).
    pub bond_csr_offsets: Vec<u32>,
    /// Per-atom incident bond entries for zero-scatter GPU/CPU evaluation.
    pub bond_csr_entries: Vec<CsrBondEntry>,
    /// Per-atom CSR offsets into `angle_csr_entries` (`len == atom_count + 1`).
    pub angle_csr_offsets: Vec<u32>,
    /// Per-atom incident angle entries for zero-scatter GPU/CPU evaluation.
    pub angle_csr_entries: Vec<CsrAngleEntry>,
    /// Per-atom CSR offsets into `excl_entries` (sorted 1-2 bonded & 1-3 geminal neighbors).
    pub excl_offsets: Vec<u32>,
    /// Flat sorted excluded neighbor indices.
    pub excl_entries: Vec<u32>,
    /// Per-atom Lennard-Jones `sigma` in Ångströms.
    pub lj_sigma: Vec<f64>,
    /// Per-atom Lennard-Jones `epsilon` in eV.
    pub lj_epsilon: Vec<f64>,
    /// Per-atom inverse mass `1 / m` in `1 / amu` (`0.0` for frozen atoms).
    pub inv_mass: Vec<f64>,
    /// Per-atom frozen mask (`true` = zero force, zero displacement).
    pub frozen: Vec<bool>,
    /// Per-atom parent assembly `part_id` (used by part-targeted MD actuators & telemetry).
    pub part_ids: Vec<u16>,
    /// Non-bonded shifted-force cutoff in Ångströms.
    pub lj_cutoff: f64,
}

impl ForceFieldTopology {
    /// Compiles an [`Assembly`] into a typed UFF/MM3-class fixed-topology force field.
    ///
    /// Pass `extra_frozen_parts` to pin additional movable subassemblies (e.g. an actuator collar
    /// during a constrained kinematic PMF sweep).
    #[must_use]
    pub fn from_assembly(assembly: &Assembly, extra_frozen_parts: &[u16]) -> Self {
        let n = assembly.atoms.len();
        let mut bonds: Vec<BondTerm> = Vec::with_capacity(n * 2);
        let mut angles: Vec<AngleTerm> = Vec::with_capacity(n * 4);
        let mut bond_adj: Vec<Vec<CsrBondEntry>> = vec![Vec::new(); n];
        let mut angle_adj: Vec<Vec<CsrAngleEntry>> = vec![Vec::new(); n];
        let mut excl_adj: Vec<Vec<u32>> = vec![Vec::new(); n];

        let mut lj_sigma = Vec::with_capacity(n);
        let mut lj_epsilon = Vec::with_capacity(n);
        let mut inv_mass = Vec::with_capacity(n);
        let mut frozen = Vec::with_capacity(n);
        let mut part_ids = Vec::with_capacity(n);

        for (i, atom) in assembly.atoms.iter().enumerate() {
            let (sig, eps) = lj_params_for_element(atom.element);
            lj_sigma.push(sig);
            lj_epsilon.push(eps);
            let is_frozen = atom.flags.contains(AtomFlags::FROZEN)
                || extra_frozen_parts.contains(&atom.part_id);
            frozen.push(is_frozen);
            part_ids.push(atom.part_id);
            inv_mass.push(if is_frozen {
                0.0
            } else {
                1.0 / atom.element.mass_amu().max(1.0)
            });

            // 1. Bonds (`i < j` unique)
            let Ok(i_u32) = u32::try_from(i) else {
                continue;
            };
            for b in &atom.bonds {
                let j = b.target();
                if let Ok(j_u32) = u32::try_from(j) {
                    excl_adj[i].push(j_u32);
                }
                if j <= i {
                    continue;
                }
                let Some(aj) = assembly.atoms.get(j) else {
                    continue;
                };
                let Ok(j_u32) = u32::try_from(j) else {
                    continue;
                };
                let (r0, k) = bond_params(
                    atom.element,
                    atom.hybridization,
                    aj.element,
                    aj.hybridization,
                    b.order(),
                );
                bonds.push(BondTerm {
                    i: i_u32,
                    j: j_u32,
                    r0_angstrom: r0,
                    k_ev_per_a2: k,
                });
                bond_adj[i].push(CsrBondEntry {
                    other: j_u32,
                    r0,
                    k,
                });
                bond_adj[j].push(CsrBondEntry {
                    other: i_u32,
                    r0,
                    k,
                });
            }

            // 2. Angles (`a < b` around vertex `i`)
            let deg = atom.bonds.len();
            if deg >= 2 {
                for a_pos in 0..deg {
                    let n1 = atom.bonds[a_pos].target();
                    let Some(a1) = assembly.atoms.get(n1) else {
                        continue;
                    };
                    for b_pos in (a_pos + 1)..deg {
                        let n2 = atom.bonds[b_pos].target();
                        let Some(a2) = assembly.atoms.get(n2) else {
                            continue;
                        };
                        let (Ok(u1), Ok(u2)) = (u32::try_from(n1), u32::try_from(n2)) else {
                            continue;
                        };
                        let (lo, hi) = if u1 < u2 { (u1, u2) } else { (u2, u1) };
                        excl_adj[n1].push(u2);
                        excl_adj[n2].push(u1);

                        let (cos_t0, k_ang) =
                            angle_params(atom.element, atom.hybridization, a1.element, a2.element);
                        angles.push(AngleTerm {
                            i: lo,
                            j: i_u32,
                            k: hi,
                            cos_theta0: cos_t0,
                            k_ev: k_ang,
                        });
                        angle_adj[lo as usize].push(CsrAngleEntry {
                            i: lo,
                            j: i_u32,
                            k: hi,
                            role: AngleRole::EndI,
                            cos_theta0: cos_t0,
                            k_ev: k_ang,
                        });
                        angle_adj[i].push(CsrAngleEntry {
                            i: lo,
                            j: i_u32,
                            k: hi,
                            role: AngleRole::VertexJ,
                            cos_theta0: cos_t0,
                            k_ev: k_ang,
                        });
                        angle_adj[hi as usize].push(CsrAngleEntry {
                            i: lo,
                            j: i_u32,
                            k: hi,
                            role: AngleRole::EndK,
                            cos_theta0: cos_t0,
                            k_ev: k_ang,
                        });
                    }
                }
            }
        }

        // Pack CSR arrays
        let mut bond_csr_offsets = Vec::with_capacity(n + 1);
        let mut bond_csr_entries = Vec::with_capacity(bonds.len() * 2);
        bond_csr_offsets.push(0);
        for list in bond_adj {
            bond_csr_entries.extend(list);
            bond_csr_offsets.push(u32::try_from(bond_csr_entries.len()).unwrap_or(u32::MAX));
        }

        let mut angle_csr_offsets = Vec::with_capacity(n + 1);
        let mut angle_csr_entries = Vec::with_capacity(angles.len() * 3);
        angle_csr_offsets.push(0);
        for list in angle_adj {
            angle_csr_entries.extend(list);
            angle_csr_offsets.push(u32::try_from(angle_csr_entries.len()).unwrap_or(u32::MAX));
        }

        let mut excl_offsets = Vec::with_capacity(n + 1);
        let mut excl_entries = Vec::with_capacity(n * 12);
        excl_offsets.push(0);
        for mut list in excl_adj {
            list.sort_unstable();
            list.dedup();
            excl_entries.extend(list);
            excl_offsets.push(u32::try_from(excl_entries.len()).unwrap_or(u32::MAX));
        }

        Self {
            atom_count: n,
            bonds,
            angles,
            bond_csr_offsets,
            bond_csr_entries,
            angle_csr_offsets,
            angle_csr_entries,
            excl_offsets,
            excl_entries,
            lj_sigma,
            lj_epsilon,
            inv_mass,
            frozen,
            part_ids,
            lj_cutoff: LJ_CUTOFF_ANGSTROM,
        }
    }

    /// Returns `true` if pair `(i, j)` is 1-2 bonded or 1-3 geminal excluded from LJ.
    #[must_use]
    pub fn is_excluded(&self, i: usize, j: usize) -> bool {
        let (Some(&start), Some(&end)) = (self.excl_offsets.get(i), self.excl_offsets.get(i + 1))
        else {
            return false;
        };
        let Ok(j_u32) = u32::try_from(j) else {
            return false;
        };
        self.excl_entries
            .get(start as usize..end as usize)
            .is_some_and(|slice| slice.binary_search(&j_u32).is_ok())
    }
}

/// UFF/OPLS-calibrated Lennard-Jones `(sigma_Å, epsilon_eV)` per element.
#[must_use]
pub const fn lj_params_for_element(elem: Element) -> (f64, f64) {
    match elem {
        Element::C => (3.431, 0.004_55),
        Element::H => (2.571, 0.001_91),
        Element::Si => (3.826, 0.017_43),
        Element::Ge => (3.813, 0.016_43),
        Element::N => (3.261, 0.002_99),
        Element::O => (3.118, 0.002_60),
        Element::F => (2.997, 0.002_17),
        Element::S => (3.595, 0.011_88),
        Element::P => (3.695, 0.013_22),
        Element::Al => (4.008, 0.021_90),
        Element::B => (3.638, 0.007_81),
        Element::Cl => (3.516, 0.009_84),
    }
}

/// UFF/MM3-calibrated bond stretch `(r0_Å, k_eV_per_Å²)`.
#[must_use]
pub fn bond_params(
    ea: Element,
    ha: Hybridization,
    eb: Element,
    hb: Hybridization,
    order: BondOrder,
) -> (f64, f64) {
    match (ea, eb, order) {
        (Element::C, Element::C, BondOrder::Aromatic) => (1.421, 42.0),
        (Element::C, Element::C, BondOrder::Reconstructed) => (1.620, 24.0),
        (Element::C, Element::C, BondOrder::Double) => (1.340, 56.0),
        (Element::C, Element::C, BondOrder::Triple) => (1.205, 86.0),
        (Element::C, Element::C, _) => {
            if ha == Hybridization::Sp2 && hb == Hybridization::Sp2 {
                (1.421, 42.0)
            } else {
                (1.544, 29.0)
            }
        }
        (Element::C, Element::H, _) | (Element::H, Element::C, _) => (1.090, 31.0),
        (Element::C, Element::F, _) | (Element::F, Element::C, _) => (1.350, 34.0),
        (Element::C, Element::Cl, _) | (Element::Cl, Element::C, _) => (1.768, 22.0),
        (Element::Si, Element::Si, _) => (2.352, 14.5),
        (Element::Si, Element::C, _) | (Element::C, Element::Si, _) => (1.888, 21.0),
        (Element::Si, Element::H, _) | (Element::H, Element::Si, _) => (1.480, 18.0),
        (Element::Ge, Element::Ge, _) => (2.450, 12.0),
        _ => {
            let r0 = ea.covalent_radius_angstrom() + eb.covalent_radius_angstrom();
            (r0, 24.0)
        }
    }
}

/// Cosine angle bend `(cos_theta0, k_eV)` for triplet `e1 - center - e2`.
#[must_use]
pub fn angle_params(center: Element, hyb: Hybridization, e1: Element, e2: Element) -> (f64, f64) {
    let cos_t0 = match hyb {
        Hybridization::Sp2 => -0.5, // cos(120°)
        Hybridization::Sp => -1.0,  // cos(180°)
        _ => -1.0 / 3.0,            // cos(109.4712°)
    };
    let k = match (center, hyb, e1, e2) {
        (Element::C, Hybridization::Sp2, Element::C, Element::C) => 5.4,
        (Element::C, Hybridization::Sp3, Element::C, Element::C) => 4.4,
        (Element::C, _, Element::H, Element::H) => 2.1,
        (Element::C, _, Element::H, _) | (Element::C, _, _, Element::H) => 2.8,
        (Element::Si, _, _, _) => 2.6,
        _ => 3.2,
    };
    (cos_t0, k)
}

/// UFF-calibrated elemental `sp3` torsion barrier `V_i` in `kcal/mol` (Rappé et al., 1992).
const fn uff_sp3_torsion_barrier_kcal(elem: Element) -> f64 {
    match elem {
        Element::C => 2.119,
        Element::Si => 1.225,
        Element::Ge => 0.701,
        Element::N => 0.450,
        Element::O => 0.018,
        Element::S => 0.484,
        Element::P => 2.400,
        Element::Al | Element::B | Element::H | Element::F | Element::Cl => 0.0,
    }
}

/// UFF/MM3-calibrated proper dihedral parameters `(k_ev, d_sign, multiplicity)` per torsion
/// around central covalent bond `ej - ek` shared by `n_torsions_on_bond` proper quadruplets.
///
/// Returns `None` for linear `sp` central bonds or zero-barrier element pairs.
#[must_use]
pub fn dihedral_params(
    ej: Element,
    hj: Hybridization,
    ek: Element,
    hk: Hybridization,
    order: BondOrder,
    n_torsions_on_bond: usize,
) -> Option<(f64, i8, u8)> {
    const KCAL_MOL_PER_EV: f64 = 23.060_548;
    if n_torsions_on_bond == 0 || hj == Hybridization::Sp || hk == Hybridization::Sp {
        return None;
    }
    let denom = n_torsions_on_bond as f64;
    let is_sp2_j = hj == Hybridization::Sp2;
    let is_sp2_k = hk == Hybridization::Sp2;

    if order == BondOrder::Double {
        let v_kcal = 25.0;
        let k_ev = (0.5 * v_kcal / KCAL_MOL_PER_EV) / denom;
        return Some((k_ev, -1, 2));
    }
    if order == BondOrder::Aromatic || (is_sp2_j && is_sp2_k) {
        let v_kcal = 10.0;
        let k_ev = (0.5 * v_kcal / KCAL_MOL_PER_EV) / denom;
        return Some((k_ev, -1, 2));
    }
    if is_sp2_j != is_sp2_k {
        let v_kcal = 1.0;
        let k_ev = (0.5 * v_kcal / KCAL_MOL_PER_EV) / denom;
        return Some((k_ev, 1, 6));
    }

    // Standard sp3-sp3 staggered torsion (minimum at ±60° and 180°, n = 3, d = +1).
    let vj = uff_sp3_torsion_barrier_kcal(ej);
    let vk = uff_sp3_torsion_barrier_kcal(ek);
    let v_kcal = (vj * vk).sqrt();
    if v_kcal < 1e-4 {
        return None;
    }
    let k_ev = (0.5 * v_kcal / KCAL_MOL_PER_EV) / denom;
    Some((k_ev, 1, 3))
}

//! 3D geometric calipers (distance, bond angle, dihedral torsion) and direct atomic editing
//! operations (`TransmuteElement`, `SetFrozen`, `ToggleActiveSite`, `DeleteAtoms`,
//! `RePassivatePart`, `TranslatePart`) with safe inline-bond index remapping.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::element::{AtomFlags, Element, Hybridization};
use crate::lattice::BuildBudget;
use crate::passivation::{Passivant, PassivationOptions, passivate_part};

/// Geometric measurement computed from 2, 3, or 4 selected atoms.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CaliperMeasurement {
    /// Pairwise Euclidean distance between 2 atoms `(a, b)`.
    Distance {
        /// Atom indices `(a, b)`.
        atoms: [usize; 2],
        /// Center-to-center distance in Ångströms.
        distance_angstrom: f64,
        /// Van der Waals surface clearance `d - (r_vdw_a + r_vdw_b)` in Ångströms.
        vdw_gap_angstrom: f64,
        /// True when `a` and `b` share a direct covalent bond.
        bonded: bool,
    },
    /// Interior angle `∠a-b-c` (vertex at `b`) between 3 atoms.
    Angle {
        /// Atom indices `(a, b, c)`.
        atoms: [usize; 3],
        /// Angle in degrees (`0°..=180°`).
        angle_deg: f64,
        /// Leg length `|a - b|` in Ångströms.
        leg_ab_angstrom: f64,
        /// Leg length `|c - b|` in Ångströms.
        leg_bc_angstrom: f64,
    },
    /// Signed dihedral / torsion angle `φ(a-b-c-d)` around central bond `b-c` (`-180°..=+180°`).
    Dihedral {
        /// Atom indices `(a, b, c, d)`.
        atoms: [usize; 4],
        /// Signed torsion angle in degrees (`-180°..=+180°`).
        dihedral_deg: f64,
        /// Central bond length `|c - b|` in Ångströms.
        central_length_angstrom: f64,
    },
}

/// Computes the exact 3D geometric measurement for 2, 3, or 4 selected atom indices at posed positions.
#[must_use]
pub fn measure_caliper(assembly: &Assembly, selection: &[usize]) -> Option<CaliperMeasurement> {
    if selection.len() < 2 || selection.len() > 4 {
        return None;
    }
    let posed = assembly.posed_positions();
    match *selection {
        [a, b] => {
            let pa = posed.get(a).copied()?;
            let pb = posed.get(b).copied()?;
            let aa = assembly.atoms.get(a)?;
            let ab = assembly.atoms.get(b)?;
            let dist = (pb - pa).length();
            let vdw_gap =
                dist - (aa.element.vdw_radius_angstrom() + ab.element.vdw_radius_angstrom());
            let bonded = aa.bonds.iter().any(|bn| bn.target() == b);
            Some(CaliperMeasurement::Distance {
                atoms: [a, b],
                distance_angstrom: dist,
                vdw_gap_angstrom: vdw_gap,
                bonded,
            })
        }
        [a, b, c] => {
            let pa = posed.get(a).copied()?;
            let pb = posed.get(b).copied()?;
            let pc = posed.get(c).copied()?;
            let u = pa - pb;
            let v = pc - pb;
            let lu = u.length();
            let lv = v.length();
            if lu < 1e-12 || lv < 1e-12 {
                return None;
            }
            let cos_t = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0);
            Some(CaliperMeasurement::Angle {
                atoms: [a, b, c],
                angle_deg: cos_t.acos().to_degrees(),
                leg_ab_angstrom: lu,
                leg_bc_angstrom: lv,
            })
        }
        [a, b, c, d] => {
            let pa = posed.get(a).copied()?;
            let pb = posed.get(b).copied()?;
            let pc = posed.get(c).copied()?;
            let pd = posed.get(d).copied()?;
            let b0 = pa - pb;
            let b1 = pc - pb;
            let b2 = pd - pc;
            let len_b1 = b1.length();
            if len_b1 < 1e-12 {
                return None;
            }
            let b1_hat = b1 / len_b1;
            let v = b0 - b1_hat * b0.dot(b1_hat);
            let w = b2 - b1_hat * b2.dot(b1_hat);
            let x = v.dot(w);
            let y = b1_hat.cross(v).dot(w);
            Some(CaliperMeasurement::Dihedral {
                atoms: [a, b, c, d],
                dihedral_deg: y.atan2(x).to_degrees(),
                central_length_angstrom: len_b1,
            })
        }
        _ => None,
    }
}

/// Direct atomic or part-level editing operation applied to an [`Assembly`].
#[derive(Debug, Clone, PartialEq)]
pub enum AtomicEditOp {
    /// Changes the chemical element of `atom_indices` and updates terminal/tetrahedral hybridization.
    TransmuteElement {
        /// Target atom indices.
        atom_indices: Vec<usize>,
        /// Replacement element.
        target: Element,
    },
    /// Sets or clears [`AtomFlags::FROZEN`] on `atom_indices`.
    SetFrozen {
        /// Target atom indices.
        atom_indices: Vec<usize>,
        /// `true` to pin, `false` to unpin.
        frozen: bool,
    },
    /// Sets or clears [`AtomFlags::ACTIVE_SITE`] on `atom_indices`.
    SetActiveSite {
        /// Target atom indices.
        atom_indices: Vec<usize>,
        /// `true` to mark as reactive/bare active site.
        active: bool,
    },
    /// Removes `atom_indices` and safely remaps all inline covalent bond indices across the assembly.
    DeleteAtoms {
        /// Atom indices to remove.
        atom_indices: Vec<usize>,
    },
    /// Caps any under-coordinated sites on `part_id` using virtual-carbon-safe passivation.
    RePassivatePart {
        /// Subassembly part ID.
        part_id: u16,
        /// Passivant species (`Hydrogen` or `Fluorine`).
        passivant: Passivant,
    },
    /// Translates every atom in `part_id` by `delta_angstrom`.
    TranslatePart {
        /// Subassembly part ID.
        part_id: u16,
        /// Translation offset in Ångströms.
        delta_angstrom: DVec3,
    },
}

/// Summary of an applied [`AtomicEditOp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomicEditSummary {
    /// Plain-language description suitable for UI toasts and undo history labels.
    pub description: String,
    /// Number of atoms modified, deleted, or added.
    pub affected_atoms: usize,
}

/// Applies `op` in-place to `assembly`, preserving bond invariants and returning a plain-language summary.
pub fn apply_atomic_edit(assembly: &mut Assembly, op: &AtomicEditOp) -> AtomicEditSummary {
    match op {
        AtomicEditOp::TransmuteElement {
            atom_indices,
            target,
        } => {
            let mut count = 0usize;
            for &idx in atom_indices {
                if let Some(a) = assembly.atoms.get_mut(idx) {
                    a.element = *target;
                    a.hybridization = match target {
                        Element::H | Element::F | Element::Cl => Hybridization::Terminal,
                        Element::C | Element::Si | Element::Ge if a.bond_count() == 3 => {
                            Hybridization::Sp2
                        }
                        _ => Hybridization::Sp3,
                    };
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!("Transmuted {count} atom(s) to {}", target.display_name()),
                affected_atoms: count,
            }
        }
        AtomicEditOp::SetFrozen {
            atom_indices,
            frozen,
        } => {
            let mut count = 0usize;
            for &idx in atom_indices {
                if let Some(a) = assembly.atoms.get_mut(idx) {
                    a.flags = if *frozen {
                        a.flags.with(AtomFlags::FROZEN)
                    } else {
                        a.flags.without(AtomFlags::FROZEN)
                    };
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!(
                    "{} {count} atom(s)",
                    if *frozen { "Pinned" } else { "Unpinned" }
                ),
                affected_atoms: count,
            }
        }
        AtomicEditOp::SetActiveSite {
            atom_indices,
            active,
        } => {
            let mut count = 0usize;
            for &idx in atom_indices {
                if let Some(a) = assembly.atoms.get_mut(idx) {
                    a.flags = if *active {
                        a.flags.with(AtomFlags::ACTIVE_SITE)
                    } else {
                        a.flags.without(AtomFlags::ACTIVE_SITE)
                    };
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!(
                    "{} active-site flag on {count} atom(s)",
                    if *active { "Set" } else { "Cleared" }
                ),
                affected_atoms: count,
            }
        }
        AtomicEditOp::DeleteAtoms { atom_indices } => {
            let n = assembly.atoms.len();
            let mut remove_mask = vec![false; n];
            let mut removed = 0usize;
            for &idx in atom_indices {
                if let Some(slot) = remove_mask.get_mut(idx)
                    && !*slot
                {
                    *slot = true;
                    removed += 1;
                }
            }
            if removed == 0 {
                return AtomicEditSummary {
                    description: "No atoms deleted".to_string(),
                    affected_atoms: 0,
                };
            }
            let mut old_to_new: Vec<Option<usize>> = vec![None; n];
            let mut new_atoms = Vec::with_capacity(n.saturating_sub(removed));
            for (old_idx, atom) in assembly.atoms.iter().enumerate() {
                if !remove_mask.get(old_idx).copied().unwrap_or(false) {
                    if let Some(slot) = old_to_new.get_mut(old_idx) {
                        *slot = Some(new_atoms.len());
                    }
                    new_atoms.push(atom.clone());
                }
            }
            // Remap all inline covalent bond indices cleanly.
            for atom in &mut new_atoms {
                let remapped: Vec<(usize, crate::element::BondOrder)> = atom
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        old_to_new
                            .get(b.target())
                            .copied()
                            .flatten()
                            .map(|new_nb| (new_nb, b.order()))
                    })
                    .collect();
                atom.bonds.clear();
                for (nb, ord) in remapped {
                    let _ = atom.add_bond(nb, ord);
                }
            }
            assembly.atoms = new_atoms;
            AtomicEditSummary {
                description: format!("Deleted {removed} atom(s)"),
                affected_atoms: removed,
            }
        }
        AtomicEditOp::RePassivatePart { part_id, passivant } => {
            let mut next_uid = assembly
                .atoms
                .iter()
                .map(|a| a.stable_id)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            let opts = PassivationOptions {
                default_passivant: *passivant,
                ..PassivationOptions::default()
            };
            let added = match passivate_part(
                &mut assembly.atoms,
                *part_id,
                &opts,
                &mut next_uid,
                &BuildBudget::default(),
            ) {
                Ok(stats) => {
                    assembly.next_stable_id = next_uid;
                    stats.passivants_added + stats.concave_bridges_inserted
                }
                Err(_) => 0,
            };
            AtomicEditSummary {
                description: format!("Added {added} passivant/bridge atom(s)"),
                affected_atoms: added,
            }
        }
        AtomicEditOp::TranslatePart {
            part_id,
            delta_angstrom,
        } => {
            let mut count = 0usize;
            for a in &mut assembly.atoms {
                if a.part_id == *part_id {
                    a.pos[0] += delta_angstrom.x;
                    a.pos[1] += delta_angstrom.y;
                    a.pos[2] += delta_angstrom.z;
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!(
                    "Translated {} ({count} atoms)",
                    assembly.part_name(*part_id)
                ),
                affected_atoms: count,
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::assembly::PartMeta;
    use crate::element::{Atom, BondOrder};

    fn sample_chain() -> Assembly {
        let mut asm = Assembly::new("chain");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Chain".to_string(),
            material_summary: "C4".to_string(),
            visible: true,
            frozen: false,
        });
        // 4-atom chain with exact 90° bond angles and exact +90° dihedral torsion.
        let coords = [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 0.0, 1.0],
        ];
        for (i, pos) in coords.iter().enumerate() {
            asm.atoms.push(Atom::new(
                *pos,
                Element::C,
                Hybridization::Sp3,
                0,
                u32::try_from(i + 1).unwrap_or(u32::MAX),
            ));
        }
        for i in 0..3 {
            let _ = asm.atoms[i].add_bond(i + 1, BondOrder::Single);
            let _ = asm.atoms[i + 1].add_bond(i, BondOrder::Single);
        }
        asm
    }

    #[test]
    fn caliper_measures_exact_distance_angle_and_signed_dihedral() {
        let asm = sample_chain();
        let d = measure_caliper(&asm, &[1, 2]).expect("distance");
        assert!(matches!(
            d,
            CaliperMeasurement::Distance {
                distance_angstrom,
                bonded: true,
                ..
            } if (distance_angstrom - 1.5).abs() < 1e-12
        ));
        let ang = measure_caliper(&asm, &[0, 1, 2]).expect("angle");
        assert!(matches!(
            ang,
            CaliperMeasurement::Angle { angle_deg, .. } if (angle_deg - 90.0).abs() < 1e-9
        ));
        let dih = measure_caliper(&asm, &[0, 1, 2, 3]).expect("dihedral");
        assert!(matches!(
            dih,
            CaliperMeasurement::Dihedral { dihedral_deg, .. } if (dihedral_deg.abs() - 90.0).abs() < 1e-9
        ));
    }

    #[test]
    fn delete_atoms_remaps_inline_bonds_and_transmute_updates_element() {
        let mut asm = sample_chain();
        let sum = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::TransmuteElement {
                atom_indices: vec![2],
                target: Element::Si,
            },
        );
        assert_eq!(sum.affected_atoms, 1);
        assert_eq!(asm.atoms[2].element, Element::Si);

        // Delete atom 0; surviving atoms shift down by 1 and retain valid bond graph (0-1-2).
        let del = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::DeleteAtoms {
                atom_indices: vec![0],
            },
        );
        assert_eq!(del.affected_atoms, 1);
        assert_eq!(asm.atoms.len(), 3);
        assert_eq!(asm.atoms[1].element, Element::Si);
        assert_eq!(asm.atoms[0].bond_count(), 1);
        assert_eq!(asm.atoms[0].bonds[0].target(), 1);
        assert_eq!(asm.atoms[1].bond_count(), 2);
        assert_eq!(asm.atoms[2].bond_count(), 1);
        assert_eq!(asm.atoms[2].bonds[0].target(), 1);
    }
}

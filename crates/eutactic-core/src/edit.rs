//! 3D geometric calipers (distance, bond angle, dihedral torsion) and direct atomic editing
//! operations (`TransmuteElement`, `SetFrozen`, `SetActiveSite`, `DeleteAtoms`, `AddBond`,
//! `RemoveBond`, `AttachGroup`, `RePassivatePart`, `TranslatePart`, `RotatePart`, `NudgeAtoms`,
//! `DeletePart`, `MergeParts`) with safe inline-bond index remapping.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization, InlineBond};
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

/// Functional group species attachable to an open valence site via [`AtomicEditOp::AttachGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionalGroup {
    /// Terminal hydrogen (`–H`).
    Hydrogen,
    /// Terminal fluorine (`–F`).
    Fluorine,
    /// Terminal chlorine (`–Cl`).
    Chlorine,
    /// Hydroxyl group (`–OH`, 104.5° bend).
    Hydroxyl,
    /// Thiol group (`–SH`, 92.1° bend).
    Thiol,
    /// Methyl group (`–CH3`, tetrahedral H tripod).
    Methyl,
}

impl FunctionalGroup {
    /// Ordered list of all attachable functional groups for UI dropdowns.
    pub const ALL: [Self; 6] = [
        Self::Hydrogen,
        Self::Fluorine,
        Self::Chlorine,
        Self::Hydroxyl,
        Self::Thiol,
        Self::Methyl,
    ];

    /// Plain-language display label for UI controls and edit summaries.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Hydrogen => "Hydrogen (–H)",
            Self::Fluorine => "Fluorine (–F)",
            Self::Chlorine => "Chlorine (–Cl)",
            Self::Hydroxyl => "Hydroxyl (–OH)",
            Self::Thiol => "Thiol (–SH)",
            Self::Methyl => "Methyl (–CH₃)",
        }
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
    /// Adds (or updates the order of) an undirected covalent bond between atoms `a` and `b`.
    AddBond {
        /// First atom index.
        a: usize,
        /// Second atom index.
        b: usize,
        /// Covalent bond order.
        order: BondOrder,
    },
    /// Removes an existing undirected covalent bond between atoms `a` and `b`.
    RemoveBond {
        /// First atom index.
        a: usize,
        /// Second atom index.
        b: usize,
    },
    /// Attaches a functional group (`–H`, `–F`, `–Cl`, `–OH`, `–SH`, or `–CH3`) to each atom in `atom_indices`.
    AttachGroup {
        /// Host atom indices to functionalize.
        atom_indices: Vec<usize>,
        /// Functional group to attach along an open valence vector.
        group: FunctionalGroup,
    },
    /// Caps any under-coordinated sites on `part_id` using virtual-carbon-safe passivation.
    RePassivatePart {
        /// Subassembly part ID.
        part_id: u16,
        /// Passivant species (`Hydrogen`, `Fluorine`, `Chlorine`, or `BareActiveSite`).
        passivant: Passivant,
    },
    /// Translates every atom in `part_id` by `delta_angstrom`.
    TranslatePart {
        /// Subassembly part ID.
        part_id: u16,
        /// Translation offset in Ångströms.
        delta_angstrom: DVec3,
    },
    /// Rotates every atom in `part_id` around `(axis_origin, axis_dir)` by `angle_deg` degrees.
    RotatePart {
        /// Subassembly part ID.
        part_id: u16,
        /// Point on the rotation axis in Ångströms.
        axis_origin: DVec3,
        /// Rotation axis direction (normalized internally).
        axis_dir: DVec3,
        /// Rotation angle in degrees.
        angle_deg: f64,
    },
    /// Translates only the selected `atom_indices` by `delta_angstrom`.
    NudgeAtoms {
        /// Atom indices to nudge.
        atom_indices: Vec<usize>,
        /// Translation offset in Ångströms.
        delta_angstrom: DVec3,
    },
    /// Applies exact local-patch world/rest positions (committed by interactive `Displacer` sculpting
    /// or 1-click local FIRE settling as a single atomic Undo/Redo step).
    ApplyLocalPositions {
        /// `(atom_index, new_position_angstrom)` updates.
        updates: Vec<(usize, DVec3)>,
        /// Plain-language label for undo history and toasts.
        label: String,
    },
    /// Deletes an entire subassembly part, remapping remaining bonds and removing mates targeting it.
    DeletePart {
        /// Subassembly part ID to remove.
        part_id: u16,
    },
    /// Merges all atoms from `source_part` into `target_part` and removes `source_part`'s metadata.
    MergeParts {
        /// Part ID to absorb and remove.
        source_part: u16,
        /// Surviving destination part ID.
        target_part: u16,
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
        AtomicEditOp::AddBond { a, b, order } => {
            if *a == *b || *a >= assembly.atoms.len() || *b >= assembly.atoms.len() {
                return AtomicEditSummary {
                    description: "Cannot bond invalid or identical atoms".to_string(),
                    affected_atoms: 0,
                };
            }
            let ok_a = set_or_add_bond(&mut assembly.atoms, *a, *b, *order);
            let ok_b = set_or_add_bond(&mut assembly.atoms, *b, *a, *order);
            if ok_a && ok_b {
                AtomicEditSummary {
                    description: format!("Bonded atom #{a} and #{b}"),
                    affected_atoms: 2,
                }
            } else {
                AtomicEditSummary {
                    description: format!("Atom #{a} or #{b} already at max coordination"),
                    affected_atoms: 0,
                }
            }
        }
        AtomicEditOp::RemoveBond { a, b } => {
            let mut removed = false;
            if let Some(atom_a) = assembly.atoms.get_mut(*a) {
                let before = atom_a.bonds.len();
                atom_a.bonds.retain(|bn| bn.target() != *b);
                removed |= atom_a.bonds.len() < before;
            }
            if let Some(atom_b) = assembly.atoms.get_mut(*b) {
                let before = atom_b.bonds.len();
                atom_b.bonds.retain(|bn| bn.target() != *a);
                removed |= atom_b.bonds.len() < before;
            }
            AtomicEditSummary {
                description: if removed {
                    format!("Removed bond between #{a} and #{b}")
                } else {
                    format!("Atoms #{a} and #{b} were not bonded")
                },
                affected_atoms: if removed { 2 } else { 0 },
            }
        }
        AtomicEditOp::AttachGroup {
            atom_indices,
            group,
        } => {
            let mut next_uid = assembly
                .atoms
                .iter()
                .map(|a| a.stable_id)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            let mut added_total = 0usize;
            for &host_idx in atom_indices {
                let Some(host) = assembly.atoms.get(host_idx) else {
                    continue;
                };
                if host.bond_count() >= 6 {
                    continue;
                }
                let host_pos = host.position();
                let host_el = host.element;
                let part_id = host.part_id;
                let dir = open_valence_direction(&assembly.atoms, host_idx);
                let perp = arbitrary_perpendicular(dir);

                let attach_single = |atoms: &mut Vec<Atom>,
                                     uid: &mut u32,
                                     el: Element,
                                     hyb: Hybridization,
                                     bond_len: f64,
                                     attach_dir: DVec3,
                                     parent: usize|
                 -> Option<usize> {
                    let pos = atoms.get(parent)?.position() + attach_dir * bond_len;
                    let new_idx = atoms.len();
                    let mut atom = Atom::new([pos.x, pos.y, pos.z], el, hyb, part_id, *uid);
                    *uid = uid.saturating_add(1);
                    if matches!(el, Element::H | Element::F | Element::Cl) {
                        atom.flags = atom.flags.with(AtomFlags::PASSIVANT);
                    }
                    let _ = atom.add_bond(parent, BondOrder::Single);
                    atoms.push(atom);
                    if let Some(p_atom) = atoms.get_mut(parent) {
                        let _ = p_atom.add_bond(new_idx, BondOrder::Single);
                    }
                    Some(new_idx)
                };

                match group {
                    FunctionalGroup::Hydrogen => {
                        let d = host_el.covalent_radius_angstrom()
                            + Element::H.covalent_radius_angstrom();
                        if attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::H,
                            Hybridization::Terminal,
                            d,
                            dir,
                            host_idx,
                        )
                        .is_some()
                        {
                            added_total += 1;
                        }
                    }
                    FunctionalGroup::Fluorine => {
                        let d = host_el.covalent_radius_angstrom()
                            + Element::F.covalent_radius_angstrom();
                        if attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::F,
                            Hybridization::Terminal,
                            d,
                            dir,
                            host_idx,
                        )
                        .is_some()
                        {
                            added_total += 1;
                        }
                    }
                    FunctionalGroup::Chlorine => {
                        let d = host_el.covalent_radius_angstrom()
                            + Element::Cl.covalent_radius_angstrom();
                        if attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::Cl,
                            Hybridization::Terminal,
                            d,
                            dir,
                            host_idx,
                        )
                        .is_some()
                        {
                            added_total += 1;
                        }
                    }
                    FunctionalGroup::Hydroxyl => {
                        let d_o = host_el.covalent_radius_angstrom()
                            + Element::O.covalent_radius_angstrom();
                        if let Some(o_idx) = attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::O,
                            Hybridization::Sp3,
                            d_o,
                            dir,
                            host_idx,
                        ) {
                            added_total += 1;
                            // 104.5° H-O-host angle -> bend away from -dir by 104.5°
                            let bend = (180.0 - 104.5_f64).to_radians();
                            let h_dir = (dir * bend.cos() + perp * bend.sin()).normalize_or(perp);
                            if attach_single(
                                &mut assembly.atoms,
                                &mut next_uid,
                                Element::H,
                                Hybridization::Terminal,
                                0.96,
                                h_dir,
                                o_idx,
                            )
                            .is_some()
                            {
                                added_total += 1;
                            }
                        }
                    }
                    FunctionalGroup::Thiol => {
                        let d_s = host_el.covalent_radius_angstrom()
                            + Element::S.covalent_radius_angstrom();
                        if let Some(s_idx) = attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::S,
                            Hybridization::Sp3,
                            d_s,
                            dir,
                            host_idx,
                        ) {
                            added_total += 1;
                            let bend = (180.0 - 92.1_f64).to_radians();
                            let h_dir = (dir * bend.cos() + perp * bend.sin()).normalize_or(perp);
                            if attach_single(
                                &mut assembly.atoms,
                                &mut next_uid,
                                Element::H,
                                Hybridization::Terminal,
                                1.34,
                                h_dir,
                                s_idx,
                            )
                            .is_some()
                            {
                                added_total += 1;
                            }
                        }
                    }
                    FunctionalGroup::Methyl => {
                        let d_c = host_el.covalent_radius_angstrom()
                            + Element::C.covalent_radius_angstrom();
                        if let Some(c_idx) = attach_single(
                            &mut assembly.atoms,
                            &mut next_uid,
                            Element::C,
                            Hybridization::Sp3,
                            d_c,
                            dir,
                            host_idx,
                        ) {
                            added_total += 1;
                            let perp2 = dir.cross(perp).normalize_or(DVec3::Y);
                            // Tetrahedral 109.47° from -dir => cos(70.53°) = 1/3 along +dir, sqrt(8)/3 radial.
                            let cos_t = 1.0 / 3.0;
                            let sin_t = (8.0_f64 / 9.0).sqrt();
                            for k in 0..3 {
                                let phi = (k as f64) * std::f64::consts::TAU / 3.0;
                                let radial = perp * phi.cos() + perp2 * phi.sin();
                                let h_dir = (dir * cos_t + radial * sin_t).normalize_or(dir);
                                if attach_single(
                                    &mut assembly.atoms,
                                    &mut next_uid,
                                    Element::H,
                                    Hybridization::Terminal,
                                    1.09,
                                    h_dir,
                                    c_idx,
                                )
                                .is_some()
                                {
                                    added_total += 1;
                                }
                            }
                        }
                    }
                }
                let _ = host_pos;
            }
            assembly.next_stable_id = next_uid;
            AtomicEditSummary {
                description: format!("Attached {} (+{added_total} atoms)", group.display_name()),
                affected_atoms: added_total,
            }
        }
        AtomicEditOp::RotatePart {
            part_id,
            axis_origin,
            axis_dir,
            angle_deg,
        } => {
            let axis = axis_dir.normalize_or(DVec3::Z);
            let q = DQuat::from_axis_angle(axis, angle_deg.to_radians());
            let mut count = 0usize;
            for a in &mut assembly.atoms {
                if a.part_id == *part_id {
                    let p = *axis_origin + q * (a.position() - *axis_origin);
                    a.pos = [p.x, p.y, p.z];
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!(
                    "Rotated {} by {angle_deg:+.1}° ({count} atoms)",
                    assembly.part_name(*part_id)
                ),
                affected_atoms: count,
            }
        }
        AtomicEditOp::NudgeAtoms {
            atom_indices,
            delta_angstrom,
        } => {
            let mut count = 0usize;
            for &idx in atom_indices {
                if let Some(a) = assembly.atoms.get_mut(idx) {
                    a.pos[0] += delta_angstrom.x;
                    a.pos[1] += delta_angstrom.y;
                    a.pos[2] += delta_angstrom.z;
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!("Nudged {count} atom(s)"),
                affected_atoms: count,
            }
        }
        AtomicEditOp::ApplyLocalPositions { updates, label } => {
            let mut count = 0usize;
            for &(idx, pos) in updates {
                if let Some(a) = assembly.atoms.get_mut(idx) {
                    a.pos = [pos.x, pos.y, pos.z];
                    count += 1;
                }
            }
            AtomicEditSummary {
                description: format!("{label} ({count} atom(s))"),
                affected_atoms: count,
            }
        }
        AtomicEditOp::DeletePart { part_id } => {
            let part_name = assembly.part_name(*part_id).to_string();
            let indices: Vec<usize> = assembly
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(i, a)| (a.part_id == *part_id).then_some(i))
                .collect();
            let del = apply_atomic_edit(
                assembly,
                &AtomicEditOp::DeleteAtoms {
                    atom_indices: indices,
                },
            );
            assembly.parts.retain(|p| p.id != *part_id);
            assembly.mates.retain(|m| m.part_id() != *part_id);
            AtomicEditSummary {
                description: format!("Deleted part '{part_name}' ({} atoms)", del.affected_atoms),
                affected_atoms: del.affected_atoms,
            }
        }
        AtomicEditOp::MergeParts {
            source_part,
            target_part,
        } => {
            if *source_part == *target_part {
                return AtomicEditSummary {
                    description: "Source and target parts are identical".to_string(),
                    affected_atoms: 0,
                };
            }
            let src_name = assembly.part_name(*source_part).to_string();
            let dst_name = assembly.part_name(*target_part).to_string();
            let mut moved = 0usize;
            for a in &mut assembly.atoms {
                if a.part_id == *source_part {
                    a.part_id = *target_part;
                    moved += 1;
                }
            }
            assembly.parts.retain(|p| p.id != *source_part);
            assembly.mates.retain(|m| m.part_id() != *source_part);
            AtomicEditSummary {
                description: format!("Merged '{src_name}' into '{dst_name}' ({moved} atoms)"),
                affected_atoms: moved,
            }
        }
    }
}

fn set_or_add_bond(atoms: &mut [Atom], src: usize, dst: usize, order: BondOrder) -> bool {
    let Some(atom) = atoms.get_mut(src) else {
        return false;
    };
    if let Some(existing) = atom.bonds.iter_mut().find(|b| b.target() == dst) {
        let Ok(dst_u32) = u32::try_from(dst) else {
            return false;
        };
        if let Some(updated) = InlineBond::new(dst_u32, order) {
            *existing = updated;
            return true;
        }
        return false;
    }
    atom.add_bond(dst, order)
}

/// Computes a clean outward open-valence direction for attaching a functional group to `host_idx`.
fn open_valence_direction(atoms: &[Atom], host_idx: usize) -> DVec3 {
    let Some(host) = atoms.get(host_idx) else {
        return DVec3::Z;
    };
    let p0 = host.position();
    let mut bond_dirs: Vec<DVec3> = Vec::with_capacity(host.bonds.len());
    for b in &host.bonds {
        if let Some(nb) = atoms.get(b.target()) {
            let d = (nb.position() - p0).normalize_or(DVec3::ZERO);
            if d.length_squared() > 0.5 {
                bond_dirs.push(d);
            }
        }
    }
    match bond_dirs.as_slice() {
        [] => DVec3::Z,
        [d0] => {
            // Tetrahedral angle (109.5°) away from single existing bond.
            let perp = arbitrary_perpendicular(*d0);
            let cos_t = -1.0 / 3.0;
            let sin_t = (8.0_f64 / 9.0).sqrt();
            (*d0 * cos_t + perp * sin_t).normalize_or(-*d0)
        }
        [d0, d1] => {
            let bis = (*d0 + *d1).normalize_or(DVec3::ZERO);
            let normal = d0.cross(*d1).normalize_or(arbitrary_perpendicular(*d0));
            // Out of plane tetrahedral lobe (~54.7° from -bisector toward normal).
            let neg_bis = if bis.length_squared() > 0.25 {
                -bis
            } else {
                arbitrary_perpendicular(*d0)
            };
            (neg_bis * 0.577_35 + normal * 0.816_50).normalize_or(normal)
        }
        many => {
            let mut sum = DVec3::ZERO;
            for &d in many {
                sum += d;
            }
            if sum.length_squared() > 1e-6 {
                (-sum).normalize_or(DVec3::Z)
            } else {
                DVec3::Z
            }
        }
    }
}

fn arbitrary_perpendicular(v: DVec3) -> DVec3 {
    let ref_axis = if v.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    v.cross(ref_axis).normalize_or(DVec3::Y)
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

    #[test]
    fn add_remove_bond_attach_groups_rotate_nudge_and_part_ops_work() {
        let mut asm = sample_chain();

        // Add and remove bond between atoms 0 and 3.
        let add = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::AddBond {
                a: 0,
                b: 3,
                order: BondOrder::Double,
            },
        );
        assert_eq!(add.affected_atoms, 2);
        assert!(
            asm.atoms[0]
                .bonds
                .iter()
                .any(|b| b.target() == 3 && b.order() == BondOrder::Double)
        );

        let rem = apply_atomic_edit(&mut asm, &AtomicEditOp::RemoveBond { a: 0, b: 3 });
        assert_eq!(rem.affected_atoms, 2);
        assert!(!asm.atoms[0].bonds.iter().any(|b| b.target() == 3));

        // Attach Hydroxyl (-OH, +2 atoms) to atom 0 and Methyl (-CH3, +4 atoms) to atom 3.
        let oh = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::AttachGroup {
                atom_indices: vec![0],
                group: FunctionalGroup::Hydroxyl,
            },
        );
        assert_eq!(oh.affected_atoms, 2);
        let me = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::AttachGroup {
                atom_indices: vec![3],
                group: FunctionalGroup::Methyl,
            },
        );
        assert_eq!(me.affected_atoms, 4);
        assert_eq!(asm.atoms.len(), 10);

        // Rotate part 0 by 90° around Z through origin and verify atom 0 moved from (0,1,0) -> (-1,0,0).
        let rot = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::RotatePart {
                part_id: 0,
                axis_origin: DVec3::ZERO,
                axis_dir: DVec3::Z,
                angle_deg: 90.0,
            },
        );
        assert_eq!(rot.affected_atoms, 10);
        assert!((asm.atoms[0].pos[0] + 1.0).abs() < 1e-9);
        assert!(asm.atoms[0].pos[1].abs() < 1e-9);

        // Nudge atom 1 by +0.5 Å in Z.
        let nudge = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::NudgeAtoms {
                atom_indices: vec![1],
                delta_angstrom: DVec3::new(0.0, 0.0, 0.5),
            },
        );
        assert_eq!(nudge.affected_atoms, 1);
        assert!((asm.atoms[1].pos[2] - 0.5).abs() < 1e-9);

        // Add second part, merge it into part 0, then delete part 0.
        asm.parts.push(PartMeta {
            id: 1,
            name: "Extra".to_string(),
            material_summary: "H1".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms.push(Atom::new(
            [5.0, 0.0, 0.0],
            Element::H,
            Hybridization::Terminal,
            1,
            999,
        ));
        let merge = apply_atomic_edit(
            &mut asm,
            &AtomicEditOp::MergeParts {
                source_part: 1,
                target_part: 0,
            },
        );
        assert_eq!(merge.affected_atoms, 1);
        assert_eq!(asm.parts.len(), 1);
        assert!(asm.atoms.iter().all(|a| a.part_id == 0));

        let del_part = apply_atomic_edit(&mut asm, &AtomicEditOp::DeletePart { part_id: 0 });
        assert_eq!(del_part.affected_atoms, 11);
        assert!(asm.atoms.is_empty());
        assert!(asm.parts.is_empty());
    }
}

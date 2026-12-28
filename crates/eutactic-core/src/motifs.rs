//! Bottom-up nanomechanics & APM motif grafting palette (`NanomechMotif`) and standalone part
//! extraction (`extract_part_assembly`) for exporting sculpted tooltips and custom covalent
//! junctions back into declarative `.eutactic.toml` (`kind = "import"`) assemblies.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::assembly::{Assembly, PartMeta};
use crate::edit::{AtomicEditOp, apply_atomic_edit};
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization};
use crate::lattice::{BuildBudget, CntSpec, RigidTransform, generate_cnt};
use crate::passivation::{Passivant, PassivationOptions, infer_part_bonds, passivate_part};

/// Focused atomically precise manufacturing (APM) & diamondoid motif library for bottom-up
/// covalent grafting onto open-valence sites, `ACTIVE_SITE` radicals, or replaceable surface
/// passivants (`–H`, `–F`, `–Cl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NanomechMotif {
    /// Rigid cubic-diamond `C₁₀H₁₅` adamantyl bridgehead cage (`sp³`, exact `1.5445 Å` lattice).
    AdamantaneCage,
    /// Elongated double-diamondoid `C₁₄H₁₉` diamantyl cage (`sp³`, `D₃d` axis).
    DiamantaneCage,
    /// Freitas–Merkle `DCB6Ge`-class germanium-apex `C₂` dimer deposition tooltip head.
    Dcb6GeTooltip,
    /// Linear `–C≡C•` ethynyl radical H-abstraction mechanosynthetic tooltip head.
    EthynylRadicalTip,
    /// Planar `–C₆H₃` ortho-benzyne `C₂` dimer transfer aromatic carrier.
    OrthoBenzyneCarrier,
    /// Short passivated `(5,5)` armchair carbon nanotube stub grafted axially via a proximal rim carbon.
    CntStub55,
    /// Rigid linear `–C≡C–C≡C–H` diacetylene spacer rod (`~4.9 Å` reach).
    AlkyneRigidLinker,
    /// Low-friction tetrahedral `–SiF₃` fluorinated silicon end-cap / bearing anchor.
    FluorosilaneAnchor,
}

impl NanomechMotif {
    /// Ordered list of all supported nanomechanical motifs for UI dropdowns and CLI tooling.
    pub const ALL: [Self; 8] = [
        Self::AdamantaneCage,
        Self::DiamantaneCage,
        Self::Dcb6GeTooltip,
        Self::EthynylRadicalTip,
        Self::OrthoBenzyneCarrier,
        Self::CntStub55,
        Self::AlkyneRigidLinker,
        Self::FluorosilaneAnchor,
    ];

    /// Plain-language UI label for dropdowns and toasts.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AdamantaneCage => "Adamantane Cage (C₁₀H₁₅)",
            Self::DiamantaneCage => "Diamantane Cage (C₁₄H₁₉)",
            Self::Dcb6GeTooltip => "DCB6Ge Dimer Tooltip (GeC₂)",
            Self::EthynylRadicalTip => "Ethynyl Radical Tip (–C≡C•)",
            Self::OrthoBenzyneCarrier => "Ortho-Benzyne Carrier (C₆H₃)",
            Self::CntStub55 => "Armchair (5,5) CNT Stub",
            Self::AlkyneRigidLinker => "Alkyne Rigid Linker (–C₄H)",
            Self::FluorosilaneAnchor => "Fluorosilane Anchor (–SiF₃)",
        }
    }

    /// Short plain-language engineering tooltip describing what the motif is used for.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::AdamantaneCage => {
                "Rigid tetrahedral diamondoid structural handle or bearing boss"
            }
            Self::DiamantaneCage => "Elongated double-cage diamondoid strut segment",
            Self::Dcb6GeTooltip => {
                "Germanium-anchored C₂ dimer carrier for mechanosynthetic deposition"
            }
            Self::EthynylRadicalTip => {
                "Slender linear sp radical tip for site-selective H abstraction"
            }
            Self::OrthoBenzyneCarrier => "Aromatic ortho-benzyne ring carrying an active C₂ dimer",
            Self::CntStub55 => "Short passivated (5,5) armchair nanotube bearing or probe stub",
            Self::AlkyneRigidLinker => {
                "Linear rigid diacetylene spacer rod with minimal steric profile"
            }
            Self::FluorosilaneAnchor => {
                "Low-friction fluorinated silicon end-cap for sliding interfaces"
            }
        }
    }
}

/// Configuration for [`graft_nanomech_motif`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotifGraftOptions {
    /// Axial twist rotation around the attachment bond vector in degrees (`0°..=360°`).
    pub twist_deg: f64,
    /// When `true`, scans 12 axial twist orientations (`30°` steps around `twist_deg`) and chooses
    /// the staggered conformation that maximizes steric clearance against surrounding host atoms.
    pub auto_optimize_twist: bool,
    /// When `true` and the selected atom is a terminal passivant (`–H`, `–F`, `–Cl` with 1 bond),
    /// automatically replace that passivant and graft onto its parent host atom along the exact
    /// outward bond vector.
    pub replace_terminal_passivant: bool,
}

impl Default for MotifGraftOptions {
    fn default() -> Self {
        Self {
            twist_deg: 0.0,
            auto_optimize_twist: true,
            replace_terminal_passivant: true,
        }
    }
}

/// Result returned by [`graft_nanomech_motif`].
#[derive(Debug, Clone, PartialEq)]
pub struct MotifGraftResult {
    /// Surviving host atom index in the mutated assembly to which the motif is covalently bonded.
    pub host_atom_index: usize,
    /// Indices of all newly inserted motif atoms in `assembly.atoms`.
    pub added_atom_indices: Vec<usize>,
    /// Minimum non-bonded distance (`Å`) between newly added motif atoms and pre-existing non-host
    /// atoms (`None` if no pre-existing non-host atoms exist).
    pub min_clearance_angstrom: Option<f64>,
    /// Plain-language summary suitable for UI toasts and undo history.
    pub description: String,
}

struct LocalMotifAtom {
    pos: DVec3,
    element: Element,
    hybridization: Hybridization,
    flags: AtomFlags,
}

struct LocalMotifTemplate {
    /// Atoms in local frame where `+Z` is the outward attachment direction and atom `0` is the
    /// proximal attachment atom placed at `DVec3::ZERO`.
    atoms: Vec<LocalMotifAtom>,
    /// Internal undirected covalent bonds `(i, j, order)` within `atoms`.
    bonds: Vec<(usize, usize, BondOrder)>,
    /// Ideal bond length (`Å`) from a carbon host to local atom `0` (adjusted by covalent radii).
    host_bond_order: BondOrder,
}

/// Grafts `motif` covalently onto `selected_atom` inside `assembly`.
///
/// If `selected_atom` is a singly bonded terminal passivant (`H`, `F`, `Cl`) and
/// `opts.replace_terminal_passivant` is `true`, the passivant is removed (safely remapping inline
/// bonds) and the motif is grafted onto its parent atom along the exact `parent → passivant` bond
/// direction. Otherwise, the motif attaches directly to `selected_atom` along its open valence
/// vector.
pub fn graft_nanomech_motif(
    assembly: &mut Assembly,
    selected_atom: usize,
    motif: NanomechMotif,
    opts: MotifGraftOptions,
) -> Result<MotifGraftResult, String> {
    let Some(sel) = assembly.atoms.get(selected_atom).cloned() else {
        return Err(format!("Selected atom #{selected_atom} does not exist."));
    };

    // Determine whether we replace a terminal passivant (directly selected or bonded to a selected
    // surface host atom) or attach directly onto an open valence site.
    let (mut host_idx, attach_dir, replaced_passivant) = if opts.replace_terminal_passivant
        && matches!(sel.element, Element::H | Element::F | Element::Cl)
        && sel.bond_count() == 1
    {
        let Some(parent_idx) = sel.bonds.first().map(|b| b.target()) else {
            return Err("Selected passivant has no parent bond.".to_string());
        };
        let Some(parent) = assembly.atoms.get(parent_idx) else {
            return Err("Passivant parent atom index out of bounds.".to_string());
        };
        let dir = (sel.position() - parent.position()).normalize_or(DVec3::Z);
        let _ = apply_atomic_edit(
            assembly,
            &AtomicEditOp::DeleteAtoms {
                atom_indices: vec![selected_atom],
            },
        );
        let remapped_host = if parent_idx > selected_atom {
            parent_idx.saturating_sub(1)
        } else {
            parent_idx
        };
        (remapped_host, dir, true)
    } else if sel.bond_count() >= 4 && matches!(sel.element, Element::C | Element::Si | Element::Ge)
    {
        let terminal_passivant = if opts.replace_terminal_passivant {
            // Pick the bonded terminal passivant pointing farthest from the host's other neighbors.
            let mut best: Option<(usize, f64)> = None;
            for bn in &sel.bonds {
                let nb_idx = bn.target();
                if let Some(nb) = assembly.atoms.get(nb_idx)
                    && matches!(nb.element, Element::H | Element::F | Element::Cl)
                    && nb.bond_count() == 1
                {
                    let dir = (nb.position() - sel.position()).normalize_or(DVec3::Z);
                    // Prefer +Z / outward-pointing passivant for predictable grafting.
                    let score = dir.z + nb.position().length() * 1.0e-3;
                    if best.is_none_or(|(_, s)| score > s) {
                        best = Some((nb_idx, score));
                    }
                }
            }
            best.map(|(idx, _)| idx)
        } else {
            None
        };
        if let Some(pass_idx) = terminal_passivant {
            let Some(pass_atom) = assembly.atoms.get(pass_idx) else {
                return Err("Bonded passivant index out of bounds.".to_string());
            };
            let dir = (pass_atom.position() - sel.position()).normalize_or(DVec3::Z);
            let _ = apply_atomic_edit(
                assembly,
                &AtomicEditOp::DeleteAtoms {
                    atom_indices: vec![pass_idx],
                },
            );
            let remapped_host = if selected_atom > pass_idx {
                selected_atom.saturating_sub(1)
            } else {
                selected_atom
            };
            (remapped_host, dir, true)
        } else {
            return Err(format!(
                "{} atom #{selected_atom} is a buried 4-coordinated core atom. Select a surface atom or open active site instead.",
                sel.element.display_name()
            ));
        }
    } else {
        let dir = open_valence_dir(&assembly.atoms, selected_atom);
        (selected_atom, dir, false)
    };

    let Some(host_atom) = assembly.atoms.get(host_idx).cloned() else {
        return Err("Target host atom no longer exists after remapping.".to_string());
    };
    if host_atom.bond_count() >= 6 {
        return Err(format!(
            "Host atom #{host_idx} is already at maximum coordination."
        ));
    }

    let template = build_local_motif(motif)?;
    let Some(root_local) = template.atoms.first() else {
        return Err("Motif template produced zero atoms.".to_string());
    };

    let host_bond_len = (host_atom.element.covalent_radius_angstrom()
        + root_local.element.covalent_radius_angstrom())
    .clamp(1.05, 2.35);

    // Collect host + direct 1-hop neighbors so steric clearance scoring skips valid 1-2/1-3 angles.
    let mut host_neighbors = Vec::with_capacity(6);
    host_neighbors.push(host_idx);
    for bn in &host_atom.bonds {
        host_neighbors.push(bn.target());
    }

    // Orient local `+Z` onto `attach_dir`, scanning staggered axial twists when requested so
    // diamondoid cages automatically avoid eclipsed H–H clashes with surrounding surface atoms.
    let base_rot = rotation_from_z_to(attach_dir);
    let anchor_world = host_atom.position() + attach_dir * host_bond_len;
    let pre_existing_len = assembly.atoms.len();

    let eval_clearance = |rot: DQuat| -> Option<f64> {
        let mut min_clr = f64::INFINITY;
        for local in &template.atoms {
            let np = anchor_world + rot * local.pos;
            for old_i in 0..pre_existing_len {
                if host_neighbors.contains(&old_i) {
                    continue;
                }
                let Some(oa) = assembly.atoms.get(old_i) else {
                    continue;
                };
                let d = (np - oa.position()).length();
                if d < min_clr {
                    min_clr = d;
                }
            }
        }
        min_clr.is_finite().then_some(min_clr)
    };

    let mut best_twist_deg = opts.twist_deg;
    let mut best_rot = DQuat::from_axis_angle(attach_dir, best_twist_deg.to_radians()) * base_rot;
    let mut best_clr = eval_clearance(best_rot);
    if opts.auto_optimize_twist
        && template.atoms.len() > 2
        && pre_existing_len > host_neighbors.len()
    {
        for step in 1..12 {
            let cand_deg = (opts.twist_deg + (step as f64) * 30.0).rem_euclid(360.0);
            let cand_rot = DQuat::from_axis_angle(attach_dir, cand_deg.to_radians()) * base_rot;
            let cand_clr = eval_clearance(cand_rot);
            if cand_clr.unwrap_or(f64::INFINITY) > best_clr.unwrap_or(-1.0) {
                best_twist_deg = cand_deg;
                best_rot = cand_rot;
                best_clr = cand_clr;
            }
        }
    }
    let _ = best_twist_deg;
    let rot = best_rot;
    let mut next_uid = assembly
        .atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);

    let mut added_indices = Vec::with_capacity(template.atoms.len());
    for local in &template.atoms {
        let world_p = anchor_world + rot * local.pos;
        let idx = assembly.atoms.len();
        let mut atom = Atom::new(
            [world_p.x, world_p.y, world_p.z],
            local.element,
            local.hybridization,
            host_atom.part_id,
            next_uid,
        );
        atom.flags = local.flags;
        next_uid = next_uid.saturating_add(1);
        assembly.atoms.push(atom);
        added_indices.push(idx);
    }

    // Wire internal covalent bonds of the grafted motif.
    for &(la, lb, order) in &template.bonds {
        let (Some(&ga), Some(&gb)) = (added_indices.get(la), added_indices.get(lb)) else {
            continue;
        };
        if let Some(a) = assembly.atoms.get_mut(ga) {
            let _ = a.add_bond(gb, order);
        }
        if let Some(b) = assembly.atoms.get_mut(gb) {
            let _ = b.add_bond(ga, order);
        }
    }

    // Wire host <-> motif root covalent bond and clear ACTIVE_SITE flag on satisfied host.
    if let Some(&root_global) = added_indices.first() {
        if let Some(host_mut) = assembly.atoms.get_mut(host_idx) {
            let _ = host_mut.add_bond(root_global, template.host_bond_order);
            if host_mut.bond_count() >= 4 {
                host_mut.flags = host_mut.flags.without(AtomFlags::ACTIVE_SITE);
            }
        }
        if let Some(root_mut) = assembly.atoms.get_mut(root_global) {
            let _ = root_mut.add_bond(host_idx, template.host_bond_order);
        }
    } else {
        host_idx = selected_atom;
    }

    assembly.next_stable_id = assembly.next_stable_id.max(next_uid);

    let min_clearance_angstrom = best_clr;

    let action = if replaced_passivant {
        "Replaced surface passivant with"
    } else {
        "Grafted"
    };
    let description = format!(
        "{action} {} (+{} atoms on atom #{host_idx})",
        motif.display_name(),
        added_indices.len()
    );

    Ok(MotifGraftResult {
        host_atom_index: host_idx,
        added_atom_indices: added_indices,
        min_clearance_angstrom,
        description,
    })
}

/// Extracts a single subassembly part (`part_id`) into a clean, standalone 0-indexed [`Assembly`]
/// with remapped covalent bonds, ready for `.mmp` / `.mol2` export and reuse as a `kind = "import"`
/// part inside declarative `.eutactic.toml` recipes.
pub fn extract_part_assembly(assembly: &Assembly, part_id: u16) -> Result<Assembly, String> {
    let part_meta = assembly
        .parts
        .iter()
        .find(|p| p.id == part_id)
        .cloned()
        .ok_or_else(|| format!("Subassembly part #{part_id} not found."))?;

    let mut old_to_new: Vec<Option<usize>> = vec![None; assembly.atoms.len()];
    let mut new_atoms: Vec<Atom> = Vec::new();
    let posed = assembly.posed_positions();

    for (old_i, atom) in assembly.atoms.iter().enumerate() {
        if atom.part_id != part_id {
            continue;
        }
        let new_i = new_atoms.len();
        if let Some(slot) = old_to_new.get_mut(old_i) {
            *slot = Some(new_i);
        }
        let p = posed.get(old_i).copied().unwrap_or_else(|| atom.position());
        let mut cloned = Atom::new(
            [p.x, p.y, p.z],
            atom.element,
            atom.hybridization,
            0,
            atom.stable_id,
        );
        cloned.flags = atom.flags;
        new_atoms.push(cloned);
    }

    if new_atoms.is_empty() {
        return Err(format!("Part '{}' contains zero atoms.", part_meta.name));
    }

    for (old_i, atom) in assembly.atoms.iter().enumerate() {
        let Some(Some(new_i)) = old_to_new.get(old_i).copied() else {
            continue;
        };
        for bn in &atom.bonds {
            if let Some(Some(new_j)) = old_to_new.get(bn.target()).copied()
                && new_i != new_j
                && let Some(dst) = new_atoms.get_mut(new_i)
            {
                let _ = dst.add_bond(new_j, bn.order());
            }
        }
    }

    let mut out = Assembly::new(part_meta.name.clone());
    out.parts.push(PartMeta {
        id: 0,
        name: part_meta.name,
        material_summary: part_meta.material_summary,
        visible: true,
        frozen: part_meta.frozen,
    });
    out.next_stable_id = new_atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    out.atoms = new_atoms;
    Ok(out)
}

fn build_local_motif(motif: NanomechMotif) -> Result<LocalMotifTemplate, String> {
    match motif {
        NanomechMotif::AdamantaneCage => Ok(build_diamondoid_cage(false, false)),
        NanomechMotif::DiamantaneCage => Ok(build_diamondoid_cage(true, false)),
        NanomechMotif::Dcb6GeTooltip => Ok(build_diamondoid_cage(true, true)),
        NanomechMotif::EthynylRadicalTip => Ok(build_ethynyl_radical()),
        NanomechMotif::OrthoBenzyneCarrier => Ok(build_ortho_benzyne()),
        NanomechMotif::CntStub55 => build_cnt_55_stub(),
        NanomechMotif::AlkyneRigidLinker => Ok(build_alkyne_linker()),
        NanomechMotif::FluorosilaneAnchor => Ok(build_fluorosilane()),
    }
}

/// Constructs exact cubic-diamond (`a = 3.567 Å`, `q = a/4 = 0.89175 Å`) bridgehead cages aligned
/// with their `(111)` symmetry axis along `+Z` and proximal bridgehead carbon `B0` at `DVec3::ZERO`.
///
/// - `diamantane = false`: `C₁₀H₁₅` adamantyl cage (10 C, 15 H).
/// - `diamantane = true, ge_dimer_tip = false`: `C₁₄H₁₉` diamantyl cage (14 C, 19 H).
/// - `diamantane = true, ge_dimer_tip = true`: `DCB6Ge`-class germanium-apex `C≡C` dimer tooltip
///   (`Ge` replacing apical `A_tip`, carrying an `sp` `C≡C` dimer with outer `ACTIVE_SITE` radical).
fn build_diamondoid_cage(diamantane: bool, ge_dimer_tip: bool) -> LocalMotifTemplate {
    const Q: f64 = 3.567 / 4.0;
    const D_CH: f64 = 1.09;

    // Integer diamond sublattice coordinates (multiplied by Q) where B0=(0,0,0) has its missing
    // fourth bond along (-1,-1,-1) toward the host, so (+1,+1,+1) points strictly along local +Z.
    let mut coords_i: Vec<[i32; 3]> = vec![
        [0, 0, 0],  // 0: B0 (host bridgehead)
        [-1, 1, 1], // 1: A1
        [1, -1, 1], // 2: A2
        [1, 1, -1], // 3: A3
        [0, 2, 2],  // 4: B1
        [2, 0, 2],  // 5: B2
        [2, 2, 0],  // 6: B3
        [1, 1, 3],  // 7: A12
        [1, 3, 1],  // 8: A13
        [3, 1, 1],  // 9: A23
    ];
    let mut bonds: Vec<(usize, usize, BondOrder)> = vec![
        (0, 1, BondOrder::Single),
        (0, 2, BondOrder::Single),
        (0, 3, BondOrder::Single),
        (1, 4, BondOrder::Single),
        (2, 5, BondOrder::Single),
        (3, 6, BondOrder::Single),
        (4, 7, BondOrder::Single),
        (5, 7, BondOrder::Single),
        (4, 8, BondOrder::Single),
        (6, 8, BondOrder::Single),
        (5, 9, BondOrder::Single),
        (6, 9, BondOrder::Single),
    ];

    if diamantane {
        coords_i.extend_from_slice(&[
            [2, 2, 4], // 10: B12
            [2, 4, 2], // 11: B13
            [4, 2, 2], // 12: B23
            [3, 3, 3], // 13: A_tip (or Ge apex)
        ]);
        bonds.extend_from_slice(&[
            (7, 10, BondOrder::Single),
            (8, 11, BondOrder::Single),
            (9, 12, BondOrder::Single),
            (10, 13, BondOrder::Single),
            (11, 13, BondOrder::Single),
            (12, 13, BondOrder::Single),
        ]);
    }

    // Rotate (1,1,1)/sqrt(3) onto +Z so B0's missing (-1,-1,-1) bond aligns along -Z (toward host).
    let axis_111 = DVec3::new(1.0, 1.0, 1.0).normalize();
    let rot = DQuat::from_rotation_arc(axis_111, DVec3::Z);

    let mut atoms: Vec<LocalMotifAtom> = coords_i
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let is_ge = diamantane && ge_dimer_tip && i == 13;
            let raw = DVec3::new(
                f64::from(c[0]) * Q,
                f64::from(c[1]) * Q,
                f64::from(c[2]) * Q,
            );
            // Slightly lengthen Ge–C bonds along +Z for realistic Ge apex clearance (~1.95 Å).
            let pos = if is_ge {
                rot * raw + DVec3::new(0.0, 0.0, 0.32)
            } else {
                rot * raw
            };
            LocalMotifAtom {
                pos,
                element: if is_ge { Element::Ge } else { Element::C },
                hybridization: Hybridization::Sp3,
                flags: AtomFlags::NONE,
            }
        })
        .collect();

    // Exact tetrahedral neighbor directions in lattice frame for sublattice B (even sum) & A (odd sum).
    let b_dirs: [[i32; 3]; 4] = [[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]];
    let a_dirs: [[i32; 3]; 4] = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]];

    let n_core = coords_i.len();
    for i in 1..n_core {
        if diamantane && ge_dimer_tip && i == 13 {
            continue;
        }
        let Some(&ci) = coords_i.get(i) else {
            continue;
        };
        let parity_odd = (ci[0] + ci[1] + ci[2]).rem_euclid(2) != 0;
        let dirs = if parity_odd { &a_dirs } else { &b_dirs };
        let Some(base_pos) = atoms.get(i).map(|a| a.pos) else {
            continue;
        };
        for d in dirs {
            let nbr = [ci[0] + d[0], ci[1] + d[1], ci[2] + d[2]];
            let occupied = coords_i.contains(&nbr);
            if !occupied {
                let h_dir = (rot * DVec3::new(f64::from(d[0]), f64::from(d[1]), f64::from(d[2])))
                    .normalize_or(DVec3::Z);
                let h_idx = atoms.len();
                atoms.push(LocalMotifAtom {
                    pos: base_pos + h_dir * D_CH,
                    element: Element::H,
                    hybridization: Hybridization::Terminal,
                    flags: AtomFlags::PASSIVANT,
                });
                bonds.push((i, h_idx, BondOrder::Single));
            }
        }
    }

    // For DCB6Ge tooltip head: mount axial sp C≡C dimer onto the Ge apex (atom 13).
    if diamantane
        && ge_dimer_tip
        && let Some(ge_pos) = atoms.get(13).map(|a| a.pos)
    {
        let c1_idx = atoms.len();
        atoms.push(LocalMotifAtom {
            pos: ge_pos + DVec3::new(0.0, 0.0, 1.95),
            element: Element::C,
            hybridization: Hybridization::Sp,
            flags: AtomFlags::ACTIVE_SITE,
        });
        let c2_idx = atoms.len();
        atoms.push(LocalMotifAtom {
            pos: ge_pos + DVec3::new(0.0, 0.0, 1.95 + 1.21),
            element: Element::C,
            hybridization: Hybridization::Sp,
            flags: AtomFlags::ACTIVE_SITE,
        });
        bonds.push((13, c1_idx, BondOrder::Single));
        bonds.push((c1_idx, c2_idx, BondOrder::Triple));
    }

    LocalMotifTemplate {
        atoms,
        bonds,
        host_bond_order: BondOrder::Single,
    }
}

fn build_ethynyl_radical() -> LocalMotifTemplate {
    LocalMotifTemplate {
        atoms: vec![
            LocalMotifAtom {
                pos: DVec3::ZERO,
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: DVec3::new(0.0, 0.0, 1.21),
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::ACTIVE_SITE,
            },
        ],
        bonds: vec![(0, 1, BondOrder::Triple)],
        host_bond_order: BondOrder::Single,
    }
}

fn build_ortho_benzyne() -> LocalMotifTemplate {
    // Planar aromatic hexagon in the XZ plane with C0 at origin, extending along +Z, and ortho
    // apical C3≡C4 dimer carrying the reactive C₂ unit.
    let r = 1.40_f64;
    let dx = r * (60.0_f64.to_radians().sin());
    let dz = r * (60.0_f64.to_radians().cos());
    let c0 = DVec3::ZERO;
    let c1 = DVec3::new(dx, 0.0, dz);
    let c2 = DVec3::new(dx, 0.0, dz + r);
    let c3 = DVec3::new(0.0, 0.0, 2.0 * r);
    let c4 = DVec3::new(-dx, 0.0, dz + r);
    let c5 = DVec3::new(-dx, 0.0, dz);

    let center = DVec3::new(0.0, 0.0, r);
    let h_cap = |c: DVec3| c + (c - center).normalize_or(DVec3::X) * 1.09;

    LocalMotifTemplate {
        atoms: vec![
            LocalMotifAtom {
                pos: c0,
                element: Element::C,
                hybridization: Hybridization::Sp2,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: c1,
                element: Element::C,
                hybridization: Hybridization::Sp2,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: c2,
                element: Element::C,
                hybridization: Hybridization::Sp2,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: c3,
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::ACTIVE_SITE,
            },
            LocalMotifAtom {
                pos: c4,
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::ACTIVE_SITE,
            },
            LocalMotifAtom {
                pos: c5,
                element: Element::C,
                hybridization: Hybridization::Sp2,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: h_cap(c1),
                element: Element::H,
                hybridization: Hybridization::Terminal,
                flags: AtomFlags::PASSIVANT,
            },
            LocalMotifAtom {
                pos: h_cap(c2),
                element: Element::H,
                hybridization: Hybridization::Terminal,
                flags: AtomFlags::PASSIVANT,
            },
            LocalMotifAtom {
                pos: h_cap(c5),
                element: Element::H,
                hybridization: Hybridization::Terminal,
                flags: AtomFlags::PASSIVANT,
            },
        ],
        bonds: vec![
            (0, 1, BondOrder::Aromatic),
            (1, 2, BondOrder::Aromatic),
            (2, 3, BondOrder::Single),
            (3, 4, BondOrder::Triple),
            (4, 5, BondOrder::Single),
            (5, 0, BondOrder::Aromatic),
            (1, 6, BondOrder::Single),
            (2, 7, BondOrder::Single),
            (5, 8, BondOrder::Single),
        ],
        host_bond_order: BondOrder::Single,
    }
}

fn build_cnt_55_stub() -> Result<LocalMotifTemplate, String> {
    let budget = BuildBudget::default();
    let spec = CntSpec {
        n: 5,
        m: 5,
        length_angstrom: 5.0,
        bond_length_angstrom: 1.42,
        element: Element::C,
        transform: RigidTransform::IDENTITY,
    };
    let mut atoms = generate_cnt(&spec, 0, 1, &budget).map_err(|e| e.to_string())?;
    infer_part_bonds(&mut atoms, 0);

    // Pick the lowest-Z proximal rim carbon (bond_count == 2) as the attachment atom, move it to
    // local index 0 at the origin, and mark it temporarily saturated so passivation leaves its
    // host-attachment valence open while capping all other open rim carbons cleanly with H.
    let root_idx = atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.bond_count() == 2)
        .min_by(|(_, a), (_, b)| a.pos[2].total_cmp(&b.pos[2]))
        .map(|(i, _)| i)
        .ok_or_else(|| "Could not locate proximal rim carbon on (5,5) CNT stub.".to_string())?;

    if let Some(root) = atoms.get_mut(root_idx) {
        root.flags = root.flags.with(AtomFlags::ACTIVE_SITE);
    }
    let mut next_uid = u32::try_from(atoms.len()).unwrap_or(1000).saturating_add(1);
    passivate_part(
        &mut atoms,
        0,
        &PassivationOptions {
            default_passivant: Passivant::Hydrogen,
            reconstruct_100_dimers: false,
            ..PassivationOptions::default()
        },
        &mut next_uid,
        &budget,
    )
    .map_err(|e| e.to_string())?;
    if let Some(root) = atoms.get_mut(root_idx) {
        root.flags = root.flags.without(AtomFlags::ACTIVE_SITE);
    }

    // Mount the (5,5) CNT stub on a short rigid ethynyl stem (`host – C0 ≡ C1 – CNT_rim`) so the
    // proximal rim H caps clear the host surface cleanly with zero steric clash.
    const STEM_C0_C1: f64 = 1.21;
    const STEM_C1_CNT: f64 = 1.44;
    let stem_offset = DVec3::new(0.0, 0.0, STEM_C0_C1 + STEM_C1_CNT);

    let origin = atoms
        .get(root_idx)
        .map(Atom::position)
        .unwrap_or(DVec3::ZERO);

    let mut local_atoms = Vec::with_capacity(atoms.len() + 2);
    local_atoms.push(LocalMotifAtom {
        pos: DVec3::ZERO,
        element: Element::C,
        hybridization: Hybridization::Sp,
        flags: AtomFlags::NONE,
    });
    local_atoms.push(LocalMotifAtom {
        pos: DVec3::new(0.0, 0.0, STEM_C0_C1),
        element: Element::C,
        hybridization: Hybridization::Sp,
        flags: AtomFlags::NONE,
    });

    let mut local_bonds = vec![
        (0, 1, BondOrder::Triple),
        (1, 2 + root_idx, BondOrder::Single),
    ];

    for (old_i, a) in atoms.iter().enumerate() {
        local_atoms.push(LocalMotifAtom {
            pos: (a.position() - origin) + stem_offset,
            element: a.element,
            hybridization: a.hybridization,
            flags: a.flags,
        });
        for bn in &a.bonds {
            let old_j = bn.target();
            if old_i < old_j {
                local_bonds.push((2 + old_i, 2 + old_j, bn.order()));
            }
        }
    }

    Ok(LocalMotifTemplate {
        atoms: local_atoms,
        bonds: local_bonds,
        host_bond_order: BondOrder::Single,
    })
}

fn build_alkyne_linker() -> LocalMotifTemplate {
    LocalMotifTemplate {
        atoms: vec![
            LocalMotifAtom {
                pos: DVec3::ZERO,
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: DVec3::new(0.0, 0.0, 1.21),
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: DVec3::new(0.0, 0.0, 1.21 + 1.38),
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: DVec3::new(0.0, 0.0, 1.21 + 1.38 + 1.21),
                element: Element::C,
                hybridization: Hybridization::Sp,
                flags: AtomFlags::NONE,
            },
            LocalMotifAtom {
                pos: DVec3::new(0.0, 0.0, 1.21 + 1.38 + 1.21 + 1.07),
                element: Element::H,
                hybridization: Hybridization::Terminal,
                flags: AtomFlags::PASSIVANT,
            },
        ],
        bonds: vec![
            (0, 1, BondOrder::Triple),
            (1, 2, BondOrder::Single),
            (2, 3, BondOrder::Triple),
            (3, 4, BondOrder::Single),
        ],
        host_bond_order: BondOrder::Single,
    }
}

fn build_fluorosilane() -> LocalMotifTemplate {
    const D_SIF: f64 = 1.56;
    let tilt = (180.0 - 109.471_f64).to_radians();
    let cos_t = tilt.cos();
    let sin_t = tilt.sin();
    let mut atoms = vec![LocalMotifAtom {
        pos: DVec3::ZERO,
        element: Element::Si,
        hybridization: Hybridization::Sp3,
        flags: AtomFlags::NONE,
    }];
    let mut bonds = Vec::with_capacity(3);
    for k in 0..3 {
        let phi = (k as f64) * std::f64::consts::TAU / 3.0;
        let dir = DVec3::new(sin_t * phi.cos(), sin_t * phi.sin(), cos_t);
        let idx = atoms.len();
        atoms.push(LocalMotifAtom {
            pos: dir * D_SIF,
            element: Element::F,
            hybridization: Hybridization::Terminal,
            flags: AtomFlags::PASSIVANT,
        });
        bonds.push((0, idx, BondOrder::Single));
    }
    LocalMotifTemplate {
        atoms,
        bonds,
        host_bond_order: BondOrder::Single,
    }
}

fn open_valence_dir(atoms: &[Atom], idx: usize) -> DVec3 {
    let Some(host) = atoms.get(idx) else {
        return DVec3::Z;
    };
    let hp = host.position();
    let mut sum = DVec3::ZERO;
    for bn in &host.bonds {
        if let Some(nb) = atoms.get(bn.target()) {
            sum += (nb.position() - hp).normalize_or(DVec3::ZERO);
        }
    }
    if sum.length_squared() > 1e-6 {
        (-sum).normalize_or(DVec3::Z)
    } else {
        DVec3::Z
    }
}

fn rotation_from_z_to(target: DVec3) -> DQuat {
    let u = target.normalize_or(DVec3::Z);
    if u.dot(DVec3::Z) < -0.999_999 {
        DQuat::from_axis_angle(DVec3::X, std::f64::consts::PI)
    } else {
        DQuat::from_rotation_arc(DVec3::Z, u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::{DrcConfig, run_drc};

    fn make_diamantane_handle() -> Assembly {
        let mut asm = make_methyl_host();
        let _ = graft_nanomech_motif(
            &mut asm,
            1,
            NanomechMotif::DiamantaneCage,
            MotifGraftOptions::default(),
        )
        .expect("build diamantane handle");
        asm
    }

    fn make_methyl_host() -> Assembly {
        let mut asm = Assembly::new("Methyl Host");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Host".to_string(),
            material_summary: "CH4".to_string(),
            visible: true,
            frozen: false,
        });
        let c = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        let h0 = Atom::new([0.0, 0.0, 1.09], Element::H, Hybridization::Terminal, 0, 2);
        let tilt = (109.471_f64).to_radians();
        let mut atoms = vec![c, h0];
        for k in 0_u32..3 {
            let phi = f64::from(k) * std::f64::consts::TAU / 3.0;
            let p = DVec3::new(tilt.sin() * phi.cos(), tilt.sin() * phi.sin(), tilt.cos()) * 1.09;
            atoms.push(Atom::new(
                [p.x, p.y, p.z],
                Element::H,
                Hybridization::Terminal,
                0,
                3 + k,
            ));
        }
        for i in 1..atoms.len() {
            let _ = atoms[0].add_bond(i, BondOrder::Single);
            let _ = atoms[i].add_bond(0, BondOrder::Single);
        }
        asm.atoms = atoms;
        asm.next_stable_id = 10;
        asm
    }

    #[test]
    fn all_eight_nanomech_motifs_graft_cleanly_with_zero_drc_errors() {
        // 1. Verify internal chemical/geometric validity of all 8 motifs on a tetrahedral host.
        let methyl = make_methyl_host();
        for &motif in &NanomechMotif::ALL {
            let mut asm = methyl.clone();
            let res = graft_nanomech_motif(&mut asm, 1, motif, MotifGraftOptions::default())
                .expect("graft motif on methyl");
            assert!(
                !res.added_atom_indices.is_empty(),
                "{motif:?} must insert atoms"
            );
            let drc = run_drc(&asm, &DrcConfig::default());
            assert_eq!(
                drc.error_count, 0,
                "{motif:?} produced internal DRC errors: {:?}",
                drc.findings
            );
        }

        // 2. Verify grafting onto the axial bridgehead H of a diamondoid diamantane handle.
        let handle = make_diamantane_handle();
        let apex_h = handle
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element == Element::H && a.bond_count() == 1)
            .max_by(|(_, a), (_, b)| a.pos[2].total_cmp(&b.pos[2]))
            .map(|(i, _)| i)
            .expect("apical H");

        for &motif in &NanomechMotif::ALL {
            let mut asm = handle.clone();
            let res = graft_nanomech_motif(&mut asm, apex_h, motif, MotifGraftOptions::default())
                .expect("graft motif on diamondoid handle");
            assert!(!res.added_atom_indices.is_empty());
            let drc = run_drc(&asm, &DrcConfig::default());
            assert_eq!(
                drc.error_count, 0,
                "{motif:?} on diamondoid handle produced DRC errors: {:?}",
                drc.findings
            );
        }
    }

    #[test]
    fn extract_part_assembly_isolates_single_part_with_valid_bonds() {
        let mut asm = make_methyl_host();
        let n0 = asm.atoms.len();
        asm.parts.push(PartMeta {
            id: 1,
            name: "Tip".to_string(),
            material_summary: "C2".to_string(),
            visible: true,
            frozen: false,
        });
        let a = Atom::new([20.0, 0.0, 0.0], Element::C, Hybridization::Sp, 1, 9001);
        let b = Atom::new([21.21, 0.0, 0.0], Element::C, Hybridization::Sp, 1, 9002);
        asm.atoms.push(a);
        asm.atoms.push(b);
        let _ = asm.atoms[n0].add_bond(n0 + 1, BondOrder::Triple);
        let _ = asm.atoms[n0 + 1].add_bond(n0, BondOrder::Triple);

        let extracted = extract_part_assembly(&asm, 1).expect("extract part 1");
        assert_eq!(extracted.atoms.len(), 2);
        assert_eq!(extracted.parts.len(), 1);
        assert_eq!(extracted.atoms[0].bonds[0].target(), 1);
        assert_eq!(extracted.atoms[1].bonds[0].target(), 0);
    }
}

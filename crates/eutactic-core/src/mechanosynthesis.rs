//! M10 Transactional Mechanosynthetic Operations, Tooltip State Machine, and Sub-Box Splice/Commit.
//!
//! Provides pure-Rust, `wasm32`-ready primitives for closing the loop between live reactive
//! sub-box chemistry and persistent parent [`Assembly`] mutations:
//! - [`MechanosyntheticOp`] enumerating atomic placement, abstraction, passivation, and tooltip recharge.
//! - [`TooltipChargeState`] and [`TooltipRack`] enforcing realistic `Loaded` → `Spent` → `Recharge` cycles.
//! - [`classify_mechanosynthetic_outcome`] partitioning post-retraction covalent bond graphs via BFS
//!   from fixed substrate and spring-coupled tooltip anchors to distinguish clean transfers from
//!   failed transfers, side reactions, and tip damage.
//! - [`splice_mechanosynthetic_result`] committing relaxed active atoms, removing abstracted atoms,
//!   appending deposited atoms, updating local covalent topology, and running post-commit Atomic DRC.

use std::collections::VecDeque;

use glam::DVec3;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::Assembly;
use crate::dfm::TooltipKind;
use crate::drc::{DrcConfig, DrcReport, run_drc};
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization};
use crate::subbox::{
    CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, DynamicBond, SubboxRole, infer_dynamic_bonds,
};

/// Charge state of a single physical mechanosynthesis tooltip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TooltipChargeState {
    /// Tooltip carries its active reagent or radical apex and is ready for a reactive stroke.
    Loaded,
    /// Tooltip has executed a covalent transfer and must dock at a recharge station before reuse.
    Spent,
}

impl TooltipChargeState {
    /// Plain-language status label for UI badges and CLI output.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Loaded => "Loaded",
            Self::Spent => "Spent (Recharge Required)",
        }
    }
}

/// Stateful rack tracking the `Loaded` / `Spent` lifecycle of the three standard mechanosynthesis tooltips.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TooltipRack {
    /// Charge state of the `DCB6Ge` C₂ dimer placement tooltip.
    pub dcb6ge: TooltipChargeState,
    /// Charge state of the H-abstraction radical tooltip.
    pub h_abstraction: TooltipChargeState,
    /// Charge state of the H-donation passivation tooltip.
    pub h_donation: TooltipChargeState,
    /// Total committed mechanosynthetic strokes executed on this rack.
    pub strokes_committed: usize,
    /// Total tooltip feedstock recharge cycles completed.
    pub recharges_completed: usize,
}

impl Default for TooltipRack {
    fn default() -> Self {
        Self::new_loaded()
    }
}

impl TooltipRack {
    /// Creates a fresh tooltip rack with every tooltip loaded and ready.
    #[must_use]
    pub const fn new_loaded() -> Self {
        Self {
            dcb6ge: TooltipChargeState::Loaded,
            h_abstraction: TooltipChargeState::Loaded,
            h_donation: TooltipChargeState::Loaded,
            strokes_committed: 0,
            recharges_completed: 0,
        }
    }

    /// Returns the current [`TooltipChargeState`] for `tooltip`.
    #[must_use]
    pub const fn state(&self, tooltip: TooltipKind) -> TooltipChargeState {
        match tooltip {
            TooltipKind::Dcb6Ge => self.dcb6ge,
            TooltipKind::HAbstraction => self.h_abstraction,
            TooltipKind::HDonation => self.h_donation,
        }
    }

    /// Returns `true` if `tooltip` is currently [`TooltipChargeState::Loaded`].
    #[must_use]
    pub const fn is_loaded(&self, tooltip: TooltipKind) -> bool {
        matches!(self.state(tooltip), TooltipChargeState::Loaded)
    }

    /// Marks `tooltip` as [`TooltipChargeState::Spent`] after a committed transfer.
    pub fn mark_spent(&mut self, tooltip: TooltipKind) {
        match tooltip {
            TooltipKind::Dcb6Ge => self.dcb6ge = TooltipChargeState::Spent,
            TooltipKind::HAbstraction => self.h_abstraction = TooltipChargeState::Spent,
            TooltipKind::HDonation => self.h_donation = TooltipChargeState::Spent,
        }
        self.strokes_committed += 1;
    }

    /// Recharges `tooltip` back to [`TooltipChargeState::Loaded`] at the feedstock station.
    pub fn recharge(&mut self, tooltip: TooltipKind) {
        match tooltip {
            TooltipKind::Dcb6Ge => self.dcb6ge = TooltipChargeState::Loaded,
            TooltipKind::HAbstraction => self.h_abstraction = TooltipChargeState::Loaded,
            TooltipKind::HDonation => self.h_donation = TooltipChargeState::Loaded,
        }
        self.recharges_completed += 1;
    }
}

/// Transactional mechanosynthetic operation targeting an [`Assembly`] surface site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MechanosyntheticOp {
    /// Abstract a terminal surface hydrogen (`H`) using an `H-Abstraction` radical tooltip.
    ///
    /// `target_atom` may be either the surface `H` atom itself or its bonded host carbon if that
    /// carbon carries a single exposed surface `H`.
    AbstractHydrogen {
        /// Parent assembly atom index of the target surface `H` (or its host `C`).
        target_atom: usize,
    },
    /// Deposit a `C₂` dimer across two neighboring bare radical surface carbons (`•C_a — C_b•`).
    DepositDimer {
        /// First bare radical surface carbon index in the parent assembly.
        site_a: usize,
        /// Second bare radical surface carbon index in the parent assembly.
        site_b: usize,
    },
    /// Donate a passivating hydrogen (`H`) onto a bare radical surface carbon (`C•`).
    DonateHydrogen {
        /// Parent assembly atom index of the bare radical carbon to passivate.
        target_atom: usize,
    },
    /// Dock a spent tooltip at the feedstock station to restore [`TooltipChargeState::Loaded`].
    RechargeTooltip {
        /// Tooltip species to recharge.
        tooltip: TooltipKind,
    },
}

impl MechanosyntheticOp {
    /// Returns the physical [`TooltipKind`] required to execute this operation.
    #[must_use]
    pub const fn tooltip_kind(self) -> TooltipKind {
        match self {
            Self::AbstractHydrogen { .. } => TooltipKind::HAbstraction,
            Self::DepositDimer { .. } => TooltipKind::Dcb6Ge,
            Self::DonateHydrogen { .. } => TooltipKind::HDonation,
            Self::RechargeTooltip { tooltip } => tooltip,
        }
    }

    /// Plain-language operation title for UI logs, toasts, and CLI reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AbstractHydrogen { .. } => "Hydrogen Abstraction",
            Self::DepositDimer { .. } => "C2 Dimer Deposition",
            Self::DonateHydrogen { .. } => "Hydrogen Passivation",
            Self::RechargeTooltip { .. } => "Tooltip Recharge",
        }
    }
}

/// Physical outcome verdict of a live reactive mechanosynthetic stroke.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MechanosyntheticVerdict {
    /// Intended covalent transfer completed cleanly with zero unintended side reactions and an intact tooltip.
    TransferSucceeded,
    /// Tooltip retracted intact without transferring atoms (e.g. off-target jitter or high barrier).
    TransferFailed,
    /// Unintended covalent rearrangement occurred (wrong atom transferred, cross-link, or stuck tip).
    SideReaction,
    /// Tooltip shank fractured onto the workpiece or ripped structural workpiece atoms loose.
    TipDamaged,
}

impl MechanosyntheticVerdict {
    /// Plain-language verdict label for UI badges and CLI output.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::TransferSucceeded => "Transfer Succeeded",
            Self::TransferFailed => "Transfer Failed",
            Self::SideReaction => "Side Reaction",
            Self::TipDamaged => "Tip Damaged",
        }
    }

    /// Returns `true` only when the reactive stroke succeeded cleanly and is safe to commit.
    #[must_use]
    pub const fn is_success(self) -> bool {
        matches!(self, Self::TransferSucceeded)
    }
}

/// Origin classification of each atom inside a mechanosynthetic reactive sub-box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubboxAtomOrigin {
    /// Atom originating from parent `Assembly::atoms[parent_index]`.
    Workpiece(usize),
    /// Active cargo atom carried by the tooltip (`C₂` dimer or donor `H`) intended to deposit.
    TooltipPayload,
    /// Structural diamondoid handle/cage atom belonging to the tooltip (must retract intact).
    TooltipShank,
    /// Temporary boundary hydrogen cap inserted when carving the sub-box (never spliced back).
    BoundaryCapHydrogen,
}

/// Provenance map linking a reactive sub-box back to its parent [`Assembly`] for exact splicing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MechanosyntheticSubboxMap {
    /// Per-atom provenance aligned 1-to-1 with `subbox.assembly.atoms`.
    pub origins: Vec<SubboxAtomOrigin>,
    /// Destination workpiece `part_id` in the parent assembly for deposited payload atoms.
    pub workpiece_part_id: u16,
    /// Sub-box indices of the targeted workpiece site atom(s):
    /// - `AbstractHydrogen`: `[target_h_sub, host_c_sub]`
    /// - `DepositDimer`: `[site_a_sub, site_b_sub]`
    /// - `DonateHydrogen`: `[target_c_sub]`
    pub target_subbox_indices: Vec<usize>,
    /// Sub-box indices of tooltip payload cargo atom(s) (`[]`, `[c1, c2]`, or `[h_donor]`).
    pub payload_subbox_indices: Vec<usize>,
    /// Parent assembly atom index of the primary host carbon(s) targeted by this op.
    pub target_parent_hosts: Vec<usize>,
}

/// Validated site geometry resolved on a parent [`Assembly`] before carving a reactive sub-box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSiteTarget {
    /// Canonicalized operation (e.g. `AbstractHydrogen` always points to the exact `H` index).
    pub canonical_op: MechanosyntheticOp,
    /// Workpiece `part_id` owning the targeted surface site.
    pub workpiece_part_id: u16,
    /// World-space target center in Ångströms.
    pub site_center: DVec3,
    /// Outward surface normal estimated from local covalent bonds.
    pub outward_normal: DVec3,
    /// Dimer bond axis (for `DepositDimer`), or an arbitrary tangent perpendicular to `outward_normal`.
    pub site_tangent: DVec3,
    /// Specific surface `H` atom index for `AbstractHydrogen`, if applicable.
    pub target_h_atom: Option<usize>,
    /// Host surface carbon index(es) involved in the reaction (`1` for H ops, `2` for `DepositDimer`).
    pub host_carbons: Vec<usize>,
}

/// Errors returned while validating or committing a mechanosynthetic operation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MechanosynthCoreError {
    /// Tooltip is spent and must be recharged before executing another stroke.
    #[error("{0} is spent. Recharge the tooltip at the feedstock station before the next stroke.")]
    TooltipSpent(&'static str),
    /// Target atom index is out of range for the assembly.
    #[error("Selected site atom #{0} does not exist in the active assembly.")]
    InvalidAtomIndex(usize),
    /// Target site does not match the chemical prerequisites of the requested operation.
    #[error("{0}")]
    InvalidSiteChemistry(String),
    /// Attempted to splice a sub-box whose provenance map length disagrees with the coordinates.
    #[error("Sub-box provenance map length mismatch ({expected} expected, {actual} found).")]
    SubboxMapMismatch {
        /// Expected atom count.
        expected: usize,
        /// Actual coordinate/map count.
        actual: usize,
    },
    /// Attempted to commit a failed, side-reacted, or tip-damaged stroke without override.
    #[error("Cannot commit stroke with verdict '{0}': {1}")]
    RefusedCommit(&'static str, String),
}

/// Detailed topology analysis and splice plan derived from a post-retraction reactive sub-box frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MechanosyntheticOutcome {
    /// Classified physical verdict (`TransferSucceeded`, `TransferFailed`, `SideReaction`, `TipDamaged`).
    pub verdict: MechanosyntheticVerdict,
    /// Plain-language engineering explanation of what happened during the stroke.
    pub explanation: String,
    /// Parent assembly atom indices cleanly abstracted onto the tooltip (to delete on commit).
    pub removed_parent_atoms: Vec<usize>,
    /// Sub-box indices of tooltip payload atoms cleanly deposited onto the workpiece (to append on commit).
    pub added_payload_subbox_indices: Vec<usize>,
    /// Sub-box indices of surviving active workpiece atoms whose coordinates should be updated.
    pub updated_workpiece_subbox_indices: Vec<usize>,
    /// Number of unintended bond changes or misplaced atoms detected.
    pub unintended_events: usize,
    /// True if workpiece and tooltip remained covalently welded after retraction.
    pub cold_welded: bool,
}

/// Summary returned after splicing a verified reactive stroke into the parent [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MechanosyntheticCommitReport {
    /// Plain-language summary suitable for toasts, history logs, and CLI output.
    pub description: String,
    /// Number of new atoms spliced onto the workpiece.
    pub atoms_added: usize,
    /// Number of abstracted workpiece atoms removed.
    pub atoms_removed: usize,
    /// Number of active workpiece atoms whose coordinates were relaxed in place.
    pub atoms_updated: usize,
    /// Fresh Atomic DRC report evaluated on the mutated parent assembly.
    pub post_commit_drc: DrcReport,
}

/// Descriptor for a surface `(100) 2×1` dimer pair discovered on an [`Assembly`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceDimerPair {
    /// First surface dimer carbon index.
    pub carbon_a: usize,
    /// Second surface dimer carbon index.
    pub carbon_b: usize,
    /// Terminal surface hydrogen bonded to `carbon_a`, if passivated.
    pub hydrogen_a: Option<usize>,
    /// Terminal surface hydrogen bonded to `carbon_b`, if passivated.
    pub hydrogen_b: Option<usize>,
}

/// Resolves and validates the chemical prerequisites of `op` on `assembly`.
pub fn resolve_mechanosynthetic_target(
    assembly: &Assembly,
    op: MechanosyntheticOp,
) -> Result<ResolvedSiteTarget, MechanosynthCoreError> {
    let positions = assembly.posed_positions();
    match op {
        MechanosyntheticOp::RechargeTooltip { .. } => {
            Err(MechanosynthCoreError::InvalidSiteChemistry(
                "Tooltip recharge does not target a workpiece surface atom.".to_string(),
            ))
        }
        MechanosyntheticOp::AbstractHydrogen { target_atom } => {
            let atom = assembly
                .atoms
                .get(target_atom)
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(target_atom))?;
            let (h_idx, c_idx) = if atom.element == Element::H {
                let host = atom.bonds.first().map(|b| b.target()).ok_or_else(|| {
                    MechanosynthCoreError::InvalidSiteChemistry(format!(
                        "Hydrogen atom #{target_atom} has no covalent host bond."
                    ))
                })?;
                (target_atom, host)
            } else {
                let h_nb = atom
                    .bonds
                    .iter()
                    .map(|b| b.target())
                    .find(|&nb| assembly.atoms.get(nb).is_some_and(|a| a.element == Element::H))
                    .ok_or_else(|| {
                        MechanosynthCoreError::InvalidSiteChemistry(format!(
                            "Selected {} atom #{target_atom} has no bonded surface hydrogen to abstract.",
                            atom.element.display_name()
                        ))
                    })?;
                (h_nb, target_atom)
            };
            let p_h = positions
                .get(h_idx)
                .copied()
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(h_idx))?;
            let p_c = positions
                .get(c_idx)
                .copied()
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(c_idx))?;
            let part_id = assembly
                .atoms
                .get(c_idx)
                .map_or(atom.part_id, |a| a.part_id);
            let outward = (p_h - p_c).normalize_or(DVec3::Z);
            let tangent = orthogonal_tangent(outward);
            Ok(ResolvedSiteTarget {
                canonical_op: MechanosyntheticOp::AbstractHydrogen { target_atom: h_idx },
                workpiece_part_id: part_id,
                site_center: p_h,
                outward_normal: outward,
                site_tangent: tangent,
                target_h_atom: Some(h_idx),
                host_carbons: vec![c_idx],
            })
        }
        MechanosyntheticOp::DepositDimer { site_a, site_b } => {
            if site_a == site_b {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(
                    "C2 dimer deposition requires two distinct surface radical carbons."
                        .to_string(),
                ));
            }
            let a = assembly
                .atoms
                .get(site_a)
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(site_a))?;
            let b = assembly
                .atoms
                .get(site_b)
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(site_b))?;
            if a.element != Element::C || b.element != Element::C {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(
                    "C2 dimer deposition requires two carbon surface radical sites.".to_string(),
                ));
            }
            if a.part_id != b.part_id {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(
                    "Both C2 dimer target sites must belong to the same workpiece part."
                        .to_string(),
                ));
            }
            if has_bonded_hydrogen(assembly, site_a) || has_bonded_hydrogen(assembly, site_b) {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(
                    "Target dimer carbons are still hydrogen-passivated. Run Hydrogen Abstraction on both sites first."
                        .to_string(),
                ));
            }
            let pa = positions
                .get(site_a)
                .copied()
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(site_a))?;
            let pb = positions
                .get(site_b)
                .copied()
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(site_b))?;
            let sep = pa.distance(pb);
            if !(1.20..=3.20).contains(&sep) {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(format!(
                    "Target carbons #{site_a} and #{site_b} are {sep:.2} Å apart (expected 1.20–3.20 Å dimer spacing)."
                )));
            }
            let n_a = open_site_normal(assembly, &positions, site_a);
            let n_b = open_site_normal(assembly, &positions, site_b);
            let outward = (n_a + n_b).normalize_or(DVec3::Z);
            let raw_t = pb - pa;
            let tangent =
                (raw_t - outward * raw_t.dot(outward)).normalize_or(orthogonal_tangent(outward));
            Ok(ResolvedSiteTarget {
                canonical_op: MechanosyntheticOp::DepositDimer { site_a, site_b },
                workpiece_part_id: a.part_id,
                site_center: (pa + pb) * 0.5,
                outward_normal: outward,
                site_tangent: tangent,
                target_h_atom: None,
                host_carbons: vec![site_a, site_b],
            })
        }
        MechanosyntheticOp::DonateHydrogen { target_atom } => {
            let atom = assembly
                .atoms
                .get(target_atom)
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(target_atom))?;
            if matches!(atom.element, Element::H | Element::F | Element::Cl) {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(format!(
                    "Select an under-coordinated surface radical carbon rather than terminal {} atom #{target_atom}.",
                    atom.element.display_name()
                )));
            }
            let is_open = atom.bond_count() < atom.target_valence()
                || atom.flags.contains(AtomFlags::ACTIVE_SITE);
            if !is_open {
                return Err(MechanosynthCoreError::InvalidSiteChemistry(format!(
                    "{} atom #{target_atom} is already fully saturated ({} bonds).",
                    atom.element.display_name(),
                    atom.bond_count()
                )));
            }
            let p_c = positions
                .get(target_atom)
                .copied()
                .ok_or(MechanosynthCoreError::InvalidAtomIndex(target_atom))?;
            let outward = open_site_normal(assembly, &positions, target_atom);
            let tangent = orthogonal_tangent(outward);
            Ok(ResolvedSiteTarget {
                canonical_op: MechanosyntheticOp::DonateHydrogen { target_atom },
                workpiece_part_id: atom.part_id,
                site_center: p_c,
                outward_normal: outward,
                site_tangent: tangent,
                target_h_atom: None,
                host_carbons: vec![target_atom],
            })
        }
    }
}

/// Finds a partner surface radical carbon paired with `site_a` for `DepositDimer`.
///
/// Prefers an adjacent dimer-row bare radical carbon (`2.20–2.90 Å`, non-bonded — the low-barrier
/// epitaxial diamond `(100) 2×1` bridge geometry), falling back to a directly bonded dimer carbon.
#[must_use]
pub fn resolve_dimer_partner(assembly: &Assembly, site_a: usize) -> Option<usize> {
    let a = assembly.atoms.get(site_a)?;
    if a.element != Element::C {
        return None;
    }
    let positions = assembly.posed_positions();
    let pa = *positions.get(site_a)?;

    // Prefer nearest non-bonded bare surface radical carbon in the epitaxial bridge range (2.20–2.90 Å).
    let mut best_epi: Option<(f64, usize)> = None;
    for (idx, other) in assembly.atoms.iter().enumerate() {
        if idx == site_a || other.element != Element::C || other.part_id != a.part_id {
            continue;
        }
        if a.is_bonded_to(idx) || has_bonded_hydrogen(assembly, idx) {
            continue;
        }
        if !(other.flags.contains(AtomFlags::ACTIVE_SITE) || other.bond_count() < 4) {
            continue;
        }
        if let Some(&pb) = positions.get(idx) {
            let d = pa.distance(pb);
            if (2.20..=2.90).contains(&d) && best_epi.is_none_or(|(bd, _)| d < bd) {
                best_epi = Some((d, idx));
            }
        }
    }
    if let Some((_, idx)) = best_epi {
        return Some(idx);
    }

    // Fallback: directly bonded bare radical carbon (single-dimer insertion).
    for b in &a.bonds {
        let nb = b.target();
        if let Some(other) = assembly.atoms.get(nb)
            && other.element == Element::C
            && other.part_id == a.part_id
            && !has_bonded_hydrogen(assembly, nb)
            && (other.flags.contains(AtomFlags::ACTIVE_SITE)
                || other.flags.contains(AtomFlags::RECONSTRUCTED)
                || other.bond_count() < 4)
        {
            return Some(nb);
        }
    }

    // Final fallback: any bare surface radical within 1.20–2.85 Å.
    let mut best: Option<(f64, usize)> = None;
    for (idx, other) in assembly.atoms.iter().enumerate() {
        if idx == site_a || other.element != Element::C || other.part_id != a.part_id {
            continue;
        }
        if has_bonded_hydrogen(assembly, idx) {
            continue;
        }
        if !(other.flags.contains(AtomFlags::ACTIVE_SITE) || other.bond_count() < 4) {
            continue;
        }
        if let Some(&pb) = positions.get(idx) {
            let d = pa.distance(pb);
            if (1.20..=2.85).contains(&d) && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, idx));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

/// Discovers top-surface reconstructed `(100) 2×1` dimer pairs on `assembly`, sorted closest to
/// the lateral center `(cx, cy)` first so central seed dimers are easy to select in CLI and UI.
#[must_use]
pub fn find_diamond_100_dimer_sites(assembly: &Assembly) -> Vec<SurfaceDimerPair> {
    let positions = assembly.posed_positions();
    let Some(bounds) = assembly.posed_bounds() else {
        return Vec::new();
    };
    let center_xy = DVec3::new(bounds.center().x, bounds.center().y, 0.0);
    let max_c_z = assembly
        .atoms
        .iter()
        .zip(positions.iter())
        .filter(|(a, _)| a.element == Element::C)
        .map(|(_, p)| p.z)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut pairs: Vec<(f64, SurfaceDimerPair)> = Vec::new();
    for (i, atom) in assembly.atoms.iter().enumerate() {
        if atom.element != Element::C {
            continue;
        }
        let Some(&pi) = positions.get(i) else {
            continue;
        };
        if pi.z < max_c_z - 0.95 {
            continue;
        }
        for b in &atom.bonds {
            let j = b.target();
            if j <= i {
                continue;
            }
            let Some(other) = assembly.atoms.get(j) else {
                continue;
            };
            if other.element != Element::C || other.part_id != atom.part_id {
                continue;
            }
            let Some(&pj) = positions.get(j) else {
                continue;
            };
            if pj.z < max_c_z - 0.95 {
                continue;
            }
            let is_dimer = b.order() == BondOrder::Reconstructed
                || (atom.flags.contains(AtomFlags::RECONSTRUCTED)
                    && other.flags.contains(AtomFlags::RECONSTRUCTED))
                || (pi.z - pj.z).abs() < 0.35;
            if !is_dimer {
                continue;
            }
            let h_a = bonded_hydrogen(assembly, i);
            let h_b = bonded_hydrogen(assembly, j);
            let mid = (pi + pj) * 0.5;
            let r_xy = (DVec3::new(mid.x, mid.y, 0.0) - center_xy).length();
            pairs.push((
                r_xy,
                SurfaceDimerPair {
                    carbon_a: i,
                    carbon_b: j,
                    hydrogen_a: h_a,
                    hydrogen_b: h_b,
                },
            ));
        }
    }

    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.carbon_a.cmp(&b.1.carbon_a))
            .then(a.1.carbon_b.cmp(&b.1.carbon_b))
    });
    pairs.into_iter().map(|(_, p)| p).collect()
}

/// Discovers top-surface epitaxial growth pairs on a reconstructed diamond `(100) 2×1` crystal:
/// pairs of non-bonded dimer-row carbons separated by `2.25–2.85 Å` at matching surface height
/// (`|Δz| < 0.35 Å`), sorted closest to the lateral center first.
///
/// Abstracting one `H` from each carbon in an epitaxial pair exposes two independent `sp3`
/// surface radicals across the `(100)` dimer row, enabling barrierless `C₂` dimer deposition.
#[must_use]
pub fn find_diamond_100_epitaxial_pairs(assembly: &Assembly) -> Vec<SurfaceDimerPair> {
    let positions = assembly.posed_positions();
    let Some(bounds) = assembly.posed_bounds() else {
        return Vec::new();
    };
    let center_xy = DVec3::new(bounds.center().x, bounds.center().y, 0.0);
    let max_c_z = assembly
        .atoms
        .iter()
        .zip(positions.iter())
        .filter(|(a, _)| a.element == Element::C)
        .map(|(_, p)| p.z)
        .fold(f64::NEG_INFINITY, f64::max);

    let top_dimer_carbons: Vec<(usize, DVec3)> = assembly
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.element != Element::C || !a.flags.contains(AtomFlags::RECONSTRUCTED) {
                return None;
            }
            let &p = positions.get(i)?;
            if p.z >= max_c_z - 0.85 {
                Some((i, p))
            } else {
                None
            }
        })
        .collect();

    let mut pairs: Vec<(f64, SurfaceDimerPair)> = Vec::new();
    for (u_pos, &(i, pi)) in top_dimer_carbons.iter().enumerate() {
        let Some(ai) = assembly.atoms.get(i) else {
            continue;
        };
        for &(j, pj) in top_dimer_carbons.iter().skip(u_pos + 1) {
            let Some(aj) = assembly.atoms.get(j) else {
                continue;
            };
            if ai.part_id != aj.part_id || ai.is_bonded_to(j) {
                continue;
            }
            if (pi.z - pj.z).abs() > 0.35 {
                continue;
            }
            let d = pi.distance(pj);
            if !(2.25..=2.85).contains(&d) {
                continue;
            }
            let mid = (pi + pj) * 0.5;
            let r_xy = (DVec3::new(mid.x, mid.y, 0.0) - center_xy).length();
            pairs.push((
                r_xy,
                SurfaceDimerPair {
                    carbon_a: i,
                    carbon_b: j,
                    hydrogen_a: bonded_hydrogen(assembly, i),
                    hydrogen_b: bonded_hydrogen(assembly, j),
                },
            ));
        }
    }

    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.carbon_a.cmp(&b.1.carbon_a))
            .then(a.1.carbon_b.cmp(&b.1.carbon_b))
    });
    pairs.into_iter().map(|(_, p)| p).collect()
}

/// Classifies the physical outcome of a reactive sub-box stroke by partitioning the post-retraction
/// covalent bond graph into workpiece and tooltip connected components via BFS.
#[must_use]
pub fn classify_mechanosynthetic_outcome(
    op: MechanosyntheticOp,
    map: &MechanosyntheticSubboxMap,
    roles: &[SubboxRole],
    elements: &[Element],
    initial_bonds: &[DynamicBond],
    final_bonds: &[DynamicBond],
) -> MechanosyntheticOutcome {
    let n = map.origins.len().min(roles.len()).min(elements.len());
    let adj = build_adjacency(n, final_bonds);

    // Seed workpiece BFS from BoundaryFixed anchors (fallback: non-target workpiece atoms).
    let mut wp_seeds: Vec<usize> = (0..n)
        .filter(|&i| {
            matches!(map.origins.get(i), Some(SubboxAtomOrigin::Workpiece(_)))
                && roles.get(i) == Some(&SubboxRole::BoundaryFixed)
        })
        .collect();
    if wp_seeds.is_empty() {
        wp_seeds = (0..n)
            .filter(|&i| {
                matches!(map.origins.get(i), Some(SubboxAtomOrigin::Workpiece(_)))
                    && !map.target_subbox_indices.contains(&i)
            })
            .collect();
    }
    let on_workpiece = bfs_reachable(n, &adj, &wp_seeds);

    // Seed tooltip BFS from SpringCoupled shank anchors.
    let mut tip_seeds: Vec<usize> = (0..n)
        .filter(|&i| {
            matches!(map.origins.get(i), Some(SubboxAtomOrigin::TooltipShank))
                && roles.get(i) == Some(&SubboxRole::SpringCoupled)
        })
        .collect();
    if tip_seeds.is_empty() {
        tip_seeds = (0..n)
            .filter(|&i| matches!(map.origins.get(i), Some(SubboxAtomOrigin::TooltipShank)))
            .collect();
    }
    let on_tooltip = bfs_reachable(n, &adj, &tip_seeds);

    // Check cold-welding (workpiece and tooltip still covalently bridged after retraction).
    let cold_welded = (0..n).any(|i| {
        on_workpiece.get(i).copied().unwrap_or(false) && on_tooltip.get(i).copied().unwrap_or(false)
    });

    // Check tip integrity: structural TooltipShank heavy atoms must remain exclusively on the tooltip.
    let mut damaged_shank_atoms = 0usize;
    let mut ripped_workpiece_heavy = 0usize;
    for i in 0..n {
        let in_wp = on_workpiece.get(i).copied().unwrap_or(false);
        let in_tip = on_tooltip.get(i).copied().unwrap_or(false);
        let elem = elements.get(i).copied().unwrap_or(Element::C);
        match map.origins.get(i) {
            Some(SubboxAtomOrigin::TooltipShank)
                if !cold_welded && (in_wp || (!in_tip && elem != Element::H)) =>
            {
                damaged_shank_atoms += 1;
            }
            Some(SubboxAtomOrigin::Workpiece(_))
                if !cold_welded && elem != Element::H && (in_tip || !in_wp) =>
            {
                ripped_workpiece_heavy += 1;
            }
            _ => {}
        }
    }

    if damaged_shank_atoms > 0 || ripped_workpiece_heavy > 0 {
        return MechanosyntheticOutcome {
            verdict: MechanosyntheticVerdict::TipDamaged,
            explanation: format!(
                "Tooltip structural damage detected ({damaged_shank_atoms} shank atom(s) fractured, {ripped_workpiece_heavy} workpiece heavy atom(s) displaced)."
            ),
            removed_parent_atoms: Vec::new(),
            added_payload_subbox_indices: Vec::new(),
            updated_workpiece_subbox_indices: Vec::new(),
            unintended_events: damaged_shank_atoms + ripped_workpiece_heavy,
            cold_welded,
        };
    }

    if cold_welded {
        return MechanosyntheticOutcome {
            verdict: MechanosyntheticVerdict::SideReaction,
            explanation: "Tooltip remained covalently welded to the workpiece after retraction."
                .to_string(),
            removed_parent_atoms: Vec::new(),
            added_payload_subbox_indices: Vec::new(),
            updated_workpiece_subbox_indices: Vec::new(),
            unintended_events: 1,
            cold_welded: true,
        };
    }

    // Identify unintended workpiece atoms removed or non-target transfers.
    let mut removed_parent_atoms: Vec<usize> = Vec::new();
    let mut added_payload_subbox_indices: Vec<usize> = Vec::new();
    let mut updated_workpiece_subbox_indices: Vec<usize> = Vec::new();
    let mut unintended_events = 0usize;

    match op {
        MechanosyntheticOp::AbstractHydrogen { .. } => {
            let target_h_sub = map.target_subbox_indices.first().copied();
            let host_c_sub = map.target_subbox_indices.get(1).copied();

            let mut target_h_abstracted = false;
            let mut wrong_h_removed = 0usize;

            for i in 0..n {
                let Some(SubboxAtomOrigin::Workpiece(parent_idx)) = map.origins.get(i).copied()
                else {
                    continue;
                };
                let in_wp = on_workpiece.get(i).copied().unwrap_or(false);
                let in_tip = on_tooltip.get(i).copied().unwrap_or(false);
                if Some(i) == target_h_sub {
                    if in_tip && !in_wp {
                        target_h_abstracted = true;
                        removed_parent_atoms.push(parent_idx);
                    } else if !in_wp {
                        // Escaped free H radical without binding tip: side reaction.
                        wrong_h_removed += 1;
                    }
                } else if !in_wp {
                    wrong_h_removed += 1;
                } else if roles.get(i) == Some(&SubboxRole::Active) {
                    updated_workpiece_subbox_indices.push(i);
                }
            }

            // Confirm host carbon is no longer bonded to target H.
            let host_still_bonded_to_h = match (target_h_sub, host_c_sub) {
                (Some(h), Some(c)) => adj.get(c).is_some_and(|nbs| nbs.contains(&h)),
                _ => false,
            };

            unintended_events += wrong_h_removed;
            if target_h_abstracted && !host_still_bonded_to_h && wrong_h_removed == 0 {
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::TransferSucceeded,
                    explanation: "Target surface hydrogen cleanly abstracted onto the radical tip; host radical site exposed."
                        .to_string(),
                    removed_parent_atoms,
                    added_payload_subbox_indices,
                    updated_workpiece_subbox_indices,
                    unintended_events: 0,
                    cold_welded: false,
                }
            } else if !target_h_abstracted && wrong_h_removed == 0 {
                let any_wp_diff = workpiece_bond_change_count(map, initial_bonds, final_bonds);
                if any_wp_diff == 0 {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::TransferFailed,
                        explanation: "Hydrogen abstraction did not occur; target hydrogen remained bonded to the workpiece."
                            .to_string(),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: 0,
                        cold_welded: false,
                    }
                } else {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::SideReaction,
                        explanation: format!(
                            "Target hydrogen was not abstracted, and {any_wp_diff} unintended surface bond change(s) occurred."
                        ),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: any_wp_diff,
                        cold_welded: false,
                    }
                }
            } else {
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::SideReaction,
                    explanation: format!(
                        "Off-target abstraction or side reaction ({wrong_h_removed} unintended workpiece atom(s) perturbed)."
                    ),
                    removed_parent_atoms: Vec::new(),
                    added_payload_subbox_indices: Vec::new(),
                    updated_workpiece_subbox_indices: Vec::new(),
                    unintended_events: unintended_events.max(1),
                    cold_welded: false,
                }
            }
        }
        MechanosyntheticOp::DepositDimer { .. } => {
            let mut payload_on_wp = 0usize;
            let mut payload_on_tip = 0usize;
            for &p_idx in &map.payload_subbox_indices {
                let in_wp = on_workpiece.get(p_idx).copied().unwrap_or(false);
                let in_tip = on_tooltip.get(p_idx).copied().unwrap_or(false);
                if in_wp && !in_tip {
                    payload_on_wp += 1;
                    added_payload_subbox_indices.push(p_idx);
                } else if in_tip && !in_wp {
                    payload_on_tip += 1;
                } else {
                    unintended_events += 1;
                }
            }

            let mut lost_wp_atoms = 0usize;
            for i in 0..n {
                if matches!(map.origins.get(i), Some(SubboxAtomOrigin::Workpiece(_))) {
                    if !on_workpiece.get(i).copied().unwrap_or(false) {
                        lost_wp_atoms += 1;
                    } else if roles.get(i) == Some(&SubboxRole::Active) {
                        updated_workpiece_subbox_indices.push(i);
                    }
                }
            }
            unintended_events += lost_wp_atoms;

            let expected_payload = map.payload_subbox_indices.len();
            // Verify the deposited dimer binds cleanly to at least the targeted surface site(s)
            // and the two dimer carbons stay bonded to one another.
            let dimer_intact = if let (Some(&c1), Some(&c2)) = (
                map.payload_subbox_indices.first(),
                map.payload_subbox_indices.get(1),
            ) {
                adj.get(c1).is_some_and(|nbs| nbs.contains(&c2))
            } else {
                expected_payload > 0
            };

            let target_bonds_formed = map
                .target_subbox_indices
                .iter()
                .filter(|&&t_idx| {
                    adj.get(t_idx).is_some_and(|nbs| {
                        nbs.iter().any(|nb| map.payload_subbox_indices.contains(nb))
                    })
                })
                .count();
            let required_target_bonds = map.target_subbox_indices.len().min(2);

            if expected_payload > 0
                && payload_on_wp == expected_payload
                && dimer_intact
                && target_bonds_formed >= required_target_bonds
                && unintended_events == 0
            {
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::TransferSucceeded,
                    explanation: format!(
                        "C2 dimer deposited cleanly onto {} target radical site(s); tooltip retracted intact.",
                        target_bonds_formed
                    ),
                    removed_parent_atoms: Vec::new(),
                    added_payload_subbox_indices,
                    updated_workpiece_subbox_indices,
                    unintended_events: 0,
                    cold_welded: false,
                }
            } else if payload_on_tip == expected_payload && unintended_events == 0 {
                let any_wp_diff = workpiece_bond_change_count(map, initial_bonds, final_bonds);
                if any_wp_diff == 0 {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::TransferFailed,
                        explanation: "C2 dimer remained on the tooltip after retraction; no bond formed to the target dimer site."
                            .to_string(),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: 0,
                        cold_welded: false,
                    }
                } else {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::SideReaction,
                        explanation: format!(
                            "Dimer failed to transfer and caused {any_wp_diff} unintended surface bond change(s)."
                        ),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: any_wp_diff,
                        cold_welded: false,
                    }
                }
            } else {
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::SideReaction,
                    explanation: format!(
                        "Dimer deposition side reaction ({payload_on_wp}/{expected_payload} payload atoms on workpiece, {target_bonds_formed}/{required_target_bonds} target bonds formed, {lost_wp_atoms} surface atom(s) displaced)."
                    ),
                    removed_parent_atoms: Vec::new(),
                    added_payload_subbox_indices: Vec::new(),
                    updated_workpiece_subbox_indices: Vec::new(),
                    unintended_events: unintended_events.max(1),
                    cold_welded: false,
                }
            }
        }
        MechanosyntheticOp::DonateHydrogen { .. } => {
            let donor_h_sub = map.payload_subbox_indices.first().copied();
            let target_c_sub = map.target_subbox_indices.first().copied();

            let mut lost_wp_atoms = 0usize;
            for i in 0..n {
                if matches!(map.origins.get(i), Some(SubboxAtomOrigin::Workpiece(_))) {
                    if !on_workpiece.get(i).copied().unwrap_or(false) {
                        lost_wp_atoms += 1;
                    } else if roles.get(i) == Some(&SubboxRole::Active) {
                        updated_workpiece_subbox_indices.push(i);
                    }
                }
            }
            unintended_events += lost_wp_atoms;

            let (h_on_wp, h_on_tip, bonded_to_target) = match (donor_h_sub, target_c_sub) {
                (Some(h), Some(c)) => {
                    let wp = on_workpiece.get(h).copied().unwrap_or(false);
                    let tip = on_tooltip.get(h).copied().unwrap_or(false);
                    let bonded = adj.get(c).is_some_and(|nbs| nbs.contains(&h));
                    (wp && !tip, tip && !wp, bonded)
                }
                _ => (false, false, false),
            };

            if h_on_wp && bonded_to_target && unintended_events == 0 {
                if let Some(h) = donor_h_sub {
                    added_payload_subbox_indices.push(h);
                }
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::TransferSucceeded,
                    explanation: "Hydrogen cleanly donated onto the target radical carbon; tooltip retracted intact."
                        .to_string(),
                    removed_parent_atoms: Vec::new(),
                    added_payload_subbox_indices,
                    updated_workpiece_subbox_indices,
                    unintended_events: 0,
                    cold_welded: false,
                }
            } else if h_on_tip && unintended_events == 0 {
                let any_wp_diff = workpiece_bond_change_count(map, initial_bonds, final_bonds);
                if any_wp_diff == 0 {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::TransferFailed,
                        explanation: "Hydrogen donation did not occur; donor hydrogen remained on the tooltip."
                            .to_string(),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: 0,
                        cold_welded: false,
                    }
                } else {
                    MechanosyntheticOutcome {
                        verdict: MechanosyntheticVerdict::SideReaction,
                        explanation: format!(
                            "Hydrogen donation failed and perturbed {any_wp_diff} workpiece bond(s)."
                        ),
                        removed_parent_atoms: Vec::new(),
                        added_payload_subbox_indices: Vec::new(),
                        updated_workpiece_subbox_indices: Vec::new(),
                        unintended_events: any_wp_diff,
                        cold_welded: false,
                    }
                }
            } else {
                MechanosyntheticOutcome {
                    verdict: MechanosyntheticVerdict::SideReaction,
                    explanation: "Hydrogen donation side reaction (donor H attached off-target or perturbed neighboring bonds)."
                        .to_string(),
                    removed_parent_atoms: Vec::new(),
                    added_payload_subbox_indices: Vec::new(),
                    updated_workpiece_subbox_indices: Vec::new(),
                    unintended_events: unintended_events.max(1),
                    cold_welded: false,
                }
            }
        }
        MechanosyntheticOp::RechargeTooltip { .. } => MechanosyntheticOutcome {
            verdict: MechanosyntheticVerdict::TransferSucceeded,
            explanation: "Tooltip recharged at feedstock station.".to_string(),
            removed_parent_atoms: Vec::new(),
            added_payload_subbox_indices: Vec::new(),
            updated_workpiece_subbox_indices: Vec::new(),
            unintended_events: 0,
            cold_welded: false,
        },
    }
}

/// Splices a verified reactive sub-box outcome transactionally back into `parent`, preserving
/// all outside atoms/bonds, updating local covalent topology, and running post-commit Atomic DRC.
pub fn splice_mechanosynthetic_result(
    parent: &mut Assembly,
    subbox: &CarvedSubbox,
    map: &MechanosyntheticSubboxMap,
    final_positions: &[DVec3],
    outcome: &MechanosyntheticOutcome,
    op: MechanosyntheticOp,
) -> Result<MechanosyntheticCommitReport, MechanosynthCoreError> {
    let n_sub = subbox.assembly.atoms.len();
    if map.origins.len() != n_sub || final_positions.len() != n_sub {
        return Err(MechanosynthCoreError::SubboxMapMismatch {
            expected: n_sub,
            actual: map.origins.len().min(final_positions.len()),
        });
    }
    if !outcome.verdict.is_success() {
        return Err(MechanosynthCoreError::RefusedCommit(
            outcome.verdict.display_name(),
            outcome.explanation.clone(),
        ));
    }

    // Bake current kinematic mate transforms into base atom coordinates before splicing so
    // sub-box world coordinates match `parent.atoms` identically.
    let posed = parent.posed_positions();
    for (atom, &p) in parent.atoms.iter_mut().zip(posed.iter()) {
        atom.pos = [p.x, p.y, p.z];
    }
    for mate in &mut parent.mates {
        mate.set_scalar(0.0);
    }

    // Step 1: Update coordinates of surviving active interior workpiece atoms.
    let mut sub_to_parent: FxHashMap<usize, usize> = FxHashMap::default();
    let mut updated_count = 0usize;
    for (sub_idx, origin) in map.origins.iter().enumerate() {
        if let SubboxAtomOrigin::Workpiece(parent_idx) = *origin {
            if outcome.removed_parent_atoms.contains(&parent_idx) {
                continue;
            }
            sub_to_parent.insert(sub_idx, parent_idx);
            if outcome.updated_workpiece_subbox_indices.contains(&sub_idx)
                && let (Some(atom), Some(&new_pos)) = (
                    parent.atoms.get_mut(parent_idx),
                    final_positions.get(sub_idx),
                )
            {
                atom.pos = [new_pos.x, new_pos.y, new_pos.z];
                updated_count += 1;
            }
        }
    }

    // Step 2: Append newly deposited tooltip payload atoms to the target workpiece part.
    let mut next_uid = parent
        .atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let mut added_parent_indices: Vec<usize> = Vec::new();
    for &sub_idx in &outcome.added_payload_subbox_indices {
        let Some(sub_atom) = subbox.assembly.atoms.get(sub_idx) else {
            continue;
        };
        let Some(&pos) = final_positions.get(sub_idx) else {
            continue;
        };
        let parent_idx = parent.atoms.len();
        let hyb = match sub_atom.element {
            Element::H | Element::F | Element::Cl => Hybridization::Terminal,
            _ => Hybridization::Sp3,
        };
        let mut new_atom = Atom::new(
            [pos.x, pos.y, pos.z],
            sub_atom.element,
            hyb,
            map.workpiece_part_id,
            next_uid,
        );
        next_uid = next_uid.saturating_add(1);
        new_atom.flags = match sub_atom.element {
            Element::H | Element::F | Element::Cl => AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
            _ => AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE),
        };
        parent.atoms.push(new_atom);
        sub_to_parent.insert(sub_idx, parent_idx);
        added_parent_indices.push(parent_idx);
    }
    parent.next_stable_id = next_uid;

    // Step 3: Re-infer local covalent bonds among surviving sub-box workpiece + added payload atoms
    // using the final reactive geometry, leaving all bonds involving outside parent atoms untouched.
    let sub_elements: Vec<Element> = subbox.assembly.atoms.iter().map(|a| a.element).collect();
    let final_sub_bonds =
        infer_dynamic_bonds(&sub_elements, final_positions, DEFAULT_DYNAMIC_BOND_SCALE);

    // Clear ONLY intra-region bonds between two atoms that are both in `sub_to_parent` AND where
    // at least one endpoint is Active or newly added payload (keeps BoundaryFixed bulk lattice exact).
    let is_editable_parent = |p_idx: usize| -> bool {
        if added_parent_indices.contains(&p_idx) {
            return true;
        }
        for (&s_idx, &mapped_p) in &sub_to_parent {
            if mapped_p == p_idx {
                return subbox.roles.get(s_idx) == Some(&SubboxRole::Active);
            }
        }
        false
    };
    let in_sub_parent_set: Vec<usize> = sub_to_parent.values().copied().collect();
    for &p_idx in &in_sub_parent_set {
        let p_editable = is_editable_parent(p_idx);
        if let Some(atom) = parent.atoms.get_mut(p_idx) {
            atom.bonds.retain(|b| {
                let nb = b.target();
                let nb_in_sub = in_sub_parent_set.contains(&nb);
                if !nb_in_sub {
                    return true;
                }
                !(p_editable || is_editable_parent(nb))
            });
        }
    }

    // Re-insert inferred covalent bonds among surviving workpiece + deposited payload atoms.
    for bond in &final_sub_bonds {
        let (Some(&pa), Some(&pb)) = (sub_to_parent.get(&bond.a), sub_to_parent.get(&bond.b))
        else {
            continue;
        };
        if pa == pb {
            continue;
        }
        if !(is_editable_parent(pa) || is_editable_parent(pb)) {
            continue;
        }
        let order = if added_parent_indices.contains(&pa) && added_parent_indices.contains(&pb) {
            let d = match (parent.atoms.get(pa), parent.atoms.get(pb)) {
                (Some(aa), Some(ab)) => aa.position().distance(ab.position()),
                _ => 1.54,
            };
            if d < 1.42 {
                BondOrder::Double
            } else {
                BondOrder::Reconstructed
            }
        } else {
            BondOrder::Single
        };
        if let Some(a_i) = parent.atoms.get_mut(pa) {
            let _ = a_i.add_bond(pb, order);
        }
        if let Some(a_j) = parent.atoms.get_mut(pb) {
            let _ = a_j.add_bond(pa, order);
        }
    }

    // Refresh hybridization before evaluating saturation so sp2 double-bonded epitaxial dimers
    // (`a—CH=CH—b`, 3 neighbors) satisfy `target_valence() == 3` cleanly.
    for atom in &mut parent.atoms {
        if atom.part_id == map.workpiece_part_id && atom.element == Element::C {
            let has_double = atom
                .bonds
                .iter()
                .any(|b| matches!(b.order(), BondOrder::Double | BondOrder::Aromatic));
            let has_triple = atom.bonds.iter().any(|b| b.order() == BondOrder::Triple);
            atom.hybridization = if has_triple {
                Hybridization::Sp
            } else if has_double {
                Hybridization::Sp2
            } else {
                Hybridization::Sp3
            };
        }
    }

    // Step 4: Update radical / reconstructed flags on targeted host carbons and deposited atoms.
    match op {
        MechanosyntheticOp::AbstractHydrogen { .. } => {
            for &host_p in &map.target_parent_hosts {
                if let Some(a) = parent.atoms.get_mut(host_p) {
                    a.flags = a
                        .flags
                        .with(AtomFlags::ACTIVE_SITE)
                        .with(AtomFlags::SURFACE);
                }
            }
        }
        MechanosyntheticOp::DepositDimer { .. } => {
            for &host_p in &map.target_parent_hosts {
                if let Some(a) = parent.atoms.get_mut(host_p) {
                    a.flags = a.flags.without(AtomFlags::ACTIVE_SITE);
                }
            }
            for &p_idx in &added_parent_indices {
                if let Some(a) = parent.atoms.get_mut(p_idx) {
                    a.flags = a
                        .flags
                        .with(AtomFlags::SURFACE)
                        .with(AtomFlags::RECONSTRUCTED)
                        .with(AtomFlags::ACTIVE_SITE);
                }
            }
        }
        MechanosyntheticOp::DonateHydrogen { .. } => {
            for &host_p in &map.target_parent_hosts {
                if let Some(a) = parent.atoms.get_mut(host_p)
                    && a.bond_count() >= a.target_valence()
                {
                    a.flags = a.flags.without(AtomFlags::ACTIVE_SITE);
                }
            }
        }
        MechanosyntheticOp::RechargeTooltip { .. } => {}
    }

    // Step 5: Remove abstracted workpiece atoms with exact inline-bond index remapping.
    let removed_count = if !outcome.removed_parent_atoms.is_empty() {
        let del = crate::edit::apply_atomic_edit(
            parent,
            &crate::edit::AtomicEditOp::DeleteAtoms {
                atom_indices: outcome.removed_parent_atoms.clone(),
            },
        );
        del.affected_atoms
    } else {
        0
    };

    let post_commit_drc = run_drc(parent, &DrcConfig::default());
    let added_count = added_parent_indices.len();
    let description = format!(
        "Committed {}: +{added_count} added, -{removed_count} removed, {updated_count} relaxed ({} DRC error(s))",
        op.display_name(),
        post_commit_drc.error_count
    );

    Ok(MechanosyntheticCommitReport {
        description,
        atoms_added: added_count,
        atoms_removed: removed_count,
        atoms_updated: updated_count,
        post_commit_drc,
    })
}

fn has_bonded_hydrogen(assembly: &Assembly, atom_idx: usize) -> bool {
    bonded_hydrogen(assembly, atom_idx).is_some()
}

fn bonded_hydrogen(assembly: &Assembly, atom_idx: usize) -> Option<usize> {
    let atom = assembly.atoms.get(atom_idx)?;
    atom.bonds.iter().map(|b| b.target()).find(|&nb| {
        assembly
            .atoms
            .get(nb)
            .is_some_and(|a| a.element == Element::H)
    })
}

fn open_site_normal(assembly: &Assembly, positions: &[DVec3], atom_idx: usize) -> DVec3 {
    let Some(atom) = assembly.atoms.get(atom_idx) else {
        return DVec3::Z;
    };
    let Some(&pi) = positions.get(atom_idx) else {
        return DVec3::Z;
    };
    let mut sum = DVec3::ZERO;
    for b in &atom.bonds {
        if let Some(&pj) = positions.get(b.target()) {
            sum += (pi - pj).normalize_or(DVec3::ZERO);
        }
    }
    if sum.length_squared() > 1e-6 {
        sum.normalize()
    } else {
        DVec3::Z
    }
}

fn orthogonal_tangent(normal: DVec3) -> DVec3 {
    let ref_axis = if normal.x.abs() < 0.85 {
        DVec3::X
    } else {
        DVec3::Y
    };
    normal.cross(ref_axis).normalize_or(DVec3::X)
}

fn build_adjacency(n: usize, bonds: &[DynamicBond]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    for b in bonds {
        if b.a < n && b.b < n {
            if let Some(la) = adj.get_mut(b.a) {
                la.push(b.b);
            }
            if let Some(lb) = adj.get_mut(b.b) {
                lb.push(b.a);
            }
        }
    }
    adj
}

fn bfs_reachable(n: usize, adj: &[Vec<usize>], seeds: &[usize]) -> Vec<bool> {
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    for &s in seeds {
        if let Some(slot) = visited.get_mut(s)
            && !*slot
        {
            *slot = true;
            queue.push_back(s);
        }
    }
    while let Some(u) = queue.pop_front() {
        if let Some(nbs) = adj.get(u) {
            for &v in nbs {
                if let Some(slot) = visited.get_mut(v)
                    && !*slot
                {
                    *slot = true;
                    queue.push_back(v);
                }
            }
        }
    }
    visited
}

fn workpiece_bond_change_count(
    map: &MechanosyntheticSubboxMap,
    initial_bonds: &[DynamicBond],
    final_bonds: &[DynamicBond],
) -> usize {
    let is_wp = |idx: usize| matches!(map.origins.get(idx), Some(SubboxAtomOrigin::Workpiece(_)));
    let init_wp: Vec<(usize, usize)> = initial_bonds
        .iter()
        .filter(|b| is_wp(b.a) && is_wp(b.b))
        .map(|b| (b.a, b.b))
        .collect();
    let final_wp: Vec<(usize, usize)> = final_bonds
        .iter()
        .filter(|b| is_wp(b.a) && is_wp(b.b))
        .map(|b| (b.a, b.b))
        .collect();
    let broken = init_wp
        .iter()
        .filter(|pair| !final_wp.contains(pair))
        .count();
    let formed = final_wp
        .iter()
        .filter(|pair| !init_wp.contains(pair))
        .count();
    broken + formed
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::assembly::PartMeta;

    fn sample_dimer_patch() -> Assembly {
        let mut asm = Assembly::new("Mini Diamond (100) Dimer");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Workpiece".to_string(),
            material_summary: "Diamond (100)".to_string(),
            visible: true,
            frozen: false,
        });
        // Two subsurface base anchors (0, 1), two dimer carbons (2, 3), two surface H (4, 5).
        let mut b0 = Atom::new([-1.26, 0.0, -1.0], Element::C, Hybridization::Sp3, 0, 1);
        b0.flags = AtomFlags::FROZEN;
        let mut b1 = Atom::new([1.26, 0.0, -1.0], Element::C, Hybridization::Sp3, 0, 2);
        b1.flags = AtomFlags::FROZEN;
        let mut c0 = Atom::new([-0.81, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 3);
        c0.flags = AtomFlags::SURFACE.with(AtomFlags::RECONSTRUCTED);
        let mut c1 = Atom::new([0.81, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 4);
        c1.flags = AtomFlags::SURFACE.with(AtomFlags::RECONSTRUCTED);
        let mut h0 = Atom::new(
            [-0.81, 0.0, 1.09],
            Element::H,
            Hybridization::Terminal,
            0,
            5,
        );
        h0.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        let mut h1 = Atom::new([0.81, 0.0, 1.09], Element::H, Hybridization::Terminal, 0, 6);
        h1.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);

        b0.add_bond(2, BondOrder::Single);
        c0.add_bond(0, BondOrder::Single);
        b1.add_bond(3, BondOrder::Single);
        c1.add_bond(1, BondOrder::Single);
        c0.add_bond(3, BondOrder::Reconstructed);
        c1.add_bond(2, BondOrder::Reconstructed);
        c0.add_bond(4, BondOrder::Single);
        h0.add_bond(2, BondOrder::Single);
        c1.add_bond(5, BondOrder::Single);
        h1.add_bond(3, BondOrder::Single);

        asm.atoms = vec![b0, b1, c0, c1, h0, h1];
        asm.next_stable_id = 7;
        asm
    }

    #[test]
    fn tooltip_rack_enforces_loaded_spent_recharge_cycle() {
        let mut rack = TooltipRack::new_loaded();
        assert!(rack.is_loaded(TooltipKind::HAbstraction));
        rack.mark_spent(TooltipKind::HAbstraction);
        assert!(!rack.is_loaded(TooltipKind::HAbstraction));
        assert_eq!(rack.strokes_committed, 1);
        assert!(rack.is_loaded(TooltipKind::Dcb6Ge));
        rack.recharge(TooltipKind::HAbstraction);
        assert!(rack.is_loaded(TooltipKind::HAbstraction));
        assert_eq!(rack.recharges_completed, 1);
    }

    #[test]
    fn classify_and_splice_h_abstraction_removes_target_h_and_marks_active_site() {
        let mut parent = sample_dimer_patch();
        let op = MechanosyntheticOp::AbstractHydrogen { target_atom: 4 };
        let resolved = resolve_mechanosynthetic_target(&parent, op).expect("resolve");
        assert_eq!(resolved.target_h_atom, Some(4));
        assert_eq!(resolved.host_carbons, vec![2]);

        // Build synthetic subbox = parent atoms (0..6) + 1 tip shank carbon (6).
        let mut sub_asm = parent.clone();
        let tip_c = Atom::new([-0.81, 0.0, 4.20], Element::C, Hybridization::Sp3, 1, 99);
        sub_asm.atoms.push(tip_c);
        let roles = vec![
            SubboxRole::BoundaryFixed,
            SubboxRole::BoundaryFixed,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::SpringCoupled,
        ];
        let origins = vec![
            SubboxAtomOrigin::Workpiece(0),
            SubboxAtomOrigin::Workpiece(1),
            SubboxAtomOrigin::Workpiece(2),
            SubboxAtomOrigin::Workpiece(3),
            SubboxAtomOrigin::Workpiece(4),
            SubboxAtomOrigin::Workpiece(5),
            SubboxAtomOrigin::TooltipShank,
        ];
        let map = MechanosyntheticSubboxMap {
            origins,
            workpiece_part_id: 0,
            target_subbox_indices: vec![4, 2],
            payload_subbox_indices: Vec::new(),
            target_parent_hosts: vec![2],
        };
        let subbox = CarvedSubbox {
            assembly: sub_asm,
            roles: roles.clone(),
            source_atom_indices: vec![Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), None],
            severed_bonds_capped: 0,
            active_count: 4,
            spring_coupled_count: 1,
            boundary_fixed_count: 2,
            cap_hydrogen_count: 0,
            center: DVec3::ZERO,
            tool_tip_reference: DVec3::new(-0.81, 0.0, 4.20),
        };
        let elems: Vec<Element> = subbox.assembly.atoms.iter().map(|a| a.element).collect();
        let init_pos = subbox.assembly.posed_positions();
        let mut final_pos = init_pos.clone();
        // Move H (4) onto retracted tip C (6) at z = 4.50 -> 5.60 Å.
        if let Some(p) = final_pos.get_mut(6) {
            *p = DVec3::new(-0.81, 0.0, 5.60);
        }
        if let Some(p) = final_pos.get_mut(4) {
            *p = DVec3::new(-0.81, 0.0, 4.51);
        }

        let b0 = infer_dynamic_bonds(&elems, &init_pos, DEFAULT_DYNAMIC_BOND_SCALE);
        let b1 = infer_dynamic_bonds(&elems, &final_pos, DEFAULT_DYNAMIC_BOND_SCALE);
        let outcome = classify_mechanosynthetic_outcome(op, &map, &roles, &elems, &b0, &b1);
        assert_eq!(outcome.verdict, MechanosyntheticVerdict::TransferSucceeded);
        assert_eq!(outcome.removed_parent_atoms, vec![4]);

        let commit =
            splice_mechanosynthetic_result(&mut parent, &subbox, &map, &final_pos, &outcome, op)
                .expect("splice");
        assert_eq!(commit.atoms_removed, 1);
        assert_eq!(parent.atoms.len(), 5);
        assert!(
            parent
                .atoms
                .get(2)
                .is_some_and(|c| c.flags.contains(AtomFlags::ACTIVE_SITE))
        );
    }

    #[test]
    fn classify_detects_tip_damage_when_shank_fractures_onto_workpiece() {
        let mut sub_asm = sample_dimer_patch();
        let shank_a = Atom::new([-0.81, 0.0, 2.50], Element::C, Hybridization::Sp3, 1, 90);
        let shank_b = Atom::new([-0.81, 0.0, 5.80], Element::C, Hybridization::Sp3, 1, 91);
        sub_asm.atoms.push(shank_a);
        sub_asm.atoms.push(shank_b);
        let roles = vec![
            SubboxRole::BoundaryFixed,
            SubboxRole::BoundaryFixed,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::Active,
            SubboxRole::SpringCoupled,
        ];
        let map = MechanosyntheticSubboxMap {
            origins: vec![
                SubboxAtomOrigin::Workpiece(0),
                SubboxAtomOrigin::Workpiece(1),
                SubboxAtomOrigin::Workpiece(2),
                SubboxAtomOrigin::Workpiece(3),
                SubboxAtomOrigin::Workpiece(4),
                SubboxAtomOrigin::Workpiece(5),
                SubboxAtomOrigin::TooltipShank,
                SubboxAtomOrigin::TooltipShank,
            ],
            workpiece_part_id: 0,
            target_subbox_indices: vec![4, 2],
            payload_subbox_indices: Vec::new(),
            target_parent_hosts: vec![2],
        };
        let elems: Vec<Element> = sub_asm.atoms.iter().map(|a| a.element).collect();
        let mut final_pos = sub_asm.posed_positions();
        // Weld shank_a (6) directly onto workpiece C (2) at 1.54 Å while shank_b retracts.
        if let Some(p) = final_pos.get_mut(6) {
            *p = DVec3::new(-0.81, 0.0, 1.54);
        }
        let b0 = infer_dynamic_bonds(
            &elems,
            &sub_asm.posed_positions(),
            DEFAULT_DYNAMIC_BOND_SCALE,
        );
        let b1 = infer_dynamic_bonds(&elems, &final_pos, DEFAULT_DYNAMIC_BOND_SCALE);
        let outcome = classify_mechanosynthetic_outcome(
            MechanosyntheticOp::AbstractHydrogen { target_atom: 4 },
            &map,
            &roles,
            &elems,
            &b0,
            &b1,
        );
        assert_eq!(outcome.verdict, MechanosyntheticVerdict::TipDamaged);
    }
}

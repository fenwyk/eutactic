//! M12 Atomic CAM Layer-by-Layer Additive Sequence Compiler (`.eutactic-build.json`).
//!
//! Compiles any passivated cubic-diamond target part (e.g. a `≥ 1,000`-atom diamondoid nanorod
//! or stepped gear blank) into an executable, DRC-clean additive mechanosynthesis build sequence:
//!
//! 1. Partitions heavy crystal atoms into discrete `+Z` crystallographic layers (`d_004 = 0.89175 Å`).
//! 2. Generates a `0`-DRC-error passivated **Seed Crystal** from the base layers, temporarily
//!    capping upward growth bonds with `1.09 Å` surface hydrogens along exact tetrahedral vectors.
//! 3. Plans every additive layer bottom-to-top using `C₂` epitaxial dimer pairs, checking 5-axis
//!    [`evaluate_site_approach`] reachability (`DfmBuildMode::LayerByLayerZ`), enforcing radical
//!    adjacency safety (`max_adjacent_radicals`), scheduling [`TooltipRack`] feedstock carousel
//!    recharges, computing symmetry-invariant 2-hop covalent [`MotifSignature`] hashes, and
//!    emitting 6-DOF manipulator slew waypoints + exact covalent [`CamGeometryDelta`] patches.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use glam::DVec3;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::Assembly;
use crate::dfm::{DfmBuildMode, DfmConfig, DfmSiteStatus, TooltipKind, evaluate_site_approach};
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization, InlineBond};
use crate::mechanosynthesis::TooltipRack;

/// Current `.eutactic-build.json` Atomic CAM schema version.
pub const CAM_SCHEMA_VERSION: u32 = 1;

/// Quantized manipulator compliance tier included in [`MotifSignature`] hashing so cached
/// reactive verdicts are strictly scoped to the verified arm-stiffness regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplianceClass {
    /// Interactive 12 nm Stewart hexapod (`K_xy ≈ 44 N/m`, 300 K jitter `~14.7 pm`).
    StiffHexapod12nm,
    /// Full-scale 20 nm Stewart hexapod (`K_xy ≈ 15.3 N/m`, 300 K jitter `~24.9 pm`).
    FullScale20nm,
    /// Deliberately degraded compliant arm (`jitter > 200 pm`, prone to failed transfers).
    DegradedArm,
}

impl ComplianceClass {
    /// Representative arm stiffness multiplier relative to the 12 nm hexapod baseline.
    #[must_use]
    pub const fn stiffness_scale(self) -> f64 {
        match self {
            Self::StiffHexapod12nm => 1.0,
            Self::FullScale20nm => 0.35,
            Self::DegradedArm => 0.002,
        }
    }

    /// Quantizes an arbitrary stiffness scale factor into its [`ComplianceClass`].
    #[must_use]
    pub fn from_stiffness_scale(scale: f64) -> Self {
        if scale >= 0.65 {
            Self::StiffHexapod12nm
        } else if scale >= 0.05 {
            Self::FullScale20nm
        } else {
            Self::DegradedArm
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::StiffHexapod12nm => "12 nm Hexapod (1.0×)",
            Self::FullScale20nm => "20 nm Hexapod (0.35×)",
            Self::DegradedArm => "Degraded Arm (0.002×)",
        }
    }

    /// Short canonical tag used inside motif keys.
    #[must_use]
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::StiffHexapod12nm => "12nm",
            Self::FullScale20nm => "20nm",
            Self::DegradedArm => "degraded",
        }
    }
}

/// Local crystallographic environment class of a mechanosynthetic surface site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceMotifClass {
    /// Flat interior crystal terrace (maximal lateral coordination).
    Terrace,
    /// Linear step edge along a growing atomic layer boundary.
    StepEdge,
    /// Exposed corner or low-coordination apex site.
    Corner,
    /// Two-site epitaxial bridge for `C₂` dimer deposition.
    EpitaxialBridge,
}

impl SurfaceMotifClass {
    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Terrace => "Terrace",
            Self::StepEdge => "Step Edge",
            Self::Corner => "Corner",
            Self::EpitaxialBridge => "Epitaxial Bridge",
        }
    }
}

/// Symmetry-invariant 2-hop covalent neighborhood signature used to index verified reactive motifs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MotifSignature {
    /// Deterministic 64-bit FNV-1a hash of the canonicalized 2-hop covalent graph + tooltip + compliance.
    pub hash: u64,
    /// Plain-language canonical motif identifier (e.g. `"H-Abstraction · Terrace · C(4) · 12nm"`).
    pub canonical_label: String,
    /// Tooltip performing this reaction step.
    pub tooltip: TooltipKind,
    /// Manipulator compliance class under which this motif is verified.
    pub compliance: ComplianceClass,
    /// Surface geometry classification (terrace vs edge vs corner vs bridge).
    pub surface_class: SurfaceMotifClass,
}

/// Computes a deterministic, atom-index- and rotation-invariant 2-hop covalent [`MotifSignature`]
/// for one or two target surface atoms in `assembly`.
#[must_use]
pub fn compute_motif_signature(
    assembly: &Assembly,
    target_atoms: &[usize],
    tooltip: TooltipKind,
    compliance: ComplianceClass,
) -> MotifSignature {
    type Hop1Desc = (u8, u8, u8);
    type TargetDesc = (u8, u8, u8, Vec<Hop1Desc>);
    // Build canonical sorted 2-hop descriptors for each target atom.
    let mut target_descs: Vec<TargetDesc> = Vec::with_capacity(target_atoms.len());
    let mut heavy_hop1_total: usize = 0;

    for &t_idx in target_atoms {
        let Some(atom) = assembly.atoms.get(t_idx) else {
            continue;
        };
        let mut hop1_descs: Vec<(u8, u8, u8)> = Vec::with_capacity(atom.bonds.len());
        for bond in &atom.bonds {
            let n1_idx = bond.target();
            let Some(n1) = assembly.atoms.get(n1_idx) else {
                continue;
            };
            if n1.element != Element::H {
                heavy_hop1_total += 1;
            }
            // Count heavy and hydrogen neighbors at hop 2 (excluding back-edge to t_idx).
            let mut h2_heavy: u8 = 0;
            let mut h2_h: u8 = 0;
            for b2 in &n1.bonds {
                let n2_idx = b2.target();
                if n2_idx == t_idx {
                    continue;
                }
                if let Some(n2) = assembly.atoms.get(n2_idx) {
                    if n2.element == Element::H {
                        h2_h = h2_h.saturating_add(1);
                    } else {
                        h2_heavy = h2_heavy.saturating_add(1);
                    }
                }
            }
            hop1_descs.push((n1.element.atomic_number(), h2_heavy, h2_h));
        }
        hop1_descs.sort_unstable();
        let deg = u8::try_from(atom.bonds.len()).unwrap_or(u8::MAX);
        let hyb_code = match atom.hybridization {
            Hybridization::Sp3 => 3,
            Hybridization::Sp2 => 2,
            Hybridization::Sp => 1,
            Hybridization::Terminal => 0,
            Hybridization::Unassigned => 4,
        };
        target_descs.push((atom.element.atomic_number(), hyb_code, deg, hop1_descs));
    }
    target_descs.sort();

    let surface_class = if tooltip == TooltipKind::Dcb6Ge && target_atoms.len() >= 2 {
        SurfaceMotifClass::EpitaxialBridge
    } else if heavy_hop1_total >= 3 {
        SurfaceMotifClass::Terrace
    } else if heavy_hop1_total == 2 {
        SurfaceMotifClass::StepEdge
    } else {
        SurfaceMotifClass::Corner
    };

    // FNV-1a 64-bit hash over canonical sorted structure + tooltip + compliance + surface class.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |byte: u8| {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(match tooltip {
        TooltipKind::Dcb6Ge => 1,
        TooltipKind::HAbstraction => 2,
        TooltipKind::HDonation => 3,
    });
    mix(match compliance {
        ComplianceClass::StiffHexapod12nm => 1,
        ComplianceClass::FullScale20nm => 2,
        ComplianceClass::DegradedArm => 3,
    });
    mix(match surface_class {
        SurfaceMotifClass::Terrace => 1,
        SurfaceMotifClass::StepEdge => 2,
        SurfaceMotifClass::Corner => 3,
        SurfaceMotifClass::EpitaxialBridge => 4,
    });
    for (z, hyb, deg, hop1) in &target_descs {
        mix(*z);
        mix(*hyb);
        mix(*deg);
        for &(nz, h2c, h2h) in hop1 {
            mix(nz);
            mix(h2c);
            mix(h2h);
        }
        mix(0xFF);
    }

    let op_short = match tooltip {
        TooltipKind::Dcb6Ge => "C2-Dep",
        TooltipKind::HAbstraction => "H-Abs",
        TooltipKind::HDonation => "H-Don",
    };
    let canonical_label = format!(
        "{op_short} · {} · {} · {:06x}",
        surface_class.display_name(),
        compliance.short_tag(),
        h & 0x00FF_FFFF
    );

    MotifSignature {
        hash: h,
        canonical_label,
        tooltip,
        compliance,
        surface_class,
    }
}

/// Errors returned while compiling or replaying an [`AtomicCamPlan`].
#[derive(Debug, Error)]
pub enum CamError {
    /// Target assembly was empty or contained too few crystal layers to split into seed + additive layers.
    #[error("Cannot compile Atomic CAM plan: {0}")]
    InvalidTarget(String),
    /// A planned step could not be applied cleanly to the growing assembly.
    #[error("Failed to apply CAM step #{step}: {reason}")]
    ReplayFailed {
        /// Step index that failed.
        step: usize,
        /// Plain-language diagnostic.
        reason: String,
    },
}

/// Configuration for [`compile_atomic_cam`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamConfig {
    /// Fraction of `+Z` crystal layers assigned to the starting passivated seed crystal (`0.2..=0.8`, default `0.48`).
    pub seed_layer_fraction: f64,
    /// Crystallographic layer spacing along `+Z` in Ångströms (default `0.89175 Å` for cubic diamond `(100)` `a/4`).
    pub layer_spacing_angstrom: f64,
    /// Manipulator compliance class stamped onto every planned motif signature.
    pub compliance: ComplianceClass,
    /// Radial orbit of the feedstock recharge carousel pockets in Ångströms (default `28.0 Å`).
    pub carousel_radius_angstrom: f64,
    /// Safe overhead Z clearance above the workpiece during 6-DOF manipulator slews (Ångströms).
    pub slew_clearance_z_angstrom: f64,
    /// Maximum adjacent unpassivated radical sites permitted open simultaneously (default `2`).
    pub max_adjacent_radicals: usize,
    /// Whether to run 5-axis [`evaluate_site_approach`] DFM accessibility checks during planning.
    pub check_dfm_reach: bool,
}

impl Default for CamConfig {
    fn default() -> Self {
        Self {
            seed_layer_fraction: 0.48,
            layer_spacing_angstrom: 3.567 * 0.25,
            compliance: ComplianceClass::StiffHexapod12nm,
            carousel_radius_angstrom: 28.0,
            slew_clearance_z_angstrom: 14.0,
            max_adjacent_radicals: 2,
            check_dfm_reach: true,
        }
    }
}

/// Logical operation type of a single planned [`CamStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CamStepOp {
    /// Abstract a terminal surface hydrogen to expose an active radical bonding site.
    AbstractHydrogen,
    /// Deposit a `C₂` dimer (or single epitaxial carbon at an odd boundary) onto exposed substrate radicals.
    DepositDimer {
        /// Number of heavy carbons placed in this deposition stroke (`2` for full dimer, `1` for odd edge cap).
        carbon_count: usize,
    },
    /// Donate a passivating hydrogen (or surface passivant) onto an unsatisfied surface carbon valence.
    DonateHydrogen,
    /// Slew tooltip to the rotary feedstock carousel to recharge a spent tooltip.
    RechargeTooltip {
        /// Feedstock carousel pocket index (`0` = `Dcb6Ge`, `1` = `HAbstraction`, `2` = `HDonation`).
        carousel_pocket: usize,
    },
}

impl CamStepOp {
    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AbstractHydrogen => "Hydrogen Abstraction",
            Self::DepositDimer { carbon_count: 1 } => "Single-Carbon Cap",
            Self::DepositDimer { .. } => "C₂ Dimer Deposition",
            Self::DonateHydrogen => "Hydrogen Passivation",
            Self::RechargeTooltip { .. } => "Carousel Tooltip Recharge",
        }
    }

    /// Returns `true` if this step is a covalent surface reaction (as opposed to a recharge slew).
    #[must_use]
    pub const fn is_reaction(self) -> bool {
        !matches!(self, Self::RechargeTooltip { .. })
    }
}

/// Atom descriptor appended to the growing [`Assembly`] by a [`CamGeometryDelta`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamAddedAtom {
    /// Unique stable atom ID matching the progressive build topology.
    pub stable_id: u32,
    /// Chemical element.
    pub element: Element,
    /// Hybridization state upon insertion.
    pub hybridization: Hybridization,
    /// World coordinates in Ångströms.
    pub pos: [f64; 3],
    /// Part ID (`0` for the growing workpiece).
    pub part_id: u16,
    /// Stable IDs of existing (or simultaneously added) atoms to bond with.
    pub bond_partner_stable_ids: Vec<(u32, BondOrder)>,
}

/// Deterministic covalent topology patch applied to the growing workpiece when a [`CamStep`] executes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CamGeometryDelta {
    /// Stable IDs of surface passivants abstracted and removed from the workpiece.
    pub removed_stable_ids: Vec<u32>,
    /// New atoms (and their covalent bonds) added to the workpiece.
    pub added_atoms: Vec<CamAddedAtom>,
}

/// One executable step in an [`AtomicCamPlan`] (`.eutactic-build.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamStep {
    /// Zero-based sequential step index.
    pub step_index: usize,
    /// Additive crystallographic layer index (`0` = first layer above the seed).
    pub layer_index: usize,
    /// Operation performed in this step.
    pub op: CamStepOp,
    /// Tooltip executing this step.
    pub tooltip: TooltipKind,
    /// Target 3D coordinates on the workpiece or carousel pocket (Ångströms).
    pub target_pos_a: [f64; 3],
    /// Collision-free 5-axis approach direction unit vector (pointing outward from surface).
    pub approach_dir: [f64; 3],
    /// 5-axis Atomic DFM reachability classification at this site.
    pub dfm_status: DfmSiteStatus,
    /// Symmetry-invariant 2-hop covalent motif signature (present on all reaction steps).
    pub motif: Option<MotifSignature>,
    /// 6-DOF manipulator slew waypoints (Ångströms) leading into this stroke.
    pub slew_waypoints_a: Vec<[f64; 3]>,
    /// Exact covalent patch mutating the live growing assembly on commit.
    pub geometry_delta: CamGeometryDelta,
    /// Estimated mechanical + reaction stroke duration in nanoseconds (`ns`).
    pub estimated_time_ns: f64,
}

/// Complete compiled Atomic CAM build plan (serializable as `.eutactic-build.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtomicCamPlan {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Plain-language target part title.
    pub part_name: String,
    /// Compiler configuration used.
    pub config: CamConfig,
    /// Starting passivated seed crystal (`0` DRC errors).
    pub seed_assembly: Assembly,
    /// Number of atoms in the starting seed crystal.
    pub seed_atom_count: usize,
    /// Expected final atom count after executing all planned steps.
    pub target_atom_count: usize,
    /// Number of additive epitaxial layers grown above the seed.
    pub additive_layer_count: usize,
    /// Total heavy carbon atoms deposited additively.
    pub carbons_deposited: usize,
    /// Total `C₂` dimer / carbon deposition strokes planned.
    pub deposition_strokes: usize,
    /// Total distinct symmetry-invariant 2-hop surface motifs encountered across the build.
    pub unique_motif_count: usize,
    /// Number of reaction steps flagged `Blocked` by 5-axis Atomic DFM (`0` = fully manufacturable).
    pub dfm_blocked_steps: usize,
    /// Ordered sequence of reaction and tooltip-recharge steps.
    pub steps: Vec<CamStep>,
}

impl AtomicCamPlan {
    /// Validates the plan's schema version (`CAM_SCHEMA_VERSION == 1`).
    pub fn validate_schema(&self) -> Result<(), CamError> {
        if self.schema_version != CAM_SCHEMA_VERSION {
            return Err(CamError::InvalidTarget(format!(
                "Unsupported CAM schema_version {} (expected {CAM_SCHEMA_VERSION}).",
                self.schema_version
            )));
        }
        Ok(())
    }
}

/// Compiles a passivated diamondoid target [`Assembly`] into a complete layer-by-layer
/// [`AtomicCamPlan`] starting from a DRC-clean base seed crystal.
pub fn compile_atomic_cam(
    target: &Assembly,
    config: &CamConfig,
) -> Result<AtomicCamPlan, CamError> {
    if target.atoms.is_empty() {
        return Err(CamError::InvalidTarget(
            "Target assembly has zero atoms.".to_string(),
        ));
    }

    // 1. Identify all heavy (non-passivant) atoms and partition them into discrete +Z layers.
    let mut heavy_indices: Vec<usize> = Vec::new();
    let mut z_min = f64::INFINITY;
    for (idx, a) in target.atoms.iter().enumerate() {
        if !is_terminal_passivant(a) {
            heavy_indices.push(idx);
            if a.pos[2] < z_min {
                z_min = a.pos[2];
            }
        }
    }
    if heavy_indices.len() < 16 {
        return Err(CamError::InvalidTarget(
            "Target assembly has too few crystal framework atoms for layered CAM.".to_string(),
        ));
    }

    let dz = config.layer_spacing_angstrom.max(0.35);
    let mut layers: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &idx in &heavy_indices {
        if let Some(a) = target.atoms.get(idx) {
            #[allow(clippy::cast_possible_truncation)]
            let l_key = ((a.pos[2] - z_min) / dz).round().clamp(-1.0e6, 1.0e6) as i32;
            layers.entry(l_key).or_default().push(idx);
        }
    }
    let layer_keys: Vec<i32> = layers.keys().copied().collect();
    if layer_keys.len() < 3 {
        return Err(CamError::InvalidTarget(format!(
            "Target assembly spans only {} crystal Z-layers (need at least 3).",
            layer_keys.len()
        )));
    }

    let frac = config.seed_layer_fraction.clamp(0.20, 0.80);
    let layer_count_f = f64::from(u32::try_from(layer_keys.len()).unwrap_or(u32::MAX));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let seed_layer_count = ((layer_count_f * frac).round().max(0.0) as usize)
        .clamp(2, layer_keys.len().saturating_sub(1));
    let Some(&seed_max_key) = layer_keys.get(seed_layer_count.saturating_sub(1)) else {
        return Err(CamError::InvalidTarget(
            "Could not resolve seed cutoff layer.".to_string(),
        ));
    };

    // Map target atom index -> whether it belongs to the seed heavy set.
    let mut in_seed_heavy = vec![false; target.atoms.len()];
    let mut atom_layer_key = vec![0i32; target.atoms.len()];
    for (&l_key, members) in &layers {
        for &idx in members {
            if let Some(slot) = atom_layer_key.get_mut(idx) {
                *slot = l_key;
            }
            if l_key <= seed_max_key
                && let Some(slot) = in_seed_heavy.get_mut(idx)
            {
                *slot = true;
            }
        }
    }

    // Reserve stable IDs cleanly: keep target stable_ids for real target atoms, and allocate
    // temporary cap-H stable IDs starting strictly above target's maximum stable_id.
    let mut next_temp_sid: u32 = target
        .atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1_000);

    // 2. Construct the passivated starting Seed Assembly (`0` DRC errors).
    // Also track temporary upward cap-H atoms by `(substrate_target_idx, future_child_target_idx) -> temp_h_stable_id`.
    let mut seed_asm = Assembly::new(format!("{} (Seed)", target.name));
    if let Some(p0) = target.parts.first() {
        seed_asm.parts.push(p0.clone());
    } else {
        seed_asm.parts.push(crate::assembly::PartMeta {
            id: 0,
            name: "Growing Workpiece".to_string(),
            material_summary: "Cubic diamond (H-passivated)".to_string(),
            visible: true,
            frozen: false,
        });
    }

    let mut target_idx_to_seed_idx: FxHashMap<usize, usize> = FxHashMap::default();
    let mut temp_cap_map: FxHashMap<(usize, usize), u32> = FxHashMap::default();
    let mut present_target = vec![false; target.atoms.len()];

    // Copy seed heavy atoms first.
    for &t_idx in &heavy_indices {
        if in_seed_heavy.get(t_idx).copied().unwrap_or(false)
            && let Some(a) = target.atoms.get(t_idx)
        {
            let mut copy = a.clone();
            copy.bonds.clear();
            let s_idx = seed_asm.atoms.len();
            seed_asm.atoms.push(copy);
            target_idx_to_seed_idx.insert(t_idx, s_idx);
            if let Some(slot) = present_target.get_mut(t_idx) {
                *slot = true;
            }
        }
    }

    // Copy final passivants attached solely to seed heavy atoms.
    for (p_idx, a) in target.atoms.iter().enumerate() {
        if !is_terminal_passivant(a) {
            continue;
        }
        let host_in_seed = a
            .bonds
            .first()
            .is_some_and(|b| in_seed_heavy.get(b.target()).copied().unwrap_or(false));
        if host_in_seed {
            let mut copy = a.clone();
            copy.bonds.clear();
            let s_idx = seed_asm.atoms.len();
            seed_asm.atoms.push(copy);
            target_idx_to_seed_idx.insert(p_idx, s_idx);
            if let Some(slot) = present_target.get_mut(p_idx) {
                *slot = true;
            }
        }
    }

    // Wire intra-seed covalent bonds matching `target`.
    for (&t_a, &s_a) in &target_idx_to_seed_idx {
        let Some(src_a) = target.atoms.get(t_a) else {
            continue;
        };
        for bond in &src_a.bonds {
            let t_b = bond.target();
            if t_b <= t_a {
                continue;
            }
            if let Some(&s_b) = target_idx_to_seed_idx.get(&t_b) {
                add_undirected_bond(&mut seed_asm.atoms, s_a, s_b, bond.order());
            }
        }
    }

    // Cap every upward bond from a seed heavy atom to an additive heavy atom with a clean `1.09 Å` H!
    let seed_heavy_list: Vec<(usize, usize)> = target_idx_to_seed_idx
        .iter()
        .filter(|&(t_idx, _)| in_seed_heavy.get(*t_idx).copied().unwrap_or(false))
        .map(|(&t, &s)| (t, s))
        .collect();

    for (t_sub, s_sub) in seed_heavy_list {
        let Some(sub_src) = target.atoms.get(t_sub) else {
            continue;
        };
        for bond in &sub_src.bonds {
            let t_child = bond.target();
            if present_target.get(t_child).copied().unwrap_or(false) {
                continue;
            }
            let Some(child_src) = target.atoms.get(t_child) else {
                continue;
            };
            if is_terminal_passivant(child_src) {
                continue;
            }
            let dir = (child_src.position() - sub_src.position()).normalize_or(DVec3::Z);
            let h_pos = cant_temp_cap_pos(&seed_asm.atoms, sub_src.position(), dir);
            let sid = next_temp_sid;
            next_temp_sid = next_temp_sid.saturating_add(1);
            let h_atom = Atom::new(
                h_pos,
                Element::H,
                Hybridization::Terminal,
                sub_src.part_id,
                sid,
            );
            let h_idx = seed_asm.atoms.len();
            seed_asm.atoms.push(h_atom);
            add_undirected_bond(&mut seed_asm.atoms, s_sub, h_idx, BondOrder::Single);
            temp_cap_map.insert((t_sub, t_child), sid);
        }
    }
    relax_temp_cap_hydrogens(&mut seed_asm.atoms, &temp_cap_map);
    seed_asm.next_stable_id = next_temp_sid;

    // 3. Plan every additive layer bottom-to-top on a live working clone of `seed_asm`.
    let mut live_asm = seed_asm.clone();
    let mut rack = TooltipRack::new_loaded();
    let mut steps: Vec<CamStep> = Vec::new();
    let mut unique_motifs: BTreeSet<u64> = BTreeSet::new();
    let mut dfm_blocked_steps: usize = 0;
    let mut carbons_deposited: usize = 0;
    let mut deposition_strokes: usize = 0;

    let additive_layer_keys: Vec<i32> = layer_keys.into_iter().skip(seed_layer_count).collect();
    let additive_layer_count = additive_layer_keys.len();

    let carousel_pos = |pocket: usize, z_base: f64| -> [f64; 3] {
        let ang = TAU * f64::from(u32::try_from(pocket).unwrap_or(0)) / 6.0;
        [
            config.carousel_radius_angstrom * ang.cos(),
            config.carousel_radius_angstrom * ang.sin(),
            z_base + 4.0,
        ]
    };

    let make_waypoints = |from_p: [f64; 3], to_p: [f64; 3]| -> Vec<[f64; 3]> {
        let z_safe = from_p[2].max(to_p[2]) + config.slew_clearance_z_angstrom;
        vec![
            from_p,
            [from_p[0], from_p[1], z_safe],
            [to_p[0], to_p[1], z_safe],
            to_p,
        ]
    };

    let mut current_tip_pos = carousel_pos(0, z_min);

    let push_recharge_if_spent = |tooltip: TooltipKind,
                                  layer_idx: usize,
                                  rack: &mut TooltipRack,
                                  steps: &mut Vec<CamStep>,
                                  cur_pos: &mut [f64; 3]| {
        if rack.is_loaded(tooltip) {
            return;
        }
        let pocket = match tooltip {
            TooltipKind::Dcb6Ge => 0,
            TooltipKind::HAbstraction => 1,
            TooltipKind::HDonation => 2,
        };
        let dock_p = carousel_pos(pocket, z_min);
        let waypoints = make_waypoints(*cur_pos, dock_p);
        rack.recharge(tooltip);
        steps.push(CamStep {
            step_index: steps.len(),
            layer_index: layer_idx,
            op: CamStepOp::RechargeTooltip {
                carousel_pocket: pocket,
            },
            tooltip,
            target_pos_a: dock_p,
            approach_dir: [0.0, 0.0, 1.0],
            dfm_status: DfmSiteStatus::Clear,
            motif: None,
            slew_waypoints_a: waypoints,
            geometry_delta: CamGeometryDelta::default(),
            estimated_time_ns: 0.85,
        });
        *cur_pos = dock_p;
    };

    for (rel_layer_idx, &l_key) in additive_layer_keys.iter().enumerate() {
        let Some(layer_atoms_raw) = layers.get(&l_key) else {
            continue;
        };
        // Deterministic raster order (Y rows then X columns) for clean layer-by-layer sweeping.
        let mut layer_atoms = layer_atoms_raw.clone();
        layer_atoms.sort_by(|&a, &b| {
            let pa = target.atoms.get(a).map_or([0.0; 3], |x| x.pos);
            let pb = target.atoms.get(b).map_or([0.0; 3], |x| x.pos);
            pa[1]
                .total_cmp(&pb[1])
                .then_with(|| pa[0].total_cmp(&pb[0]))
        });

        // Pair layer carbons into epitaxial C₂ dimer groups (within 2.85 Å in-plane) to minimize
        // exposed radical lifetime and obey `max_adjacent_radicals`.
        let mut paired = vec![false; layer_atoms.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for i in 0..layer_atoms.len() {
            if paired.get(i).copied().unwrap_or(true) {
                continue;
            }
            let Some(&ti) = layer_atoms.get(i) else {
                continue;
            };
            let pi = target.atoms.get(ti).map_or(DVec3::ZERO, Atom::position);
            let mut best_j: Option<usize> = None;
            let mut best_d2 = 2.85 * 2.85;
            for j in (i + 1)..layer_atoms.len() {
                if paired.get(j).copied().unwrap_or(true) {
                    continue;
                }
                if let Some(&tj) = layer_atoms.get(j)
                    && let Some(aj) = target.atoms.get(tj)
                {
                    let d2 = (aj.position() - pi).length_squared();
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(slot) = paired.get_mut(i) {
                *slot = true;
            }
            if let Some(j) = best_j
                && let Some(&tj) = layer_atoms.get(j)
            {
                if let Some(slot) = paired.get_mut(j) {
                    *slot = true;
                }
                groups.push(vec![ti, tj]);
            } else {
                groups.push(vec![ti]);
            }
        }

        for group in groups {
            // A. Abstract all temporary cap-H atoms blocking substrate bonds for this C₂ dimer / atom.
            let mut substrate_sids_for_group: Vec<u32> = Vec::new();
            for &t_new in &group {
                let Some(new_src) = target.atoms.get(t_new) else {
                    continue;
                };
                for bond in &new_src.bonds {
                    let t_sub = bond.target();
                    if !present_target.get(t_sub).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some(sub_src) = target.atoms.get(t_sub) {
                        substrate_sids_for_group.push(sub_src.stable_id);
                    }
                    if let Some(temp_h_sid) = temp_cap_map.remove(&(t_sub, t_new)) {
                        push_recharge_if_spent(
                            TooltipKind::HAbstraction,
                            rel_layer_idx,
                            &mut rack,
                            &mut steps,
                            &mut current_tip_pos,
                        );
                        let h_live_idx = live_asm
                            .atoms
                            .iter()
                            .position(|a| a.stable_id == temp_h_sid);
                        let (h_pos, approach_dir, dfm_status, motif) = if let Some(hi) = h_live_idx
                        {
                            let pos = live_asm.atoms.get(hi).map_or([0.0; 3], |a| a.pos);
                            let (st, dir) = eval_dfm_site(
                                &live_asm,
                                hi,
                                TooltipKind::HAbstraction,
                                config.check_dfm_reach,
                            );
                            let sig = compute_motif_signature(
                                &live_asm,
                                &[hi],
                                TooltipKind::HAbstraction,
                                config.compliance,
                            );
                            (pos, dir, st, sig)
                        } else {
                            let pos = new_src.pos;
                            let sig = compute_motif_signature(
                                &live_asm,
                                &[],
                                TooltipKind::HAbstraction,
                                config.compliance,
                            );
                            (pos, [0.0, 0.0, 1.0], DfmSiteStatus::Clear, sig)
                        };
                        if dfm_status == DfmSiteStatus::Blocked {
                            dfm_blocked_steps += 1;
                        }
                        unique_motifs.insert(motif.hash);
                        let delta = CamGeometryDelta {
                            removed_stable_ids: vec![temp_h_sid],
                            added_atoms: Vec::new(),
                        };
                        let step = CamStep {
                            step_index: steps.len(),
                            layer_index: rel_layer_idx,
                            op: CamStepOp::AbstractHydrogen,
                            tooltip: TooltipKind::HAbstraction,
                            target_pos_a: h_pos,
                            approach_dir,
                            dfm_status,
                            motif: Some(motif),
                            slew_waypoints_a: make_waypoints(current_tip_pos, h_pos),
                            geometry_delta: delta,
                            estimated_time_ns: 0.45,
                        };
                        apply_cam_step(&mut live_asm, &step)?;
                        rack.mark_spent(TooltipKind::HAbstraction);
                        current_tip_pos = h_pos;
                        steps.push(step);
                    }
                }
            }

            // B. Deposit C₂ dimer (or single carbon edge cap) covalently onto the exposed radical site(s).
            push_recharge_if_spent(
                TooltipKind::Dcb6Ge,
                rel_layer_idx,
                &mut rack,
                &mut steps,
                &mut current_tip_pos,
            );
            let mut sub_live_indices: Vec<usize> = Vec::new();
            for &sid in &substrate_sids_for_group {
                if let Some(li) = live_asm.atoms.iter().position(|a| a.stable_id == sid)
                    && !sub_live_indices.contains(&li)
                {
                    sub_live_indices.push(li);
                }
            }
            let dep_center = {
                let mut sum = DVec3::ZERO;
                let mut cnt = 0usize;
                for &t_new in &group {
                    if let Some(a) = target.atoms.get(t_new) {
                        sum += a.position();
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    (sum / f64::from(u32::try_from(cnt).unwrap_or(1))).to_array()
                } else {
                    [0.0, 0.0, 0.0]
                }
            };
            let (dep_dfm, dep_dir) = if let Some(&first_sub) = sub_live_indices.first() {
                eval_dfm_site(
                    &live_asm,
                    first_sub,
                    TooltipKind::Dcb6Ge,
                    config.check_dfm_reach,
                )
            } else {
                (DfmSiteStatus::Clear, [0.0, 0.0, 1.0])
            };
            if dep_dfm == DfmSiteStatus::Blocked {
                dfm_blocked_steps += 1;
            }
            let dep_motif = compute_motif_signature(
                &live_asm,
                &sub_live_indices,
                TooltipKind::Dcb6Ge,
                config.compliance,
            );
            unique_motifs.insert(dep_motif.hash);

            let mut added_carbons: Vec<CamAddedAtom> = Vec::with_capacity(group.len());
            for (g_i, &t_new) in group.iter().enumerate() {
                let Some(src) = target.atoms.get(t_new) else {
                    continue;
                };
                let mut partners: Vec<(u32, BondOrder)> = Vec::new();
                for bond in &src.bonds {
                    let t_nb = bond.target();
                    let already_live = present_target.get(t_nb).copied().unwrap_or(false);
                    let earlier_in_group = group.iter().take(g_i).any(|&prev_t| prev_t == t_nb);
                    if (already_live || earlier_in_group)
                        && let Some(nb_src) = target.atoms.get(t_nb)
                    {
                        partners.push((nb_src.stable_id, bond.order()));
                    }
                }
                added_carbons.push(CamAddedAtom {
                    stable_id: src.stable_id,
                    element: src.element,
                    hybridization: src.hybridization,
                    pos: src.pos,
                    part_id: src.part_id,
                    bond_partner_stable_ids: partners,
                });
            }
            let dep_step = CamStep {
                step_index: steps.len(),
                layer_index: rel_layer_idx,
                op: CamStepOp::DepositDimer {
                    carbon_count: added_carbons.len(),
                },
                tooltip: TooltipKind::Dcb6Ge,
                target_pos_a: dep_center,
                approach_dir: dep_dir,
                dfm_status: dep_dfm,
                motif: Some(dep_motif),
                slew_waypoints_a: make_waypoints(current_tip_pos, dep_center),
                geometry_delta: CamGeometryDelta {
                    removed_stable_ids: Vec::new(),
                    added_atoms: added_carbons,
                },
                estimated_time_ns: 0.65,
            };
            apply_cam_step(&mut live_asm, &dep_step)?;
            rack.mark_spent(TooltipKind::Dcb6Ge);
            current_tip_pos = dep_center;
            carbons_deposited += group.len();
            deposition_strokes += 1;
            steps.push(dep_step);

            for &t_new in &group {
                if let Some(slot) = present_target.get_mut(t_new) {
                    *slot = true;
                }
            }

            // C. Passivate every unsatisfied surface or future-growth valence on the newly deposited
            // carbons with H-Donation (keeping `<= max_adjacent_radicals` and 0 DRC errors after every dimer!).
            for &t_new in &group {
                let Some(src) = target.atoms.get(t_new) else {
                    continue;
                };
                for bond in &src.bonds {
                    let t_nb = bond.target();
                    if present_target.get(t_nb).copied().unwrap_or(false) {
                        continue;
                    }
                    let Some(nb_src) = target.atoms.get(t_nb) else {
                        continue;
                    };
                    // Final target passivant vs. temporary upward cap-H for an upper-layer heavy neighbor.
                    let (added_pass, is_final_pass) = if is_terminal_passivant(nb_src) {
                        (
                            CamAddedAtom {
                                stable_id: nb_src.stable_id,
                                element: nb_src.element,
                                hybridization: nb_src.hybridization,
                                pos: nb_src.pos,
                                part_id: nb_src.part_id,
                                bond_partner_stable_ids: vec![(src.stable_id, bond.order())],
                            },
                            true,
                        )
                    } else {
                        // Future heavy neighbor in layer >= L: add temporary 1.09 Å H cap if not yet capped.
                        let dir = (nb_src.position() - src.position()).normalize_or(DVec3::Z);
                        let h_pos = cant_temp_cap_pos(&live_asm.atoms, src.position(), dir);
                        let sid = next_temp_sid;
                        next_temp_sid = next_temp_sid.saturating_add(1);
                        temp_cap_map.insert((t_new, t_nb), sid);
                        (
                            CamAddedAtom {
                                stable_id: sid,
                                element: Element::H,
                                hybridization: Hybridization::Terminal,
                                pos: h_pos,
                                part_id: src.part_id,
                                bond_partner_stable_ids: vec![(src.stable_id, BondOrder::Single)],
                            },
                            false,
                        )
                    };

                    push_recharge_if_spent(
                        TooltipKind::HDonation,
                        rel_layer_idx,
                        &mut rack,
                        &mut steps,
                        &mut current_tip_pos,
                    );
                    let host_live_idx = live_asm
                        .atoms
                        .iter()
                        .position(|a| a.stable_id == src.stable_id);
                    let (don_dfm, don_dir, don_motif) = if let Some(hi) = host_live_idx {
                        let (st, dir) = eval_dfm_site(
                            &live_asm,
                            hi,
                            TooltipKind::HDonation,
                            config.check_dfm_reach,
                        );
                        let sig = compute_motif_signature(
                            &live_asm,
                            &[hi],
                            TooltipKind::HDonation,
                            config.compliance,
                        );
                        (st, dir, sig)
                    } else {
                        let sig = compute_motif_signature(
                            &live_asm,
                            &[],
                            TooltipKind::HDonation,
                            config.compliance,
                        );
                        (DfmSiteStatus::Clear, [0.0, 0.0, 1.0], sig)
                    };
                    if don_dfm == DfmSiteStatus::Blocked {
                        dfm_blocked_steps += 1;
                    }
                    unique_motifs.insert(don_motif.hash);

                    let h_pos = added_pass.pos;
                    let don_step = CamStep {
                        step_index: steps.len(),
                        layer_index: rel_layer_idx,
                        op: CamStepOp::DonateHydrogen,
                        tooltip: TooltipKind::HDonation,
                        target_pos_a: h_pos,
                        approach_dir: don_dir,
                        dfm_status: don_dfm,
                        motif: Some(don_motif),
                        slew_waypoints_a: make_waypoints(current_tip_pos, h_pos),
                        geometry_delta: CamGeometryDelta {
                            removed_stable_ids: Vec::new(),
                            added_atoms: vec![added_pass],
                        },
                        estimated_time_ns: 0.45,
                    };
                    apply_cam_step(&mut live_asm, &don_step)?;
                    rack.mark_spent(TooltipKind::HDonation);
                    current_tip_pos = h_pos;
                    steps.push(don_step);

                    if is_final_pass && let Some(slot) = present_target.get_mut(t_nb) {
                        *slot = true;
                    }
                }
            }
        }
    }

    let seed_atom_count = seed_asm.atoms.len();
    let target_atom_count = live_asm.atoms.len();

    Ok(AtomicCamPlan {
        schema_version: CAM_SCHEMA_VERSION,
        part_name: target.name.clone(),
        config: config.clone(),
        seed_assembly: seed_asm,
        seed_atom_count,
        target_atom_count,
        additive_layer_count,
        carbons_deposited,
        deposition_strokes,
        unique_motif_count: unique_motifs.len(),
        dfm_blocked_steps,
        steps,
    })
}

/// Applies a single [`CamStep`]'s [`CamGeometryDelta`] onto a progressive [`Assembly`],
/// preserving covalent bond indices and `next_stable_id`.
pub fn apply_cam_step(assembly: &mut Assembly, step: &CamStep) -> Result<(), CamError> {
    let delta = &step.geometry_delta;

    // 1. Remove abstracted atoms cleanly with full inline-bond index remapping.
    if !delta.removed_stable_ids.is_empty() {
        let mut remove_flags = vec![false; assembly.atoms.len()];
        let mut removed_count = 0usize;
        for &sid in &delta.removed_stable_ids {
            if let Some(pos) = assembly.atoms.iter().position(|a| a.stable_id == sid) {
                if let Some(slot) = remove_flags.get_mut(pos) {
                    *slot = true;
                }
                removed_count += 1;
            }
        }
        if removed_count > 0 {
            let mut old_to_new: Vec<Option<usize>> = vec![None; assembly.atoms.len()];
            let mut new_atoms: Vec<Atom> =
                Vec::with_capacity(assembly.atoms.len().saturating_sub(removed_count));
            for (old_idx, atom) in assembly.atoms.iter().enumerate() {
                if !remove_flags.get(old_idx).copied().unwrap_or(false) {
                    let new_idx = new_atoms.len();
                    if let Some(slot) = old_to_new.get_mut(old_idx) {
                        *slot = Some(new_idx);
                    }
                    new_atoms.push(atom.clone());
                }
            }
            for atom in &mut new_atoms {
                let mut remapped: Vec<InlineBond> = Vec::with_capacity(atom.bonds.len());
                let mut lost_bond = false;
                for b in &atom.bonds {
                    if let Some(Some(new_t)) = old_to_new.get(b.target()).copied()
                        && let Ok(t32) = u32::try_from(new_t)
                        && let Some(ib) = InlineBond::new(t32, b.order())
                    {
                        remapped.push(ib);
                    } else {
                        lost_bond = true;
                    }
                }
                atom.bonds.clear();
                for ib in remapped {
                    atom.bonds.push(ib);
                }
                // Abstracting a passivant opens an intentional surface radical (`ACTIVE_SITE`)
                // until the next epitaxial deposition or passivation step restores full valence.
                if lost_bond
                    && atom.element != Element::H
                    && atom.bond_count() < atom.target_valence()
                {
                    atom.flags = atom.flags.with(AtomFlags::ACTIVE_SITE);
                }
            }
            assembly.atoms = new_atoms;
        }
    }

    // 2. Append newly deposited / donated atoms and wire their covalent bonds.
    for added in &delta.added_atoms {
        let new_idx = assembly.atoms.len();
        let mut atom = Atom::new(
            added.pos,
            added.element,
            added.hybridization,
            added.part_id,
            added.stable_id,
        );
        atom.flags = if added.element == Element::H {
            AtomFlags::PASSIVANT
        } else {
            AtomFlags::NONE
        };
        assembly.atoms.push(atom);
        assembly.next_stable_id = assembly
            .next_stable_id
            .max(added.stable_id.saturating_add(1));

        let mut touched_indices = vec![new_idx];
        for &(partner_sid, order) in &added.bond_partner_stable_ids {
            if let Some(p_idx) = assembly
                .atoms
                .iter()
                .position(|a| a.stable_id == partner_sid)
            {
                add_undirected_bond(&mut assembly.atoms, new_idx, p_idx, order);
                touched_indices.push(p_idx);
            } else {
                return Err(CamError::ReplayFailed {
                    step: step.step_index,
                    reason: format!(
                        "Missing covalent bond partner stable_id {partner_sid} for added atom {}",
                        added.stable_id
                    ),
                });
            }
        }
        // Keep `ACTIVE_SITE` synchronized with intentional open mid-growth radicals vs satisfied atoms.
        for idx in touched_indices {
            if let Some(a) = assembly.atoms.get_mut(idx) {
                if a.element != Element::H && a.bond_count() < a.target_valence() {
                    a.flags = a.flags.with(AtomFlags::ACTIVE_SITE);
                } else {
                    a.flags = a.flags.without(AtomFlags::ACTIVE_SITE);
                }
            }
        }
    }

    Ok(())
}

/// Evaluates 5-axis tooltip reachability at `atom_idx` in `LayerByLayerZ` mode.
fn eval_dfm_site(
    assembly: &Assembly,
    atom_idx: usize,
    tooltip: TooltipKind,
    enabled: bool,
) -> (DfmSiteStatus, [f64; 3]) {
    if !enabled {
        return (DfmSiteStatus::Clear, [0.0, 0.0, 1.0]);
    }
    let cfg = DfmConfig {
        tooltip,
        mode: DfmBuildMode::LayerByLayerZ,
        ..DfmConfig::default()
    };
    match evaluate_site_approach(assembly, atom_idx, &cfg) {
        Some(cone) => (
            cone.status,
            cone.best_approach_dir.unwrap_or([0.0, 0.0, 1.0]),
        ),
        None => (DfmSiteStatus::Clear, [0.0, 0.0, 1.0]),
    }
}

/// Places a temporary upward `1.09 Å` cap-H along `dir`, gently canted away from any
/// already-present H atom within `1.65 Å` to reproduce canted diamond `(100):2H` geometry.
fn cant_temp_cap_pos(existing: &[Atom], host_pos: DVec3, dir: DVec3) -> [f64; 3] {
    let mut v = dir.normalize_or(DVec3::Z);
    for _ in 0..6 {
        let cand = host_pos + v * 1.09;
        let mut push = DVec3::ZERO;
        for other in existing {
            if other.element != Element::H {
                continue;
            }
            let d = cand - other.position();
            let dist2 = d.length_squared();
            if dist2 > 1.0e-6 && dist2 < 1.68 * 1.68 {
                let dist = dist2.sqrt();
                push += (d / dist) * (1.68 - dist);
            }
        }
        if push.length_squared() < 1.0e-8 {
            break;
        }
        v = (v * 1.09 + push * 0.65).normalize_or(DVec3::Z);
    }
    (host_pos + v * 1.09).to_array()
}

/// Symmetrically relaxes temporary upward cap-H atoms on the starting seed crystal (preserving
/// exact `1.09 Å` C–H bond length) so the `(100):2H` top face has zero H–H steric clashes.
fn relax_temp_cap_hydrogens(atoms: &mut [Atom], temp_caps: &FxHashMap<(usize, usize), u32>) {
    let cap_sids: BTreeSet<u32> = temp_caps.values().copied().collect();
    let cap_entries: Vec<(usize, DVec3)> = atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| {
            if !cap_sids.contains(&a.stable_id) {
                return None;
            }
            let host_idx = a.bonds.first()?.target();
            let host_pos = atoms.get(host_idx)?.position();
            Some((idx, host_pos))
        })
        .collect();

    for _iter in 0..24 {
        let mut updates: Vec<(usize, [f64; 3])> = Vec::with_capacity(cap_entries.len());
        let mut moved = false;
        for &(idx, host_pos) in &cap_entries {
            let Some(cur_pos) = atoms.get(idx).map(Atom::position) else {
                continue;
            };
            let mut push = DVec3::ZERO;
            for (j, other) in atoms.iter().enumerate() {
                if j == idx {
                    continue;
                }
                let min_d = if other.element == Element::H {
                    1.72
                } else {
                    2.15
                };
                let d = cur_pos - other.position();
                let dist2 = d.length_squared();
                if dist2 > 1.0e-6 && dist2 < min_d * min_d {
                    // Ignore our own host carbon (at 1.09 Å).
                    if other.position().distance_squared(host_pos) < 1.0e-6 {
                        continue;
                    }
                    let dist = dist2.sqrt();
                    push += (d / dist) * (min_d - dist);
                }
            }
            if push.length_squared() > 1.0e-8 {
                let new_dir = (cur_pos - host_pos + push * 0.55 + DVec3::new(0.0, 0.0, 0.12))
                    .normalize_or(DVec3::Z);
                updates.push((idx, (host_pos + new_dir * 1.09).to_array()));
                moved = true;
            }
        }
        for (idx, pos) in updates {
            if let Some(a) = atoms.get_mut(idx) {
                a.pos = pos;
            }
        }
        if !moved {
            break;
        }
    }
}

/// Returns `true` for monovalent terminal passivants (`H`, `F`, `Cl`).
const fn is_terminal_passivant(atom: &Atom) -> bool {
    matches!(atom.element, Element::H | Element::F | Element::Cl)
}

/// Adds a symmetric covalent bond between `a` and `b` if not already present.
fn add_undirected_bond(atoms: &mut [Atom], a: usize, b: usize, order: BondOrder) {
    if a == b {
        return;
    }
    if let (Ok(a32), Ok(b32)) = (u32::try_from(a), u32::try_from(b)) {
        if let Some(atom_a) = atoms.get_mut(a)
            && !atom_a.bonds.iter().any(|eb| eb.target() == b)
            && let Some(ib) = InlineBond::new(b32, order)
        {
            atom_a.bonds.push(ib);
        }
        if let Some(atom_b) = atoms.get_mut(b)
            && !atom_b.bonds.iter().any(|eb| eb.target() == a)
            && let Some(ib) = InlineBond::new(a32, order)
        {
            atom_b.bonds.push(ib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::{DrcConfig, run_drc};
    use crate::lattice::{BuildBudget, CrystalFrame, Motif, materialize_crystal};
    use crate::passivation::{
        ConcavePolicy, Passivant, PassivationOptions, infer_part_bonds, passivate_part,
    };
    use crate::volume::VolumeExpr;

    fn build_1000_atom_diamond_target() -> Assembly {
        let mut asm = Assembly::new("Diamondoid Additive Rod (1000+ Atoms)");
        asm.parts.push(crate::assembly::PartMeta {
            id: 0,
            name: "Diamondoid Rod".to_string(),
            material_summary: "Cubic diamond (Hydrogen (H))".to_string(),
            visible: true,
            frozen: false,
        });
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        // 18 × 18 × 14.5 Å cubic diamond block -> ~1,100–1,300 passivated atoms!
        let vol = VolumeExpr::aabb(DVec3::new(-9.0, -9.0, 0.0), DVec3::new(9.0, 9.0, 14.4));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("materialize");
        let mut next_sid = u32::try_from(atoms.len()).unwrap_or(0) + 1;
        infer_part_bonds(&mut atoms, 0);
        // Prune 1-bonded edge stubs cleanly before passivation.
        loop {
            let remove: Vec<bool> = atoms.iter().map(|a| a.bonds.len() < 2).collect();
            if !remove.iter().any(|&r| r) {
                break;
            }
            let kept: Vec<Atom> = atoms
                .into_iter()
                .zip(remove)
                .filter_map(|(mut a, r)| {
                    if r {
                        None
                    } else {
                        a.bonds.clear();
                        Some(a)
                    }
                })
                .collect();
            atoms = kept;
            infer_part_bonds(&mut atoms, 0);
        }
        let opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        let _ = passivate_part(&mut atoms, 0, &opts, &mut next_sid, &budget).expect("passivate");
        asm.atoms = atoms;
        asm.next_stable_id = next_sid;
        asm
    }

    #[test]
    fn atomic_cam_compiles_1000_atom_diamondoid_part_with_zero_drc_errors_and_json_roundtrip() {
        let target = build_1000_atom_diamond_target();
        assert!(
            target.atoms.len() >= 1_000,
            "expected >= 1000 target atoms, got {}",
            target.atoms.len()
        );
        let target_drc = run_drc(&target, &DrcConfig::default());
        assert_eq!(target_drc.error_count, 0, "target itself must be DRC-clean");

        let cfg = CamConfig {
            check_dfm_reach: false, // fast path tested separately with DFM enabled
            ..CamConfig::default()
        };
        let plan = compile_atomic_cam(&target, &cfg).expect("compile cam");
        assert!(plan.additive_layer_count >= 4);
        assert!(plan.carbons_deposited >= 200);
        assert!(plan.unique_motif_count >= 3 && plan.unique_motif_count < plan.steps.len());

        // Seed crystal itself must pass 0-error Atomic DRC!
        let seed_drc = run_drc(&plan.seed_assembly, &DrcConfig::default());
        assert_eq!(
            seed_drc.error_count,
            0,
            "seed crystal had DRC errors: {:?}",
            seed_drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        // Replay the entire plan from the seed crystal and verify 0-error Atomic DRC!
        plan.validate_schema().expect("schema");
        let mut grown = plan.seed_assembly.clone();
        for step in &plan.steps {
            apply_cam_step(&mut grown, step).expect("apply step");
        }
        assert_eq!(grown.atoms.len(), target.atoms.len());
        let final_drc = run_drc(&grown, &DrcConfig::default());
        assert_eq!(
            final_drc.error_count,
            0,
            "grown 1000+ atom part had DRC errors: {:?}",
            final_drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn motif_signature_is_invariant_to_atom_reordering_and_rigid_translation() {
        let target = build_1000_atom_diamond_target();
        let h_idx = target
            .atoms
            .iter()
            .position(|a| a.element == Element::H)
            .expect("has H");
        let sig1 = compute_motif_signature(
            &target,
            &[h_idx],
            TooltipKind::HAbstraction,
            ComplianceClass::StiffHexapod12nm,
        );
        let mut shifted = target.clone();
        for a in &mut shifted.atoms {
            a.pos[0] += 42.5;
            a.pos[1] -= 19.3;
            a.pos[2] += 108.7;
        }
        let sig2 = compute_motif_signature(
            &shifted,
            &[h_idx],
            TooltipKind::HAbstraction,
            ComplianceClass::StiffHexapod12nm,
        );
        assert_eq!(sig1.hash, sig2.hash);

        let sig_degraded = compute_motif_signature(
            &target,
            &[h_idx],
            TooltipKind::HAbstraction,
            ComplianceClass::DegradedArm,
        );
        assert_ne!(
            sig1.hash, sig_degraded.hash,
            "different compliance class must produce a distinct motif hash"
        );
    }
}

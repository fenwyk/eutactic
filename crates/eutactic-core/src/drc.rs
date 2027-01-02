//! Deterministic Atomic Design Rule Check (DRC) engine, inter-part clearance auditing,
//! and dynamic swept-envelope motion-cycle collision verification.

use std::collections::BTreeMap;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::element::{AtomFlags, BondOrder};
use crate::lattice::RigidTransform;
use crate::spatial::SpatialHash;
use crate::volume::Aabb;

/// Severity of an Atomic DRC finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DrcSeverity {
    /// Physically invalid or certain to fail in simulation (red).
    Error,
    /// High mechanical stress, drag, or borderline clearance (amber).
    Warning,
    /// Informational design note (neutral/slate).
    Advisory,
}

impl DrcSeverity {
    /// Plain-language severity label for UI tables and CLI output.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Error => "Error",
            Self::Warning => "Warning",
            Self::Advisory => "Advisory",
        }
    }
}

/// Structured Atomic DRC rule identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrcRule {
    /// Non-active-site atom has unsatisfied covalent valence.
    DanglingValence,
    /// Atom exceeds its maximum covalent valence.
    OverCoordinated,
    /// Non-bonded atoms in the same part are sterically overlapping.
    IntraPartStericClash,
    /// Atoms on distinct subassemblies are closer than `2.4 Å` (`0.24 nm`).
    InterPartHardClash,
    /// Atoms on distinct subassemblies sit in the `2.4–3.1 Å` high-drag band.
    InterPartHighDrag,
    /// Two subassemblies have minimum clearance above `4.5 Å` (loose backlash).
    SlidingClearanceLoose,
    /// Two bare active sites on distinct parts are within `4.5 Å` (cold-weld risk).
    ColdWeldHazard,
    /// Covalent bond stretched or compressed by more than `10%`.
    BondLengthStrain,
    /// Covalent bond angle deviated by more than `15°` from ideal hybridization.
    BondAngleStrain,
    /// Atom participates in a 3- or 4-membered strained covalent ring.
    SmallRingStrain,
}

impl DrcRule {
    /// Plain-language rule title (never leaks Rust identifiers to users).
    #[must_use]
    pub const fn display_title(self) -> &'static str {
        match self {
            Self::DanglingValence => "Unsatisfied valence",
            Self::OverCoordinated => "Over-coordinated atom",
            Self::IntraPartStericClash => "Internal steric clash",
            Self::InterPartHardClash => "Inter-part clash",
            Self::InterPartHighDrag => "Tight sliding clearance",
            Self::SlidingClearanceLoose => "Loose sliding clearance",
            Self::ColdWeldHazard => "Cold-welding hazard",
            Self::BondLengthStrain => "Strained bond length",
            Self::BondAngleStrain => "Strained bond angle",
            Self::SmallRingStrain => "Small strained ring",
        }
    }
}

/// Single actionable Atomic DRC diagnostic finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrcFinding {
    /// Rule category.
    pub rule: DrcRule,
    /// Finding severity.
    pub severity: DrcSeverity,
    /// Primary atom index in [`Assembly::atoms`].
    pub primary_atom: usize,
    /// Optional secondary atom index (for pairwise clashes or strained bonds).
    pub secondary_atom: Option<usize>,
    /// World-space focus point (`Å`) used by "click finding to frame in 3D".
    pub focus_pos: [f64; 3],
    /// Plain-language summary suitable for UI rows and tooltips.
    pub summary: String,
    /// Plain-language suggested remediation.
    pub remediation: String,
}

/// Complete Atomic DRC audit report and per-atom inter-part clearance map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrcReport {
    /// Findings sorted by severity (`Error` first), then rule and atom index.
    pub findings: Vec<DrcFinding>,
    /// Total error count.
    pub error_count: usize,
    /// Total warning count.
    pub warning_count: usize,
    /// Total advisory count.
    pub advisory_count: usize,
    /// Minimum inter-part atom-to-atom distance in Ångströms (`None` for single-part assemblies).
    pub min_inter_part_clearance_angstrom: Option<f64>,
    /// Per-atom nearest inter-part distance in Ångströms (`f32::INFINITY` if no other part within scan range).
    #[serde(with = "serde_vec_f32_inf")]
    pub per_atom_clearance_angstrom: Vec<f32>,
}

mod serde_vec_f32_inf {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(vals: &[f32], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(vals.len()))?;
        for &v in vals {
            let opt = v.is_finite().then_some(v);
            seq.serialize_element(&opt)?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opts: Vec<Option<f32>> = Vec::deserialize(deserializer)?;
        Ok(opts
            .into_iter()
            .map(|o| o.unwrap_or(f32::INFINITY))
            .collect())
    }
}

impl DrcReport {
    /// Returns `true` when zero errors were detected.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.error_count == 0
    }
}

/// Configuration thresholds for [`run_drc`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrcConfig {
    /// Maximum findings recorded per rule so huge broken scenes stay responsive.
    pub max_findings_per_rule: usize,
    /// Inter-part hard clash threshold in Ångströms (default `2.4 Å` = `0.24 nm`).
    pub hard_clash_angstrom: f64,
    /// Inter-part high-drag warning threshold in Ångströms (default `3.1 Å` = `0.31 nm`).
    pub high_drag_angstrom: f64,
    /// Sliding clearance loose advisory threshold in Ångströms (default `4.5 Å` = `0.45 nm`).
    pub loose_clearance_angstrom: f64,
    /// Cold-welding radical proximity threshold in Ångströms (default `4.5 Å`).
    pub cold_weld_angstrom: f64,
}

impl Default for DrcConfig {
    fn default() -> Self {
        Self {
            max_findings_per_rule: 64,
            hard_clash_angstrom: 2.40,
            high_drag_angstrom: 3.10,
            loose_clearance_angstrom: 4.50,
            cold_weld_angstrom: 4.50,
        }
    }
}

/// Runs all 10 Atomic DRC checks on `assembly` at its current kinematic mate pose.
#[must_use]
pub fn run_drc(assembly: &Assembly, config: &DrcConfig) -> DrcReport {
    let n = assembly.atoms.len();
    let positions = assembly.posed_positions();
    let mut findings: Vec<DrcFinding> = Vec::new();
    let mut rule_counts = [0usize; 10];
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut advisory_count = 0usize;
    let mut push_finding =
        |rule: DrcRule, severity: DrcSeverity, build: &mut dyn FnMut() -> DrcFinding| {
            match severity {
                DrcSeverity::Error => error_count += 1,
                DrcSeverity::Warning => warning_count += 1,
                DrcSeverity::Advisory => advisory_count += 1,
            }
            let slot = rule_slot(rule);
            if let Some(c) = rule_counts.get_mut(slot)
                && *c < config.max_findings_per_rule
            {
                *c += 1;
                findings.push(build());
            }
        };

    // Build spatial hash at 5.0 Å cell size to serve clash, clearance, and cold-weld queries.
    let mut grid = SpatialHash::with_capacity(5.0, n / 4 + 1);
    for (idx, &p) in positions.iter().enumerate() {
        grid.insert(idx, p);
    }

    let mut per_atom_clearance = vec![f32::INFINITY; n];
    let mut min_inter_part: Option<f64> = None;

    for (i, atom) in assembly.atoms.iter().enumerate() {
        let Some(&pi) = positions.get(i) else {
            continue;
        };

        // 1 & 2: Valence checks
        let bc = atom.bond_count();
        let target = atom.target_valence();
        if bc < target && !atom.flags.contains(AtomFlags::ACTIVE_SITE) {
            let missing = target - bc;
            push_finding(DrcRule::DanglingValence, DrcSeverity::Error, &mut || {
                DrcFinding {
                    rule: DrcRule::DanglingValence,
                    severity: DrcSeverity::Error,
                    primary_atom: i,
                    secondary_atom: None,
                    focus_pos: [pi.x, pi.y, pi.z],
                    summary: format!(
                        "{} atom in {} has {} unsatisfied covalent {}",
                        atom.element.display_name(),
                        assembly.part_name(atom.part_id),
                        missing,
                        if missing == 1 { "bond" } else { "bonds" }
                    ),
                    remediation: "Enable surface passivation or mark this site as an active site."
                        .to_string(),
                }
            });
        } else if bc > target {
            push_finding(DrcRule::OverCoordinated, DrcSeverity::Error, &mut || {
                DrcFinding {
                    rule: DrcRule::OverCoordinated,
                    severity: DrcSeverity::Error,
                    primary_atom: i,
                    secondary_atom: None,
                    focus_pos: [pi.x, pi.y, pi.z],
                    summary: format!(
                        "{} atom in {} has {} bonds (maximum {})",
                        atom.element.display_name(),
                        assembly.part_name(atom.part_id),
                        bc,
                        target
                    ),
                    remediation: "Check overlapping crystal cuts or duplicate motif sites."
                        .to_string(),
                }
            });
        }

        // 8: Bond-length strain (i < j avoids double reporting)
        for bond in &atom.bonds {
            let j = bond.target();
            if j <= i {
                continue;
            }
            if let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) {
                let eq = eq_bond_length(atom.element, aj.element, bond.order());
                let dist = pi.distance(pj);
                let rel_err = (dist - eq).abs() / eq;
                if rel_err > 0.10 {
                    let mid = (pi + pj) * 0.5;
                    push_finding(DrcRule::BondLengthStrain, DrcSeverity::Warning, &mut || {
                        DrcFinding {
                            rule: DrcRule::BondLengthStrain,
                            severity: DrcSeverity::Warning,
                            primary_atom: i,
                            secondary_atom: Some(j),
                            focus_pos: [mid.x, mid.y, mid.z],
                            summary: format!(
                                "{}–{} bond is {:.2} Å ({:.0}% from {:.2} Å equilibrium)",
                                atom.element.symbol(),
                                aj.element.symbol(),
                                dist,
                                rel_err * 100.0,
                                eq
                            ),
                            remediation: "Adjust lattice alignment or relax the assembly."
                                .to_string(),
                        }
                    });
                }
            }
        }

        // 9: Bond-angle strain
        if let Some(ideal_deg) = atom.hybridization.ideal_angle_deg()
            && !atom.flags.contains(AtomFlags::RECONSTRUCTED)
            && bc >= 2
        {
            'angle_check: for a_idx in 0..bc {
                let Some(ba) = atom.bonds.get(a_idx) else {
                    continue;
                };
                let Some(&pa) = positions.get(ba.target()) else {
                    continue;
                };
                let va = (pa - pi).normalize_or(DVec3::X);
                for b_idx in (a_idx + 1)..bc {
                    let Some(bb) = atom.bonds.get(b_idx) else {
                        continue;
                    };
                    let Some(&pb) = positions.get(bb.target()) else {
                        continue;
                    };
                    let vb = (pb - pi).normalize_or(DVec3::Y);
                    let ang_deg = va.dot(vb).clamp(-1.0, 1.0).acos().to_degrees();
                    if (ang_deg - ideal_deg).abs() > 15.0 {
                        push_finding(DrcRule::BondAngleStrain, DrcSeverity::Warning, &mut || {
                            DrcFinding {
                                rule: DrcRule::BondAngleStrain,
                                severity: DrcSeverity::Warning,
                                primary_atom: i,
                                secondary_atom: Some(ba.target()),
                                focus_pos: [pi.x, pi.y, pi.z],
                                summary: format!(
                                    "Bond angle {:.1}° deviates from ideal {:.1}° at {} atom",
                                    ang_deg,
                                    ideal_deg,
                                    atom.element.display_name()
                                ),
                                remediation:
                                    "Relax geometry or relieve curvature with a topological defect."
                                        .to_string(),
                            }
                        });
                        break 'angle_check;
                    }
                }
            }
        }

        // 10: 3- and 4-membered small ring detection (skip reconstructed dimers)
        if !atom.flags.contains(AtomFlags::RECONSTRUCTED) && bc >= 2 {
            let mut has_small_ring = false;
            'ring_search: for a_idx in 0..bc {
                let Some(n1) = atom.bonds.get(a_idx).map(|b| b.target()) else {
                    continue;
                };
                for b_idx in (a_idx + 1)..bc {
                    let Some(n2) = atom.bonds.get(b_idx).map(|b| b.target()) else {
                        continue;
                    };
                    if let Some(a1) = assembly.atoms.get(n1) {
                        if a1.is_bonded_to(n2) {
                            has_small_ring = true;
                            break 'ring_search;
                        }
                        for b2 in &a1.bonds {
                            let m = b2.target();
                            if m != i
                                && let Some(am) = assembly.atoms.get(m)
                                && am.is_bonded_to(n2)
                            {
                                has_small_ring = true;
                                break 'ring_search;
                            }
                        }
                    }
                }
            }
            if has_small_ring {
                push_finding(DrcRule::SmallRingStrain, DrcSeverity::Advisory, &mut || {
                    DrcFinding {
                        rule: DrcRule::SmallRingStrain,
                        severity: DrcSeverity::Advisory,
                        primary_atom: i,
                        secondary_atom: None,
                        focus_pos: [pi.x, pi.y, pi.z],
                        summary: format!(
                            "{} atom participates in a strained 3- or 4-membered ring",
                            atom.element.display_name()
                        ),
                        remediation: "Verify ring stability under thermal MD if unintentional."
                            .to_string(),
                    }
                });
            }
        }

        // 3, 4, 5, 7: Pairwise steric clash, inter-part clearance, and cold-weld checks
        let scan_r = config
            .loose_clearance_angstrom
            .max(config.cold_weld_angstrom)
            .max(5.5);
        grid.for_each_in_radius(pi, scan_r, |j| {
            if j <= i {
                return;
            }
            let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) else {
                return;
            };
            let dist = pi.distance(pj);

            if atom.part_id == aj.part_id {
                // Skip 1-2 bonded and 1-3 geminal pairs.
                if atom.is_bonded_to(j) || shares_common_neighbor(atom, aj) {
                    return;
                }
                let min_allowed =
                    0.55 * (atom.element.vdw_radius_angstrom() + aj.element.vdw_radius_angstrom());
                if dist < min_allowed {
                    let mid = (pi + pj) * 0.5;
                    push_finding(
                        DrcRule::IntraPartStericClash,
                        DrcSeverity::Error,
                        &mut || DrcFinding {
                            rule: DrcRule::IntraPartStericClash,
                            severity: DrcSeverity::Error,
                            primary_atom: i,
                            secondary_atom: Some(j),
                            focus_pos: [mid.x, mid.y, mid.z],
                            summary: format!(
                                "Internal steric clash ({:.2} nm) between {} and {} in {}",
                                dist * 0.1,
                                atom.element.symbol(),
                                aj.element.symbol(),
                                assembly.part_name(atom.part_id)
                            ),
                            remediation:
                                "Enable concave-corner bridging or diamond (100) 2×1 dimer reconstruction."
                                    .to_string(),
                        },
                    );
                }
            } else {
                // Inter-part clearance tracking
                #[allow(clippy::cast_possible_truncation)]
                let d_f32 = dist as f32;
                if let Some(ci) = per_atom_clearance.get_mut(i)
                    && d_f32 < *ci
                {
                    *ci = d_f32;
                }
                if let Some(cj) = per_atom_clearance.get_mut(j)
                    && d_f32 < *cj
                {
                    *cj = d_f32;
                }
                min_inter_part = Some(match min_inter_part {
                    Some(prev) => prev.min(dist),
                    None => dist,
                });

                // Scale inter-part clash/drag cutoffs by the element pair's vdW contact sum
                // relative to C–C (3.40 Å) so normal H–H bearing contacts (~2.1–2.4 Å) are not
                // falsely flagged as hard clashes while C–C retains exact configured thresholds.
                let pair_scale = ((atom.element.vdw_radius_angstrom()
                    + aj.element.vdw_radius_angstrom())
                    / 3.40)
                    .clamp(0.65, 1.35);
                let pair_hard_clash = config.hard_clash_angstrom * pair_scale;
                let pair_high_drag = config.high_drag_angstrom * pair_scale;

                let mid = (pi + pj) * 0.5;
                if atom.flags.contains(AtomFlags::ACTIVE_SITE)
                    && aj.flags.contains(AtomFlags::ACTIVE_SITE)
                    && dist < config.cold_weld_angstrom
                {
                    push_finding(DrcRule::ColdWeldHazard, DrcSeverity::Error, &mut || {
                        DrcFinding {
                            rule: DrcRule::ColdWeldHazard,
                            severity: DrcSeverity::Error,
                            primary_atom: i,
                            secondary_atom: Some(j),
                            focus_pos: [mid.x, mid.y, mid.z],
                            summary: format!(
                                "Bare active sites on {} and {} are within {:.2} nm (cold-weld risk)",
                                assembly.part_name(atom.part_id),
                                assembly.part_name(aj.part_id),
                                dist * 0.1
                            ),
                            remediation: "Passivate at least one opposing sliding surface."
                                .to_string(),
                        }
                    });
                } else if dist < pair_hard_clash {
                    push_finding(DrcRule::InterPartHardClash, DrcSeverity::Error, &mut || {
                        DrcFinding {
                            rule: DrcRule::InterPartHardClash,
                            severity: DrcSeverity::Error,
                            primary_atom: i,
                            secondary_atom: Some(j),
                            focus_pos: [mid.x, mid.y, mid.z],
                            summary: format!(
                                "Inter-part clash ({:.2} nm, {}–{}) between {} and {}",
                                dist * 0.1,
                                atom.element.symbol(),
                                aj.element.symbol(),
                                assembly.part_name(atom.part_id),
                                assembly.part_name(aj.part_id)
                            ),
                            remediation:
                                "Increase radial or axial clearance toward the 0.32–0.38 nm sliding band."
                                    .to_string(),
                        }
                    });
                } else if dist < pair_high_drag {
                    push_finding(DrcRule::InterPartHighDrag, DrcSeverity::Warning, &mut || {
                        DrcFinding {
                            rule: DrcRule::InterPartHighDrag,
                            severity: DrcSeverity::Warning,
                            primary_atom: i,
                            secondary_atom: Some(j),
                            focus_pos: [mid.x, mid.y, mid.z],
                            summary: format!(
                                "Tight sliding clearance ({:.2} nm, {}–{}) between {} and {}",
                                dist * 0.1,
                                atom.element.symbol(),
                                aj.element.symbol(),
                                assembly.part_name(atom.part_id),
                                assembly.part_name(aj.part_id)
                            ),
                            remediation:
                                "Widen gap slightly (target 0.32–0.38 nm) to reduce steric drag."
                                    .to_string(),
                        }
                    });
                }
            }
        });
    }

    // 6: Loose sliding clearance check when multiple populated parts are present.
    if assembly.parts.len() > 1 {
        let populated_parts = assembly
            .parts
            .iter()
            .filter(|p| assembly.atoms.iter().any(|a| a.part_id == p.id))
            .count();
        if populated_parts > 1 {
            let center = assembly
                .posed_bounds()
                .map_or(DVec3::ZERO, |bb| bb.center());
            match min_inter_part {
                Some(min_gap) if min_gap > config.loose_clearance_angstrom => {
                    push_finding(
                        DrcRule::SlidingClearanceLoose,
                        DrcSeverity::Advisory,
                        &mut || DrcFinding {
                            rule: DrcRule::SlidingClearanceLoose,
                            severity: DrcSeverity::Advisory,
                            primary_atom: 0,
                            secondary_atom: None,
                            focus_pos: [center.x, center.y, center.z],
                            summary: format!(
                                "Minimum inter-part gap is {:.2} nm (above {:.2} nm backlash threshold)",
                                min_gap * 0.1,
                                config.loose_clearance_angstrom * 0.1
                            ),
                            remediation:
                                "Tighten clearance toward 0.32–0.38 nm for stiffer radial guidance."
                                    .to_string(),
                        },
                    );
                }
                None => {
                    let scan_r = config
                        .loose_clearance_angstrom
                        .max(config.cold_weld_angstrom)
                        .max(5.5);
                    push_finding(
                        DrcRule::SlidingClearanceLoose,
                        DrcSeverity::Advisory,
                        &mut || DrcFinding {
                            rule: DrcRule::SlidingClearanceLoose,
                            severity: DrcSeverity::Advisory,
                            primary_atom: 0,
                            secondary_atom: None,
                            focus_pos: [center.x, center.y, center.z],
                            summary: format!(
                                "Minimum inter-part gap exceeds {:.2} nm (above {:.2} nm backlash threshold)",
                                scan_r * 0.1,
                                config.loose_clearance_angstrom * 0.1
                            ),
                            remediation:
                                "Tighten clearance toward 0.32–0.38 nm for stiffer radial guidance."
                                    .to_string(),
                        },
                    );
                }
                _ => {}
            }
        }
    }

    findings.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then(rule_slot(a.rule).cmp(&rule_slot(b.rule)))
            .then(a.primary_atom.cmp(&b.primary_atom))
    });

    DrcReport {
        findings,
        error_count,
        warning_count,
        advisory_count,
        min_inter_part_clearance_angstrom: min_inter_part,
        per_atom_clearance_angstrom: per_atom_clearance,
    }
}

const fn rule_slot(rule: DrcRule) -> usize {
    match rule {
        DrcRule::DanglingValence => 0,
        DrcRule::OverCoordinated => 1,
        DrcRule::IntraPartStericClash => 2,
        DrcRule::InterPartHardClash => 3,
        DrcRule::InterPartHighDrag => 4,
        DrcRule::SlidingClearanceLoose => 5,
        DrcRule::ColdWeldHazard => 6,
        DrcRule::BondLengthStrain => 7,
        DrcRule::BondAngleStrain => 8,
        DrcRule::SmallRingStrain => 9,
    }
}

fn shares_common_neighbor(a: &crate::element::Atom, b: &crate::element::Atom) -> bool {
    a.bonds
        .iter()
        .any(|ba| b.bonds.iter().any(|bb| ba.target() == bb.target()))
}

fn eq_bond_length(a: crate::element::Element, b: crate::element::Element, order: BondOrder) -> f64 {
    let base = a.covalent_radius_angstrom() + b.covalent_radius_angstrom();
    match order {
        BondOrder::Aromatic => base * 0.92,
        BondOrder::Double => base * 0.87,
        BondOrder::Triple => base * 0.78,
        BondOrder::Reconstructed => base * 1.05,
        BondOrder::Single => base,
    }
}

/// Single rigid-body pose snapshot for [`SweptPoseSource::PartTransforms`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweptPartTransformFrame {
    /// Zero-based frame index in the sampled motion sequence.
    pub frame_index: usize,
    /// Plain-language pose label (e.g. `"t = 12.50 ps"` or `"Angle 135°"`).
    pub pose_label: String,
    /// Per-part world rigid transforms indexed by `part_id` (Ångströms).
    pub part_transforms: Vec<RigidTransform>,
}

/// Single explicit atomic coordinate snapshot for [`SweptPoseSource::ExplicitPositions`].
#[derive(Debug, Clone, PartialEq)]
pub struct SweptPositionFrame {
    /// Zero-based frame index in the sampled trajectory or CAM plan.
    pub frame_index: usize,
    /// Plain-language pose label (e.g. `"Frame 14"` or `"Step 42"`).
    pub pose_label: String,
    /// World-space positions for every atom in [`Assembly::atoms`] (Ångströms).
    pub positions: Vec<DVec3>,
}

/// Motion-cycle pose source evaluated by [`run_swept_drc`].
#[derive(Debug, Clone)]
pub enum SweptPoseSource<'a> {
    /// Uniform sweep of `assembly.mates[mate_idx]` across its `[min, max]` range (propagating couplings).
    MateSweep {
        /// Index into [`Assembly::mates`].
        mate_idx: usize,
        /// Number of pose samples across `[min, max]` (clamped to `>= 2`).
        samples: usize,
    },
    /// Sequence of per-part rigid-body transform snapshots (e.g. from `MultibodySimulation` or Stewart IK).
    PartTransforms {
        /// Human-readable source label (e.g. `"Multibody rollout (2,000 steps)"`).
        source_label: String,
        /// Sampled per-part rigid transform frames.
        frames: &'a [SweptPartTransformFrame],
    },
    /// Sequence of explicit per-atom coordinate frames (e.g. from `Trajectory` or `AtomicCamPlan`).
    ExplicitPositions {
        /// Human-readable source label (e.g. `"Trajectory playback"`).
        source_label: String,
        /// Sampled per-atom coordinate frames.
        frames: &'a [SweptPositionFrame],
    },
}

/// Worst-case dynamic inter-part clearance summary for a distinct pair of subassemblies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartPairClearance {
    /// Smaller part ID in the pair.
    pub part_a: u16,
    /// Larger part ID in the pair.
    pub part_b: u16,
    /// Plain-language name of `part_a`.
    pub part_a_name: String,
    /// Plain-language name of `part_b`.
    pub part_b_name: String,
    /// Minimum atom-to-atom clearance observed across the entire motion envelope (`Å`).
    pub min_clearance_angstrom: f64,
    /// Frame index at which `min_clearance_angstrom` occurred.
    pub worst_frame_index: usize,
    /// Plain-language pose label at which `min_clearance_angstrom` occurred.
    pub worst_pose_label: String,
    /// Atom index on `part_a` at closest approach.
    pub atom_a: usize,
    /// Atom index on `part_b` at closest approach.
    pub atom_b: usize,
    /// World-space midpoint between `atom_a` and `atom_b` at closest approach (`Å`).
    pub focus_pos: [f64; 3],
    /// Number of sampled frames where this pair had a hard clash or cold-weld error.
    pub clash_frames: usize,
    /// Number of sampled frames where this pair entered the high-drag tight-clearance band.
    pub tight_frames: usize,
}

/// Actionable dynamic collision or tight-clearance finding detected along a motion envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweptDrcFinding {
    /// DRC rule violated (`InterPartHardClash`, `InterPartHighDrag`, or `ColdWeldHazard`).
    pub rule: DrcRule,
    /// Finding severity (`Error` or `Warning`).
    pub severity: DrcSeverity,
    /// Frame index where the worst violation for this part pair occurred.
    pub frame_index: usize,
    /// Plain-language pose label at `frame_index`.
    pub pose_label: String,
    /// Primary atom index in [`Assembly::atoms`].
    pub primary_atom: usize,
    /// Secondary atom index in [`Assembly::atoms`].
    pub secondary_atom: usize,
    /// Inter-part distance at this finding (`Å`).
    pub clearance_angstrom: f64,
    /// World-space focus point (`Å`) for jump-to-finding camera framing.
    pub focus_pos: [f64; 3],
    /// Optional per-part rigid transforms at this finding's pose (for direct 3D jump-to-frame).
    pub part_transforms: Option<Vec<RigidTransform>>,
    /// Optional `(mate_idx, scalar_value)` for direct mate jump-to-frame.
    pub mate_value: Option<(usize, f64)>,
    /// Plain-language diagnostic summary.
    pub summary: String,
    /// Plain-language remediation guidance.
    pub remediation: String,
}

/// Complete dynamic swept-envelope collision & clearance audit report returned by [`run_swept_drc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweptDrcReport {
    /// Plain-language description of the evaluated motion envelope.
    pub source_label: String,
    /// Total number of poses sampled across the motion cycle.
    pub sample_count: usize,
    /// Global minimum inter-part atom-to-atom clearance across all sampled poses (`Å`).
    pub worst_clearance_angstrom: Option<f64>,
    /// Frame index at which `worst_clearance_angstrom` occurred.
    pub worst_frame_index: Option<usize>,
    /// Plain-language label of the worst-clearance pose.
    pub worst_pose_label: Option<String>,
    /// Total hard-clash and cold-weld error pairs observed across the motion envelope.
    pub error_count: usize,
    /// Total tight-clearance high-drag warning pairs observed across the motion envelope.
    pub warning_count: usize,
    /// Number of sampled frames containing at least one hard clash or cold-weld error.
    pub clash_frame_count: usize,
    /// Per-part-pair dynamic minimum clearance table, sorted ascending by `min_clearance_angstrom`.
    pub part_pair_clearances: Vec<PartPairClearance>,
    /// Worst-per-part-pair dynamic findings sorted by severity (`Error` first), then smallest clearance.
    pub findings: Vec<SweptDrcFinding>,
    /// Per-part rigid transforms of the globally worst-clearance pose (when transform-driven).
    pub worst_part_transforms: Option<Vec<RigidTransform>>,
    /// `(mate_idx, scalar_value)` of the globally worst-clearance pose (when mate-sweep-driven).
    pub worst_mate_value: Option<(usize, f64)>,
}

impl SweptDrcReport {
    /// Returns `true` when zero hard clashes or cold-weld errors occurred across the entire envelope.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.error_count == 0
    }
}

/// Evaluates dynamic inter-part clearances, steric clashes, and cold-weld hazards across a
/// sampled motion envelope (mate sweep, multibody rollout, or explicit trajectory frames).
#[must_use]
pub fn run_swept_drc(
    assembly: &Assembly,
    source: &SweptPoseSource<'_>,
    config: &DrcConfig,
) -> SweptDrcReport {
    let n = assembly.atoms.len();
    let max_part_id = assembly
        .parts
        .iter()
        .map(|p| usize::from(p.id) + 1)
        .max()
        .unwrap_or(1)
        .max(
            assembly
                .atoms
                .iter()
                .map(|a| usize::from(a.part_id) + 1)
                .max()
                .unwrap_or(1),
        );

    // Precompute per-part rest-pose local AABBs once so non-overlapping part pairs are skipped in O(P²).
    let mut part_local_aabbs: Vec<Option<Aabb>> = vec![None; max_part_id];
    for atom in &assembly.atoms {
        let pid = usize::from(atom.part_id);
        let p = atom.position();
        if let Some(slot) = part_local_aabbs.get_mut(pid) {
            *slot = Some(match *slot {
                Some(bb) => Aabb::new(bb.min.min(p), bb.max.max(p)),
                None => Aabb::new(p, p),
            });
        }
    }

    let scan_r = config
        .loose_clearance_angstrom
        .max(config.cold_weld_angstrom)
        .max(5.5);

    struct PairAccum {
        min_dist: f64,
        worst_frame_index: usize,
        worst_pose_label: String,
        atom_a: usize,
        atom_b: usize,
        focus_pos: [f64; 3],
        clash_frames: usize,
        tight_frames: usize,
        worst_finding: Option<SweptDrcFinding>,
    }

    let mut pair_map: BTreeMap<(u16, u16), PairAccum> = BTreeMap::new();
    let mut total_errors = 0usize;
    let mut total_warnings = 0usize;
    let mut clash_frame_count = 0usize;
    let mut worst_clearance: Option<f64> = None;
    let mut worst_frame_index: Option<usize> = None;
    let mut worst_pose_label: Option<String> = None;
    let mut worst_part_transforms: Option<Vec<RigidTransform>> = None;
    let mut worst_mate_value: Option<(usize, f64)> = None;

    let mut pos_scratch: Vec<DVec3> = vec![DVec3::ZERO; n];

    let mut evaluate_frame = |frame_index: usize,
                              pose_label: &str,
                              part_tfs: Option<&[RigidTransform]>,
                              explicit_pos: Option<&[DVec3]>,
                              mate_val: Option<(usize, f64)>| {
        // Compute world AABBs per part to determine which parts can possibly interact within `scan_r`.
        let mut world_aabbs: Vec<Option<Aabb>> = vec![None; max_part_id];
        if let Some(tfs) = part_tfs {
            for (pid, local_opt) in part_local_aabbs.iter().enumerate() {
                if let Some(lbb) = local_opt {
                    let tf = tfs.get(pid).copied().unwrap_or(RigidTransform::IDENTITY);
                    let mut wmin = DVec3::splat(f64::INFINITY);
                    let mut wmax = DVec3::splat(f64::NEG_INFINITY);
                    for corner in lbb.corners() {
                        let wp = tf.transform_point(corner);
                        wmin = wmin.min(wp);
                        wmax = wmax.max(wp);
                    }
                    if let Some(slot) = world_aabbs.get_mut(pid) {
                        *slot = Some(Aabb::new(wmin, wmax));
                    }
                }
            }
        } else if let Some(epos) = explicit_pos {
            for (atom, &p) in assembly.atoms.iter().zip(epos.iter()) {
                let pid = usize::from(atom.part_id);
                if let Some(slot) = world_aabbs.get_mut(pid) {
                    *slot = Some(match *slot {
                        Some(bb) => Aabb::new(bb.min.min(p), bb.max.max(p)),
                        None => Aabb::new(p, p),
                    });
                }
            }
        }

        let mut active_part = vec![false; max_part_id];
        for p1 in 0..max_part_id {
            let Some(bb1) = world_aabbs.get(p1).and_then(|o| *o) else {
                continue;
            };
            let exp1 = bb1.expand(scan_r);
            for p2 in (p1 + 1)..max_part_id {
                let Some(bb2) = world_aabbs.get(p2).and_then(|o| *o) else {
                    continue;
                };
                if exp1.intersect(bb2).is_some() {
                    if let Some(s) = active_part.get_mut(p1) {
                        *s = true;
                    }
                    if let Some(s) = active_part.get_mut(p2) {
                        *s = true;
                    }
                }
            }
        }

        let mut grid = SpatialHash::with_capacity(scan_r, n / 4 + 1);
        for (idx, atom) in assembly.atoms.iter().enumerate() {
            let pid = usize::from(atom.part_id);
            if !active_part.get(pid).copied().unwrap_or(false) {
                continue;
            }
            let wp = if let Some(epos) = explicit_pos {
                epos.get(idx).copied().unwrap_or_else(|| atom.position())
            } else if let Some(tfs) = part_tfs {
                tfs.get(pid)
                    .copied()
                    .unwrap_or(RigidTransform::IDENTITY)
                    .transform_point(atom.position())
            } else {
                atom.position()
            };
            if let Some(slot) = pos_scratch.get_mut(idx) {
                *slot = wp;
            }
            grid.insert(idx, wp);
        }

        let mut frame_had_clash = false;
        let mut frame_pair_clash: BTreeMap<(u16, u16), bool> = BTreeMap::new();
        let mut frame_pair_tight: BTreeMap<(u16, u16), bool> = BTreeMap::new();

        for (i, atom) in assembly.atoms.iter().enumerate() {
            let pid_i = usize::from(atom.part_id);
            if !active_part.get(pid_i).copied().unwrap_or(false) {
                continue;
            }
            let Some(&pi) = pos_scratch.get(i) else {
                continue;
            };
            grid.for_each_in_radius(pi, scan_r, |j| {
                if j <= i {
                    return;
                }
                let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), pos_scratch.get(j)) else {
                    return;
                };
                if atom.part_id == aj.part_id {
                    return;
                }
                let dist = pi.distance(pj);
                if dist > scan_r {
                    return;
                }
                let (pa, pb, idx_a, idx_b) = if atom.part_id < aj.part_id {
                    (atom.part_id, aj.part_id, i, j)
                } else {
                    (aj.part_id, atom.part_id, j, i)
                };
                let mid = (pi + pj) * 0.5;
                let focus = [mid.x, mid.y, mid.z];

                let pair_key = (pa, pb);
                let entry = pair_map.entry(pair_key).or_insert_with(|| PairAccum {
                    min_dist: f64::INFINITY,
                    worst_frame_index: frame_index,
                    worst_pose_label: pose_label.to_string(),
                    atom_a: idx_a,
                    atom_b: idx_b,
                    focus_pos: focus,
                    clash_frames: 0,
                    tight_frames: 0,
                    worst_finding: None,
                });
                if dist < entry.min_dist {
                    entry.min_dist = dist;
                    entry.worst_frame_index = frame_index;
                    entry.worst_pose_label = pose_label.to_string();
                    entry.atom_a = idx_a;
                    entry.atom_b = idx_b;
                    entry.focus_pos = focus;
                }

                if worst_clearance.is_none_or(|prev| dist < prev) {
                    worst_clearance = Some(dist);
                    worst_frame_index = Some(frame_index);
                    worst_pose_label = Some(pose_label.to_string());
                    worst_part_transforms = part_tfs.map(<[RigidTransform]>::to_vec);
                    worst_mate_value = mate_val;
                }

                let pair_scale = ((atom.element.vdw_radius_angstrom()
                    + aj.element.vdw_radius_angstrom())
                    / 3.40)
                    .clamp(0.65, 1.35);
                let pair_hard_clash = config.hard_clash_angstrom * pair_scale;
                let pair_high_drag = config.high_drag_angstrom * pair_scale;

                let maybe_rule = if atom.flags.contains(AtomFlags::ACTIVE_SITE)
                    && aj.flags.contains(AtomFlags::ACTIVE_SITE)
                    && dist < config.cold_weld_angstrom
                {
                    Some((
                        DrcRule::ColdWeldHazard,
                        DrcSeverity::Error,
                        format!(
                            "Dynamic cold-weld hazard ({:.2} nm) between {} and {} at {}",
                            dist * 0.1,
                            assembly.part_name(pa),
                            assembly.part_name(pb),
                            pose_label
                        ),
                        "Passivate at least one opposing moving surface or widen stroke limits."
                            .to_string(),
                    ))
                } else if dist < pair_hard_clash {
                    Some((
                        DrcRule::InterPartHardClash,
                        DrcSeverity::Error,
                        format!(
                            "Dynamic inter-part clash ({:.2} nm, {}–{}) between {} and {} at {}",
                            dist * 0.1,
                            atom.element.symbol(),
                            aj.element.symbol(),
                            assembly.part_name(pa),
                            assembly.part_name(pb),
                            pose_label
                        ),
                        "Widen radial/axial clearance or restrict stroke range to keep >= 0.30 nm clearance."
                            .to_string(),
                    ))
                } else if dist < pair_high_drag {
                    Some((
                        DrcRule::InterPartHighDrag,
                        DrcSeverity::Warning,
                        format!(
                            "Tight dynamic clearance ({:.2} nm, {}–{}) between {} and {} at {}",
                            dist * 0.1,
                            atom.element.symbol(),
                            aj.element.symbol(),
                            assembly.part_name(pa),
                            assembly.part_name(pb),
                            pose_label
                        ),
                        "Increase clearance slightly toward the 0.32–0.38 nm sliding band."
                            .to_string(),
                    ))
                } else {
                    None
                };

                if let Some((rule, severity, summary, remediation)) = maybe_rule {
                    match severity {
                        DrcSeverity::Error => {
                            frame_had_clash = true;
                            frame_pair_clash.insert(pair_key, true);
                        }
                        DrcSeverity::Warning => {
                            frame_pair_tight.insert(pair_key, true);
                        }
                        DrcSeverity::Advisory => {}
                    }
                    let replace = match &entry.worst_finding {
                        None => true,
                        Some(prev) => {
                            severity < prev.severity
                                || (severity == prev.severity && dist < prev.clearance_angstrom)
                        }
                    };
                    if replace {
                        entry.worst_finding = Some(SweptDrcFinding {
                            rule,
                            severity,
                            frame_index,
                            pose_label: pose_label.to_string(),
                            primary_atom: idx_a,
                            secondary_atom: idx_b,
                            clearance_angstrom: dist,
                            focus_pos: focus,
                            part_transforms: part_tfs.map(<[RigidTransform]>::to_vec),
                            mate_value: mate_val,
                            summary,
                            remediation,
                        });
                    }
                }
            });
        }

        if frame_had_clash {
            clash_frame_count += 1;
        }
        for (pk, _) in frame_pair_clash {
            if let Some(acc) = pair_map.get_mut(&pk) {
                acc.clash_frames += 1;
            }
        }
        for (pk, _) in frame_pair_tight {
            if let Some(acc) = pair_map.get_mut(&pk) {
                acc.tight_frames += 1;
            }
        }
    };

    let (source_label, sample_count) = match source {
        SweptPoseSource::MateSweep { mate_idx, samples } => {
            let count = (*samples).clamp(2, 128);
            if let Some(mate) = assembly.mates.get(*mate_idx)
                && let Some((_, lo, hi, unit)) = mate.scalar_range()
            {
                let mut scratch_asm = assembly.clone();
                let denom = f64::from(u32::try_from(count - 1).unwrap_or(1));
                for s in 0..count {
                    let frac = f64::from(u32::try_from(s).unwrap_or(0)) / denom;
                    let val = lo + (hi - lo) * frac;
                    scratch_asm.set_mate_scalar(*mate_idx, val);
                    let mut tfs = vec![RigidTransform::IDENTITY; max_part_id];
                    for m in &scratch_asm.mates {
                        let pid = usize::from(m.part_id());
                        if let Some(slot) = tfs.get_mut(pid) {
                            *slot = m.rigid_transform();
                        }
                    }
                    let lbl = format!("{} = {val:.1} {unit}", mate.name());
                    evaluate_frame(s, &lbl, Some(&tfs), None, Some((*mate_idx, val)));
                }
                (format!("{} sweep ({count} poses)", mate.name()), count)
            } else {
                ("Static rest pose (no movable mate)".to_string(), 1)
            }
        }
        SweptPoseSource::PartTransforms {
            source_label,
            frames,
        } => {
            for f in *frames {
                evaluate_frame(
                    f.frame_index,
                    &f.pose_label,
                    Some(&f.part_transforms),
                    None,
                    None,
                );
            }
            (source_label.clone(), frames.len())
        }
        SweptPoseSource::ExplicitPositions {
            source_label,
            frames,
        } => {
            for f in *frames {
                evaluate_frame(f.frame_index, &f.pose_label, None, Some(&f.positions), None);
            }
            (source_label.clone(), frames.len())
        }
    };

    let mut part_pair_clearances: Vec<PartPairClearance> = Vec::with_capacity(pair_map.len());
    let mut findings: Vec<SweptDrcFinding> = Vec::new();

    for ((pa, pb), acc) in pair_map {
        if let Some(f) = acc.worst_finding {
            match f.severity {
                DrcSeverity::Error => total_errors += 1,
                DrcSeverity::Warning => total_warnings += 1,
                DrcSeverity::Advisory => {}
            }
            findings.push(f);
        }
        part_pair_clearances.push(PartPairClearance {
            part_a: pa,
            part_b: pb,
            part_a_name: assembly.part_name(pa).to_string(),
            part_b_name: assembly.part_name(pb).to_string(),
            min_clearance_angstrom: acc.min_dist,
            worst_frame_index: acc.worst_frame_index,
            worst_pose_label: acc.worst_pose_label,
            atom_a: acc.atom_a,
            atom_b: acc.atom_b,
            focus_pos: acc.focus_pos,
            clash_frames: acc.clash_frames,
            tight_frames: acc.tight_frames,
        });
    }

    part_pair_clearances.sort_by(|a, b| {
        a.min_clearance_angstrom
            .total_cmp(&b.min_clearance_angstrom)
    });
    findings.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then(a.clearance_angstrom.total_cmp(&b.clearance_angstrom))
    });

    SweptDrcReport {
        source_label,
        sample_count,
        worst_clearance_angstrom: worst_clearance,
        worst_frame_index,
        worst_pose_label,
        error_count: total_errors,
        warning_count: total_warnings,
        clash_frame_count,
        part_pair_clearances,
        findings,
        worst_part_transforms,
        worst_mate_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::PartMeta;
    use crate::element::{Atom, Element, Hybridization};

    #[test]
    fn detects_inter_part_hard_clash_and_cold_weld() {
        let mut asm = Assembly::new("Clash test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Housing".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Shaft".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = AtomFlags::ACTIVE_SITE;
        let mut a1 = Atom::new([2.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 2);
        a1.flags = AtomFlags::ACTIVE_SITE;
        asm.atoms.push(a0);
        asm.atoms.push(a1);

        let report = run_drc(&asm, &DrcConfig::default());
        assert!(!report.is_clean());
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule == DrcRule::ColdWeldHazard)
        );
    }

    #[test]
    fn detects_loose_clearance_beyond_scan_radius_and_counts_untruncated_errors() {
        let mut asm = Assembly::new("Wide gap test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Part A".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Part B".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = AtomFlags::ACTIVE_SITE;
        let mut a1 = Atom::new([9.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 2);
        a1.flags = AtomFlags::ACTIVE_SITE;
        asm.atoms.push(a0);
        asm.atoms.push(a1);

        let report = run_drc(&asm, &DrcConfig::default());
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.rule == DrcRule::SlidingClearanceLoose),
            "parts 9 Å apart must trigger SlidingClearanceLoose"
        );

        // Verify error_count reflects true count even when max_findings_per_rule truncates the list.
        let mut many = Assembly::new("Truncated errors");
        many.parts.push(PartMeta {
            id: 0,
            name: "P".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        for idx in 0..10u32 {
            many.atoms.push(Atom::new(
                [f64::from(idx) * 5.0, 0.0, 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                idx + 1,
            ));
        }
        let cfg = DrcConfig {
            max_findings_per_rule: 3,
            ..DrcConfig::default()
        };
        let rep = run_drc(&many, &cfg);
        assert_eq!(rep.findings.len(), 3);
        assert_eq!(rep.error_count, 10);
    }

    #[test]
    fn swept_drc_catches_mid_stroke_clash_missed_at_rest_pose() {
        let mut asm = Assembly::new("Mid-stroke clash test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Stationary Post".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Sliding Carriage".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: false,
        });
        // Stationary atom at x = 5.0 Å; moving atom starts at x = 0.0 Å (5.0 Å clear at rest!).
        asm.atoms.push(Atom::new(
            [5.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            1,
        ));
        asm.atoms.push(Atom::new(
            [0.0, 1.4, 0.0],
            Element::C,
            Hybridization::Sp3,
            1,
            2,
        ));
        asm.mates.push(crate::assembly::KinematicMate::Prismatic {
            name: "Carriage Slide".to_string(),
            part_id: 1,
            axis_dir: DVec3::X,
            offset_angstrom: 0.0,
            min_angstrom: 0.0,
            max_angstrom: 10.0,
        });

        let static_drc = run_drc(&asm, &DrcConfig::default());
        assert!(
            !static_drc
                .findings
                .iter()
                .any(|f| f.rule == DrcRule::InterPartHardClash),
            "rest pose must have zero inter-part clash"
        );

        let swept = run_swept_drc(
            &asm,
            &SweptPoseSource::MateSweep {
                mate_idx: 0,
                samples: 11,
            },
            &DrcConfig::default(),
        );
        assert!(!swept.is_clean(), "mid-stroke clash must be caught");
        assert_eq!(swept.error_count, 1);
        assert_eq!(swept.worst_frame_index, Some(5));
        let min_gap = swept.worst_clearance_angstrom.unwrap_or(99.0);
        assert!(
            (min_gap - 1.4).abs() < 1e-6,
            "expected exact 1.40 Å mid-stroke clash, got {min_gap:.4} Å"
        );
        assert_eq!(swept.part_pair_clearances.len(), 1);
    }
}

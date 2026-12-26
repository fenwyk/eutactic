//! Deterministic Atomic Design Rule Check (DRC) engine and inter-part clearance auditing.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::element::{AtomFlags, BondOrder};
use crate::spatial::SpatialHash;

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
    pub per_atom_clearance_angstrom: Vec<f32>,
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
    let mut push_finding = |f: DrcFinding| {
        match f.severity {
            DrcSeverity::Error => error_count += 1,
            DrcSeverity::Warning => warning_count += 1,
            DrcSeverity::Advisory => advisory_count += 1,
        }
        let slot = rule_slot(f.rule);
        if let Some(c) = rule_counts.get_mut(slot)
            && *c < config.max_findings_per_rule
        {
            *c += 1;
            findings.push(f);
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
            push_finding(DrcFinding {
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
            });
        } else if bc > target {
            push_finding(DrcFinding {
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
                remediation: "Check overlapping crystal cuts or duplicate motif sites.".to_string(),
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
                    push_finding(DrcFinding {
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
                        remediation: "Adjust lattice alignment or relax the assembly.".to_string(),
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
                        push_finding(DrcFinding {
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
                push_finding(DrcFinding {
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
                    push_finding(DrcFinding {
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
                    });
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
                    push_finding(DrcFinding {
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
                        remediation: "Passivate at least one opposing sliding surface.".to_string(),
                    });
                } else if dist < pair_hard_clash {
                    push_finding(DrcFinding {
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
                    });
                } else if dist < pair_high_drag {
                    push_finding(DrcFinding {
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
                    push_finding(DrcFinding {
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
                    });
                }
                None => {
                    let scan_r = config
                        .loose_clearance_angstrom
                        .max(config.cold_weld_angstrom)
                        .max(5.5);
                    push_finding(DrcFinding {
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
                    });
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
}

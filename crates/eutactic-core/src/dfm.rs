//! Atomic Design for Manufacturability (DFM): 5-axis mechanosynthetic tooltip accessibility
//! and layer-by-layer steric occlusion auditing.
//!
//! Evaluates whether physical mechanosynthesis tooltip envelopes (such as Merkle/Freitas
//! `DCB6Ge` C₂ dimer placement tips, slender H-abstraction radical tips, or H-donation tips)
//! can approach every exposed surface site along collision-free 5-axis trajectories—either in
//! the final assembled state or during bottom-up layer-by-layer additive growth.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::cam::ComplianceClass;
use crate::element::{Atom, AtomFlags, Hybridization};
use crate::spatial::SpatialHash;
use crate::yield_predictor::{
    ChemicalRiskLevel, ChemicalYieldMode, ChemicalYieldPredictor, SiteYieldPrediction,
    resolve_dfm_yield_targets,
};

/// Library of standard mechanosynthetic tooltip envelopes for Atomic DFM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TooltipKind {
    /// Merkle/Freitas `DCB6Ge` adamantane-cage C₂ dimer placement tip (bulkiest apex/shank).
    Dcb6Ge,
    /// Slender ethynyl/radical hydrogen-abstraction tip for activating passivated surface sites.
    HAbstraction,
    /// `GeH₃`/`SiH₃`-class hydrogen-donation passivation tip.
    HDonation,
}

impl TooltipKind {
    /// Ordered list of all built-in tooltips for UI selectors and CLI listings.
    pub const ALL: [Self; 3] = [Self::Dcb6Ge, Self::HAbstraction, Self::HDonation];

    /// Plain-language display name for UI controls and reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Dcb6Ge => "DCB6Ge Dimer Placement Tip",
            Self::HAbstraction => "H-Abstraction Radical Tip",
            Self::HDonation => "H-Donation Passivation Tip",
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::Dcb6Ge => "dcb6ge",
            Self::HAbstraction => "h-abstraction",
            Self::HDonation => "h-donation",
        }
    }

    /// Parses a CLI slug into a [`TooltipKind`].
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "dcb6ge" | "dimer" => Some(Self::Dcb6Ge),
            "h-abstraction" | "abstraction" | "radical" => Some(Self::HAbstraction),
            "h-donation" | "donation" => Some(Self::HDonation),
            _ => None,
        }
    }

    /// Converts a dropdown index into a [`TooltipKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::HAbstraction,
            2 => Self::HDonation,
            _ => Self::Dcb6Ge,
        }
    }

    /// Physical two-stage pointed-apex + tapered-shank steric envelope in Ångströms.
    #[must_use]
    pub const fn envelope(self) -> TooltipEnvelope {
        match self {
            Self::Dcb6Ge => TooltipEnvelope {
                apex_radius_angstrom: 1.45,
                neck_height_angstrom: 3.8,
                shank_half_angle_deg: 27.0,
                shank_length_angstrom: 15.0,
                standoff_angstrom: 2.20,
                clearance_margin_angstrom: 0.25,
            },
            Self::HAbstraction => TooltipEnvelope {
                apex_radius_angstrom: 0.85,
                neck_height_angstrom: 4.0,
                shank_half_angle_deg: 16.0,
                shank_length_angstrom: 15.0,
                standoff_angstrom: 2.00,
                clearance_margin_angstrom: 0.20,
            },
            Self::HDonation => TooltipEnvelope {
                apex_radius_angstrom: 1.15,
                neck_height_angstrom: 4.0,
                shank_half_angle_deg: 21.5,
                shank_length_angstrom: 15.0,
                standoff_angstrom: 2.10,
                clearance_margin_angstrom: 0.22,
            },
        }
    }
}

/// Physical two-stage steric envelope of a mechanosynthesis tooltip (pointed reactive apex + flaring diamondoid handle).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TooltipEnvelope {
    /// Steric radius at the pointed reactive apex (`t = standoff .. neck_height`) in Ångströms.
    pub apex_radius_angstrom: f64,
    /// Height above the target site where the handle begins flaring (`Å`).
    pub neck_height_angstrom: f64,
    /// Taper half-angle of the diamondoid handle/shank above the neck in degrees.
    pub shank_half_angle_deg: f64,
    /// Total checked shank reach above the target site in Ångströms.
    pub shank_length_angstrom: f64,
    /// Distance from the target surface atom to the reactive tip apex along the approach axis (`Å`).
    pub standoff_angstrom: f64,
    /// Extra safety clearance margin beyond atomic vdW radii (`Å`).
    pub clearance_margin_angstrom: f64,
}

/// Synthesis stage evaluated by [`run_atomic_dfm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DfmBuildMode {
    /// Post-assembly accessibility: every atom in the full assembly acts as an obstacle.
    FinalState,
    /// Additive bottom-up synthesis along `+Z` (per-part, only already-deposited layers `z <= z_site + dz` obstruct).
    LayerByLayerZ,
}

impl DfmBuildMode {
    /// Ordered list of build modes for UI selectors.
    pub const ALL: [Self; 2] = [Self::FinalState, Self::LayerByLayerZ];

    /// Plain-language display label for UI selectors and reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::FinalState => "Final-State Access (Post-Assembly)",
            Self::LayerByLayerZ => "Layer-by-Layer (+Z Synthesis)",
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::FinalState => "final",
            Self::LayerByLayerZ => "layer-z",
        }
    }

    /// Parses a CLI slug into a [`DfmBuildMode`].
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "final" | "final-state" | "assembled" => Some(Self::FinalState),
            "layer-z" | "layer" | "additive" => Some(Self::LayerByLayerZ),
            _ => None,
        }
    }

    /// Converts a dropdown index into a [`DfmBuildMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::LayerByLayerZ,
            _ => Self::FinalState,
        }
    }
}

const fn default_dfm_compliance() -> ComplianceClass {
    ComplianceClass::StiffHexapod12nm
}

/// Configuration for [`run_atomic_dfm`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DfmConfig {
    /// Selected mechanosynthesis tooltip preset.
    pub tooltip: TooltipKind,
    /// Synthesis stage mode (`FinalState` vs. `LayerByLayerZ`).
    pub mode: DfmBuildMode,
    /// Number of 5-axis sphere approach rays tested per surface site (default `26`).
    pub approach_rays: usize,
    /// Layer thickness tolerance in Ångströms for `LayerByLayerZ` mode (default `0.9 Å`).
    pub layer_tolerance_angstrom: f64,
    /// Maximum number of hotspot findings recorded in the report (default `64`).
    pub max_findings: usize,
    /// Manipulator compliance regime used for advisory chemical yield & risk estimation.
    #[serde(default = "default_dfm_compliance")]
    pub compliance: ComplianceClass,
    /// Advisory chemical yield & side-reaction risk predictor mode (`Neural` or `Off`).
    #[serde(default = "ChemicalYieldMode::default_for_build")]
    pub yield_mode: ChemicalYieldMode,
}

impl Default for DfmConfig {
    fn default() -> Self {
        Self {
            tooltip: TooltipKind::Dcb6Ge,
            mode: DfmBuildMode::FinalState,
            approach_rays: 26,
            layer_tolerance_angstrom: 0.9,
            max_findings: 64,
            compliance: ComplianceClass::StiffHexapod12nm,
            yield_mode: ChemicalYieldMode::default_for_build(),
        }
    }
}

/// Per-atom Atomic DFM classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DfmSiteStatus {
    /// Bulk interior lattice atom (not directly audited as an exposed surface site).
    Interior,
    /// Wide collision-free 5-axis approach cone (`>= 25%` of tested rays clear).
    Clear,
    /// Reachable only through narrow tilted approach vectors (`1` or more clear rays, `< 25%`).
    Tight,
    /// Sterically unreachable along every tested 5-axis approach direction.
    Blocked,
}

impl DfmSiteStatus {
    /// Plain-language status label for UI rows and reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Interior => "Interior",
            Self::Clear => "Clear",
            Self::Tight => "Tight Access",
            Self::Blocked => "Blocked",
        }
    }
}

/// Actionable Atomic DFM finding for a blocked, tight-access, or chemically risky surface site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmFinding {
    /// Site accessibility classification (`Blocked`, `Tight`, or `Clear` for chemical-only hotspots).
    pub status: DfmSiteStatus,
    /// Atom index in [`Assembly::atoms`].
    pub atom_index: usize,
    /// World-space focus coordinates in Ångströms.
    pub focus_pos: [f64; 3],
    /// Fraction of tested 5-axis approach directions that are collision-free (`0.0..=1.0`).
    pub accessibility_fraction: f32,
    /// Best achievable approach direction (if any ray was clear).
    pub best_approach_dir: Option<[f64; 3]>,
    /// Plain-language summary suitable for UI tables and CLI output.
    pub summary: String,
    /// Plain-language engineering remediation.
    pub remediation: String,
    /// Optional advisory chemical yield & side-reaction risk prediction for this site.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chemical_prediction: Option<SiteYieldPrediction>,
}

/// Aggregate advisory chemical yield & side-reaction risk summary attached to a [`DfmReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmChemicalRiskSummary {
    /// Operating mode that generated this advisory summary.
    pub mode: ChemicalYieldMode,
    /// Manipulator compliance regime evaluated.
    pub compliance: ComplianceClass,
    /// Model version tag from the loaded `EYIELD01` weight pack.
    pub model_version: String,
    /// Number of exposed surface sites scored.
    pub scored_site_count: usize,
    /// Sites classified as `Low` risk (`P(success) >= 0.90`, `P(side) < 0.04`).
    pub low_risk_count: usize,
    /// Sites classified as `Moderate` chemical risk.
    pub moderate_risk_count: usize,
    /// Sites classified as `Elevated` chemical risk.
    pub elevated_risk_count: usize,
    /// Sites classified as `High` chemical risk or `Blocked`.
    pub high_risk_count: usize,
    /// Mean predicted single-step reaction yield across reachable surface sites (`0.0..=1.0`).
    pub mean_p_success: f64,
    /// Minimum predicted single-step reaction yield across reachable surface sites (`0.0..=1.0`).
    pub min_p_success: f64,
    /// Maximum predicted side-reaction / tip-damage probability across reachable sites (`0.0..=1.0`).
    pub max_p_side_reaction: f64,
    /// Mean predicted forward activation barrier `ΔE‡` (`eV`) across reachable sites.
    pub mean_barrier_ev: f64,
    /// Maximum predicted peak tool-tip force (`nN`) across reachable sites.
    pub max_peak_force_nn: f64,
    /// Always `true`: advisory only; exact 5-axis geometry still gates reachability.
    pub is_advisory: bool,
    /// Number of scored surface sites near the boundary of the training motif manifold.
    #[serde(default)]
    pub borderline_ood_count: usize,
    /// Number of scored surface sites outside the calibrated training motif manifold.
    #[serde(default)]
    pub ood_site_count: usize,
    /// Peak normalized OOD Mahalanobis ratio (`d_M / ood_threshold`) across scored sites.
    #[serde(default)]
    pub max_ood_score: f32,
    /// Plain-language Trust Contract warning emitted when `ood_site_count > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_warning: Option<String>,
}

/// Complete Atomic DFM manufacturability report for an [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmReport {
    /// Tooltip envelope audited.
    pub tooltip: TooltipKind,
    /// Build mode audited.
    pub mode: DfmBuildMode,
    /// Number of exposed surface sites audited.
    pub surface_atom_count: usize,
    /// Surface sites with wide collision-free access.
    pub clear_count: usize,
    /// Surface sites reachable only via narrow tilted 5-axis vectors.
    pub tight_count: usize,
    /// Surface sites sterically blocked from every tested angle.
    pub blocked_count: usize,
    /// Percentage of surface sites reachable (`Clear + Tight`) in `0.0..=100.0`.
    pub manufacturability_pct: f64,
    /// Percentage of surface sites with wide `Clear` access in `0.0..=100.0`.
    pub clear_pct: f64,
    /// Per-atom DFM status aligned with `assembly.atoms`.
    pub per_atom_status: Vec<DfmSiteStatus>,
    /// Per-atom accessibility fraction (`0.0..=1.0`, `1.0` for interior bulk atoms).
    pub per_atom_accessibility: Vec<f32>,
    /// Top blocked and tight-access hotspots sorted by severity (`Blocked` first, then lowest access).
    pub findings: Vec<DfmFinding>,
    /// Optional advisory chemical yield & side-reaction risk summary (present when `yield_mode == Neural`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chemical_risk: Option<DfmChemicalRiskSummary>,
    /// Per-atom advisory composite chemical risk score (`0.0..=1.0`, `-1.0` for interior; empty when `Off`).
    #[serde(default)]
    pub per_atom_yield_risk: Vec<f32>,
    /// Per-atom advisory reaction yield `P(success)` (`0.0..=1.0`, `1.0` for interior; empty when `Off`).
    #[serde(default)]
    pub per_atom_p_success: Vec<f32>,
    /// Top advisory chemical-risk hotspots (`Elevated`, `High`, or `Blocked`, sorted by risk score).
    #[serde(default)]
    pub chemical_findings: Vec<DfmFinding>,
}

impl DfmReport {
    /// Returns `true` when zero surface sites are completely blocked.
    #[must_use]
    pub const fn is_manufacturable(&self) -> bool {
        self.blocked_count == 0
    }
}

/// Runs 5-axis mechanosynthetic tooltip reachability and steric occlusion DFM on `assembly`,
/// attaching advisory chemical yield & side-reaction risk predictions when `config.yield_mode`
/// is enabled and the bundled `EYIELD01` model is available.
#[must_use]
pub fn run_atomic_dfm(assembly: &Assembly, config: &DfmConfig) -> DfmReport {
    let bundled = if config.yield_mode.is_enabled() {
        ChemicalYieldPredictor::bundled().ok()
    } else {
        None
    };
    run_atomic_dfm_with_predictor(assembly, config, bundled)
}

/// Runs 5-axis mechanosynthetic tooltip reachability DFM on `assembly` with an optional explicit
/// [`ChemicalYieldPredictor`] (pass `None` or set `config.yield_mode = ChemicalYieldMode::Off`
/// for strictly geometry-only DFM).
#[must_use]
pub fn run_atomic_dfm_with_predictor(
    assembly: &Assembly,
    config: &DfmConfig,
    predictor: Option<&ChemicalYieldPredictor>,
) -> DfmReport {
    let active_predictor = if config.yield_mode.is_enabled() {
        predictor
    } else {
        None
    };
    let n = assembly.atoms.len();
    let positions = assembly.posed_positions();
    let env = config.tooltip.envelope();
    let tan_half = env.shank_half_angle_deg.to_radians().tan();
    let ray_count = config.approach_rays.clamp(12, 48);

    // Precompute deterministic Fibonacci-sphere unit directions for 5-axis cone sampling.
    let base_dirs = fibonacci_sphere_dirs(ray_count);

    let mut grid = SpatialHash::with_capacity(5.5, n / 4 + 1);
    for (idx, &p) in positions.iter().enumerate() {
        grid.insert(idx, p);
    }

    let mut per_atom_status = vec![DfmSiteStatus::Interior; n];
    let mut per_atom_accessibility = vec![1.0_f32; n];
    let mut per_atom_yield_risk = if active_predictor.is_some() {
        vec![-1.0_f32; n]
    } else {
        Vec::new()
    };
    let mut per_atom_p_success = if active_predictor.is_some() {
        vec![1.0_f32; n]
    } else {
        Vec::new()
    };
    let mut surface_atom_count = 0usize;
    let mut clear_count = 0usize;
    let mut tight_count = 0usize;
    let mut blocked_count = 0usize;
    let mut blocked_findings: Vec<DfmFinding> = Vec::new();
    let mut tight_findings: Vec<DfmFinding> = Vec::new();
    let mut chemical_findings: Vec<DfmFinding> = Vec::new();

    let mut low_risk_count = 0usize;
    let mut moderate_risk_count = 0usize;
    let mut elevated_risk_count = 0usize;
    let mut high_risk_count = 0usize;
    let mut reach_scored_count = 0usize;
    let mut sum_p_success = 0.0_f64;
    let mut min_p_success = 1.0_f64;
    let mut max_p_side = 0.0_f64;
    let mut sum_barrier = 0.0_f64;
    let mut max_peak_force = 0.0_f64;
    let mut borderline_ood_count = 0usize;
    let mut ood_site_count = 0usize;
    let mut max_ood_score = 0.0_f32;
    let compliance_scale = config.compliance.stiffness_scale();

    let gather_r = env.shank_length_angstrom + 2.5;
    let exposed_indices: Vec<usize> = assembly
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, atom)| {
            let has_bonded_passivant = atom.bonds.iter().any(|b| {
                assembly
                    .atoms
                    .get(b.target())
                    .is_some_and(|nb| nb.flags.contains(AtomFlags::PASSIVANT))
            });
            let is_exposed_site = atom.flags.contains(AtomFlags::PASSIVANT)
                || atom.flags.contains(AtomFlags::ACTIVE_SITE)
                || atom.hybridization == Hybridization::Sp2
                || ((atom.flags.contains(AtomFlags::SURFACE) || atom.bond_count() < 4)
                    && !has_bonded_passivant);
            if is_exposed_site && positions.get(i).is_some() {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    let eval_site = |i: usize| -> (
        usize,
        DVec3,
        DfmSiteStatus,
        f32,
        u32,
        u32,
        Option<DVec3>,
        Option<SiteYieldPrediction>,
    ) {
        let Some(atom) = assembly.atoms.get(i) else {
            return (
                i,
                DVec3::ZERO,
                DfmSiteStatus::Interior,
                1.0,
                0,
                0,
                None,
                None,
            );
        };
        let Some(&pi) = positions.get(i) else {
            return (
                i,
                DVec3::ZERO,
                DfmSiteStatus::Interior,
                1.0,
                0,
                0,
                None,
                None,
            );
        };
        let mut normal_sum = DVec3::ZERO;
        for b in &atom.bonds {
            if let Some(&pj) = positions.get(b.target()) {
                normal_sum += pi - pj;
            }
        }
        let outward = if normal_sum.length_squared() > 1e-6 {
            normal_sum.normalize()
        } else {
            DVec3::Z
        };

        let mut candidate_neighbors: Vec<usize> = Vec::with_capacity(256);
        grid.for_each_in_radius(pi, gather_r, |j| {
            if j == i || atom.is_bonded_to(j) {
                return;
            }
            let Some(aj) = assembly.atoms.get(j) else {
                return;
            };
            if shares_common_neighbor(atom, aj) {
                return;
            }
            if config.mode == DfmBuildMode::LayerByLayerZ {
                if aj.part_id != atom.part_id {
                    return;
                }
                if let Some(&pj) = positions.get(j)
                    && pj.z > pi.z + config.layer_tolerance_angstrom
                {
                    return;
                }
            }
            candidate_neighbors.push(j);
        });

        let mut tested = 0u32;
        let mut clear_rays = 0u32;
        let mut best_dir: Option<DVec3> = None;
        let mut best_align = -2.0_f64;

        let mut test_ray = |dir: DVec3| {
            if config.mode == DfmBuildMode::LayerByLayerZ {
                if dir.z < 0.18 {
                    return;
                }
            } else if dir.dot(outward) < -0.10 {
                return;
            }
            tested += 1;
            let mut blocked = false;
            for &j in &candidate_neighbors {
                let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) else {
                    continue;
                };
                let v = pj - pi;
                let t = v.dot(dir);
                let r_atom = aj.element.vdw_radius_angstrom() * 0.65;
                if t <= env.standoff_angstrom * 0.65 || t >= env.shank_length_angstrom + r_atom {
                    continue;
                }
                let flare = (t - env.neck_height_angstrom).max(0.0) * tan_half;
                let tool_r = env.apex_radius_angstrom + flare + env.clearance_margin_angstrom;
                let min_sep = tool_r + r_atom;
                let lat_sq = (v.length_squared() - t * t).max(0.0);
                if lat_sq < min_sep * min_sep {
                    if t < env.standoff_angstrom {
                        let apex_c = pi + dir * env.standoff_angstrom;
                        let apex_sep =
                            env.apex_radius_angstrom + env.clearance_margin_angstrom + r_atom;
                        if pj.distance_squared(apex_c) < apex_sep * apex_sep {
                            blocked = true;
                            break;
                        }
                    } else {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                clear_rays += 1;
                let align = if config.mode == DfmBuildMode::LayerByLayerZ {
                    dir.z
                } else {
                    dir.dot(outward)
                };
                if align > best_align {
                    best_align = align;
                    best_dir = Some(dir);
                }
            }
        };

        if config.mode == DfmBuildMode::LayerByLayerZ {
            test_ray(DVec3::Z);
        } else {
            test_ray(outward);
        }
        for &d in &base_dirs {
            test_ray(d);
        }

        let frac = if tested > 0 {
            let num = f32::from(u16::try_from(clear_rays).unwrap_or(u16::MAX));
            let den = f32::from(u16::try_from(tested).unwrap_or(u16::MAX));
            num / den
        } else {
            0.0
        };
        let status = if clear_rays == 0 {
            DfmSiteStatus::Blocked
        } else if frac < 0.25 {
            DfmSiteStatus::Tight
        } else {
            DfmSiteStatus::Clear
        };
        let pred = active_predictor.map(|model| {
            let targets = resolve_dfm_yield_targets(assembly, &positions, &grid, i, config.tooltip);
            model.predict_site_with_grid(
                assembly,
                &positions,
                &grid,
                &targets,
                config.tooltip,
                config.compliance,
                compliance_scale,
                frac,
                best_dir,
            )
        });
        (i, pi, status, frac, clear_rays, tested, best_dir, pred)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let site_results: Vec<_> = {
        use rayon::prelude::*;
        exposed_indices.par_iter().map(|&i| eval_site(i)).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let site_results: Vec<_> = exposed_indices.iter().map(|&i| eval_site(i)).collect();

    for (i, pi, status, frac, clear_rays, tested, best_dir, pred) in site_results {
        let Some(atom) = assembly.atoms.get(i) else {
            continue;
        };
        surface_atom_count += 1;
        match status {
            DfmSiteStatus::Blocked => blocked_count += 1,
            DfmSiteStatus::Tight => tight_count += 1,
            DfmSiteStatus::Clear => clear_count += 1,
            DfmSiteStatus::Interior => {}
        }

        if let Some(slot) = per_atom_status.get_mut(i) {
            *slot = status;
        }
        if let Some(slot) = per_atom_accessibility.get_mut(i) {
            *slot = frac;
        }

        if let Some(ref y_pred) = pred {
            if let Some(slot) = per_atom_yield_risk.get_mut(i) {
                *slot = y_pred.risk_score;
            }
            if let Some(slot) = per_atom_p_success.get_mut(i) {
                *slot = y_pred.p_success;
            }
            match y_pred.risk_level {
                ChemicalRiskLevel::Low => low_risk_count += 1,
                ChemicalRiskLevel::Moderate => moderate_risk_count += 1,
                ChemicalRiskLevel::Elevated => elevated_risk_count += 1,
                ChemicalRiskLevel::High | ChemicalRiskLevel::Blocked => high_risk_count += 1,
            }
            if status != DfmSiteStatus::Blocked {
                max_ood_score = max_ood_score.max(y_pred.ood_score);
                match y_pred.ood_status {
                    crate::yield_predictor::OodStatus::Borderline => borderline_ood_count += 1,
                    crate::yield_predictor::OodStatus::OutOfDomain => ood_site_count += 1,
                    crate::yield_predictor::OodStatus::InDomain => {}
                }
                reach_scored_count += 1;
                sum_p_success += f64::from(y_pred.p_success);
                min_p_success = min_p_success.min(f64::from(y_pred.p_success));
                max_p_side = max_p_side.max(f64::from(y_pred.p_side_reaction));
                sum_barrier += f64::from(y_pred.barrier_ev);
                max_peak_force = max_peak_force.max(f64::from(y_pred.peak_force_nn));
            }
            if matches!(
                y_pred.risk_level,
                ChemicalRiskLevel::Elevated | ChemicalRiskLevel::High | ChemicalRiskLevel::Blocked
            ) && chemical_findings.len() < config.max_findings.saturating_mul(4).max(128)
            {
                let part_name = assembly.part_name(atom.part_id);
                let chem_summary = format!(
                    "{} site #{} in {} — {:.0}% est. yield · {:.0}% side-rxn · {:.2} eV barrier · {:.1} nN peak (Advisory)",
                    atom.element.display_name(),
                    i,
                    part_name,
                    f64::from(y_pred.p_success) * 100.0,
                    f64::from(y_pred.p_side_reaction) * 100.0,
                    f64::from(y_pred.barrier_ev),
                    f64::from(y_pred.peak_force_nn),
                );
                let chem_remediation = if y_pred.risk_level == ChemicalRiskLevel::Blocked {
                    "Site is sterically blocked; synthesize layer-by-layer (+Z) or open cavity clearance."
                        .to_string()
                } else if y_pred.p_side_reaction >= 0.12 {
                    "High side-reaction risk: stiffen manipulator arm (12 nm hexapod), keep adjacent radicals passivated, or widen neighboring steric clearance."
                        .to_string()
                } else {
                    "Elevated transfer failure risk: reduce thermal tip jitter (higher arm stiffness), relax surface strain, or adjust 5-axis approach angle."
                        .to_string()
                };
                chemical_findings.push(DfmFinding {
                    status,
                    atom_index: i,
                    focus_pos: [pi.x, pi.y, pi.z],
                    accessibility_fraction: frac,
                    best_approach_dir: best_dir.map(|d| [d.x, d.y, d.z]),
                    summary: chem_summary,
                    remediation: chem_remediation,
                    chemical_prediction: Some(y_pred.clone()),
                });
            }
        }

        let collect = match status {
            DfmSiteStatus::Blocked => blocked_findings.len() < config.max_findings,
            DfmSiteStatus::Tight => {
                tight_findings.len() < config.max_findings.saturating_mul(4).max(128)
            }
            _ => false,
        };
        if collect {
            let part_name = assembly.part_name(atom.part_id);
            let summary = match status {
                DfmSiteStatus::Blocked => format!(
                    "{} site #{} in {} is sterically blocked for {}",
                    atom.element.display_name(),
                    i,
                    part_name,
                    config.tooltip.display_name()
                ),
                _ => format!(
                    "{} site #{} in {} has narrow {:.0}% approach cone ({} / {} rays)",
                    atom.element.display_name(),
                    i,
                    part_name,
                    f64::from(frac) * 100.0,
                    clear_rays,
                    tested
                ),
            };
            let remediation = match (status, config.mode) {
                (DfmSiteStatus::Blocked, DfmBuildMode::FinalState) => {
                    "Synthesize this part layer-by-layer (+Z) prior to assembly, switch to a slender H-Abstraction tip, or widen the recessed cavity."
                        .to_string()
                }
                (DfmSiteStatus::Blocked, DfmBuildMode::LayerByLayerZ) => {
                    "Eliminate overhang/undercut geometry, split into two sub-parts, or reorient the crystal growth axis."
                        .to_string()
                }
                _ => "Require 5-axis tilted indexing or widen pocket clearance to reduce tool-shank collision risk."
                    .to_string(),
            };
            let finding = DfmFinding {
                status,
                atom_index: i,
                focus_pos: [pi.x, pi.y, pi.z],
                accessibility_fraction: frac,
                best_approach_dir: best_dir.map(|d| [d.x, d.y, d.z]),
                summary,
                remediation,
                chemical_prediction: pred,
            };
            if status == DfmSiteStatus::Blocked {
                blocked_findings.push(finding);
            } else {
                tight_findings.push(finding);
            }
        }
    }

    let mut raw_findings = blocked_findings;
    raw_findings.extend(tight_findings);
    raw_findings.sort_by(|a, b| {
        let rank = |s: DfmSiteStatus| match s {
            DfmSiteStatus::Blocked => 0u8,
            DfmSiteStatus::Tight => 1u8,
            DfmSiteStatus::Clear => 2u8,
            DfmSiteStatus::Interior => 3u8,
        };
        rank(a.status)
            .cmp(&rank(b.status))
            .then_with(|| {
                a.accessibility_fraction
                    .total_cmp(&b.accessibility_fraction)
            })
            .then_with(|| a.atom_index.cmp(&b.atom_index))
    });
    raw_findings.truncate(config.max_findings);

    chemical_findings.sort_by(|a, b| {
        let ra = a
            .chemical_prediction
            .as_ref()
            .map_or(0.0_f32, |p| p.risk_score);
        let rb = b
            .chemical_prediction
            .as_ref()
            .map_or(0.0_f32, |p| p.risk_score);
        rb.total_cmp(&ra)
            .then_with(|| a.atom_index.cmp(&b.atom_index))
    });
    chemical_findings.truncate(config.max_findings);

    let chemical_risk = active_predictor.map(|model| {
        let denom = f64::from(u32::try_from(reach_scored_count).unwrap_or(u32::MAX)).max(1.0);
        DfmChemicalRiskSummary {
            mode: config.yield_mode,
            compliance: config.compliance,
            model_version: model.meta.version_tag.clone(),
            scored_site_count: surface_atom_count,
            low_risk_count,
            moderate_risk_count,
            elevated_risk_count,
            high_risk_count,
            mean_p_success: if reach_scored_count > 0 {
                sum_p_success / denom
            } else {
                0.0
            },
            min_p_success: if reach_scored_count > 0 {
                min_p_success
            } else {
                0.0
            },
            max_p_side_reaction: max_p_side,
            mean_barrier_ev: if reach_scored_count > 0 {
                sum_barrier / denom
            } else {
                0.0
            },
            max_peak_force_nn: max_peak_force,
            is_advisory: true,
            borderline_ood_count,
            ood_site_count,
            max_ood_score,
            ood_warning: if ood_site_count > 0 {
                Some(format!(
                    "{ood_site_count} surface site(s) fall outside the trained motif manifold — verify with external MLIP or DFT."
                ))
            } else {
                None
            },
        }
    });

    let (manufacturability_pct, clear_pct) = if surface_atom_count > 0 {
        let denom = f64::from(u32::try_from(surface_atom_count).unwrap_or(u32::MAX));
        let reach = f64::from(u32::try_from(clear_count + tight_count).unwrap_or(u32::MAX));
        let clear = f64::from(u32::try_from(clear_count).unwrap_or(u32::MAX));
        (100.0 * reach / denom, 100.0 * clear / denom)
    } else {
        (100.0, 100.0)
    };

    DfmReport {
        tooltip: config.tooltip,
        mode: config.mode,
        surface_atom_count,
        clear_count,
        tight_count,
        blocked_count,
        manufacturability_pct,
        clear_pct,
        per_atom_status,
        per_atom_accessibility,
        findings: raw_findings,
        chemical_risk,
        per_atom_yield_risk,
        per_atom_p_success,
        chemical_findings,
    }
}

/// Single-site 5-axis approach cone evaluation returned by [`evaluate_site_approach`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteApproachCone {
    /// Target atom index in [`Assembly::atoms`].
    pub atom_index: usize,
    /// Tooltip envelope audited.
    pub tooltip: TooltipKind,
    /// World-space target position in Ångströms.
    pub site_pos: [f64; 3],
    /// Site accessibility classification (`Clear`, `Tight`, or `Blocked`).
    pub status: DfmSiteStatus,
    /// Fraction of tested 5-axis approach directions that are collision-free (`0.0..=1.0`).
    pub accessibility_fraction: f32,
    /// Number of collision-free approach directions found.
    pub clear_rays: u32,
    /// Total 5-axis approach directions evaluated.
    pub tested_rays: u32,
    /// Best collision-free outward approach unit vector (`target -> tooltip shank`), if any.
    pub best_approach_dir: Option<[f64; 3]>,
    /// All collision-free outward approach unit vectors for 3D cone preview rendering.
    pub clear_approach_dirs: Vec<[f64; 3]>,
}

/// Evaluates the 5-axis collision-free tooltip approach cone for a single target `atom_index`.
///
/// Uses the exact same steric envelope and neighbor exclusion logic as [`run_atomic_dfm`],
/// returning all clear approach vectors so live mechanosynthesis and 3D cone previews share
/// one source of truth.
#[must_use]
pub fn evaluate_site_approach(
    assembly: &Assembly,
    atom_index: usize,
    config: &DfmConfig,
) -> Option<SiteApproachCone> {
    let atom = assembly.atoms.get(atom_index)?;
    let positions = assembly.posed_positions();
    let pi = *positions.get(atom_index)?;
    let env = config.tooltip.envelope();
    let tan_half = env.shank_half_angle_deg.to_radians().tan();
    let ray_count = config.approach_rays.clamp(12, 48);
    let base_dirs = fibonacci_sphere_dirs(ray_count);

    let mut normal_sum = DVec3::ZERO;
    for b in &atom.bonds {
        if let Some(&pj) = positions.get(b.target()) {
            normal_sum += pi - pj;
        }
    }
    let outward = if normal_sum.length_squared() > 1e-6 {
        normal_sum.normalize()
    } else {
        DVec3::Z
    };

    let gather_r = env.shank_length_angstrom + 2.5;
    let gather_r2 = gather_r * gather_r;
    let mut candidate_neighbors: Vec<usize> = Vec::with_capacity(256);
    for (j, (aj, &pj)) in assembly.atoms.iter().zip(positions.iter()).enumerate() {
        if j == atom_index || atom.is_bonded_to(j) {
            continue;
        }
        if pj.distance_squared(pi) > gather_r2 {
            continue;
        }
        if shares_common_neighbor(atom, aj) {
            continue;
        }
        if config.mode == DfmBuildMode::LayerByLayerZ {
            if aj.part_id != atom.part_id {
                continue;
            }
            if pj.z > pi.z + config.layer_tolerance_angstrom {
                continue;
            }
        }
        candidate_neighbors.push(j);
    }

    let mut tested = 0u32;
    let mut clear_rays = 0u32;
    let mut best_dir: Option<DVec3> = None;
    let mut best_align = -2.0_f64;
    let mut clear_approach_dirs: Vec<[f64; 3]> = Vec::new();

    let mut test_ray = |dir: DVec3| {
        if config.mode == DfmBuildMode::LayerByLayerZ {
            if dir.z < 0.18 {
                return;
            }
        } else if dir.dot(outward) < -0.10 {
            return;
        }
        tested += 1;
        let mut blocked = false;
        for &j in &candidate_neighbors {
            let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) else {
                continue;
            };
            let v = pj - pi;
            let t = v.dot(dir);
            let r_atom = aj.element.vdw_radius_angstrom() * 0.65;
            if t <= env.standoff_angstrom * 0.65 || t >= env.shank_length_angstrom + r_atom {
                continue;
            }
            let flare = (t - env.neck_height_angstrom).max(0.0) * tan_half;
            let tool_r = env.apex_radius_angstrom + flare + env.clearance_margin_angstrom;
            let min_sep = tool_r + r_atom;
            let lat_sq = (v.length_squared() - t * t).max(0.0);
            if lat_sq < min_sep * min_sep {
                if t < env.standoff_angstrom {
                    let apex_c = pi + dir * env.standoff_angstrom;
                    let apex_sep =
                        env.apex_radius_angstrom + env.clearance_margin_angstrom + r_atom;
                    if pj.distance_squared(apex_c) < apex_sep * apex_sep {
                        blocked = true;
                        break;
                    }
                } else {
                    blocked = true;
                    break;
                }
            }
        }
        if !blocked {
            clear_rays += 1;
            clear_approach_dirs.push([dir.x, dir.y, dir.z]);
            let align = if config.mode == DfmBuildMode::LayerByLayerZ {
                dir.z
            } else {
                dir.dot(outward)
            };
            if align > best_align {
                best_align = align;
                best_dir = Some(dir);
            }
        }
    };

    if config.mode == DfmBuildMode::LayerByLayerZ {
        test_ray(DVec3::Z);
    } else {
        test_ray(outward);
        for cardinal in [
            DVec3::Z,
            -DVec3::Z,
            DVec3::X,
            -DVec3::X,
            DVec3::Y,
            -DVec3::Y,
        ] {
            if cardinal.dot(outward) > 0.45 {
                test_ray(cardinal);
            }
        }
    }
    for &d in &base_dirs {
        test_ray(d);
    }

    let frac = if tested > 0 {
        let num = f32::from(u16::try_from(clear_rays).unwrap_or(u16::MAX));
        let den = f32::from(u16::try_from(tested).unwrap_or(u16::MAX));
        num / den
    } else {
        0.0
    };
    let status = if clear_rays == 0 {
        DfmSiteStatus::Blocked
    } else if frac < 0.25 {
        DfmSiteStatus::Tight
    } else {
        DfmSiteStatus::Clear
    };

    Some(SiteApproachCone {
        atom_index,
        tooltip: config.tooltip,
        site_pos: [pi.x, pi.y, pi.z],
        status,
        accessibility_fraction: frac,
        clear_rays,
        tested_rays: tested,
        best_approach_dir: best_dir.map(|d| [d.x, d.y, d.z]),
        clear_approach_dirs,
    })
}

fn shares_common_neighbor(a: &Atom, b: &Atom) -> bool {
    for ba in &a.bonds {
        let t = ba.target();
        if b.bonds.iter().any(|bb| bb.target() == t) {
            return true;
        }
    }
    false
}

/// Generates `n` nearly uniform deterministic unit vectors on the sphere via a Fibonacci spiral.
fn fibonacci_sphere_dirs(n: usize) -> Vec<DVec3> {
    let mut dirs = Vec::with_capacity(n);
    let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
    if n_u32 == 0 {
        return dirs;
    }
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let nf = f64::from(n_u32);
    for k in 0..n_u32 {
        let kf = f64::from(k);
        let y = 1.0 - (2.0 * kf + 1.0) / nf;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * kf;
        dirs.push(DVec3::new(theta.cos() * r, theta.sin() * r, y).normalize_or(DVec3::Z));
    }
    dirs
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::assembly::PartMeta;
    use crate::lattice::{BuildBudget, CrystalFrame, Motif, materialize_crystal};
    use crate::passivation::{PassivationOptions, infer_part_bonds, passivate_part};
    use crate::volume::VolumeExpr;

    #[test]
    fn open_diamond_block_is_fully_accessible_for_dcb6ge() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::new(-6.0, -6.0, -4.0), DVec3::new(6.0, 6.0, 4.0));
        let mut atoms =
            materialize_crystal(&frame, &vol, 0, 1, &BuildBudget::default()).expect("mat");
        let mut next_id = u32::try_from(atoms.len() + 1).expect("id");
        infer_part_bonds(&mut atoms, 0);
        passivate_part(
            &mut atoms,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &BuildBudget::default(),
        )
        .expect("passivate");

        let mut asm = Assembly::new("Open Diamond Slab");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Slab".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;

        let report = run_atomic_dfm(&asm, &DfmConfig::default());
        assert!(report.surface_atom_count > 50);
        assert_eq!(
            report.blocked_count, 0,
            "convex diamond block should have zero blocked surface sites"
        );
        assert!(
            report.manufacturability_pct >= 99.9,
            "expected ~100% manufacturability, got {:.1}%",
            report.manufacturability_pct
        );
    }

    #[test]
    fn deep_narrow_cavity_blocks_bulky_dcb6ge_more_than_slender_radical_and_layer_growth_recovers_it()
     {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        // Tall hollow diamond tube with narrow 5.5 Å bore: deep interior bore is sterically unreachable
        // in FinalState for bulky DCB6Ge, easier for H-Abstraction, and fully buildable LayerByLayerZ!
        let vol = VolumeExpr::tube(DVec3::ZERO, DVec3::Z, 5.5, 11.5, 11.0);
        let mut atoms =
            materialize_crystal(&frame, &vol, 0, 1, &BuildBudget::default()).expect("mat");
        let mut next_id = u32::try_from(atoms.len() + 1).expect("id");
        infer_part_bonds(&mut atoms, 0);
        passivate_part(
            &mut atoms,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &BuildBudget::default(),
        )
        .expect("passivate");

        let mut asm = Assembly::new("Narrow Bore Tube");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Tube".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;

        let final_dcb = run_atomic_dfm(
            &asm,
            &DfmConfig {
                tooltip: TooltipKind::Dcb6Ge,
                mode: DfmBuildMode::FinalState,
                ..DfmConfig::default()
            },
        );
        let final_hab = run_atomic_dfm(
            &asm,
            &DfmConfig {
                tooltip: TooltipKind::HAbstraction,
                mode: DfmBuildMode::FinalState,
                ..DfmConfig::default()
            },
        );
        let layer_dcb = run_atomic_dfm(
            &asm,
            &DfmConfig {
                tooltip: TooltipKind::Dcb6Ge,
                mode: DfmBuildMode::LayerByLayerZ,
                ..DfmConfig::default()
            },
        );

        assert!(
            final_dcb.blocked_count > 0,
            "narrow 5.5 Å bore should block bulky DCB6Ge in FinalState"
        );
        assert!(
            final_hab.manufacturability_pct >= final_dcb.manufacturability_pct,
            "slender H-Abstraction ({:.1}%) should reach >= DCB6Ge ({:.1}%)",
            final_hab.manufacturability_pct,
            final_dcb.manufacturability_pct
        );
        assert!(
            layer_dcb.manufacturability_pct > final_dcb.manufacturability_pct + 10.0,
            "LayerByLayerZ ({:.1}%) should unlock deep bore sites blocked in FinalState ({:.1}%)",
            layer_dcb.manufacturability_pct,
            final_dcb.manufacturability_pct
        );
    }
}

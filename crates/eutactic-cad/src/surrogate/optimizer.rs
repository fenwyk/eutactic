//! On-the-fly multi-output Gaussian Process surrogate, 2D trade-space evaluator, and
//! Constrained Expected Improvement Bayesian optimizer for declarative `eutactic` recipes.
//!
//! Zero bundled weights (`0 KB`), `< 5 ms` pure-Rust fit, `< 0.1 ms` slider/point prediction,
//! and strict opt-out to pure uniform grid sweeps (`DesignSweepMode::UniformGridOnly`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eutactic_core::{BuildBudget, MaterializeError};
use eutactic_phys::{
    ForceFieldTopology, StiffnessProbeConfig, TwoScaleDeltaPotential, compute_mate_pmf,
    compute_mate_pmf_with_delta, compute_part_stiffness_6x6, compute_part_stiffness_6x6_with_delta,
    evaluate_forces, evaluate_forces_with_two_scale_delta,
};
use serde::{Deserialize, Serialize};

use crate::recipe::{AssemblyRecipe, build_recipe};

use super::gp::{
    GaussianProcess, GpConfig, GpPrediction, LooValidation, SurrogateError, SurrogateKernel,
    expected_improvement, normal_cdf,
};

/// Plain-language explanation rendered in Preferences and the Design Sweep tab.
pub const DESIGN_SWEEP_SURROGATE_UI_EXPLANATION: &str = "Fits a pure-Rust Gaussian Process (0 KB bundled weights, < 5 ms fit) online from exact recipe evaluations to show instant 2D trade-space previews while tuning parameters and suggest next Expected-Improvement points. Exact Atomic DRC and force evaluations still gate every reported or applied design; turn off to run uniform grid sweeps only.";

/// Default target inter-part atomic clearance (`Å`, graphite/diamondoid vdW sweet spot `0.345 nm`).
pub const DEFAULT_TARGET_CLEARANCE_A: f64 = 3.45;

/// One bounded continuous recipe parameter swept by the Design-Space Surrogate & Optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignAxis {
    /// Recipe `[params.<name>]` key.
    pub name: String,
    /// Plain-language display label.
    pub label: String,
    /// Display unit (e.g. `"Å"`, `"°"`, or empty).
    pub unit: String,
    /// Lower sweep bound in canonical recipe units.
    pub min: f64,
    /// Upper sweep bound in canonical recipe units.
    pub max: f64,
}

impl DesignAxis {
    /// Creates a [`DesignAxis`] directly from a recipe parameter entry and explicit bounds.
    pub fn from_recipe(
        recipe: &AssemblyRecipe,
        param_name: &str,
        min: f64,
        max: f64,
    ) -> Result<Self, SurrogateError> {
        let lo = min.min(max);
        let hi = min.max(max);
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() < 1.0e-9 {
            return Err(SurrogateError::InvalidBounds {
                name: param_name.to_string(),
                min: format!("{min}"),
                max: format!("{max}"),
            });
        }
        let (label, unit) = recipe.params.get(param_name).map_or_else(
            || (param_name.to_string(), String::new()),
            |p| {
                (
                    p.label.clone().unwrap_or_else(|| param_name.to_string()),
                    p.unit.clone().unwrap_or_default(),
                )
            },
        );
        Ok(Self {
            name: param_name.to_string(),
            label,
            unit,
            min: lo,
            max: hi,
        })
    }

    /// Maps a physical parameter value to `[0, 1]`.
    #[inline]
    #[must_use]
    pub fn normalize(&self, val: f64) -> f64 {
        let span = self.max - self.min;
        if span.abs() < 1.0e-12 {
            0.5
        } else {
            (val - self.min) / span
        }
    }

    /// Maps a normalized `[0, 1]` coordinate back to physical recipe units.
    #[inline]
    #[must_use]
    pub fn denormalize(&self, u: f64) -> f64 {
        self.min + (self.max - self.min) * u.clamp(0.0, 1.0)
    }
}

/// Optimization objective ranked across exact evaluations and modeled by the GP surrogate.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesignObjective {
    /// Composite nanomechanics objective: `0` DRC errors, optimal vdW clearance (`~3.45 Å`),
    /// low PMF barrier, low peak covalent/steric strain, low 300 K jitter, and low energy/atom.
    #[default]
    BalancedNanomechanics,
    /// Match a specific inter-part atomic clearance (`Å`) with `0` DRC errors.
    TargetClearance {
        /// Desired minimum inter-part atomic clearance in Ångströms (default `3.45 Å`).
        target_a: f64,
    },
    /// Minimize kinematic mate PMF energy barrier (`meV`) with `0` DRC errors.
    MinPmfBarrier,
    /// Minimize peak per-atom covalent/steric strain (`eV/atom`) with `0` DRC errors.
    MinPeakStrain,
    /// Minimize 300 K equipartition positional RMS thermal jitter (`pm`) with `0` DRC errors.
    MinThermalJitter,
    /// Minimize total potential energy per atom (`eV/atom`) with `0` DRC errors.
    MinEnergyPerAtom,
}

impl DesignObjective {
    /// Dropdown selector labels in index order.
    pub const LABELS: &[&str] = &[
        "Balanced Nanomechanics",
        "Target Clearance (0.345 nm)",
        "Min PMF Barrier",
        "Min Peak Strain",
        "Min 300 K Jitter",
        "Min Energy / Atom",
    ];

    /// Dropdown index corresponding to this objective.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::BalancedNanomechanics => 0,
            Self::TargetClearance { .. } => 1,
            Self::MinPmfBarrier => 2,
            Self::MinPeakStrain => 3,
            Self::MinThermalJitter => 4,
            Self::MinEnergyPerAtom => 5,
        }
    }

    /// Reconstructs an objective from a dropdown index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::TargetClearance {
                target_a: DEFAULT_TARGET_CLEARANCE_A,
            },
            2 => Self::MinPmfBarrier,
            3 => Self::MinPeakStrain,
            4 => Self::MinThermalJitter,
            5 => Self::MinEnergyPerAtom,
            _ => Self::BalancedNanomechanics,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::BalancedNanomechanics => "Balanced Nanomechanics",
            Self::TargetClearance { .. } => "Target Clearance",
            Self::MinPmfBarrier => "Min PMF Barrier",
            Self::MinPeakStrain => "Min Peak Strain",
            Self::MinThermalJitter => "Min 300 K Jitter",
            Self::MinEnergyPerAtom => "Min Energy / Atom",
        }
    }

    /// Parses a CLI `--objective` slug.
    #[must_use]
    pub fn parse_cli(raw: &str, target_clearance_a: Option<f64>) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "balanced" | "default" | "nanomechanics" => Some(Self::BalancedNanomechanics),
            "clearance" | "gap" | "target-clearance" => Some(Self::TargetClearance {
                target_a: target_clearance_a
                    .unwrap_or(DEFAULT_TARGET_CLEARANCE_A)
                    .clamp(1.5, 10.0),
            }),
            "pmf" | "barrier" | "pmf-barrier" => Some(Self::MinPmfBarrier),
            "strain" | "peak-strain" => Some(Self::MinPeakStrain),
            "jitter" | "thermal-jitter" => Some(Self::MinThermalJitter),
            "energy" | "energy-per-atom" => Some(Self::MinEnergyPerAtom),
            _ => None,
        }
    }
}

/// Execution mode for parametric design sweeps (explicit opt-out switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesignSweepMode {
    /// Fit an online pure-Rust GP surrogate and propose next points via Constrained Expected
    /// Improvement (`0 KB` bundled weights).
    #[default]
    SurrogateBayesOpt,
    /// Explicit opt-out: run deterministic uniform grid sweeps without surrogate modeling or
    /// Bayesian acquisition.
    UniformGridOnly,
}

impl DesignSweepMode {
    /// Plain-language display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SurrogateBayesOpt => "GP Surrogate + Bayes Opt",
            Self::UniformGridOnly => "Uniform Grid Only (Off)",
        }
    }
}

/// Provenance of an exact evaluated design point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleProvenance {
    /// Low-discrepancy space-filling initial sample seeding the GP surrogate.
    InitialSpaceFilling,
    /// Point selected by maximizing Constrained Expected Improvement (`EI_c`).
    BayesianExpectedImprovement,
    /// Point evaluated on a uniform deterministic parameter grid (`Surrogate Off`).
    UniformGrid,
    /// Point explicitly clicked or entered by the user.
    ManualPoint,
}

impl SampleProvenance {
    /// Short badge label for tables and CLI output.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::InitialSpaceFilling => "Init",
            Self::BayesianExpectedImprovement => "Bayes EI",
            Self::UniformGrid => "Grid",
            Self::ManualPoint => "Manual",
        }
    }
}

/// Configuration for exact recipe evaluations and Bayesian optimization loops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignSweepConfig {
    /// Surrogate + Bayesian optimization vs. uniform grid opt-out.
    pub mode: DesignSweepMode,
    /// Target scalarization objective.
    pub objective: DesignObjective,
    /// Covariance kernel family for the GP surrogate.
    pub kernel: SurrogateKernel,
    /// Number of initial space-filling samples (or 1D grid points when `UniformGridOnly`).
    pub init_samples: usize,
    /// Number of sequential Constrained Expected Improvement evaluations (`0` for fit-only).
    pub bo_steps: usize,
    /// Whether to compute fast rigid kinematic PMF barriers (`meV`) on mated assemblies.
    pub include_pmf: bool,
    /// Number of rigid pose samples along mate 0 when `include_pmf` is `true` (`5..=25`).
    pub pmf_samples: usize,
    /// Whether to run fast rigid 300 K `6×6` stiffness & thermal jitter probes (`pm`) on
    /// multi-part assemblies.
    pub include_thermal_jitter: bool,
    /// Hard atom circuit-breaker budget per evaluated design point.
    pub max_atoms: usize,
}

impl Default for DesignSweepConfig {
    fn default() -> Self {
        Self {
            mode: DesignSweepMode::SurrogateBayesOpt,
            objective: DesignObjective::BalancedNanomechanics,
            kernel: SurrogateKernel::Matern52,
            init_samples: 6,
            bo_steps: 4,
            include_pmf: false,
            pmf_samples: 9,
            include_thermal_jitter: false,
            max_atoms: 400_000,
        }
    }
}

/// One **exact** evaluated design point from deterministic recipe build, Atomic DRC, and physics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignEvalPoint {
    /// Exact parameter coordinates in `axes` order.
    pub coords: Vec<f64>,
    /// How this point was chosen (`Init`, `Bayes EI`, `Grid`, or `Manual`).
    pub provenance: SampleProvenance,
    /// Built atom count at these parameter values.
    pub atom_count: usize,
    /// Hard Atomic DRC error count (`0` = structurally valid).
    pub drc_errors: usize,
    /// Atomic DRC warning count.
    pub drc_warnings: usize,
    /// Minimum inter-part atomic clearance (`Å`), if multi-part.
    pub min_clearance_a: Option<f64>,
    /// Rigid kinematic PMF barrier (`meV`) along mate 0, if requested and mated.
    pub pmf_barrier_mev: Option<f64>,
    /// Peak per-atom covalent/steric strain energy (`eV/atom`).
    pub peak_strain_ev: f64,
    /// 300 K equipartition 3D positional RMS thermal jitter (`pm`), if requested and confined.
    pub thermal_jitter_pm: Option<f64>,
    /// Total potential energy normalized per atom (`eV/atom`).
    pub energy_per_atom_ev: f64,
    /// Composite scalar objective score (lower is better; exact deterministic function of metrics).
    pub objective_score: f64,
}

/// Instant (`< 0.1 ms`) multi-output Gaussian Process prediction at any parameter coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignPrediction {
    /// Physical parameter coordinates evaluated.
    pub coords: Vec<f64>,
    /// Predicted composite objective score (`mean ± 1σ`, lower is better).
    pub objective_score: GpPrediction,
    /// Predicted probability that Atomic DRC reports `0` hard errors (`0.0..=1.0`).
    pub p_drc_clean: f64,
    /// Predicted minimum inter-part clearance (`Å`), if modeled.
    pub min_clearance_a: Option<GpPrediction>,
    /// Predicted kinematic PMF barrier (`meV`), if modeled.
    pub pmf_barrier_mev: Option<GpPrediction>,
    /// Predicted peak per-atom strain energy (`eV/atom`).
    pub peak_strain_ev: GpPrediction,
    /// Predicted 300 K thermal positional RMS jitter (`pm`), if modeled.
    pub thermal_jitter_pm: Option<GpPrediction>,
    /// Predicted potential energy per atom (`eV/atom`).
    pub energy_per_atom_ev: GpPrediction,
    /// Constrained Expected Improvement `EI_c(x) = EI(x) · P(DRC = 0 | x)`.
    pub expected_improvement: f64,
    /// Euclidean distance in normalized `[0, 1]^d` space to the closest exact observation.
    pub min_norm_distance: f64,
}

/// One Bayesian next-evaluation recommendation ranked by Constrained Expected Improvement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesianSuggestion {
    /// Recommended physical parameter coordinates in `axes` order.
    pub coords: Vec<f64>,
    /// Constrained Expected Improvement acquisition score.
    pub constrained_ei: f64,
    /// Full multi-output GP prediction at this candidate.
    pub prediction: DesignPrediction,
    /// Plain-language rationale explaining why this point was suggested.
    pub reason: String,
}

/// Dense 1D posterior slice along a single swept axis for instant curve + `±1σ` band rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Curve1DPoint {
    /// Physical coordinate along the swept axis.
    pub x: f64,
    /// Instant GP prediction at `x`.
    pub prediction: DesignPrediction,
}

/// Instant 2D trade-space grid (`nx × ny`) evaluated from a fitted [`DesignSweepSurrogate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeSpaceGrid2D {
    /// Index of the X parameter in `surrogate.axes`.
    pub axis_x: usize,
    /// Index of the Y parameter in `surrogate.axes`.
    pub axis_y: usize,
    /// Grid resolution along X.
    pub nx: usize,
    /// Grid resolution along Y.
    pub ny: usize,
    /// Physical X coordinates (length `nx`).
    pub xs: Vec<f64>,
    /// Physical Y coordinates (length `ny`).
    pub ys: Vec<f64>,
    /// Row-major (`iy * nx + ix`) GP predictions across the 2D plane.
    pub cells: Vec<DesignPrediction>,
    /// Grid index with the best predicted DRC-clean objective score.
    pub best_predicted_cell: Option<usize>,
    /// Grid index with the highest Constrained Expected Improvement.
    pub max_ei_cell: Option<usize>,
}

/// On-the-fly multi-output Gaussian Process surrogate trained purely from exact evaluations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignSweepSurrogate {
    /// Parameter axes and bounds defining the normalized `[0, 1]^d` design box.
    pub axes: Vec<DesignAxis>,
    /// Active optimization objective.
    pub objective: DesignObjective,
    /// Covariance kernel family.
    pub kernel: SurrogateKernel,
    /// Total number of exact observations fitted.
    pub n_observations: usize,
    /// Number of exact `0`-DRC-error observations fitted.
    pub n_clean_observations: usize,
    /// Best exact `0`-DRC-error objective score observed so far (`None` if all had DRC errors).
    pub best_clean_score: Option<f64>,
    /// Best exact objective score across all points (fallback incumbent when no clean point exists).
    pub best_any_score: f64,
    /// Wall-clock time taken to fit all GP channels (`ms`; `0.0` on targets without monotonic clock).
    pub fit_time_ms: f64,
    /// Normalized `[0, 1]^d` coordinates of all exact observations (for novelty & distance checks).
    norm_observed: Vec<Vec<f64>>,
    /// Composite objective GP (fitted on DRC-clean points when `>= 3` exist to avoid clash spikes).
    score_gp: GaussianProcess,
    /// Smooth DRC feasibility GP over all points (`1.0` when `drc_errors == 0`, decaying smoothly).
    feasibility_gp: GaussianProcess,
    /// Optional minimum inter-part clearance (`Å`) GP.
    clearance_gp: Option<GaussianProcess>,
    /// Optional kinematic PMF barrier (`meV`) GP.
    pmf_gp: Option<GaussianProcess>,
    /// Peak per-atom strain energy (`eV/atom`) GP (fitted in log1p-compressed space for robustness).
    peak_strain_gp: GaussianProcess,
    /// Optional 300 K thermal positional jitter (`pm`) GP (fitted in log1p-compressed space).
    jitter_gp: Option<GaussianProcess>,
    /// Energy per atom (`eV/atom`) GP.
    energy_gp: GaussianProcess,
}

impl DesignSweepSurrogate {
    /// Fits the multi-output GP surrogate online from exact [`DesignEvalPoint`] observations.
    pub fn fit(
        axes: Vec<DesignAxis>,
        points: &[DesignEvalPoint],
        objective: DesignObjective,
        kernel: SurrogateKernel,
    ) -> Result<Self, SurrogateError> {
        if axes.is_empty() {
            return Err(SurrogateError::DimensionMismatch);
        }
        if points.is_empty() {
            return Err(SurrogateError::EmptyDataset);
        }
        let dim = axes.len();
        if points.iter().any(|p| p.coords.len() != dim) {
            return Err(SurrogateError::DimensionMismatch);
        }

        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();

        let norm_observed: Vec<Vec<f64>> = points
            .iter()
            .map(|p| {
                axes.iter()
                    .zip(p.coords.iter())
                    .map(|(ax, &v)| ax.normalize(v))
                    .collect()
            })
            .collect();

        let gp_cfg = GpConfig {
            kernel,
            ..GpConfig::default()
        };

        let clean_indices: Vec<usize> = points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.drc_errors == 0)
            .map(|(i, _)| i)
            .collect();
        let n_clean = clean_indices.len();

        let best_clean_score = clean_indices
            .iter()
            .map(|&i| points[i].objective_score)
            .fold(None, |acc: Option<f64>, v| {
                Some(acc.map_or(v, |cur| cur.min(v)))
            });
        let best_any_score = points
            .iter()
            .map(|p| p.objective_score)
            .fold(f64::INFINITY, f64::min);

        // Fit the objective GP on DRC-clean points when >= 3 exist so severe 1/r^12 clash spikes
        // never pollute smooth predictions inside the feasible design pocket.
        let score_gp = if n_clean >= 3 {
            let xs_clean: Vec<Vec<f64>> = clean_indices
                .iter()
                .map(|&i| norm_observed[i].clone())
                .collect();
            let ys_clean: Vec<f64> = clean_indices
                .iter()
                .map(|&i| points[i].objective_score)
                .collect();
            GaussianProcess::fit(&xs_clean, &ys_clean, &gp_cfg)?
        } else {
            let ys_all: Vec<f64> = points
                .iter()
                .map(|p| compress_score_for_gp(p.objective_score))
                .collect();
            GaussianProcess::fit(&norm_observed, &ys_all, &gp_cfg)?
        };

        // Smooth continuous feasibility target in [0, 1]: 1.0 when DRC-clean, smoothly decaying.
        let feas_targets: Vec<f64> = points.iter().map(feasibility_target).collect();
        let feasibility_gp = GaussianProcess::fit(&norm_observed, &feas_targets, &gp_cfg)?;

        // Fit optional physical output channels over every point that measured them.
        let clearance_gp =
            fit_optional_channel(&norm_observed, points, &gp_cfg, |p| p.min_clearance_a)?;
        let pmf_gp = fit_optional_channel(&norm_observed, points, &gp_cfg, |p| {
            p.pmf_barrier_mev.map(|v| v.max(0.0).ln_1p())
        })?;
        let jitter_gp = fit_optional_channel(&norm_observed, points, &gp_cfg, |p| {
            p.thermal_jitter_pm.map(|v| v.max(0.0).ln_1p())
        })?;

        let strain_targets: Vec<f64> = points
            .iter()
            .map(|p| p.peak_strain_ev.max(0.0).ln_1p())
            .collect();
        let peak_strain_gp = GaussianProcess::fit(&norm_observed, &strain_targets, &gp_cfg)?;

        // Winsorize extreme repulsive clash energies when fitting the energy/atom display channel.
        let energy_targets: Vec<f64> = points
            .iter()
            .map(|p| p.energy_per_atom_ev.clamp(-25.0, 25.0))
            .collect();
        let energy_gp = GaussianProcess::fit(&norm_observed, &energy_targets, &gp_cfg)?;

        #[cfg(not(target_arch = "wasm32"))]
        let fit_time_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        #[cfg(target_arch = "wasm32")]
        let fit_time_ms = 0.0;

        Ok(Self {
            axes,
            objective,
            kernel,
            n_observations: points.len(),
            n_clean_observations: n_clean,
            best_clean_score,
            best_any_score,
            fit_time_ms,
            norm_observed,
            score_gp,
            feasibility_gp,
            clearance_gp,
            pmf_gp,
            peak_strain_gp,
            jitter_gp,
            energy_gp,
        })
    }

    /// Evaluates the multi-output GP surrogate at physical coordinates `coords` in `< 0.05 ms`.
    #[must_use]
    pub fn predict_point(&self, coords: &[f64]) -> DesignPrediction {
        let u: Vec<f64> = self
            .axes
            .iter()
            .zip(coords.iter())
            .map(|(ax, &v)| ax.normalize(v))
            .collect();
        self.predict_norm(&u, coords)
    }

    /// Evaluates the surrogate directly at the current parameter values of `recipe` (`< 0.05 ms`).
    ///
    /// Returns `None` if any swept axis key is missing from `recipe.params`.
    #[must_use]
    pub fn predict_recipe(&self, recipe: &AssemblyRecipe) -> Option<DesignPrediction> {
        let mut coords = Vec::with_capacity(self.axes.len());
        for ax in &self.axes {
            coords.push(recipe.params.get(&ax.name)?.value);
        }
        Some(self.predict_point(&coords))
    }

    fn predict_norm(&self, u: &[f64], coords: &[f64]) -> DesignPrediction {
        let score_pred = self.score_gp.predict(u);
        let feas_pred = self.feasibility_gp.predict(u);
        let p_drc_clean = if self.n_clean_observations == self.n_observations {
            // Every exact evaluation so far is DRC-clean; still attenuate slightly far from data.
            feas_pred.mean.clamp(0.55, 0.995)
        } else if self.n_clean_observations == 0 {
            // No DRC-clean points observed yet: use calibrated tail probability above 0.78 threshold.
            let sigma = feas_pred.std_dev.max(0.10);
            normal_cdf((feas_pred.mean - 0.78) / sigma).clamp(0.01, 0.95)
        } else {
            let sigma = feas_pred.std_dev.max(0.08);
            normal_cdf((feas_pred.mean - 0.72) / sigma).clamp(0.005, 0.995)
        };

        let clearance = self.clearance_gp.as_ref().map(|gp| {
            let p = gp.predict(u);
            GpPrediction {
                mean: p.mean.max(0.0),
                std_dev: p.std_dev,
            }
        });
        let pmf = self
            .pmf_gp
            .as_ref()
            .map(|gp| uncompress_log1p(gp.predict(u)));
        let peak_strain = uncompress_log1p(self.peak_strain_gp.predict(u));
        let jitter = self
            .jitter_gp
            .as_ref()
            .map(|gp| uncompress_log1p(gp.predict(u)));
        let energy = self.energy_gp.predict(u);

        let min_norm_distance = self
            .norm_observed
            .iter()
            .map(|obs| l2_dist(u, obs))
            .fold(f64::INFINITY, f64::min);

        let expected_improvement = if let Some(best_clean) = self.best_clean_score {
            let xi = 0.015 * score_pred.std_dev.max(0.05);
            let ei = expected_improvement(score_pred.mean, score_pred.std_dev, best_clean, xi);
            ei * p_drc_clean
        } else {
            // No DRC-clean point found yet: steer strongly toward highest feasibility UCB + low score.
            let best_comp = compress_score_for_gp(self.best_any_score);
            let ei = expected_improvement(score_pred.mean, score_pred.std_dev, best_comp, 0.02);
            (p_drc_clean + 0.35 * feas_pred.std_dev) * (1.0 + ei)
        };

        DesignPrediction {
            coords: coords.to_vec(),
            objective_score: score_pred,
            p_drc_clean,
            min_clearance_a: clearance,
            pmf_barrier_mev: pmf,
            peak_strain_ev: peak_strain,
            thermal_jitter_pm: jitter,
            energy_per_atom_ev: energy,
            expected_improvement,
            min_norm_distance,
        }
    }

    /// Evaluates a dense 1D slice (`n` points) along `axis_idx` while holding other axes at
    /// `fixed_coords` (takes `< 0.2 ms` for `n = 48`).
    #[must_use]
    pub fn evaluate_curve_1d(
        &self,
        axis_idx: usize,
        fixed_coords: &[f64],
        n: usize,
    ) -> Vec<Curve1DPoint> {
        let Some(ax) = self.axes.get(axis_idx) else {
            return Vec::new();
        };
        let count = n.clamp(5, 128);
        let mut base = if fixed_coords.len() == self.axes.len() {
            fixed_coords.to_vec()
        } else {
            self.axes.iter().map(|a| 0.5 * (a.min + a.max)).collect()
        };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let t = (i as f64) / ((count - 1) as f64);
            let x = ax.denormalize(t);
            base[axis_idx] = x;
            out.push(Curve1DPoint {
                x,
                prediction: self.predict_point(&base),
            });
        }
        out
    }

    /// Evaluates an instant 2D trade-space grid (`nx × ny`, typically `16×16` or `20×20` in `< 2 ms`).
    #[must_use]
    pub fn evaluate_grid_2d(
        &self,
        axis_x: usize,
        axis_y: usize,
        fixed_coords: &[f64],
        nx: usize,
        ny: usize,
    ) -> Option<TradeSpaceGrid2D> {
        let ax_x = self.axes.get(axis_x)?;
        let ax_y = self.axes.get(axis_y)?;
        if axis_x == axis_y {
            return None;
        }
        let gx = nx.clamp(4, 48);
        let gy = ny.clamp(4, 48);
        let xs: Vec<f64> = (0..gx)
            .map(|i| ax_x.denormalize((i as f64) / ((gx - 1) as f64)))
            .collect();
        let ys: Vec<f64> = (0..gy)
            .map(|j| ax_y.denormalize((j as f64) / ((gy - 1) as f64)))
            .collect();

        let mut base = if fixed_coords.len() == self.axes.len() {
            fixed_coords.to_vec()
        } else {
            self.axes.iter().map(|a| 0.5 * (a.min + a.max)).collect()
        };

        let mut cells = Vec::with_capacity(gx * gy);
        let mut best_cell: Option<(usize, f64)> = None;
        let mut max_ei_cell: Option<(usize, f64)> = None;

        for (iy, &y) in ys.iter().enumerate() {
            base[axis_y] = y;
            for (ix, &x) in xs.iter().enumerate() {
                base[axis_x] = x;
                let pred = self.predict_point(&base);
                let idx = iy * gx + ix;

                // Feasibility-weighted objective ranking for best predicted trade-space cell.
                let eff_score = pred.objective_score.mean + (1.0 - pred.p_drc_clean) * 8.0;
                if best_cell.is_none_or(|(_, s)| eff_score < s) {
                    best_cell = Some((idx, eff_score));
                }
                if max_ei_cell.is_none_or(|(_, ei)| pred.expected_improvement > ei) {
                    max_ei_cell = Some((idx, pred.expected_improvement));
                }
                cells.push(pred);
            }
        }

        Some(TradeSpaceGrid2D {
            axis_x,
            axis_y,
            nx: gx,
            ny: gy,
            xs,
            ys,
            cells,
            best_predicted_cell: best_cell.map(|(i, _)| i),
            max_ei_cell: max_ei_cell.map(|(i, _)| i),
        })
    }

    /// Proposes up to `count` diverse next exact evaluations maximizing Constrained Expected
    /// Improvement (`EI_c`) via low-discrepancy global search + local coordinate refinement.
    #[must_use]
    pub fn suggest_next_candidates(&self, count: usize) -> Vec<BayesianSuggestion> {
        let k = count.clamp(1, 6);
        let dim = self.axes.len();
        if dim == 0 {
            return Vec::new();
        }

        let n_pool = if dim == 1 { 256 } else { 640 };
        let pool = generate_halton_unit_points(dim, n_pool, 7);

        let mut scored: Vec<(Vec<f64>, f64)> = pool
            .into_iter()
            .filter(|u| self.min_dist_to_observed(u) >= 0.025)
            .map(|u| {
                let coords = self.denormalize_vec(&u);
                let ei = self.predict_norm(&u, &coords).expected_improvement;
                (u, ei)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Refine the top 10 global candidates via fast local coordinate hill-climbing.
        let mut refined: Vec<(Vec<f64>, f64)> = Vec::new();
        for (mut u, mut ei) in scored.into_iter().take(10) {
            for &step in &[0.06_f64, 0.025, 0.009] {
                let mut improved = true;
                let mut iter = 0;
                while improved && iter < 4 {
                    improved = false;
                    iter += 1;
                    for d in 0..dim {
                        let base = u[d];
                        for dir in [-1.0_f64, 1.0_f64] {
                            let cand_val = (base + dir * step).clamp(0.0, 1.0);
                            if (cand_val - base).abs() < 1.0e-9 {
                                continue;
                            }
                            let mut cand_u = u.clone();
                            cand_u[d] = cand_val;
                            if self.min_dist_to_observed(&cand_u) < 0.025 {
                                continue;
                            }
                            let coords = self.denormalize_vec(&cand_u);
                            let cand_ei = self.predict_norm(&cand_u, &coords).expected_improvement;
                            if cand_ei > ei {
                                u = cand_u;
                                ei = cand_ei;
                                improved = true;
                            }
                        }
                    }
                }
            }
            refined.push((u, ei));
        }

        refined.sort_by(|a, b| b.1.total_cmp(&a.1));

        let min_batch_sep = if dim == 1 { 0.07 } else { 0.12 };
        let mut selected_u: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut suggestions: Vec<BayesianSuggestion> = Vec::with_capacity(k);

        for (u, ei) in refined {
            if suggestions.len() >= k {
                break;
            }
            if selected_u.iter().any(|s| l2_dist(&u, s) < min_batch_sep) {
                continue;
            }
            let coords = self.denormalize_vec(&u);
            let pred = self.predict_norm(&u, &coords);
            let reason = format_suggestion_reason(&pred, self.n_clean_observations > 0);
            selected_u.push(u);
            suggestions.push(BayesianSuggestion {
                coords,
                constrained_ei: ei,
                prediction: pred,
                reason,
            });
        }

        // Fallback if the design space is saturated: pick farthest unvisited space-filling point.
        if suggestions.is_empty() {
            let fallback_pool = generate_halton_unit_points(dim, 64, 19);
            if let Some(best_u) = fallback_pool.into_iter().max_by(|a, b| {
                self.min_dist_to_observed(a)
                    .total_cmp(&self.min_dist_to_observed(b))
            }) {
                let coords = self.denormalize_vec(&best_u);
                let pred = self.predict_norm(&best_u, &coords);
                suggestions.push(BayesianSuggestion {
                    coords,
                    constrained_ei: pred.expected_improvement,
                    reason: "Space-filling exploration point in least-sampled region".to_string(),
                    prediction: pred,
                });
            }
        }

        suggestions
    }

    /// Exact closed-form LOO-CV diagnostics for the composite objective GP.
    #[must_use]
    pub fn score_loo(&self) -> Option<LooValidation> {
        self.score_gp.loo_validation()
    }

    /// Exact closed-form LOO-CV diagnostics for the minimum clearance GP (if multi-part).
    #[must_use]
    pub fn clearance_loo(&self) -> Option<LooValidation> {
        self.clearance_gp
            .as_ref()
            .and_then(GaussianProcess::loo_validation)
    }

    /// Exact closed-form LOO-CV diagnostics for the peak strain GP (in `ln(1 + eV)` space).
    #[must_use]
    pub fn peak_strain_loo(&self) -> Option<LooValidation> {
        self.peak_strain_gp.loo_validation()
    }

    /// Exact closed-form LOO-CV diagnostics for the energy/atom GP.
    #[must_use]
    pub fn energy_loo(&self) -> Option<LooValidation> {
        self.energy_gp.loo_validation()
    }

    /// Fitted ARD lengthscales of the primary objective GP (larger = less sensitive parameter).
    #[must_use]
    pub fn objective_lengthscales(&self) -> &[f64] {
        self.score_gp.lengthscales()
    }

    fn min_dist_to_observed(&self, u: &[f64]) -> f64 {
        self.norm_observed
            .iter()
            .map(|obs| l2_dist(u, obs))
            .fold(f64::INFINITY, f64::min)
    }

    fn denormalize_vec(&self, u: &[f64]) -> Vec<f64> {
        self.axes
            .iter()
            .zip(u.iter())
            .map(|(ax, &ui)| ax.denormalize(ui))
            .collect()
    }
}

/// Complete serializable result of a 1D or N-D Parametric Design Sweep & Bayesian Optimization
/// session (shared across `eutactic` CLI, native Workbench, and `wasm32` Web Worker).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignSweepReport {
    /// Name of the swept recipe.
    pub recipe_name: String,
    /// Swept parameter axes (`1..=4`).
    pub axes: Vec<DesignAxis>,
    /// Execution mode (`SurrogateBayesOpt` vs. `UniformGridOnly` opt-out).
    pub mode: DesignSweepMode,
    /// Active optimization objective.
    pub objective: DesignObjective,
    /// All **exact** evaluated design points (never unverified surrogate points).
    pub points: Vec<DesignEvalPoint>,
    /// Index into `points` of the best **exact** design point (always prefers `drc_errors == 0`).
    pub best_idx: Option<usize>,
    /// Online multi-output GP surrogate (`None` when `mode == UniformGridOnly` or `< 3` points).
    pub surrogate: Option<DesignSweepSurrogate>,
    /// Top next Constrained Expected Improvement recommendations (`empty` when surrogate is off).
    pub suggestions: Vec<BayesianSuggestion>,
    /// Whether rigid kinematic PMF barriers were evaluated on each point.
    pub include_pmf: bool,
    /// Whether rigid 300 K thermal jitter probes were evaluated on each point.
    pub include_thermal_jitter: bool,
}

impl DesignSweepReport {
    /// Primary swept parameter key (axis 0), for compact 1D summaries.
    #[must_use]
    pub fn primary_param_name(&self) -> &str {
        self.axes.first().map_or("", |a| a.name.as_str())
    }

    /// Primary swept parameter display label (axis 0).
    #[must_use]
    pub fn primary_param_label(&self) -> &str {
        self.axes.first().map_or("", |a| a.label.as_str())
    }

    /// Primary swept parameter unit (axis 0).
    #[must_use]
    pub fn primary_unit(&self) -> &str {
        self.axes.first().map_or("", |a| a.unit.as_str())
    }

    /// Number of exact evaluations with `0` Atomic DRC errors.
    #[must_use]
    pub fn clean_count(&self) -> usize {
        self.points.iter().filter(|p| p.drc_errors == 0).count()
    }

    /// Returns the best **exact** evaluated point, if any.
    #[must_use]
    pub fn best_point(&self) -> Option<&DesignEvalPoint> {
        self.best_idx.and_then(|i| self.points.get(i))
    }
}

/// Evaluates one **exact** parameter vector `coords` on `recipe` via deterministic crystal
/// materialization, Atomic DRC, force/strain evaluation, and optional rigid PMF & 300 K jitter.
pub fn evaluate_recipe_design_point(
    recipe: &AssemblyRecipe,
    axes: &[DesignAxis],
    coords: &[f64],
    provenance: SampleProvenance,
    cfg: &DesignSweepConfig,
    delta: Option<&TwoScaleDeltaPotential>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<DesignEvalPoint, MaterializeError> {
    if cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(MaterializeError::Cancelled);
    }

    let mut trial = recipe.clone();
    for (ax, &val) in axes.iter().zip(coords.iter()) {
        if let Some(p) = trial.params.get_mut(&ax.name) {
            p.value = val;
            if let Some(mn) = p.min
                && val < mn
            {
                p.min = Some(val);
            }
            if let Some(mx) = p.max
                && val > mx
            {
                p.max = Some(val);
            }
        }
    }

    let budget = BuildBudget {
        max_atoms: cfg.max_atoms.max(10_000),
        cancel: cancel.clone(),
    };
    let built = build_recipe(&trial, &budget)
        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;

    if cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(MaterializeError::Cancelled);
    }

    let atom_count = built.assembly.atoms.len();
    let topo = ForceFieldTopology::from_assembly(&built.assembly, &[]);
    let posed = built.assembly.posed_positions();

    // Use Δ-NN when supplied and compatible with every element present; otherwise fall back cleanly to UFF.
    let elements: Vec<_> = built.assembly.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = built.assembly.atoms.iter().map(|a| a.part_id).collect();
    let active_delta = delta.filter(|d| d.inter_pair.supports_elements(&elements));

    let eval = if let Some(d) = active_delta {
        evaluate_forces_with_two_scale_delta(&topo, &posed, &elements, &part_ids, d)
            .unwrap_or_else(|_| evaluate_forces(&topo, &posed))
    } else {
        evaluate_forces(&topo, &posed)
    };

    let energy_per_atom_ev = if atom_count > 0 {
        eval.energy.total_ev / (atom_count as f64)
    } else {
        0.0
    };
    let peak_strain_ev = eval
        .per_atom_strain_ev
        .iter()
        .copied()
        .fold(0.0_f32, f32::max) as f64;

    // Optional fast rigid kinematic PMF barrier (mate 0, relax_steps = 0).
    let pmf_barrier_mev = if cfg.include_pmf && !built.assembly.mates.is_empty() {
        let samples = cfg.pmf_samples.clamp(5, 25);
        let curve = if let Some(d) = active_delta {
            compute_mate_pmf_with_delta(&built.assembly, 0, samples, 0, d)
                .ok()
                .flatten()
        } else {
            compute_mate_pmf(&built.assembly, 0, samples, 0)
        };
        curve.map(|c| c.barrier_ev * 1_000.0)
    } else {
        None
    };

    // Optional fast rigid 300 K thermal positional jitter on the primary movable part (multi-part only).
    let thermal_jitter_pm = if cfg.include_thermal_jitter && built.assembly.parts.len() >= 2 {
        select_primary_movable_part(&built.assembly).and_then(|part_id| {
            let probe_cfg = StiffnessProbeConfig {
                relax_steps: 0,
                temp_k: 300.0,
                ..StiffnessProbeConfig::default()
            };
            let rep = if let Some(d) = active_delta {
                compute_part_stiffness_6x6_with_delta(&built.assembly, part_id, &probe_cfg, d).ok()
            } else {
                compute_part_stiffness_6x6(&built.assembly, part_id, &probe_cfg).ok()
            }?;
            if rep.constrained_dof_count > 0
                && rep.rms_jitter_3d_nm.is_finite()
                && rep.rms_jitter_3d_nm > 1.0e-9
            {
                Some(rep.rms_jitter_3d_nm * 1_000.0)
            } else {
                None
            }
        })
    } else {
        None
    };

    let drc_errors = built.drc.error_count;
    let drc_warnings = built.drc.warning_count;
    let min_clearance_a = built.drc.min_inter_part_clearance_angstrom;
    let objective_score = compute_objective_score(
        cfg.objective,
        drc_errors,
        min_clearance_a,
        pmf_barrier_mev,
        peak_strain_ev,
        thermal_jitter_pm,
        energy_per_atom_ev,
    );

    Ok(DesignEvalPoint {
        coords: coords.to_vec(),
        provenance,
        atom_count,
        drc_errors,
        drc_warnings,
        min_clearance_a,
        pmf_barrier_mev,
        peak_strain_ev,
        thermal_jitter_pm,
        energy_per_atom_ev,
        objective_score,
    })
}

/// Runs a complete 1D or N-D Parametric Design Sweep (either online GP Surrogate + Bayesian
/// Expected Improvement or explicit opt-out Uniform Grid).
pub fn run_design_sweep_session(
    recipe: &AssemblyRecipe,
    axes: Vec<DesignAxis>,
    cfg: &DesignSweepConfig,
    delta: Option<&TwoScaleDeltaPotential>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<DesignSweepReport, MaterializeError> {
    if axes.is_empty() {
        return Err(MaterializeError::InvalidParameters(
            "Select at least one recipe parameter to sweep.".to_string(),
        ));
    }

    let dim = axes.len();
    let mut points: Vec<DesignEvalPoint> = Vec::new();

    match cfg.mode {
        DesignSweepMode::UniformGridOnly => {
            let n_total = cfg.init_samples.clamp(3, 25);
            let unit_samples = generate_uniform_grid_unit_points(dim, n_total);
            for u in unit_samples {
                let coords: Vec<f64> = axes
                    .iter()
                    .zip(u.iter())
                    .map(|(ax, &ui)| ax.denormalize(ui))
                    .collect();
                let pt = evaluate_recipe_design_point(
                    recipe,
                    &axes,
                    &coords,
                    SampleProvenance::UniformGrid,
                    cfg,
                    delta,
                    cancel.clone(),
                )?;
                points.push(pt);
            }
            let best_idx = rank_best_exact_point(&points);
            Ok(DesignSweepReport {
                recipe_name: recipe.name.clone(),
                axes,
                mode: cfg.mode,
                objective: cfg.objective,
                points,
                best_idx,
                surrogate: None,
                suggestions: Vec::new(),
                include_pmf: cfg.include_pmf,
                include_thermal_jitter: cfg.include_thermal_jitter,
            })
        }
        DesignSweepMode::SurrogateBayesOpt => {
            let n_init = cfg.init_samples.clamp(3, 24);
            let n_bo = cfg.bo_steps.min(20);
            let init_u = generate_initial_space_filling_points(dim, n_init);

            for u in init_u {
                let coords: Vec<f64> = axes
                    .iter()
                    .zip(u.iter())
                    .map(|(ax, &ui)| ax.denormalize(ui))
                    .collect();
                let pt = evaluate_recipe_design_point(
                    recipe,
                    &axes,
                    &coords,
                    SampleProvenance::InitialSpaceFilling,
                    cfg,
                    delta,
                    cancel.clone(),
                )?;
                points.push(pt);
            }

            let mut surrogate =
                DesignSweepSurrogate::fit(axes.clone(), &points, cfg.objective, cfg.kernel).ok();

            for _ in 0..n_bo {
                if cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(MaterializeError::Cancelled);
                }
                let Some(ref sur) = surrogate else {
                    break;
                };
                let cands = sur.suggest_next_candidates(1);
                let Some(next) = cands.first() else {
                    break;
                };
                let pt = evaluate_recipe_design_point(
                    recipe,
                    &axes,
                    &next.coords,
                    SampleProvenance::BayesianExpectedImprovement,
                    cfg,
                    delta,
                    cancel.clone(),
                )?;
                points.push(pt);
                surrogate =
                    DesignSweepSurrogate::fit(axes.clone(), &points, cfg.objective, cfg.kernel)
                        .ok();
            }

            let suggestions = surrogate
                .as_ref()
                .map_or_else(Vec::new, |s| s.suggest_next_candidates(3));
            let best_idx = rank_best_exact_point(&points);

            Ok(DesignSweepReport {
                recipe_name: recipe.name.clone(),
                axes,
                mode: cfg.mode,
                objective: cfg.objective,
                points,
                best_idx,
                surrogate,
                suggestions,
                include_pmf: cfg.include_pmf,
                include_thermal_jitter: cfg.include_thermal_jitter,
            })
        }
    }
}

/// Evaluates one additional exact point (`coords`), appends it to `report`, and refits the
/// online GP surrogate + next EI suggestions in `< 5 ms`.
pub fn append_design_sweep_point(
    recipe: &AssemblyRecipe,
    mut report: DesignSweepReport,
    coords: Vec<f64>,
    provenance: SampleProvenance,
    delta: Option<&TwoScaleDeltaPotential>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<DesignSweepReport, MaterializeError> {
    if coords.len() != report.axes.len() {
        return Err(MaterializeError::InvalidParameters(
            "Candidate parameter vector dimensionality does not match the active sweep."
                .to_string(),
        ));
    }
    let kernel = report
        .surrogate
        .as_ref()
        .map_or(SurrogateKernel::Matern52, |s| s.kernel);
    let cfg = DesignSweepConfig {
        mode: report.mode,
        objective: report.objective,
        kernel,
        init_samples: report.points.len().max(3),
        bo_steps: 0,
        include_pmf: report.include_pmf,
        pmf_samples: 9,
        include_thermal_jitter: report.include_thermal_jitter,
        max_atoms: 400_000,
    };

    let pt = evaluate_recipe_design_point(
        recipe,
        &report.axes,
        &coords,
        provenance,
        &cfg,
        delta,
        cancel,
    )?;
    report.points.push(pt);
    report.best_idx = rank_best_exact_point(&report.points);

    if matches!(report.mode, DesignSweepMode::SurrogateBayesOpt) && report.points.len() >= 3 {
        report.surrogate = DesignSweepSurrogate::fit(
            report.axes.clone(),
            &report.points,
            report.objective,
            kernel,
        )
        .ok();
        report.suggestions = report
            .surrogate
            .as_ref()
            .map_or_else(Vec::new, |s| s.suggest_next_candidates(3));
    }

    Ok(report)
}

/// Ranks the best **exact** evaluated point: always prioritizes `drc_errors == 0` (fewest errors
/// first), then lowest [`DesignEvalPoint::objective_score`].
#[must_use]
pub fn rank_best_exact_point(points: &[DesignEvalPoint]) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.drc_errors
                .cmp(&b.drc_errors)
                .then_with(|| a.objective_score.total_cmp(&b.objective_score))
        })
        .map(|(i, _)| i)
}

/// Computes the deterministic composite scalar objective (lower is better) for a design point.
#[must_use]
pub fn compute_objective_score(
    objective: DesignObjective,
    drc_errors: usize,
    min_clearance_a: Option<f64>,
    pmf_barrier_mev: Option<f64>,
    peak_strain_ev: f64,
    thermal_jitter_pm: Option<f64>,
    energy_per_atom_ev: f64,
) -> f64 {
    let drc_penalty = if drc_errors > 0 {
        5.0 + 2.0 * (drc_errors as f64).ln_1p()
    } else {
        0.0
    };
    let strain_clean = peak_strain_ev.clamp(0.0, 100.0);
    let energy_clean = energy_per_atom_ev.clamp(-25.0, 25.0);

    let base = match objective {
        DesignObjective::BalancedNanomechanics => {
            let gap_term = min_clearance_a.map_or(0.0, |g| {
                // Penalize tight clashes (< 3.10 Å) slightly steeper than generous gaps.
                let diff = g - DEFAULT_TARGET_CLEARANCE_A;
                if diff < 0.0 {
                    2.6 * diff.abs()
                } else {
                    1.4 * diff.abs()
                }
            });
            let pmf_term = pmf_barrier_mev.map_or(0.0, |b| 0.25 * (b.max(0.0) / 10.0).ln_1p());
            let strain_term = 0.65 * strain_clean.ln_1p();
            let jitter_term = thermal_jitter_pm.map_or(0.0, |j| 0.25 * (j.max(0.0) / 25.0).ln_1p());
            let energy_term = 0.15 * energy_clean;
            gap_term + pmf_term + strain_term + jitter_term + energy_term
        }
        DesignObjective::TargetClearance { target_a } => {
            let gap_term = min_clearance_a.map_or(0.0, |g| (g - target_a).abs());
            gap_term + 0.05 * strain_clean.ln_1p()
        }
        DesignObjective::MinPmfBarrier => {
            let pmf_term = pmf_barrier_mev.unwrap_or(0.0).max(0.0) / 10.0;
            let gap_guard = min_clearance_a.map_or(0.0, |g| (2.90 - g).max(0.0) * 4.0);
            pmf_term + gap_guard + 0.10 * strain_clean.ln_1p()
        }
        DesignObjective::MinPeakStrain => strain_clean + 0.05 * energy_clean,
        DesignObjective::MinThermalJitter => {
            let jitter_term = thermal_jitter_pm.unwrap_or(0.0).max(0.0) / 10.0;
            jitter_term + 0.05 * strain_clean.ln_1p()
        }
        DesignObjective::MinEnergyPerAtom => energy_clean,
    };

    drc_penalty + base
}

fn feasibility_target(p: &DesignEvalPoint) -> f64 {
    if p.drc_errors == 0 {
        1.0
    } else {
        0.45 / (1.0 + (p.drc_errors as f64).ln_1p())
    }
}

fn compress_score_for_gp(score: f64) -> f64 {
    if score >= 0.0 {
        score.ln_1p()
    } else {
        -(-score).ln_1p()
    }
}

fn uncompress_log1p(pred: GpPrediction) -> GpPrediction {
    let mean_c = pred.mean.clamp(0.0, 12.0);
    let mean = mean_c.exp_m1();
    // Delta-method uncertainty propagation: d/dz (e^z - 1) = e^z
    let std_dev = (mean_c.exp() * pred.std_dev).max(0.0);
    GpPrediction { mean, std_dev }
}

fn fit_optional_channel<F>(
    norm_observed: &[Vec<f64>],
    points: &[DesignEvalPoint],
    cfg: &GpConfig,
    extract: F,
) -> Result<Option<GaussianProcess>, SurrogateError>
where
    F: Fn(&DesignEvalPoint) -> Option<f64>,
{
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (u, pt) in norm_observed.iter().zip(points.iter()) {
        if let Some(v) = extract(pt)
            && v.is_finite()
        {
            xs.push(u.clone());
            ys.push(v);
        }
    }
    if ys.len() < 2 {
        return Ok(None);
    }
    Ok(Some(GaussianProcess::fit(&xs, &ys, cfg)?))
}

fn select_primary_movable_part(assembly: &eutactic_core::Assembly) -> Option<u16> {
    if let Some(mate) = assembly.mates.first() {
        return Some(mate.part_id());
    }
    assembly.parts.iter().find_map(|p| {
        let has_mobile = assembly
            .atoms
            .iter()
            .any(|a| a.part_id == p.id && !a.flags.contains(eutactic_core::AtomFlags::FROZEN));
        has_mobile.then_some(p.id)
    })
}

fn format_suggestion_reason(pred: &DesignPrediction, has_clean_incumbent: bool) -> String {
    let pct = (pred.p_drc_clean * 100.0).round() as u32;
    if !has_clean_incumbent {
        return format!("Highest chance ({pct}%) of finding a 0-error DRC pocket");
    }
    if let Some(gap) = pred.min_clearance_a {
        if pred.min_norm_distance > 0.22 {
            format!(
                "Explores sparse region (est. gap {:.2} Å, {pct}% DRC-clean)",
                gap.mean
            )
        } else {
            format!(
                "Refines sweet spot (est. gap {:.2} ± {:.2} Å, {pct}% DRC-clean)",
                gap.mean, gap.std_dev
            )
        }
    } else if pred.min_norm_distance > 0.22 {
        format!(
            "Explores uncertain region (est. strain {:.2} eV, {pct}% DRC-clean)",
            pred.peak_strain_ev.mean
        )
    } else {
        format!(
            "High Expected Improvement (est. strain {:.2} eV, {pct}% DRC-clean)",
            pred.peak_strain_ev.mean
        )
    }
}

/// Generates deterministic space-filling unit-cube initial points (`[0, 1]^d`).
///
/// In 1D, anchors both endpoints and evenly spaces interior points so the initial GP spans the
/// full interval without boundary extrapolation. In 2D+, combines corner/center coverage with a
/// low-discrepancy Halton sequence for optimal small-budget coverage (`6–12` points).
#[must_use]
pub fn generate_initial_space_filling_points(dim: usize, n: usize) -> Vec<Vec<f64>> {
    if dim == 0 || n == 0 {
        return Vec::new();
    }
    if dim == 1 {
        if n == 1 {
            return vec![vec![0.5]];
        }
        return (0..n)
            .map(|i| vec![(i as f64) / ((n - 1) as f64)])
            .collect();
    }
    let halton = generate_halton_unit_points(dim, n, 1);
    // Stretch slightly toward [0.05, 0.95] so initial samples cover near-boundary trade space.
    halton
        .into_iter()
        .map(|row| row.into_iter().map(|v| 0.05 + 0.90 * v).collect())
        .collect()
}

/// Generates deterministic uniform grid points in `[0, 1]^d` (used in `UniformGridOnly` opt-out).
#[must_use]
pub fn generate_uniform_grid_unit_points(dim: usize, n_budget: usize) -> Vec<Vec<f64>> {
    if dim == 0 || n_budget == 0 {
        return Vec::new();
    }
    if dim == 1 {
        let n = n_budget.max(2);
        return (0..n)
            .map(|i| vec![(i as f64) / ((n - 1) as f64)])
            .collect();
    }
    if dim == 2 {
        let side = (n_budget as f64).sqrt().round().clamp(2.0, 6.0) as usize;
        let mut pts = Vec::with_capacity(side * side);
        for iy in 0..side {
            let y = (iy as f64) / ((side - 1) as f64);
            for ix in 0..side {
                let x = (ix as f64) / ((side - 1) as f64);
                pts.push(vec![x, y]);
            }
        }
        return pts;
    }
    // For 3D–4D uniform opt-out, use a 2-per-axis factorial + center budget.
    let total = 2_usize.pow(dim as u32);
    let mut pts = Vec::with_capacity(total + 1);
    for mask in 0..total {
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            let bit = (mask >> d) & 1;
            v.push(if bit == 0 { 0.15 } else { 0.85 });
        }
        pts.push(v);
    }
    pts.push(vec![0.5; dim]);
    pts.truncate(n_budget.max(total));
    pts
}

/// Deterministic Halton low-discrepancy quasi-random sequence in `[0, 1]^d`.
#[must_use]
pub fn generate_halton_unit_points(dim: usize, count: usize, start_index: usize) -> Vec<Vec<f64>> {
    const PRIMES: [usize; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let idx = start_index + i;
        let mut row = Vec::with_capacity(dim);
        for d in 0..dim {
            let base = PRIMES[d % PRIMES.len()];
            row.push(radical_inverse(idx, base));
        }
        out.push(row);
    }
    out
}

#[inline]
fn radical_inverse(mut n: usize, base: usize) -> f64 {
    let mut inv = 0.0_f64;
    let mut f = 1.0_f64 / (base as f64);
    while n > 0 {
        inv += ((n % base) as f64) * f;
        n /= base;
        f /= base as f64;
    }
    inv
}

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&ai, &bi)| {
            let d = ai - bi;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{RecipeFormat, RecipeTemplate};

    #[test]
    fn bayesian_optimizer_finds_optimal_clearance_on_2d_sleeve_bearing_recipe() {
        let recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(RecipeFormat::Toml),
        )
        .expect("parse sleeve bearing starter recipe");

        let axes = vec![
            DesignAxis::from_recipe(&recipe, "bore_radius", 10.6, 12.8).expect("bore_radius axis"),
            DesignAxis::from_recipe(&recipe, "outer_radius", 19.0, 24.0)
                .expect("outer_radius axis"),
        ];
        let cfg = DesignSweepConfig {
            mode: DesignSweepMode::SurrogateBayesOpt,
            objective: DesignObjective::BalancedNanomechanics,
            kernel: SurrogateKernel::Matern52,
            init_samples: 6,
            bo_steps: 3,
            include_pmf: true,
            pmf_samples: 7,
            include_thermal_jitter: true,
            max_atoms: 200_000,
        };

        let report = run_design_sweep_session(&recipe, axes, &cfg, None, None)
            .expect("run 2D Bayesian sleeve-bearing sweep");

        assert_eq!(report.points.len(), 9);
        assert_eq!(
            report
                .points
                .iter()
                .filter(|p| p.provenance == SampleProvenance::InitialSpaceFilling)
                .count(),
            6
        );
        assert_eq!(
            report
                .points
                .iter()
                .filter(|p| p.provenance == SampleProvenance::BayesianExpectedImprovement)
                .count(),
            3
        );
        assert!(
            report.clean_count() >= 1,
            "expected at least 1 DRC-clean point in sleeve bearing 2D sweep"
        );
        let best = report.best_point().expect("best exact point");
        assert_eq!(best.drc_errors, 0, "best point should be DRC-clean");
        assert!(best.min_clearance_a.is_some());
        assert!(best.pmf_barrier_mev.is_some());
        let any_jitter = report.points.iter().any(|p| p.thermal_jitter_pm.is_some());
        assert!(
            any_jitter,
            "expected thermal jitter on confined bearing points; points = {:#?}",
            report.points
        );

        let sur = report.surrogate.as_ref().expect("fitted GP surrogate");
        assert!(
            sur.fit_time_ms < 50.0,
            "expected sub-50ms GP fit (debug/release), got {:.2} ms",
            sur.fit_time_ms
        );

        // Instant prediction at current recipe parameters + 2D trade-space grid.
        let pred = sur.predict_recipe(&recipe).expect("predict current recipe");
        assert!(pred.p_drc_clean.is_finite());
        assert!(pred.peak_strain_ev.mean >= 0.0);

        let grid = sur
            .evaluate_grid_2d(0, 1, &best.coords, 12, 12)
            .expect("2D trade-space grid");
        assert_eq!(grid.cells.len(), 144);
        assert!(grid.best_predicted_cell.is_some());
        assert!(!report.suggestions.is_empty());

        // Incremental +1 Bayes step refits online without losing history.
        let next_coords = report.suggestions[0].coords.clone();
        let updated = append_design_sweep_point(
            &recipe,
            report,
            next_coords,
            SampleProvenance::BayesianExpectedImprovement,
            None,
            None,
        )
        .expect("append +1 Bayes EI point");
        assert_eq!(updated.points.len(), 10);
        assert!(updated.surrogate.is_some());
    }

    #[test]
    fn uniform_grid_opt_out_skips_surrogate_and_suggestions() {
        let recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(RecipeFormat::Toml),
        )
        .expect("parse starter recipe");

        let axes =
            vec![DesignAxis::from_recipe(&recipe, "outer_radius", 18.0, 22.0).expect("outer axis")];
        let cfg = DesignSweepConfig {
            mode: DesignSweepMode::UniformGridOnly,
            init_samples: 4,
            bo_steps: 4,
            ..DesignSweepConfig::default()
        };

        let report =
            run_design_sweep_session(&recipe, axes, &cfg, None, None).expect("run uniform sweep");
        assert_eq!(report.points.len(), 4);
        assert!(report.surrogate.is_none());
        assert!(report.suggestions.is_empty());
        assert!(
            report
                .points
                .iter()
                .all(|p| p.provenance == SampleProvenance::UniformGrid)
        );
    }

    #[test]
    fn surrogate_serializes_cleanly_for_wasm_worker_bridge() {
        let axes = vec![
            DesignAxis {
                name: "x".into(),
                label: "X".into(),
                unit: "Å".into(),
                min: 10.0,
                max: 20.0,
            },
            DesignAxis {
                name: "y".into(),
                label: "Y".into(),
                unit: "Å".into(),
                min: 5.0,
                max: 15.0,
            },
        ];
        let pts: Vec<DesignEvalPoint> = generate_initial_space_filling_points(2, 8)
            .into_iter()
            .map(|u| {
                let x = axes[0].denormalize(u[0]);
                let y = axes[1].denormalize(u[1]);
                let gap = 2.8 + 0.12 * (x - 10.0) - 0.04 * (y - 10.0).abs();
                let drc = usize::from(gap < 3.05);
                let strain = 0.25 + 0.02 * (x - 15.5).powi(2) + 0.01 * (y - 10.0).powi(2);
                let score = compute_objective_score(
                    DesignObjective::BalancedNanomechanics,
                    drc,
                    Some(gap),
                    Some(12.0 + 3.0 * (gap - 3.45).powi(2)),
                    strain,
                    Some(18.0 + 2.0 * (gap - 3.2).abs()),
                    -1.2,
                );
                DesignEvalPoint {
                    coords: vec![x, y],
                    provenance: SampleProvenance::InitialSpaceFilling,
                    atom_count: 1000,
                    drc_errors: drc,
                    drc_warnings: 0,
                    min_clearance_a: Some(gap),
                    pmf_barrier_mev: Some(12.0 + 3.0 * (gap - 3.45).powi(2)),
                    peak_strain_ev: strain,
                    thermal_jitter_pm: Some(18.0 + 2.0 * (gap - 3.2).abs()),
                    energy_per_atom_ev: -1.2,
                    objective_score: score,
                }
            })
            .collect();

        let sur = DesignSweepSurrogate::fit(
            axes,
            &pts,
            DesignObjective::BalancedNanomechanics,
            SurrogateKernel::Matern52,
        )
        .expect("fit synthetic 2D surrogate");

        let json = serde_json::to_string(&sur).expect("serialize surrogate");
        let roundtrip: DesignSweepSurrogate =
            serde_json::from_str(&json).expect("deserialize surrogate");

        let p1 = sur.predict_point(&[15.2, 10.1]);
        let p2 = roundtrip.predict_point(&[15.2, 10.1]);
        assert!((p1.objective_score.mean - p2.objective_score.mean).abs() < 1.0e-12);
        assert!((p1.p_drc_clean - p2.p_drc_clean).abs() < 1.0e-12);
        assert!(
            sur.clearance_loo().expect("clearance LOO").r2 > 0.90,
            "expected accurate clearance LOO R²"
        );
    }
}

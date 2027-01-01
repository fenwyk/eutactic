//! Strictly $O(3)$- and permutation-invariant Chemical Yield & Side-Reaction Risk Predictor
//! (`EYIELD01`) for Atomic DFM heatmaps and Atomic CAM build-order optimization.
//!
//! Predicts calibrated mechanosynthetic reaction outcomes (`p_success`, `p_failed`,
//! `p_side_reaction`), effective forward activation barrier (`ΔE‡` in eV), peak tooltip force
//! (`F_peak` in nN), and Freitas–Merkle per-step defect probability (`p_err`) from a site's
//! 80-dimensional local 2-hop covalent topology, Cartesian ACE ($L = 0, 1, 2$) atomic density,
//! cylindrical approach-corridor steric profile, tooltip chemistry, and manipulator compliance.
//!
//! **Advisory boundary:** Predictions are strictly advisory design/CAM guidance trained on live
//! hybrid-DFT (`UKS ωB97M-D3(BJ)/def2-SVP` + Δ-distilled `ORB-v3`) reactive mechanosynthesis
//! trajectories (`MIT OR Apache-2.0`). They
//! never mutate physics, never override deterministic 5-axis geometric DFM collisions, and never
//! replace `ExecutionProvenance::LiveReactive` motif verification in the M12 Factory.

use std::path::Path;
#[cfg(feature = "bundled-yield-predictor")]
use std::sync::OnceLock;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::Assembly;
use crate::binary_codec::{
    BinaryCodecError, append_f32_from_f64_slice, append_weights_from_f64_slice, split_envelope,
    write_envelope_header,
};
use crate::cam::{ComplianceClass, SurfaceMotifClass};
use crate::dfm::TooltipKind;
use crate::element::{Atom, AtomFlags, Element, Hybridization};
use crate::spatial::SpatialHash;

/// Binary magic tag for compact mixed `f16`/`f32` chemical yield predictor packs.
pub const EYIELD_MAGIC: &[u8; 8] = b"EYIELD01";

/// Schema version supported by [`ChemicalYieldPredictor`].
pub const EYIELD_SCHEMA_VERSION: u32 = 1;

/// Fixed dimensionality of the $O(3)$- and permutation-invariant site feature vector.
pub const YIELD_FEATURE_DIM: usize = 80;

/// Number of scalar network output channels:
/// `[logit_success, logit_failed, logit_side, raw_barrier, raw_force, raw_log10_perr]`.
pub const YIELD_OUTPUT_DIM: usize = 6;

/// Plain-language UI explanation shown across Atomic DFM, Preferences, and Factory tooltips.
pub const YIELD_PREDICTOR_UI_EXPLANATION: &str = "Advisory local neural model trained on open-shell hybrid-DFT (UKS wB97M-D3(BJ)) + ORB-v3 reactive trajectories (~36 KB with embedded OOD guard, 100% offline). Estimates per-site reaction yield, side-reaction risk, activation barrier, and peak tip force for Atomic DFM heatmaps and CAM step ordering, and warns when sites fall outside the trained motif manifold. Exact 5-axis geometry still gates DFM reachability, and live reactive physics still verifies Factory motifs; turn off for geometry-only DFM and raster CAM order.";

/// User-selectable operating mode for the Chemical Yield & Side-Reaction Risk Predictor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChemicalYieldMode {
    /// Advisory neural yield & side-reaction risk predictions (trained on hybrid-DFT `UKS ωB97M-D3(BJ)` + `ORB-v3` trajectories).
    #[default]
    Neural,
    /// Disabled: run strictly geometric 5-axis DFM reachability and raster CAM order.
    Off,
}

impl ChemicalYieldMode {
    /// Dropdown selector labels in index order.
    pub const LABELS: &[&str] = &["Neural Yield & Risk (Hybrid DFT)", "Off (Geometry Only)"];

    /// Default mode for this Cargo build (`Neural` when `bundled-yield-predictor` is enabled,
    /// otherwise `Off`).
    #[must_use]
    pub const fn default_for_build() -> Self {
        #[cfg(feature = "bundled-yield-predictor")]
        {
            Self::Neural
        }
        #[cfg(not(feature = "bundled-yield-predictor"))]
        {
            Self::Off
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Neural => "Neural Yield & Risk (Hybrid DFT)",
            Self::Off => "Off (Geometry Only)",
        }
    }

    /// Dropdown selector index corresponding to [`Self::LABELS`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Neural => 0,
            Self::Off => 1,
        }
    }

    /// Converts a dropdown index into a [`ChemicalYieldMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Off,
            _ => Self::Neural,
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::Neural => "neural",
            Self::Off => "off",
        }
    }

    /// Parses a CLI slug into a [`ChemicalYieldMode`].
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        let lower = slug.trim().to_ascii_lowercase();
        match lower.as_str() {
            "neural" | "bundled" | "on" | "auto" => Some(Self::Neural),
            "off" | "none" | "geometry" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }

    /// Returns `true` when advisory neural yield prediction is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Neural)
    }
}

/// Qualitative advisory chemical manufacturability risk tier for a surface site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChemicalRiskLevel {
    /// High predicted reaction yield (`P(success) >= 0.90`, `P(side) < 0.04`).
    Low,
    /// Moderate chemical risk (`P(success) in [0.72, 0.90)` or `P(side) in [0.04, 0.12)`).
    Moderate,
    /// Elevated failure or side-reaction risk (`P(success) in [0.45, 0.72)` or `P(side) in [0.12, 0.25)`).
    Elevated,
    /// High chemical failure / side-reaction risk (`P(success) < 0.45` or `P(side) >= 0.25`).
    High,
    /// Sterically unreachable along every 5-axis approach direction (`accessibility == 0`).
    Blocked,
}

impl ChemicalRiskLevel {
    /// Plain-language display label for UI chips, tables, and CLI reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Low => "Low Risk",
            Self::Moderate => "Moderate Risk",
            Self::Elevated => "Elevated Risk",
            Self::High => "High Risk",
            Self::Blocked => "Blocked",
        }
    }
}

/// Plain-language Trust Contract warning emitted whenever an input structure or site falls
/// outside the calibrated training motif manifold of a compact specialist neural model.
pub const OOD_TRUST_WARNING_TEXT: &str =
    "Outside trained motif manifold — verify with external MLIP or DFT.";

/// Epistemic domain-of-applicability classification for a specialist neural prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OodStatus {
    /// Inside the calibrated training motif manifold.
    #[default]
    InDomain,
    /// Near the boundary of the training motif manifold.
    Borderline,
    /// Outside the calibrated training motif manifold; verify with an external MLIP or DFT.
    OutOfDomain,
}

impl OodStatus {
    /// Plain-language display label for UI badges and CLI reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::InDomain => "In Domain",
            Self::Borderline => "Borderline",
            Self::OutOfDomain => "Outside Trained Manifold",
        }
    }

    /// Returns `true` when this prediction lies outside the calibrated training manifold.
    #[must_use]
    pub const fn is_out_of_domain(self) -> bool {
        matches!(self, Self::OutOfDomain)
    }

    /// Returns `true` when this prediction is either `Borderline` or `OutOfDomain`.
    #[must_use]
    pub const fn is_flagged(self) -> bool {
        !matches!(self, Self::InDomain)
    }

    /// Returns the more severe of two domain statuses (`OutOfDomain > Borderline > InDomain`).
    #[must_use]
    pub const fn worst(self, other: Self) -> Self {
        match (self, other) {
            (Self::OutOfDomain, _) | (_, Self::OutOfDomain) => Self::OutOfDomain,
            (Self::Borderline, _) | (_, Self::Borderline) => Self::Borderline,
            (Self::InDomain, Self::InDomain) => Self::InDomain,
        }
    }
}

/// Optional header metadata describing the embedded Spectral Mahalanobis OOD guard inside `EYIELD01`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YieldOodHeader {
    /// Number of orthonormal principal components retained (`1..=feature_dim`).
    pub rank: usize,
    /// RMS Mahalanobis distance threshold for [`OodStatus::Borderline`].
    pub warn_threshold: f64,
    /// RMS Mahalanobis distance threshold for [`OodStatus::OutOfDomain`].
    pub ood_threshold: f64,
    /// Regularized inverse residual variance for the orthogonal complement `⊥ span(basis)`.
    pub inv_residual_var: f64,
}

/// Compact Spectral Mahalanobis epistemic OOD guard over the standardized 80-D site descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldOodGuard {
    /// Calibration thresholds and rank metadata.
    pub header: YieldOodHeader,
    /// Training mean in standardized `x_norm` space (`feature_dim`).
    pub mean: Vec<f64>,
    /// Regularized inverse eigenvalues `1 / (λ_k + ε)` (`rank`).
    pub inv_eigvals: Vec<f64>,
    /// Row-major orthonormal principal basis `[rank, feature_dim]`.
    pub basis: Vec<f64>,
}

impl YieldOodGuard {
    /// Evaluates the exact $O(3)$-invariant RMS Spectral Mahalanobis distance, normalized score
    /// (`d_M / ood_threshold`), and [`OodStatus`] on a standardized feature vector `x_norm`.
    #[must_use]
    pub fn evaluate(&self, x_norm: &[f64]) -> (OodStatus, f64, f64) {
        let d = x_norm.len();
        if d == 0 || self.mean.len() != d || self.header.rank == 0 {
            return (OodStatus::InDomain, 0.0, 0.0);
        }
        let mut norm2 = 0.0_f64;
        for (i, &xv) in x_norm.iter().enumerate() {
            let diff = xv - self.mean.get(i).copied().unwrap_or(0.0);
            norm2 += diff * diff;
        }
        let mut proj2 = 0.0_f64;
        let mut weighted_proj2 = 0.0_f64;
        let rank = self.header.rank;
        for k in 0..rank {
            let row_start = k.saturating_mul(d);
            let Some(row) = self.basis.get(row_start..row_start.saturating_add(d)) else {
                continue;
            };
            let mut dot = 0.0_f64;
            for (j, &u) in row.iter().enumerate() {
                let diff = x_norm.get(j).copied().unwrap_or(0.0)
                    - self.mean.get(j).copied().unwrap_or(0.0);
                dot += u * diff;
            }
            let dot2 = dot * dot;
            proj2 += dot2;
            let inv_ev = self.inv_eigvals.get(k).copied().unwrap_or(0.0);
            weighted_proj2 += dot2 * inv_ev;
        }
        let res2 = (norm2 - proj2).max(0.0);
        let d_f = f64::from(u32::try_from(d).unwrap_or(1));
        let d_m = ((weighted_proj2 + res2 * self.header.inv_residual_var).max(0.0) / d_f).sqrt();
        let ood_thr = self.header.ood_threshold.max(1.0e-6);
        let warn_thr = self.header.warn_threshold.max(1.0e-6);
        let score = d_m / ood_thr;
        let status = if d_m >= ood_thr {
            OodStatus::OutOfDomain
        } else if d_m >= warn_thr {
            OodStatus::Borderline
        } else {
            OodStatus::InDomain
        };
        (status, score, d_m)
    }
}

/// Advisory chemical yield and side-reaction risk prediction for a single surface site or dimer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteYieldPrediction {
    /// Calibrated probability of clean covalent transfer (`TransferSucceeded`, `0.0..=1.0`).
    pub p_success: f32,
    /// Calibrated probability of benign non-transfer (`TransferFailed`, `0.0..=1.0`).
    pub p_failed: f32,
    /// Calibrated probability of unwanted side reaction or tip damage (`0.0..=1.0`).
    pub p_side_reaction: f32,
    /// Predicted effective forward activation barrier `ΔE‡` in `eV` (`>= 0`).
    pub barrier_ev: f32,
    /// Predicted peak tool-tip force during the stroke in `nN` (`>= 0`).
    pub peak_force_nn: f32,
    /// Predicted Freitas–Merkle per-step defect probability `p_err` in `(0.0, 1.0]`.
    pub per_step_error_prob: f64,
    /// Scalar composite risk score in `0.0..=1.0` (`0.0` = clean, `1.0` = blocked/certain failure).
    pub risk_score: f32,
    /// Qualitative advisory risk tier.
    pub risk_level: ChemicalRiskLevel,
    /// Always `true`: marks this prediction as strictly advisory (never replaces live verification).
    pub is_advisory: bool,
    /// Epistemic domain-of-applicability classification from the embedded OOD guard.
    #[serde(default)]
    pub ood_status: OodStatus,
    /// Normalized Mahalanobis OOD ratio (`d_M / ood_threshold`; `>= 1.0` marks `OutOfDomain`).
    #[serde(default)]
    pub ood_score: f32,
}

/// Errors returned while loading, decoding, or validating a [`ChemicalYieldPredictor`].
#[derive(Debug, Error)]
pub enum YieldPredictorError {
    /// Failed to read weight file from disk.
    #[error("Failed to read yield predictor weights: {0}")]
    Io(#[from] std::io::Error),
    /// Binary envelope or `f16` payload error.
    #[error("Invalid EYIELD01 weight container: {0}")]
    Codec(#[from] BinaryCodecError),
    /// Header JSON parsing error.
    #[error("Invalid EYIELD01 metadata header: {0}")]
    Json(#[from] serde_json::Error),
    /// Unsupported schema version or invalid tensor shapes.
    #[error("Invalid yield predictor model: {0}")]
    InvalidModel(String),
    /// Bundled weights were disabled at compile time via `--no-default-features`.
    #[error("Bundled chemical yield predictor weights are disabled in this build.")]
    BundledDisabled,
}

/// Metadata header stored inside an `EYIELD01` weight pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YieldModelMetadata {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Semantic model version tag (e.g. `"v1"`).
    pub version_tag: String,
    /// Ground-truth teacher provenance (e.g. `"orb-v3-conservative-inf-omat + PBE-D3(BJ)"`).
    pub teacher: String,
    /// SPDX license identifier (`"MIT OR Apache-2.0"`).
    pub license: String,
    /// Feature vector width (must equal [`YIELD_FEATURE_DIM`]).
    pub feature_dim: usize,
    /// Hidden layer 1 width.
    pub hidden1: usize,
    /// Hidden layer 2 width.
    pub hidden2: usize,
    /// Hidden layer 3 width.
    pub hidden3: usize,
    /// Output head width (must equal [`YIELD_OUTPUT_DIM`]).
    pub output_dim: usize,
    /// Whether dense weight matrices are stored in IEEE-754 `f16` (`true`) or `f32` (`false`).
    pub weights_f16: bool,
    /// Post-hoc validation temperature scaling factor for the 3-class outcome logits (`> 0`).
    pub logit_temperature: f64,
    /// Scale multiplier applied to `softplus(raw_force)` to produce `nN` (default `10.0`).
    pub force_scale_nn: f64,
    /// Optional embedded Spectral Mahalanobis OOD guard metadata (backward-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_guard: Option<YieldOodHeader>,
}

/// Compact pure-Rust multi-task neural predictor for mechanosynthetic chemical yield,
/// side-reaction risk, activation barrier, peak tip force, and per-step defect probability.
#[derive(Debug, Clone)]
pub struct ChemicalYieldPredictor {
    /// Model metadata & calibration parameters.
    pub meta: YieldModelMetadata,
    /// Feature standardization means (`feature_dim`).
    pub feat_mean: Vec<f64>,
    /// Feature standardization inverse standard deviations (`feature_dim`).
    pub feat_inv_std: Vec<f64>,
    /// Layer 1 weights (`hidden1 * feature_dim`, row-major).
    pub w1: Vec<f64>,
    /// Layer 1 biases (`hidden1`).
    pub b1: Vec<f64>,
    /// Layer 2 weights (`hidden2 * hidden1`, row-major).
    pub w2: Vec<f64>,
    /// Layer 2 biases (`hidden2`).
    pub b2: Vec<f64>,
    /// Layer 3 weights (`hidden3 * hidden2`, row-major).
    pub w3: Vec<f64>,
    /// Layer 3 biases (`hidden3`).
    pub b3: Vec<f64>,
    /// Output head weights (`output_dim * hidden3`, row-major).
    pub w_out: Vec<f64>,
    /// Output head biases (`output_dim`).
    pub b_out: Vec<f64>,
    /// Optional embedded Spectral Mahalanobis epistemic OOD guard.
    pub ood_guard: Option<YieldOodGuard>,
}

impl ChemicalYieldPredictor {
    /// Returns the embedded bundled `EYIELD01` predictor (initialized once per process).
    pub fn bundled() -> Result<&'static Self, YieldPredictorError> {
        #[cfg(feature = "bundled-yield-predictor")]
        {
            static BUNDLED: OnceLock<Result<ChemicalYieldPredictor, String>> = OnceLock::new();
            let res = BUNDLED.get_or_init(|| {
                let bytes: &[u8] =
                    include_bytes!("../../../training/models/chemical_yield_v2.eyield");
                Self::from_bytes(bytes).map_err(|e| e.to_string())
            });
            match res {
                Ok(model) => Ok(model),
                Err(msg) => Err(YieldPredictorError::InvalidModel(msg.clone())),
            }
        }
        #[cfg(not(feature = "bundled-yield-predictor"))]
        {
            Err(YieldPredictorError::BundledDisabled)
        }
    }

    /// Loads a custom `.eyield` pack from `path`, or falls back to [`Self::bundled`] when `None`.
    pub fn load_or_bundled(path: Option<&Path>) -> Result<Self, YieldPredictorError> {
        if let Some(p) = path {
            Self::from_file(p)
        } else {
            Self::bundled().cloned()
        }
    }

    /// Loads an `EYIELD01` predictor from disk.
    pub fn from_file(path: &Path) -> Result<Self, YieldPredictorError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Decodes an `EYIELD01` binary weight pack from bytes (zero `unsafe`, bounds-checked).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, YieldPredictorError> {
        let (hdr_bytes, mut reader) = split_envelope(bytes, EYIELD_MAGIC)?;
        let meta: YieldModelMetadata = serde_json::from_slice(hdr_bytes)?;
        if meta.schema_version != EYIELD_SCHEMA_VERSION {
            return Err(YieldPredictorError::InvalidModel(format!(
                "unsupported schema_version {} (expected {EYIELD_SCHEMA_VERSION})",
                meta.schema_version
            )));
        }
        if meta.feature_dim != YIELD_FEATURE_DIM {
            return Err(YieldPredictorError::InvalidModel(format!(
                "feature_dim {} != {YIELD_FEATURE_DIM}",
                meta.feature_dim
            )));
        }
        if meta.output_dim != YIELD_OUTPUT_DIM {
            return Err(YieldPredictorError::InvalidModel(format!(
                "output_dim {} != {YIELD_OUTPUT_DIM}",
                meta.output_dim
            )));
        }
        if meta.hidden1 == 0 || meta.hidden2 == 0 || meta.hidden3 == 0 {
            return Err(YieldPredictorError::InvalidModel(
                "hidden layer widths must be > 0".to_string(),
            ));
        }
        if !meta.logit_temperature.is_finite() || meta.logit_temperature <= 0.0 {
            return Err(YieldPredictorError::InvalidModel(
                "logit_temperature must be finite and > 0".to_string(),
            ));
        }
        if !meta.force_scale_nn.is_finite() || meta.force_scale_nn <= 0.0 {
            return Err(YieldPredictorError::InvalidModel(
                "force_scale_nn must be finite and > 0".to_string(),
            ));
        }

        let d = meta.feature_dim;
        let h1 = meta.hidden1;
        let h2 = meta.hidden2;
        let h3 = meta.hidden3;
        let o = meta.output_dim;
        let use_f16 = meta.weights_f16;

        let feat_mean = reader.read_f32_as_f64_vec(d)?;
        let feat_inv_std = reader.read_f32_as_f64_vec(d)?;
        let w1 = reader.read_weights_f64(h1.saturating_mul(d), use_f16)?;
        let b1 = reader.read_f32_as_f64_vec(h1)?;
        let w2 = reader.read_weights_f64(h2.saturating_mul(h1), use_f16)?;
        let b2 = reader.read_f32_as_f64_vec(h2)?;
        let w3 = reader.read_weights_f64(h3.saturating_mul(h2), use_f16)?;
        let b3 = reader.read_f32_as_f64_vec(h3)?;
        let w_out = reader.read_weights_f64(o.saturating_mul(h3), use_f16)?;
        let b_out = reader.read_f32_as_f64_vec(o)?;
        let ood_guard = if let Some(ref oh) = meta.ood_guard {
            if oh.rank == 0 || oh.rank > d {
                return Err(YieldPredictorError::InvalidModel(format!(
                    "ood_guard rank {} must be in 1..={d}",
                    oh.rank
                )));
            }
            if !oh.warn_threshold.is_finite()
                || !oh.ood_threshold.is_finite()
                || !oh.inv_residual_var.is_finite()
                || oh.warn_threshold <= 0.0
                || oh.ood_threshold < oh.warn_threshold
                || oh.inv_residual_var < 0.0
            {
                return Err(YieldPredictorError::InvalidModel(
                    "invalid ood_guard calibration thresholds".to_string(),
                ));
            }
            let mean = reader.read_f32_as_f64_vec(d)?;
            let inv_eigvals = reader.read_f32_as_f64_vec(oh.rank)?;
            let basis = reader.read_weights_f64(oh.rank.saturating_mul(d), use_f16)?;
            if !mean
                .iter()
                .chain(&inv_eigvals)
                .chain(&basis)
                .all(|v| v.is_finite())
            {
                return Err(YieldPredictorError::Codec(BinaryCodecError::NonFiniteFloat));
            }
            Some(YieldOodGuard {
                header: oh.clone(),
                mean,
                inv_eigvals,
                basis,
            })
        } else {
            None
        };
        reader.ensure_exhausted()?;

        let all_finite = feat_mean
            .iter()
            .chain(&feat_inv_std)
            .chain(&w1)
            .chain(&b1)
            .chain(&w2)
            .chain(&b2)
            .chain(&w3)
            .chain(&b3)
            .chain(&w_out)
            .chain(&b_out)
            .all(|v| v.is_finite());
        if !all_finite {
            return Err(YieldPredictorError::Codec(BinaryCodecError::NonFiniteFloat));
        }

        Ok(Self {
            meta,
            feat_mean,
            feat_inv_std,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w_out,
            b_out,
            ood_guard,
        })
    }

    /// Serializes this model to the compact `EYIELD01` binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, YieldPredictorError> {
        let mut meta = self.meta.clone();
        meta.ood_guard = self.ood_guard.as_ref().map(|g| g.header.clone());
        let header_bytes = serde_json::to_vec(&meta)?;
        let mut out = Vec::with_capacity(header_bytes.len() + 40_000);
        write_envelope_header(&mut out, EYIELD_MAGIC, &header_bytes)?;
        let use_f16 = meta.weights_f16;
        append_f32_from_f64_slice(&mut out, &self.feat_mean);
        append_f32_from_f64_slice(&mut out, &self.feat_inv_std);
        append_weights_from_f64_slice(&mut out, &self.w1, use_f16, true);
        append_f32_from_f64_slice(&mut out, &self.b1);
        append_weights_from_f64_slice(&mut out, &self.w2, use_f16, true);
        append_f32_from_f64_slice(&mut out, &self.b2);
        append_weights_from_f64_slice(&mut out, &self.w3, use_f16, true);
        append_f32_from_f64_slice(&mut out, &self.b3);
        append_weights_from_f64_slice(&mut out, &self.w_out, use_f16, true);
        append_f32_from_f64_slice(&mut out, &self.b_out);
        if let Some(ref guard) = self.ood_guard {
            append_f32_from_f64_slice(&mut out, &guard.mean);
            append_f32_from_f64_slice(&mut out, &guard.inv_eigvals);
            append_weights_from_f64_slice(&mut out, &guard.basis, use_f16, true);
        }
        Ok(out)
    }

    /// Total number of trainable dense parameters (`w` + `b`, excluding standardization stats).
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w3.len()
            + self.b3.len()
            + self.w_out.len()
            + self.b_out.len()
    }

    /// Evaluates the neural predictor on a pre-extracted 80-D feature vector.
    ///
    /// When `is_geometrically_blocked` is `true` (zero collision-free 5-axis approach rays),
    /// the returned prediction honestly marks the site [`ChemicalRiskLevel::Blocked`] with
    /// `p_success = 0.0` and `per_step_error_prob = 1.0` while still exposing diagnostic barrier
    /// and tip-force estimates.
    #[must_use]
    pub fn predict_features(
        &self,
        features: &[f64; YIELD_FEATURE_DIM],
        is_geometrically_blocked: bool,
    ) -> SiteYieldPrediction {
        let d = self.meta.feature_dim;
        let h1 = self.meta.hidden1;
        let h2 = self.meta.hidden2;
        let h3 = self.meta.hidden3;

        let mut x_norm = [0.0_f64; YIELD_FEATURE_DIM];
        for (i, slot) in x_norm.iter_mut().enumerate() {
            let f = features.get(i).copied().unwrap_or(0.0);
            let m = self.feat_mean.get(i).copied().unwrap_or(0.0);
            let inv_s = self.feat_inv_std.get(i).copied().unwrap_or(1.0);
            *slot = ((f - m) * inv_s).clamp(-12.0, 12.0);
        }

        let a1 = dense_silu(&x_norm, d, &self.w1, &self.b1, h1);
        let a2 = dense_silu(&a1, h1, &self.w2, &self.b2, h2);
        let a3 = dense_silu(&a2, h2, &self.w3, &self.b3, h3);

        let mut out = [0.0_f64; YIELD_OUTPUT_DIM];
        for (o_idx, slot) in out.iter_mut().enumerate() {
            let mut acc = self.b_out.get(o_idx).copied().unwrap_or(0.0);
            let row_start = o_idx.saturating_mul(h3);
            if let Some(row) = self.w_out.get(row_start..row_start.saturating_add(h3)) {
                for (&w, &v) in row.iter().zip(a3.iter()) {
                    acc += w * v;
                }
            }
            *slot = acc;
        }

        let inv_t = 1.0 / self.meta.logit_temperature.max(0.05);
        let l0 = out[0] * inv_t;
        let l1 = out[1] * inv_t;
        let l2 = out[2] * inv_t;
        let l_max = l0.max(l1).max(l2);
        let e0 = (l0 - l_max).exp();
        let e1 = (l1 - l_max).exp();
        let e2 = (l2 - l_max).exp();
        let denom = (e0 + e1 + e2).max(1.0e-30);
        let mut p_success = (e0 / denom).clamp(0.0, 1.0);
        let mut p_failed = (e1 / denom).clamp(0.0, 1.0);
        let mut p_side = (e2 / denom).clamp(0.0, 1.0);

        let barrier_ev = softplus(out[3]).clamp(0.0, 15.0);
        let peak_force_nn = (softplus(out[4]) * self.meta.force_scale_nn).clamp(0.0, 400.0);
        let raw_log10_perr = out[5].clamp(-15.0, 0.0);
        let mut per_step_error_prob = 10.0_f64.powf(raw_log10_perr).clamp(1.0e-15, 1.0);

        // Enforce self-consistency on predicted failures: when the classifier itself predicts
        // non-success (`p_success < 0.50`), keep `per_step_error_prob` bounded below by half the
        // non-success probability without clobbering clean Boltzmann thermal rates (`1e-15..1e-6`)
        // on predicted succeeding strokes.
        let p_non_success = (1.0 - p_success).clamp(0.0, 1.0);
        if p_success < 0.50 {
            per_step_error_prob = per_step_error_prob.max(p_non_success * 0.5);
        }

        let (risk_score, risk_level) = if is_geometrically_blocked {
            p_success = 0.0;
            p_failed = 1.0;
            p_side = 0.0;
            per_step_error_prob = 1.0;
            (1.0_f64, ChemicalRiskLevel::Blocked)
        } else {
            // Composite risk score weights side reactions (irreversible covalent defects) more
            // heavily than benign non-transfer, plus a gentle barrier/force stress contribution.
            let chem_risk = ((1.0 - p_success) + 0.5 * p_side).clamp(0.0, 1.0);
            let barrier_stress = ((barrier_ev - 0.60) / 3.0).clamp(0.0, 0.25);
            let score = (chem_risk.max(chem_risk * 0.85 + barrier_stress)).clamp(0.0, 1.0);
            let level = if p_success < 0.45 || p_side >= 0.25 {
                ChemicalRiskLevel::High
            } else if p_success < 0.72 || p_side >= 0.12 {
                ChemicalRiskLevel::Elevated
            } else if p_success < 0.90 || p_side >= 0.04 {
                ChemicalRiskLevel::Moderate
            } else {
                ChemicalRiskLevel::Low
            };
            (score, level)
        };

        let (ood_status, ood_score, _) = self
            .ood_guard
            .as_ref()
            .map_or((OodStatus::InDomain, 0.0, 0.0), |g| g.evaluate(&x_norm));

        #[allow(clippy::cast_possible_truncation)]
        SiteYieldPrediction {
            p_success: p_success as f32,
            p_failed: p_failed as f32,
            p_side_reaction: p_side as f32,
            barrier_ev: barrier_ev as f32,
            peak_force_nn: peak_force_nn as f32,
            per_step_error_prob,
            risk_score: risk_score as f32,
            risk_level,
            is_advisory: true,
            ood_status,
            ood_score: ood_score as f32,
        }
    }

    /// Extracts features and predicts chemical yield & side-reaction risk for `target_atoms`
    /// using a prebuilt `SpatialHash` and posed positions (fast path for DFM & CAM loops).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn predict_site_with_grid(
        &self,
        assembly: &Assembly,
        positions: &[DVec3],
        grid: &SpatialHash,
        target_atoms: &[usize],
        tooltip: TooltipKind,
        compliance: ComplianceClass,
        stiffness_scale: f64,
        accessibility_fraction: f32,
        approach_dir: Option<DVec3>,
    ) -> SiteYieldPrediction {
        let features = extract_site_features_with_grid(
            assembly,
            positions,
            grid,
            target_atoms,
            tooltip,
            compliance,
            stiffness_scale,
            accessibility_fraction,
            approach_dir,
        );
        self.predict_features(&features, accessibility_fraction <= 0.0)
    }

    /// Convenience single-site prediction (builds a local spatial hash automatically).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn predict_site(
        &self,
        assembly: &Assembly,
        target_atoms: &[usize],
        tooltip: TooltipKind,
        compliance: ComplianceClass,
        stiffness_scale: f64,
        accessibility_fraction: f32,
        approach_dir: Option<DVec3>,
    ) -> SiteYieldPrediction {
        let positions = assembly.posed_positions();
        let mut grid = SpatialHash::with_capacity(5.5, positions.len() / 4 + 1);
        for (i, &p) in positions.iter().enumerate() {
            grid.insert(i, p);
        }
        self.predict_site_with_grid(
            assembly,
            &positions,
            &grid,
            target_atoms,
            tooltip,
            compliance,
            stiffness_scale,
            accessibility_fraction,
            approach_dir,
        )
    }
}

/// Resolves the natural target atom index slice (`1` atom for `HAbstraction`/`HDonation`, or a
/// `2`-atom epitaxial pair for `Dcb6Ge` when a same-surface partner exists) for Atomic DFM
/// surface site `atom_index`.
#[must_use]
pub fn resolve_dfm_yield_targets(
    assembly: &Assembly,
    positions: &[DVec3],
    grid: &SpatialHash,
    atom_index: usize,
    tooltip: TooltipKind,
) -> Vec<usize> {
    if tooltip != TooltipKind::Dcb6Ge {
        return vec![atom_index];
    }
    let Some(atom) = assembly.atoms.get(atom_index) else {
        return vec![atom_index];
    };
    // For Dcb6Ge on a passivated H atom, resolve to its host carbon first.
    let host_idx = if atom.element == Element::H {
        atom.bonds
            .iter()
            .map(|b| b.target())
            .find(|&nb| {
                assembly
                    .atoms
                    .get(nb)
                    .is_some_and(|a| a.element != Element::H)
            })
            .unwrap_or(atom_index)
    } else {
        atom_index
    };
    let (Some(host), Some(&ph)) = (assembly.atoms.get(host_idx), positions.get(host_idx)) else {
        return vec![atom_index];
    };
    let mut best_partner: Option<(usize, f64)> = None;
    grid.for_each_in_radius(ph, 3.05, |j| {
        if j == host_idx {
            return;
        }
        let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) else {
            return;
        };
        if aj.part_id != host.part_id || aj.element == Element::H {
            return;
        }
        let is_surface = aj.flags.contains(AtomFlags::SURFACE)
            || aj.flags.contains(AtomFlags::ACTIVE_SITE)
            || aj.bond_count() < 4
            || aj.bonds.iter().any(|b| {
                assembly
                    .atoms
                    .get(b.target())
                    .is_some_and(|nb| nb.flags.contains(AtomFlags::PASSIVANT))
            });
        if !is_surface {
            return;
        }
        let d = ph.distance(pj);
        // Ideal diamond (100) dimer-row / epitaxial bridge spans ~1.50..2.95 Å.
        if (1.35..=2.95).contains(&d) {
            let err = (d - 2.52).abs();
            if best_partner.is_none_or(|(_, best_e)| err < best_e) {
                best_partner = Some((j, err));
            }
        }
    });
    if let Some((partner, _)) = best_partner {
        if host_idx < partner {
            vec![host_idx, partner]
        } else {
            vec![partner, host_idx]
        }
    } else {
        vec![host_idx]
    }
}

/// Extracts the 80-dimensional strictly $O(3)$- and permutation-invariant chemical yield &
/// side-reaction risk feature vector for `target_atoms` inside `assembly`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn extract_site_features(
    assembly: &Assembly,
    target_atoms: &[usize],
    tooltip: TooltipKind,
    compliance: ComplianceClass,
    stiffness_scale: f64,
    accessibility_fraction: f32,
    approach_dir: Option<DVec3>,
) -> [f64; YIELD_FEATURE_DIM] {
    let positions = assembly.posed_positions();
    let mut grid = SpatialHash::with_capacity(5.5, positions.len() / 4 + 1);
    for (i, &p) in positions.iter().enumerate() {
        grid.insert(i, p);
    }
    extract_site_features_with_grid(
        assembly,
        &positions,
        &grid,
        target_atoms,
        tooltip,
        compliance,
        stiffness_scale,
        accessibility_fraction,
        approach_dir,
    )
}

/// Extracts the 80-dimensional strictly $O(3)$- and permutation-invariant feature vector using
/// precomputed `positions` and `grid` (zero allocations inside spatial neighborhood queries).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn extract_site_features_with_grid(
    assembly: &Assembly,
    positions: &[DVec3],
    grid: &SpatialHash,
    target_atoms: &[usize],
    tooltip: TooltipKind,
    compliance: ComplianceClass,
    stiffness_scale: f64,
    accessibility_fraction: f32,
    approach_dir: Option<DVec3>,
) -> [f64; YIELD_FEATURE_DIM] {
    let mut f = [0.0_f64; YIELD_FEATURE_DIM];
    if target_atoms.is_empty() {
        return f;
    }

    // Collect valid target atoms & their host framework carbons/heavy atoms.
    let mut valid_targets: Vec<usize> = Vec::with_capacity(target_atoms.len());
    let mut host_atoms: Vec<usize> = Vec::with_capacity(target_atoms.len());
    let mut center_sum = DVec3::ZERO;
    let mut outward_sum = DVec3::ZERO;
    let mut target_part_id: u16 = 0;

    for &idx in target_atoms {
        let (Some(atom), Some(&pi)) = (assembly.atoms.get(idx), positions.get(idx)) else {
            continue;
        };
        if valid_targets.is_empty() {
            target_part_id = atom.part_id;
        }
        valid_targets.push(idx);
        center_sum += pi;

        // Outward bond normal for this target atom (strictly O(3)-covariant).
        let mut local_out = DVec3::ZERO;
        for b in &atom.bonds {
            if let Some(&pj) = positions.get(b.target()) {
                local_out += pi - pj;
            }
        }
        if local_out.length_squared() > 1.0e-8 {
            outward_sum += local_out.normalize();
        }

        // Resolve host heavy atom (for terminal H/F/Cl, its bonded heavy partner; else self).
        let host_i = if matches!(atom.element, Element::H | Element::F | Element::Cl) {
            atom.bonds
                .iter()
                .map(|b| b.target())
                .find(|&nb| {
                    assembly.atoms.get(nb).is_some_and(|a| {
                        !matches!(a.element, Element::H | Element::F | Element::Cl)
                    })
                })
                .unwrap_or(idx)
        } else {
            idx
        };
        if !host_atoms.contains(&host_i) {
            host_atoms.push(host_i);
        }
    }

    if valid_targets.is_empty() {
        return f;
    }

    let n_targets_f = f64::from(u32::try_from(valid_targets.len()).unwrap_or(1));
    let site_center = center_sum / n_targets_f;

    // Fallback outward normal from local 3D density centroid (strictly O(3)-covariant).
    if outward_sum.length_squared() <= 1.0e-8 {
        grid.for_each_in_radius(site_center, 4.5, |j| {
            if valid_targets.contains(&j) {
                return;
            }
            if let Some(&pj) = positions.get(j) {
                let d = site_center - pj;
                let r = d.length();
                if r > 0.2 {
                    outward_sum += (d / r) * quintic_cutoff(r, 4.5);
                }
            }
        });
    }
    let outward_unit = if outward_sum.length_squared() > 1.0e-8 {
        outward_sum.normalize()
    } else {
        DVec3::Z
    };
    let n_hat = approach_dir
        .and_then(|d| {
            if d.length_squared() > 1.0e-8 {
                Some(d.normalize())
            } else {
                None
            }
        })
        .unwrap_or(outward_unit);

    // -------------------------------------------------------------------------
    // Block A (0..12): Reaction & Manipulator Context
    // -------------------------------------------------------------------------
    match tooltip {
        TooltipKind::Dcb6Ge => f[0] = 1.0,
        TooltipKind::HAbstraction => f[1] = 1.0,
        TooltipKind::HDonation => f[2] = 1.0,
    }
    match compliance {
        ComplianceClass::StiffHexapod12nm => f[3] = 1.0,
        ComplianceClass::FullScale20nm => f[4] = 1.0,
        ComplianceClass::DegradedArm => f[5] = 1.0,
    }
    let scale = stiffness_scale.clamp(1.0e-4, 10.0);
    f[6] = scale.log10();
    // Representative 300 K equipartition RMS lateral jitter (Å) for Stewart hexapod baseline K_xy ≈ 19.1 N/m.
    const KB_T_300_J: f64 = 1.380_649e-23 * 300.0;
    const BASE_K_XY_NPM: f64 = 19.1;
    let sigma_xy_a = (KB_T_300_J / (scale * BASE_K_XY_NPM)).sqrt() * 1.0e10;
    f[7] = sigma_xy_a.clamp(0.0, 5.0);
    f[8] = f64::from(accessibility_fraction).clamp(0.0, 1.0);
    f[9] = n_hat.dot(outward_unit).clamp(-1.0, 1.0);
    let is_pair = valid_targets.len() >= 2;
    f[10] = if is_pair { 1.0 } else { 0.0 };
    if let (Some(&i0), Some(&i1)) = (valid_targets.first(), valid_targets.get(1))
        && let (Some(&p0), Some(&p1)) = (positions.get(i0), positions.get(i1))
    {
        let dab = p0.distance(p1);
        f[11] = ((dab - 2.52) / 0.50).clamp(-4.0, 4.0);
    }

    // -------------------------------------------------------------------------
    // Block B (12..36): Target Site & 2-Hop Covalent Graph Topology
    // -------------------------------------------------------------------------
    let mut t_h = 0.0_f64;
    let mut t_c = 0.0_f64;
    let mut t_sige = 0.0_f64;
    let mut t_hetero = 0.0_f64;
    for &idx in &valid_targets {
        if let Some(a) = assembly.atoms.get(idx) {
            match a.element {
                Element::H => t_h += 1.0,
                Element::C => t_c += 1.0,
                Element::Si | Element::Ge => t_sige += 1.0,
                _ => t_hetero += 1.0,
            }
        }
    }
    f[12] = t_h / n_targets_f;
    f[13] = t_c / n_targets_f;
    f[14] = t_sige / n_targets_f;
    f[15] = t_hetero / n_targets_f;

    let n_hosts_f = f64::from(u32::try_from(host_atoms.len()).unwrap_or(1));
    let mut frac_sp3 = 0.0_f64;
    let mut frac_sp2 = 0.0_f64;
    let mut frac_sp = 0.0_f64;
    let mut valence_def_sum = 0.0_f64;
    let mut hop1_heavy_sum = 0.0_f64;
    let mut hop1_h_sum = 0.0_f64;
    let mut hop2_heavy_sum = 0.0_f64;
    let mut hop2_h_sum = 0.0_f64;
    let mut hop2_parent_cnt = 0.0_f64;
    let mut adj_radicals = 0.0_f64;
    let mut bond_abs_strain_sum = 0.0_f64;
    let mut bond_signed_strain_sum = 0.0_f64;
    let mut bond_strain_cnt = 0.0_f64;
    let mut angle_err_sq_sum = 0.0_f64;
    let mut angle_cnt = 0.0_f64;
    let mut topo_total = 0.0_f64;
    let mut topo_hetero = 0.0_f64;
    let mut max_en_diff = 0.0_f64;
    let mut heavy_hop1_total: usize = 0;

    let mut visited_radicals: Vec<usize> = Vec::new();
    for &hi in &host_atoms {
        let (Some(ha), Some(&ph)) = (assembly.atoms.get(hi), positions.get(hi)) else {
            continue;
        };
        match ha.hybridization {
            Hybridization::Sp3 => frac_sp3 += 1.0,
            Hybridization::Sp2 => frac_sp2 += 1.0,
            Hybridization::Sp => frac_sp += 1.0,
            Hybridization::Terminal | Hybridization::Unassigned => {}
        }
        let target_val = usize::from(ha.element.target_valence(ha.hybridization));
        let cur_val = bond_order_valence(ha);
        let deficit = target_val.saturating_sub(cur_val);
        valence_def_sum += f64::from(u32::try_from(deficit).unwrap_or(0));

        // Unit bond vectors for host angle distortion RMS.
        let mut bond_dirs: Vec<DVec3> = Vec::with_capacity(ha.bonds.len());
        for b in &ha.bonds {
            let n1 = b.target();
            let (Some(a1), Some(&p1)) = (assembly.atoms.get(n1), positions.get(n1)) else {
                continue;
            };
            topo_total += 1.0;
            if !matches!(a1.element, Element::C | Element::H) {
                topo_hetero += 1.0;
            }
            max_en_diff = max_en_diff.max((pauling_en(a1.element) - 2.55).abs());

            let d_vec = p1 - ph;
            let dist = d_vec.length();
            if dist > 1.0e-5 {
                bond_dirs.push(d_vec / dist);
                let eq =
                    ha.element.covalent_radius_angstrom() + a1.element.covalent_radius_angstrom();
                bond_abs_strain_sum += (dist - eq).abs();
                bond_signed_strain_sum += dist - eq;
                bond_strain_cnt += 1.0;
            }

            if a1.element == Element::H {
                hop1_h_sum += 1.0;
            } else {
                hop1_heavy_sum += 1.0;
                heavy_hop1_total += 1;
                if !host_atoms.contains(&n1)
                    && !valid_targets.contains(&n1)
                    && is_radical_atom(a1)
                    && !visited_radicals.contains(&n1)
                {
                    visited_radicals.push(n1);
                    adj_radicals += 1.0;
                }
                hop2_parent_cnt += 1.0;
                for b2 in &a1.bonds {
                    let n2 = b2.target();
                    if n2 == hi {
                        continue;
                    }
                    if let Some(a2) = assembly.atoms.get(n2) {
                        topo_total += 1.0;
                        if !matches!(a2.element, Element::C | Element::H) {
                            topo_hetero += 1.0;
                        }
                        max_en_diff = max_en_diff.max((pauling_en(a2.element) - 2.55).abs());
                        if a2.element == Element::H {
                            hop2_h_sum += 1.0;
                        } else {
                            hop2_heavy_sum += 1.0;
                            if !host_atoms.contains(&n2)
                                && !valid_targets.contains(&n2)
                                && is_radical_atom(a2)
                                && !visited_radicals.contains(&n2)
                            {
                                visited_radicals.push(n2);
                                adj_radicals += 1.0;
                            }
                        }
                    }
                }
            }
        }

        let ideal_rad = ha
            .hybridization
            .ideal_angle_deg()
            .unwrap_or(109.47122)
            .to_radians();
        for a_i in 0..bond_dirs.len() {
            for a_j in (a_i + 1)..bond_dirs.len() {
                if let (Some(&u), Some(&v)) = (bond_dirs.get(a_i), bond_dirs.get(a_j)) {
                    let ang = u.dot(v).clamp(-1.0, 1.0).acos();
                    let err = ang - ideal_rad;
                    angle_err_sq_sum += err * err;
                    angle_cnt += 1.0;
                }
            }
        }
    }

    f[16] = frac_sp3 / n_hosts_f;
    f[17] = frac_sp2 / n_hosts_f;
    f[18] = frac_sp / n_hosts_f;
    f[19] = (valence_def_sum / n_hosts_f / 4.0).clamp(0.0, 1.0);

    let surface_class = if tooltip == TooltipKind::Dcb6Ge && valid_targets.len() >= 2 {
        SurfaceMotifClass::EpitaxialBridge
    } else if heavy_hop1_total >= 3 {
        SurfaceMotifClass::Terrace
    } else if heavy_hop1_total == 2 {
        SurfaceMotifClass::StepEdge
    } else {
        SurfaceMotifClass::Corner
    };
    match surface_class {
        SurfaceMotifClass::Terrace => f[20] = 1.0,
        SurfaceMotifClass::StepEdge => f[21] = 1.0,
        SurfaceMotifClass::Corner => f[22] = 1.0,
        SurfaceMotifClass::EpitaxialBridge => f[23] = 1.0,
    }

    f[24] = (hop1_heavy_sum / n_hosts_f / 4.0).clamp(0.0, 1.5);
    f[25] = (hop1_h_sum / n_hosts_f / 4.0).clamp(0.0, 1.5);
    f[26] = if hop2_parent_cnt > 0.0 {
        (hop2_heavy_sum / hop2_parent_cnt / 4.0).clamp(0.0, 1.5)
    } else {
        0.0
    };
    f[27] = if hop2_parent_cnt > 0.0 {
        (hop2_h_sum / hop2_parent_cnt / 4.0).clamp(0.0, 1.5)
    } else {
        0.0
    };
    f[28] = (adj_radicals / 4.0).clamp(0.0, 2.5);
    f[30] = if bond_strain_cnt > 0.0 {
        (bond_abs_strain_sum / bond_strain_cnt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    f[31] = if bond_strain_cnt > 0.0 {
        (bond_signed_strain_sum / bond_strain_cnt).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    f[32] = if angle_cnt > 0.0 {
        (angle_err_sq_sum / angle_cnt).sqrt().clamp(0.0, 1.5)
    } else {
        0.0
    };
    f[33] = if topo_total > 0.0 {
        (topo_hetero / topo_total).clamp(0.0, 1.0)
    } else {
        0.0
    };
    f[34] = (max_en_diff / 2.0).clamp(0.0, 1.5);

    // -------------------------------------------------------------------------
    // Blocks C & D (36..80) + spatial radical/cross-part features (29, 35)
    // Single spatial neighborhood pass up to R_max = 7.5 Å.
    // -------------------------------------------------------------------------
    const ACE_RCUT: f64 = 5.5;
    const CORRIDOR_RCUT: f64 = 7.5;
    const ACE_L0_MU: [f64; 4] = [1.6, 2.5, 3.6, 4.7];
    const ACE_L0_SIGMA: f64 = 0.65;
    const ACE_L1_MU: [f64; 2] = [2.2, 3.8];
    const ACE_L1_SIGMA: f64 = 0.90;
    const ACE_L2_MU: [f64; 2] = [2.4, 4.0];
    const ACE_L2_SIGMA: f64 = 0.95;
    const CYL_T_KNOTS: [f64; 3] = [0.5, 2.5, 5.0];
    const CYL_RHO_KNOTS: [f64; 3] = [1.5, 3.0, 4.8];

    let env = tooltip.envelope();
    let tan_half = env.shank_half_angle_deg.to_radians().tan();

    let mut rad_3d_density = 0.0_f64;
    let mut cross_part_density = 0.0_f64;

    // L=0 scalar ACE: 3 chemical channels × 4 radial knots
    let mut ace_l0 = [[0.0_f64; 4]; 3];
    // L=1 vector ACE: 2 radial shells (all neighbors weighted)
    let mut ace_l1 = [DVec3::ZERO; 2];
    // L=2 traceless symmetric quadrupole ACE (xx, yy, zz, xy, xz, yz): 2 radial shells
    let mut ace_l2 = [[0.0_f64; 6]; 2];

    // Cylindrical 3×3 corridor grid
    let mut cyl_grid = [0.0_f64; 9];
    let mut min_apex_clear = 6.0_f64;
    let mut min_neck_clear = 6.0_f64;
    let mut closest_apex_t = 4.0_f64;
    let mut apex_chem = [0.0_f64; 3];
    let mut sub_backing_1 = 0.0_f64;
    let mut sub_backing_2 = 0.0_f64;
    let mut frozen_prox = 0.0_f64;
    let mut above_plane_cnt = 0.0_f64;
    let mut near_nonbond_cnt = 0.0_f64;
    let mut cos_sum = 0.0_f64;

    grid.for_each_in_radius(site_center, CORRIDOR_RCUT, |j| {
        if valid_targets.contains(&j) {
            return;
        }
        let (Some(aj), Some(&pj)) = (assembly.atoms.get(j), positions.get(j)) else {
            return;
        };
        let dr = pj - site_center;
        let r2 = dr.length_squared();
        if r2 < 1.0e-8 || r2 > CORRIDOR_RCUT * CORRIDOR_RCUT {
            return;
        }
        let r = r2.sqrt();
        let u = dr / r;
        let chan = chem_channel(aj.element);

        // Through-space radical density (excluding target hosts).
        if !host_atoms.contains(&j) && is_radical_atom(aj) && r < 5.5 {
            let x = r / 3.5;
            rad_3d_density += (-x * x).exp();
        }
        // Cross-part wall proximity.
        if aj.part_id != target_part_id && r < 6.5 {
            cross_part_density += quintic_cutoff(r, 6.5);
        }

        // Block C: Local O(3)-invariant ACE (r < 5.5 Å).
        if r < ACE_RCUT {
            let fc = quintic_cutoff(r, ACE_RCUT);
            for (k, &mu) in ACE_L0_MU.iter().enumerate() {
                let d = (r - mu) / ACE_L0_SIGMA;
                if let Some(slot) = ace_l0.get_mut(chan).and_then(|row| row.get_mut(k)) {
                    *slot += (-0.5 * d * d).exp() * fc;
                }
            }
            for (k, &mu) in ACE_L1_MU.iter().enumerate() {
                let d = (r - mu) / ACE_L1_SIGMA;
                let w = (-0.5 * d * d).exp() * fc;
                if let Some(slot) = ace_l1.get_mut(k) {
                    *slot += u * w;
                }
            }
            let qxx = u.x * u.x - (1.0 / 3.0);
            let qyy = u.y * u.y - (1.0 / 3.0);
            let qzz = u.z * u.z - (1.0 / 3.0);
            let qxy = u.x * u.y;
            let qxz = u.x * u.z;
            let qyz = u.y * u.z;
            for (k, &mu) in ACE_L2_MU.iter().enumerate() {
                let d = (r - mu) / ACE_L2_SIGMA;
                let w = (-0.5 * d * d).exp() * fc;
                if let Some(q) = ace_l2.get_mut(k) {
                    q[0] += w * qxx;
                    q[1] += w * qyy;
                    q[2] += w * qzz;
                    q[3] += w * qxy;
                    q[4] += w * qxz;
                    q[5] += w * qyz;
                }
            }
        }

        // Block D: Cylindrical approach-corridor profile in covariant frame `(t, rho)`.
        let t = dr.dot(n_hat);
        let rho = (r2 - t * t).max(0.0).sqrt();

        // Subsurface mechanical backing (including host & bonded framework below the site).
        if t < -0.5 {
            let w_b1 =
                ((-0.5 * ((t + 2.0) / 1.5).powi(2)).exp()) * ((-0.5 * (rho / 3.5).powi(2)).exp());
            let w_b2 =
                ((-0.5 * ((t + 4.5) / 1.8).powi(2)).exp()) * ((-0.5 * (rho / 4.5).powi(2)).exp());
            if aj.element != Element::H {
                sub_backing_1 += w_b1;
                sub_backing_2 += w_b2;
            }
        }
        if aj.flags.contains(AtomFlags::FROZEN) {
            frozen_prox += quintic_cutoff(r, CORRIDOR_RCUT);
        }

        // Exclude direct hosts and direct bonds of targets from steric obstacle clearance.
        let is_direct_bond = host_atoms.contains(&j)
            || valid_targets
                .iter()
                .any(|&ti| assembly.atoms.get(ti).is_some_and(|at| at.is_bonded_to(j)));
        if is_direct_bond {
            return;
        }

        // 3×3 cylindrical corridor occupancy grid for obstacles above or alongside the site.
        if t > -1.0 {
            let fc_c = quintic_cutoff(r, CORRIDOR_RCUT);
            for (ti_k, &tk) in CYL_T_KNOTS.iter().enumerate() {
                let wt = (-0.5 * ((t - tk) / 1.35).powi(2)).exp();
                for (ri_k, &rk) in CYL_RHO_KNOTS.iter().enumerate() {
                    let wr = (-0.5 * ((rho - rk) / 1.15).powi(2)).exp();
                    if let Some(slot) = cyl_grid.get_mut(ti_k * 3 + ri_k) {
                        *slot += wt * wr * fc_c;
                    }
                }
            }
        }

        // Steric clearance margin relative to the physical tooltip envelope.
        let r_atom = aj.element.vdw_radius_angstrom() * 0.65;
        if (0.3..=3.8).contains(&t) {
            let tool_r = env.apex_radius_angstrom + env.clearance_margin_angstrom;
            let clear = rho - (tool_r + r_atom);
            if clear < min_apex_clear {
                min_apex_clear = clear;
                closest_apex_t = t;
            }
        } else if (3.8..=CORRIDOR_RCUT).contains(&t) {
            let flare = (t - env.neck_height_angstrom).max(0.0) * tan_half;
            let tool_r = env.apex_radius_angstrom + flare + env.clearance_margin_angstrom;
            let clear = rho - (tool_r + r_atom);
            if clear < min_neck_clear {
                min_neck_clear = clear;
            }
        }

        // Apex-zone chemical composition above the reaction plane.
        if t > 0.2 && rho < 3.8 {
            let w_a = (-0.5 * ((t - 1.8) / 1.4).powi(2)).exp() * (-0.5 * (rho / 2.2).powi(2)).exp();
            if let Some(slot) = apex_chem.get_mut(chan) {
                *slot += w_a;
            }
        }

        // Local concavity / mean-curvature proxy within 4.5 Å.
        if r < 4.5 {
            near_nonbond_cnt += 1.0;
            if t > 0.4 {
                above_plane_cnt += 1.0;
            }
            cos_sum += t / r;
        }
    });

    f[29] = rad_3d_density.clamp(0.0, 10.0);
    f[35] = cross_part_density.clamp(0.0, 20.0);

    // Pack Block C (36..60)
    for chan in 0..3 {
        for k in 0..4 {
            let idx = 36 + chan * 4 + k;
            if let (Some(dst), Some(src)) =
                (f.get_mut(idx), ace_l0.get(chan).and_then(|row| row.get(k)))
            {
                *dst = (*src).clamp(0.0, 40.0);
            }
        }
    }
    for k in 0..2 {
        let v = ace_l1.get(k).copied().unwrap_or(DVec3::ZERO);
        let v_norm = v.length();
        let v_axial = v.dot(n_hat);
        let v_lat = (v.length_squared() - v_axial * v_axial).max(0.0).sqrt();
        let base = 48 + k * 3;
        if let Some(slot) = f.get_mut(base) {
            *slot = v_norm.clamp(0.0, 40.0);
        }
        if let Some(slot) = f.get_mut(base + 1) {
            *slot = v_axial.clamp(-40.0, 40.0);
        }
        if let Some(slot) = f.get_mut(base + 2) {
            *slot = v_lat.clamp(0.0, 40.0);
        }
    }
    for k in 0..2 {
        let q = ace_l2.get(k).copied().unwrap_or([0.0; 6]);
        let v = ace_l1.get(k).copied().unwrap_or(DVec3::ZERO);
        let frob = (q[0] * q[0]
            + q[1] * q[1]
            + q[2] * q[2]
            + 2.0 * (q[3] * q[3] + q[4] * q[4] + q[5] * q[5]))
            .sqrt();
        let nqn = quad_form(&q, n_hat);
        let vqv = quad_form(&q, v);
        let base = 54 + k * 3;
        if let Some(slot) = f.get_mut(base) {
            *slot = frob.clamp(0.0, 40.0);
        }
        if let Some(slot) = f.get_mut(base + 1) {
            *slot = nqn.clamp(-40.0, 40.0);
        }
        if let Some(slot) = f.get_mut(base + 2) {
            // Cubic-root compression keeps 4-body invariant well-scaled.
            *slot = vqv.cbrt().clamp(-20.0, 20.0);
        }
    }

    // Pack Block D (60..80)
    for (k, &val) in cyl_grid.iter().enumerate() {
        if let Some(slot) = f.get_mut(60 + k) {
            *slot = val.clamp(0.0, 30.0);
        }
    }
    f[69] = min_apex_clear.clamp(-3.0, 6.0);
    f[70] = min_neck_clear.clamp(-3.0, 6.0);
    f[71] = closest_apex_t.clamp(0.0, 4.5);
    f[72] = apex_chem[0].clamp(0.0, 20.0);
    f[73] = apex_chem[1].clamp(0.0, 20.0);
    f[74] = apex_chem[2].clamp(0.0, 20.0);
    f[75] = sub_backing_1.clamp(0.0, 30.0);
    f[76] = sub_backing_2.clamp(0.0, 30.0);
    f[77] = frozen_prox.clamp(0.0, 30.0);
    f[78] = if near_nonbond_cnt > 0.0 {
        (above_plane_cnt / near_nonbond_cnt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    f[79] = if near_nonbond_cnt > 0.0 {
        (cos_sum / near_nonbond_cnt).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    f
}

fn dense_silu(
    input: &[f64],
    in_dim: usize,
    weights: &[f64],
    biases: &[f64],
    out_dim: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; out_dim];
    for (o_idx, slot) in out.iter_mut().enumerate() {
        let mut acc = biases.get(o_idx).copied().unwrap_or(0.0);
        let row_start = o_idx.saturating_mul(in_dim);
        if let Some(row) = weights.get(row_start..row_start.saturating_add(in_dim)) {
            for (&w, &x) in row.iter().zip(input.iter()) {
                acc += w * x;
            }
        }
        *slot = silu(acc);
    }
    out
}

#[inline]
fn silu(x: f64) -> f64 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        x * ex / (1.0 + ex)
    }
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn quintic_cutoff(r: f64, r_cut: f64) -> f64 {
    if r >= r_cut {
        return 0.0;
    }
    let x = (r / r_cut).clamp(0.0, 1.0);
    1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

#[inline]
fn quad_form(q: &[f64; 6], v: DVec3) -> f64 {
    q[0] * v.x * v.x
        + q[1] * v.y * v.y
        + q[2] * v.z * v.z
        + 2.0 * (q[3] * v.x * v.y + q[4] * v.x * v.z + q[5] * v.y * v.z)
}

#[inline]
fn chem_channel(el: Element) -> usize {
    match el {
        Element::H => 0,
        Element::C | Element::Si | Element::Ge | Element::B | Element::Al => 1,
        Element::N | Element::O | Element::F | Element::S | Element::P | Element::Cl => 2,
    }
}

#[inline]
fn pauling_en(el: Element) -> f64 {
    match el {
        Element::H => 2.20,
        Element::C => 2.55,
        Element::Si => 1.90,
        Element::Ge => 2.01,
        Element::N => 3.04,
        Element::O => 3.44,
        Element::F => 3.98,
        Element::S => 2.58,
        Element::P => 2.19,
        Element::Al => 1.61,
        Element::B => 2.04,
        Element::Cl => 3.16,
    }
}

fn bond_order_valence(atom: &Atom) -> usize {
    atom.bonds
        .iter()
        .map(|b| match b.order() {
            crate::element::BondOrder::Single
            | crate::element::BondOrder::Aromatic
            | crate::element::BondOrder::Reconstructed => 1usize,
            crate::element::BondOrder::Double => 2usize,
            crate::element::BondOrder::Triple => 3usize,
        })
        .sum()
}

fn is_radical_atom(atom: &Atom) -> bool {
    if atom.flags.contains(AtomFlags::ACTIVE_SITE) {
        return true;
    }
    if matches!(atom.element, Element::H | Element::F | Element::Cl) {
        return false;
    }
    let target = usize::from(atom.element.target_valence(atom.hybridization));
    bond_order_valence(atom) < target
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::lattice::{BuildBudget, CrystalFrame, Motif, materialize_crystal};
    use crate::passivation::{
        ConcavePolicy, Passivant, PassivationOptions, infer_part_bonds, passivate_part,
    };
    use crate::volume::VolumeExpr;
    use glam::DMat3;

    fn sample_diamond_slab() -> Assembly {
        let mut asm = Assembly::new("Yield Test Slab");
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::new(-4.0, -4.0, -2.5), DVec3::new(4.0, 4.0, 2.5));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("materialize");
        let mut next_sid = u32::try_from(atoms.len()).unwrap_or(0) + 1;
        infer_part_bonds(&mut atoms, 0);
        let opts = PassivationOptions {
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        let _ = passivate_part(&mut atoms, 0, &opts, &mut next_sid, &budget).expect("passivate");
        asm.atoms = atoms;
        asm.next_stable_id = next_sid;
        asm
    }

    fn synthetic_test_model() -> ChemicalYieldPredictor {
        let d = YIELD_FEATURE_DIM;
        let h1 = 16;
        let h2 = 12;
        let h3 = 8;
        let o = YIELD_OUTPUT_DIM;
        let det = |n: usize, seed: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let idx = f64::from(u32::try_from(i).unwrap_or(0));
                    ((idx * 0.37 + seed).sin()) * 0.15
                })
                .collect()
        };
        ChemicalYieldPredictor {
            meta: YieldModelMetadata {
                schema_version: EYIELD_SCHEMA_VERSION,
                version_tag: "test-v1".to_string(),
                teacher: "unit-test".to_string(),
                license: "MIT OR Apache-2.0".to_string(),
                feature_dim: d,
                hidden1: h1,
                hidden2: h2,
                hidden3: h3,
                output_dim: o,
                weights_f16: true,
                logit_temperature: 1.15,
                force_scale_nn: 10.0,
                ood_guard: None,
            },
            feat_mean: vec![0.0; d],
            feat_inv_std: vec![1.0; d],
            w1: det(h1 * d, 1.0),
            b1: det(h1, 2.0),
            w2: det(h2 * h1, 3.0),
            b2: det(h2, 4.0),
            w3: det(h3 * h2, 5.0),
            b3: det(h3, 6.0),
            w_out: det(o * h3, 7.0),
            b_out: vec![1.5, -0.5, -1.2, -0.2, 0.8, -4.0],
            ood_guard: None,
        }
    }

    #[test]
    fn features_and_predictions_are_strictly_o3_and_permutation_invariant() {
        let asm = sample_diamond_slab();
        let target_h = asm
            .atoms
            .iter()
            .position(|a| a.element == Element::H && a.pos[2] > 1.5)
            .expect("top surface H");
        let dir = DVec3::new(0.2, -0.35, 0.915).normalize();

        let base_feat = extract_site_features(
            &asm,
            &[target_h],
            TooltipKind::HAbstraction,
            ComplianceClass::StiffHexapod12nm,
            1.0,
            0.85,
            Some(dir),
        );

        // 1. Improper O(3) transform (rotation + reflection, det = -1) + arbitrary translation.
        let rot = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.73, -1.12, 2.05);
        let reflect = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0));
        let ortho = reflect * DMat3::from_quat(rot);
        assert!((ortho.determinant() + 1.0).abs() < 1e-12);
        let shift = DVec3::new(17.3, -9.4, 42.1);

        let mut transformed = asm.clone();
        for a in &mut transformed.atoms {
            let p = ortho * DVec3::from_array(a.pos) + shift;
            a.pos = p.to_array();
        }
        let rot_dir = (ortho * dir).normalize();
        let rot_feat = extract_site_features(
            &transformed,
            &[target_h],
            TooltipKind::HAbstraction,
            ComplianceClass::StiffHexapod12nm,
            1.0,
            0.85,
            Some(rot_dir),
        );

        let max_o3_diff = base_feat
            .iter()
            .zip(rot_feat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_o3_diff < 1e-11,
            "O(3) feature invariance violated: max_diff = {max_o3_diff:e}"
        );

        // 2. Arbitrary atom-index permutation invariance.
        let n = asm.atoms.len();
        let mut perm: Vec<usize> = (0..n).rev().collect();
        perm.rotate_left(17 % n);
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }
        let mut permuted = Assembly::new("Permuted");
        permuted.atoms = Vec::with_capacity(n);
        for &old_i in &perm {
            let mut a = asm.atoms[old_i].clone();
            let remapped: Vec<_> = a
                .bonds
                .iter()
                .map(|b| (inv_perm[b.target()], b.order()))
                .collect();
            a.bonds.clear();
            for (nb, ord) in remapped {
                a.add_bond(nb, ord);
            }
            permuted.atoms.push(a);
        }
        let new_target = inv_perm[target_h];
        let perm_feat = extract_site_features(
            &permuted,
            &[new_target],
            TooltipKind::HAbstraction,
            ComplianceClass::StiffHexapod12nm,
            1.0,
            0.85,
            Some(dir),
        );
        let max_perm_diff = base_feat
            .iter()
            .zip(perm_feat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_perm_diff < 1e-11,
            "Permutation feature invariance violated: max_diff = {max_perm_diff:e}"
        );

        // 3. EYIELD01 f16 round-trip & probability normalization + blocked honesty guard.
        let model = synthetic_test_model();
        let packed = model.to_bytes().expect("pack EYIELD01");
        let loaded = ChemicalYieldPredictor::from_bytes(&packed).expect("unpack EYIELD01");
        let pred = loaded.predict_features(&base_feat, false);
        let prob_sum = pred.p_success + pred.p_failed + pred.p_side_reaction;
        assert!((prob_sum - 1.0).abs() < 1e-5, "prob_sum = {prob_sum}");
        assert!(pred.is_advisory);
        assert!(pred.barrier_ev >= 0.0 && pred.peak_force_nn >= 0.0);

        let blocked = loaded.predict_features(&base_feat, true);
        assert_eq!(blocked.risk_level, ChemicalRiskLevel::Blocked);
        assert_eq!(blocked.p_success, 0.0);
        assert_eq!(blocked.per_step_error_prob, 1.0);
    }

    #[test]
    fn bundled_pack_loads_and_respects_dfm_and_cam_opt_out() {
        let asm = sample_diamond_slab();
        #[cfg(feature = "bundled-yield-predictor")]
        {
            let model = ChemicalYieldPredictor::bundled().expect("bundled EYIELD01 pack");
            assert_eq!(model.meta.schema_version, EYIELD_SCHEMA_VERSION);
            assert_eq!(model.meta.feature_dim, YIELD_FEATURE_DIM);
            assert_eq!(model.meta.license, "MIT OR Apache-2.0");

            // Stiff 12 nm hexapod must predict strictly higher mean yield than degraded soft arm.
            let dfm_stiff = crate::dfm::run_atomic_dfm(
                &asm,
                &crate::dfm::DfmConfig {
                    tooltip: TooltipKind::HAbstraction,
                    compliance: ComplianceClass::StiffHexapod12nm,
                    yield_mode: ChemicalYieldMode::Neural,
                    ..crate::dfm::DfmConfig::default()
                },
            );
            let dfm_soft = crate::dfm::run_atomic_dfm(
                &asm,
                &crate::dfm::DfmConfig {
                    tooltip: TooltipKind::HAbstraction,
                    compliance: ComplianceClass::DegradedArm,
                    yield_mode: ChemicalYieldMode::Neural,
                    ..crate::dfm::DfmConfig::default()
                },
            );
            let sum_stiff = dfm_stiff
                .chemical_risk
                .as_ref()
                .expect("neural DFM summary");
            let sum_soft = dfm_soft
                .chemical_risk
                .as_ref()
                .expect("neural DFM soft summary");
            assert_eq!(dfm_stiff.per_atom_yield_risk.len(), asm.atoms.len());
            assert!(
                sum_stiff.mean_p_success > sum_soft.mean_p_success + 0.15,
                "stiff hexapod mean P(success) ({:.3}) should clearly exceed degraded arm ({:.3})",
                sum_stiff.mean_p_success,
                sum_soft.mean_p_success
            );
            assert!(
                sum_stiff.max_peak_force_nn > sum_soft.max_peak_force_nn,
                "stiff hexapod peak force ({:.1} nN) should exceed degraded arm ({:.1} nN)",
                sum_stiff.max_peak_force_nn,
                sum_soft.max_peak_force_nn
            );
            // Embedded epistemic OOD guard must be present, stay quiet on diamond (100),
            // and flag extreme off-manifold adversarial feature vectors as OutOfDomain.
            assert!(
                model.ood_guard.is_some(),
                "bundled EYIELD01 v2 pack must carry a calibrated OOD guard"
            );
            assert_eq!(
                sum_stiff.ood_site_count, 0,
                "standard diamond (100) slab should have 0 OOD sites, got {} (max_ood={:.2})",
                sum_stiff.ood_site_count, sum_stiff.max_ood_score
            );
            assert!(sum_stiff.ood_warning.is_none());

            let mut adv_feat = [0.0_f64; YIELD_FEATURE_DIM];
            adv_feat[15] = 4.0;
            adv_feat[20] = 5.0;
            adv_feat[29] = 6.0;
            adv_feat[31] = 5.0;
            for (k, slot) in adv_feat[36..60].iter_mut().enumerate() {
                *slot = if k % 2 == 0 { 4.5 } else { -4.5 };
            }
            let adv_pred = model.predict_features(&adv_feat, false);
            assert_eq!(
                adv_pred.ood_status,
                OodStatus::OutOfDomain,
                "adversarial exotic/strained feature vector must trigger OutOfDomain (score={:.2})",
                adv_pred.ood_score
            );
            assert!(adv_pred.ood_score >= 1.0);
        }
        #[cfg(not(feature = "bundled-yield-predictor"))]
        {
            assert!(matches!(
                ChemicalYieldPredictor::bundled(),
                Err(YieldPredictorError::BundledDisabled)
            ));
        }

        // Explicit Off opt-out leaves chemical_risk and per-atom risk vectors empty.
        let dfm_off = crate::dfm::run_atomic_dfm(
            &asm,
            &crate::dfm::DfmConfig {
                tooltip: TooltipKind::HAbstraction,
                yield_mode: ChemicalYieldMode::Off,
                ..crate::dfm::DfmConfig::default()
            },
        );
        assert!(dfm_off.chemical_risk.is_none());
        assert!(dfm_off.per_atom_yield_risk.is_empty());
        assert!(dfm_off.per_atom_p_success.is_empty());
    }
}

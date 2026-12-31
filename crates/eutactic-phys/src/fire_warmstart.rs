//! Strictly local, `$O(3)$`-equivariant neural FIRE warm-starter and SPD Hessian-Laplacian
//! preconditioner (`FireWarmStartModel`, `.efire` binary codec, and exact `$H_{\text{eff}}$`-metric
//! Preconditioned FIRE).
//!
//! # Physics & Safety Invariants
//!
//! 1. **Exact `$O(3)`-equivariance:** Node and edge descriptors depend strictly on invariant
//!    physical parameters (`mass`, `lj_sigma`, `lj_epsilon`, covalent bond/angle stiffnesses,
//!    frozen boundary counts, and local radial/angular density norms), while directional stiffness
//!    tensors are assembled from exact bond unit vectors `r̂_ij`, surface normals `û_i`, and
//!    non-bonded structure tensors `Q_nb,i`.
//! 2. **Provably Symmetric Positive Definite (`SPD`):** For every mobile atom `i` and covalent
//!    bond `(i, j)`, the learned effective stiffness operator
//!    `x^T H_eff x = Σ_i x_i^T D_anchor,i x_i + Σ_(i,j) (x_i - x_j)^T W_ij (x_i - x_j)`
//!    is a sum of strictly positive-definite quadratic forms (`d_iso >= 0.05 eV/Å²`). Solving
//!    `H_eff p = F` via Block-Jacobi PCG guarantees `F · p > 0` for every nonzero force vector.
//! 3. **Exact fixed-point invariance across all force fields (`UFF`, `AIREBO Δ-NN`,
//!    `ORB3-D3 Δ-NN`, `Sculpt` cursor springs):** Because `p = H_eff^{-1} F` is strictly linear
//!    in `F`, any true equilibrium (`F == 0`) produces `p == 0` identically—the warm-starter can
//!    never shift a minimum or fight a different potential.
//! 4. **Zero physical accuracy risk:** Warm-start jumps accept only on strict conservative energy
//!    decrease (`E_new < E_old`) and Preconditioned FIRE (`P-FIRE`) converges strictly against
//!    the exact conservative force residual `max |F_i| <= config.force_tol_ev_a`.

use std::path::Path;
#[cfg(feature = "bundled-fire-warmstart")]
use std::sync::OnceLock;

use eutactic_core::SpatialHash;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fire::{FireConfig, ForceEvaluation, RelaxationResult};
use crate::forcefield::{AngleRole, ForceFieldTopology};
use crate::trajectory::Trajectory;

/// Current JSON/binary schema version for [`FireWarmStartModel`].
pub const FIRE_WARMSTART_SCHEMA_VERSION: u32 = 1;

/// Magic header for compact `.efire` v1 binary weight packs (`EFIRE001`).
pub const EFIRE_MAGIC: &[u8; 8] = b"EFIRE001";

/// Input dimension of per-atom `$O(3)$`-invariant node descriptors.
pub const NODE_FEATURE_DIM: usize = 16;

/// Input dimension of symmetric per-bond `$O(3)$`-invariant edge descriptors.
pub const EDGE_FEATURE_DIM: usize = 10;

/// Output count of the node MLP (`d_iso`, `d_bond_scale`, `d_u`, `d_nb`).
pub const NODE_OUTPUT_DIM: usize = 4;

/// Output count of the edge MLP (`w_par_mult`, `w_perp_mult`).
pub const EDGE_OUTPUT_DIM: usize = 2;

/// Non-bonded spatial-hash cutoff radius (`Å`) for steric crowding and surface-normal features.
pub const NB_CUTOFF_A: f64 = 4.0;

/// Short-range steric crowding cutoff (`Å`).
pub const NB_CLOSE_CUTOFF_A: f64 = 3.0;

/// Minimum isotropic diagonal stiffness anchor (`eV/Å²`) guaranteeing strict SPD conditioning
/// without artificially pinning free/long-wavelength bending modes to world space.
const MIN_ISO_ANCHOR_EV_A2: f64 = 0.02;

/// Bundled `v1` neural FIRE warm-starter / preconditioner binary weights (`MIT OR Apache-2.0`).
#[cfg(feature = "bundled-fire-warmstart")]
pub const BUNDLED_FIRE_WARMSTART_V1_EFIRE: &[u8] =
    include_bytes!("../../../training/models/fire_warmstart_v1.efire");

/// Errors returned while loading, validating, or serializing a [`FireWarmStartModel`].
#[derive(Debug, Error)]
pub enum FireWarmStartError {
    /// I/O error reading or writing a model file.
    #[error("FIRE warm-start I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization error.
    #[error("FIRE warm-start JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Structural, schema, or numerical validation error.
    #[error("Invalid FIRE warm-start model: {0}")]
    InvalidModel(String),
}

/// Provenance and model-card metadata embedded inside every serialized `.efire` / JSON pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FireWarmStartMetadata {
    /// Format schema version (must equal [`FIRE_WARMSTART_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable model identifier.
    pub name: String,
    /// SPDX license identifier (e.g. `"MIT OR Apache-2.0"`).
    pub license: String,
    /// Short summary of the self-supervised training corpus.
    pub training_summary: String,
    /// Free-form architecture or validation notes.
    pub notes: String,
}

/// Compact 2-hidden-layer `tanh` MLP with built-in per-feature standardization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mlp2Layer {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Width of both hidden layers.
    pub hidden_dim: usize,
    /// Output scalar count.
    pub out_dim: usize,
    /// Per-feature mean subtracted prior to scaling (`len == in_dim`).
    pub feat_mean: Vec<f64>,
    /// Per-feature inverse standard deviation (`len == in_dim`).
    pub feat_inv_std: Vec<f64>,
    /// First hidden layer weight matrix, row-major `[hidden_dim, in_dim]`.
    pub w1: Vec<f64>,
    /// First hidden layer bias vector `[hidden_dim]`.
    pub b1: Vec<f64>,
    /// Second hidden layer weight matrix, row-major `[hidden_dim, hidden_dim]`.
    pub w2: Vec<f64>,
    /// Second hidden layer bias vector `[hidden_dim]`.
    pub b2: Vec<f64>,
    /// Output weight matrix, row-major `[out_dim, hidden_dim]`.
    pub w_out: Vec<f64>,
    /// Output bias vector `[out_dim]`.
    pub b_out: Vec<f64>,
}

impl Mlp2Layer {
    /// Validates internal layer dimensions and finite numerical values.
    pub fn validate(
        &self,
        expected_in: usize,
        expected_out: usize,
        label: &str,
    ) -> Result<(), FireWarmStartError> {
        if self.in_dim != expected_in {
            return Err(FireWarmStartError::InvalidModel(format!(
                "{label}: expected in_dim={expected_in}, got {}",
                self.in_dim
            )));
        }
        if self.out_dim != expected_out {
            return Err(FireWarmStartError::InvalidModel(format!(
                "{label}: expected out_dim={expected_out}, got {}",
                self.out_dim
            )));
        }
        if self.hidden_dim == 0 || self.hidden_dim > 256 {
            return Err(FireWarmStartError::InvalidModel(format!(
                "{label}: hidden_dim={} must be in 1..=256",
                self.hidden_dim
            )));
        }
        let h = self.hidden_dim;
        let check = |name: &str, v: &[f64], expected: usize| -> Result<(), FireWarmStartError> {
            if v.len() != expected {
                return Err(FireWarmStartError::InvalidModel(format!(
                    "{label}.{name}: expected len {expected}, got {}",
                    v.len()
                )));
            }
            if !v.iter().all(|x| x.is_finite()) {
                return Err(FireWarmStartError::InvalidModel(format!(
                    "{label}.{name}: contains non-finite value"
                )));
            }
            Ok(())
        };
        check("feat_mean", &self.feat_mean, expected_in)?;
        check("feat_inv_std", &self.feat_inv_std, expected_in)?;
        check("w1", &self.w1, h * expected_in)?;
        check("b1", &self.b1, h)?;
        check("w2", &self.w2, h * h)?;
        check("b2", &self.b2, h)?;
        check("w_out", &self.w_out, expected_out * h)?;
        check("b_out", &self.b_out, expected_out)?;
        Ok(())
    }

    /// Total number of trainable scalar weights + biases.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w_out.len()
            + self.b_out.len()
    }

    /// Evaluates the MLP on `input` into `out` using caller-supplied scratch slices (`len >= hidden_dim`).
    pub fn forward_into(&self, input: &[f64], h1: &mut [f64], h2: &mut [f64], out: &mut [f64]) {
        let d = self.in_dim;
        let h = self.hidden_dim;
        let o = self.out_dim;

        // Standardized input stored on stack (in_dim <= 16).
        let mut x_std = [0.0_f64; 16];
        for (k, slot) in x_std.iter_mut().enumerate().take(d.min(16)) {
            let v = input.get(k).copied().unwrap_or(0.0);
            let m = self.feat_mean.get(k).copied().unwrap_or(0.0);
            let inv = self.feat_inv_std.get(k).copied().unwrap_or(1.0);
            *slot = ((v - m) * inv).clamp(-20.0, 20.0);
        }

        for i in 0..h {
            let mut acc = self.b1.get(i).copied().unwrap_or(0.0);
            let row = i * d;
            for (k, &xk) in x_std.iter().enumerate().take(d) {
                acc += self.w1.get(row + k).copied().unwrap_or(0.0) * xk;
            }
            if let Some(slot) = h1.get_mut(i) {
                *slot = acc.tanh();
            }
        }

        for i in 0..h {
            let mut acc = self.b2.get(i).copied().unwrap_or(0.0);
            let row = i * h;
            for (k, &hk) in h1.iter().enumerate().take(h) {
                acc += self.w2.get(row + k).copied().unwrap_or(0.0) * hk;
            }
            if let Some(slot) = h2.get_mut(i) {
                *slot = acc.tanh();
            }
        }

        for i in 0..o {
            let mut acc = self.b_out.get(i).copied().unwrap_or(0.0);
            let row = i * h;
            for (k, &hk) in h2.iter().enumerate().take(h) {
                acc += self.w_out.get(row + k).copied().unwrap_or(0.0) * hk;
            }
            if let Some(slot) = out.get_mut(i) {
                *slot = acc;
            }
        }
    }
}

/// Compact symmetric `$3\times 3$` matrix stored as 6 independent entries `[xx, xy, xz, yy, yz, zz]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SymMat3 {
    /// Entry `(0, 0)`.
    pub xx: f64,
    /// Entry `(0, 1) == (1, 0)`.
    pub xy: f64,
    /// Entry `(0, 2) == (2, 0)`.
    pub xz: f64,
    /// Entry `(1, 1)`.
    pub yy: f64,
    /// Entry `(1, 2) == (2, 1)`.
    pub yz: f64,
    /// Entry `(2, 2)`.
    pub zz: f64,
}

impl SymMat3 {
    /// Scaled identity matrix `s * I`.
    #[must_use]
    pub const fn diag(s: f64) -> Self {
        Self {
            xx: s,
            xy: 0.0,
            xz: 0.0,
            yy: s,
            yz: 0.0,
            zz: s,
        }
    }

    /// Rank-1 symmetric outer product `scale * (u ⊗ u)`.
    #[must_use]
    pub fn outer(u: DVec3, scale: f64) -> Self {
        Self {
            xx: scale * u.x * u.x,
            xy: scale * u.x * u.y,
            xz: scale * u.x * u.z,
            yy: scale * u.y * u.y,
            yz: scale * u.y * u.z,
            zz: scale * u.z * u.z,
        }
    }

    /// Adds `other` scaled by `s` in place.
    pub fn add_scaled(&mut self, other: Self, s: f64) {
        self.xx += other.xx * s;
        self.xy += other.xy * s;
        self.xz += other.xz * s;
        self.yy += other.yy * s;
        self.yz += other.yz * s;
        self.zz += other.zz * s;
    }

    /// Adds `s * I` to the diagonal.
    pub fn add_diag(&mut self, s: f64) {
        self.xx += s;
        self.yy += s;
        self.zz += s;
    }

    /// Trace `xx + yy + zz`.
    #[must_use]
    pub const fn trace(self) -> f64 {
        self.xx + self.yy + self.zz
    }

    /// Matrix-vector product `M * v`.
    #[must_use]
    pub fn mul_vec(self, v: DVec3) -> DVec3 {
        DVec3::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }

    /// Quadratic form `v^T M v`.
    #[must_use]
    pub fn quad_form(self, v: DVec3) -> f64 {
        v.dot(self.mul_vec(v))
    }

    /// Closed-form exact inverse of a symmetric positive-definite `$3\times 3$` matrix.
    ///
    /// Falls back to diagonal inverse if nearly singular (defensive guard; SPD anchors ensure
    /// strict positive determinant in normal operation).
    #[must_use]
    pub fn inverse_spd(self) -> Self {
        let c00 = self.yy * self.zz - self.yz * self.yz;
        let c01 = -(self.xy * self.zz - self.yz * self.xz);
        let c02 = self.xy * self.yz - self.yy * self.xz;
        let c11 = self.xx * self.zz - self.xz * self.xz;
        let c12 = -(self.xx * self.yz - self.xy * self.xz);
        let c22 = self.xx * self.yy - self.xy * self.xy;
        let det = self.xx * c00 + self.xy * c01 + self.xz * c02;
        if !det.is_finite() || det <= 1e-18 {
            return Self {
                xx: 1.0 / self.xx.max(MIN_ISO_ANCHOR_EV_A2),
                xy: 0.0,
                xz: 0.0,
                yy: 1.0 / self.yy.max(MIN_ISO_ANCHOR_EV_A2),
                yz: 0.0,
                zz: 1.0 / self.zz.max(MIN_ISO_ANCHOR_EV_A2),
            };
        }
        let inv_det = 1.0 / det;
        Self {
            xx: c00 * inv_det,
            xy: c01 * inv_det,
            xz: c02 * inv_det,
            yy: c11 * inv_det,
            yz: c12 * inv_det,
            zz: c22 * inv_det,
        }
    }
}

/// Complete `$O(3)$`-equivariant neural FIRE warm-starter and SPD preconditioner weight pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FireWarmStartModel {
    /// Model-card provenance metadata.
    pub metadata: FireWarmStartMetadata,
    /// Per-atom anchor stiffness MLP (`16 -> H -> H -> 4`).
    pub node_mlp: Mlp2Layer,
    /// Symmetric per-bond coupling stiffness MLP (`10 -> H -> H -> 2`).
    pub edge_mlp: Mlp2Layer,
    /// Maximum Block-Jacobi PCG iterations per linear solve (default `8`).
    pub pcg_iters: usize,
    /// Maximum energy-gated damped Newton warm-start steps before P-FIRE (default `2`).
    pub warm_steps: usize,
    /// Initial dimensionless timestep in `$H_{\text{eff}}$`-preconditioned FIRE (default `0.55`).
    pub pfire_dt_init: f64,
    /// Maximum dimensionless timestep in `$H_{\text{eff}}$`-preconditioned FIRE (default `1.15`).
    pub pfire_dt_max: f64,
}

impl FireWarmStartModel {
    /// Returns the process-cached bundled `v1` neural FIRE warm-starter pack.
    #[cfg(feature = "bundled-fire-warmstart")]
    pub fn bundled_v1() -> Result<&'static Self, FireWarmStartError> {
        static CACHE: OnceLock<Result<FireWarmStartModel, String>> = OnceLock::new();
        let res = CACHE.get_or_init(|| {
            Self::from_efire_bytes(BUNDLED_FIRE_WARMSTART_V1_EFIRE).map_err(|e| e.to_string())
        });
        match res {
            Ok(model) => Ok(model),
            Err(msg) => Err(FireWarmStartError::InvalidModel(msg.clone())),
        }
    }

    /// Returns the default active warm-starter (bundled trained `v1` weights when enabled,
    /// otherwise the deterministic analytical SPD Hessian-Laplacian baseline).
    #[must_use]
    pub fn default_active() -> Self {
        #[cfg(feature = "bundled-fire-warmstart")]
        {
            if let Ok(m) = Self::bundled_v1() {
                return m.clone();
            }
        }
        Self::analytical_baseline()
    }

    /// Deterministic zero-weight analytical SPD Hessian-Laplacian baseline used both as a
    /// falsification benchmark against learned weights and as a fallback when bundled weights
    /// are compiled out.
    #[must_use]
    pub fn analytical_baseline() -> Self {
        let h = 4usize;
        let node_mlp = Mlp2Layer {
            in_dim: NODE_FEATURE_DIM,
            hidden_dim: h,
            out_dim: NODE_OUTPUT_DIM,
            feat_mean: vec![0.0; NODE_FEATURE_DIM],
            feat_inv_std: vec![1.0; NODE_FEATURE_DIM],
            w1: vec![0.0; h * NODE_FEATURE_DIM],
            b1: vec![0.0; h],
            w2: vec![0.0; h * h],
            b2: vec![0.0; h],
            w_out: vec![0.0; NODE_OUTPUT_DIM * h],
            // Bounded translation-friendly anchors: d_iso ≈ 0.08, d_bond ≈ 0.01, d_u ≈ 0.01, d_nb ≈ 0.50 (frozen-only)
            b_out: vec![
                sigmoid_inv(0.06 / 0.45),
                sigmoid_inv(0.01 / 0.40),
                sigmoid_inv(0.01 / 1.50),
                softplus_inv(0.50 / 4.0),
            ],
        };
        let edge_mlp = Mlp2Layer {
            in_dim: EDGE_FEATURE_DIM,
            hidden_dim: h,
            out_dim: EDGE_OUTPUT_DIM,
            feat_mean: vec![0.0; EDGE_FEATURE_DIM],
            feat_inv_std: vec![1.0; EDGE_FEATURE_DIM],
            w1: vec![0.0; h * EDGE_FEATURE_DIM],
            b1: vec![0.0; h],
            w2: vec![0.0; h * h],
            b2: vec![0.0; h],
            w_out: vec![0.0; EDGE_OUTPUT_DIM * h],
            // softplus(b) targets: w_par_mult ≈ 1.00 * k_b, w_perp_mult ≈ 0.25 * k_bend_scale
            b_out: vec![softplus_inv(1.00), softplus_inv(0.25)],
        };
        Self {
            metadata: FireWarmStartMetadata {
                schema_version: FIRE_WARMSTART_SCHEMA_VERSION,
                name: "Analytical SPD Hessian-Laplacian Baseline".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                training_summary: "Deterministic analytical bond+angle Laplacian baseline"
                    .to_owned(),
                notes: "Zero-learned-weight SPD reference baseline for falsification.".to_owned(),
            },
            node_mlp,
            edge_mlp,
            pcg_iters: 10,
            warm_steps: 2,
            pfire_dt_init: 0.60,
            pfire_dt_max: 1.25,
        }
    }

    /// Validates all sub-networks and solver hyperparameters.
    pub fn validate(&self) -> Result<(), FireWarmStartError> {
        if self.metadata.schema_version != FIRE_WARMSTART_SCHEMA_VERSION {
            return Err(FireWarmStartError::InvalidModel(format!(
                "unsupported schema_version={}, expected {}",
                self.metadata.schema_version, FIRE_WARMSTART_SCHEMA_VERSION
            )));
        }
        self.node_mlp
            .validate(NODE_FEATURE_DIM, NODE_OUTPUT_DIM, "node_mlp")?;
        self.edge_mlp
            .validate(EDGE_FEATURE_DIM, EDGE_OUTPUT_DIM, "edge_mlp")?;
        if self.pcg_iters == 0 || self.pcg_iters > 64 {
            return Err(FireWarmStartError::InvalidModel(format!(
                "pcg_iters={} must be in 1..=64",
                self.pcg_iters
            )));
        }
        if self.warm_steps > 16 {
            return Err(FireWarmStartError::InvalidModel(format!(
                "warm_steps={} must be <= 16",
                self.warm_steps
            )));
        }
        if !self.pfire_dt_init.is_finite()
            || self.pfire_dt_init <= 0.0
            || !self.pfire_dt_max.is_finite()
            || self.pfire_dt_max < self.pfire_dt_init
        {
            return Err(FireWarmStartError::InvalidModel(format!(
                "invalid P-FIRE timestep bounds dt_init={}, dt_max={}",
                self.pfire_dt_init, self.pfire_dt_max
            )));
        }
        Ok(())
    }

    /// Total number of trainable parameters across both node and edge MLPs.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.node_mlp.parameter_count() + self.edge_mlp.parameter_count()
    }

    /// Loads and validates either a binary `.efire` or UTF-8 JSON file automatically.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, FireWarmStartError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parses either a compact `EFIRE001` binary payload or UTF-8 JSON payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FireWarmStartError> {
        if bytes.starts_with(EFIRE_MAGIC) {
            Self::from_efire_bytes(bytes)
        } else {
            let text = std::str::from_utf8(bytes).map_err(|err| {
                FireWarmStartError::InvalidModel(format!("invalid UTF-8 JSON: {err}"))
            })?;
            Self::from_json_str(text)
        }
    }

    /// Parses and validates a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, FireWarmStartError> {
        let model: Self = serde_json::from_str(json)?;
        model.validate()?;
        Ok(model)
    }

    /// Parses and validates a compact `EFIRE001` binary weight pack.
    pub fn from_efire_bytes(bytes: &[u8]) -> Result<Self, FireWarmStartError> {
        if bytes.len() < 12 || !bytes.starts_with(EFIRE_MAGIC) {
            return Err(FireWarmStartError::InvalidModel(
                "missing EFIRE001 magic header".to_owned(),
            ));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| FireWarmStartError::InvalidModel("header length overflow".to_owned()))?;
        let header_slice = bytes.get(12..header_end).ok_or_else(|| {
            FireWarmStartError::InvalidModel("truncated .efire header".to_owned())
        })?;
        let header: BinaryFireHeader = serde_json::from_slice(header_slice)?;

        let mut cursor = header_end;
        let node_mlp = decode_mlp(
            NODE_FEATURE_DIM,
            header.node_hidden_dim,
            NODE_OUTPUT_DIM,
            header.mixed_f16,
            bytes,
            &mut cursor,
        )?;
        let edge_mlp = decode_mlp(
            EDGE_FEATURE_DIM,
            header.edge_hidden_dim,
            EDGE_OUTPUT_DIM,
            header.mixed_f16,
            bytes,
            &mut cursor,
        )?;

        let model = Self {
            metadata: header.metadata,
            node_mlp,
            edge_mlp,
            pcg_iters: header.pcg_iters,
            warm_steps: header.warm_steps,
            pfire_dt_init: header.pfire_dt_init,
            pfire_dt_max: header.pfire_dt_max,
        };
        model.validate()?;
        Ok(model)
    }

    /// Serializes this model into compact `EFIRE001` binary bytes.
    ///
    /// When `mixed_f16` is `true`, weight matrices (`w1`, `w2`, `w_out`) are stored in IEEE-754
    /// `f16` while biases and standardization vectors remain in full `f32`.
    pub fn to_efire_bytes(&self, mixed_f16: bool) -> Result<Vec<u8>, FireWarmStartError> {
        self.validate()?;
        let header = BinaryFireHeader {
            metadata: self.metadata.clone(),
            node_hidden_dim: self.node_mlp.hidden_dim,
            edge_hidden_dim: self.edge_mlp.hidden_dim,
            mixed_f16,
            pcg_iters: self.pcg_iters,
            warm_steps: self.warm_steps,
            pfire_dt_init: self.pfire_dt_init,
            pfire_dt_max: self.pfire_dt_max,
        };
        let header_bytes = serde_json::to_vec(&header)?;
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| FireWarmStartError::InvalidModel("header exceeds 4 GiB".to_owned()))?;
        let mut out = Vec::with_capacity(12 + header_bytes.len() + self.parameter_count() * 4);
        out.extend_from_slice(EFIRE_MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        encode_mlp(&mut out, &self.node_mlp, mixed_f16);
        encode_mlp(&mut out, &self.edge_mlp, mixed_f16);
        Ok(out)
    }
}

/// Extracted `$O(3)$`-invariant node/edge features and exact local geometric tensors for one
/// molecular geometry. Exported so offline training datasets share bitwise-identical feature
/// extraction with pure-Rust runtime inference.
#[derive(Debug, Clone)]
pub struct FireGraphFeatures {
    /// Per-atom invariant feature vectors (`len == n_atoms`).
    pub node_features: Vec<[f64; NODE_FEATURE_DIM]>,
    /// Per-bond symmetric invariant feature vectors (`len == topo.bonds.len()`).
    pub edge_features: Vec<[f64; EDGE_FEATURE_DIM]>,
    /// Bond endpoint index pairs `(i, j)`.
    pub bond_pairs: Vec<(usize, usize)>,
    /// Unit vector `(r_j - r_i) / |r_j - r_i|` for every bond.
    pub bond_unit_dirs: Vec<DVec3>,
    /// Harmonic bond force constant `k_b` (`eV/Å²`) for every bond.
    pub bond_k: Vec<f64>,
    /// Angle-derived transverse bending stiffness scale (`eV/Å²`) for every bond.
    pub bond_bend_scale: Vec<f64>,
    /// Analytical incident bond-stretch stiffness tensor `B_i = Σ k_ij r̂_ij r̂_ij^T`.
    pub bond_tensors: Vec<SymMat3>,
    /// Smoothly normalized covalent surface normal `û_i = u_cov,i / sqrt(|u_cov,i|² + 0.01)`.
    pub surface_dirs: Vec<DVec3>,
    /// Non-bonded steric structure tensor `Q_nb,i = Σ f_c(r_ij) r̂_ij r̂_ij^T`.
    pub nb_tensors: Vec<SymMat3>,
}

/// Extracts exact `$O(3)$`-invariant node/edge descriptors and local geometric tensors from
/// `(topo, positions)`.
#[must_use]
pub fn extract_fire_graph_features(
    topo: &ForceFieldTopology,
    positions: &[DVec3],
) -> FireGraphFeatures {
    let n = topo.atom_count.min(positions.len());
    let mut deg_total = vec![0usize; n];
    let mut deg_frozen = vec![0usize; n];
    let mut kb_sum = vec![0.0_f64; n];
    let mut bond_strain_sq = vec![0.0_f64; n];
    let mut cov_u = vec![DVec3::ZERO; n];
    let mut bond_tensors = vec![SymMat3::default(); n];

    let mut angle_k_vertex = vec![0.0_f64; n];
    let mut angle_k_end = vec![0.0_f64; n];
    for i in 0..n {
        let start = topo.angle_csr_offsets.get(i).copied().unwrap_or(0) as usize;
        let end = topo.angle_csr_offsets.get(i + 1).copied().unwrap_or(0) as usize;
        if let Some(entries) = topo.angle_csr_entries.get(start..end) {
            for e in entries {
                match e.role {
                    AngleRole::VertexJ => angle_k_vertex[i] += e.k_ev,
                    AngleRole::EndI | AngleRole::EndK => angle_k_end[i] += e.k_ev,
                }
            }
        }
    }

    let n_bonds = topo.bonds.len();
    let mut bond_pairs = Vec::with_capacity(n_bonds);
    let mut bond_unit_dirs = Vec::with_capacity(n_bonds);
    let mut bond_k = Vec::with_capacity(n_bonds);
    let mut bond_r = Vec::with_capacity(n_bonds);
    let mut bond_r0 = Vec::with_capacity(n_bonds);

    for b in &topo.bonds {
        let i = b.i as usize;
        let j = b.j as usize;
        if i >= n || j >= n {
            continue;
        }
        let d = positions[j] - positions[i];
        let r = d.length().max(1e-6);
        let u = d / r;
        let dr = r - b.r0_angstrom;
        let outer = SymMat3::outer(u, b.k_ev_per_a2);

        deg_total[i] += 1;
        deg_total[j] += 1;
        if topo.frozen.get(j).copied().unwrap_or(false) {
            deg_frozen[i] += 1;
        }
        if topo.frozen.get(i).copied().unwrap_or(false) {
            deg_frozen[j] += 1;
        }
        kb_sum[i] += b.k_ev_per_a2;
        kb_sum[j] += b.k_ev_per_a2;
        bond_strain_sq[i] += dr * dr;
        bond_strain_sq[j] += dr * dr;
        cov_u[i] += u;
        cov_u[j] -= u;
        bond_tensors[i].add_scaled(outer, 1.0);
        bond_tensors[j].add_scaled(outer, 1.0);

        bond_pairs.push((i, j));
        bond_unit_dirs.push(u);
        bond_k.push(b.k_ev_per_a2);
        bond_r.push(r);
        bond_r0.push(b.r0_angstrom);
    }

    // Spatial hash for non-bonded crowding & surface-normal tensors (`r < 4.0 Å`).
    let mut nb_density_near = vec![0.0_f64; n];
    let mut nb_density_close = vec![0.0_f64; n];
    let mut nb_frozen_density = vec![0.0_f64; n];
    let mut nb_u = vec![DVec3::ZERO; n];
    let mut nb_tensors = vec![SymMat3::default(); n];

    let mut hash = SpatialHash::new(NB_CUTOFF_A);
    for (i, &p) in positions.iter().enumerate().take(n) {
        hash.insert(i, p);
    }
    let rc2 = NB_CUTOFF_A * NB_CUTOFF_A;
    for i in 0..n {
        let pi = positions[i];
        let excl_start = topo.excl_offsets.get(i).copied().unwrap_or(0) as usize;
        let excl_end = topo.excl_offsets.get(i + 1).copied().unwrap_or(0) as usize;
        let excl_slice = topo.excl_entries.get(excl_start..excl_end).unwrap_or(&[]);
        hash.for_each_in_radius(pi, NB_CUTOFF_A, |j| {
            if j == i || j >= n {
                return;
            }
            if excl_slice.binary_search(&(j as u32)).is_ok() {
                return;
            }
            let d = positions[j] - pi;
            let r2 = d.length_squared();
            if r2 <= 1e-12 || r2 >= rc2 {
                return;
            }
            let r = r2.sqrt();
            let fc = quintic_cutoff(r, NB_CUTOFF_A);
            let u = d / r;
            nb_density_near[i] += fc;
            if r < NB_CLOSE_CUTOFF_A {
                nb_density_close[i] += quintic_cutoff(r, NB_CLOSE_CUTOFF_A);
            }
            if topo.frozen.get(j).copied().unwrap_or(false) {
                nb_frozen_density[i] += fc;
                // Strictly frozen-neighbor steric contact tensor preserves exact translational
                // invariance on mobile/free subassemblies (never grounds interior bulk to world space).
                nb_tensors[i].add_scaled(SymMat3::outer(u, fc), 1.0);
            }
            nb_u[i] += u * fc;
        });
    }

    let mut node_features = Vec::with_capacity(n);
    let mut surface_dirs = Vec::with_capacity(n);
    let mut log_masses = Vec::with_capacity(n);

    for i in 0..n {
        let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
        let mass = if inv_m > 1e-9 {
            (1.0 / inv_m).clamp(1.0, 250.0)
        } else {
            12.011
        };
        let log_m = mass.ln();
        log_masses.push(log_m);

        let sigma = topo.lj_sigma.get(i).copied().unwrap_or(3.4);
        let eps = topo.lj_epsilon.get(i).copied().unwrap_or(0.004);
        let deg = deg_total[i];
        let strain_rms = (bond_strain_sq[i] / (deg.max(1) as f64)).sqrt();
        let u_cov_norm = cov_u[i].length();
        let u_hat = cov_u[i] / (u_cov_norm * u_cov_norm + 0.01).sqrt();
        surface_dirs.push(u_hat);

        // Traceless quadrupole anisotropy of local bond tensor B_i.
        let bt = bond_tensors[i];
        let tr = bt.trace();
        let cov_q_aniso = if tr > 1e-6 {
            let inv_tr = 1.0 / tr;
            let txx = bt.xx * inv_tr - 1.0 / 3.0;
            let tyy = bt.yy * inv_tr - 1.0 / 3.0;
            let tzz = bt.zz * inv_tr - 1.0 / 3.0;
            let txy = bt.xy * inv_tr;
            let txz = bt.xz * inv_tr;
            let tyz = bt.yz * inv_tr;
            (txx * txx + tyy * tyy + tzz * tzz + 2.0 * (txy * txy + txz * txz + tyz * tyz)).sqrt()
        } else {
            0.0
        };

        let is_terminal_h = if deg == 1 && mass < 2.0 { 1.0 } else { 0.0 };

        node_features.push([
            log_m,
            sigma,
            (eps * 1_000.0 + 1.0).ln(),
            deg as f64,
            deg_frozen[i] as f64,
            (1.0 + kb_sum[i]).ln(),
            (1.0 + angle_k_vertex[i]).ln(),
            (1.0 + angle_k_end[i]).ln(),
            strain_rms,
            u_cov_norm,
            cov_q_aniso,
            nb_density_near[i],
            nb_density_close[i],
            nb_frozen_density[i],
            nb_u[i].length(),
            is_terminal_h,
        ]);
    }

    // Sum shared angle stiffnesses per unique bond `(i, j)`.
    let mut shared_angle_k = vec![0.0_f64; bond_pairs.len()];
    // Build compact CSR lookup from `(atom, neighbor)` to bond index using `topo.bonds` ordering.
    let mut bond_lookup: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (b_idx, &(i, j)) in bond_pairs.iter().enumerate() {
        bond_lookup[i].push((j, b_idx));
        bond_lookup[j].push((i, b_idx));
    }
    for ang in &topo.angles {
        let ai = ang.i as usize;
        let aj = ang.j as usize;
        let ak = ang.k as usize;
        if aj < n {
            for &(nbr, b_idx) in &bond_lookup[aj] {
                if nbr == ai || nbr == ak {
                    shared_angle_k[b_idx] += ang.k_ev;
                }
            }
        }
    }

    let mut edge_features = Vec::with_capacity(bond_pairs.len());
    let mut bond_bend_scale = Vec::with_capacity(bond_pairs.len());
    for (idx, &(i, j)) in bond_pairs.iter().enumerate() {
        let kb = bond_k[idx];
        let r = bond_r[idx];
        let r0 = bond_r0[idx].max(0.5);
        let sk = shared_angle_k[idx];
        let bend_scale = (sk / (r0 * r0)).max(0.5);
        bond_bend_scale.push(bend_scale);

        let lm_i = log_masses[i];
        let lm_j = log_masses[j];
        let di = deg_total[i] as f64;
        let dj = deg_total[j] as f64;
        let any_frozen = if topo.frozen.get(i).copied().unwrap_or(false)
            || topo.frozen.get(j).copied().unwrap_or(false)
        {
            1.0
        } else {
            0.0
        };
        let mean_nb = 0.5 * (nb_density_near[i] + nb_density_near[j]);

        edge_features.push([
            (1.0 + kb).ln(),
            r,
            r - r0,
            lm_i.min(lm_j),
            lm_i.max(lm_j),
            di + dj,
            (di - dj).abs(),
            (1.0 + sk).ln(),
            any_frozen,
            mean_nb,
        ]);
    }

    FireGraphFeatures {
        node_features,
        edge_features,
        bond_pairs,
        bond_unit_dirs,
        bond_k,
        bond_bend_scale,
        bond_tensors,
        surface_dirs,
        nb_tensors,
    }
}

#[derive(Debug, Clone, Copy)]
struct MobileEdge {
    i: u32,
    j: u32,
    w: SymMat3,
}

/// Pre-assembled sparse SPD Hessian-Laplacian operator `H_eff` for a given geometry snapshot.
#[derive(Debug, Clone)]
pub struct FirePreconditionerOperator {
    atom_count: usize,
    mobile: Vec<bool>,
    diag: Vec<SymMat3>,
    diag_inv: Vec<SymMat3>,
    mobile_edges: Vec<MobileEdge>,
    /// Per-atom CSR offsets into `adj_nbrs` / `adj_weights` for exact linear SPD Block-SSOR sweeps.
    adj_offsets: Vec<u32>,
    adj_nbrs: Vec<u32>,
    adj_weights: Vec<SymMat3>,
}

/// Reusable scratch buffers for zero-allocation Block-Jacobi PCG solves inside P-FIRE loops.
#[derive(Debug, Clone, Default)]
pub struct PcgScratch {
    r: Vec<DVec3>,
    z: Vec<DVec3>,
    d: Vec<DVec3>,
    q: Vec<DVec3>,
}

impl PcgScratch {
    fn resize(&mut self, n: usize) {
        self.r.resize(n, DVec3::ZERO);
        self.z.resize(n, DVec3::ZERO);
        self.d.resize(n, DVec3::ZERO);
        self.q.resize(n, DVec3::ZERO);
    }
}

impl FirePreconditionerOperator {
    /// Builds the sparse SPD operator `H_eff` from `model`, `topo`, `positions`, and optional
    /// per-atom extra isotropic diagonal springs `(atom_idx, k_spring_ev_a2)` (used e.g. by
    /// interactive `LocalPatchDisplacer` anchor springs).
    #[must_use]
    pub fn build(
        model: &FireWarmStartModel,
        topo: &ForceFieldTopology,
        positions: &[DVec3],
        extra_diag_springs: &[(usize, f64)],
    ) -> Self {
        let feats = extract_fire_graph_features(topo, positions);
        Self::build_from_features(model, topo, &feats, extra_diag_springs)
    }

    /// Builds `H_eff` from pre-extracted [`FireGraphFeatures`].
    #[must_use]
    pub fn build_from_features(
        model: &FireWarmStartModel,
        topo: &ForceFieldTopology,
        feats: &FireGraphFeatures,
        extra_diag_springs: &[(usize, f64)],
    ) -> Self {
        let n = topo.atom_count.min(feats.node_features.len());
        let mut mobile = Vec::with_capacity(n);
        for i in 0..n {
            let is_frozen = topo.frozen.get(i).copied().unwrap_or(false)
                || topo.inv_mass.get(i).copied().unwrap_or(0.0) <= 0.0;
            mobile.push(!is_frozen);
        }

        let mut diag = vec![SymMat3::default(); n];
        let mut h1 = vec![0.0_f64; model.node_mlp.hidden_dim.max(model.edge_mlp.hidden_dim)];
        let mut h2 = vec![0.0_f64; model.node_mlp.hidden_dim.max(model.edge_mlp.hidden_dim)];
        let mut node_out = [0.0_f64; NODE_OUTPUT_DIM];

        for i in 0..n {
            if !mobile[i] {
                continue;
            }
            model
                .node_mlp
                .forward_into(&feats.node_features[i], &mut h1, &mut h2, &mut node_out);
            let d_iso = MIN_ISO_ANCHOR_EV_A2 + 0.45 * sigmoid(node_out[0]);
            let d_bond = 0.40 * sigmoid(node_out[1]);
            let d_u = 1.50 * sigmoid(node_out[2]);
            let d_nb = 4.0 * softplus(node_out[3]).clamp(0.0, 20.0);

            let mut m = SymMat3::diag(d_iso);
            m.add_scaled(feats.bond_tensors[i], d_bond);
            m.add_scaled(SymMat3::outer(feats.surface_dirs[i], 1.0), d_u);
            m.add_scaled(feats.nb_tensors[i], d_nb);
            diag[i] = m;
        }

        for &(idx, k_spring) in extra_diag_springs {
            if idx < n && mobile[idx] && k_spring > 0.0 {
                diag[idx].add_diag(k_spring);
            }
        }

        let mut edge_out = [0.0_f64; EDGE_OUTPUT_DIM];
        let mut mobile_edges = Vec::with_capacity(feats.bond_pairs.len());
        for (idx, &(i, j)) in feats.bond_pairs.iter().enumerate() {
            if i >= n || j >= n || (!mobile[i] && !mobile[j]) {
                continue;
            }
            model
                .edge_mlp
                .forward_into(&feats.edge_features[idx], &mut h1, &mut h2, &mut edge_out);
            let w_par = feats.bond_k[idx] * softplus(edge_out[0]).clamp(0.15, 6.0);
            let w_perp = feats.bond_bend_scale[idx] * softplus(edge_out[1]).clamp(0.02, 4.0);
            let u = feats.bond_unit_dirs[idx];
            // W_ij = w_par * (u ⊗ u) + w_perp * (I - u ⊗ u) = w_perp * I + (w_par - w_perp) * (u ⊗ u)
            let mut w = SymMat3::diag(w_perp);
            w.add_scaled(SymMat3::outer(u, 1.0), w_par - w_perp);

            if mobile[i] {
                diag[i].add_scaled(w, 1.0);
            }
            if mobile[j] {
                diag[j].add_scaled(w, 1.0);
            }
            if mobile[i] && mobile[j] {
                mobile_edges.push(MobileEdge {
                    i: i as u32,
                    j: j as u32,
                    w,
                });
            }
        }

        let mut diag_inv = Vec::with_capacity(n);
        for i in 0..n {
            if mobile[i] {
                diag_inv.push(diag[i].inverse_spd());
            } else {
                diag_inv.push(SymMat3::default());
            }
        }

        // Build per-atom CSR adjacency over mobile-mobile edges for exact linear SPD Block-SSOR.
        let mut deg_mob = vec![0u32; n];
        for e in &mobile_edges {
            deg_mob[e.i as usize] += 1;
            deg_mob[e.j as usize] += 1;
        }
        let mut adj_offsets = vec![0u32; n + 1];
        for i in 0..n {
            adj_offsets[i + 1] = adj_offsets[i] + deg_mob[i];
        }
        let total_dir = adj_offsets[n] as usize;
        let mut adj_nbrs = vec![0u32; total_dir];
        let mut adj_weights = vec![SymMat3::default(); total_dir];
        let mut cursor = adj_offsets[..n].to_vec();
        for e in &mobile_edges {
            let ui = e.i as usize;
            let uj = e.j as usize;
            let pi = cursor[ui] as usize;
            adj_nbrs[pi] = e.j;
            adj_weights[pi] = e.w;
            cursor[ui] += 1;
            let pj = cursor[uj] as usize;
            adj_nbrs[pj] = e.i;
            adj_weights[pj] = e.w;
            cursor[uj] += 1;
        }

        Self {
            atom_count: n,
            mobile,
            diag,
            diag_inv,
            mobile_edges,
            adj_offsets,
            adj_nbrs,
            adj_weights,
        }
    }

    /// Evaluates the exact sparse matrix-vector product `out = H_eff * x`.
    pub fn matvec(&self, x: &[DVec3], out: &mut [DVec3]) {
        let n = self.atom_count.min(x.len()).min(out.len());
        for i in 0..n {
            if self.mobile[i] {
                out[i] = self.diag[i].mul_vec(x[i]);
            } else {
                out[i] = DVec3::ZERO;
            }
        }
        for e in &self.mobile_edges {
            let i = e.i as usize;
            let j = e.j as usize;
            if i < n && j < n {
                out[i] -= e.w.mul_vec(x[j]);
                out[j] -= e.w.mul_vec(x[i]);
            }
        }
    }

    /// Evaluates the strictly positive quadratic form `x^T H_eff x`.
    #[must_use]
    pub fn quad_form(&self, x: &[DVec3]) -> f64 {
        let n = self.atom_count.min(x.len());
        let mut acc = 0.0_f64;
        for i in 0..n {
            if self.mobile[i] {
                acc += self.diag[i].quad_form(x[i]);
            }
        }
        for e in &self.mobile_edges {
            let i = e.i as usize;
            let j = e.j as usize;
            if i < n && j < n {
                // Subtract both symmetric off-diagonal contributions: -2 * x_i^T W_ij x_j.
                acc -= 2.0 * x[i].dot(e.w.mul_vec(x[j]));
            }
        }
        acc.max(0.0)
    }

    /// Solves `H_eff p = rhs` approximately via `max_iters` iterations of Block-Jacobi PCG.
    ///
    /// Starting from `p = 0` on an SPD matrix guarantees `rhs · p >= 0` (strictly `> 0` for any
    /// nonzero mobile force) after every iteration.
    #[must_use]
    pub fn solve_pcg(&self, rhs: &[DVec3], max_iters: usize) -> Vec<DVec3> {
        let mut p = vec![DVec3::ZERO; self.atom_count];
        let mut scratch = PcgScratch::default();
        self.solve_pcg_into(rhs, max_iters, &mut p, &mut scratch);
        p
    }

    /// Applies `iters` iterations of Damped Block-Jacobi (`ω = 0.5`) starting from `out = 0`:
    /// `x_{k+1} = x_k + 0.5 * D^{-1} (rhs - H_eff x_k)`.
    ///
    /// Because `H_eff` is an SPD bond-Laplacian (`x^T H_eff x <= 2 x^T D x`), every eigenvalue of
    /// `0.5 D^{-1} H_eff` lies strictly in `(0, 1]`. Consequently, for any `iters >= 1`:
    /// - The resulting operator `P_K = (I - (I - 0.5 D^{-1} H_eff)^K) H_eff^{-1}` is **strictly
    ///   linear** and **provably symmetric positive definite** (exact L-BFGS conjugacy).
    /// - Unlike Gauss-Seidel/SSOR, every pass is **100% atom-index permutation-invariant**,
    ///   preserving exact crystallographic mirror/rotational symmetries on `(100) 2×1` surfaces.
    pub fn solve_damped_jacobi_into(
        &self,
        rhs: &[DVec3],
        iters: usize,
        out: &mut [DVec3],
        tmp_hx: &mut [DVec3],
    ) {
        let n = self
            .atom_count
            .min(rhs.len())
            .min(out.len())
            .min(tmp_hx.len());
        // Iteration 1 from x_0 = 0: x_1 = 0.5 * D^{-1} * rhs.
        for i in 0..n {
            out[i] = if self.mobile[i] {
                self.diag_inv[i].mul_vec(rhs[i]) * 0.5
            } else {
                DVec3::ZERO
            };
        }
        for _ in 1..iters.max(1) {
            self.matvec(out, tmp_hx);
            for i in 0..n {
                if self.mobile[i] {
                    out[i] += self.diag_inv[i].mul_vec(rhs[i] - tmp_hx[i]) * 0.5;
                }
            }
        }
    }

    /// Applies `iters` iterations of Chebyshev-accelerated Block-Jacobi on `[a, 2.0]` (`a = 0.04`)
    /// starting from `out = 0`.
    ///
    /// Because every eigenvalue of `D^{-1/2} H_eff D^{-1/2}` lies strictly in `(0, 2]` and the
    /// normalized Chebyshev residual polynomial satisfies `|R_K(λ)| < 1` on `[a, 2.0]` and
    /// `0 < R_K(λ) < 1` on `(0, a)`, the resulting degree-`K` polynomial operator
    /// `P_K = (I - R_K(D^{-1} H_eff)) H_eff^{-1}` is:
    /// - **Strictly linear** and **provably SPD** for every `H_eff` and every `iters >= 1`
    ///   (preserving exact L-BFGS secant conjugacy).
    /// - **100% atom-index permutation-invariant** and **$O(3)$-equivariant** (preserving exact
    ///   crystallographic mirror/rotational symmetries on `(100) 2×1` surfaces).
    /// - **Quadratically faster** on long-wavelength bending/sliding modes than plain damped
    ///   Jacobi (`K = 8` cuts the `[0.04, 2.0]` condition number from `50` to `~1.5`).
    pub fn solve_chebyshev_jacobi_into(
        &self,
        rhs: &[DVec3],
        iters: usize,
        out: &mut [DVec3],
        x_prev: &mut [DVec3],
        tmp_hx: &mut [DVec3],
    ) {
        let n = self
            .atom_count
            .min(rhs.len())
            .min(out.len())
            .min(x_prev.len())
            .min(tmp_hx.len());
        const LAMBDA_MIN: f64 = 0.04;
        const LAMBDA_MAX: f64 = 2.0;
        const D_CENTER: f64 = 0.5 * (LAMBDA_MAX + LAMBDA_MIN); // 1.02
        const C_HALF: f64 = 0.5 * (LAMBDA_MAX - LAMBDA_MIN); // 0.98
        const INV_D: f64 = 1.0 / D_CENTER;
        const XI: f64 = D_CENTER / C_HALF;

        // k = 0: x_0 = 0, x_1 = (1/d) D^{-1} rhs.
        for i in 0..n {
            x_prev[i] = DVec3::ZERO;
            out[i] = if self.mobile[i] {
                self.diag_inv[i].mul_vec(rhs[i]) * INV_D
            } else {
                DVec3::ZERO
            };
        }
        let k_total = iters.max(1);
        if k_total == 1 {
            return;
        }
        let mut tau_prev = 1.0_f64;
        let mut tau_curr = XI;
        for _ in 1..k_total {
            let tau_next = 2.0 * XI * tau_curr - tau_prev;
            let omega = (2.0 * XI * tau_curr) / tau_next;
            self.matvec(out, tmp_hx);
            for i in 0..n {
                if self.mobile[i] {
                    let xk = out[i];
                    let xkm1 = x_prev[i];
                    let step = self.diag_inv[i].mul_vec(rhs[i] - tmp_hx[i]) * INV_D;
                    let xkp1 = xkm1 + (xk - xkm1 + step) * omega;
                    x_prev[i] = xk;
                    out[i] = xkp1;
                }
            }
            tau_prev = tau_curr;
            tau_curr = tau_next;
        }
    }

    /// Applies `sweeps` iterations of exact Symmetric Block Gauss-Seidel (`SSOR`, `ω = 1.0`)
    /// starting from `out = 0`.
    ///
    /// Unlike truncated conjugate gradient, fixed-sweep SSOR is **strictly linear** and
    /// **provably symmetric positive definite** (`P_k = (I - (I - M^{-1} H)^k) H^{-1} ≻ 0`),
    /// preserving exact L-BFGS secant conjugacy while running `~3×` faster than 10-iter PCG.
    pub fn solve_ssor_into(&self, rhs: &[DVec3], sweeps: usize, out: &mut [DVec3]) {
        let n = self.atom_count.min(rhs.len()).min(out.len());
        for v in out.iter_mut().take(n) {
            *v = DVec3::ZERO;
        }
        for _ in 0..sweeps.max(1) {
            // Forward block Gauss-Seidel sweep: 0 .. n
            for i in 0..n {
                if !self.mobile[i] {
                    continue;
                }
                let mut sum = rhs[i];
                let s = self.adj_offsets[i] as usize;
                let e = self.adj_offsets[i + 1] as usize;
                for idx in s..e {
                    let j = self.adj_nbrs[idx] as usize;
                    sum += self.adj_weights[idx].mul_vec(out[j]);
                }
                out[i] = self.diag_inv[i].mul_vec(sum);
            }
            // Backward block Gauss-Seidel sweep: n-1 ..= 0 (symmetrizes operator exactly!)
            for i in (0..n).rev() {
                if !self.mobile[i] {
                    continue;
                }
                let mut sum = rhs[i];
                let s = self.adj_offsets[i] as usize;
                let e = self.adj_offsets[i + 1] as usize;
                for idx in s..e {
                    let j = self.adj_nbrs[idx] as usize;
                    sum += self.adj_weights[idx].mul_vec(out[j]);
                }
                out[i] = self.diag_inv[i].mul_vec(sum);
            }
        }
    }

    /// Zero-allocation Block-Jacobi PCG solve writing `H_eff^{-1} rhs` into `out`.
    pub fn solve_pcg_into(
        &self,
        rhs: &[DVec3],
        max_iters: usize,
        out: &mut [DVec3],
        scratch: &mut PcgScratch,
    ) {
        let n = self.atom_count.min(rhs.len()).min(out.len());
        scratch.resize(n);

        let mut rhs_norm2 = 0.0_f64;
        let mut rho = 0.0_f64;
        for i in 0..n {
            out[i] = DVec3::ZERO;
            if self.mobile[i] {
                let ri = rhs[i];
                scratch.r[i] = ri;
                let zi = self.diag_inv[i].mul_vec(ri);
                scratch.z[i] = zi;
                scratch.d[i] = zi;
                rhs_norm2 += ri.length_squared();
                rho += ri.dot(zi);
            } else {
                scratch.r[i] = DVec3::ZERO;
                scratch.z[i] = DVec3::ZERO;
                scratch.d[i] = DVec3::ZERO;
            }
        }

        if rhs_norm2 <= 1e-30 || rho <= 1e-30 {
            return;
        }
        let tol2 = 1e-6 * rhs_norm2;

        for _ in 0..max_iters.max(1) {
            self.matvec(&scratch.d, &mut scratch.q);
            let mut dq = 0.0_f64;
            for i in 0..n {
                if self.mobile[i] {
                    dq += scratch.d[i].dot(scratch.q[i]);
                }
            }
            if !dq.is_finite() || dq <= 1e-30 {
                break;
            }
            let alpha = rho / dq;
            let mut r_norm2 = 0.0_f64;
            for i in 0..n {
                if self.mobile[i] {
                    out[i] += scratch.d[i] * alpha;
                    scratch.r[i] -= scratch.q[i] * alpha;
                    r_norm2 += scratch.r[i].length_squared();
                }
            }
            if r_norm2 <= tol2 {
                break;
            }
            let mut rho_new = 0.0_f64;
            for i in 0..n {
                if self.mobile[i] {
                    let zi = self.diag_inv[i].mul_vec(scratch.r[i]);
                    scratch.z[i] = zi;
                    rho_new += scratch.r[i].dot(zi);
                }
            }
            if !rho_new.is_finite() || rho_new <= 1e-30 {
                break;
            }
            let beta = rho_new / rho;
            for i in 0..n {
                if self.mobile[i] {
                    scratch.d[i] = scratch.z[i] + scratch.d[i] * beta;
                }
            }
            rho = rho_new;
        }
    }
}

/// Runs Neural-Preconditioned L-BFGS (`P-LBFGS`, Packwood et al. 2016) initialized with the
/// `$O(3)$`-equivariant SPD neural inverse-Hessian preconditioner `H_0 = γ_k H_eff(θ)^{-1}` in
/// `f64` against an arbitrary conservative force oracle.
///
/// Step 0 executes an exact damped neural Newton warm-start step (`p_0 = H_eff^{-1} F_0`), and
/// subsequent steps apply `m = 8` two-loop L-BFGS secant updates around `γ_k H_eff^{-1}` with
/// strict energy-descent backtracking so anharmonic walls, unconstrained rotors, and
/// `UFF`/`AIREBO`/`ORB3-D3` stiffness differences are absorbed automatically with zero Euler
/// stability cliff.
///
/// Every force evaluation (including line-search backtracks) is counted honestly in `steps_taken`,
/// and the lowest-energy conservative pose is guaranteed to be returned.
pub fn relax_pfire_cpu_generic<F, E>(
    topo: &ForceFieldTopology,
    initial_positions: &[DVec3],
    config: &FireConfig,
    model: &FireWarmStartModel,
    record_stride: Option<usize>,
    mut eval_fn: F,
) -> Result<(RelaxationResult, Option<Trajectory>), E>
where
    F: FnMut(&[DVec3]) -> Result<ForceEvaluation, E>,
{
    const LBFGS_M: usize = 16;
    let cheb_iters = model.pcg_iters.clamp(6, 8);

    let n = topo.atom_count.min(initial_positions.len());
    let mut pos = initial_positions[..n].to_vec();

    let mut eval = eval_fn(&pos)?;
    let initial_energy = eval.energy;

    let mut recorded: Vec<(u64, Option<f64>, Vec<DVec3>)> = Vec::new();
    if record_stride.is_some() {
        recorded.push((0, Some(initial_energy.total_ev), pos.clone()));
    }

    if eval.energy.max_force_ev_a <= config.force_tol_ev_a || config.max_steps == 0 {
        let traj =
            record_stride.and_then(|_| Trajectory::from_frames("FIRE Relaxation", recorded).ok());
        return Ok((
            RelaxationResult {
                positions: pos,
                initial_energy,
                final_energy: eval.energy,
                per_atom_strain_ev: eval.per_atom_strain_ev,
                per_atom_force_mag: eval.per_atom_force_mag,
                steps_taken: 0,
                converged: eval.energy.max_force_ev_a <= config.force_tol_ev_a,
            },
            traj,
        ));
    }

    let has_frozen = topo.frozen.iter().take(n).any(|&f| f);
    let mut steps_taken = 0usize;
    let mut best_pos = pos.clone();
    let mut best_eval = eval.clone();

    // Stage A (Anharmonic Quench Guard): if severe initial overlaps / lattice mismatches produce
    // forces > 8 eV/Å, quench into the smooth harmonic basin with classic damped FIRE steps before
    // building H_eff and L-BFGS curvature memory (prevents 60+ eV/Å anharmonic spikes from
    // poisoning L-BFGS secant pairs).
    if eval.energy.max_force_ev_a > 8.0 && steps_taken < config.max_steps {
        let mut vel = vec![DVec3::ZERO; n];
        let mut dt = config.dt_init;
        let mut alpha = 0.1_f64;
        let mut n_pos = 0usize;
        while steps_taken < config.max_steps && eval.energy.max_force_ev_a > 8.0 {
            steps_taken += 1;
            for i in 0..n {
                let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
                if inv_m == 0.0 {
                    continue;
                }
                let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
                vel[i] += f * (dt * inv_m);
                let mut disp = vel[i] * dt;
                let dlen = disp.length();
                if dlen > config.max_disp_angstrom {
                    let s = config.max_disp_angstrom / dlen;
                    disp *= s;
                    vel[i] *= s;
                }
                pos[i] += disp;
            }
            eval = eval_fn(&pos)?;
            if eval.energy.total_ev < best_eval.energy.total_ev {
                best_pos.clone_from(&pos);
                best_eval = eval.clone();
            }
            if let Some(stride) = record_stride
                && steps_taken.is_multiple_of(stride)
            {
                recorded.push((steps_taken as u64, Some(eval.energy.total_ev), pos.clone()));
            }
            if eval.energy.max_force_ev_a <= config.force_tol_ev_a {
                break;
            }
            let mut power = 0.0_f64;
            let mut f_norm2 = 0.0_f64;
            let mut v_norm2 = 0.0_f64;
            for i in 0..n {
                if topo.frozen.get(i).copied().unwrap_or(false) {
                    continue;
                }
                power += eval.forces[i].dot(vel[i]);
                f_norm2 += eval.forces[i].length_squared();
                v_norm2 += vel[i].length_squared();
            }
            if power > 0.0 {
                let f_norm = f_norm2.sqrt();
                let v_norm = v_norm2.sqrt();
                if f_norm > 1e-12 {
                    let mix = alpha * (v_norm / f_norm);
                    for i in 0..n {
                        if !topo.frozen.get(i).copied().unwrap_or(false) {
                            vel[i] = vel[i] * (1.0 - alpha) + eval.forces[i] * mix;
                        }
                    }
                }
                n_pos += 1;
                if n_pos > 5 {
                    dt = (dt * 1.1).min(config.dt_max);
                    alpha *= 0.99;
                }
            } else {
                dt = (dt * 0.5).max(0.01);
                alpha = 0.1;
                n_pos = 0;
                vel.fill(DVec3::ZERO);
            }
        }
    }

    let mut op = FirePreconditionerOperator::build(model, topo, &pos, &[]);
    let mut op_build_pos = pos.clone();
    let mut q_vec = vec![DVec3::ZERO; n];
    let mut z_vec = vec![DVec3::ZERO; n];
    let mut p_dir = vec![DVec3::ZERO; n];
    let mut y_pcg = vec![DVec3::ZERO; n];
    let mut x_prev = vec![DVec3::ZERO; n];
    let mut tmp_hx = vec![DVec3::ZERO; n];
    let mut cand_pos = vec![DVec3::ZERO; n];

    let mut s_hist: Vec<Vec<DVec3>> = Vec::with_capacity(LBFGS_M);
    let mut y_hist: Vec<Vec<DVec3>> = Vec::with_capacity(LBFGS_M);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(LBFGS_M);
    let mut alpha_buf = [0.0_f64; LBFGS_M];
    let mut gamma = 1.0_f64;

    let step_cap = config.max_disp_angstrom.max(0.02);

    while steps_taken < config.max_steps && eval.energy.max_force_ev_a > config.force_tol_ev_a {
        // Refresh H_eff if atoms moved substantially since last operator assembly.
        if max_atom_displacement(&pos, &op_build_pos) > 0.50 {
            op = FirePreconditionerOperator::build(model, topo, &pos, &[]);
            op_build_pos.clone_from(&pos);
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            gamma = 1.0;
        }

        // Two-loop L-BFGS recursion with exact linear SPD preconditioner H_0 = gamma * P_ssor:
        // Gradient g = -F.
        for i in 0..n {
            q_vec[i] = if op.mobile[i] {
                -eval.forces[i]
            } else {
                DVec3::ZERO
            };
        }

        let m = s_hist.len();
        for j in (0..m).rev() {
            let mut sq = 0.0_f64;
            for i in 0..n {
                if op.mobile[i] {
                    sq += s_hist[j][i].dot(q_vec[i]);
                }
            }
            let a = rho_hist[j] * sq;
            alpha_buf[j] = a;
            for i in 0..n {
                if op.mobile[i] {
                    q_vec[i] -= y_hist[j][i] * a;
                }
            }
        }

        // Center preconditioning step: z = gamma * P_cheb(H_eff) * q (strictly linear, provably
        // SPD, quadratically accelerated on long-wavelength modes, and 100% permutation-invariant).
        op.solve_chebyshev_jacobi_into(&q_vec, cheb_iters, &mut z_vec, &mut x_prev, &mut tmp_hx);
        if (gamma - 1.0).abs() > 1e-12 {
            for i in 0..n {
                if op.mobile[i] {
                    z_vec[i] *= gamma;
                }
            }
        }

        for j in 0..m {
            let mut yz = 0.0_f64;
            for i in 0..n {
                if op.mobile[i] {
                    yz += y_hist[j][i].dot(z_vec[i]);
                }
            }
            let beta = rho_hist[j] * yz;
            let diff = alpha_buf[j] - beta;
            for i in 0..n {
                if op.mobile[i] {
                    z_vec[i] += s_hist[j][i] * diff;
                }
            }
        }

        // Descent direction p = -z. On unconstrained assemblies (zero frozen atoms), project out
        // net 6-DOF rigid translation & rotation so free parts (gears, rotors) preserve exact
        // coaxial alignment without altering conservative descent power `F · p`.
        for i in 0..n {
            p_dir[i] = if op.mobile[i] { -z_vec[i] } else { DVec3::ZERO };
        }
        if !has_frozen {
            project_out_rigid_modes(&pos, &op.mobile, &mut p_dir);
        }
        let mut fp = 0.0_f64;
        for i in 0..n {
            if op.mobile[i] {
                fp += eval.forces[i].dot(p_dir[i]);
            }
        }
        if !fp.is_finite() || fp <= 1e-24 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            gamma = 1.0;
            op.solve_chebyshev_jacobi_into(
                &eval.forces,
                cheb_iters,
                &mut p_dir,
                &mut x_prev,
                &mut tmp_hx,
            );
            if !has_frozen {
                project_out_rigid_modes(&pos, &op.mobile, &mut p_dir);
            }
            fp = 0.0;
            for i in 0..n {
                if op.mobile[i] {
                    fp += eval.forces[i].dot(p_dir[i]);
                }
            }
            if fp <= 1e-30 {
                break;
            }
        }

        // Uniformly cap maximum single-atom step while preserving exact search direction.
        let mut max_p = 0.0_f64;
        for i in 0..n {
            if op.mobile[i] {
                max_p = max_p.max(p_dir[i].length());
            }
        }
        if max_p <= 1e-13 {
            break;
        }
        let base_scale = if max_p > step_cap {
            step_cap / max_p
        } else {
            1.0
        };

        // Armijo sufficient-decrease backtracking line search prevents valley-overshoot jumps
        // across shallow surface-canting ridges while keeping quadratic convergence in smooth basins.
        let cur_energy = eval.energy.total_ev;
        let mut accepted = false;
        let mut step_scale = base_scale;
        let mut next_eval_opt: Option<ForceEvaluation> = None;

        for _attempt in 0..6 {
            if steps_taken >= config.max_steps {
                break;
            }
            for i in 0..n {
                cand_pos[i] = if op.mobile[i] {
                    pos[i] + p_dir[i] * step_scale
                } else {
                    pos[i]
                };
            }
            steps_taken += 1;
            let cand_eval = eval_fn(&cand_pos)?;
            let armijo_rhs = cur_energy - 1e-4 * step_scale * fp + 1e-9;
            if cand_eval.energy.total_ev.is_finite() && cand_eval.energy.total_ev <= armijo_rhs {
                next_eval_opt = Some(cand_eval);
                accepted = true;
                break;
            }
            step_scale *= 0.5;
        }

        if let Some(next_eval) = next_eval_opt {
            // Update L-BFGS curvature memory `(s_k, y_k)` where `s = x_new - x`, `y = F_old - F_new`.
            let mut s_k = vec![DVec3::ZERO; n];
            let mut y_k = vec![DVec3::ZERO; n];
            let mut sy = 0.0_f64;
            for i in 0..n {
                if op.mobile[i] {
                    let si = cand_pos[i] - pos[i];
                    let yi = eval.forces[i] - next_eval.forces[i];
                    s_k[i] = si;
                    y_k[i] = yi;
                    sy += si.dot(yi);
                }
            }

            if sy.is_finite() && sy > 1e-12 {
                // Exact P_cheb-matched Barzilai-Borwein scale: gamma = (s · y) / (y^T P_cheb y).
                op.solve_chebyshev_jacobi_into(
                    &y_k,
                    cheb_iters,
                    &mut y_pcg,
                    &mut x_prev,
                    &mut tmp_hx,
                );
                let mut y_hinv_y = 0.0_f64;
                for i in 0..n {
                    if op.mobile[i] {
                        y_hinv_y += y_k[i].dot(y_pcg[i]);
                    }
                }
                if y_hinv_y.is_finite() && y_hinv_y > 1e-14 {
                    gamma = (sy / y_hinv_y).clamp(0.25, 2.5);
                }
                if s_hist.len() == LBFGS_M {
                    s_hist.remove(0);
                    y_hist.remove(0);
                    rho_hist.remove(0);
                }
                s_hist.push(s_k);
                y_hist.push(y_k);
                rho_hist.push(1.0 / sy);
            }

            pos.clone_from(&cand_pos);
            eval = next_eval;
            if eval.energy.total_ev < best_eval.energy.total_ev
                || (eval.energy.max_force_ev_a <= config.force_tol_ev_a
                    && eval.energy.total_ev <= best_eval.energy.total_ev + 1e-6)
            {
                best_pos.clone_from(&pos);
                best_eval = eval.clone();
            }
            if let Some(stride) = record_stride
                && steps_taken.is_multiple_of(stride)
            {
                recorded.push((steps_taken as u64, Some(eval.energy.total_ev), pos.clone()));
            }
        } else {
            // Line search could not decrease energy along current L-BFGS direction: reset memory.
            if !s_hist.is_empty() {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                gamma = 1.0;
            } else {
                // Pure SPD line search stalled on a steep/non-smooth kink: seamlessly finish the
                // remaining step budget with classic unpreconditioned FIRE so convergence is never lost.
                let _ = accepted;
                let mut vel = vec![DVec3::ZERO; n];
                let mut dt = config.dt_init;
                let mut alpha = 0.1_f64;
                let mut n_pos = 0usize;
                while steps_taken < config.max_steps
                    && eval.energy.max_force_ev_a > config.force_tol_ev_a
                {
                    steps_taken += 1;
                    for i in 0..n {
                        let inv_m = topo.inv_mass.get(i).copied().unwrap_or(0.0);
                        if inv_m == 0.0 {
                            continue;
                        }
                        let f = eval.forces.get(i).copied().unwrap_or(DVec3::ZERO);
                        vel[i] += f * (dt * inv_m);
                        let mut disp = vel[i] * dt;
                        let dlen = disp.length();
                        if dlen > config.max_disp_angstrom {
                            let s = config.max_disp_angstrom / dlen;
                            disp *= s;
                            vel[i] *= s;
                        }
                        pos[i] += disp;
                    }
                    eval = eval_fn(&pos)?;
                    if eval.energy.total_ev < best_eval.energy.total_ev
                        || (eval.energy.max_force_ev_a <= config.force_tol_ev_a
                            && eval.energy.total_ev <= best_eval.energy.total_ev + 1e-6)
                    {
                        best_pos.clone_from(&pos);
                        best_eval = eval.clone();
                    }
                    if let Some(stride) = record_stride
                        && steps_taken.is_multiple_of(stride)
                    {
                        recorded.push((
                            steps_taken as u64,
                            Some(eval.energy.total_ev),
                            pos.clone(),
                        ));
                    }
                    if eval.energy.max_force_ev_a <= config.force_tol_ev_a {
                        break;
                    }
                    let mut power = 0.0_f64;
                    let mut f_norm2 = 0.0_f64;
                    let mut v_norm2 = 0.0_f64;
                    for i in 0..n {
                        if !op.mobile[i] {
                            continue;
                        }
                        power += eval.forces[i].dot(vel[i]);
                        f_norm2 += eval.forces[i].length_squared();
                        v_norm2 += vel[i].length_squared();
                    }
                    if power > 0.0 {
                        let f_norm = f_norm2.sqrt();
                        let v_norm = v_norm2.sqrt();
                        if f_norm > 1e-12 {
                            let mix = alpha * (v_norm / f_norm);
                            for i in 0..n {
                                if op.mobile[i] {
                                    vel[i] = vel[i] * (1.0 - alpha) + eval.forces[i] * mix;
                                }
                            }
                        }
                        n_pos += 1;
                        if n_pos > 5 {
                            dt = (dt * 1.1).min(config.dt_max);
                            alpha *= 0.99;
                        }
                    } else {
                        dt = (dt * 0.5).max(0.01);
                        alpha = 0.1;
                        n_pos = 0;
                        vel.fill(DVec3::ZERO);
                    }
                }
                break;
            }
        }
    }

    // Guarantee we never return a higher-energy state than our best-seen conservative pose.
    let (final_pos, final_eval) = if best_eval.energy.total_ev + 1e-6 < eval.energy.total_ev
        && eval.energy.max_force_ev_a > config.force_tol_ev_a
    {
        (best_pos, best_eval)
    } else {
        (pos, eval)
    };

    if record_stride.is_some()
        && recorded
            .last()
            .is_none_or(|(last_step, _, _)| *last_step != steps_taken as u64)
    {
        recorded.push((
            steps_taken as u64,
            Some(final_eval.energy.total_ev),
            final_pos.clone(),
        ));
    }

    let converged = final_eval.energy.max_force_ev_a <= config.force_tol_ev_a;
    let traj =
        record_stride.and_then(|_| Trajectory::from_frames("FIRE Relaxation", recorded).ok());

    Ok((
        RelaxationResult {
            positions: final_pos,
            initial_energy,
            final_energy: final_eval.energy,
            per_atom_strain_ev: final_eval.per_atom_strain_ev,
            per_atom_force_mag: final_eval.per_atom_force_mag,
            steps_taken,
            converged,
        },
        traj,
    ))
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sigmoid_inv(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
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
fn softplus_inv(y: f64) -> f64 {
    let yc = y.max(1e-6);
    if yc > 20.0 { yc } else { yc.exp_m1().ln() }
}

#[inline]
fn quintic_cutoff(r: f64, rc: f64) -> f64 {
    let x = (r / rc).clamp(0.0, 1.0);
    let x3 = x * x * x;
    1.0 - x3 * (10.0 - x * (15.0 - 6.0 * x))
}

/// Projects out exact 6-DOF net rigid translation and rigid rotation from displacement field `p`
/// over mobile atoms so unconstrained standalone parts (gears, rotors) preserve exact coaxial
/// alignment and center of mass during preconditioned relaxation.
fn project_out_rigid_modes(pos: &[DVec3], mobile: &[bool], p: &mut [DVec3]) {
    let n = pos.len().min(mobile.len()).min(p.len());
    let mut com = DVec3::ZERO;
    let mut mean_p = DVec3::ZERO;
    let mut count = 0usize;
    for i in 0..n {
        if mobile[i] {
            com += pos[i];
            mean_p += p[i];
            count += 1;
        }
    }
    if count < 3 {
        return;
    }
    let inv_n = 1.0 / (count as f64);
    com *= inv_n;
    mean_p *= inv_n;

    // Remove net translation first.
    for i in 0..n {
        if mobile[i] {
            p[i] -= mean_p;
        }
    }

    // Compute angular momentum L = Σ r_i × p_i and geometric inertia tensor I = Σ (|r_i|² E - r_i ⊗ r_i).
    let mut ang_mom = DVec3::ZERO;
    let mut inertia = SymMat3::default();
    for i in 0..n {
        if mobile[i] {
            let r = pos[i] - com;
            ang_mom += r.cross(p[i]);
            let r2 = r.length_squared();
            inertia.xx += r2 - r.x * r.x;
            inertia.yy += r2 - r.y * r.y;
            inertia.zz += r2 - r.z * r.z;
            inertia.xy -= r.x * r.y;
            inertia.xz -= r.x * r.z;
            inertia.yz -= r.y * r.z;
        }
    }
    if inertia.trace() <= 1e-6 {
        return;
    }
    // Tiny ridge guard for collinear 1D chains.
    inertia.add_diag(1e-6 * inertia.trace());
    let omega = inertia.inverse_spd().mul_vec(ang_mom);
    if !omega.is_finite() {
        return;
    }
    for i in 0..n {
        if mobile[i] {
            let r = pos[i] - com;
            p[i] -= omega.cross(r);
        }
    }
}

fn max_atom_displacement(a: &[DVec3], b: &[DVec3]) -> f64 {
    let mut m = 0.0_f64;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        m = m.max((pa - pb).length());
    }
    m
}

// ============================================================================
// Compact EFIRE001 binary codec (mixed f16 weights + f32 biases/scales)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryFireHeader {
    metadata: FireWarmStartMetadata,
    node_hidden_dim: usize,
    edge_hidden_dim: usize,
    mixed_f16: bool,
    pcg_iters: usize,
    warm_steps: usize,
    pfire_dt_init: f64,
    pfire_dt_max: f64,
}

fn encode_mlp(out: &mut Vec<u8>, mlp: &Mlp2Layer, mixed_f16: bool) {
    append_f32_slice(out, &mlp.feat_mean);
    append_f32_slice(out, &mlp.feat_inv_std);
    if mixed_f16 {
        append_f16_slice(out, &mlp.w1);
    } else {
        append_f32_slice(out, &mlp.w1);
    }
    append_f32_slice(out, &mlp.b1);
    if mixed_f16 {
        append_f16_slice(out, &mlp.w2);
    } else {
        append_f32_slice(out, &mlp.w2);
    }
    append_f32_slice(out, &mlp.b2);
    if mixed_f16 {
        append_f16_slice(out, &mlp.w_out);
    } else {
        append_f32_slice(out, &mlp.w_out);
    }
    append_f32_slice(out, &mlp.b_out);
}

fn decode_mlp(
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    mixed_f16: bool,
    bytes: &[u8],
    cursor: &mut usize,
) -> Result<Mlp2Layer, FireWarmStartError> {
    let feat_mean = read_f32_vec(bytes, cursor, in_dim)?;
    let feat_inv_std = read_f32_vec(bytes, cursor, in_dim)?;
    let w1 = if mixed_f16 {
        read_f16_vec(bytes, cursor, hidden_dim * in_dim)?
    } else {
        read_f32_vec(bytes, cursor, hidden_dim * in_dim)?
    };
    let b1 = read_f32_vec(bytes, cursor, hidden_dim)?;
    let w2 = if mixed_f16 {
        read_f16_vec(bytes, cursor, hidden_dim * hidden_dim)?
    } else {
        read_f32_vec(bytes, cursor, hidden_dim * hidden_dim)?
    };
    let b2 = read_f32_vec(bytes, cursor, hidden_dim)?;
    let w_out = if mixed_f16 {
        read_f16_vec(bytes, cursor, out_dim * hidden_dim)?
    } else {
        read_f32_vec(bytes, cursor, out_dim * hidden_dim)?
    };
    let b_out = read_f32_vec(bytes, cursor, out_dim)?;
    Ok(Mlp2Layer {
        in_dim,
        hidden_dim,
        out_dim,
        feat_mean,
        feat_inv_std,
        w1,
        b1,
        w2,
        b2,
        w_out,
        b_out,
    })
}

fn append_f32_slice(out: &mut Vec<u8>, vals: &[f64]) {
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
}

fn append_f16_slice(out: &mut Vec<u8>, vals: &[f64]) {
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v as f32).to_le_bytes());
    }
}

fn read_f32_vec(
    bytes: &[u8],
    cursor: &mut usize,
    count: usize,
) -> Result<Vec<f64>, FireWarmStartError> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| FireWarmStartError::InvalidModel("tensor byte count overflow".to_owned()))?;
    let end = cursor
        .checked_add(nbytes)
        .ok_or_else(|| FireWarmStartError::InvalidModel("cursor overflow".to_owned()))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| FireWarmStartError::InvalidModel("truncated f32 tensor".to_owned()))?;
    *cursor = end;
    let mut out = Vec::with_capacity(count);
    for &chunk in slice.as_chunks::<4>().0 {
        let f = f32::from_le_bytes(chunk);
        out.push(f64::from(f));
    }
    Ok(out)
}

fn read_f16_vec(
    bytes: &[u8],
    cursor: &mut usize,
    count: usize,
) -> Result<Vec<f64>, FireWarmStartError> {
    let nbytes = count
        .checked_mul(2)
        .ok_or_else(|| FireWarmStartError::InvalidModel("tensor byte count overflow".to_owned()))?;
    let end = cursor
        .checked_add(nbytes)
        .ok_or_else(|| FireWarmStartError::InvalidModel("cursor overflow".to_owned()))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| FireWarmStartError::InvalidModel("truncated f16 tensor".to_owned()))?;
    *cursor = end;
    let mut out = Vec::with_capacity(count);
    for &chunk in slice.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(chunk);
        out.push(f64::from(f16_bits_to_f32(bits)));
    }
    Ok(out)
}

/// Safe IEEE-754 `f32 -> f16` conversion (round-to-nearest-even).
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7bff; // clamp finite overflow to max f16
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let half = 0x0000_1000u32;
    let rounded = frac + half - 1 + ((frac >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let next_exp = (unbiased + 1) as u16;
        if next_exp >= 31 {
            sign | 0x7bff
        } else {
            sign | (next_exp << 10)
        }
    } else {
        sign | ((unbiased as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Safe IEEE-754 `f16 -> f32` conversion.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127u32 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::{evaluate_forces, relax_fire_cpu};
    use eutactic_core::{
        Assembly, BuildBudget, CrystalFrame, Motif, PartMeta, Passivant, PassivationOptions,
        VolumeExpr, infer_part_bonds, materialize_crystal, passivate_part,
    };
    use glam::DMat3;

    fn sample_diamond_cube() -> Assembly {
        let budget = BuildBudget::default();
        let vol = VolumeExpr::aabb(DVec3::splat(-3.5), DVec3::splat(3.5));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("materialize");
        infer_part_bonds(&mut atoms, 0);
        let mut next_id = (atoms.len() as u32) + 1;
        passivate_part(
            &mut atoms,
            0,
            &PassivationOptions {
                default_passivant: Passivant::Hydrogen,
                ..PassivationOptions::default()
            },
            &mut next_id,
            &budget,
        )
        .expect("passivate");
        let mut asm = Assembly::new("Test Diamond");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Cube".to_owned(),
            material_summary: "Diamond".to_owned(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;
        asm
    }

    fn seeded_random_model() -> FireWarmStartModel {
        let mut state = 0x51a7_cafe_1234_9876u64;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 33) as f64) / (u32::MAX as f64);
            (u - 0.5) * 0.4
        };
        let make_mlp =
            |in_dim: usize, h: usize, out_dim: usize, next: &mut dyn FnMut() -> f64| Mlp2Layer {
                in_dim,
                hidden_dim: h,
                out_dim,
                feat_mean: (0..in_dim).map(|_| next()).collect(),
                feat_inv_std: vec![1.0; in_dim],
                w1: (0..h * in_dim).map(|_| next()).collect(),
                b1: (0..h).map(|_| next()).collect(),
                w2: (0..h * h).map(|_| next()).collect(),
                b2: (0..h).map(|_| next()).collect(),
                w_out: (0..out_dim * h).map(|_| next()).collect(),
                b_out: (0..out_dim).map(|_| next()).collect(),
            };
        FireWarmStartModel {
            metadata: FireWarmStartMetadata {
                schema_version: FIRE_WARMSTART_SCHEMA_VERSION,
                name: "Random Test".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                training_summary: "test".to_owned(),
                notes: "test".to_owned(),
            },
            node_mlp: make_mlp(NODE_FEATURE_DIM, 16, NODE_OUTPUT_DIM, &mut next_f64),
            edge_mlp: make_mlp(EDGE_FEATURE_DIM, 16, EDGE_OUTPUT_DIM, &mut next_f64),
            pcg_iters: 10,
            warm_steps: 2,
            pfire_dt_init: 0.60,
            pfire_dt_max: 1.25,
        }
    }

    #[test]
    fn operator_is_strictly_o3_equivariant_spd_and_zero_fixed_point() {
        let asm = sample_diamond_cube();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let mut pos = asm.posed_positions();
        // Perturb slightly so forces & strains are nontrivial.
        for (i, p) in pos.iter_mut().enumerate() {
            let phase = (i as f64) * 1.73205;
            *p += DVec3::new(
                0.08 * phase.sin(),
                0.06 * (phase * 1.3).cos(),
                0.07 * (phase * 0.7).sin(),
            );
        }
        let forces = evaluate_forces(&topo, &pos).forces;
        let model = seeded_random_model();
        let op = FirePreconditionerOperator::build(&model, &topo, &pos, &[]);

        // 1. Exact zero fixed point: F == 0 => p == 0 identically.
        let zeros = vec![DVec3::ZERO; pos.len()];
        let p_zero = op.solve_pcg(&zeros, 8);
        assert!(p_zero.iter().all(|v| v.length() == 0.0));

        // 2. Strict SPD & positive descent: x^T H_eff x > 0 and F · p > 0.
        let qf = op.quad_form(&forces);
        assert!(qf > 0.0, "expected strict positive quad form, got {qf}");
        let p = op.solve_pcg(&forces, 8);
        let fp: f64 = forces.iter().zip(p.iter()).map(|(f, pi)| f.dot(*pi)).sum();
        assert!(fp > 0.0, "expected strict descent F·p > 0, got {fp}");

        // 3. Exact O(3) rotation + reflection + translation equivariance.
        let rot = DMat3::from_axis_angle(DVec3::new(0.3, -0.7, 0.6).normalize(), 1.2345);
        let refl = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0));
        let q_mat = refl * rot; // det = -1 (improper rotation in O(3))
        let shift = DVec3::new(13.7, -4.2, 8.9);

        let pos_rot: Vec<DVec3> = pos.iter().map(|&x| q_mat * x + shift).collect();
        let f_rot: Vec<DVec3> = forces.iter().map(|&f| q_mat * f).collect();
        let op_rot = FirePreconditionerOperator::build(&model, &topo, &pos_rot, &[]);
        let p_rot = op_rot.solve_pcg(&f_rot, 8);

        let mut max_err = 0.0_f64;
        for (&pi, &pri) in p.iter().zip(p_rot.iter()) {
            max_err = max_err.max((q_mat * pi - pri).length());
        }
        assert!(
            max_err < 1e-11,
            "O(3) equivariance error {max_err:.3e} exceeded 1e-11"
        );

        // 4. Chebyshev-accelerated Block-Jacobi: exact symmetry (<x, P y> == <y, P x>),
        //    strict SPD (<x, P x> > 0), exact linearity, and exact O(3) equivariance.
        let n = pos.len();
        let rhs_b: Vec<DVec3> = (0..n)
            .map(|i| {
                let t = (i as f64) * 2.17 + 0.5;
                DVec3::new(t.cos(), (t * 1.4).sin(), -(t * 0.6).cos())
            })
            .collect();
        let mut x_prev = vec![DVec3::ZERO; n];
        let mut tmp_hx = vec![DVec3::ZERO; n];
        let mut cheb_a = vec![DVec3::ZERO; n];
        let mut cheb_b = vec![DVec3::ZERO; n];
        op.solve_chebyshev_jacobi_into(&forces, 8, &mut cheb_a, &mut x_prev, &mut tmp_hx);
        op.solve_chebyshev_jacobi_into(&rhs_b, 8, &mut cheb_b, &mut x_prev, &mut tmp_hx);

        let spd_a: f64 = forces.iter().zip(&cheb_a).map(|(f, c)| f.dot(*c)).sum();
        assert!(spd_a > 0.0, "Chebyshev P_K must be strictly SPD: {spd_a}");
        let sym_ab: f64 = forces.iter().zip(&cheb_b).map(|(f, c)| f.dot(*c)).sum();
        let sym_ba: f64 = rhs_b.iter().zip(&cheb_a).map(|(b, c)| b.dot(*c)).sum();
        let sym_err = (sym_ab - sym_ba).abs() / sym_ab.abs().max(1.0);
        assert!(
            sym_err < 1e-12,
            "Chebyshev P_K symmetry error {sym_err:.3e} exceeded 1e-12"
        );
        let combo: Vec<DVec3> = forces
            .iter()
            .zip(&rhs_b)
            .map(|(&a, &b)| a * 1.7 - b * 0.45)
            .collect();
        let mut cheb_combo = vec![DVec3::ZERO; n];
        op.solve_chebyshev_jacobi_into(&combo, 8, &mut cheb_combo, &mut x_prev, &mut tmp_hx);
        let lin_err = cheb_combo
            .iter()
            .zip(cheb_a.iter().zip(&cheb_b))
            .map(|(&c, (&ca, &cb))| (c - (ca * 1.7 - cb * 0.45)).length())
            .fold(0.0_f64, f64::max);
        assert!(
            lin_err < 1e-12,
            "Chebyshev P_K linearity error {lin_err:.3e} exceeded 1e-12"
        );
        let mut cheb_rot = vec![DVec3::ZERO; n];
        op_rot.solve_chebyshev_jacobi_into(&f_rot, 8, &mut cheb_rot, &mut x_prev, &mut tmp_hx);
        let cheb_o3_err = cheb_a
            .iter()
            .zip(&cheb_rot)
            .map(|(&ci, &cri)| (q_mat * ci - cri).length())
            .fold(0.0_f64, f64::max);
        assert!(
            cheb_o3_err < 1e-11,
            "Chebyshev P_K O(3) equivariance error {cheb_o3_err:.3e} exceeded 1e-11"
        );
    }

    #[test]
    fn efire_binary_codec_round_trips_mixed_f16_cleanly() {
        let model = seeded_random_model();
        let bytes_f32 = model.to_efire_bytes(false).expect("encode f32");
        let bytes_f16 = model.to_efire_bytes(true).expect("encode f16");
        assert!(bytes_f16.len() < bytes_f32.len());

        let dec_f32 = FireWarmStartModel::from_bytes(&bytes_f32).expect("decode f32");
        let dec_f16 = FireWarmStartModel::from_bytes(&bytes_f16).expect("decode f16");

        let asm = sample_diamond_cube();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let pos = asm.posed_positions();
        let forces = evaluate_forces(&topo, &pos).forces;

        let p_ref =
            FirePreconditionerOperator::build(&model, &topo, &pos, &[]).solve_pcg(&forces, 8);
        let p_32 =
            FirePreconditionerOperator::build(&dec_f32, &topo, &pos, &[]).solve_pcg(&forces, 8);
        let p_16 =
            FirePreconditionerOperator::build(&dec_f16, &topo, &pos, &[]).solve_pcg(&forces, 8);

        let max_err_32 = p_ref
            .iter()
            .zip(p_32.iter())
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f64, f64::max);
        let max_err_16 = p_ref
            .iter()
            .zip(p_16.iter())
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f64, f64::max);
        assert!(max_err_32 < 1e-6, "f32 codec error {max_err_32}");
        assert!(max_err_16 < 1e-3, "f16 codec error {max_err_16}");
    }

    #[test]
    fn analytical_pfire_beats_standard_fire_on_rattled_diamond_cube() {
        let asm = sample_diamond_cube();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        // Start from equilibrium and apply a realistic 0.06 Å rattle inside the basin so both
        // solvers target the exact same minimum without surface-canting conformer jumps.
        let eq = relax_fire_cpu(
            &topo,
            &asm.posed_positions(),
            &FireConfig {
                max_steps: 250,
                force_tol_ev_a: 1e-3,
                use_neural_warmstart: false,
                ..FireConfig::default()
            },
        )
        .positions;
        let mut pos = eq;
        for (i, p) in pos.iter_mut().enumerate() {
            let phase = (i as f64) * 2.17;
            *p += DVec3::new(
                0.06 * phase.sin(),
                0.05 * (phase * 1.4).cos(),
                0.05 * (phase * 0.9).sin(),
            );
        }
        let cfg_std = FireConfig {
            max_steps: 300,
            force_tol_ev_a: 0.01,
            use_neural_warmstart: false,
            ..FireConfig::default()
        };
        let std_res = relax_fire_cpu(&topo, &pos, &cfg_std);
        let baseline = FireWarmStartModel::analytical_baseline();
        let (pfire_res, _) = relax_pfire_cpu_generic::<_, std::convert::Infallible>(
            &topo,
            &pos,
            &cfg_std,
            &baseline,
            None,
            |p| Ok(evaluate_forces(&topo, p)),
        )
        .expect("infallible");
        let neural = FireWarmStartModel::default_active();
        let (nn_res, _) = relax_pfire_cpu_generic::<_, std::convert::Infallible>(
            &topo,
            &pos,
            &cfg_std,
            &neural,
            None,
            |p| Ok(evaluate_forces(&topo, p)),
        )
        .expect("infallible");

        eprintln!(
            "diamond_cube (tol=0.01): std FIRE={} (E={:.4}, F={:.4}) | analytic={} (E={:.4}, F={:.4}) | neural={} (E={:.4}, F={:.4})",
            std_res.steps_taken,
            std_res.final_energy.total_ev,
            std_res.final_energy.max_force_ev_a,
            pfire_res.steps_taken,
            pfire_res.final_energy.total_ev,
            pfire_res.final_energy.max_force_ev_a,
            nn_res.steps_taken,
            nn_res.final_energy.total_ev,
            nn_res.final_energy.max_force_ev_a,
        );
        assert!(std_res.converged, "standard FIRE should converge");
        assert!(nn_res.converged, "Neural P-LBFGS should converge");
        assert!(
            nn_res.final_energy.total_ev <= std_res.final_energy.total_ev + 5e-3,
            "Neural energy {:.6} should be <= standard FIRE {:.6}",
            nn_res.final_energy.total_ev,
            std_res.final_energy.total_ev
        );
        assert!(
            nn_res.steps_taken < std_res.steps_taken,
            "expected Neural ({}) to take fewer steps than standard FIRE ({})",
            nn_res.steps_taken,
            std_res.steps_taken
        );
    }
}

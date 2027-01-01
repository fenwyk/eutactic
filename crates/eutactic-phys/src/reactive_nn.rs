//! Offline conservative reactive mechanosynthesis specialist (`ZBL + 1-hop Cartesian ACE-MLP`).
//!
//! Pure safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, zero Python/PyTorch/CUDA/LAMMPS
//! runtime dependencies) topology-free reactive force field scoped to `{C, H, Ge}` diamondoid
//! mechanosynthesis (`H-Abstraction`, `DCB6Ge` `C₂` dimer deposition, `GeH₃` `H-Donation`, and
//! M5b reactive sub-box coupling).
//!
//! # Potential Decomposition
//!
//! $$E_{\text{total}}(\mathbf{R}, \mathbf{Z}) = E_{\text{ZBL}}(\mathbf{R}, \mathbf{Z})
//!   + \sum_i e_{0, s_i}
//!   + E_{\text{pair}}(\mathbf{R}, \mathbf{Z})
//!   + \sum_i E_{\text{ACE}, s_i}(\mathbf{R}, \mathbf{Z})$$
//!
//! - **Analytical ZBL repulsive wall** (`r < r_zbl`): universal Ziegler–Biersack–Littmark screened
//!   Coulomb repulsion multiplied by a `$C^2$` quintic cutoff envelope, guaranteeing physical
//!   short-range repulsion everywhere in configuration space.
//! - **Two-body radial pair baseline** (`r < r_cut_pair`): smooth Gaussian-RBF radial spline per
//!   unordered species pair plus per-species atomic energy offsets `e0`.
//! - **Stage 1 local chemical-state encoder** (`r < r_cut_env`, `L = 0, 1, 2` Cartesian ACE): maps
//!   each atom's 1st/2nd covalent shell (coordination, bond order, hybridization, radical status)
//!   into a bounded `$O(3)$`-invariant chemical state vector `m_i ∈ (-1, 1)^{C_msg}`.
//! - **Stage 2 1-hop state-coupled reactive ACE-MLP** (`r < r_cut`, `L = 0, 1, 2` + `v^T Q v`):
//!   combines factorized neighbor chemical-state embeddings with smooth radial channel projections
//!   and cross-radial contractions to capture bond breaking, radical selectivity, transition-state
//!   barriers, and `Ge–C`/`C–C`/`C–H`/`Ge–H` transfers with exact analytical forces
//!   `F_k = -∂E_total / ∂r_k`.

use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "bundled-reactive-mechanosynth")]
use std::sync::OnceLock;

use eutactic_core::{Element, OodStatus, SpatialHash};
use glam::DVec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mlip_client::{
    MlipError, MlipEvaluateRequest, MlipEvaluateResponse, MlipEvaluator, ReactiveOodSummary,
};

/// Current schema version for [`ReactiveAcePotential`].
pub const REACTIVE_NN_SCHEMA_VERSION: u32 = 1;

/// Magic header for compact `.ereact` v1 binary weight packs (`EREACT01`).
pub const EREACT_MAGIC: &[u8; 8] = b"EREACT01";

/// Bundled offline `{C, H, Ge}` reactive mechanosynthesis specialist v2 (`180.58 KB` mixed
/// `f16`/`f32`, `83,538` weights + embedded Spectral Mahalanobis OOD guard, distilled from
/// spin-unrestricted hybrid DFT `UKS wB97M-D3(BJ)/def2-SVP` + Δ-distilled
/// `orb-v3-conservative-inf-omat`, `MIT OR Apache-2.0`).
#[cfg(feature = "bundled-reactive-mechanosynth")]
pub const BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V2_EREACT: &[u8] =
    include_bytes!("../../../training/models/reactive_mechanosynth_chge_v2.ereact");

/// Compatibility alias for [`BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V2_EREACT`].
#[cfg(feature = "bundled-reactive-mechanosynth")]
pub const BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V1_EREACT: &[u8] =
    BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V2_EREACT;

/// Plain-language explanation shown in Workbench UI surfaces whenever the offline reactive
/// mechanosynthesis neural backend is selectable or active.
pub const REACTIVE_NN_UI_EXPLANATION: &str = "Runs a compact offline ZBL + 1-hop conservative \
ACE-MLP (C, H, Ge) trained against open-shell hybrid DFT (UKS wB97M-D3(BJ)) directly in pure \
Rust/WebAssembly for live DCB6Ge, GeH3, and H-abstraction strokes without Python, CUDA, or LAMMPS. \
Exact post-retraction bond-graph classification and Atomic DRC still gate every commit; switch to \
Local LAMMPS AIREBO or a Localhost MLIP Server at any time to disable the bundled reactive neural weights.";

/// Coulomb constant `e² / (4 π ε₀)` in `eV · Å`.
const ZBL_KE_EV_A: f64 = 14.399_645_478_425_67;
/// Bohr radius `a₀` in `Å`.
const ZBL_BOHR_A: f64 = 0.529_177_210_903;
/// Universal ZBL screening coefficients `(c_m, d_m)`.
const ZBL_COEFFS: [(f64, f64); 4] = [
    (0.1818, 3.2),
    (0.5099, 0.9423),
    (0.2802, 0.4029),
    (0.02817, 0.2016),
];

/// Provenance and model-card metadata embedded inside every `.ereact` weight pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactivePotentialMetadata {
    /// Format schema version (must equal [`REACTIVE_NN_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable potential identifier.
    pub name: String,
    /// SPDX license identifier for the trained weights (e.g. `"MIT OR Apache-2.0"`).
    pub license: String,
    /// Reference teacher description (e.g. `"orb-v3-conservative-inf-omat + PBE-D3(BJ)"`).
    pub teacher: String,
    /// Free-form domain / validation notes.
    pub notes: String,
}

/// Per-species Stage-1 local chemical-state encoder (`D_env -> H_env -> C_msg`, `tanh` activations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvEncoderMlp {
    /// Per-feature mean subtracted prior to scaling `[D_env]`.
    pub feat_mean: Vec<f64>,
    /// Per-feature inverse standard deviation `[D_env]`.
    pub feat_inv_std: Vec<f64>,
    /// First hidden layer weights, row-major `[H_env, D_env]`.
    pub w1: Vec<f64>,
    /// First hidden layer biases `[H_env]`.
    pub b1: Vec<f64>,
    /// State projection weights, row-major `[C_msg, H_env]`.
    pub w2: Vec<f64>,
    /// State projection biases `[C_msg]`.
    pub b2: Vec<f64>,
}

/// Per-species Stage-2 reactive energy MLP (`D2 -> H2 -> H2 -> 1`, `tanh` hidden layers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveEnergyMlp {
    /// Per-feature mean subtracted prior to scaling `[D2]`.
    pub feat_mean: Vec<f64>,
    /// Per-feature inverse standard deviation `[D2]`.
    pub feat_inv_std: Vec<f64>,
    /// First hidden layer weights, row-major `[H2, D2]`.
    pub w1: Vec<f64>,
    /// First hidden layer biases `[H2]`.
    pub b1: Vec<f64>,
    /// Second hidden layer weights, row-major `[H2, H2]`.
    pub w2: Vec<f64>,
    /// Second hidden layer biases `[H2]`.
    pub b2: Vec<f64>,
    /// Output projection weights `[H2]`.
    pub w_out: Vec<f64>,
    /// Output scalar bias.
    pub b_out: f64,
}

/// Optional header metadata describing the embedded Spectral Mahalanobis OOD guard in `EREACT01`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveOodHeader {
    /// Number of orthonormal principal components retained per species (`1..=D2`).
    pub rank: usize,
    /// Structure-mean median-normalized Mahalanobis ratio threshold for [`OodStatus::Borderline`].
    pub warn_mean_ratio: f64,
    /// Structure-mean median-normalized Mahalanobis ratio threshold for [`OodStatus::OutOfDomain`].
    pub ood_mean_ratio: f64,
    /// Worst-atom `p99.9`-normalized Mahalanobis ratio threshold for [`OodStatus::Borderline`].
    pub warn_atom_ratio: f64,
    /// Worst-atom `p99.9`-normalized Mahalanobis ratio threshold for [`OodStatus::OutOfDomain`].
    pub ood_atom_ratio: f64,
}

/// Per-species Spectral Mahalanobis parameters in standardized Stage-2 `x_norm` space (`[D2]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeciesOodStats {
    /// Training mean in standardized Stage-2 `x_norm` space (`[D2]`).
    pub mean: Vec<f64>,
    /// Regularized inverse eigenvalues `1 / (λ_k + ε)` (`[rank]`).
    pub inv_eigvals: Vec<f64>,
    /// Regularized inverse residual variance for the orthogonal complement `⊥ span(basis)`.
    pub inv_residual_var: f64,
    /// Training median (`p50`) RMS Mahalanobis distance for this species.
    pub median_dist: f64,
    /// Training `99.9`-percentile (`p99.9`) RMS Mahalanobis distance for this species.
    pub p999_dist: f64,
    /// Row-major orthonormal principal basis `[rank, D2]`.
    pub basis: Vec<f64>,
}

/// Strictly $O(3)$- and permutation-invariant dual-channel Spectral Mahalanobis OOD guard over
/// standardized Stage-2 ACE descriptors (`x_norm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveOodGuard {
    /// Rank and calibrated dual-channel ratio thresholds.
    pub header: ReactiveOodHeader,
    /// Per-species spectral statistics aligned with [`ReactiveAcePotential::species`].
    pub species: Vec<SpeciesOodStats>,
}

impl ReactiveOodGuard {
    /// Evaluates `(median_ratio, atom_ratio)` for a single atom's standardized Stage-2 vector.
    #[must_use]
    pub fn eval_atom(&self, species_idx: usize, x_norm: &[f64]) -> (f64, f64) {
        let Some(st) = self.species.get(species_idx) else {
            return (0.0, 0.0);
        };
        let d = x_norm.len();
        let rank = self.header.rank;
        if d == 0 || rank == 0 || st.mean.len() != d || st.basis.len() != rank * d {
            return (0.0, 0.0);
        }
        let mut norm2 = 0.0_f64;
        for (k, &xk) in x_norm.iter().enumerate() {
            let xc = xk - st.mean.get(k).copied().unwrap_or(0.0);
            norm2 += xc * xc;
        }
        let mut proj2 = 0.0_f64;
        let mut d2 = 0.0_f64;
        for r in 0..rank {
            let row = r * d;
            let mut dot = 0.0_f64;
            for (k, &xk) in x_norm.iter().enumerate() {
                let xc = xk - st.mean.get(k).copied().unwrap_or(0.0);
                dot += st.basis.get(row + k).copied().unwrap_or(0.0) * xc;
            }
            let p2 = dot * dot;
            proj2 += p2;
            d2 += p2 * st.inv_eigvals.get(r).copied().unwrap_or(0.0);
        }
        let res2 = (norm2 - proj2).max(0.0);
        d2 += res2 * st.inv_residual_var;
        let dist = (d2.max(0.0) / (d as f64)).sqrt();
        (
            dist / st.median_dist.max(1e-6),
            dist / st.p999_dist.max(1e-6),
        )
    }

    /// Combines structure-mean and worst-atom channels into an [`OodStatus`] and normalized score
    /// (`>= 1.0` indicates [`OodStatus::OutOfDomain`]).
    #[must_use]
    pub fn summarize(
        &self,
        sum_median_ratio: f64,
        atom_count: usize,
        max_atom_ratio: f64,
    ) -> (OodStatus, f64) {
        if atom_count == 0 {
            return (OodStatus::InDomain, 0.0);
        }
        let mean_ratio = sum_median_ratio / (atom_count as f64);
        let score_mean = mean_ratio / self.header.ood_mean_ratio.max(1e-6);
        let score_atom = max_atom_ratio / self.header.ood_atom_ratio.max(1e-6);
        let score = score_mean.max(score_atom);
        let status = if mean_ratio >= self.header.ood_mean_ratio
            || max_atom_ratio >= self.header.ood_atom_ratio
        {
            OodStatus::OutOfDomain
        } else if mean_ratio >= self.header.warn_mean_ratio
            || max_atom_ratio >= self.header.warn_atom_ratio
        {
            OodStatus::Borderline
        } else {
            OodStatus::InDomain
        };
        (status, score)
    }
}

/// Complete offline conservative reactive potential (`ZBL + pair spline + 1-hop ACE-MLP`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveAcePotential {
    /// Model-card provenance metadata.
    pub metadata: ReactivePotentialMetadata,
    /// Ordered supported species (`0..S`, e.g. `[C, H, Ge]`).
    pub species: Vec<Element>,

    // --- Analytical ZBL & two-body pair floor ---
    /// Smooth `$C^2$` quintic cutoff radius for the universal ZBL repulsive core (`Å`).
    pub r_zbl: f64,
    /// Per-species isolated atomic reference energy offsets `e0` (`eV`, `[S]`).
    pub atomic_e0: Vec<f64>,
    /// Smooth `$C^2$` quintic cutoff radius for the 2-body radial pair baseline (`Å`).
    pub r_cut_pair: f64,
    /// Gaussian RBF centers for the 2-body radial pair baseline (`[B_pair]`).
    pub pair_rbf_centers: Vec<f64>,
    /// Gaussian RBF width `σ` for the 2-body radial pair baseline (`Å`).
    pub pair_rbf_sigma: f64,
    /// Pair baseline linear spline weights `[P * B_pair]` (`P = S*(S+1)/2`).
    pub pair_weights: Vec<f64>,

    // --- Stage 1: local chemical-state encoder (`r < r_cut_env`) ---
    /// Smooth `$C^2$` quintic cutoff radius for Stage-1 local chemical-state encoding (`Å`).
    pub r_cut_env: f64,
    /// Stage-1 `$L = 0$` radial Gaussian basis centers (`[b0_env]`).
    pub env_rbf0_centers: Vec<f64>,
    /// Stage-1 `$L = 0$` radial Gaussian width `σ` (`Å`).
    pub env_rbf0_sigma: f64,
    /// Stage-1 `$L = 1$` radial Gaussian basis centers (`[b1_env]`).
    pub env_rbf1_centers: Vec<f64>,
    /// Stage-1 `$L = 1$` radial Gaussian width `σ` (`Å`).
    pub env_rbf1_sigma: f64,
    /// Stage-1 `$L = 2$` radial Gaussian basis centers (`[b2_env]`).
    pub env_rbf2_centers: Vec<f64>,
    /// Stage-1 `$L = 2$` radial Gaussian width `σ` (`Å`).
    pub env_rbf2_sigma: f64,
    /// Stage-1 hidden width (`H_env`).
    pub env_hidden_dim: usize,
    /// Stage-1 chemical state dimension (`C_msg`).
    pub msg_dim: usize,
    /// One Stage-1 [`EnvEncoderMlp`] per species (`[S]`).
    pub env_mlps: Vec<EnvEncoderMlp>,

    // --- Stage 2: 1-hop state-coupled reactive ACE-MLP (`r < r_cut`) ---
    /// Smooth `$C^2$` quintic cutoff radius for Stage-2 reactive interactions (`Å`).
    pub r_cut: f64,
    /// Stage-2 radial Gaussian basis centers (`[B2]`).
    pub rbf_centers: Vec<f64>,
    /// Stage-2 radial Gaussian width `σ` (`Å`).
    pub rbf_sigma: f64,
    /// Number of Stage-2 `$L = 0$` scalar channels (`K0`).
    pub k0: usize,
    /// Number of Stage-2 `$L = 1$` vector channels (`K1`).
    pub k1: usize,
    /// Number of Stage-2 `$L = 2$` quadrupole channels (`K2`).
    pub k2: usize,
    /// Per-neighbor-species radial channel mixing matrices `[S]` of row-major `[K, B2]` (`K = K0+K1+K2`).
    pub w_rad: Vec<Vec<f64>>,
    /// Per-neighbor-species state channel mixing matrices `[S]` of row-major `[K, C_msg]`.
    pub w_msg: Vec<Vec<f64>>,
    /// Per-neighbor-species state channel biases `[S]` of length `[K]`.
    pub b_msg: Vec<Vec<f64>>,
    /// Stage-2 energy MLP hidden width (`H2`).
    pub hidden_dim: usize,
    /// One Stage-2 [`ReactiveEnergyMlp`] per center species (`[S]`).
    pub energy_mlps: Vec<ReactiveEnergyMlp>,
    /// Optional embedded Spectral Mahalanobis epistemic OOD guard over Stage-2 descriptors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_guard: Option<ReactiveOodGuard>,
}

/// Evaluation output from [`ReactiveAcePotential::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReactiveEvaluation {
    /// Total conservative potential energy (`eV`).
    pub total_energy_ev: f64,
    /// ZBL repulsive core energy contribution (`eV`).
    pub zbl_energy_ev: f64,
    /// Per-species offset + 2-body pair spline contribution (`eV`).
    pub pair_energy_ev: f64,
    /// 1-hop ACE-MLP many-body contribution (`eV`).
    pub ace_energy_ev: f64,
    /// Exact conservative atomic forces `F_k = -∂E_total / ∂r_k` (`eV / Å`).
    pub forces: Vec<DVec3>,
    /// Epistemic domain-of-applicability classification (`InDomain` when no OOD guard is attached).
    pub ood_status: OodStatus,
    /// Peak normalized OOD ratio (`>= 1.0` indicates [`OodStatus::OutOfDomain`]).
    pub ood_score: f64,
    /// Number of individual atoms exceeding the single-atom OOD threshold in this structure.
    pub ood_atom_count: usize,
    /// Index of the atom with the largest per-atom OOD ratio (when an OOD guard is attached).
    pub worst_ood_atom: Option<usize>,
}

/// Errors arising when loading, validating, or evaluating a [`ReactiveAcePotential`].
#[derive(Debug, Error)]
pub enum ReactivePotentialError {
    /// Weight file could not be read from disk.
    #[error("Failed to read reactive potential file: {0}")]
    Io(#[from] std::io::Error),
    /// Weight JSON failed to parse.
    #[error("Failed to parse reactive potential JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Structural shape, magic header, or parameter invariant was violated.
    #[error("Invalid reactive potential parameters: {0}")]
    InvalidModel(String),
    /// An input atom had an element not supported by this reactive potential.
    #[error("Element {0} is not supported by the offline reactive specialist (supports {1}).")]
    UnsupportedElement(&'static str, String),
    /// Coordinate and element slices had different lengths.
    #[error("Positions length ({positions}) does not match elements length ({elements}).")]
    LengthMismatch {
        /// Number of supplied positions.
        positions: usize,
        /// Number of supplied elements.
        elements: usize,
    },
}

/// Traceless-capable symmetric 3×3 matrix stored as `(xx, yy, zz, xy, xz, yz)`.
#[derive(Debug, Clone, Copy, Default)]
struct SymMat3 {
    xx: f64,
    yy: f64,
    zz: f64,
    xy: f64,
    xz: f64,
    yz: f64,
}

impl SymMat3 {
    /// Adds `w * (u ⊗ u - (1/3) I)` (traceless when `|u| == 1`).
    #[inline]
    fn add_scaled_quadrupole(&mut self, u: DVec3, w: f64) {
        const THIRD: f64 = 1.0 / 3.0;
        self.xx += w * (u.x * u.x - THIRD);
        self.yy += w * (u.y * u.y - THIRD);
        self.zz += w * (u.z * u.z - THIRD);
        self.xy += w * (u.x * u.y);
        self.xz += w * (u.x * u.z);
        self.yz += w * (u.y * u.z);
    }

    /// Adds `w * (v ⊗ v - (1/3) |v|² I)` (always strictly traceless for arbitrary vector `v`).
    #[inline]
    fn add_scaled_traceless_outer(&mut self, v: DVec3, w: f64) {
        let t = v.length_squared() * (1.0 / 3.0);
        self.xx += w * (v.x * v.x - t);
        self.yy += w * (v.y * v.y - t);
        self.zz += w * (v.z * v.z - t);
        self.xy += w * (v.x * v.y);
        self.xz += w * (v.x * v.z);
        self.yz += w * (v.y * v.z);
    }

    #[inline]
    fn add_scaled(&mut self, other: Self, s: f64) {
        self.xx += other.xx * s;
        self.yy += other.yy * s;
        self.zz += other.zz * s;
        self.xy += other.xy * s;
        self.xz += other.xz * s;
        self.yz += other.yz * s;
    }

    /// Frobenius inner product `Tr(A * B)` for symmetric 3×3 matrices.
    #[inline]
    fn frob_dot(self, other: Self) -> f64 {
        self.xx * other.xx
            + self.yy * other.yy
            + self.zz * other.zz
            + 2.0 * (self.xy * other.xy + self.xz * other.xz + self.yz * other.yz)
    }

    /// Matrix-vector product `M * v`.
    #[inline]
    fn mul_vec(self, v: DVec3) -> DVec3 {
        DVec3::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }
}

/// Smooth `$C^2$` quintic cutoff envelope `f_c(r; r_cut)` and radial derivative `df_c/dr`.
#[inline]
fn quintic_cutoff(r: f64, r_cut: f64) -> (f64, f64) {
    if r >= r_cut || r_cut <= 0.0 {
        return (0.0, 0.0);
    }
    let x = r / r_cut;
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x3 * x;
    let x5 = x4 * x;
    let fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5;
    let omx = 1.0 - x;
    let dfc_dr = -30.0 * x2 * omx * omx / r_cut;
    (fc, dfc_dr)
}

/// Evaluates `phi(r) = exp(-((r - mu) / sigma)^2) * f_c(r)` and `d(phi)/dr`.
#[inline]
fn gaussian_rbf(r: f64, mu: f64, inv_sigma2: f64, fc: f64, dfc_dr: f64) -> (f64, f64) {
    let diff = r - mu;
    let g = (-diff * diff * inv_sigma2).exp();
    let dg_dr = g * (-2.0 * diff * inv_sigma2);
    let val = g * fc;
    let dval_dr = dg_dr * fc + g * dfc_dr;
    (val, dval_dr)
}

/// Evaluates universal ZBL screened Coulomb energy `V_ZBL(r)` (`eV`) and exact radial derivative
/// `dV_ZBL/dr` (`eV / Å`) with smooth `$C^2$` quintic switching at `r_zbl`.
#[inline]
pub fn evaluate_zbl_pair(z_i: u8, z_j: u8, r: f64, r_zbl: f64) -> (f64, f64) {
    if r >= r_zbl || r_zbl <= 0.0 || r <= 1e-12 {
        return (0.0, 0.0);
    }
    let zi = f64::from(z_i);
    let zj = f64::from(z_j);
    let a_u = (0.8854 * ZBL_BOHR_A) / (zi.powf(0.23) + zj.powf(0.23));
    let inv_au = 1.0 / a_u;
    let x = r * inv_au;
    let mut phi = 0.0;
    let mut dphi_dx = 0.0;
    for &(c, d) in &ZBL_COEFFS {
        let term = c * (-d * x).exp();
        phi += term;
        dphi_dx -= d * term;
    }
    let (fc, dfc_dr) = quintic_cutoff(r, r_zbl);
    let pre = ZBL_KE_EV_A * zi * zj / r;
    let v = pre * phi * fc;
    let dv_dr = pre * ((-phi / r + dphi_dx * inv_au) * fc + phi * dfc_dr);
    (v, dv_dr)
}

#[inline]
fn unordered_pair_index(s: usize, a: usize, b: usize) -> usize {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    lo * s - (lo * lo.saturating_sub(1)) / 2 + (hi - lo)
}

impl ReactiveAcePotential {
    /// Number of unordered species pairs `S * (S + 1) / 2`.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        let s = self.species.len();
        s * (s + 1) / 2
    }

    /// Stage-1 local chemical-state invariant descriptor dimension `D_env`.
    #[must_use]
    pub fn env_descriptor_dim(&self) -> usize {
        let s = self.species.len();
        let p = self.pair_count();
        s * self.env_rbf0_centers.len()
            + p * self.env_rbf1_centers.len()
            + p * self.env_rbf2_centers.len()
    }

    /// Total Stage-2 tensor channel count `K = K0 + K1 + K2`.
    #[must_use]
    pub const fn stage2_channels(&self) -> usize {
        self.k0 + self.k1 + self.k2
    }

    /// Number of `L = 1 ⊗ L = 1 ⊗ L = 2` cross-coupling invariants (`min(K1, K2)`).
    #[must_use]
    pub const fn cross_invariants(&self) -> usize {
        if self.k1 < self.k2 { self.k1 } else { self.k2 }
    }

    /// Stage-2 invariant descriptor dimension `D2`.
    #[must_use]
    pub const fn stage2_descriptor_dim(&self) -> usize {
        let n1 = self.k1 * (self.k1 + 1) / 2;
        let n2 = self.k2 * (self.k2 + 1) / 2;
        self.k0 + n1 + n2 + self.cross_invariants() + self.msg_dim
    }

    /// Total trainable scalar parameter count (excluding standardization vectors).
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        let pair_n = self.atomic_e0.len() + self.pair_weights.len();
        let env_n: usize = self
            .env_mlps
            .iter()
            .map(|m| m.w1.len() + m.b1.len() + m.w2.len() + m.b2.len())
            .sum();
        let edge_n: usize = self.w_rad.iter().map(Vec::len).sum::<usize>()
            + self.w_msg.iter().map(Vec::len).sum::<usize>()
            + self.b_msg.iter().map(Vec::len).sum::<usize>();
        let energy_n: usize = self
            .energy_mlps
            .iter()
            .map(|m| m.w1.len() + m.b1.len() + m.w2.len() + m.b2.len() + m.w_out.len() + 1)
            .sum();
        pair_n + env_n + edge_n + energy_n
    }

    /// Comma-separated list of supported element symbols (e.g. `"C, H, Ge"`).
    #[must_use]
    pub fn supported_species_label(&self) -> String {
        self.species
            .iter()
            .map(|e| e.symbol())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Returns `true` when every element in `elements` is covered by this potential.
    #[must_use]
    pub fn supports_elements(&self, elements: &[Element]) -> bool {
        elements.iter().all(|e| self.species.contains(e))
    }

    /// Validates all tensor shapes, cutoffs, and schema invariants.
    pub fn validate(&self) -> Result<(), ReactivePotentialError> {
        if self.metadata.schema_version != REACTIVE_NN_SCHEMA_VERSION {
            return Err(ReactivePotentialError::InvalidModel(format!(
                "unsupported schema_version {} (expected {})",
                self.metadata.schema_version, REACTIVE_NN_SCHEMA_VERSION
            )));
        }
        let s = self.species.len();
        if s == 0 {
            return Err(ReactivePotentialError::InvalidModel(
                "species list must not be empty".to_owned(),
            ));
        }
        if !self.r_zbl.is_finite() || self.r_zbl < 0.0 {
            return Err(ReactivePotentialError::InvalidModel(
                "r_zbl must be finite and non-negative".to_owned(),
            ));
        }
        if !self.r_cut_pair.is_finite()
            || self.r_cut_pair <= 0.0
            || !self.pair_rbf_sigma.is_finite()
            || self.pair_rbf_sigma <= 0.0
        {
            return Err(ReactivePotentialError::InvalidModel(
                "pair cutoff and RBF sigma must be positive and finite".to_owned(),
            ));
        }
        if !self.r_cut_env.is_finite()
            || self.r_cut_env <= 0.0
            || self.env_rbf0_sigma <= 0.0
            || self.env_rbf1_sigma <= 0.0
            || self.env_rbf2_sigma <= 0.0
        {
            return Err(ReactivePotentialError::InvalidModel(
                "Stage-1 cutoff and RBF sigmas must be strictly positive".to_owned(),
            ));
        }
        if !self.r_cut.is_finite()
            || self.r_cut <= 0.0
            || !self.rbf_sigma.is_finite()
            || self.rbf_sigma <= 0.0
        {
            return Err(ReactivePotentialError::InvalidModel(
                "Stage-2 cutoff and RBF sigma must be strictly positive".to_owned(),
            ));
        }
        if self.env_hidden_dim == 0
            || self.msg_dim == 0
            || self.hidden_dim == 0
            || self.stage2_channels() == 0
            || self.rbf_centers.is_empty()
        {
            return Err(ReactivePotentialError::InvalidModel(
                "hidden dimensions, msg_dim, channels, and RBF centers must be non-empty"
                    .to_owned(),
            ));
        }
        let p = self.pair_count();
        if self.atomic_e0.len() != s {
            return Err(ReactivePotentialError::InvalidModel(format!(
                "atomic_e0 length ({}) != species count ({s})",
                self.atomic_e0.len()
            )));
        }
        if self.pair_weights.len() != p * self.pair_rbf_centers.len() {
            return Err(ReactivePotentialError::InvalidModel(format!(
                "pair_weights length ({}) != P*B_pair ({})",
                self.pair_weights.len(),
                p * self.pair_rbf_centers.len()
            )));
        }
        if self.env_mlps.len() != s
            || self.w_rad.len() != s
            || self.w_msg.len() != s
            || self.b_msg.len() != s
            || self.energy_mlps.len() != s
        {
            return Err(ReactivePotentialError::InvalidModel(
                "per-species parameter arrays must match species count".to_owned(),
            ));
        }

        let d_env = self.env_descriptor_dim();
        let h_env = self.env_hidden_dim;
        let c_msg = self.msg_dim;
        for (idx, m) in self.env_mlps.iter().enumerate() {
            if m.feat_mean.len() != d_env || m.feat_inv_std.len() != d_env {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "env_mlps[{idx}] standardization length mismatch (expected {d_env})"
                )));
            }
            if m.w1.len() != h_env * d_env || m.b1.len() != h_env {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "env_mlps[{idx}] layer-1 mismatch (expected {h_env}x{d_env})"
                )));
            }
            if m.w2.len() != c_msg * h_env || m.b2.len() != c_msg {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "env_mlps[{idx}] layer-2 mismatch (expected {c_msg}x{h_env})"
                )));
            }
        }

        let k_tot = self.stage2_channels();
        let b2 = self.rbf_centers.len();
        for idx in 0..s {
            if self.w_rad.get(idx).map_or(0, Vec::len) != k_tot * b2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "w_rad[{idx}] length mismatch (expected {k_tot}x{b2})"
                )));
            }
            if self.w_msg.get(idx).map_or(0, Vec::len) != k_tot * c_msg {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "w_msg[{idx}] length mismatch (expected {k_tot}x{c_msg})"
                )));
            }
            if self.b_msg.get(idx).map_or(0, Vec::len) != k_tot {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "b_msg[{idx}] length mismatch (expected {k_tot})"
                )));
            }
        }

        let d2 = self.stage2_descriptor_dim();
        let h2 = self.hidden_dim;
        for (idx, m) in self.energy_mlps.iter().enumerate() {
            if m.feat_mean.len() != d2 || m.feat_inv_std.len() != d2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "energy_mlps[{idx}] standardization length mismatch (expected {d2})"
                )));
            }
            if m.w1.len() != h2 * d2 || m.b1.len() != h2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "energy_mlps[{idx}] layer-1 mismatch (expected {h2}x{d2})"
                )));
            }
            if m.w2.len() != h2 * h2 || m.b2.len() != h2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "energy_mlps[{idx}] layer-2 mismatch (expected {h2}x{h2})"
                )));
            }
            if m.w_out.len() != h2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "energy_mlps[{idx}] output weight length mismatch (expected {h2})"
                )));
            }
        }
        if let Some(ref ood) = self.ood_guard {
            let r = ood.header.rank;
            if r == 0 || r > d2 {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "ood_guard rank {r} out of range 1..={d2}"
                )));
            }
            if !ood.header.warn_mean_ratio.is_finite()
                || !ood.header.ood_mean_ratio.is_finite()
                || !ood.header.warn_atom_ratio.is_finite()
                || !ood.header.ood_atom_ratio.is_finite()
                || ood.header.ood_mean_ratio <= 0.0
                || ood.header.ood_atom_ratio <= 0.0
            {
                return Err(ReactivePotentialError::InvalidModel(
                    "ood_guard thresholds must be finite and positive".to_owned(),
                ));
            }
            if ood.species.len() != s {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "ood_guard species count {} does not match {s}",
                    ood.species.len()
                )));
            }
            for (idx, st) in ood.species.iter().enumerate() {
                if st.mean.len() != d2
                    || st.inv_eigvals.len() != r
                    || st.basis.len() != r * d2
                    || !st.inv_residual_var.is_finite()
                    || st.inv_residual_var < 0.0
                    || !st.median_dist.is_finite()
                    || st.median_dist <= 0.0
                    || !st.p999_dist.is_finite()
                    || st.p999_dist <= 0.0
                {
                    return Err(ReactivePotentialError::InvalidModel(format!(
                        "ood_guard.species[{idx}] invalid dimensions or calibration stats"
                    )));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn species_index(&self, elem: Element) -> Option<usize> {
        self.species.iter().position(|&e| e == elem)
    }

    /// Evaluates total conservative energy (`eV`) and exact analytical forces (`eV / Å`).
    pub fn evaluate(
        &self,
        positions: &[DVec3],
        elements: &[Element],
    ) -> Result<ReactiveEvaluation, ReactivePotentialError> {
        if positions.len() != elements.len() {
            return Err(ReactivePotentialError::LengthMismatch {
                positions: positions.len(),
                elements: elements.len(),
            });
        }
        let n = positions.len();
        if n == 0 {
            return Ok(ReactiveEvaluation {
                total_energy_ev: 0.0,
                zbl_energy_ev: 0.0,
                pair_energy_ev: 0.0,
                ace_energy_ev: 0.0,
                forces: Vec::new(),
                ood_status: OodStatus::InDomain,
                ood_score: 0.0,
                ood_atom_count: 0,
                worst_ood_atom: None,
            });
        }

        let mut sp_ids = Vec::with_capacity(n);
        for &elem in elements {
            let Some(id) = self.species_index(elem) else {
                return Err(ReactivePotentialError::UnsupportedElement(
                    elem.symbol(),
                    self.supported_species_label(),
                ));
            };
            sp_ids.push(id);
        }

        let max_cut = self
            .r_cut
            .max(self.r_cut_pair)
            .max(self.r_cut_env)
            .max(self.r_zbl)
            .max(1.0);
        let mut hash = SpatialHash::with_capacity(max_cut, n);
        for (i, &pos) in positions.iter().enumerate() {
            hash.insert(i, pos);
        }

        // -------------------------------------------------------------------------
        // Part A: Analytical ZBL core + per-species e0 + 2-body radial pair spline
        // -------------------------------------------------------------------------
        let s = self.species.len();
        let b_pair = self.pair_rbf_centers.len();
        let r_pair_cut = self.r_cut_pair;
        let r_pair_cut2 = r_pair_cut * r_pair_cut;
        let r_zbl_cut = self.r_zbl;
        let r_zbl_cut2 = r_zbl_cut * r_zbl_cut;
        let pair_search_r = r_pair_cut.max(r_zbl_cut);
        let inv_pair_sig2 = 1.0 / (self.pair_rbf_sigma * self.pair_rbf_sigma);

        let mut zbl_energy_ev = 0.0_f64;
        let mut pair_energy_ev: f64 = sp_ids
            .iter()
            .map(|&si| self.atomic_e0.get(si).copied().unwrap_or(0.0))
            .sum();
        let mut forces = vec![DVec3::ZERO; n];

        for i in 0..n {
            let Some(&pi) = positions.get(i) else {
                continue;
            };
            let Some(&si) = sp_ids.get(i) else {
                continue;
            };
            let zi = elements.get(i).map_or(6u8, |&e| e as u8);
            hash.for_each_in_radius(pi, pair_search_r, |j| {
                if j <= i {
                    return;
                }
                let (Some(&pj), Some(&sj), Some(&ej)) =
                    (positions.get(j), sp_ids.get(j), elements.get(j))
                else {
                    return;
                };
                let delta = pj - pi;
                let r2 = delta.length_squared();
                if r2 <= 1e-16 {
                    return;
                }
                let r = r2.sqrt();
                let u = delta / r;
                let mut dv_dr_tot = 0.0;

                if r2 < r_zbl_cut2 {
                    let (v_zbl, dv_zbl) = evaluate_zbl_pair(zi, ej as u8, r, r_zbl_cut);
                    zbl_energy_ev += v_zbl;
                    dv_dr_tot += dv_zbl;
                }

                if r2 < r_pair_cut2 && b_pair > 0 {
                    let p_idx = unordered_pair_index(s, si, sj);
                    let w_off = p_idx * b_pair;
                    let (fc, dfc_dr) = quintic_cutoff(r, r_pair_cut);
                    let mut v_p = 0.0;
                    let mut dv_p = 0.0;
                    for (k, &mu) in self.pair_rbf_centers.iter().enumerate() {
                        let w = self.pair_weights.get(w_off + k).copied().unwrap_or(0.0);
                        let (phi, dphi) = gaussian_rbf(r, mu, inv_pair_sig2, fc, dfc_dr);
                        v_p += w * phi;
                        dv_p += w * dphi;
                    }
                    pair_energy_ev += v_p;
                    dv_dr_tot += dv_p;
                }

                if dv_dr_tot != 0.0 {
                    let f_on_j = -dv_dr_tot * u;
                    if let Some(fj) = forces.get_mut(j) {
                        *fj += f_on_j;
                    }
                    if let Some(fi) = forces.get_mut(i) {
                        *fi -= f_on_j;
                    }
                }
            });
        }

        // -------------------------------------------------------------------------
        // Part B: Stage-1 local chemical-state forward pass (`r < r_cut_env`)
        // -------------------------------------------------------------------------
        let env_pairs = build_species_pairs(s);
        let stage1_states: Vec<EnvForwardCache> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                (0..n)
                    .into_par_iter()
                    .map(|i| self.eval_stage1_atom(i, positions, &sp_ids, &hash, &env_pairs))
                    .collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                (0..n)
                    .map(|i| self.eval_stage1_atom(i, positions, &sp_ids, &hash, &env_pairs))
                    .collect()
            }
        };

        // Precompute Stage-2 neighbor state channel embeddings `s_emb[j] = W_msg[s_j] m_j + b_msg[s_j]`.
        let k_tot = self.stage2_channels();
        let c_msg = self.msg_dim;
        let mut s_emb = vec![0.0_f64; n * k_tot];
        for j in 0..n {
            let sj = sp_ids.get(j).copied().unwrap_or(0);
            let Some(m_j) = stage1_states.get(j).map(|c| c.m.as_slice()) else {
                continue;
            };
            let Some(w_m) = self.w_msg.get(sj) else {
                continue;
            };
            let Some(b_m) = self.b_msg.get(sj) else {
                continue;
            };
            let base = j * k_tot;
            for k in 0..k_tot {
                let mut acc = b_m.get(k).copied().unwrap_or(0.0);
                let row = k * c_msg;
                for c in 0..c_msg {
                    acc += w_m.get(row + c).copied().unwrap_or(0.0)
                        * m_j.get(c).copied().unwrap_or(0.0);
                }
                if let Some(dst) = s_emb.get_mut(base + k) {
                    *dst = acc;
                }
            }
        }

        // -------------------------------------------------------------------------
        // Part C: Stage-2 reactive ACE-MLP forward + exact reverse-mode adjoint
        // -------------------------------------------------------------------------
        struct Stage2Accum {
            energy: f64,
            forces: Vec<DVec3>,
            adj_s_emb: Vec<f64>,
            adj_m_own: Vec<f64>,
            ood_sum_median_ratio: f64,
            ood_max_atom_ratio: f64,
            ood_atom_count: usize,
            worst_ood_atom: Option<usize>,
        }
        impl Stage2Accum {
            fn new(n: usize, k_tot: usize, c_msg: usize) -> Self {
                Self {
                    energy: 0.0,
                    forces: vec![DVec3::ZERO; n],
                    adj_s_emb: vec![0.0; n * k_tot],
                    adj_m_own: vec![0.0; n * c_msg],
                    ood_sum_median_ratio: 0.0,
                    ood_max_atom_ratio: 0.0,
                    ood_atom_count: 0,
                    worst_ood_atom: None,
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            fn merge(mut self, other: Self) -> Self {
                self.energy += other.energy;
                for (a, b) in self.forces.iter_mut().zip(other.forces.iter()) {
                    *a += *b;
                }
                for (a, b) in self.adj_s_emb.iter_mut().zip(other.adj_s_emb.iter()) {
                    *a += *b;
                }
                for (a, b) in self.adj_m_own.iter_mut().zip(other.adj_m_own.iter()) {
                    *a += *b;
                }
                self.ood_sum_median_ratio += other.ood_sum_median_ratio;
                self.ood_atom_count += other.ood_atom_count;
                if other.ood_max_atom_ratio > self.ood_max_atom_ratio
                    || (other.ood_max_atom_ratio == self.ood_max_atom_ratio
                        && other.worst_ood_atom.is_some()
                        && self
                            .worst_ood_atom
                            .is_none_or(|a| other.worst_ood_atom.is_some_and(|b| b < a)))
                {
                    self.ood_max_atom_ratio = other.ood_max_atom_ratio;
                    self.worst_ood_atom = other.worst_ood_atom;
                }
                self
            }
        }

        let stage2_out: Stage2Accum = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                (0..n)
                    .into_par_iter()
                    .fold(
                        || Stage2Accum::new(n, k_tot, c_msg),
                        |mut acc, i| {
                            self.eval_stage2_atom_accum(
                                i,
                                positions,
                                &sp_ids,
                                &hash,
                                &stage1_states,
                                &s_emb,
                                &mut acc.energy,
                                &mut acc.forces,
                                &mut acc.adj_s_emb,
                                &mut acc.adj_m_own,
                                &mut acc.ood_sum_median_ratio,
                                &mut acc.ood_max_atom_ratio,
                                &mut acc.ood_atom_count,
                                &mut acc.worst_ood_atom,
                            );
                            acc
                        },
                    )
                    .reduce(|| Stage2Accum::new(n, k_tot, c_msg), Stage2Accum::merge)
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut acc = Stage2Accum::new(n, k_tot, c_msg);
                for i in 0..n {
                    self.eval_stage2_atom_accum(
                        i,
                        positions,
                        &sp_ids,
                        &hash,
                        &stage1_states,
                        &s_emb,
                        &mut acc.energy,
                        &mut acc.forces,
                        &mut acc.adj_s_emb,
                        &mut acc.adj_m_own,
                        &mut acc.ood_sum_median_ratio,
                        &mut acc.ood_max_atom_ratio,
                        &mut acc.ood_atom_count,
                        &mut acc.worst_ood_atom,
                    );
                }
                acc
            }
        };

        let ace_energy_ev = stage2_out.energy;
        for (dst, &src) in forces.iter_mut().zip(stage2_out.forces.iter()) {
            *dst += src;
        }

        // Combine own-state adjoint + neighbor-message adjoint `W_msg[s_j]^T * adj_s_emb[j]`.
        let mut adj_m = stage2_out.adj_m_own;
        for j in 0..n {
            let sj = sp_ids.get(j).copied().unwrap_or(0);
            let Some(w_m) = self.w_msg.get(sj) else {
                continue;
            };
            let s_base = j * k_tot;
            let m_base = j * c_msg;
            for k in 0..k_tot {
                let gs = stage2_out.adj_s_emb.get(s_base + k).copied().unwrap_or(0.0);
                if gs == 0.0 {
                    continue;
                }
                let row = k * c_msg;
                for c in 0..c_msg {
                    if let Some(dst) = adj_m.get_mut(m_base + c) {
                        *dst += gs * w_m.get(row + c).copied().unwrap_or(0.0);
                    }
                }
            }
        }

        // -------------------------------------------------------------------------
        // Part D: Stage-1 reverse pass (exact indirect force via neighbor chemical state)
        // -------------------------------------------------------------------------
        let env_forces: Vec<DVec3> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                (0..n)
                    .into_par_iter()
                    .fold(
                        || vec![DVec3::ZERO; n],
                        |mut local_f, j| {
                            self.backprop_stage1_atom(
                                j,
                                positions,
                                &sp_ids,
                                &env_pairs,
                                &stage1_states,
                                &adj_m,
                                &mut local_f,
                            );
                            local_f
                        },
                    )
                    .reduce(
                        || vec![DVec3::ZERO; n],
                        |mut a, b| {
                            for (dst, &src) in a.iter_mut().zip(b.iter()) {
                                *dst += src;
                            }
                            a
                        },
                    )
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut local_f = vec![DVec3::ZERO; n];
                for j in 0..n {
                    self.backprop_stage1_atom(
                        j,
                        positions,
                        &sp_ids,
                        &env_pairs,
                        &stage1_states,
                        &adj_m,
                        &mut local_f,
                    );
                }
                local_f
            }
        };

        for (dst, &src) in forces.iter_mut().zip(env_forces.iter()) {
            *dst += src;
        }

        let total_energy_ev = zbl_energy_ev + pair_energy_ev + ace_energy_ev;
        let (ood_status, ood_score, ood_atom_count, worst_ood_atom) =
            if let Some(ref guard) = self.ood_guard {
                let (status, score) = guard.summarize(
                    stage2_out.ood_sum_median_ratio,
                    n,
                    stage2_out.ood_max_atom_ratio,
                );
                (
                    status,
                    score,
                    stage2_out.ood_atom_count,
                    stage2_out.worst_ood_atom,
                )
            } else {
                (OodStatus::InDomain, 0.0, 0, None)
            };
        Ok(ReactiveEvaluation {
            total_energy_ev,
            zbl_energy_ev,
            pair_energy_ev,
            ace_energy_ev,
            forces,
            ood_status,
            ood_score,
            ood_atom_count,
            worst_ood_atom,
        })
    }

    fn eval_stage1_atom(
        &self,
        i: usize,
        positions: &[DVec3],
        sp_ids: &[usize],
        hash: &SpatialHash,
        env_pairs: &[(usize, usize)],
    ) -> EnvForwardCache {
        let s = self.species.len();
        let b0 = self.env_rbf0_centers.len();
        let b1 = self.env_rbf1_centers.len();
        let b2 = self.env_rbf2_centers.len();
        let p = env_pairs.len();
        let d_env = self.env_descriptor_dim();
        let h_env = self.env_hidden_dim;
        let c_msg = self.msg_dim;
        let r_cut = self.r_cut_env;
        let r_cut2 = r_cut * r_cut;
        let inv_sig0_2 = 1.0 / (self.env_rbf0_sigma * self.env_rbf0_sigma);
        let inv_sig1_2 = 1.0 / (self.env_rbf1_sigma * self.env_rbf1_sigma);
        let inv_sig2_2 = 1.0 / (self.env_rbf2_sigma * self.env_rbf2_sigma);

        let pi = positions.get(i).copied().unwrap_or(DVec3::ZERO);
        let si = sp_ids.get(i).copied().unwrap_or(0);

        let mut nbrs: Vec<(usize, usize, DVec3, f64)> = Vec::with_capacity(24);
        hash.for_each_in_radius(pi, r_cut, |j| {
            if j == i {
                return;
            }
            if let (Some(&pj), Some(&sj)) = (positions.get(j), sp_ids.get(j)) {
                let delta = pj - pi;
                let r2 = delta.length_squared();
                if r2 > 1e-16 && r2 < r_cut2 {
                    nbrs.push((j, sj, delta, r2.sqrt()));
                }
            }
        });

        let mut a0 = vec![0.0_f64; s * b0];
        let mut a1 = vec![DVec3::ZERO; s * b1];
        let mut a2 = vec![SymMat3::default(); s * b2];

        for &(_, sj, delta, r) in &nbrs {
            let u = delta / r;
            let (fc, dfc_dr) = quintic_cutoff(r, r_cut);
            for (b, &mu) in self.env_rbf0_centers.iter().enumerate() {
                let (val, _) = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                if let Some(slot) = a0.get_mut(sj * b0 + b) {
                    *slot += val;
                }
            }
            for (b, &mu) in self.env_rbf1_centers.iter().enumerate() {
                let (val, _) = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                if let Some(slot) = a1.get_mut(sj * b1 + b) {
                    *slot += u * val;
                }
            }
            for (b, &mu) in self.env_rbf2_centers.iter().enumerate() {
                let (val, _) = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                if let Some(slot) = a2.get_mut(sj * b2 + b) {
                    slot.add_scaled_quadrupole(u, val);
                }
            }
        }

        let offset1 = s * b0;
        let offset2 = offset1 + p * b1;
        let mut desc = vec![0.0_f64; d_env];
        for idx in 0..(s * b0) {
            if let (Some(&v), Some(dst)) = (a0.get(idx), desc.get_mut(idx)) {
                *dst = v;
            }
        }
        for (p_idx, &(sa, sb)) in env_pairs.iter().enumerate() {
            for b in 0..b1 {
                let va = a1.get(sa * b1 + b).copied().unwrap_or(DVec3::ZERO);
                let vb = a1.get(sb * b1 + b).copied().unwrap_or(DVec3::ZERO);
                if let Some(dst) = desc.get_mut(offset1 + p_idx * b1 + b) {
                    *dst = va.dot(vb);
                }
            }
            for b in 0..b2 {
                let ma = a2.get(sa * b2 + b).copied().unwrap_or_default();
                let mb = a2.get(sb * b2 + b).copied().unwrap_or_default();
                if let Some(dst) = desc.get_mut(offset2 + p_idx * b2 + b) {
                    *dst = ma.frob_dot(mb);
                }
            }
        }

        let mut h1 = vec![0.0_f64; h_env];
        let mut m = vec![0.0_f64; c_msg];
        if let Some(mlp) = self.env_mlps.get(si) {
            let mut x_norm = vec![0.0_f64; d_env];
            for k in 0..d_env {
                let g = desc.get(k).copied().unwrap_or(0.0);
                let mean = mlp.feat_mean.get(k).copied().unwrap_or(0.0);
                let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
                if let Some(dst) = x_norm.get_mut(k) {
                    *dst = (g - mean) * inv_std;
                }
            }
            for r_idx in 0..h_env {
                let mut acc = mlp.b1.get(r_idx).copied().unwrap_or(0.0);
                let row = r_idx * d_env;
                for k in 0..d_env {
                    acc += mlp.w1.get(row + k).copied().unwrap_or(0.0)
                        * x_norm.get(k).copied().unwrap_or(0.0);
                }
                if let Some(dst) = h1.get_mut(r_idx) {
                    *dst = acc.tanh();
                }
            }
            for c_idx in 0..c_msg {
                let mut acc = mlp.b2.get(c_idx).copied().unwrap_or(0.0);
                let row = c_idx * h_env;
                for r_idx in 0..h_env {
                    acc += mlp.w2.get(row + r_idx).copied().unwrap_or(0.0)
                        * h1.get(r_idx).copied().unwrap_or(0.0);
                }
                if let Some(dst) = m.get_mut(c_idx) {
                    *dst = acc.tanh();
                }
            }
        }

        EnvForwardCache {
            nbrs,
            a1,
            a2,
            h1,
            m,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_stage2_atom_accum(
        &self,
        i: usize,
        positions: &[DVec3],
        sp_ids: &[usize],
        hash: &SpatialHash,
        stage1_states: &[EnvForwardCache],
        s_emb: &[f64],
        energy_acc: &mut f64,
        forces_acc: &mut [DVec3],
        adj_s_emb_acc: &mut [f64],
        adj_m_own_acc: &mut [f64],
        ood_sum_median_acc: &mut f64,
        ood_max_atom_acc: &mut f64,
        ood_atom_count_acc: &mut usize,
        worst_ood_atom_acc: &mut Option<usize>,
    ) {
        let Some(&pi) = positions.get(i) else {
            return;
        };
        let Some(&si) = sp_ids.get(i) else {
            return;
        };
        let Some(mlp) = self.energy_mlps.get(si) else {
            return;
        };
        let Some(m_own) = stage1_states.get(i).map(|c| c.m.as_slice()) else {
            return;
        };

        let r_cut = self.r_cut;
        let r_cut2 = r_cut * r_cut;
        let inv_sig2 = 1.0 / (self.rbf_sigma * self.rbf_sigma);
        let b_cnt = self.rbf_centers.len();
        let k0 = self.k0;
        let k1 = self.k1;
        let k2 = self.k2;
        let k_tot = k0 + k1 + k2;
        let k_cross = self.cross_invariants();
        let c_msg = self.msg_dim;
        let d2 = self.stage2_descriptor_dim();
        let h2 = self.hidden_dim;

        // Collect Stage-2 neighbors and precompute radial embeddings for exact reuse in backward pass.
        struct Stage2Edge {
            j: usize,
            u: DVec3,
            r: f64,
            r_emb: Vec<f64>,
            dr_emb: Vec<f64>,
        }

        let mut edges: Vec<Stage2Edge> = Vec::with_capacity(48);
        let mut phi = vec![0.0_f64; b_cnt];
        let mut dphi = vec![0.0_f64; b_cnt];

        hash.for_each_in_radius(pi, r_cut, |j| {
            if j == i {
                return;
            }
            let (Some(&pj), Some(&sj)) = (positions.get(j), sp_ids.get(j)) else {
                return;
            };
            let delta = pj - pi;
            let r2 = delta.length_squared();
            if r2 <= 1e-16 || r2 >= r_cut2 {
                return;
            }
            let r = r2.sqrt();
            let u = delta / r;
            let (fc, dfc_dr) = quintic_cutoff(r, r_cut);
            for (b, &mu) in self.rbf_centers.iter().enumerate() {
                let (v, dv) = gaussian_rbf(r, mu, inv_sig2, fc, dfc_dr);
                if let Some(slot) = phi.get_mut(b) {
                    *slot = v;
                }
                if let Some(slot) = dphi.get_mut(b) {
                    *slot = dv;
                }
            }
            let mut r_emb = vec![0.0_f64; k_tot];
            let mut dr_emb = vec![0.0_f64; k_tot];
            if let Some(w_r) = self.w_rad.get(sj) {
                for k in 0..k_tot {
                    let row = k * b_cnt;
                    let mut vr = 0.0;
                    let mut dvr = 0.0;
                    for b in 0..b_cnt {
                        let w = w_r.get(row + b).copied().unwrap_or(0.0);
                        vr += w * phi.get(b).copied().unwrap_or(0.0);
                        dvr += w * dphi.get(b).copied().unwrap_or(0.0);
                    }
                    if let Some(slot) = r_emb.get_mut(k) {
                        *slot = vr;
                    }
                    if let Some(slot) = dr_emb.get_mut(k) {
                        *slot = dvr;
                    }
                }
            }
            edges.push(Stage2Edge {
                j,
                u,
                r,
                r_emb,
                dr_emb,
            });
        });

        let mut a0 = vec![0.0_f64; k0];
        let mut a1 = vec![DVec3::ZERO; k1];
        let mut a2 = vec![SymMat3::default(); k2];

        for edge in &edges {
            let s_base = edge.j * k_tot;
            for k in 0..k0 {
                let w = edge.r_emb.get(k).copied().unwrap_or(0.0)
                    * s_emb.get(s_base + k).copied().unwrap_or(0.0);
                if let Some(slot) = a0.get_mut(k) {
                    *slot += w;
                }
            }
            for k in 0..k1 {
                let ck = k0 + k;
                let w = edge.r_emb.get(ck).copied().unwrap_or(0.0)
                    * s_emb.get(s_base + ck).copied().unwrap_or(0.0);
                if let Some(slot) = a1.get_mut(k) {
                    *slot += edge.u * w;
                }
            }
            for k in 0..k2 {
                let ck = k0 + k1 + k;
                let w = edge.r_emb.get(ck).copied().unwrap_or(0.0)
                    * s_emb.get(s_base + ck).copied().unwrap_or(0.0);
                if let Some(slot) = a2.get_mut(k) {
                    slot.add_scaled_quadrupole(edge.u, w);
                }
            }
        }

        // Assemble Stage-2 O(3)-invariant descriptor `desc[0..d2]`.
        let mut desc = vec![0.0_f64; d2];
        let mut cur = 0usize;
        for k in 0..k0 {
            if let Some(dst) = desc.get_mut(cur) {
                *dst = a0.get(k).copied().unwrap_or(0.0);
            }
            cur += 1;
        }
        let off_l1 = cur;
        for a in 0..k1 {
            let va = a1.get(a).copied().unwrap_or(DVec3::ZERO);
            for b in a..k1 {
                let vb = a1.get(b).copied().unwrap_or(DVec3::ZERO);
                if let Some(dst) = desc.get_mut(cur) {
                    *dst = va.dot(vb);
                }
                cur += 1;
            }
        }
        let off_l2 = cur;
        for a in 0..k2 {
            let ma = a2.get(a).copied().unwrap_or_default();
            for b in a..k2 {
                let mb = a2.get(b).copied().unwrap_or_default();
                if let Some(dst) = desc.get_mut(cur) {
                    *dst = ma.frob_dot(mb);
                }
                cur += 1;
            }
        }
        let off_cross = cur;
        for k in 0..k_cross {
            let vk = a1.get(k).copied().unwrap_or(DVec3::ZERO);
            let qk = a2.get(k).copied().unwrap_or_default();
            if let Some(dst) = desc.get_mut(cur) {
                *dst = vk.dot(qk.mul_vec(vk));
            }
            cur += 1;
        }
        let off_own_m = cur;
        for c in 0..c_msg {
            if let Some(dst) = desc.get_mut(cur) {
                *dst = m_own.get(c).copied().unwrap_or(0.0);
            }
            cur += 1;
        }

        // Forward pass through Stage-2 2-layer tanh MLP.
        let mut x_norm = vec![0.0_f64; d2];
        for k in 0..d2 {
            let g = desc.get(k).copied().unwrap_or(0.0);
            let mean = mlp.feat_mean.get(k).copied().unwrap_or(0.0);
            let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
            if let Some(dst) = x_norm.get_mut(k) {
                *dst = (g - mean) * inv_std;
            }
        }

        if let Some(ref guard) = self.ood_guard {
            let (med_ratio, atom_ratio) = guard.eval_atom(si, &x_norm);
            *ood_sum_median_acc += med_ratio;
            if atom_ratio >= guard.header.ood_atom_ratio {
                *ood_atom_count_acc += 1;
            }
            if atom_ratio > *ood_max_atom_acc
                || (atom_ratio == *ood_max_atom_acc && worst_ood_atom_acc.is_none_or(|w| i < w))
            {
                *ood_max_atom_acc = atom_ratio;
                *worst_ood_atom_acc = Some(i);
            }
        }

        let mut h1_act = vec![0.0_f64; h2];
        for r_idx in 0..h2 {
            let mut acc = mlp.b1.get(r_idx).copied().unwrap_or(0.0);
            let row = r_idx * d2;
            for k in 0..d2 {
                acc += mlp.w1.get(row + k).copied().unwrap_or(0.0)
                    * x_norm.get(k).copied().unwrap_or(0.0);
            }
            if let Some(dst) = h1_act.get_mut(r_idx) {
                *dst = acc.tanh();
            }
        }

        let mut h2_act = vec![0.0_f64; h2];
        let mut energy_i = mlp.b_out;
        for r_idx in 0..h2 {
            let mut acc = mlp.b2.get(r_idx).copied().unwrap_or(0.0);
            let row = r_idx * h2;
            for c_idx in 0..h2 {
                acc += mlp.w2.get(row + c_idx).copied().unwrap_or(0.0)
                    * h1_act.get(c_idx).copied().unwrap_or(0.0);
            }
            let act = acc.tanh();
            if let Some(dst) = h2_act.get_mut(r_idx) {
                *dst = act;
            }
            energy_i += mlp.w_out.get(r_idx).copied().unwrap_or(0.0) * act;
        }
        *energy_acc += energy_i;

        // Backward pass through Stage-2 MLP -> `grad_desc[0..d2]`.
        let mut dh1 = vec![0.0_f64; h2];
        for r_idx in 0..h2 {
            let wo = mlp.w_out.get(r_idx).copied().unwrap_or(0.0);
            let act2 = h2_act.get(r_idx).copied().unwrap_or(0.0);
            let delta2 = wo * (1.0 - act2 * act2);
            let row = r_idx * h2;
            for c_idx in 0..h2 {
                if let Some(dst) = dh1.get_mut(c_idx) {
                    *dst += delta2 * mlp.w2.get(row + c_idx).copied().unwrap_or(0.0);
                }
            }
        }
        for c_idx in 0..h2 {
            let act1 = h1_act.get(c_idx).copied().unwrap_or(0.0);
            if let Some(dst) = dh1.get_mut(c_idx) {
                *dst *= 1.0 - act1 * act1;
            }
        }

        let mut grad_desc = vec![0.0_f64; d2];
        for r_idx in 0..h2 {
            let d1 = dh1.get(r_idx).copied().unwrap_or(0.0);
            let row = r_idx * d2;
            for k in 0..d2 {
                if let Some(dst) = grad_desc.get_mut(k) {
                    *dst += d1 * mlp.w1.get(row + k).copied().unwrap_or(0.0);
                }
            }
        }
        for k in 0..d2 {
            let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
            if let Some(dst) = grad_desc.get_mut(k) {
                *dst *= inv_std;
            }
        }

        // Accumulate own Stage-1 state adjoint `adj_m_own[i]`.
        let m_base = i * c_msg;
        for c in 0..c_msg {
            if let Some(dst) = adj_m_own_acc.get_mut(m_base + c) {
                *dst += grad_desc.get(off_own_m + c).copied().unwrap_or(0.0);
            }
        }

        // Backprop `grad_desc` -> tensor projection adjoints `adj_a0`, `adj_a1`, `adj_a2`.
        let mut adj_a0 = vec![0.0_f64; k0];
        for k in 0..k0 {
            if let Some(dst) = adj_a0.get_mut(k) {
                *dst = grad_desc.get(k).copied().unwrap_or(0.0);
            }
        }

        let mut adj_a1 = vec![DVec3::ZERO; k1];
        let mut idx = off_l1;
        for a in 0..k1 {
            let va = a1.get(a).copied().unwrap_or(DVec3::ZERO);
            for b in a..k1 {
                let g = grad_desc.get(idx).copied().unwrap_or(0.0);
                idx += 1;
                if g == 0.0 {
                    continue;
                }
                if a == b {
                    if let Some(dst) = adj_a1.get_mut(a) {
                        *dst += va * (2.0 * g);
                    }
                } else {
                    let vb = a1.get(b).copied().unwrap_or(DVec3::ZERO);
                    if let Some(dst) = adj_a1.get_mut(a) {
                        *dst += vb * g;
                    }
                    if let Some(dst) = adj_a1.get_mut(b) {
                        *dst += va * g;
                    }
                }
            }
        }

        let mut adj_a2 = vec![SymMat3::default(); k2];
        idx = off_l2;
        for a in 0..k2 {
            let ma = a2.get(a).copied().unwrap_or_default();
            for b in a..k2 {
                let g = grad_desc.get(idx).copied().unwrap_or(0.0);
                idx += 1;
                if g == 0.0 {
                    continue;
                }
                if a == b {
                    if let Some(dst) = adj_a2.get_mut(a) {
                        dst.add_scaled(ma, 2.0 * g);
                    }
                } else {
                    let mb = a2.get(b).copied().unwrap_or_default();
                    if let Some(dst) = adj_a2.get_mut(a) {
                        dst.add_scaled(mb, g);
                    }
                    if let Some(dst) = adj_a2.get_mut(b) {
                        dst.add_scaled(ma, g);
                    }
                }
            }
        }

        // Cross invariants `v_k^T Q_k v_k` -> keep `adj_a2[k]` strictly traceless!
        for k in 0..k_cross {
            let g = grad_desc.get(off_cross + k).copied().unwrap_or(0.0);
            if g == 0.0 {
                continue;
            }
            let vk = a1.get(k).copied().unwrap_or(DVec3::ZERO);
            let qk = a2.get(k).copied().unwrap_or_default();
            if let Some(dst) = adj_a1.get_mut(k) {
                *dst += qk.mul_vec(vk) * (2.0 * g);
            }
            if let Some(dst) = adj_a2.get_mut(k) {
                dst.add_scaled_traceless_outer(vk, g);
            }
        }

        // Edge loop: accumulate direct spatial forces & neighbor `s_emb` adjoints.
        let mut fi_accum = DVec3::ZERO;
        for edge in &edges {
            let inv_r = 1.0 / edge.r;
            let s_base = edge.j * k_tot;
            let mut g_rad = 0.0_f64;
            let mut g_ang = DVec3::ZERO;

            for k in 0..k0 {
                let gw = adj_a0.get(k).copied().unwrap_or(0.0);
                let se = s_emb.get(s_base + k).copied().unwrap_or(0.0);
                let re = edge.r_emb.get(k).copied().unwrap_or(0.0);
                let dre = edge.dr_emb.get(k).copied().unwrap_or(0.0);
                g_rad += gw * dre * se;
                if let Some(dst) = adj_s_emb_acc.get_mut(s_base + k) {
                    *dst += gw * re;
                }
            }

            for k in 0..k1 {
                let ck = k0 + k;
                let adj_v = adj_a1.get(k).copied().unwrap_or(DVec3::ZERO);
                let gw = adj_v.dot(edge.u);
                let se = s_emb.get(s_base + ck).copied().unwrap_or(0.0);
                let re = edge.r_emb.get(ck).copied().unwrap_or(0.0);
                let dre = edge.dr_emb.get(ck).copied().unwrap_or(0.0);
                let w = re * se;
                g_rad += gw * dre * se;
                g_ang += (adj_v - edge.u * gw) * (w * inv_r);
                if let Some(dst) = adj_s_emb_acc.get_mut(s_base + ck) {
                    *dst += gw * re;
                }
            }

            for k in 0..k2 {
                let ck = k0 + k1 + k;
                let adj_m = adj_a2.get(k).copied().unwrap_or_default();
                let q = adj_m.mul_vec(edge.u);
                let s2 = edge.u.dot(q);
                let se = s_emb.get(s_base + ck).copied().unwrap_or(0.0);
                let re = edge.r_emb.get(ck).copied().unwrap_or(0.0);
                let dre = edge.dr_emb.get(ck).copied().unwrap_or(0.0);
                let w = re * se;
                g_rad += s2 * dre * se;
                g_ang += (q - edge.u * s2) * (2.0 * w * inv_r);
                if let Some(dst) = adj_s_emb_acc.get_mut(s_base + ck) {
                    *dst += s2 * re;
                }
            }

            let d_e_d_delta = edge.u * g_rad + g_ang;
            if let Some(fj) = forces_acc.get_mut(edge.j) {
                *fj -= d_e_d_delta;
            }
            fi_accum += d_e_d_delta;
        }
        if let Some(fi) = forces_acc.get_mut(i) {
            *fi += fi_accum;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backprop_stage1_atom(
        &self,
        i: usize,
        _positions: &[DVec3],
        sp_ids: &[usize],
        env_pairs: &[(usize, usize)],
        stage1_states: &[EnvForwardCache],
        adj_m: &[f64],
        forces_acc: &mut [DVec3],
    ) {
        let Some(&si) = sp_ids.get(i) else {
            return;
        };
        let Some(mlp) = self.env_mlps.get(si) else {
            return;
        };
        let Some(cache) = stage1_states.get(i) else {
            return;
        };
        if cache.nbrs.is_empty() {
            return;
        }

        let s = self.species.len();
        let b0 = self.env_rbf0_centers.len();
        let b1 = self.env_rbf1_centers.len();
        let b2 = self.env_rbf2_centers.len();
        let p = env_pairs.len();
        let d_env = self.env_descriptor_dim();
        let h_env = self.env_hidden_dim;
        let c_msg = self.msg_dim;
        let r_cut = self.r_cut_env;
        let inv_sig0_2 = 1.0 / (self.env_rbf0_sigma * self.env_rbf0_sigma);
        let inv_sig1_2 = 1.0 / (self.env_rbf1_sigma * self.env_rbf1_sigma);
        let inv_sig2_2 = 1.0 / (self.env_rbf2_sigma * self.env_rbf2_sigma);

        let m_base = i * c_msg;
        let mut dh1 = vec![0.0_f64; h_env];
        for c_idx in 0..c_msg {
            let gm = adj_m.get(m_base + c_idx).copied().unwrap_or(0.0);
            let m_val = cache.m.get(c_idx).copied().unwrap_or(0.0);
            let delta2 = gm * (1.0 - m_val * m_val);
            let row = c_idx * h_env;
            for r_idx in 0..h_env {
                if let Some(dst) = dh1.get_mut(r_idx) {
                    *dst += delta2 * mlp.w2.get(row + r_idx).copied().unwrap_or(0.0);
                }
            }
        }
        for r_idx in 0..h_env {
            let h_val = cache.h1.get(r_idx).copied().unwrap_or(0.0);
            if let Some(dst) = dh1.get_mut(r_idx) {
                *dst *= 1.0 - h_val * h_val;
            }
        }

        let mut grad_desc = vec![0.0_f64; d_env];
        for r_idx in 0..h_env {
            let d1 = dh1.get(r_idx).copied().unwrap_or(0.0);
            let row = r_idx * d_env;
            for k in 0..d_env {
                if let Some(dst) = grad_desc.get_mut(k) {
                    *dst += d1 * mlp.w1.get(row + k).copied().unwrap_or(0.0);
                }
            }
        }
        for k in 0..d_env {
            let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
            if let Some(dst) = grad_desc.get_mut(k) {
                *dst *= inv_std;
            }
        }

        let offset1 = s * b0;
        let offset2 = offset1 + p * b1;

        let mut adj_a1 = vec![DVec3::ZERO; s * b1];
        let mut adj_a2 = vec![SymMat3::default(); s * b2];

        for (p_idx, &(sa, sb)) in env_pairs.iter().enumerate() {
            for b in 0..b1 {
                let g = grad_desc
                    .get(offset1 + p_idx * b1 + b)
                    .copied()
                    .unwrap_or(0.0);
                if g == 0.0 {
                    continue;
                }
                if sa == sb {
                    let va = cache.a1.get(sa * b1 + b).copied().unwrap_or(DVec3::ZERO);
                    if let Some(dst) = adj_a1.get_mut(sa * b1 + b) {
                        *dst += va * (2.0 * g);
                    }
                } else {
                    let va = cache.a1.get(sa * b1 + b).copied().unwrap_or(DVec3::ZERO);
                    let vb = cache.a1.get(sb * b1 + b).copied().unwrap_or(DVec3::ZERO);
                    if let Some(dst) = adj_a1.get_mut(sa * b1 + b) {
                        *dst += vb * g;
                    }
                    if let Some(dst) = adj_a1.get_mut(sb * b1 + b) {
                        *dst += va * g;
                    }
                }
            }
            for b in 0..b2 {
                let g = grad_desc
                    .get(offset2 + p_idx * b2 + b)
                    .copied()
                    .unwrap_or(0.0);
                if g == 0.0 {
                    continue;
                }
                if sa == sb {
                    let ma = cache.a2.get(sa * b2 + b).copied().unwrap_or_default();
                    if let Some(dst) = adj_a2.get_mut(sa * b2 + b) {
                        dst.add_scaled(ma, 2.0 * g);
                    }
                } else {
                    let ma = cache.a2.get(sa * b2 + b).copied().unwrap_or_default();
                    let mb = cache.a2.get(sb * b2 + b).copied().unwrap_or_default();
                    if let Some(dst) = adj_a2.get_mut(sa * b2 + b) {
                        dst.add_scaled(mb, g);
                    }
                    if let Some(dst) = adj_a2.get_mut(sb * b2 + b) {
                        dst.add_scaled(ma, g);
                    }
                }
            }
        }

        let mut fi_accum = DVec3::ZERO;
        for &(j, sj, delta, r) in &cache.nbrs {
            let inv_r = 1.0 / r;
            let u = delta * inv_r;
            let (fc, dfc_dr) = quintic_cutoff(r, r_cut);
            let mut g_rad = 0.0_f64;
            let mut g_ang = DVec3::ZERO;

            for (b, &mu) in self.env_rbf0_centers.iter().enumerate() {
                let g = grad_desc.get(sj * b0 + b).copied().unwrap_or(0.0);
                let (_, dval) = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                g_rad += g * dval;
            }
            for (b, &mu) in self.env_rbf1_centers.iter().enumerate() {
                let adj_v = adj_a1.get(sj * b1 + b).copied().unwrap_or(DVec3::ZERO);
                let (val, dval) = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                let dot = adj_v.dot(u);
                g_rad += dot * dval;
                g_ang += (adj_v - u * dot) * (val * inv_r);
            }
            for (b, &mu) in self.env_rbf2_centers.iter().enumerate() {
                let adj_m = adj_a2.get(sj * b2 + b).copied().unwrap_or_default();
                let (val, dval) = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                let q = adj_m.mul_vec(u);
                let s2 = u.dot(q);
                g_rad += s2 * dval;
                g_ang += (q - u * s2) * (2.0 * val * inv_r);
            }

            let d_e_d_delta = u * g_rad + g_ang;
            if let Some(fj) = forces_acc.get_mut(j) {
                *fj -= d_e_d_delta;
            }
            fi_accum += d_e_d_delta;
        }
        if let Some(fi) = forces_acc.get_mut(i) {
            *fi += fi_accum;
        }
    }

    // -------------------------------------------------------------------------
    // Serialization (`EREACT01` compact mixed f16/f32 binary & JSON)
    // -------------------------------------------------------------------------

    /// Parses and validates the bundled `{C, H, Ge}` offline reactive mechanosynthesis specialist v2
    /// (distilled from spin-unrestricted `UKS wB97M-D3(BJ)/def2-SVP` hybrid DFT + Δ-distilled ORB-v3).
    ///
    /// Available on both native desktop and `wasm32` targets without filesystem, Python, CUDA, or
    /// LAMMPS dependencies.
    #[cfg(feature = "bundled-reactive-mechanosynth")]
    pub fn bundled_mechanosynth_chge_v2() -> Result<Self, ReactivePotentialError> {
        Self::from_ereact_bytes(BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V2_EREACT)
    }

    /// Returns a process-cached [`Arc`] handle to the bundled `{C, H, Ge}` reactive specialist v2.
    #[cfg(feature = "bundled-reactive-mechanosynth")]
    pub fn cached_bundled_mechanosynth_chge_v2() -> Result<Arc<Self>, ReactivePotentialError> {
        static CACHED: OnceLock<Result<Arc<ReactiveAcePotential>, String>> = OnceLock::new();
        let entry = CACHED.get_or_init(|| {
            Self::bundled_mechanosynth_chge_v2()
                .map(Arc::new)
                .map_err(|e| e.to_string())
        });
        match entry {
            Ok(arc) => Ok(Arc::clone(arc)),
            Err(msg) => Err(ReactivePotentialError::InvalidModel(msg.clone())),
        }
    }

    /// Compatibility alias for [`Self::bundled_mechanosynth_chge_v2`].
    #[cfg(feature = "bundled-reactive-mechanosynth")]
    pub fn bundled_mechanosynth_chge_v1() -> Result<Self, ReactivePotentialError> {
        Self::bundled_mechanosynth_chge_v2()
    }

    /// Compatibility alias for [`Self::cached_bundled_mechanosynth_chge_v2`].
    #[cfg(feature = "bundled-reactive-mechanosynth")]
    pub fn cached_bundled_mechanosynth_chge_v1() -> Result<Arc<Self>, ReactivePotentialError> {
        Self::cached_bundled_mechanosynth_chge_v2()
    }

    /// Loads a custom `.ereact`/`.json` reactive specialist from `path`, or returns the bundled
    /// `{C, H, Ge}` specialist when `path` is `None`.
    pub fn load_or_bundled(path: Option<&Path>) -> Result<Arc<Self>, ReactivePotentialError> {
        if let Some(p) = path {
            return Self::from_file(p).map(Arc::new);
        }
        #[cfg(feature = "bundled-reactive-mechanosynth")]
        {
            Self::cached_bundled_mechanosynth_chge_v2()
        }
        #[cfg(not(feature = "bundled-reactive-mechanosynth"))]
        {
            Err(ReactivePotentialError::InvalidModel(
                "Bundled offline reactive neural weights were compiled out (`--no-default-features`). \
                 Provide a custom `.ereact` weight file or choose Local LAMMPS AIREBO / Localhost MLIP Server."
                    .to_owned(),
            ))
        }
    }

    /// Loads and validates a [`ReactiveAcePotential`] from disk, auto-detecting compact
    /// `.ereact` binary packs (`EREACT01`) and JSON files.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ReactivePotentialError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parses and validates a [`ReactiveAcePotential`] from raw bytes (`.ereact` or UTF-8 JSON).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ReactivePotentialError> {
        if bytes.starts_with(EREACT_MAGIC) {
            Self::from_ereact_bytes(bytes)
        } else {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                ReactivePotentialError::InvalidModel(format!(
                    "reactive potential file is neither EREACT01 binary nor valid UTF-8 JSON: {e}"
                ))
            })?;
            Self::from_json_str(text)
        }
    }

    /// Parses and validates a serialized JSON [`ReactiveAcePotential`].
    pub fn from_json_str(json: &str) -> Result<Self, ReactivePotentialError> {
        let pot: Self = serde_json::from_str(json)?;
        pot.validate()?;
        Ok(pot)
    }

    /// Encodes this potential into a compact `EREACT01` binary weight pack.
    ///
    /// When `mixed_f16` is `true`, weight matrices (`w1`, `w2`, `w_out`, `w_rad`, `w_msg`) are
    /// quantized to IEEE-754 `f16` while `e0`, `pair_weights`, `b_msg`, biases, and
    /// standardization vectors stay in `f32`.
    pub fn to_ereact_bytes(&self, mixed_f16: bool) -> Result<Vec<u8>, ReactivePotentialError> {
        self.validate()?;
        let header = BinaryReactiveHeader {
            metadata: self.metadata.clone(),
            species: self.species.clone(),
            r_zbl: self.r_zbl,
            r_cut_pair: self.r_cut_pair,
            pair_rbf_centers: self.pair_rbf_centers.clone(),
            pair_rbf_sigma: self.pair_rbf_sigma,
            r_cut_env: self.r_cut_env,
            env_rbf0_centers: self.env_rbf0_centers.clone(),
            env_rbf0_sigma: self.env_rbf0_sigma,
            env_rbf1_centers: self.env_rbf1_centers.clone(),
            env_rbf1_sigma: self.env_rbf1_sigma,
            env_rbf2_centers: self.env_rbf2_centers.clone(),
            env_rbf2_sigma: self.env_rbf2_sigma,
            env_hidden_dim: self.env_hidden_dim,
            msg_dim: self.msg_dim,
            r_cut: self.r_cut,
            rbf_centers: self.rbf_centers.clone(),
            rbf_sigma: self.rbf_sigma,
            k0: self.k0,
            k1: self.k1,
            k2: self.k2,
            hidden_dim: self.hidden_dim,
            weight_dtype: if mixed_f16 {
                "f16".to_owned()
            } else {
                "f32".to_owned()
            },
            ood_guard: self.ood_guard.as_ref().map(|g| g.header.clone()),
        };
        let hdr_json = serde_json::to_vec(&header)?;
        let mut out = Vec::with_capacity(12 + hdr_json.len() + self.parameter_count() * 2 + 4096);
        eutactic_core::binary_codec::write_envelope_header(&mut out, EREACT_MAGIC, &hdr_json)
            .map_err(|e| ReactivePotentialError::InvalidModel(e.to_string()))?;

        use eutactic_core::binary_codec::{
            append_f32_from_f64_slice, append_weights_from_f64_slice,
        };
        append_f32_from_f64_slice(&mut out, &self.atomic_e0);
        append_f32_from_f64_slice(&mut out, &self.pair_weights);

        for m in &self.env_mlps {
            append_f32_from_f64_slice(&mut out, &m.feat_mean);
            append_f32_from_f64_slice(&mut out, &m.feat_inv_std);
            append_f32_from_f64_slice(&mut out, &m.b1);
            append_f32_from_f64_slice(&mut out, &m.b2);
            append_weights_from_f64_slice(&mut out, &m.w1, mixed_f16, true);
            append_weights_from_f64_slice(&mut out, &m.w2, mixed_f16, true);
        }

        for wr in &self.w_rad {
            append_weights_from_f64_slice(&mut out, wr, mixed_f16, true);
        }
        for wm in &self.w_msg {
            append_weights_from_f64_slice(&mut out, wm, mixed_f16, true);
        }
        for bm in &self.b_msg {
            append_f32_from_f64_slice(&mut out, bm);
        }

        for m in &self.energy_mlps {
            append_f32_from_f64_slice(&mut out, &m.feat_mean);
            append_f32_from_f64_slice(&mut out, &m.feat_inv_std);
            append_f32_from_f64_slice(&mut out, &m.b1);
            append_f32_from_f64_slice(&mut out, &m.b2);
            append_f32_from_f64_slice(&mut out, &[m.b_out]);
            append_weights_from_f64_slice(&mut out, &m.w1, mixed_f16, true);
            append_weights_from_f64_slice(&mut out, &m.w2, mixed_f16, true);
            append_weights_from_f64_slice(&mut out, &m.w_out, mixed_f16, true);
        }

        if let Some(ref ood) = self.ood_guard {
            for st in &ood.species {
                append_f32_from_f64_slice(&mut out, &st.mean);
                append_f32_from_f64_slice(&mut out, &st.inv_eigvals);
                append_f32_from_f64_slice(
                    &mut out,
                    &[st.inv_residual_var, st.median_dist, st.p999_dist],
                );
                append_weights_from_f64_slice(&mut out, &st.basis, mixed_f16, true);
            }
        }

        Ok(out)
    }

    /// Decodes and validates a compact `EREACT01` binary weight pack.
    pub fn from_ereact_bytes(bytes: &[u8]) -> Result<Self, ReactivePotentialError> {
        let map_codec = |e: eutactic_core::binary_codec::BinaryCodecError| {
            ReactivePotentialError::InvalidModel(e.to_string())
        };
        let (hdr_slice, mut reader) =
            eutactic_core::binary_codec::split_envelope(bytes, EREACT_MAGIC).map_err(map_codec)?;
        let hdr: BinaryReactiveHeader = serde_json::from_slice(hdr_slice)?;
        let use_f16 = match hdr.weight_dtype.as_str() {
            "f16" => true,
            "f32" => false,
            other => {
                return Err(ReactivePotentialError::InvalidModel(format!(
                    "unsupported EREACT01 weight_dtype '{other}'"
                )));
            }
        };

        let s = hdr.species.len();
        let p = s * (s + 1) / 2;
        let d_env = s * hdr.env_rbf0_centers.len()
            + p * hdr.env_rbf1_centers.len()
            + p * hdr.env_rbf2_centers.len();
        let h_env = hdr.env_hidden_dim;
        let c_msg = hdr.msg_dim;
        let k_tot = hdr.k0 + hdr.k1 + hdr.k2;
        let b2 = hdr.rbf_centers.len();
        let k_cross = hdr.k1.min(hdr.k2);
        let d2 = hdr.k0 + hdr.k1 * (hdr.k1 + 1) / 2 + hdr.k2 * (hdr.k2 + 1) / 2 + k_cross + c_msg;
        let h2 = hdr.hidden_dim;

        let atomic_e0 = reader.read_f32_as_f64_vec(s).map_err(map_codec)?;
        let pair_weights = reader
            .read_f32_as_f64_vec(p * hdr.pair_rbf_centers.len())
            .map_err(map_codec)?;

        let mut env_mlps = Vec::with_capacity(s);
        for _ in 0..s {
            let feat_mean = reader.read_f32_as_f64_vec(d_env).map_err(map_codec)?;
            let feat_inv_std = reader.read_f32_as_f64_vec(d_env).map_err(map_codec)?;
            let b1 = reader.read_f32_as_f64_vec(h_env).map_err(map_codec)?;
            let b2_vec = reader.read_f32_as_f64_vec(c_msg).map_err(map_codec)?;
            let w1 = reader
                .read_weights_f64(h_env * d_env, use_f16)
                .map_err(map_codec)?;
            let w2 = reader
                .read_weights_f64(c_msg * h_env, use_f16)
                .map_err(map_codec)?;
            env_mlps.push(EnvEncoderMlp {
                feat_mean,
                feat_inv_std,
                w1,
                b1,
                w2,
                b2: b2_vec,
            });
        }

        let mut w_rad = Vec::with_capacity(s);
        for _ in 0..s {
            w_rad.push(
                reader
                    .read_weights_f64(k_tot * b2, use_f16)
                    .map_err(map_codec)?,
            );
        }
        let mut w_msg = Vec::with_capacity(s);
        for _ in 0..s {
            w_msg.push(
                reader
                    .read_weights_f64(k_tot * c_msg, use_f16)
                    .map_err(map_codec)?,
            );
        }
        let mut b_msg = Vec::with_capacity(s);
        for _ in 0..s {
            b_msg.push(reader.read_f32_as_f64_vec(k_tot).map_err(map_codec)?);
        }

        let mut energy_mlps = Vec::with_capacity(s);
        for _ in 0..s {
            let feat_mean = reader.read_f32_as_f64_vec(d2).map_err(map_codec)?;
            let feat_inv_std = reader.read_f32_as_f64_vec(d2).map_err(map_codec)?;
            let b1 = reader.read_f32_as_f64_vec(h2).map_err(map_codec)?;
            let b2_vec = reader.read_f32_as_f64_vec(h2).map_err(map_codec)?;
            let b_out_vec = reader.read_f32_as_f64_vec(1).map_err(map_codec)?;
            let b_out = b_out_vec.first().copied().unwrap_or(0.0);
            let w1 = reader
                .read_weights_f64(h2 * d2, use_f16)
                .map_err(map_codec)?;
            let w2 = reader
                .read_weights_f64(h2 * h2, use_f16)
                .map_err(map_codec)?;
            let w_out = reader.read_weights_f64(h2, use_f16).map_err(map_codec)?;
            energy_mlps.push(ReactiveEnergyMlp {
                feat_mean,
                feat_inv_std,
                w1,
                b1,
                w2,
                b2: b2_vec,
                w_out,
                b_out,
            });
        }

        let ood_guard = if let Some(ood_hdr) = hdr.ood_guard {
            let r = ood_hdr.rank;
            let mut sp_stats = Vec::with_capacity(s);
            for _ in 0..s {
                let mean = reader.read_f32_as_f64_vec(d2).map_err(map_codec)?;
                let inv_eigvals = reader.read_f32_as_f64_vec(r).map_err(map_codec)?;
                let scalars = reader.read_f32_as_f64_vec(3).map_err(map_codec)?;
                let inv_residual_var = scalars.first().copied().unwrap_or(0.0);
                let median_dist = scalars.get(1).copied().unwrap_or(1.0);
                let p999_dist = scalars.get(2).copied().unwrap_or(1.0);
                let basis = reader
                    .read_weights_f64(r * d2, use_f16)
                    .map_err(map_codec)?;
                sp_stats.push(SpeciesOodStats {
                    mean,
                    inv_eigvals,
                    inv_residual_var,
                    median_dist,
                    p999_dist,
                    basis,
                });
            }
            Some(ReactiveOodGuard {
                header: ood_hdr,
                species: sp_stats,
            })
        } else {
            None
        };

        reader.ensure_exhausted().map_err(map_codec)?;

        let pot = Self {
            metadata: hdr.metadata,
            species: hdr.species,
            r_zbl: hdr.r_zbl,
            atomic_e0,
            r_cut_pair: hdr.r_cut_pair,
            pair_rbf_centers: hdr.pair_rbf_centers,
            pair_rbf_sigma: hdr.pair_rbf_sigma,
            pair_weights,
            r_cut_env: hdr.r_cut_env,
            env_rbf0_centers: hdr.env_rbf0_centers,
            env_rbf0_sigma: hdr.env_rbf0_sigma,
            env_rbf1_centers: hdr.env_rbf1_centers,
            env_rbf1_sigma: hdr.env_rbf1_sigma,
            env_rbf2_centers: hdr.env_rbf2_centers,
            env_rbf2_sigma: hdr.env_rbf2_sigma,
            env_hidden_dim: hdr.env_hidden_dim,
            msg_dim: hdr.msg_dim,
            env_mlps,
            r_cut: hdr.r_cut,
            rbf_centers: hdr.rbf_centers,
            rbf_sigma: hdr.rbf_sigma,
            k0: hdr.k0,
            k1: hdr.k1,
            k2: hdr.k2,
            w_rad,
            w_msg,
            b_msg,
            hidden_dim: hdr.hidden_dim,
            energy_mlps,
            ood_guard,
        };
        pot.validate()?;
        Ok(pot)
    }
}

impl MlipEvaluator for ReactiveAcePotential {
    fn evaluate(&self, req: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError> {
        let mut elements = Vec::with_capacity(req.elements.len());
        for sym in &req.elements {
            let elem = Element::from_symbol(sym)
                .ok_or_else(|| MlipError::Evaluator(format!("Unknown element symbol '{sym}'.")))?;
            elements.push(elem);
        }
        let positions: Vec<DVec3> = req
            .positions_angstrom
            .iter()
            .map(|p| DVec3::new(p[0], p[1], p[2]))
            .collect();
        let eval = self
            .evaluate(&positions, &elements)
            .map_err(|e| MlipError::Evaluator(e.to_string()))?;
        let ood_summary = self.ood_guard.as_ref().map(|_| {
            ReactiveOodSummary::from_single_eval(
                eval.ood_status,
                eval.ood_score,
                eval.ood_atom_count,
                eval.worst_ood_atom,
            )
        });
        Ok(MlipEvaluateResponse {
            energy_ev: eval.total_energy_ev,
            forces_ev_per_angstrom: eval.forces.iter().map(|f| [f.x, f.y, f.z]).collect(),
            model_name: Some(self.metadata.name.clone()),
            stress_ev_per_a3: None,
            ood_summary,
        })
    }

    fn model_label(&self) -> String {
        self.metadata.name.clone()
    }
}

impl MlipEvaluator for Arc<ReactiveAcePotential> {
    fn evaluate(&self, req: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError> {
        <ReactiveAcePotential as MlipEvaluator>::evaluate(self.as_ref(), req)
    }

    fn model_label(&self) -> String {
        self.as_ref().model_label()
    }
}

/// Cached Stage-1 forward state per atom needed for exact Stage-1 reverse-mode forces.
struct EnvForwardCache {
    nbrs: Vec<(usize, usize, DVec3, f64)>,
    a1: Vec<DVec3>,
    a2: Vec<SymMat3>,
    h1: Vec<f64>,
    m: Vec<f64>,
}

fn build_species_pairs(s: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(s * (s + 1) / 2);
    for sa in 0..s {
        for sb in sa..s {
            pairs.push((sa, sb));
        }
    }
    pairs
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryReactiveHeader {
    metadata: ReactivePotentialMetadata,
    species: Vec<Element>,
    r_zbl: f64,
    r_cut_pair: f64,
    pair_rbf_centers: Vec<f64>,
    pair_rbf_sigma: f64,
    r_cut_env: f64,
    env_rbf0_centers: Vec<f64>,
    env_rbf0_sigma: f64,
    env_rbf1_centers: Vec<f64>,
    env_rbf1_sigma: f64,
    env_rbf2_centers: Vec<f64>,
    env_rbf2_sigma: f64,
    env_hidden_dim: usize,
    msg_dim: usize,
    r_cut: f64,
    rbf_centers: Vec<f64>,
    rbf_sigma: f64,
    k0: usize,
    k1: usize,
    k2: usize,
    hidden_dim: usize,
    weight_dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ood_guard: Option<ReactiveOodHeader>,
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use glam::DMat3;

    fn make_synthetic_reactive_potential(seed: u64) -> ReactiveAcePotential {
        let mut st = seed;
        let mut next_w = |scale: f64| -> f64 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((st >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        };

        let species = vec![Element::C, Element::H, Element::Ge];
        let s = species.len();
        let p = s * (s + 1) / 2;

        let pair_rbf_centers: Vec<f64> = (0..8).map(|i| 0.8 + (i as f64) * 0.55).collect();
        let env_rbf0_centers: Vec<f64> = (0..6).map(|i| 0.9 + (i as f64) * 0.38).collect();
        let env_rbf1_centers: Vec<f64> = (0..3).map(|i| 1.0 + (i as f64) * 0.70).collect();
        let env_rbf2_centers: Vec<f64> = (0..3).map(|i| 1.0 + (i as f64) * 0.70).collect();
        let env_hidden_dim = 12;
        let msg_dim = 5;
        let d_env =
            s * env_rbf0_centers.len() + p * env_rbf1_centers.len() + p * env_rbf2_centers.len();

        let rbf_centers: Vec<f64> = (0..8).map(|i| 0.8 + (i as f64) * 0.52).collect();
        let k0 = 6;
        let k1 = 5;
        let k2 = 4;
        let k_tot = k0 + k1 + k2;
        let d2 = k0 + k1 * (k1 + 1) / 2 + k2 * (k2 + 1) / 2 + k1.min(k2) + msg_dim;
        let hidden_dim = 16;

        let atomic_e0 = vec![-7.5, -3.2, -4.1];
        let pair_weights = (0..(p * pair_rbf_centers.len()))
            .map(|_| next_w(0.35))
            .collect();

        let env_mlps = (0..s)
            .map(|_| EnvEncoderMlp {
                feat_mean: (0..d_env).map(|_| next_w(0.2)).collect(),
                feat_inv_std: (0..d_env).map(|_| 0.7 + next_w(0.2).abs()).collect(),
                w1: (0..(env_hidden_dim * d_env)).map(|_| next_w(0.3)).collect(),
                b1: (0..env_hidden_dim).map(|_| next_w(0.1)).collect(),
                w2: (0..(msg_dim * env_hidden_dim))
                    .map(|_| next_w(0.3))
                    .collect(),
                b2: (0..msg_dim).map(|_| next_w(0.1)).collect(),
            })
            .collect();

        let w_rad = (0..s)
            .map(|_| {
                (0..(k_tot * rbf_centers.len()))
                    .map(|_| next_w(0.35))
                    .collect()
            })
            .collect();
        let w_msg = (0..s)
            .map(|_| (0..(k_tot * msg_dim)).map(|_| next_w(0.35)).collect())
            .collect();
        let b_msg = (0..s)
            .map(|_| (0..k_tot).map(|_| next_w(0.35)).collect())
            .collect();

        let energy_mlps = (0..s)
            .map(|_| ReactiveEnergyMlp {
                feat_mean: (0..d2).map(|_| next_w(0.2)).collect(),
                feat_inv_std: (0..d2).map(|_| 0.7 + next_w(0.2).abs()).collect(),
                w1: (0..(hidden_dim * d2)).map(|_| next_w(0.25)).collect(),
                b1: (0..hidden_dim).map(|_| next_w(0.1)).collect(),
                w2: (0..(hidden_dim * hidden_dim))
                    .map(|_| next_w(0.25))
                    .collect(),
                b2: (0..hidden_dim).map(|_| next_w(0.1)).collect(),
                w_out: (0..hidden_dim).map(|_| next_w(0.3)).collect(),
                b_out: next_w(0.5),
            })
            .collect();

        let pot = ReactiveAcePotential {
            metadata: ReactivePotentialMetadata {
                schema_version: REACTIVE_NN_SCHEMA_VERSION,
                name: "synthetic-reactive-chge-test".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                teacher: "unit-test".to_owned(),
                notes: "exact adjoint & symmetry verification".to_owned(),
            },
            species,
            r_zbl: 2.4,
            atomic_e0,
            r_cut_pair: 5.5,
            pair_rbf_centers,
            pair_rbf_sigma: 0.45,
            pair_weights,
            r_cut_env: 3.2,
            env_rbf0_centers,
            env_rbf0_sigma: 0.40,
            env_rbf1_centers,
            env_rbf1_sigma: 0.50,
            env_rbf2_centers,
            env_rbf2_sigma: 0.50,
            env_hidden_dim,
            msg_dim,
            env_mlps,
            r_cut: 5.0,
            rbf_centers,
            rbf_sigma: 0.45,
            k0,
            k1,
            k2,
            w_rad,
            w_msg,
            b_msg,
            hidden_dim,
            energy_mlps,
            ood_guard: None,
        };
        pot.validate().expect("valid synthetic potential");
        pot
    }

    fn test_chge_cluster() -> (Vec<DVec3>, Vec<Element>) {
        let positions = vec![
            DVec3::new(0.00, 0.00, 0.00),
            DVec3::new(1.42, 0.15, -0.08),
            DVec3::new(-0.55, 1.38, 0.42),
            DVec3::new(0.68, -0.42, 1.88),
            DVec3::new(1.95, 0.85, 1.15),
            DVec3::new(-1.12, -0.65, 0.72),
            DVec3::new(0.25, 0.92, -1.18),
            DVec3::new(2.75, -0.35, 0.60),
            DVec3::new(-0.30, 2.25, 1.70),
            DVec3::new(1.10, -1.75, 2.45),
        ];
        let elements = vec![
            Element::C,
            Element::C,
            Element::C,
            Element::Ge,
            Element::H,
            Element::H,
            Element::H,
            Element::Ge,
            Element::C,
            Element::H,
        ];
        (positions, elements)
    }

    #[test]
    fn zbl_pair_derivative_matches_central_finite_difference() {
        let eps = 1e-6;
        for (za, zb) in [(6, 6), (6, 1), (32, 6), (32, 1), (32, 32)] {
            for r in [0.65, 1.09, 1.54, 1.96, 2.25] {
                let (_, dv) = evaluate_zbl_pair(za, zb, r, 2.4);
                let (vp, _) = evaluate_zbl_pair(za, zb, r + eps, 2.4);
                let (vm, _) = evaluate_zbl_pair(za, zb, r - eps, 2.4);
                let fd = (vp - vm) / (2.0 * eps);
                assert!(
                    (dv - fd).abs() < 1e-6,
                    "ZBL derivative mismatch for ({za},{zb}) r={r}: analytic={dv}, fd={fd}"
                );
                assert!(dv < 0.0, "ZBL must be strictly repulsive inside cutoff");
            }
        }
    }

    #[test]
    fn analytical_forces_match_central_finite_differences_to_machine_precision() {
        let pot = make_synthetic_reactive_potential(42);
        let (positions, elements) = test_chge_cluster();
        let eval = pot.evaluate(&positions, &elements).expect("eval");

        let eps = 1e-6;
        let mut max_err = 0.0_f64;
        for i in 0..positions.len() {
            for axis in 0..3 {
                let mut p_plus = positions.clone();
                let mut p_minus = positions.clone();
                p_plus[i][axis] += eps;
                p_minus[i][axis] -= eps;
                let e_plus = pot
                    .evaluate(&p_plus, &elements)
                    .expect("plus")
                    .total_energy_ev;
                let e_minus = pot
                    .evaluate(&p_minus, &elements)
                    .expect("minus")
                    .total_energy_ev;
                let f_fd = -(e_plus - e_minus) / (2.0 * eps);
                let f_an = eval.forces[i][axis];
                max_err = max_err.max((f_an - f_fd).abs());
            }
        }
        assert!(
            max_err < 1e-7,
            "Analytical vs central FD force mismatch: max_err = {max_err:.3e} eV/Å"
        );
    }

    #[test]
    fn exact_o3_equivariance_translation_newton3_and_permutation_invariance() {
        let pot = make_synthetic_reactive_potential(1337);
        let (positions, elements) = test_chge_cluster();
        let base = pot.evaluate(&positions, &elements).expect("base");

        // Newton's 3rd law: sum of forces == 0.
        let f_sum: DVec3 = base.forces.iter().copied().sum();
        assert!(
            f_sum.length() < 1e-11,
            "Newton's 3rd law violated: |ΣF| = {:.3e}",
            f_sum.length()
        );

        // Arbitrary proper rotation + translation.
        let rot = DMat3::from_euler(glam::EulerRot::ZYX, 0.73, -1.12, 0.41);
        let shift = DVec3::new(13.4, -7.2, 4.9);
        let pos_rot: Vec<DVec3> = positions.iter().map(|&p| rot * p + shift).collect();
        let ev_rot = pot.evaluate(&pos_rot, &elements).expect("rot");
        assert!(
            (ev_rot.total_energy_ev - base.total_energy_ev).abs() < 1e-11,
            "Energy not rotation/translation invariant"
        );
        for (fa, fb) in base.forces.iter().zip(ev_rot.forces.iter()) {
            assert!(
                (rot * *fa - *fb).length() < 1e-11,
                "Forces not SO(3) equivariant"
            );
        }

        // Improper reflection (det Q = -1) -> full O(3) invariance!
        let refl = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)) * rot;
        let pos_refl: Vec<DVec3> = positions.iter().map(|&p| refl * p).collect();
        let ev_refl = pot.evaluate(&pos_refl, &elements).expect("refl");
        assert!(
            (ev_refl.total_energy_ev - base.total_energy_ev).abs() < 1e-11,
            "Energy not reflection invariant"
        );
        for (fa, fb) in base.forces.iter().zip(ev_refl.forces.iter()) {
            assert!(
                (refl * *fa - *fb).length() < 1e-11,
                "Forces not O(3) equivariant under reflection"
            );
        }

        // Atom-index permutation invariance.
        let perm = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4];
        let p_perm: Vec<DVec3> = perm.iter().map(|&k| positions[k]).collect();
        let e_perm: Vec<Element> = perm.iter().map(|&k| elements[k]).collect();
        let ev_perm = pot.evaluate(&p_perm, &e_perm).expect("perm");
        assert!((ev_perm.total_energy_ev - base.total_energy_ev).abs() < 1e-11);
        for (new_i, &old_i) in perm.iter().enumerate() {
            assert!((ev_perm.forces[new_i] - base.forces[old_i]).length() < 1e-11);
        }
    }

    #[test]
    fn ereact_binary_codec_roundtrips_f32_and_f16_and_mlip_evaluator_matches() {
        let pot = make_synthetic_reactive_potential(2026);
        let (positions, elements) = test_chge_cluster();
        let base = pot.evaluate(&positions, &elements).expect("base");

        // Exact f32 binary round-trip.
        let bytes_f32 = pot.to_ereact_bytes(false).expect("encode f32");
        let dec_f32 = ReactiveAcePotential::from_bytes(&bytes_f32).expect("decode f32");
        let ev_f32 = dec_f32.evaluate(&positions, &elements).expect("eval f32");
        assert!((ev_f32.total_energy_ev - base.total_energy_ev).abs() < 1e-5);
        for (fa, fb) in base.forces.iter().zip(ev_f32.forces.iter()) {
            assert!((*fa - *fb).length() < 1e-5);
        }

        // Compact mixed f16/f32 binary round-trip.
        let bytes_f16 = pot.to_ereact_bytes(true).expect("encode f16");
        assert!(bytes_f16.len() < bytes_f32.len());
        let dec_f16 = ReactiveAcePotential::from_bytes(&bytes_f16).expect("decode f16");
        let ev_f16 = dec_f16.evaluate(&positions, &elements).expect("eval f16");
        assert!((ev_f16.total_energy_ev - base.total_energy_ev).abs() < 1e-2);

        // MlipEvaluator trait parity.
        let req = MlipEvaluateRequest::from_subbox(&elements, &positions, 10.0);
        let resp = MlipEvaluator::evaluate(&pot, &req).expect("mlip eval");
        assert!((resp.energy_ev - base.total_energy_ev).abs() < 1e-12);
        assert_eq!(resp.forces_ev_per_angstrom.len(), positions.len());
    }

    #[cfg(feature = "bundled-reactive-mechanosynth")]
    #[test]
    fn bundled_reactive_mechanosynth_chge_v2_validates_and_matches_fd() {
        let pot_arc = ReactiveAcePotential::cached_bundled_mechanosynth_chge_v2()
            .expect("bundled reactive pack");
        let pot = pot_arc.as_ref();
        assert_eq!(pot.metadata.name, "reactive-mechanosynth-chge-v2");
        assert_eq!(pot.species, vec![Element::C, Element::H, Element::Ge]);
        assert!(pot.parameter_count() > 50_000);
        let (positions, elements) = test_chge_cluster();
        let eval = pot.evaluate(&positions, &elements).expect("eval bundled");
        assert!(eval.total_energy_ev.is_finite());
        let f_sum: DVec3 = eval.forces.iter().copied().sum();
        assert!(f_sum.length() < 1e-10);
        let eps = 1e-6;
        for i in [0, 3, 4] {
            for ax in 0..3 {
                let mut pp = positions.clone();
                let mut pm = positions.clone();
                pp[i][ax] += eps;
                pm[i][ax] -= eps;
                let ep = pot.evaluate(&pp, &elements).expect("p").total_energy_ev;
                let em = pot.evaluate(&pm, &elements).expect("m").total_energy_ev;
                let fd = -(ep - em) / (2.0 * eps);
                assert!((eval.forces[i][ax] - fd).abs() < 1e-5);
            }
        }
    }

    #[cfg(feature = "bundled-reactive-mechanosynth")]
    #[test]
    fn bundled_reactive_ood_guard_is_o3_invariant_and_flags_adversarial_structures() {
        let pot_arc = ReactiveAcePotential::cached_bundled_mechanosynth_chge_v2()
            .expect("bundled reactive pack");
        let pot = pot_arc.as_ref();
        let guard = pot
            .ood_guard
            .as_ref()
            .expect("bundled v2 pack must embed Spectral Mahalanobis OOD guard");
        assert_eq!(guard.header.rank, 8);
        assert_eq!(guard.species.len(), 3);

        // Verify binary round-trip preserves the OOD guard bit-for-bit in f16.
        let reencoded = pot.to_ereact_bytes(true).expect("re-encode f16 with ood");
        let decoded = ReactiveAcePotential::from_ereact_bytes(&reencoded).expect("decode ood");
        assert_eq!(decoded.ood_guard, pot.ood_guard);

        // 1) In-domain C3v H-Ge(CH3)3 H-donation tooltip: must stay InDomain and O(3)/perm-invariant.
        let sin_t = 8.0_f64.sqrt() / 3.0;
        let cos_t = 1.0 / 3.0;
        let mut geh3_el = vec![Element::H, Element::Ge];
        let mut geh3_pos = vec![DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.0, 0.0, 1.53)];
        for leg_k in 0..3 {
            let la = (leg_k as f64) * std::f64::consts::TAU / 3.0;
            let ug = DVec3::new(sin_t * la.cos(), sin_t * la.sin(), cos_t);
            let ap = DVec3::new(0.0, 0.0, 1.53) + ug * 1.95;
            geh3_el.push(Element::C);
            geh3_pos.push(ap);
            let p1 = DVec3::new(-cos_t * la.cos(), -cos_t * la.sin(), sin_t);
            let p2 = DVec3::new(-la.sin(), la.cos(), 0.0);
            for k in 0..3 {
                let a = (k as f64) * std::f64::consts::TAU / 3.0 + std::f64::consts::FRAC_PI_3;
                let uch = ug * cos_t + (p1 * a.cos() + p2 * a.sin()) * sin_t;
                geh3_el.push(Element::H);
                geh3_pos.push(ap + uch * 1.09);
            }
        }
        let ev_in = pot.evaluate(&geh3_pos, &geh3_el).expect("eval H-Ge(CH3)3");
        assert!(
            !ev_in.ood_status.is_out_of_domain(),
            "C3v H-Ge(CH3)3 tooltip must not trigger OutOfDomain (got {:?}, score {:.3})",
            ev_in.ood_status,
            ev_in.ood_score
        );
        assert!(ev_in.ood_score < 1.0);

        // 1b) In-domain tetrahedral diamondoid sp3 core (neopentane-like C5H12): must be InDomain.
        let neo_el = vec![
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
        ];
        let tet = [
            DVec3::new(1.0, 1.0, 1.0).normalize(),
            DVec3::new(1.0, -1.0, -1.0).normalize(),
            DVec3::new(-1.0, 1.0, -1.0).normalize(),
            DVec3::new(-1.0, -1.0, 1.0).normalize(),
        ];
        let mut neo_pos = vec![DVec3::ZERO];
        for &u in &tet {
            neo_pos.push(u * 1.54);
        }
        for (idx, &u) in tet.iter().enumerate() {
            let c_pos = u * 1.54;
            for (j, &v) in tet.iter().enumerate() {
                if j != idx {
                    neo_pos.push(c_pos - v * 1.09);
                }
            }
        }
        let ev_neo = pot
            .evaluate(&neo_pos, &neo_el)
            .expect("eval diamondoid core");
        assert_eq!(
            ev_neo.ood_status,
            OodStatus::InDomain,
            "Tetrahedral sp3 C5H12 diamondoid core must be InDomain (got score {:.3})",
            ev_neo.ood_score
        );

        // O(3) improper reflection + translation + permutation invariance of ood_score.
        let rot = DMat3::from_euler(glam::EulerRot::ZYX, 0.61, -0.94, 1.27);
        let refl = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)) * rot;
        let shift = DVec3::new(9.5, -4.2, 3.1);
        let pos_refl: Vec<DVec3> = geh3_pos.iter().rev().map(|&p| refl * p + shift).collect();
        let el_rev: Vec<Element> = geh3_el.iter().copied().rev().collect();
        let ev_refl = pot.evaluate(&pos_refl, &el_rev).expect("eval refl");
        assert!(
            (ev_refl.ood_score - ev_in.ood_score).abs() < 1e-11,
            "OOD score must be strictly O(3) & permutation invariant (diff={:.3e})",
            (ev_refl.ood_score - ev_in.ood_score).abs()
        );

        // 2) Adversarial OOD: planar sp2 graphene sheet (24 C atoms).
        let mut graph_pos = Vec::new();
        let mut graph_el = Vec::new();
        let a = 1.42_f64;
        for ix in 0..3 {
            for iy in 0..4 {
                let x0 = (ix as f64) * 3.0 * a;
                let y0 = (iy as f64) * 3.0_f64.sqrt() * a;
                for (dx, dy) in [
                    (0.0, 0.0),
                    (a, 0.0),
                    (1.5 * a, 0.5 * 3.0_f64.sqrt() * a),
                    (2.5 * a, 0.5 * 3.0_f64.sqrt() * a),
                ] {
                    graph_pos.push(DVec3::new(x0 + dx, y0 + dy, 0.0));
                    graph_el.push(Element::C);
                }
            }
        }
        let ev_graphene = pot.evaluate(&graph_pos, &graph_el).expect("eval graphene");
        assert_eq!(
            ev_graphene.ood_status,
            OodStatus::OutOfDomain,
            "Planar sp2 graphene must trigger OutOfDomain (score={:.3})",
            ev_graphene.ood_score
        );

        // 3) Adversarial OOD: bulk Ge8 diamond cluster (Ge-Ge bonds never in training manifold).
        let ge_pos = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.41, 1.41, 1.41),
            DVec3::new(2.83, 2.83, 0.0),
            DVec3::new(2.83, 0.0, 2.83),
            DVec3::new(0.0, 2.83, 2.83),
            DVec3::new(4.24, 4.24, 1.41),
            DVec3::new(4.24, 1.41, 4.24),
            DVec3::new(1.41, 4.24, 4.24),
        ];
        let ge_el = vec![Element::Ge; ge_pos.len()];
        let ev_ge = pot.evaluate(&ge_pos, &ge_el).expect("eval Ge8");
        assert_eq!(
            ev_ge.ood_status,
            OodStatus::OutOfDomain,
            "Bulk Ge8 cluster must trigger OutOfDomain (score={:.3})",
            ev_ge.ood_score
        );

        // 4) Adversarial OOD: hypervalent 5-coordinate carbon (trigonal bipyramidal C(C)5).
        let hv_pos = vec![
            DVec3::ZERO,
            DVec3::new(1.45, 0.0, 0.0),
            DVec3::new(-0.725, 1.256, 0.0),
            DVec3::new(-0.725, -1.256, 0.0),
            DVec3::new(0.0, 0.0, 1.45),
            DVec3::new(0.0, 0.0, -1.45),
        ];
        let hv_el = vec![Element::C; hv_pos.len()];
        let ev_hv = pot.evaluate(&hv_pos, &hv_el).expect("eval hypervalent C");
        assert_eq!(
            ev_hv.ood_status,
            OodStatus::OutOfDomain,
            "Hypervalent 5-coord C must trigger OutOfDomain (score={:.3})",
            ev_hv.ood_score
        );

        // 5) Adversarial OOD: extreme short-range C-C clash (0.85 A).
        let clash_pos = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.85, 0.0, 0.0),
            DVec3::new(-0.5, 0.95, 0.0),
            DVec3::new(1.35, -0.95, 0.0),
        ];
        let clash_el = vec![Element::C, Element::C, Element::H, Element::H];
        let ev_clash = pot.evaluate(&clash_pos, &clash_el).expect("eval clash");
        assert_eq!(
            ev_clash.ood_status,
            OodStatus::OutOfDomain,
            "0.85 A C-C clash must trigger OutOfDomain (score={:.3})",
            ev_clash.ood_score
        );

        // Verify MlipEvaluator surfaces the Trust Contract warning text.
        let req = MlipEvaluateRequest::from_subbox(&ge_el, &ge_pos, 10.0);
        let resp = MlipEvaluator::evaluate(pot, &req).expect("mlip eval Ge8");
        let summary = resp.ood_summary.expect("must attach ood_summary");
        assert_eq!(summary.status, OodStatus::OutOfDomain);
        assert_eq!(
            summary.warning.as_deref(),
            Some(eutactic_core::OOD_TRUST_WARNING_TEXT)
        );
    }
}

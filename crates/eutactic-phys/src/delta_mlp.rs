//! Strictly local, conservative `$E(3)$`-equivariant Cartesian ACE-MLP Δ-potential evaluator.
//!
//! Evaluates a compact neural residual `ΔE = Σ_i MLP_{s_i}(G_i)` and exact analytical forces
//! `ΔF_k = -∂(ΔE)/∂r_k` in `O(N_nbr)` time per atom using `$L = 0, 1, 2$` Cartesian atomic-density
//! projections (`scalar`, `vector`, `traceless symmetric quadrupole`) with a `$C^2$` quintic
//! cutoff envelope.
//!
//! Designed to layer cleanly on top of [`crate::evaluate_forces`] (`E_total = E_UFF + ΔE_NN`)
//! while keeping weights small enough (`~19 KB` in `f32` for `C/H`) to ship in a crate or fuse
//! into a single WebGPU storage buffer.

use std::path::Path;

use eutactic_core::{Element, SpatialHash};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fire::{EnergyBreakdown, ForceEvaluation, evaluate_forces};
use crate::forcefield::ForceFieldTopology;

/// Current JSON schema version for [`DeltaAceMlpPotential`].
pub const DELTA_POTENTIAL_SCHEMA_VERSION: u32 = 1;

/// Magic header for compact `.edelta` v1 binary weight packs (`EDELTA01`).
pub const EDELTA_MAGIC: &[u8; 8] = b"EDELTA01";

/// Bundled `C/H` two-scale Δ-potential (`LAMMPS AIREBO − UFF`, `0.01 meV` PMF RMSE, MIT OR Apache-2.0).
#[cfg(feature = "bundled-airebo")]
pub const BUNDLED_TWOSCALE_AIREBO_CH_V1_JSON: &str =
    include_str!("../../../training/models/twoscale_airebo_ch_v1.json");

/// Bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) DFT-class two-scale Δ-potential v2
/// (`orb-v3-conservative-inf-omat` + PBE-D3(BJ) minus UFF, physically constrained `inter_pair`
/// with monotonic Pauli repulsive walls and bounded non-bonded vdW wells, compact mixed
/// `f16`/`f32` `.edelta`, `280.6 KB`, MIT OR Apache-2.0).
#[cfg(feature = "bundled-dft-hetero")]
pub const BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V2_EDELTA: &[u8] =
    include_bytes!("../../../training/models/twoscale_orb3_d3_hetero9_v2.edelta");

/// Compatibility alias pointing to [`BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V2_EDELTA`].
#[cfg(feature = "bundled-dft-hetero")]
pub const BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V1_EDELTA: &[u8] =
    BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V2_EDELTA;

/// Provenance and model-card metadata embedded inside every serialized Δ-potential pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaPotentialMetadata {
    /// Format schema version (must equal [`DELTA_POTENTIAL_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable potential identifier.
    pub name: String,
    /// SPDX license identifier for the trained weights (e.g. `"MIT OR Apache-2.0"`).
    pub license: String,
    /// Reference teacher / target description (e.g. `"LAMMPS AIREBO minus eutactic UFF"`).
    pub teacher: String,
    /// Free-form domain / validation notes.
    pub notes: String,
}

/// Per-species two-hidden-layer `tanh` MLP with built-in feature standardization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeciesMlp {
    /// Per-feature mean subtracted prior to scaling (`len == descriptor_dim`).
    pub feat_mean: Vec<f64>,
    /// Per-feature inverse standard deviation (`len == descriptor_dim`).
    pub feat_inv_std: Vec<f64>,
    /// First hidden layer weight matrix, row-major `[hidden_dim, descriptor_dim]`.
    pub w1: Vec<f64>,
    /// First hidden layer bias vector `[hidden_dim]`.
    pub b1: Vec<f64>,
    /// Second hidden layer weight matrix, row-major `[hidden_dim, hidden_dim]`.
    pub w2: Vec<f64>,
    /// Second hidden layer bias vector `[hidden_dim]`.
    pub b2: Vec<f64>,
    /// Output projection weights `[hidden_dim]`.
    pub w_out: Vec<f64>,
    /// Scalar output bias (absorbs per-species atomic energy offset `e0`).
    pub b_out: f64,
}

/// Strictly local conservative Cartesian `$L = 0, 1, 2$` ACE-MLP residual potential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaAceMlpPotential {
    /// Model-card provenance metadata.
    pub metadata: DeltaPotentialMetadata,
    /// Ordered chemical species supported by this weight pack (`0..S`).
    pub species: Vec<Element>,
    /// Smooth `$C^2$` quintic cutoff radius in Ångströms.
    pub r_cut: f64,
    /// `$L = 0$` radial Gaussian basis centers in Ångströms.
    pub rbf0_centers: Vec<f64>,
    /// `$L = 0$` radial Gaussian width `σ` in Ångströms.
    pub rbf0_sigma: f64,
    /// `$L = 1$` vector radial Gaussian basis centers in Ångströms.
    pub rbf1_centers: Vec<f64>,
    /// `$L = 1$` vector radial Gaussian width `σ` in Ångströms.
    pub rbf1_sigma: f64,
    /// `$L = 2$` quadrupole radial Gaussian basis centers in Ångströms.
    pub rbf2_centers: Vec<f64>,
    /// `$L = 2$` quadrupole radial Gaussian width `σ` in Ångströms.
    pub rbf2_sigma: f64,
    /// Width of both hidden layers (`H`).
    pub hidden_dim: usize,
    /// One [`SpeciesMlp`] per entry in [`Self::species`].
    pub species_mlps: Vec<SpeciesMlp>,
}

/// Evaluation output from [`DeltaAceMlpPotential::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaEvaluation {
    /// Total residual potential energy `ΔE` in eV.
    pub total_energy_ev: f64,
    /// Per-atom residual energy `ΔE_i` in eV.
    pub per_atom_energy_ev: Vec<f64>,
    /// Exact conservative residual force `ΔF_i = -∂(ΔE)/∂r_i` in `eV / Å`.
    pub forces: Vec<DVec3>,
}

/// Neighbor filtering scope for [`DeltaAceMlpPotential::evaluate_scoped`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeighborScope {
    /// Include all neighbors within `r_cut` regardless of part membership.
    All,
    /// Include only intra-part neighbors (`part_ids[j] == part_ids[i]`).
    IntraPart,
    /// Include only inter-part neighbors (`part_ids[j] != part_ids[i]`) and zero-anchor
    /// per-atom energy by subtracting `MLP(0)` so isolated parts contribute identically `0.0 eV`.
    InterPartZeroAnchored,
}

/// Smooth `$C^2$` quintic-cutoff radial pair potential evaluated strictly across distinct parts
/// (`part_ids[i] != part_ids[j]`) to capture `meV`-scale steric/vdW interface corrugation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterPartPairPotential {
    /// Ordered chemical species supported by this pair table (`0..S`).
    pub species: Vec<Element>,
    /// Smooth `$C^2$` quintic cutoff radius in Ångströms.
    pub r_cut: f64,
    /// Gaussian radial basis centers in Ångströms (`K` knots).
    pub rbf_centers: Vec<f64>,
    /// Gaussian radial basis width `σ` in Ångströms.
    pub rbf_sigma: f64,
    /// Linear spline weights `[P * K]` for unordered species pairs `(sa <= sb)` in lexicographic order.
    pub weights: Vec<f64>,
}

/// Two-scale conservative Δ-potential separating stiff intra-part covalent physics from
/// `meV`-scale inter-part steric/vdW interface corrugation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoScaleDeltaPotential {
    /// Model-card provenance metadata.
    pub metadata: DeltaPotentialMetadata,
    /// Short-range intra-part covalent ACE-MLP (strictly `part_id[j] == part_id[i]`).
    pub intra: DeltaAceMlpPotential,
    /// Dedicated inter-part radial pair residual (strictly `part_id[j] != part_id[i]`).
    pub inter_pair: InterPartPairPotential,
    /// Optional zero-anchored inter-part many-body ACE-MLP residual (`part_id[j] != part_id[i]`).
    #[serde(default)]
    pub inter_manybody: Option<DeltaAceMlpPotential>,
}

/// Detailed energy & force output from [`TwoScaleDeltaPotential::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct TwoScaleDeltaEvaluation {
    /// Combined residual potential energy `ΔE_intra + ΔE_inter` in eV.
    pub total_energy_ev: f64,
    /// Intra-part covalent residual energy `ΔE_intra` in eV (constant under rigid part motion).
    pub intra_energy_ev: f64,
    /// Inter-part steric/vdW residual energy `ΔE_inter` in eV (zero when parts are separated).
    pub inter_energy_ev: f64,
    /// Exact conservative combined residual force `ΔF_i = -∂(ΔE)/∂r_i` in `eV / Å`.
    pub forces: Vec<DVec3>,
}

/// Errors arising when loading, validating, or evaluating a [`DeltaAceMlpPotential`].
#[derive(Debug, Error)]
pub enum DeltaPotentialError {
    /// Weight file could not be read from disk.
    #[error("Failed to read delta potential file: {0}")]
    Io(#[from] std::io::Error),
    /// Weight JSON failed to parse.
    #[error("Failed to parse delta potential JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Structural shape or parameter invariant was violated.
    #[error("Invalid delta potential parameters: {0}")]
    InvalidModel(String),
    /// An input atom had an element not present in the potential's `species` table.
    #[error("Unsupported element {0} for this delta potential.")]
    UnsupportedElement(&'static str),
    /// Input coordinate and element arrays had different lengths.
    #[error("Positions length ({positions}) does not match elements length ({elements}).")]
    LengthMismatch {
        /// Number of atomic positions supplied.
        positions: usize,
        /// Number of atomic elements supplied.
        elements: usize,
    },
}

/// Symmetric 3×3 matrix stored as `(xx, yy, zz, xy, xz, yz)`.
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
    /// Traceless quadrupole outer product `u ⊗ u - (1/3) I` scaled by `w`.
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

    /// Frobenius inner product `Tr(A * B)` for symmetric 3×3 matrices.
    #[inline]
    fn frob_dot(self, other: Self) -> f64 {
        self.xx * other.xx
            + self.yy * other.yy
            + self.zz * other.zz
            + 2.0 * (self.xy * other.xy + self.xz * other.xz + self.yz * other.yz)
    }

    /// Matrix-vector product `M * u`.
    #[inline]
    fn mul_vec(self, u: DVec3) -> DVec3 {
        DVec3::new(
            self.xx * u.x + self.xy * u.y + self.xz * u.z,
            self.xy * u.x + self.yy * u.y + self.yz * u.z,
            self.xz * u.x + self.yz * u.y + self.zz * u.z,
        )
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            xx: self.xx * s,
            yy: self.yy * s,
            zz: self.zz * s,
            xy: self.xy * s,
            xz: self.xz * s,
            yz: self.yz * s,
        }
    }
}

/// Smooth `$C^2$` quintic cutoff envelope and its radial derivative `df_c / dr`.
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

impl DeltaAceMlpPotential {
    /// Loads and validates a serialized [`DeltaAceMlpPotential`] JSON file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, DeltaPotentialError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a serialized [`DeltaAceMlpPotential`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, DeltaPotentialError> {
        let pot: Self = serde_json::from_str(json)?;
        pot.validate()?;
        Ok(pot)
    }

    /// Number of unordered species pairs `S * (S + 1) / 2`.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        let s = self.species.len();
        s * (s + 1) / 2
    }

    /// Total invariant descriptor dimension `D` fed to each species MLP.
    #[must_use]
    pub fn descriptor_dim(&self) -> usize {
        let s = self.species.len();
        let p = self.pair_count();
        s * self.rbf0_centers.len() + p * self.rbf1_centers.len() + p * self.rbf2_centers.len()
    }

    /// Total trainable scalar parameter count across all species MLPs.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.species_mlps
            .iter()
            .map(|m| m.w1.len() + m.b1.len() + m.w2.len() + m.b2.len() + m.w_out.len() + 1)
            .sum()
    }

    /// Validates all tensor shapes, cutoffs, and schema invariants.
    pub fn validate(&self) -> Result<(), DeltaPotentialError> {
        if self.metadata.schema_version != DELTA_POTENTIAL_SCHEMA_VERSION {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "unsupported schema_version {} (expected {})",
                self.metadata.schema_version, DELTA_POTENTIAL_SCHEMA_VERSION
            )));
        }
        if self.species.is_empty() {
            return Err(DeltaPotentialError::InvalidModel(
                "species list must not be empty".to_owned(),
            ));
        }
        if !self.r_cut.is_finite() || self.r_cut <= 0.0 {
            return Err(DeltaPotentialError::InvalidModel(
                "r_cut must be positive and finite".to_owned(),
            ));
        }
        if self.rbf0_sigma <= 0.0 || self.rbf1_sigma <= 0.0 || self.rbf2_sigma <= 0.0 {
            return Err(DeltaPotentialError::InvalidModel(
                "RBF widths must be strictly positive".to_owned(),
            ));
        }
        if self.hidden_dim == 0 {
            return Err(DeltaPotentialError::InvalidModel(
                "hidden_dim must be >= 1".to_owned(),
            ));
        }
        if self.species_mlps.len() != self.species.len() {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "species_mlps count ({}) does not match species count ({})",
                self.species_mlps.len(),
                self.species.len()
            )));
        }

        let d = self.descriptor_dim();
        let h = self.hidden_dim;
        for (idx, mlp) in self.species_mlps.iter().enumerate() {
            if mlp.feat_mean.len() != d || mlp.feat_inv_std.len() != d {
                return Err(DeltaPotentialError::InvalidModel(format!(
                    "species {idx} standardization vectors must have length {d}"
                )));
            }
            if mlp.w1.len() != h * d || mlp.b1.len() != h {
                return Err(DeltaPotentialError::InvalidModel(format!(
                    "species {idx} layer-1 shape mismatch (expected {h}x{d})"
                )));
            }
            if mlp.w2.len() != h * h || mlp.b2.len() != h {
                return Err(DeltaPotentialError::InvalidModel(format!(
                    "species {idx} layer-2 shape mismatch (expected {h}x{h})"
                )));
            }
            if mlp.w_out.len() != h {
                return Err(DeltaPotentialError::InvalidModel(format!(
                    "species {idx} output weights must have length {h}"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    fn species_index(&self, elem: Element) -> Option<usize> {
        self.species.iter().position(|&e| e == elem)
    }

    /// Evaluates residual potential energy `ΔE` and exact conservative forces `ΔF` in `O(N_nbr)`.
    pub fn evaluate(
        &self,
        positions: &[DVec3],
        elements: &[Element],
    ) -> Result<DeltaEvaluation, DeltaPotentialError> {
        self.evaluate_scoped(positions, elements, None, NeighborScope::All)
    }

    /// Evaluates residual potential energy `ΔE` and exact conservative forces `ΔF` under an
    /// explicit intra-part or inter-part neighbor filter.
    pub fn evaluate_scoped(
        &self,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: Option<&[u16]>,
        scope: NeighborScope,
    ) -> Result<DeltaEvaluation, DeltaPotentialError> {
        if positions.len() != elements.len() {
            return Err(DeltaPotentialError::LengthMismatch {
                positions: positions.len(),
                elements: elements.len(),
            });
        }
        if let Some(pids) = part_ids
            && pids.len() != positions.len()
        {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "part_ids length ({}) does not match positions length ({})",
                pids.len(),
                positions.len()
            )));
        }
        if scope != NeighborScope::All && part_ids.is_none() {
            return Err(DeltaPotentialError::InvalidModel(
                "part_ids must be provided for IntraPart or InterPartZeroAnchored evaluation"
                    .to_owned(),
            ));
        }
        let n = positions.len();
        if n == 0 {
            return Ok(DeltaEvaluation {
                total_energy_ev: 0.0,
                per_atom_energy_ev: Vec::new(),
                forces: Vec::new(),
            });
        }

        let mut sp_ids = Vec::with_capacity(n);
        for &elem in elements {
            let Some(id) = self.species_index(elem) else {
                return Err(DeltaPotentialError::UnsupportedElement(elem.symbol()));
            };
            sp_ids.push(id);
        }

        let s = self.species.len();
        let b0 = self.rbf0_centers.len();
        let b1 = self.rbf1_centers.len();
        let b2 = self.rbf2_centers.len();
        let p = self.pair_count();
        let d = self.descriptor_dim();
        let h = self.hidden_dim;

        let offset1 = s * b0;
        let offset2 = offset1 + p * b1;
        let r_cut = self.r_cut;
        let r_cut2 = r_cut * r_cut;
        let inv_sig0_2 = 1.0 / (self.rbf0_sigma * self.rbf0_sigma);
        let inv_sig1_2 = 1.0 / (self.rbf1_sigma * self.rbf1_sigma);
        let inv_sig2_2 = 1.0 / (self.rbf2_sigma * self.rbf2_sigma);

        // Precompute `MLP_s(0)` once per species for zero-anchored inter-part evaluation.
        let zero_anchor = scope == NeighborScope::InterPartZeroAnchored;
        let mut e_zero_by_sp = vec![0.0_f64; s];
        if zero_anchor {
            let mut x0 = vec![0.0_f64; d];
            let mut h1_0 = vec![0.0_f64; h];
            for (s_idx, mlp) in self.species_mlps.iter().enumerate() {
                for k in 0..d {
                    let mean = mlp.feat_mean.get(k).copied().unwrap_or(0.0);
                    let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
                    if let Some(dst) = x0.get_mut(k) {
                        *dst = -mean * inv_std;
                    }
                }
                for r_idx in 0..h {
                    let mut acc = mlp.b1.get(r_idx).copied().unwrap_or(0.0);
                    let row_off = r_idx * d;
                    for k in 0..d {
                        acc += mlp.w1.get(row_off + k).copied().unwrap_or(0.0)
                            * x0.get(k).copied().unwrap_or(0.0);
                    }
                    if let Some(dst) = h1_0.get_mut(r_idx) {
                        *dst = acc.tanh();
                    }
                }
                let mut e0 = mlp.b_out;
                for r_idx in 0..h {
                    let mut acc = mlp.b2.get(r_idx).copied().unwrap_or(0.0);
                    let row_off = r_idx * h;
                    for c_idx in 0..h {
                        acc += mlp.w2.get(row_off + c_idx).copied().unwrap_or(0.0)
                            * h1_0.get(c_idx).copied().unwrap_or(0.0);
                    }
                    e0 += mlp.w_out.get(r_idx).copied().unwrap_or(0.0) * acc.tanh();
                }
                if let Some(dst) = e_zero_by_sp.get_mut(s_idx) {
                    *dst = e0;
                }
            }
        }

        let mut hash = SpatialHash::with_capacity(r_cut, n);
        for (i, &pos) in positions.iter().enumerate() {
            hash.insert(i, pos);
        }

        let mut per_atom_energy_ev = vec![0.0_f64; n];
        let mut forces = vec![DVec3::ZERO; n];

        // Reusable per-atom scratch buffers to avoid heap churn.
        let mut nbrs: Vec<(usize, usize, DVec3, f64)> = Vec::with_capacity(64);
        let mut a0 = vec![0.0_f64; s * b0];
        let mut a1 = vec![DVec3::ZERO; s * b1];
        let mut a2 = vec![SymMat3::default(); s * b2];
        let mut desc = vec![0.0_f64; d];
        let mut x_norm = vec![0.0_f64; d];
        let mut h1 = vec![0.0_f64; h];
        let mut h2 = vec![0.0_f64; h];
        let mut dh1 = vec![0.0_f64; h];
        let mut grad_desc = vec![0.0_f64; d];

        // Pair lookup table `(sa, sb)` for `0 <= sa <= sb < S`.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(p);
        for sa in 0..s {
            for sb in sa..s {
                pairs.push((sa, sb));
            }
        }

        for i in 0..n {
            let Some(&pi) = positions.get(i) else {
                continue;
            };
            let Some(&si) = sp_ids.get(i) else {
                continue;
            };
            let Some(mlp) = self.species_mlps.get(si) else {
                continue;
            };
            let part_i = part_ids.and_then(|pids| pids.get(i).copied());

            nbrs.clear();
            hash.for_each_in_radius(pi, r_cut, |j| {
                if j == i {
                    return;
                }
                if let (Some(pids), Some(pi_id)) = (part_ids, part_i) {
                    let pj_id = pids.get(j).copied().unwrap_or(pi_id);
                    match scope {
                        NeighborScope::All => {}
                        NeighborScope::IntraPart if pj_id != pi_id => return,
                        NeighborScope::InterPartZeroAnchored if pj_id == pi_id => return,
                        _ => {}
                    }
                }
                if let (Some(&pj), Some(&sj)) = (positions.get(j), sp_ids.get(j)) {
                    let delta = pj - pi;
                    let r2 = delta.length_squared();
                    if r2 > 1e-16 && r2 < r_cut2 {
                        nbrs.push((j, sj, delta, r2.sqrt()));
                    }
                }
            });

            // Fast skip: zero-anchored inter-part atoms with no cross-part neighbors contribute 0.
            if zero_anchor && nbrs.is_empty() {
                continue;
            }

            // Pass 1: accumulate L=0, L=1, L=2 atomic-density projections.
            a0.fill(0.0);
            a1.fill(DVec3::ZERO);
            a2.fill(SymMat3::default());

            for &(_, sj, delta, r) in &nbrs {
                let u = delta / r;
                let (fc, dfc_dr) = quintic_cutoff(r, r_cut);

                for (b, &mu) in self.rbf0_centers.iter().enumerate() {
                    let (val, _) = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                    if let Some(slot) = a0.get_mut(sj * b0 + b) {
                        *slot += val;
                    }
                }
                for (b, &mu) in self.rbf1_centers.iter().enumerate() {
                    let (val, _) = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                    if let Some(slot) = a1.get_mut(sj * b1 + b) {
                        *slot += u * val;
                    }
                }
                for (b, &mu) in self.rbf2_centers.iter().enumerate() {
                    let (val, _) = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                    if let Some(slot) = a2.get_mut(sj * b2 + b) {
                        slot.add_scaled_quadrupole(u, val);
                    }
                }
            }

            // Assemble rotationally invariant descriptor vector `desc`.
            for idx in 0..(s * b0) {
                if let (Some(&v), Some(dst)) = (a0.get(idx), desc.get_mut(idx)) {
                    *dst = v;
                }
            }
            for (p_idx, &(sa, sb)) in pairs.iter().enumerate() {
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

            // Forward + exact analytical backward through 2-layer `tanh` species MLP.
            for k in 0..d {
                let g = desc.get(k).copied().unwrap_or(0.0);
                let mean = mlp.feat_mean.get(k).copied().unwrap_or(0.0);
                let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
                if let Some(dst) = x_norm.get_mut(k) {
                    *dst = (g - mean) * inv_std;
                }
            }

            for r_idx in 0..h {
                let mut acc = mlp.b1.get(r_idx).copied().unwrap_or(0.0);
                let row_off = r_idx * d;
                for k in 0..d {
                    let w = mlp.w1.get(row_off + k).copied().unwrap_or(0.0);
                    let x = x_norm.get(k).copied().unwrap_or(0.0);
                    acc += w * x;
                }
                if let Some(dst) = h1.get_mut(r_idx) {
                    *dst = acc.tanh();
                }
            }

            let mut energy_i = mlp.b_out;
            for r_idx in 0..h {
                let mut acc = mlp.b2.get(r_idx).copied().unwrap_or(0.0);
                let row_off = r_idx * h;
                for c_idx in 0..h {
                    let w = mlp.w2.get(row_off + c_idx).copied().unwrap_or(0.0);
                    let act = h1.get(c_idx).copied().unwrap_or(0.0);
                    acc += w * act;
                }
                let act2 = acc.tanh();
                if let Some(dst) = h2.get_mut(r_idx) {
                    *dst = act2;
                }
                let wo = mlp.w_out.get(r_idx).copied().unwrap_or(0.0);
                energy_i += wo * act2;
            }
            if zero_anchor {
                energy_i -= e_zero_by_sp.get(si).copied().unwrap_or(0.0);
            }
            if let Some(slot) = per_atom_energy_ev.get_mut(i) {
                *slot = energy_i;
            }

            // Backprop: `dh2[r] = w_out[r] * (1 - h2[r]^2)` -> `dh1` -> `grad_desc`.
            dh1.fill(0.0);
            for r_idx in 0..h {
                let wo = mlp.w_out.get(r_idx).copied().unwrap_or(0.0);
                let act2 = h2.get(r_idx).copied().unwrap_or(0.0);
                let delta2 = wo * (1.0 - act2 * act2);
                let row_off = r_idx * h;
                for c_idx in 0..h {
                    let w = mlp.w2.get(row_off + c_idx).copied().unwrap_or(0.0);
                    if let Some(dst) = dh1.get_mut(c_idx) {
                        *dst += delta2 * w;
                    }
                }
            }
            for c_idx in 0..h {
                let act1 = h1.get(c_idx).copied().unwrap_or(0.0);
                if let Some(dst) = dh1.get_mut(c_idx) {
                    *dst *= 1.0 - act1 * act1;
                }
            }

            grad_desc.fill(0.0);
            for r_idx in 0..h {
                let d1 = dh1.get(r_idx).copied().unwrap_or(0.0);
                let row_off = r_idx * d;
                for k in 0..d {
                    let w = mlp.w1.get(row_off + k).copied().unwrap_or(0.0);
                    if let Some(dst) = grad_desc.get_mut(k) {
                        *dst += d1 * w;
                    }
                }
            }
            for k in 0..d {
                let inv_std = mlp.feat_inv_std.get(k).copied().unwrap_or(1.0);
                if let Some(dst) = grad_desc.get_mut(k) {
                    *dst *= inv_std;
                }
            }

            // Pass 2: project `∂E_i / ∂G_i` back to exact pairwise forces `f_ij = -∂E_i / ∂d_ij`.
            let mut fi_accum = DVec3::ZERO;
            for &(j, sj, delta, r) in &nbrs {
                let inv_r = 1.0 / r;
                let u = delta * inv_r;
                let (fc, dfc_dr) = quintic_cutoff(r, r_cut);
                let mut d_ei_d_dij = DVec3::ZERO;

                // L = 0 radial contributions.
                for (b, &mu) in self.rbf0_centers.iter().enumerate() {
                    let g = grad_desc.get(sj * b0 + b).copied().unwrap_or(0.0);
                    if g == 0.0 {
                        continue;
                    }
                    let (_, dval_dr) = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                    d_ei_d_dij += u * (g * dval_dr);
                }

                // L = 1 vector contributions: `v_eff(b)` sums pair couplings touching `sj`.
                for (b, &mu) in self.rbf1_centers.iter().enumerate() {
                    let mut v_eff = DVec3::ZERO;
                    for (p_idx, &(sa, sb)) in pairs.iter().enumerate() {
                        let g = grad_desc
                            .get(offset1 + p_idx * b1 + b)
                            .copied()
                            .unwrap_or(0.0);
                        if g == 0.0 {
                            continue;
                        }
                        if sa == sj && sb == sj {
                            let va = a1.get(sj * b1 + b).copied().unwrap_or(DVec3::ZERO);
                            v_eff += va * (2.0 * g);
                        } else if sa == sj {
                            let vb = a1.get(sb * b1 + b).copied().unwrap_or(DVec3::ZERO);
                            v_eff += vb * g;
                        } else if sb == sj {
                            let va = a1.get(sa * b1 + b).copied().unwrap_or(DVec3::ZERO);
                            v_eff += va * g;
                        }
                    }
                    if v_eff != DVec3::ZERO {
                        let (val, dval_dr) = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                        let u_dot_v = u.dot(v_eff);
                        d_ei_d_dij +=
                            u * (dval_dr * u_dot_v) + (v_eff - u * u_dot_v) * (val * inv_r);
                    }
                }

                // L = 2 symmetric traceless quadrupole contributions.
                for (b, &mu) in self.rbf2_centers.iter().enumerate() {
                    let mut m_eff = SymMat3::default();
                    let mut active = false;
                    for (p_idx, &(sa, sb)) in pairs.iter().enumerate() {
                        let g = grad_desc
                            .get(offset2 + p_idx * b2 + b)
                            .copied()
                            .unwrap_or(0.0);
                        if g == 0.0 {
                            continue;
                        }
                        let contrib = if sa == sj && sb == sj {
                            Some(
                                a2.get(sj * b2 + b)
                                    .copied()
                                    .unwrap_or_default()
                                    .scale(2.0 * g),
                            )
                        } else if sa == sj {
                            Some(a2.get(sb * b2 + b).copied().unwrap_or_default().scale(g))
                        } else if sb == sj {
                            Some(a2.get(sa * b2 + b).copied().unwrap_or_default().scale(g))
                        } else {
                            None
                        };
                        if let Some(c) = contrib {
                            m_eff.xx += c.xx;
                            m_eff.yy += c.yy;
                            m_eff.zz += c.zz;
                            m_eff.xy += c.xy;
                            m_eff.xz += c.xz;
                            m_eff.yz += c.yz;
                            active = true;
                        }
                    }
                    if active {
                        let (val, dval_dr) = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                        let w = m_eff.mul_vec(u);
                        let q = u.dot(w);
                        d_ei_d_dij += u * (dval_dr * q) + (w - u * q) * (2.0 * val * inv_r);
                    }
                }

                let f_on_j = -d_ei_d_dij;
                if let Some(fj) = forces.get_mut(j) {
                    *fj += f_on_j;
                }
                fi_accum -= f_on_j;
            }
            if let Some(fi) = forces.get_mut(i) {
                *fi += fi_accum;
            }
        }

        let total_energy_ev = per_atom_energy_ev.iter().sum();
        Ok(DeltaEvaluation {
            total_energy_ev,
            per_atom_energy_ev,
            forces,
        })
    }
}

/// Evaluates `eutactic`'s UFF baseline plus a conservative [`DeltaAceMlpPotential`] residual.
///
/// Frozen atoms in `topo` retain zero net force.
pub fn evaluate_forces_with_delta(
    topo: &ForceFieldTopology,
    positions: &[DVec3],
    elements: &[Element],
    delta: &DeltaAceMlpPotential,
) -> Result<ForceEvaluation, DeltaPotentialError> {
    let mut base = evaluate_forces(topo, positions);
    let corr = delta.evaluate(positions, elements)?;

    let mut max_f = 0.0_f64;
    let mut sum_f2 = 0.0_f64;
    let mut mobile = 0usize;

    for i in 0..base.forces.len() {
        let is_frozen = topo.frozen.get(i).copied().unwrap_or(false);
        if let (Some(f_base), Some(&f_delta)) = (base.forces.get_mut(i), corr.forces.get(i)) {
            if is_frozen {
                *f_base = DVec3::ZERO;
            } else {
                *f_base += f_delta;
                let mag2 = f_base.length_squared();
                let mag = mag2.sqrt();
                max_f = max_f.max(mag);
                sum_f2 += mag2;
                mobile += 1;
            }
            if let Some(f_mag) = base.per_atom_force_mag.get_mut(i) {
                *f_mag = f_base.length() as f32;
            }
        }
    }

    let rms_f = if mobile > 0 {
        (sum_f2 / mobile as f64).sqrt()
    } else {
        0.0
    };
    base.energy = EnergyBreakdown {
        total_ev: base.energy.total_ev + corr.total_energy_ev,
        bond_ev: base.energy.bond_ev,
        angle_ev: base.energy.angle_ev,
        vdw_ev: base.energy.vdw_ev,
        max_force_ev_a: max_f,
        rms_force_ev_a: rms_f,
    };
    Ok(base)
}

impl InterPartPairPotential {
    /// Number of unordered species pairs `S * (S + 1) / 2`.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        let s = self.species.len();
        s * (s + 1) / 2
    }

    /// Total scalar parameter count (`P * K`).
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.weights.len()
    }

    /// Validates shapes, cutoffs, and basis parameters.
    pub fn validate(&self) -> Result<(), DeltaPotentialError> {
        if self.species.is_empty() {
            return Err(DeltaPotentialError::InvalidModel(
                "inter_pair species must not be empty".to_owned(),
            ));
        }
        if !self.r_cut.is_finite() || self.r_cut <= 0.0 {
            return Err(DeltaPotentialError::InvalidModel(
                "inter_pair r_cut must be positive and finite".to_owned(),
            ));
        }
        if !self.rbf_sigma.is_finite() || self.rbf_sigma <= 0.0 {
            return Err(DeltaPotentialError::InvalidModel(
                "inter_pair rbf_sigma must be positive".to_owned(),
            ));
        }
        let expected = self.pair_count() * self.rbf_centers.len();
        if self.weights.len() != expected {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "inter_pair weights length ({}) != P*K ({expected})",
                self.weights.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn pair_index(&self, sa: usize, sb: usize) -> usize {
        let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
        let s = self.species.len();
        lo * s - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    }

    /// Evaluates the exact inter-part radial pair residual `(delta_u_ev, delta_f_ev_per_a)`
    /// for elements `(ea, eb)` at separation `r` (`Å`), where `delta_f_ev_per_a = -dU/dr`
    /// (`> 0` is repulsive). Returns `(0.0, 0.0)` if `r >= self.r_cut`, `r <= 0`, or either
    /// species is unsupported by this table.
    #[must_use]
    pub fn eval_pair(&self, ea: Element, eb: Element, r: f64) -> (f64, f64) {
        if r <= 1.0e-8 || r >= self.r_cut || self.rbf_centers.is_empty() {
            return (0.0, 0.0);
        }
        let Some(sa) = self.species.iter().position(|&s| s == ea) else {
            return (0.0, 0.0);
        };
        let Some(sb) = self.species.iter().position(|&s| s == eb) else {
            return (0.0, 0.0);
        };
        let k = self.rbf_centers.len();
        let inv_sig2 = 1.0 / (self.rbf_sigma * self.rbf_sigma);
        let (fc, dfc_dr) = quintic_cutoff(r, self.r_cut);
        let p_off = self.pair_index(sa, sb) * k;
        let mut e_pair = 0.0_f64;
        let mut de_dr = 0.0_f64;
        for (b, &mu) in self.rbf_centers.iter().enumerate() {
            let w = self.weights.get(p_off + b).copied().unwrap_or(0.0);
            if w == 0.0 {
                continue;
            }
            let (val, dval_dr) = gaussian_rbf(r, mu, inv_sig2, fc, dfc_dr);
            e_pair += w * val;
            de_dr += w * dval_dr;
        }
        (e_pair, -de_dr)
    }

    /// Returns `true` if every element in `elements` is supported by this pair table.
    #[must_use]
    pub fn supports_elements(&self, elements: &[Element]) -> bool {
        elements.iter().all(|e| self.species.contains(e))
    }

    /// Evaluates exact inter-part pair residual energy & conservative forces across `part_ids[i] != part_ids[j]`.
    pub fn evaluate(
        &self,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
    ) -> Result<(f64, Vec<DVec3>), DeltaPotentialError> {
        let n = positions.len();
        if elements.len() != n {
            return Err(DeltaPotentialError::LengthMismatch {
                positions: n,
                elements: elements.len(),
            });
        }
        if part_ids.len() != n {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "part_ids length ({}) != positions length ({n})",
                part_ids.len()
            )));
        }
        if n == 0 || self.rbf_centers.is_empty() {
            return Ok((0.0, vec![DVec3::ZERO; n]));
        }

        let mut sp_ids = Vec::with_capacity(n);
        for &el in elements {
            let Some(idx) = self.species.iter().position(|&s| s == el) else {
                return Err(DeltaPotentialError::UnsupportedElement(el.symbol()));
            };
            sp_ids.push(idx);
        }

        let r_cut = self.r_cut;
        let r_cut2 = r_cut * r_cut;
        let k = self.rbf_centers.len();
        let inv_sig2 = 1.0 / (self.rbf_sigma * self.rbf_sigma);

        let mut hash = SpatialHash::with_capacity(r_cut, n);
        for (i, &pos) in positions.iter().enumerate() {
            hash.insert(i, pos);
        }

        let mut total_e = 0.0_f64;
        let mut forces = vec![DVec3::ZERO; n];

        for i in 0..n {
            let Some(&pi) = positions.get(i) else {
                continue;
            };
            let Some(&si) = sp_ids.get(i) else {
                continue;
            };
            let Some(&part_i) = part_ids.get(i) else {
                continue;
            };

            hash.for_each_in_radius(pi, r_cut, |j| {
                if j <= i {
                    return;
                }
                let part_j = part_ids.get(j).copied().unwrap_or(part_i);
                if part_j == part_i {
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
                let p_off = self.pair_index(si, sj) * k;

                let mut e_pair = 0.0_f64;
                let mut de_dr = 0.0_f64;
                for (b, &mu) in self.rbf_centers.iter().enumerate() {
                    let w = self.weights.get(p_off + b).copied().unwrap_or(0.0);
                    if w == 0.0 {
                        continue;
                    }
                    let (val, dval_dr) = gaussian_rbf(r, mu, inv_sig2, fc, dfc_dr);
                    e_pair += w * val;
                    de_dr += w * dval_dr;
                }

                total_e += e_pair;
                let f_on_j = -u * de_dr;
                if let Some(fj) = forces.get_mut(j) {
                    *fj += f_on_j;
                }
                if let Some(fi) = forces.get_mut(i) {
                    *fi -= f_on_j;
                }
            });
        }

        Ok((total_e, forces))
    }
}

/// Compact header for an ACE-MLP section inside an `.edelta` v1 binary pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryAceHeader {
    species: Vec<Element>,
    r_cut: f64,
    rbf0_centers: Vec<f64>,
    rbf0_sigma: f64,
    rbf1_centers: Vec<f64>,
    rbf1_sigma: f64,
    rbf2_centers: Vec<f64>,
    rbf2_sigma: f64,
    hidden_dim: usize,
    weight_dtype: String,
}

/// Compact header for an inter-part pair section inside an `.edelta` v1 binary pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryInterPairHeader {
    species: Vec<Element>,
    r_cut: f64,
    rbf_centers: Vec<f64>,
    rbf_sigma: f64,
}

/// Top-level JSON header embedded at offset `12` in an `EDELTA01` binary weight pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinaryDeltaHeader {
    metadata: DeltaPotentialMetadata,
    intra: BinaryAceHeader,
    inter_pair: BinaryInterPairHeader,
    #[serde(default)]
    inter_manybody: Option<BinaryAceHeader>,
}

/// Pure-safe IEEE-754 binary16 (`f16`) to `f64` decoder (no `unsafe`, no external crates).
fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 {
        -1.0_f64
    } else {
        1.0_f64
    };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            // Subnormal: (-1)^s * 2^-14 * (frac / 1024)
            sign * f64::from(frac) * 2.0_f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + f64::from(frac) * (1.0 / 1024.0)) * 2.0_f64.powi(exp - 15)
    }
}

/// Pure-safe IEEE-754 `f64` to binary16 (`f16`) round-to-nearest-even encoder.
fn f64_to_f16_bits(val: f64) -> u16 {
    let f = val as f32;
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | u16::from(mant != 0);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | (m as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let lsb = (mant >> 13) & 1;
    let rounded = (mant >> 13) + u32::from(round_bit != 0 && (sticky != 0 || lsb != 0));
    if rounded == 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((half_exp as u16) << 10) | (rounded as u16)
    }
}

fn read_f32_vec(
    bytes: &[u8],
    cursor: &mut usize,
    count: usize,
) -> Result<Vec<f64>, DeltaPotentialError> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| DeltaPotentialError::InvalidModel("tensor size overflow".to_owned()))?;
    let end = cursor
        .checked_add(byte_len)
        .ok_or_else(|| DeltaPotentialError::InvalidModel("cursor overflow".to_owned()))?;
    let slice = bytes.get(*cursor..end).ok_or_else(|| {
        DeltaPotentialError::InvalidModel("truncated .edelta f32 payload".to_owned())
    })?;
    *cursor = end;
    let mut out = Vec::with_capacity(count);
    for &arr in slice.as_chunks::<4>().0 {
        out.push(f64::from(f32::from_le_bytes(arr)));
    }
    Ok(out)
}

fn read_f16_vec(
    bytes: &[u8],
    cursor: &mut usize,
    count: usize,
) -> Result<Vec<f64>, DeltaPotentialError> {
    let byte_len = count
        .checked_mul(2)
        .ok_or_else(|| DeltaPotentialError::InvalidModel("tensor size overflow".to_owned()))?;
    let end = cursor
        .checked_add(byte_len)
        .ok_or_else(|| DeltaPotentialError::InvalidModel("cursor overflow".to_owned()))?;
    let slice = bytes.get(*cursor..end).ok_or_else(|| {
        DeltaPotentialError::InvalidModel("truncated .edelta f16 payload".to_owned())
    })?;
    *cursor = end;
    let mut out = Vec::with_capacity(count);
    for &arr in slice.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(arr);
        out.push(f16_bits_to_f64(bits));
    }
    Ok(out)
}

fn decode_binary_ace(
    meta: &DeltaPotentialMetadata,
    hdr: BinaryAceHeader,
    bytes: &[u8],
    cursor: &mut usize,
) -> Result<DeltaAceMlpPotential, DeltaPotentialError> {
    let s = hdr.species.len();
    let p = s * (s + 1) / 2;
    let d = s * hdr.rbf0_centers.len() + p * hdr.rbf1_centers.len() + p * hdr.rbf2_centers.len();
    let h = hdr.hidden_dim;
    let use_f16 = match hdr.weight_dtype.as_str() {
        "f16" => true,
        "f32" => false,
        other => {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "unsupported .edelta weight_dtype '{other}'"
            )));
        }
    };

    let mut species_mlps = Vec::with_capacity(s);
    for _ in 0..s {
        let feat_mean = read_f32_vec(bytes, cursor, d)?;
        let feat_inv_std = read_f32_vec(bytes, cursor, d)?;
        let b1 = read_f32_vec(bytes, cursor, h)?;
        let b2 = read_f32_vec(bytes, cursor, h)?;
        let b_out_vec = read_f32_vec(bytes, cursor, 1)?;
        let b_out = b_out_vec.first().copied().unwrap_or(0.0);
        let (w1, w2, w_out) = if use_f16 {
            (
                read_f16_vec(bytes, cursor, h * d)?,
                read_f16_vec(bytes, cursor, h * h)?,
                read_f16_vec(bytes, cursor, h)?,
            )
        } else {
            (
                read_f32_vec(bytes, cursor, h * d)?,
                read_f32_vec(bytes, cursor, h * h)?,
                read_f32_vec(bytes, cursor, h)?,
            )
        };
        species_mlps.push(SpeciesMlp {
            feat_mean,
            feat_inv_std,
            w1,
            b1,
            w2,
            b2,
            w_out,
            b_out,
        });
    }

    Ok(DeltaAceMlpPotential {
        metadata: meta.clone(),
        species: hdr.species,
        r_cut: hdr.r_cut,
        rbf0_centers: hdr.rbf0_centers,
        rbf0_sigma: hdr.rbf0_sigma,
        rbf1_centers: hdr.rbf1_centers,
        rbf1_sigma: hdr.rbf1_sigma,
        rbf2_centers: hdr.rbf2_centers,
        rbf2_sigma: hdr.rbf2_sigma,
        hidden_dim: h,
        species_mlps,
    })
}

fn encode_binary_ace_header(ace: &DeltaAceMlpPotential, mixed_f16: bool) -> BinaryAceHeader {
    BinaryAceHeader {
        species: ace.species.clone(),
        r_cut: ace.r_cut,
        rbf0_centers: ace.rbf0_centers.clone(),
        rbf0_sigma: ace.rbf0_sigma,
        rbf1_centers: ace.rbf1_centers.clone(),
        rbf1_sigma: ace.rbf1_sigma,
        rbf2_centers: ace.rbf2_centers.clone(),
        rbf2_sigma: ace.rbf2_sigma,
        hidden_dim: ace.hidden_dim,
        weight_dtype: if mixed_f16 {
            "f16".to_owned()
        } else {
            "f32".to_owned()
        },
    }
}

fn append_binary_ace_tensors(out: &mut Vec<u8>, ace: &DeltaAceMlpPotential, mixed_f16: bool) {
    let push_f32 = |buf: &mut Vec<u8>, vals: &[f64]| {
        for &v in vals {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
    };
    let push_w = |buf: &mut Vec<u8>, vals: &[f64]| {
        if mixed_f16 {
            for &v in vals {
                buf.extend_from_slice(&f64_to_f16_bits(v).to_le_bytes());
            }
        } else {
            for &v in vals {
                buf.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
    };
    for mlp in &ace.species_mlps {
        push_f32(out, &mlp.feat_mean);
        push_f32(out, &mlp.feat_inv_std);
        push_f32(out, &mlp.b1);
        push_f32(out, &mlp.b2);
        out.extend_from_slice(&(mlp.b_out as f32).to_le_bytes());
        push_w(out, &mlp.w1);
        push_w(out, &mlp.w2);
        push_w(out, &mlp.w_out);
    }
}

impl TwoScaleDeltaPotential {
    /// Parses and validates the bundled `C/H` two-scale AIREBO Δ-potential weight pack.
    ///
    /// Available on both native desktop and `wasm32` targets without filesystem access.
    #[cfg(feature = "bundled-airebo")]
    pub fn bundled_airebo_ch_v1() -> Result<Self, DeltaPotentialError> {
        Self::from_json_str(BUNDLED_TWOSCALE_AIREBO_CH_V1_JSON)
    }

    /// Parses and validates the bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) DFT-class
    /// two-scale Δ-potential v2 (`orb-v3-conservative-inf-omat` + PBE-D3(BJ) minus UFF).
    ///
    /// Stored as a compact `280.6 KB` mixed `f16`/`f32` `.edelta` binary pack with physically
    /// constrained repulsive walls and vdW well depths, available on native desktop and `wasm32`.
    #[cfg(feature = "bundled-dft-hetero")]
    pub fn bundled_orb3_d3_hetero9_v2() -> Result<Self, DeltaPotentialError> {
        Self::from_edelta_bytes(BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V2_EDELTA)
    }

    /// Compatibility alias returning [`Self::bundled_orb3_d3_hetero9_v2`].
    #[cfg(feature = "bundled-dft-hetero")]
    pub fn bundled_orb3_d3_hetero9_v1() -> Result<Self, DeltaPotentialError> {
        Self::bundled_orb3_d3_hetero9_v2()
    }

    /// Loads and validates a [`TwoScaleDeltaPotential`] from disk, auto-detecting compact
    /// `.edelta` binary packs and `.json` files.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, DeltaPotentialError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parses and validates a [`TwoScaleDeltaPotential`] from raw bytes, auto-detecting
    /// compact `EDELTA01` binary packs and UTF-8 JSON payloads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeltaPotentialError> {
        if bytes.starts_with(EDELTA_MAGIC) {
            Self::from_edelta_bytes(bytes)
        } else {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                DeltaPotentialError::InvalidModel(format!("invalid UTF-8 JSON weight pack: {e}"))
            })?;
            Self::from_json_str(text)
        }
    }

    /// Parses and validates a compact `EDELTA01` binary weight pack.
    pub fn from_edelta_bytes(bytes: &[u8]) -> Result<Self, DeltaPotentialError> {
        if bytes.len() < 12 || !bytes.starts_with(EDELTA_MAGIC) {
            return Err(DeltaPotentialError::InvalidModel(
                "missing EDELTA01 magic header".to_owned(),
            ));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12usize.checked_add(header_len).ok_or_else(|| {
            DeltaPotentialError::InvalidModel("header length overflow".to_owned())
        })?;
        let header_slice = bytes.get(12..header_end).ok_or_else(|| {
            DeltaPotentialError::InvalidModel("truncated .edelta header".to_owned())
        })?;
        let header: BinaryDeltaHeader = serde_json::from_slice(header_slice)?;

        let mut cursor = header_end;
        let intra = decode_binary_ace(&header.metadata, header.intra, bytes, &mut cursor)?;

        let s_ip = header.inter_pair.species.len();
        let p_ip = s_ip * (s_ip + 1) / 2;
        let k_ip = header.inter_pair.rbf_centers.len();
        let ip_weights = read_f32_vec(bytes, &mut cursor, p_ip * k_ip)?;
        let inter_pair = InterPartPairPotential {
            species: header.inter_pair.species,
            r_cut: header.inter_pair.r_cut,
            rbf_centers: header.inter_pair.rbf_centers,
            rbf_sigma: header.inter_pair.rbf_sigma,
            weights: ip_weights,
        };

        let inter_manybody = match header.inter_manybody {
            Some(mb_hdr) => Some(decode_binary_ace(
                &header.metadata,
                mb_hdr,
                bytes,
                &mut cursor,
            )?),
            None => None,
        };

        let pot = Self {
            metadata: header.metadata,
            intra,
            inter_pair,
            inter_manybody,
        };
        pot.validate()?;
        Ok(pot)
    }

    /// Serializes this [`TwoScaleDeltaPotential`] into compact `EDELTA01` binary bytes.
    ///
    /// When `mixed_f16` is `true`, MLP weight matrices (`w1`, `w2`, `w_out`) are stored in
    /// IEEE-754 `f16` while standardization vectors, biases (`b1`, `b2`, `b_out`), and
    /// `inter_pair` weights remain in full `f32` (~`11×` smaller than `f64` JSON with `< 0.1 meV/Å`
    /// difference).
    pub fn to_edelta_bytes(&self, mixed_f16: bool) -> Result<Vec<u8>, DeltaPotentialError> {
        self.validate()?;
        let header = BinaryDeltaHeader {
            metadata: self.metadata.clone(),
            intra: encode_binary_ace_header(&self.intra, mixed_f16),
            inter_pair: BinaryInterPairHeader {
                species: self.inter_pair.species.clone(),
                r_cut: self.inter_pair.r_cut,
                rbf_centers: self.inter_pair.rbf_centers.clone(),
                rbf_sigma: self.inter_pair.rbf_sigma,
            },
            inter_manybody: self
                .inter_manybody
                .as_ref()
                .map(|mb| encode_binary_ace_header(mb, mixed_f16)),
        };
        let header_bytes = serde_json::to_vec(&header)?;
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| DeltaPotentialError::InvalidModel("header exceeds 4 GiB".to_owned()))?;
        let mut out = Vec::with_capacity(12 + header_bytes.len() + self.parameter_count() * 4);
        out.extend_from_slice(EDELTA_MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        append_binary_ace_tensors(&mut out, &self.intra, mixed_f16);
        for &w in &self.inter_pair.weights {
            out.extend_from_slice(&(w as f32).to_le_bytes());
        }
        if let Some(mb) = &self.inter_manybody {
            append_binary_ace_tensors(&mut out, mb, mixed_f16);
        }
        Ok(out)
    }

    /// Loads and validates a serialized [`TwoScaleDeltaPotential`] JSON file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, DeltaPotentialError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a serialized [`TwoScaleDeltaPotential`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, DeltaPotentialError> {
        let pot: Self = serde_json::from_str(json)?;
        pot.validate()?;
        Ok(pot)
    }

    /// Returns `Ok(())` if every element in `elements` is supported by all sub-models,
    /// or `Err(first_unsupported)` otherwise.
    pub fn check_elements_supported(&self, elements: &[Element]) -> Result<(), Element> {
        for &el in elements {
            if !self.intra.species.contains(&el) || !self.inter_pair.species.contains(&el) {
                return Err(el);
            }
            if let Some(mb) = &self.inter_manybody
                && !mb.species.contains(&el)
            {
                return Err(el);
            }
        }
        Ok(())
    }

    /// Human-readable comma-separated species list supported by this potential (e.g. `"C, H"`).
    #[must_use]
    pub fn supported_species_label(&self) -> String {
        self.intra
            .species
            .iter()
            .map(|e| e.symbol())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Evaluates only the inter-part steric/vdW residual (`inter_pair` + optional `inter_manybody`).
    ///
    /// Every returned force vector on an atom in part `P` originates strictly from atoms in parts
    /// `Q != P`, making it directly usable for Newton's third-law inter-part blocking force and
    /// torque tallies.
    pub fn evaluate_inter_part(
        &self,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
    ) -> Result<(f64, Vec<DVec3>), DeltaPotentialError> {
        let (mut inter_e, mut forces) = self.inter_pair.evaluate(positions, elements, part_ids)?;
        if let Some(mb) = &self.inter_manybody {
            let mb_eval = mb.evaluate_scoped(
                positions,
                elements,
                Some(part_ids),
                NeighborScope::InterPartZeroAnchored,
            )?;
            inter_e += mb_eval.total_energy_ev;
            for (dst, &f_mb) in forces.iter_mut().zip(&mb_eval.forces) {
                *dst += f_mb;
            }
        }
        Ok((inter_e, forces))
    }

    /// Validates all sub-models and schema invariants.
    pub fn validate(&self) -> Result<(), DeltaPotentialError> {
        if self.metadata.schema_version != DELTA_POTENTIAL_SCHEMA_VERSION {
            return Err(DeltaPotentialError::InvalidModel(format!(
                "unsupported schema_version {} (expected {})",
                self.metadata.schema_version, DELTA_POTENTIAL_SCHEMA_VERSION
            )));
        }
        self.intra.validate()?;
        self.inter_pair.validate()?;
        if let Some(mb) = &self.inter_manybody {
            mb.validate()?;
        }
        Ok(())
    }

    /// Total scalar parameter count across intra-part and inter-part models.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.intra.parameter_count()
            + self.inter_pair.parameter_count()
            + self
                .inter_manybody
                .as_ref()
                .map_or(0, DeltaAceMlpPotential::parameter_count)
    }

    /// Evaluates both intra-part covalent and inter-part steric/vdW residuals conservatively.
    pub fn evaluate(
        &self,
        positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
    ) -> Result<TwoScaleDeltaEvaluation, DeltaPotentialError> {
        let intra_eval = self.intra.evaluate_scoped(
            positions,
            elements,
            Some(part_ids),
            NeighborScope::IntraPart,
        )?;
        let (inter_pair_e, mut forces) = self.inter_pair.evaluate(positions, elements, part_ids)?;

        for (dst, &f_intra) in forces.iter_mut().zip(&intra_eval.forces) {
            *dst += f_intra;
        }

        let mut inter_e = inter_pair_e;
        if let Some(mb) = &self.inter_manybody {
            let mb_eval = mb.evaluate_scoped(
                positions,
                elements,
                Some(part_ids),
                NeighborScope::InterPartZeroAnchored,
            )?;
            inter_e += mb_eval.total_energy_ev;
            for (dst, &f_mb) in forces.iter_mut().zip(&mb_eval.forces) {
                *dst += f_mb;
            }
        }

        Ok(TwoScaleDeltaEvaluation {
            total_energy_ev: intra_eval.total_energy_ev + inter_e,
            intra_energy_ev: intra_eval.total_energy_ev,
            inter_energy_ev: inter_e,
            forces,
        })
    }
}

/// Evaluates `eutactic`'s UFF baseline plus a conservative [`TwoScaleDeltaPotential`] residual.
pub fn evaluate_forces_with_two_scale_delta(
    topo: &ForceFieldTopology,
    positions: &[DVec3],
    elements: &[Element],
    part_ids: &[u16],
    delta: &TwoScaleDeltaPotential,
) -> Result<ForceEvaluation, DeltaPotentialError> {
    let mut base = evaluate_forces(topo, positions);
    let corr = delta.evaluate(positions, elements, part_ids)?;

    let mut max_f = 0.0_f64;
    let mut sum_f2 = 0.0_f64;
    let mut mobile = 0usize;

    for i in 0..base.forces.len() {
        let is_frozen = topo.frozen.get(i).copied().unwrap_or(false);
        if let (Some(f_base), Some(&f_delta)) = (base.forces.get_mut(i), corr.forces.get(i)) {
            if is_frozen {
                *f_base = DVec3::ZERO;
            } else {
                *f_base += f_delta;
                let mag2 = f_base.length_squared();
                let mag = mag2.sqrt();
                max_f = max_f.max(mag);
                sum_f2 += mag2;
                mobile += 1;
            }
            if let Some(f_mag) = base.per_atom_force_mag.get_mut(i) {
                *f_mag = f_base.length() as f32;
            }
        }
    }

    let rms_f = if mobile > 0 {
        (sum_f2 / mobile as f64).sqrt()
    } else {
        0.0
    };
    base.energy = EnergyBreakdown {
        total_ev: base.energy.total_ev + corr.total_energy_ev,
        bond_ev: base.energy.bond_ev,
        angle_ev: base.energy.angle_ev,
        vdw_ev: base.energy.vdw_ev,
        max_force_ev_a: max_f,
        rms_force_ev_a: rms_f,
    };
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    /// Deterministic PRNG (xorshift64*) for reproducible synthetic weight tests.
    struct Rng(u64);
    impl Rng {
        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let u =
                (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
            2.0 * u - 1.0
        }
    }

    fn make_random_ch_potential(seed: u64) -> DeltaAceMlpPotential {
        let mut rng = Rng(seed);
        let rbf0_centers = vec![0.9, 1.3, 1.7, 2.1, 2.5, 2.9, 3.4, 3.9];
        let rbf1_centers = vec![1.0, 1.7, 2.4, 3.2];
        let rbf2_centers = vec![1.0, 1.7, 2.4, 3.2];
        let s = 2usize;
        let p = s * (s + 1) / 2;
        let d = s * rbf0_centers.len() + p * rbf1_centers.len() + p * rbf2_centers.len();
        let h = 16usize;

        let mut make_mlp = || SpeciesMlp {
            feat_mean: (0..d).map(|_| 0.2 * rng.next_f64()).collect(),
            feat_inv_std: (0..d).map(|_| 0.8 + 0.4 * rng.next_f64().abs()).collect(),
            w1: (0..(h * d)).map(|_| 0.35 * rng.next_f64()).collect(),
            b1: (0..h).map(|_| 0.2 * rng.next_f64()).collect(),
            w2: (0..(h * h)).map(|_| 0.35 * rng.next_f64()).collect(),
            b2: (0..h).map(|_| 0.2 * rng.next_f64()).collect(),
            w_out: (0..h).map(|_| 0.5 * rng.next_f64()).collect(),
            b_out: 0.3 * rng.next_f64(),
        };

        let pot = DeltaAceMlpPotential {
            metadata: DeltaPotentialMetadata {
                schema_version: DELTA_POTENTIAL_SCHEMA_VERSION,
                name: "test-ch-ace-mlp".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                teacher: "synthetic".to_owned(),
                notes: "unit test".to_owned(),
            },
            species: vec![Element::C, Element::H],
            r_cut: 4.5,
            rbf0_centers,
            rbf0_sigma: 0.45,
            rbf1_centers,
            rbf1_sigma: 0.55,
            rbf2_centers,
            rbf2_sigma: 0.55,
            hidden_dim: h,
            species_mlps: vec![make_mlp(), make_mlp()],
        };
        pot.validate().expect("synthetic potential must validate");
        pot
    }

    fn sample_hydrocarbon_cluster() -> (Vec<DVec3>, Vec<Element>) {
        let positions = vec![
            DVec3::new(0.00, 0.00, 0.00),
            DVec3::new(1.52, 0.05, -0.04),
            DVec3::new(-0.54, 1.43, 0.07),
            DVec3::new(-0.48, -0.71, 1.29),
            DVec3::new(-0.51, -0.74, -1.25),
            DVec3::new(2.05, 0.99, 0.21),
            DVec3::new(2.09, -0.82, -0.35),
            DVec3::new(-1.58, 1.51, 0.14),
            DVec3::new(0.11, 2.24, -0.59),
            DVec3::new(-0.92, -0.25, 2.18),
        ];
        let elements = vec![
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
        ];
        (positions, elements)
    }

    #[test]
    fn analytical_forces_match_central_finite_differences() {
        let pot = make_random_ch_potential(0xDEAD_BEEF_1234_5678);
        let (mut pos, elems) = sample_hydrocarbon_cluster();
        let eval = pot.evaluate(&pos, &elems).expect("evaluate");

        let eps = 1e-6_f64;
        let mut max_err = 0.0_f64;
        for i in 0..pos.len() {
            for axis in 0..3 {
                let orig = pos[i];
                let mut plus = orig;
                let mut minus = orig;
                match axis {
                    0 => {
                        plus.x += eps;
                        minus.x -= eps;
                    }
                    1 => {
                        plus.y += eps;
                        minus.y -= eps;
                    }
                    _ => {
                        plus.z += eps;
                        minus.z -= eps;
                    }
                }
                pos[i] = plus;
                let e_plus = pot.evaluate(&pos, &elems).expect("plus").total_energy_ev;
                pos[i] = minus;
                let e_minus = pot.evaluate(&pos, &elems).expect("minus").total_energy_ev;
                pos[i] = orig;

                let fd_force = -(e_plus - e_minus) / (2.0 * eps);
                let ana_force = match axis {
                    0 => eval.forces[i].x,
                    1 => eval.forces[i].y,
                    _ => eval.forces[i].z,
                };
                max_err = max_err.max((ana_force - fd_force).abs());
            }
        }
        assert!(
            max_err < 1e-7,
            "analytical vs finite-difference force mismatch: {max_err:.3e} eV/Å"
        );
    }

    #[test]
    fn satisfies_e3_invariance_equivariance_and_newton_third_law() {
        let pot = make_random_ch_potential(0xCAFE_BABE_9876_5432);
        let (pos, elems) = sample_hydrocarbon_cluster();
        let eval0 = pot.evaluate(&pos, &elems).expect("eval0");

        // Net force and net torque must vanish identically.
        let net_force: DVec3 = eval0.forces.iter().copied().sum();
        let net_torque: DVec3 = pos
            .iter()
            .zip(&eval0.forces)
            .map(|(&r, &f)| r.cross(f))
            .sum();
        assert!(net_force.length() < 1e-12, "net force = {net_force:?}");
        assert!(net_torque.length() < 1e-12, "net torque = {net_torque:?}");

        // Arbitrary rigid rotation + translation.
        let rot = DQuat::from_euler(glam::EulerRot::XYZ, 0.73, -1.19, 2.04);
        let shift = DVec3::new(11.4, -7.2, 3.9);
        let pos_rot: Vec<DVec3> = pos.iter().map(|&p| rot * p + shift).collect();
        let eval1 = pot.evaluate(&pos_rot, &elems).expect("eval1");

        assert!(
            (eval0.total_energy_ev - eval1.total_energy_ev).abs() < 1e-12,
            "energy not E(3)-invariant"
        );
        let max_rot_err = eval0
            .forces
            .iter()
            .zip(&eval1.forces)
            .map(|(&f0, &f1)| (rot * f0 - f1).length())
            .fold(0.0_f64, f64::max);
        assert!(
            max_rot_err < 1e-12,
            "forces not E(3)-equivariant: {max_rot_err:.3e}"
        );
    }

    #[test]
    fn json_roundtrip_preserves_evaluation() {
        let pot = make_random_ch_potential(0x1337_C0DE);
        let json = serde_json::to_string(&pot).expect("serialize");
        let loaded = DeltaAceMlpPotential::from_json_str(&json).expect("deserialize");
        let (pos, elems) = sample_hydrocarbon_cluster();
        let e0 = pot.evaluate(&pos, &elems).expect("e0");
        let e1 = loaded.evaluate(&pos, &elems).expect("e1");
        assert!((e0.total_energy_ev - e1.total_energy_ev).abs() < 1e-12);
    }

    #[test]
    fn two_scale_potential_matches_finite_differences_and_isolates_rigid_slip() {
        let intra = make_random_ch_potential(0x1111_2222_3333_4444);
        let inter_mb = make_random_ch_potential(0x5555_6666_7777_8888);
        let inter_pair = InterPartPairPotential {
            species: vec![Element::C, Element::H],
            r_cut: 6.0,
            rbf_centers: vec![2.0, 2.8, 3.6, 4.4, 5.2],
            rbf_sigma: 0.6,
            weights: vec![
                0.08, -0.03, 0.02, -0.01, 0.005, // CC
                0.06, -0.025, 0.015, -0.008, 0.003, // CH
                0.04, -0.015, 0.01, -0.005, 0.002, // HH
            ],
        };
        let two_scale = TwoScaleDeltaPotential {
            metadata: DeltaPotentialMetadata {
                schema_version: DELTA_POTENTIAL_SCHEMA_VERSION,
                name: "test-two-scale".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                teacher: "synthetic".to_owned(),
                notes: "two-scale finite-diff & slip isolation test".to_owned(),
            },
            intra,
            inter_pair,
            inter_manybody: Some(inter_mb),
        };
        two_scale.validate().expect("two-scale validates");

        // Two small molecules separated by ~2.5 Å with distinct part_ids (0 and 1).
        let (part0, elems0) = sample_hydrocarbon_cluster();
        let mut pos = part0.clone();
        let mut elems = elems0.clone();
        let mut part_ids = vec![0u16; part0.len()];
        let shift = DVec3::new(0.4, -0.3, 4.3);
        for (&p, &el) in part0.iter().zip(&elems0) {
            pos.push(p + shift);
            elems.push(el);
            part_ids.push(1);
        }

        let eval = two_scale.evaluate(&pos, &elems, &part_ids).expect("eval");

        // 1. Exact Newton's 3rd law and torque cancellation.
        let net_f: DVec3 = eval.forces.iter().copied().sum();
        let net_t: DVec3 = pos
            .iter()
            .zip(&eval.forces)
            .map(|(&r, &f)| r.cross(f))
            .sum();
        assert!(net_f.length() < 1e-12, "net force = {net_f:?}");
        assert!(net_t.length() < 1e-12, "net torque = {net_t:?}");

        // 2. Central finite-difference check across atoms from both parts.
        let eps = 1e-6_f64;
        let mut max_err = 0.0_f64;
        for i in [0usize, 4, 10, 14] {
            for axis in 0..3 {
                let orig = pos[i];
                let mut plus = orig;
                let mut minus = orig;
                match axis {
                    0 => {
                        plus.x += eps;
                        minus.x -= eps;
                    }
                    1 => {
                        plus.y += eps;
                        minus.y -= eps;
                    }
                    _ => {
                        plus.z += eps;
                        minus.z -= eps;
                    }
                }
                pos[i] = plus;
                let e_plus = two_scale
                    .evaluate(&pos, &elems, &part_ids)
                    .expect("plus")
                    .total_energy_ev;
                pos[i] = minus;
                let e_minus = two_scale
                    .evaluate(&pos, &elems, &part_ids)
                    .expect("minus")
                    .total_energy_ev;
                pos[i] = orig;

                let fd_f = -(e_plus - e_minus) / (2.0 * eps);
                let ana_f = match axis {
                    0 => eval.forces[i].x,
                    1 => eval.forces[i].y,
                    _ => eval.forces[i].z,
                };
                max_err = max_err.max((ana_f - fd_f).abs());
            }
        }
        assert!(
            max_err < 1e-7,
            "two-scale analytical vs FD mismatch: {max_err:.3e} eV/Å"
        );

        // 3. Rigid slip invariance: moving part 1 rigidly leaves `intra_energy_ev` IDENTICALLY constant!
        let mut pos_slid = pos.clone();
        for (i, p) in pos_slid.iter_mut().enumerate() {
            if part_ids[i] == 1 {
                *p += DVec3::new(1.2, 0.5, 0.0);
            }
        }
        let eval_slid = two_scale
            .evaluate(&pos_slid, &elems, &part_ids)
            .expect("slid");
        assert!(
            (eval.intra_energy_ev - eval_slid.intra_energy_ev).abs() < 1e-13,
            "intra energy leaked across rigid slip!"
        );

        // 4. Far separation (> r_cut_inter): inter_energy_ev vanishes identically to 0.0!
        let mut pos_far = pos.clone();
        for (i, p) in pos_far.iter_mut().enumerate() {
            if part_ids[i] == 1 {
                *p += DVec3::new(0.0, 0.0, 50.0);
            }
        }
        let eval_far = two_scale
            .evaluate(&pos_far, &elems, &part_ids)
            .expect("far");
        assert!(
            eval_far.inter_energy_ev.abs() < 1e-14,
            "inter energy did not vanish at far separation: {}",
            eval_far.inter_energy_ev
        );
    }

    #[test]
    fn edelta_binary_roundtrip_and_bundled_dft_hetero_load() {
        #[cfg(feature = "bundled-dft-hetero")]
        {
            let dft = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
                .expect("bundled 9-element DFT .edelta pack must load");
            assert_eq!(dft.intra.species.len(), 9);
            assert_eq!(dft.intra.descriptor_dim(), 252);

            let pos = vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(1.54, 0.0, 0.0),
                DVec3::new(0.0, 1.88, 0.0),
                DVec3::new(-1.77, 0.0, 0.0),
                DVec3::new(0.2, 0.1, 4.1),
            ];
            let elems = vec![Element::C, Element::O, Element::Si, Element::Cl, Element::S];
            let pids = vec![0, 0, 0, 0, 1];
            let ref_eval = dft.evaluate(&pos, &elems, &pids).expect("eval ref");

            // Round-trip via f32 binary and mixed f16 binary and verify exact/tight parity.
            let bytes_f32 = dft.to_edelta_bytes(false).expect("encode f32");
            let dec_f32 = TwoScaleDeltaPotential::from_bytes(&bytes_f32).expect("decode f32");
            let eval_f32 = dec_f32.evaluate(&pos, &elems, &pids).expect("eval f32");
            assert!((ref_eval.total_energy_ev - eval_f32.total_energy_ev).abs() < 1e-6);

            let bytes_f16 = dft.to_edelta_bytes(true).expect("encode f16");
            assert!(bytes_f16.len() < bytes_f32.len());
            let dec_f16 = TwoScaleDeltaPotential::from_bytes(&bytes_f16).expect("decode f16");
            let eval_f16 = dec_f16.evaluate(&pos, &elems, &pids).expect("eval f16");
            assert!((ref_eval.total_energy_ev - eval_f16.total_energy_ev).abs() < 1e-4);
            for (a, b) in ref_eval.forces.iter().zip(&eval_f16.forces) {
                assert!((*a - *b).length() < 1e-4);
            }
        }
    }
}

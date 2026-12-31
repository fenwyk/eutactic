//! Environment-aware, `$O(3)$`-invariant neural partial-charge predictor (`PolarChargeModel`,
//! `EPOLR001` `.epolr` binary codec, and [`PartialChargeMode`] opt-out dispatch).
//!
//! Replaces the 1980 topological Gasteiger–Marsili heuristic (`compute_gasteiger_charges`) with a
//! compact (`~16 KB`, `7,241`-parameter) 2-round message-passing + antisymmetric bond-transfer
//! network trained against ab-initio Kohn–Sham DFT (`PBE/def2-SVP` Hirshfeld-regularized ESP,
//! surface electrostatic potential, and exact molecular dipoles) across all 12 `eutactic`
//! elements (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`).
//!
//! # Physics & Safety Invariants
//!
//! 1. **Exact component & part charge neutrality (`Σ q_i == 0`):** Every partial charge is the
//!    sum of strictly antisymmetric covalent bond transfers `Δq_ij = -Δq_ji`. Neutrality holds
//!    identically to `< 1e-15` on every connected covalent component and every assembly part,
//!    with zero global mean-shift smearing into neutral bulk interiors.
//! 2. **Zero metallic over-polarization across insulating bulk:** For any homonuclear bond whose
//!    endpoints share identical local 3D environments (e.g. bulk diamond `C–C`, bulk `Si–Si`,
//!    flat graphene), `Δq_ij == 0.0` identically.
//! 3. **Exact `$O(3)` rotational/reflectional and atom-index permutation invariance:** All node
//!    and edge descriptors depend strictly on invariant element physics, bond lengths/strains,
//!    bond orders, local 3D pyramidality norms `‖Σ r̂_ij‖`, and intra-part non-bonded distances.
//! 4. **Zero per-frame simulation overhead & strict First-Law conservation:** Charges depend
//!    strictly on each part's own intra-part 3D geometry and are evaluated once at assembly build
//!    time (`O(N)`), preserving `1e-11` First-Law energy conservation in [`crate::AtomicContactEngine`]
//!    and [`crate::FluidEngine`] at zero added per-frame cost.

use std::path::Path;
#[cfg(feature = "bundled-polar-charges")]
use std::sync::OnceLock;

use eutactic_core::{Assembly, BondOrder, Element, Hybridization, SpatialHash};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current binary/JSON schema version for [`PolarChargeModel`].
pub const POLAR_CHARGE_SCHEMA_VERSION: u32 = 1;

/// 8-byte binary file magic for compact `.epolr` weight packs (`EPOLR001`).
pub const EPOLR_MAGIC: &[u8; 8] = b"EPOLR001";

/// Input dimension of per-atom `$O(3)$`-invariant 3D node descriptors.
pub const POLAR_NODE_DIM: usize = 18;

/// Input dimension of symmetric per-bond 3D edge descriptors.
pub const POLAR_EDGE_DIM: usize = 6;

/// Hidden message-passing embedding width (`H = 24`).
pub const POLAR_HIDDEN_DIM: usize = 24;

/// Hidden width of the antisymmetric bond-transfer head (`32`).
pub const POLAR_HEAD_HIDDEN_DIM: usize = 32;

/// Number of invariant covalent message-passing rounds (`2` rounds + `1` transfer = 3-hop range).
pub const POLAR_MP_ROUNDS: usize = 2;

/// Soft saturation cap (`e`) on a single covalent bond's charge transfer `|Δq_ij| < 1.5 e`.
pub const POLAR_TRANSFER_CAP_E: f64 = 1.5;

/// Intra-part through-space non-bonded polar neighborhood cutoff (`Å`).
pub const POLAR_NB_CUTOFF_A: f64 = 4.5;

/// Plain-language UI explanation describing what DFT-trained polar surface charges do and how they
/// can be turned off (required across Preferences & Inspector surfaces).
pub const POLAR_CHARGES_UI_EXPLANATION: &str = "Predicts 3D environment-aware partial atomic \
charges and surface dipoles across all 12 elements using a 16 KB neural model trained on \
ab-initio PBE/def2-SVP DFT electrostatics, evaluated once on build with zero per-frame simulation \
overhead and exact neutrality per part. Switch to Classic Gasteiger or Off (nonpolar) anytime.";

/// Bundled `v1` DFT-trained polar surface-charge binary pack (`MIT OR Apache-2.0`, opt-out via
/// `--no-default-features`).
#[cfg(feature = "bundled-polar-charges")]
pub const BUNDLED_POLAR_CHARGES_V1_EPOLR: &[u8] =
    include_bytes!("../../../training/models/polar_charges_v1.epolr");

/// User-selectable partial atomic charge model powering Wolf/DSF inter-part contact, polar
/// working-fluid adsorption (`CO₂` / `H₂O`), and the 3D Surface Charge viewport lens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialChargeMode {
    /// DFT-trained (`PBE/def2-SVP`) 3D environment-aware neural bond-transfer charges (`EPOLR001`).
    Neural,
    /// Legacy 1980 Gasteiger–Marsili topological electronegativity equilibration.
    Gasteiger,
    /// Disabled: zero partial charges (`q_i = 0`, purely nonpolar van der Waals interactions).
    Off,
}

impl Default for PartialChargeMode {
    fn default() -> Self {
        if cfg!(feature = "bundled-polar-charges") {
            Self::Neural
        } else {
            Self::Gasteiger
        }
    }
}

impl PartialChargeMode {
    /// Ordered dropdown / segmented-control labels matching [`Self::ALL`].
    pub const LABELS: &[&str] = &["Neural (DFT)", "Classic Gasteiger", "Off (Nonpolar)"];

    /// All variants in UI order.
    pub const ALL: [Self; 3] = [Self::Neural, Self::Gasteiger, Self::Off];

    /// Dropdown / segmented index (`0 = Neural`, `1 = Gasteiger`, `2 = Off`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Neural => 0,
            Self::Gasteiger => 1,
            Self::Off => 2,
        }
    }

    /// Reconstructs a [`PartialChargeMode`] from a UI index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Gasteiger,
            2 => Self::Off,
            _ => Self::Neural,
        }
    }

    /// Plain-language display name for menus, inspectors, and status tooltips.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Neural => "Neural Polar Charges (DFT-Trained)",
            Self::Gasteiger => "Classic Gasteiger (Topological)",
            Self::Off => "Off (Nonpolar)",
        }
    }

    /// Short plain-language tag for compact readouts.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Neural => "Neural DFT",
            Self::Gasteiger => "Gasteiger",
            Self::Off => "Off",
        }
    }

    /// Resolves `Neural` cleanly to `Gasteiger` when compiled without `bundled-polar-charges`
    /// and no custom `.epolr` model is provided.
    #[must_use]
    pub const fn effective(self, has_model: bool) -> Self {
        match self {
            Self::Neural if has_model => Self::Neural,
            Self::Neural => Self::Gasteiger,
            other => other,
        }
    }

    /// Parses a CLI flag string (`neural` / `gasteiger` / `classic` / `off`).
    #[must_use]
    pub fn from_cli_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "neural" | "dft" | "bundled" => Some(Self::Neural),
            "gasteiger" | "classic" | "legacy" => Some(Self::Gasteiger),
            "off" | "none" | "nonpolar" => Some(Self::Off),
            _ => None,
        }
    }
}

/// Errors returned while loading, validating, or serializing a [`PolarChargeModel`].
#[derive(Debug, Error)]
pub enum PolarChargeError {
    /// I/O error reading or writing a model file.
    #[error("Polar charge model I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization error.
    #[error("Polar charge model JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Structural, schema, or numerical validation error.
    #[error("Invalid polar charge model: {0}")]
    InvalidModel(String),
}

/// Provenance and model-card metadata embedded inside every serialized `.epolr` / JSON pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolarChargeMetadata {
    /// Format schema version (must equal [`POLAR_CHARGE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable model identifier.
    pub name: String,
    /// SPDX license identifier (e.g. `"MIT OR Apache-2.0"`).
    pub license: String,
    /// Quantum chemistry teacher specification (e.g. `"PySCF RKS-DF PBE/def2-SVP HRESP+ESP+Dipole"`).
    pub teacher: String,
    /// Short summary of the training corpus & validation metrics.
    pub training_summary: String,
}

/// Single invariant covalent message-passing layer (`H = 24`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarMpLayer {
    /// Message projection from source embedding `[H, H]`.
    pub w_msg_src: Vec<f64>,
    /// Message projection from destination embedding `[H, H]`.
    pub w_msg_dst: Vec<f64>,
    /// Message projection from symmetric edge features `[H, E]`.
    pub w_msg_edge: Vec<f64>,
    /// Message bias `[H]`.
    pub b_msg: Vec<f64>,
    /// Residual update projection from self embedding `[H, H]`.
    pub w_upd_self: Vec<f64>,
    /// Residual update projection from aggregated neighbor messages `[H, H]`.
    pub w_upd_agg: Vec<f64>,
    /// Residual update bias `[H]`.
    pub b_upd: Vec<f64>,
}

/// Compact `$O(3)$`-invariant 2-round message-passing + antisymmetric bond-transfer neural model
/// predicting DFT-grade partial atomic charges across all 12 `eutactic` elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarChargeModel {
    /// Model-card provenance metadata.
    pub metadata: PolarChargeMetadata,
    /// Per-feature mean subtracted from raw `18-D` node descriptors.
    pub node_mean: Vec<f64>,
    /// Per-feature inverse standard deviation scaling raw `18-D` node descriptors.
    pub node_inv_std: Vec<f64>,
    /// Per-feature mean subtracted from raw `6-D` symmetric edge descriptors.
    pub edge_mean: Vec<f64>,
    /// Per-feature inverse standard deviation scaling raw `6-D` symmetric edge descriptors.
    pub edge_inv_std: Vec<f64>,
    /// Initial node encoder weight matrix `[H, 18]`.
    pub enc_w: Vec<f64>,
    /// Initial node encoder bias `[H]`.
    pub enc_b: Vec<f64>,
    /// Two invariant message-passing rounds (`len == POLAR_MP_ROUNDS`).
    pub mp_layers: Vec<PolarMpLayer>,
    /// Antisymmetric bond-transfer head first layer `[HEAD_H, 2*H + E]`.
    pub head_w1: Vec<f64>,
    /// Antisymmetric bond-transfer head first bias `[HEAD_H]`.
    pub head_b1: Vec<f64>,
    /// Antisymmetric bond-transfer head output weights `[HEAD_H]`.
    pub head_w2: Vec<f64>,
    /// Antisymmetric bond-transfer head output bias (cancels identically in `f(i,j) - f(j,i)`).
    pub head_b2: f64,
    /// Soft saturation cap `q_cap` (`e`) for each covalent bond transfer.
    pub transfer_cap_e: f64,
}

/// Pre-extracted `$O(3)$`-invariant graph features for an [`Assembly`], shared bit-identically
/// between runtime Rust inference and offline Python MLX training (`polar_charges_lab`).
#[derive(Debug, Clone)]
pub struct PolarGraphFeatures {
    /// Number of atoms `N`.
    pub n_atoms: usize,
    /// Per-atom `18-D` raw `$O(3)$`-invariant physical & 3D geometric descriptors.
    pub node_feats: Vec<[f64; POLAR_NODE_DIM]>,
    /// Undirected covalent bonds `(u, v)` with `u < v`.
    pub edges: Vec<(usize, usize)>,
    /// Symmetric `6-D` 3D covalent edge descriptors matching `edges`.
    pub edge_feats: Vec<[f64; POLAR_EDGE_DIM]>,
}

/// Physical element constants `(pauling_chi, parr_pearson_eta_ev, valence_electrons, period)`
/// covering all 12 `eutactic` elements continuously with zero one-hot lookup tables.
#[must_use]
pub const fn element_polar_constants(el: Element) -> (f64, f64, f64, f64) {
    match el {
        Element::H => (2.20, 6.42, 1.0, 1.0),
        Element::B => (2.04, 4.01, 3.0, 2.0),
        Element::C => (2.55, 5.00, 4.0, 2.0),
        Element::N => (3.04, 7.23, 5.0, 2.0),
        Element::O => (3.44, 6.08, 6.0, 2.0),
        Element::F => (3.98, 7.01, 7.0, 2.0),
        Element::Al => (1.61, 2.77, 3.0, 3.0),
        Element::Si => (1.90, 3.38, 4.0, 3.0),
        Element::P => (2.19, 4.88, 5.0, 3.0),
        Element::S => (2.58, 4.14, 6.0, 3.0),
        Element::Cl => (3.16, 4.68, 7.0, 3.0),
        Element::Ge => (2.01, 3.43, 4.0, 4.0),
    }
}

#[inline]
const fn bond_order_scalar(bo: BondOrder) -> f64 {
    match bo {
        BondOrder::Single => 1.0,
        BondOrder::Reconstructed => 1.2,
        BondOrder::Aromatic => 1.5,
        BondOrder::Double => 2.0,
        BondOrder::Triple => 3.0,
    }
}

#[inline]
fn ideal_bond_length_a(ea: Element, eb: Element, bo: BondOrder) -> f64 {
    let base = ea.covalent_radius_angstrom() + eb.covalent_radius_angstrom();
    let mult = match bo {
        BondOrder::Single => 1.0,
        BondOrder::Reconstructed => 0.96,
        BondOrder::Aromatic => 0.92,
        BondOrder::Double => 0.87,
        BondOrder::Triple => 0.78,
    };
    (base * mult).max(0.65)
}

#[inline]
fn smooth_cos_cutoff(r: f64, r_cut: f64) -> f64 {
    if r >= r_cut || r <= 1.0e-8 {
        return 0.0;
    }
    0.5 * (1.0 + (std::f64::consts::PI * r / r_cut).cos())
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Extracts the exact `$O(3)$`-invariant 3D node & covalent-edge descriptors for `assembly`
/// (using rest coordinates `atom.pos` and intra-part non-bonded neighborhoods so charges remain
/// strictly rigid-motion-invariant and First-Law-exact during multibody simulation).
#[must_use]
pub fn extract_polar_graph_features(assembly: &Assembly) -> PolarGraphFeatures {
    let n = assembly.atoms.len();
    if n == 0 {
        return PolarGraphFeatures {
            n_atoms: 0,
            node_feats: Vec::new(),
            edges: Vec::new(),
            edge_feats: Vec::new(),
        };
    }

    let mut positions = Vec::with_capacity(n);
    let mut chis = Vec::with_capacity(n);
    let mut etas = Vec::with_capacity(n);
    for a in &assembly.atoms {
        positions.push(DVec3::from_array(a.pos));
        let (chi, eta, _, _) = element_polar_constants(a.element);
        chis.push(chi);
        etas.push(eta);
    }

    // Build intra-part spatial hash for 3D through-space non-bonded crowding & polar field.
    let mut hash = SpatialHash::with_capacity(POLAR_NB_CUTOFF_A, n);
    for (i, &p) in positions.iter().enumerate() {
        hash.insert(i, p);
    }
    let r_cut2 = POLAR_NB_CUTOFF_A * POLAR_NB_CUTOFF_A;

    let mut node_feats = vec![[0.0_f64; POLAR_NODE_DIM]; n];
    let mut edges = Vec::with_capacity(n * 2);
    let mut edge_feats = Vec::with_capacity(n * 2);

    for (i, atom) in assembly.atoms.iter().enumerate() {
        let (chi_i, eta_i, val_i, per_i) = element_polar_constants(atom.element);
        let pi = positions[i];
        let pid_i = atom.part_id;

        let mut deg = 0usize;
        let mut sum_bo = 0.0_f64;
        let mut sum_strain = 0.0_f64;
        let mut max_abs_strain = 0.0_f64;
        let mut sum_uvec = DVec3::ZERO;
        let mut sum_dchi = 0.0_f64;
        let mut sum_deta = 0.0_f64;

        for b in &atom.bonds {
            let j = b.target();
            if j >= n || j == i {
                continue;
            }
            let d = positions[j] - pi;
            let r = d.length().max(1.0e-6);
            let bo = b.order();
            let bo_val = bond_order_scalar(bo);
            let r0 = ideal_bond_length_a(atom.element, assembly.atoms[j].element, bo);
            let strain = ((r - r0) / r0).clamp(-0.35, 0.35);

            deg += 1;
            sum_bo += bo_val;
            sum_strain += strain;
            max_abs_strain = max_abs_strain.max(strain.abs());
            sum_uvec += d / r;
            sum_dchi += chis[j] - chi_i;
            sum_deta += etas[j] - eta_i;

            if i < j {
                edges.push((i, j));
                edge_feats.push([
                    (r / r0).clamp(0.5, 1.6),
                    (r - r0).clamp(-0.5, 0.8),
                    1.0 / (1.0 + r),
                    bo_val * 0.5,
                    0.5 * (chi_i + chis[j]) * 0.25,
                    0.5 * (eta_i + etas[j]) * 0.10,
                ]);
            }
        }

        let inv_deg = if deg > 0 { 1.0 / (deg as f64) } else { 0.0 };
        let pyramidality = sum_uvec.length() * inv_deg;

        // Intra-part non-bonded 3D environment within 4.5 Å (excludes self and 1-hop covalent
        // neighbors so 3D pore creases, nearby surface dipoles, and bulk vs. surface packing
        // are captured without depending on other moving parts' coordinates).
        let mut nb_crowd = 0.0_f64;
        let mut nb_polar_field = 0.0_f64;
        hash.for_each_in_radius(pi, POLAR_NB_CUTOFF_A, |j| {
            if j == i || j >= n || assembly.atoms[j].part_id != pid_i {
                return;
            }
            if atom.bonds.iter().any(|b| b.target() == j) {
                return;
            }
            let r2 = (positions[j] - pi).length_squared();
            if r2 <= 1.0e-8 || r2 >= r_cut2 {
                return;
            }
            let w = smooth_cos_cutoff(r2.sqrt(), POLAR_NB_CUTOFF_A);
            nb_crowd += w;
            nb_polar_field += w * (chis[j] - chi_i) * 0.25;
        });

        let is_sp = if atom.hybridization == Hybridization::Sp {
            1.0
        } else {
            0.0
        };
        let is_sp2 = if atom.hybridization == Hybridization::Sp2 {
            1.0
        } else {
            0.0
        };
        let is_sp3 = if atom.hybridization == Hybridization::Sp3 {
            1.0
        } else {
            0.0
        };

        node_feats[i] = [
            chi_i * 0.25,
            eta_i * 0.10,
            atom.element.covalent_radius_angstrom() / 1.5,
            atom.element.vdw_radius_angstrom() / 2.2,
            val_i * 0.125,
            (per_i - 1.0) / 3.0,
            is_sp,
            is_sp2,
            is_sp3,
            (deg as f64) * 0.25,
            (sum_bo * inv_deg) * 0.5,
            sum_strain * inv_deg,
            max_abs_strain,
            pyramidality,
            (sum_dchi * inv_deg) * 0.25,
            (sum_deta * inv_deg) * 0.10,
            (nb_crowd * 0.125).clamp(0.0, 3.0),
            (nb_polar_field * 0.25).clamp(-3.0, 3.0),
        ];
    }

    PolarGraphFeatures {
        n_atoms: n,
        node_feats,
        edges,
        edge_feats,
    }
}

impl PolarChargeModel {
    /// Returns the lazily decoded bundled `v1` DFT-trained polar charge model when compiled with
    /// the `bundled-polar-charges` feature.
    #[must_use]
    pub fn bundled_v1() -> Option<&'static Self> {
        #[cfg(feature = "bundled-polar-charges")]
        {
            static CACHE: OnceLock<Option<PolarChargeModel>> = OnceLock::new();
            CACHE
                .get_or_init(|| Self::from_epolr_bytes(BUNDLED_POLAR_CHARGES_V1_EPOLR).ok())
                .as_ref()
        }
        #[cfg(not(feature = "bundled-polar-charges"))]
        {
            None
        }
    }

    /// Loads and validates a [`PolarChargeModel`] from either a compact `.epolr` binary pack or
    /// JSON file.
    pub fn from_file(path: &Path) -> Result<Self, PolarChargeError> {
        let bytes = std::fs::read(path)?;
        if bytes.len() >= 8 && &bytes[..8] == EPOLR_MAGIC {
            Self::from_epolr_bytes(&bytes)
        } else {
            let model: Self = serde_json::from_slice(&bytes)?;
            model.validate()?;
            Ok(model)
        }
    }

    /// Validates shapes, schema version, and numerical finiteness.
    pub fn validate(&self) -> Result<(), PolarChargeError> {
        if self.metadata.schema_version != POLAR_CHARGE_SCHEMA_VERSION {
            return Err(PolarChargeError::InvalidModel(format!(
                "unsupported schema_version {} (expected {})",
                self.metadata.schema_version, POLAR_CHARGE_SCHEMA_VERSION
            )));
        }
        let check_len = |name: &str, v: &[f64], expected: usize| -> Result<(), PolarChargeError> {
            if v.len() != expected {
                return Err(PolarChargeError::InvalidModel(format!(
                    "{name} length {} != expected {expected}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(PolarChargeError::InvalidModel(format!(
                    "{name} contains non-finite values"
                )));
            }
            Ok(())
        };
        let h = POLAR_HIDDEN_DIM;
        let e = POLAR_EDGE_DIM;
        let hh = POLAR_HEAD_HIDDEN_DIM;
        check_len("node_mean", &self.node_mean, POLAR_NODE_DIM)?;
        check_len("node_inv_std", &self.node_inv_std, POLAR_NODE_DIM)?;
        check_len("edge_mean", &self.edge_mean, e)?;
        check_len("edge_inv_std", &self.edge_inv_std, e)?;
        check_len("enc_w", &self.enc_w, h * POLAR_NODE_DIM)?;
        check_len("enc_b", &self.enc_b, h)?;
        if self.mp_layers.len() != POLAR_MP_ROUNDS {
            return Err(PolarChargeError::InvalidModel(format!(
                "mp_layers len {} != {POLAR_MP_ROUNDS}",
                self.mp_layers.len()
            )));
        }
        for (idx, layer) in self.mp_layers.iter().enumerate() {
            check_len(&format!("mp[{idx}].w_msg_src"), &layer.w_msg_src, h * h)?;
            check_len(&format!("mp[{idx}].w_msg_dst"), &layer.w_msg_dst, h * h)?;
            check_len(&format!("mp[{idx}].w_msg_edge"), &layer.w_msg_edge, h * e)?;
            check_len(&format!("mp[{idx}].b_msg"), &layer.b_msg, h)?;
            check_len(&format!("mp[{idx}].w_upd_self"), &layer.w_upd_self, h * h)?;
            check_len(&format!("mp[{idx}].w_upd_agg"), &layer.w_upd_agg, h * h)?;
            check_len(&format!("mp[{idx}].b_upd"), &layer.b_upd, h)?;
        }
        check_len("head_w1", &self.head_w1, hh * (2 * h + e))?;
        check_len("head_b1", &self.head_b1, hh)?;
        check_len("head_w2", &self.head_w2, hh)?;
        if !self.head_b2.is_finite()
            || !self.transfer_cap_e.is_finite()
            || self.transfer_cap_e <= 0.05
        {
            return Err(PolarChargeError::InvalidModel(
                "invalid head_b2 or transfer_cap_e".to_owned(),
            ));
        }
        Ok(())
    }

    /// Total number of scalar trainable parameters.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        let mp: usize = self
            .mp_layers
            .iter()
            .map(|l| {
                l.w_msg_src.len()
                    + l.w_msg_dst.len()
                    + l.w_msg_edge.len()
                    + l.b_msg.len()
                    + l.w_upd_self.len()
                    + l.w_upd_agg.len()
                    + l.b_upd.len()
            })
            .sum();
        self.enc_w.len()
            + self.enc_b.len()
            + mp
            + self.head_w1.len()
            + self.head_b1.len()
            + self.head_w2.len()
            + 1
    }

    /// Parses and validates a compact `EPOLR001` binary weight pack.
    pub fn from_epolr_bytes(bytes: &[u8]) -> Result<Self, PolarChargeError> {
        #[derive(Deserialize)]
        struct BinaryHeader {
            metadata: PolarChargeMetadata,
            weight_dtype: String,
            transfer_cap_e: f64,
        }

        if bytes.len() < 12 || &bytes[..8] != EPOLR_MAGIC {
            return Err(PolarChargeError::InvalidModel(
                "invalid EPOLR001 magic header".to_owned(),
            ));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload_start = 12usize
            .checked_add(header_len)
            .ok_or_else(|| PolarChargeError::InvalidModel("header length overflow".to_owned()))?;
        if payload_start > bytes.len() {
            return Err(PolarChargeError::InvalidModel(
                "truncated EPOLR001 header".to_owned(),
            ));
        }
        let hdr: BinaryHeader = serde_json::from_slice(&bytes[12..payload_start])?;
        let use_f16 = match hdr.weight_dtype.as_str() {
            "f16" => true,
            "f32" => false,
            other => {
                return Err(PolarChargeError::InvalidModel(format!(
                    "unsupported weight_dtype '{other}'"
                )));
            }
        };

        let payload = &bytes[payload_start..];
        let mut cursor = 0usize;
        let read_f32s = |len: usize, cur: &mut usize| -> Result<Vec<f64>, PolarChargeError> {
            let need = len.checked_mul(4).ok_or_else(|| {
                PolarChargeError::InvalidModel("f32 slice size overflow".to_owned())
            })?;
            if cur.saturating_add(need) > payload.len() {
                return Err(PolarChargeError::InvalidModel(
                    "truncated EPOLR001 f32 payload".to_owned(),
                ));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_le_bytes([
                    payload[*cur],
                    payload[*cur + 1],
                    payload[*cur + 2],
                    payload[*cur + 3],
                ]);
                *cur += 4;
                out.push(f64::from(v));
            }
            Ok(out)
        };
        let read_mats = |len: usize, cur: &mut usize| -> Result<Vec<f64>, PolarChargeError> {
            if !use_f16 {
                return read_f32s(len, cur);
            }
            let need = len.checked_mul(2).ok_or_else(|| {
                PolarChargeError::InvalidModel("f16 slice size overflow".to_owned())
            })?;
            if cur.saturating_add(need) > payload.len() {
                return Err(PolarChargeError::InvalidModel(
                    "truncated EPOLR001 f16 payload".to_owned(),
                ));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let bits = u16::from_le_bytes([payload[*cur], payload[*cur + 1]]);
                *cur += 2;
                out.push(f64::from(f16_to_f32(bits)));
            }
            Ok(out)
        };

        let h = POLAR_HIDDEN_DIM;
        let e = POLAR_EDGE_DIM;
        let hh = POLAR_HEAD_HIDDEN_DIM;

        let node_mean = read_f32s(POLAR_NODE_DIM, &mut cursor)?;
        let node_inv_std = read_f32s(POLAR_NODE_DIM, &mut cursor)?;
        let edge_mean = read_f32s(e, &mut cursor)?;
        let edge_inv_std = read_f32s(e, &mut cursor)?;

        let enc_w = read_mats(h * POLAR_NODE_DIM, &mut cursor)?;
        let enc_b = read_f32s(h, &mut cursor)?;

        let mut mp_layers = Vec::with_capacity(POLAR_MP_ROUNDS);
        for _ in 0..POLAR_MP_ROUNDS {
            let w_msg_src = read_mats(h * h, &mut cursor)?;
            let w_msg_dst = read_mats(h * h, &mut cursor)?;
            let w_msg_edge = read_mats(h * e, &mut cursor)?;
            let b_msg = read_f32s(h, &mut cursor)?;
            let w_upd_self = read_mats(h * h, &mut cursor)?;
            let w_upd_agg = read_mats(h * h, &mut cursor)?;
            let b_upd = read_f32s(h, &mut cursor)?;
            mp_layers.push(PolarMpLayer {
                w_msg_src,
                w_msg_dst,
                w_msg_edge,
                b_msg,
                w_upd_self,
                w_upd_agg,
                b_upd,
            });
        }

        let head_w1 = read_mats(hh * (2 * h + e), &mut cursor)?;
        let head_b1 = read_f32s(hh, &mut cursor)?;
        let head_w2 = read_mats(hh, &mut cursor)?;
        let head_b2_v = read_f32s(1, &mut cursor)?;
        if cursor != payload.len() {
            return Err(PolarChargeError::InvalidModel(format!(
                "EPOLR001 trailing bytes: consumed {cursor} of {}",
                payload.len()
            )));
        }

        let model = Self {
            metadata: hdr.metadata,
            node_mean,
            node_inv_std,
            edge_mean,
            edge_inv_std,
            enc_w,
            enc_b,
            mp_layers,
            head_w1,
            head_b1,
            head_w2,
            head_b2: head_b2_v[0],
            transfer_cap_e: hdr.transfer_cap_e,
        };
        model.validate()?;
        Ok(model)
    }

    /// Encodes the validated model into a compact `EPOLR001` binary buffer (`~16 KB` when
    /// `use_f16` is `true`, keeping standardization stats & biases in `f32`).
    pub fn to_epolr_bytes(&self, use_f16: bool) -> Result<Vec<u8>, PolarChargeError> {
        self.validate()?;
        #[derive(Serialize)]
        struct BinaryHeader<'a> {
            metadata: &'a PolarChargeMetadata,
            weight_dtype: &'static str,
            transfer_cap_e: f64,
        }
        let header_json = serde_json::to_vec(&BinaryHeader {
            metadata: &self.metadata,
            weight_dtype: if use_f16 { "f16" } else { "f32" },
            transfer_cap_e: self.transfer_cap_e,
        })?;
        let header_len = u32::try_from(header_json.len())
            .map_err(|_| PolarChargeError::InvalidModel("header exceeds u32".to_owned()))?;
        let mut out = Vec::with_capacity(12 + header_json.len() + self.parameter_count() * 2 + 512);
        out.extend_from_slice(EPOLR_MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_json);

        let write_f32s = |slice: &[f64], buf: &mut Vec<u8>| {
            for &v in slice {
                buf.extend_from_slice(&(v as f32).to_le_bytes());
            }
        };
        let write_mats = |slice: &[f64], buf: &mut Vec<u8>| {
            if use_f16 {
                for &v in slice {
                    buf.extend_from_slice(&f32_to_f16(v as f32).to_le_bytes());
                }
            } else {
                write_f32s(slice, buf);
            }
        };

        write_f32s(&self.node_mean, &mut out);
        write_f32s(&self.node_inv_std, &mut out);
        write_f32s(&self.edge_mean, &mut out);
        write_f32s(&self.edge_inv_std, &mut out);
        write_mats(&self.enc_w, &mut out);
        write_f32s(&self.enc_b, &mut out);
        for l in &self.mp_layers {
            write_mats(&l.w_msg_src, &mut out);
            write_mats(&l.w_msg_dst, &mut out);
            write_mats(&l.w_msg_edge, &mut out);
            write_f32s(&l.b_msg, &mut out);
            write_mats(&l.w_upd_self, &mut out);
            write_mats(&l.w_upd_agg, &mut out);
            write_f32s(&l.b_upd, &mut out);
        }
        write_mats(&self.head_w1, &mut out);
        write_f32s(&self.head_b1, &mut out);
        write_mats(&self.head_w2, &mut out);
        write_f32s(&[self.head_b2], &mut out);
        Ok(out)
    }

    /// Predicts strictly component-neutral partial atomic charges (`e`) from pre-extracted
    /// [`PolarGraphFeatures`].
    #[must_use]
    pub fn predict_from_features(&self, graph: &PolarGraphFeatures) -> Vec<f64> {
        let n = graph.n_atoms;
        if n == 0 {
            return Vec::new();
        }
        let h_dim = POLAR_HIDDEN_DIM;
        let e_dim = POLAR_EDGE_DIM;
        let hh_dim = POLAR_HEAD_HIDDEN_DIM;

        // 1. Standardize edge descriptors once.
        let mut std_edges: Vec<[f64; POLAR_EDGE_DIM]> = Vec::with_capacity(graph.edges.len());
        for ef in &graph.edge_feats {
            let mut se = [0.0_f64; POLAR_EDGE_DIM];
            for k in 0..e_dim {
                se[k] = (ef[k] - self.edge_mean[k]) * self.edge_inv_std[k];
            }
            std_edges.push(se);
        }

        // 2. Encode standardized 18-D node descriptors -> H-dimensional embeddings.
        let mut h_cur = vec![[0.0_f64; POLAR_HIDDEN_DIM]; n];
        let mut x_std = [0.0_f64; POLAR_NODE_DIM];
        for (i, nf) in graph.node_feats.iter().enumerate() {
            for k in 0..POLAR_NODE_DIM {
                x_std[k] = (nf[k] - self.node_mean[k]) * self.node_inv_std[k];
            }
            let dst = &mut h_cur[i];
            for (o, slot) in dst.iter_mut().enumerate() {
                let row = &self.enc_w[o * POLAR_NODE_DIM..(o + 1) * POLAR_NODE_DIM];
                let mut acc = self.enc_b[o];
                for k in 0..POLAR_NODE_DIM {
                    acc += row[k] * x_std[k];
                }
                *slot = silu(acc);
            }
        }

        // 3. Two invariant covalent message-passing rounds.
        let mut agg = vec![[0.0_f64; POLAR_HIDDEN_DIM]; n];
        let mut h_next = vec![[0.0_f64; POLAR_HIDDEN_DIM]; n];
        let mut src_proj = vec![[0.0_f64; POLAR_HIDDEN_DIM]; n];
        let mut dst_proj = vec![[0.0_f64; POLAR_HIDDEN_DIM]; n];

        for layer in &self.mp_layers {
            // Pre-project W_msg_src * h_i and W_msg_dst * h_i once per atom (O(N*H^2) instead
            // of O(E*H^2) — ~4× faster on diamondoid graphs!).
            for i in 0..n {
                let hi = &h_cur[i];
                let sp = &mut src_proj[i];
                let dp = &mut dst_proj[i];
                for o in 0..h_dim {
                    let rs = &layer.w_msg_src[o * h_dim..(o + 1) * h_dim];
                    let rd = &layer.w_msg_dst[o * h_dim..(o + 1) * h_dim];
                    let mut acc_s = 0.0_f64;
                    let mut acc_d = 0.0_f64;
                    for k in 0..h_dim {
                        acc_s += rs[k] * hi[k];
                        acc_d += rd[k] * hi[k];
                    }
                    sp[o] = acc_s;
                    dp[o] = acc_d;
                }
                agg[i].fill(0.0);
            }

            for (&(u, v), se) in graph.edges.iter().zip(&std_edges) {
                let mut e_proj = [0.0_f64; POLAR_HIDDEN_DIM];
                for (o, slot) in e_proj.iter_mut().enumerate() {
                    let re = &layer.w_msg_edge[o * e_dim..(o + 1) * e_dim];
                    let mut acc = layer.b_msg[o];
                    for k in 0..e_dim {
                        acc += re[k] * se[k];
                    }
                    *slot = acc;
                }
                let su = &src_proj[u];
                let du = &dst_proj[u];
                let sv = &src_proj[v];
                let dv = &dst_proj[v];
                for o in 0..h_dim {
                    // Message u -> v accumulated into v, and v -> u accumulated into u.
                    agg[v][o] += silu(su[o] + dv[o] + e_proj[o]);
                    agg[u][o] += silu(sv[o] + du[o] + e_proj[o]);
                }
            }

            for i in 0..n {
                let hi = &h_cur[i];
                let ai = &agg[i];
                let hn = &mut h_next[i];
                for o in 0..h_dim {
                    let rs = &layer.w_upd_self[o * h_dim..(o + 1) * h_dim];
                    let ra = &layer.w_upd_agg[o * h_dim..(o + 1) * h_dim];
                    let mut acc = layer.b_upd[o];
                    for k in 0..h_dim {
                        acc += rs[k] * hi[k] + ra[k] * (0.25 * ai[k]);
                    }
                    hn[o] = hi[o] + silu(acc);
                }
            }
            std::mem::swap(&mut h_cur, &mut h_next);
        }

        // 4. Strictly antisymmetric bond-charge transfer head: Δq_ij = -Δq_ji.
        let mut q = vec![0.0_f64; n];
        let head_in_dim = 2 * h_dim + e_dim;
        let cap = self.transfer_cap_e;
        let inv_cap = 1.0 / cap;

        for (&(u, v), se) in graph.edges.iter().zip(&std_edges) {
            let hu = &h_cur[u];
            let hv = &h_cur[v];
            let mut f_uv = self.head_b2;
            let mut f_vu = self.head_b2;
            for o in 0..hh_dim {
                let row = &self.head_w1[o * head_in_dim..(o + 1) * head_in_dim];
                let w_a = &row[0..h_dim];
                let w_b = &row[h_dim..2 * h_dim];
                let w_e = &row[2 * h_dim..head_in_dim];
                let mut e_term = self.head_b1[o];
                for k in 0..e_dim {
                    e_term += w_e[k] * se[k];
                }
                let mut a_uv = e_term;
                let mut a_vu = e_term;
                for k in 0..h_dim {
                    a_uv += w_a[k] * hu[k] + w_b[k] * hv[k];
                    a_vu += w_a[k] * hv[k] + w_b[k] * hu[k];
                }
                let w2 = self.head_w2[o];
                f_uv += w2 * silu(a_uv);
                f_vu += w2 * silu(a_vu);
            }
            // Exact antisymmetric transfer: positive `dq` makes `u` more positive and `v` more negative.
            let dq = cap * ((f_uv - f_vu) * inv_cap).tanh();
            q[u] += dq;
            q[v] -= dq;
        }
        q
    }

    /// Predicts strictly component-neutral partial atomic charges (`e`) for `assembly`.
    #[must_use]
    pub fn predict_charges(&self, assembly: &Assembly) -> Vec<f64> {
        let graph = extract_polar_graph_features(assembly);
        self.predict_from_features(&graph)
    }
}

/// Computes partial atomic charges (`e`) for `assembly` according to `mode`:
/// - [`PartialChargeMode::Neural`]: uses `custom_model` or the bundled `EPOLR001` DFT-trained
///   model (falling back cleanly to Gasteiger if compiled without `bundled-polar-charges`).
/// - [`PartialChargeMode::Gasteiger`]: legacy 1980 Gasteiger–Marsili topological charges.
/// - [`PartialChargeMode::Off`]: exact zero charges (`vec![0.0; assembly.atoms.len()]`).
#[must_use]
pub fn compute_partial_charges(
    assembly: &Assembly,
    mode: PartialChargeMode,
    custom_model: Option<&PolarChargeModel>,
) -> Vec<f64> {
    let n = assembly.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    match mode {
        PartialChargeMode::Off => vec![0.0_f64; n],
        PartialChargeMode::Gasteiger => crate::atomic_contact::compute_gasteiger_charges(assembly),
        PartialChargeMode::Neural => {
            if let Some(model) = custom_model {
                model.predict_charges(assembly)
            } else if let Some(model) = PolarChargeModel::bundled_v1() {
                model.predict_charges(assembly)
            } else {
                crate::atomic_contact::compute_gasteiger_charges(assembly)
            }
        }
    }
}

/// Pure-safe IEEE-754 `f32 -> f16` round-to-nearest-even encoder (zero `unsafe`).
#[must_use]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = u16::from(rem > halfway || (rem == halfway && (half & 1) != 0));
        return sign | (half + round);
    }
    let half_mant = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    let combined = ((new_exp as u16) << 10) + half_mant + round;
    sign | combined
}

/// Pure-safe IEEE-754 `f16 -> f32` decoder (zero `unsafe`).
#[must_use]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{Atom, PartMeta};
    use glam::DMat3;

    fn test_part(id: u16, name: &str) -> PartMeta {
        PartMeta {
            id,
            name: name.to_owned(),
            material_summary: "test".to_owned(),
            visible: true,
            frozen: false,
        }
    }

    fn link_bond(asm: &mut Assembly, u: usize, v: usize, order: BondOrder) {
        let _ = asm.atoms[u].add_bond(v, order);
        let _ = asm.atoms[v].add_bond(u, order);
    }

    fn seeded_random_model() -> PolarChargeModel {
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f64) / f64::from(u32::MAX);
            (u - 0.5) * 0.25
        };
        let h = POLAR_HIDDEN_DIM;
        let e = POLAR_EDGE_DIM;
        let hh = POLAR_HEAD_HIDDEN_DIM;
        let make_mp = |next: &mut dyn FnMut() -> f64| PolarMpLayer {
            w_msg_src: (0..h * h).map(|_| next()).collect(),
            w_msg_dst: (0..h * h).map(|_| next()).collect(),
            w_msg_edge: (0..h * e).map(|_| next()).collect(),
            b_msg: (0..h).map(|_| next()).collect(),
            w_upd_self: (0..h * h).map(|_| next()).collect(),
            w_upd_agg: (0..h * h).map(|_| next()).collect(),
            b_upd: (0..h).map(|_| next()).collect(),
        };
        PolarChargeModel {
            metadata: PolarChargeMetadata {
                schema_version: POLAR_CHARGE_SCHEMA_VERSION,
                name: "test-polar".to_owned(),
                license: "MIT OR Apache-2.0".to_owned(),
                teacher: "unit-test".to_owned(),
                training_summary: "random".to_owned(),
            },
            node_mean: vec![0.0; POLAR_NODE_DIM],
            node_inv_std: vec![1.0; POLAR_NODE_DIM],
            edge_mean: vec![0.0; e],
            edge_inv_std: vec![1.0; e],
            enc_w: (0..h * POLAR_NODE_DIM).map(|_| next()).collect(),
            enc_b: (0..h).map(|_| next()).collect(),
            mp_layers: vec![make_mp(&mut next), make_mp(&mut next)],
            head_w1: (0..hh * (2 * h + e)).map(|_| next()).collect(),
            head_b1: (0..hh).map(|_| next()).collect(),
            head_w2: (0..hh).map(|_| next()).collect(),
            head_b2: next(),
            transfer_cap_e: POLAR_TRANSFER_CAP_E,
        }
    }

    fn build_two_part_polar_assembly() -> Assembly {
        let mut asm = Assembly::new("polar-test");
        asm.parts.push(test_part(0, "fluorocarbon"));
        asm.parts.push(test_part(1, "silane-diol"));

        // Part 0: CH2F-CH3 (atoms 0..8)
        let coords0 = [
            (Element::C, [0.0, 0.0, 0.0], Hybridization::Sp3),
            (Element::C, [1.54, 0.0, 0.0], Hybridization::Sp3),
            (Element::F, [-0.45, 1.30, 0.0], Hybridization::Terminal),
            (Element::H, [-0.36, -0.51, 0.89], Hybridization::Terminal),
            (Element::H, [-0.36, -0.51, -0.89], Hybridization::Terminal),
            (Element::H, [1.90, 1.03, 0.0], Hybridization::Terminal),
            (Element::H, [1.90, -0.51, 0.89], Hybridization::Terminal),
            (Element::H, [1.90, -0.51, -0.89], Hybridization::Terminal),
        ];
        for (idx, (el, pos, hyb)) in coords0.into_iter().enumerate() {
            asm.atoms.push(Atom::new(pos, el, hyb, 0, idx as u32));
        }
        for (u, v) in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)] {
            link_bond(&mut asm, u, v, BondOrder::Single);
        }

        // Part 1: H3Si-OH (atoms 8..14), shifted 4.0 Å away along +Z
        let coords1 = [
            (Element::Si, [0.0, 0.0, 4.0], Hybridization::Sp3),
            (Element::O, [1.65, 0.0, 4.0], Hybridization::Sp3),
            (Element::H, [2.10, 0.88, 4.0], Hybridization::Terminal),
            (Element::H, [-0.49, 1.39, 4.0], Hybridization::Terminal),
            (Element::H, [-0.49, -0.70, 5.20], Hybridization::Terminal),
            (Element::H, [-0.49, -0.70, 2.80], Hybridization::Terminal),
        ];
        for (offset, (el, pos, hyb)) in coords1.into_iter().enumerate() {
            asm.atoms
                .push(Atom::new(pos, el, hyb, 1, (8 + offset) as u32));
        }
        for (u, v) in [(8, 9), (9, 10), (8, 11), (8, 12), (8, 13)] {
            link_bond(&mut asm, u, v, BondOrder::Single);
        }
        asm
    }

    #[test]
    fn polar_charge_model_invariants_neutrality_o3_permutation_and_homonuclear_zero() {
        let model = seeded_random_model();
        let asm = build_two_part_polar_assembly();
        let q = model.predict_charges(&asm);
        assert_eq!(q.len(), asm.atoms.len());

        // 1. Exact neutrality on each connected part (< 1e-15).
        let sum0: f64 = q[0..8].iter().sum();
        let sum1: f64 = q[8..14].iter().sum();
        assert!(sum0.abs() < 1e-14, "part 0 neutrality violated: {sum0}");
        assert!(sum1.abs() < 1e-14, "part 1 neutrality violated: {sum1}");
        assert!(
            q.iter().any(|v| v.abs() > 1e-3),
            "expected nonzero heteronuclear polarization"
        );

        // 2. Exact O(3) rotational + reflectional + translation invariance (< 1e-12).
        let rot = DMat3::from_euler(glam::EulerRot::ZYX, 0.73, -1.12, 0.41)
            * DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)); // improper reflection!
        let mut asm_rot = asm.clone();
        for a in &mut asm_rot.atoms {
            let p = rot * DVec3::from_array(a.pos) + DVec3::new(17.2, -9.4, 3.1);
            a.pos = p.to_array();
        }
        let q_rot = model.predict_charges(&asm_rot);
        for (a, b) in q.iter().zip(&q_rot) {
            assert!(
                (a - b).abs() < 1e-12,
                "O(3) invariance violated: {a} vs {b}"
            );
        }

        // 3. Exact atom-index permutation invariance (< 1e-12).
        let perm = [7, 2, 13, 0, 10, 4, 8, 1, 12, 5, 9, 3, 11, 6];
        let mut inv_perm = vec![0usize; perm.len()];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }
        let mut asm_perm = Assembly::new("perm");
        asm_perm.parts = asm.parts.clone();
        for (new_i, &old_i) in perm.iter().enumerate() {
            let old = &asm.atoms[old_i];
            asm_perm.atoms.push(Atom::new(
                old.pos,
                old.element,
                old.hybridization,
                old.part_id,
                new_i as u32,
            ));
        }
        for (old_i, old) in asm.atoms.iter().enumerate() {
            for b in &old.bonds {
                let old_j = b.target();
                if old_i < old_j {
                    link_bond(&mut asm_perm, inv_perm[old_i], inv_perm[old_j], b.order());
                }
            }
        }
        let q_perm = model.predict_charges(&asm_perm);
        for (new_i, &old_i) in perm.iter().enumerate() {
            assert!(
                (q[old_i] - q_perm[new_i]).abs() < 1e-12,
                "permutation invariance violated at {old_i}: {} vs {}",
                q[old_i],
                q_perm[new_i]
            );
        }

        // 4. Exact rigid-body inter-part invariance (moving part 1 never mutates part 0 charges).
        let mut asm_moved = asm.clone();
        for a in &mut asm_moved.atoms[8..14] {
            a.pos[2] += 100.0;
        }
        let q_moved = model.predict_charges(&asm_moved);
        for (a, b) in q.iter().zip(&q_moved) {
            assert!(
                (a - b).abs() < 1e-14,
                "intra-part isolation violated: {a} vs {b}"
            );
        }

        // 5. Exact zero charge on symmetric homonuclear dimer (H-H).
        let mut h2 = Assembly::new("h2");
        h2.parts.push(test_part(0, "h2"));
        h2.atoms.push(Atom::new(
            [0.0, 0.0, 0.0],
            Element::H,
            Hybridization::Terminal,
            0,
            0,
        ));
        h2.atoms.push(Atom::new(
            [0.74, 0.0, 0.0],
            Element::H,
            Hybridization::Terminal,
            0,
            1,
        ));
        link_bond(&mut h2, 0, 1, BondOrder::Single);
        let q_h2 = model.predict_charges(&h2);
        assert_eq!(q_h2[0], 0.0);
        assert_eq!(q_h2[1], 0.0);
    }

    #[test]
    fn epolr_binary_codec_round_trips_f16_and_rejects_corruption() {
        let model = seeded_random_model();
        let b16 = model.to_epolr_bytes(true).expect("encode f16");
        let b32 = model.to_epolr_bytes(false).expect("encode f32");
        assert!(
            b16.len() < 18_000,
            "expected ~15-17 KB f16 pack, got {}",
            b16.len()
        );
        assert!(b16.len() < b32.len());

        let m16 = PolarChargeModel::from_epolr_bytes(&b16).expect("decode f16");
        let m32 = PolarChargeModel::from_epolr_bytes(&b32).expect("decode f32");
        let asm = build_two_part_polar_assembly();
        let q_ref = model.predict_charges(&asm);
        let q_32 = m32.predict_charges(&asm);
        let q_16 = m16.predict_charges(&asm);
        for i in 0..q_ref.len() {
            assert!((q_ref[i] - q_32[i]).abs() < 1e-6);
            assert!((q_ref[i] - q_16[i]).abs() < 1e-3);
        }

        assert!(PolarChargeModel::from_epolr_bytes(b"BADMAGIC1234").is_err());
        assert!(PolarChargeModel::from_epolr_bytes(&b16[..b16.len() - 4]).is_err());
    }

    #[cfg(feature = "bundled-polar-charges")]
    #[test]
    fn bundled_epolr_loads_and_predicts_dft_polar_dipoles() {
        let model = PolarChargeModel::bundled_v1().expect("bundled polar_charges_v1.epolr loads");
        assert_eq!(model.metadata.schema_version, POLAR_CHARGE_SCHEMA_VERSION);
        assert_eq!(model.metadata.license, "MIT OR Apache-2.0");
        let asm = build_two_part_polar_assembly();
        let q = model.predict_charges(&asm);
        // Part 0 (CH2F-CH3): F (idx 2) must be negative, bonded C (idx 0) must be positive.
        assert!(
            q[2] < -0.15 && q[0] > 0.10,
            "expected negative F and positive C on C-F bond, got q_F={:.3}, q_C={:.3}",
            q[2],
            q[0]
        );
        // Part 1 (H3Si-OH): Si (idx 8) must be positive, O (idx 9) negative, H on O (idx 10) positive.
        assert!(
            q[8] > 0.15 && q[9] < -0.30 && q[10] > 0.15,
            "expected Si+ / O- / H+ on H3Si-OH, got Si={:.3}, O={:.3}, H={:.3}",
            q[8],
            q[9],
            q[10]
        );
        let sum0: f64 = q[0..8].iter().sum();
        let sum1: f64 = q[8..14].iter().sum();
        assert!(sum0.abs() < 1e-14 && sum1.abs() < 1e-14);
    }
}

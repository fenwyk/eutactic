//! General Real-Time Atomistic Rigid-Body Contact Engine (`AtomicContactEngine`).
//!
//! Evaluates `C¹`-smooth pre-tabulated `256`-knot cubic-Hermite inter-part pair potentials
//! (`UFF shifted-force LJ + AIREBO/ORB3-D3 Δ-NN inter-part pair residual`) plus shifted-force
//! Wolf/DSF polar electrostatics (from deterministic Gasteiger–Marsili partial charges) directly
//! between exposed surface atoms of distinct rigid subassemblies at their live transforms `T_p(q)`,
//! projecting exact 3D wrenches `(F_p, τ_p)` analytically onto arbitrary kinematic joint trees.
//!
//! Uses an exact **Rigid-Body Verlet Neighbor List** (`r_cut = 4.6 Å`, `r_skin = 1.0 Å`) whose
//! rebuild trigger is bounded analytically by every movable part's exact maximum surface-atom
//! displacement (`|Δc| + 2·R·sin(Δθ/2)`). Between rebuilds (~35–50 substeps), frozen parts perform
//! zero transforms, movable parts transform only active surface atoms, and force evaluation streams
//! over a flat cache-resident pair array using 1D cubic-Hermite LUTs with zero heap allocations.

#[cfg(any(feature = "bundled-airebo", feature = "bundled-dft-hetero"))]
use std::sync::OnceLock;

use eutactic_core::{Assembly, Element, Hybridization, RigidTransform};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::delta_mlp::InterPartPairPotential;
#[cfg(any(feature = "bundled-airebo", feature = "bundled-dft-hetero"))]
use crate::delta_mlp::TwoScaleDeltaPotential;
use crate::forcefield::lj_params_for_element;
use crate::multibody::{ANGSTROM_TO_M, EV_TO_J};
use crate::stiffness::{MAX_MODAL_MODES, ModalPartBasis};

/// Default pairwise inter-part van der Waals / Pauli / Wolf-DSF cutoff distance in Ångströms (`6.5 Å`,
/// matching `forcefield::LJ_CUTOFF_ANGSTROM` for exact parity with full-atomistic `UFF + Δ-NN`).
pub const ATOMIC_CONTACT_CUTOFF_A: f64 = 6.5;

/// Inner r-RESPA switching onset (`Å`): distances `<= 3.2 Å` belong `100%` to the fast short-range
/// Pauli shell (`5 fs` inner BAOAB).
const RESPA_SHORT_ON_A: f64 = 3.2;

/// Outer cutoff of the fast short-range r-RESPA shell (`Å`): smooth `C²` quintic transition on
/// `[3.2, 4.2] Å` (`1.0 Å` wide) splits `U(r) = U_short(r) + U_long(r)` cleanly.
const RESPA_SHORT_CUT_A: f64 = 4.2;

/// Verlet neighbor-list skin buffer for the fast short-range shell (`r_list_short = 5.05 Å`).
const VERLET_SKIN_SHORT_A: f64 = 0.85;

/// Verlet neighbor-list skin buffer for the slow long-range shell (`r_list_long = r_cut + 1.0 Å`).
const VERLET_SKIN_LONG_A: f64 = 1.0;

/// Lower radial knot of the `256`-knot cubic-Hermite pair LUT (`Å`); distances below this use an
/// exact `C¹` linear-tangent soft-core continuation so extreme overlaps stay finite & conservative.
const LUT_R_MIN_A: f64 = 1.20;

/// Maximum per-pair repulsive Pauli wall force (`eV / Å`, `≈ 40 nN` per atom pair — >6× covalent
/// `C–C` bond rupture force) before smoothly transitioning (`C¹`) into a bounded linear-in-`r²`
/// soft core. Leaves all physical non-bonded contacts (`r >= r_core`) bitwise untouched while
/// preventing unphysical `1/r¹²` (`10⁶ eV/Å`) singularities from exploding explicit BAOAB steps
/// when parts are authored deeply interpenetrating.
const MAX_PAULI_PAIR_FORCE_EV_A: f64 = 25.0;

/// Number of uniform radial knots in each 1D cubic-Hermite LUT (`4 KB` per pair table).
const LUT_KNOTS: usize = 256;

/// Coulomb constant `e² / (4π ε₀)` in `eV · Å / e²`.
const COULOMB_EV_A: f64 = 14.399_645_478_425_67;

/// Wolf / Damped-Shifted-Force (DSF) electrostatic screening parameter `α` in `Å⁻¹`.
const WOLF_ALPHA_INV_A: f64 = 0.22;

/// Conversion from `eV / Å` force to SI Newtons (`N`).
const EV_PER_A_TO_N: f64 = EV_TO_J / ANGSTROM_TO_M;

/// Number of chemical elements in `Element::ALL` (`12`) and unordered species pairs (`78`).
const NUM_ELEMENTS: usize = 12;
const NUM_SPECIES_PAIRS: usize = NUM_ELEMENTS * (NUM_ELEMENTS + 1) / 2;

/// Active inter-part atomic potential powering [`AtomicContactEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtomicContactPotentialKind {
    /// Automatically selects bundled `AIREBO C/H` Δ-NN for pure `C/H` assemblies, custom loaded
    /// `.edelta` weights when supplied, bundled `ORB3-D3 Hetero-9 v2` Δ-NN for heteroatomic
    /// assemblies (`C, H, Si, Ge, N, O, F, S, Cl`), or `UFF + Wolf/DSF` polar electrostatics for
    /// other elements (`P, Al, B`).
    #[default]
    AutoDelta,
    /// UFF shifted-force Lennard-Jones + Wolf/DSF polar electrostatics (no Δ-NN pair residual).
    UffWolf,
    /// Bundled `AIREBO C/H` two-scale Δ-NN inter-part pair residual + UFF + Wolf/DSF.
    AireboChDelta,
    /// Bundled `ORB-v3 + PBE-D3` Hetero-9 (`C, H, Si, Ge, N, O, F, S, Cl`) two-scale Δ-NN inter-part pair residual + UFF + Wolf/DSF.
    Orb3D3HeteroDelta,
    /// Caller-supplied custom `.edelta` / JSON two-scale Δ-NN inter-part pair residual + Wolf/DSF.
    CustomDelta,
}

impl AtomicContactPotentialKind {
    /// Short plain-language potential tag shown inside fidelity tier badges.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::AutoDelta => "Δ-NN",
            Self::UffWolf => "UFF+Wolf",
            Self::AireboChDelta => "AIREBO Δ-NN",
            Self::Orb3D3HeteroDelta => "ORB3-D3 Δ-NN",
            Self::CustomDelta => "Custom Δ-NN",
        }
    }
}

/// Live diagnostic telemetry captured during one evaluation of [`AtomicContactEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AtomicContactTelemetry {
    /// Number of inter-part surface atom pairs currently in active repulsive Pauli contact
    /// (`F_total > 0` inside the pair's equilibrium radius).
    pub active_repulsive_pairs: usize,
    /// Total inter-part surface atom pairs evaluated inside the `4.6 Å` cutoff.
    pub pairs_within_cutoff: usize,
    /// Closest inter-part surface atom distance observed (`Å`), or `None` if no pair is within cutoff.
    pub min_contact_dist_a: Option<f64>,
    /// Peak per-part resultant contact force magnitude (`nN`).
    pub peak_part_force_nn: f64,
    /// Total pairwise inter-part atomic potential energy (`eV`).
    pub potential_ev: f64,
}

/// Maps any [`Element`] to its compact `0..12` index matching `Element::ALL`.
#[inline]
const fn element_slot(el: Element) -> usize {
    match el {
        Element::C => 0,
        Element::H => 1,
        Element::Si => 2,
        Element::Ge => 3,
        Element::N => 4,
        Element::O => 5,
        Element::F => 6,
        Element::S => 7,
        Element::P => 8,
        Element::Al => 9,
        Element::B => 10,
        Element::Cl => 11,
    }
}

/// Maps an unordered element pair `(ea, eb)` to its dense `0..78` upper-triangular index.
#[inline]
const fn species_pair_slot(ea: Element, eb: Element) -> usize {
    let sa = element_slot(ea);
    let sb = element_slot(eb);
    let (lo, hi) = if sa <= sb { (sa, sb) } else { (sb, sa) };
    lo * NUM_ELEMENTS - (lo * lo.saturating_sub(1)) / 2 + (hi - lo)
}

/// Returns the lazily cached bundled `AIREBO C/H` inter-part pair residual, if compiled in.
fn bundled_airebo_inter_pair() -> Option<&'static InterPartPairPotential> {
    #[cfg(feature = "bundled-airebo")]
    {
        static CACHE: OnceLock<Option<InterPartPairPotential>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                TwoScaleDeltaPotential::bundled_airebo_ch_v1()
                    .ok()
                    .map(|m| m.inter_pair)
            })
            .as_ref()
    }
    #[cfg(not(feature = "bundled-airebo"))]
    {
        None
    }
}

/// Returns the lazily cached bundled `ORB3-D3 Hetero-9` inter-part pair residual, if compiled in.
fn bundled_orb3_inter_pair() -> Option<&'static InterPartPairPotential> {
    #[cfg(feature = "bundled-dft-hetero")]
    {
        static CACHE: OnceLock<Option<InterPartPairPotential>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
                    .ok()
                    .map(|m| m.inter_pair)
            })
            .as_ref()
    }
    #[cfg(not(feature = "bundled-dft-hetero"))]
    {
        None
    }
}

/// 1D `C¹`-smooth cubic-Hermite lookup table indexed directly by **`s = r²`** (`Å²`) so inner
/// force loops run with **zero `sqrt()` and zero divisions**, returning `(U_eV, F_r / r)` with
/// exact analytical differentiation (`-2 * dU_lut/d(r²) == F_r / r` to machine precision).
#[derive(Debug, Clone)]
pub struct Spline1D {
    s_min: f64,
    s_cut: f64,
    inv_h: f64,
    /// If `true`, values below `s_min` return `(0.0, 0.0)` (for r-RESPA long-range shells);
    /// if `false`, distances below `s_min` use an exact `C¹` linear-in-`r²` harmonic soft core.
    zero_below_r_min: bool,
    /// Pre-scaled Hermite knots `[U_k (eV), m_k = dU_ds_k * h (eV)]` at `s_k = s_min + k * h`.
    knots: Vec<[f64; 2]>,
    /// Equilibrium repulsive onset radius (`Å`, largest `r` where `F(r) > 0`), used for contact
    /// counting and smooth phonon collision damping.
    repulsive_onset_a: f64,
    /// Characteristic wall stiffness `k_char` (`N/m`) near repulsive onset for phonon damping.
    char_stiffness_npm: f64,
}

impl Spline1D {
    /// Tabulates an analytic radial pair potential `eval_fn(r) -> (U_eV, F_eV_per_A)` where
    /// `F = -dU/dr` (`> 0` repulsive) into `n_knots` cubic-Hermite knots uniform in `s = r²`.
    fn tabulate(
        r_min: f64,
        r_cut: f64,
        n_knots: usize,
        zero_below_r_min: bool,
        mut eval_fn: impl FnMut(f64) -> (f64, f64),
    ) -> Self {
        let n = n_knots.max(4);
        let s_min = r_min * r_min;
        let s_cut = r_cut * r_cut;
        let h = (s_cut - s_min) / ((n - 1) as f64);
        let inv_h = 1.0 / h;
        let mut knots = Vec::with_capacity(n);
        let mut repulsive_onset_a = r_min;
        let mut on_pauli_wall = !zero_below_r_min;
        for k in 0..n {
            let s = if k + 1 == n {
                s_cut
            } else {
                s_min + (k as f64) * h
            };
            let r = s.sqrt();
            let (u, f) = if k + 1 == n || (k == 0 && zero_below_r_min) {
                (0.0, 0.0)
            } else {
                eval_fn(r)
            };
            if on_pauli_wall {
                if f > 0.0 {
                    repulsive_onset_a = r;
                } else {
                    on_pauli_wall = false;
                }
            }
            // Chain rule: dU/d(r²) = (dU/dr) / (2r) = -F / (2r); pre-scale tangent m_k = dU/ds * h.
            let du_ds = if r > 1.0e-12 { -f / (2.0 * r) } else { 0.0 };
            knots.push([u, du_ds * h]);
        }
        // Estimate characteristic wall stiffness just inside repulsive onset (`0.90 * r_rep`).
        let r_probe = (0.90 * repulsive_onset_a).clamp(r_min, r_cut - 0.05);
        let (_, f_probe) = eval_fn(r_probe);
        let dr = (repulsive_onset_a - r_probe).max(0.15);
        let k_ev_a2 = (f_probe.abs() / dr).clamp(0.05, 40.0);
        let char_stiffness_npm = k_ev_a2 * EV_TO_J / (ANGSTROM_TO_M * ANGSTROM_TO_M);
        Self {
            s_min,
            s_cut,
            inv_h,
            zero_below_r_min,
            knots,
            repulsive_onset_a,
            char_stiffness_npm,
        }
    }

    /// Zero-`sqrt` evaluation at squared distance `r2 = r²` (`Å²`), returning `(U_eV, F_r / r)` in
    /// `(eV, eV / Å²)` so `F_vec = (p_a - p_b) * f_over_r` requires zero square roots or divisions.
    #[inline]
    #[must_use]
    pub fn eval_r2(&self, r2: f64) -> (f64, f64) {
        if r2 >= self.s_cut {
            return (0.0, 0.0);
        }
        if r2 <= self.s_min {
            if self.zero_below_r_min {
                return (0.0, 0.0);
            }
            let [u0, m0] = self.knots[0];
            let du_ds0 = m0 * self.inv_h;
            return (u0 + du_ds0 * (r2 - self.s_min), -2.0 * du_ds0);
        }
        let s = (r2 - self.s_min) * self.inv_h;
        let max_i = self.knots.len() - 2;
        let i = (s as usize).min(max_i);
        let u = (s - (i as f64)).clamp(0.0, 1.0);
        let [y0, m0] = self.knots[i];
        let [y1, m1] = self.knots[i + 1];

        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let val = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;

        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let dval_ds = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) * self.inv_h;
        (val, -2.0 * dval_ds)
    }

    /// Fused zero-`sqrt` evaluation of `self(r²) + qp * wolf(r²)` sharing a single Hermite basis
    /// computation when `self` and `wolf` live on the identical `(s_min, s_cut, knots.len())` grid.
    #[inline]
    #[must_use]
    fn eval_r2_with_wolf(&self, wolf: &Self, r2: f64, qp: f64) -> (f64, f64) {
        if r2 >= self.s_cut {
            return (0.0, 0.0);
        }
        if r2 <= self.s_min {
            if self.zero_below_r_min {
                return (0.0, 0.0);
            }
            let [u0, m0] = self.knots[0];
            let [wu0, wm0] = wolf.knots[0];
            let cu0 = u0 + qp * wu0;
            let du_ds0 = (m0 + qp * wm0) * self.inv_h;
            return (cu0 + du_ds0 * (r2 - self.s_min), -2.0 * du_ds0);
        }
        let s = (r2 - self.s_min) * self.inv_h;
        let max_i = self.knots.len() - 2;
        let i = (s as usize).min(max_i);
        let u = (s - (i as f64)).clamp(0.0, 1.0);
        let [sy0, sm0] = self.knots[i];
        let [sy1, sm1] = self.knots[i + 1];
        let [wy0, wm0] = wolf.knots[i];
        let [wy1, wm1] = wolf.knots[i + 1];
        let y0 = sy0 + qp * wy0;
        let m0 = sm0 + qp * wm0;
        let y1 = sy1 + qp * wy1;
        let m1 = sm1 + qp * wm1;

        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let val = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;

        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let dval_ds = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) * self.inv_h;
        (val, -2.0 * dval_ds)
    }

    /// Evaluates `(U_eV, F_eV_per_A)` at distance `r` (`Å`) with exact analytical Hermite derivative
    /// (`F(r) == -dU_lut/dr` to machine precision across `[0, ∞)`).
    #[inline]
    #[must_use]
    pub fn eval(&self, r: f64) -> (f64, f64) {
        let (u, f_over_r) = self.eval_r2(r * r);
        (u, f_over_r * r)
    }
}

/// Finds the outermost radius `r_core in [r_min, r_max]` where `eval_raw(r).1 >= f_cap`,
/// returning `Some((r_core, U(r_core), F(r_core)))` for an exact `C¹` linear-in-`r²` soft-core cap.
fn find_pauli_core_radius(
    r_min: f64,
    r_max: f64,
    f_cap: f64,
    eval_raw: &impl Fn(f64) -> (f64, f64),
) -> Option<(f64, f64, f64)> {
    if r_max <= r_min || f_cap <= 0.0 {
        return None;
    }
    const SAMPLES: usize = 128;
    let mut r_outer = r_max;
    let mut bracket: Option<(f64, f64)> = None;
    for step in 1..=SAMPLES {
        let t = (step as f64) / (SAMPLES as f64);
        let r_inner = r_max - t * (r_max - r_min);
        let (_, f_in) = eval_raw(r_inner);
        if f_in >= f_cap {
            bracket = Some((r_inner, r_outer));
            break;
        }
        r_outer = r_inner;
    }
    let (mut lo, mut hi) = bracket?;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let (_, f_mid) = eval_raw(mid);
        if f_mid >= f_cap {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r_core = 0.5 * (lo + hi);
    let (u_core, f_core) = eval_raw(r_core);
    if u_core.is_finite() && f_core.is_finite() && f_core > 0.0 {
        Some((r_core, u_core, f_core))
    } else {
        None
    }
}

/// Smooth `C²` quintic switching function `S(r)` transitioning from `1` (`r <= r_on`) to `0`
/// (`r >= r_off`), returning `(S(r), dS/dr)`.
#[inline]
fn quintic_switch(r: f64, r_on: f64, r_off: f64) -> (f64, f64) {
    if r <= r_on {
        return (1.0, 0.0);
    }
    if r >= r_off {
        return (0.0, 0.0);
    }
    let inv_w = 1.0 / (r_off - r_on).max(1.0e-9);
    let t = (r - r_on) * inv_w;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let t5 = t4 * t;
    let s = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5;
    let ds_dr = (-30.0 * t2 + 60.0 * t3 - 30.0 * t4) * inv_w;
    (s, ds_dr)
}

/// Pre-tabulated `256`-knot cubic-Hermite inter-part pair potential LUT (`UFF-SF + Δ-NN inter_pair`)
/// split into r-RESPA short/long `r²`-indexed shells plus shifted-force Wolf/DSF electrostatic kernels.
#[derive(Debug, Clone)]
pub struct PairForceTable {
    /// Resolved active potential tier.
    pub resolved_kind: AtomicContactPotentialKind,
    /// Full cutoff radius in Ångströms.
    pub r_cut: f64,
    /// Per-species-pair r-RESPA short-range `Spline1D` (`r <= RESPA_SHORT_CUT_A`, `len == 78`).
    short_splines: Vec<Option<Spline1D>>,
    /// Per-species-pair r-RESPA long-range `Spline1D` (`r in [RESPA_SHORT_ON_A, r_cut]`, `len == 78`).
    long_splines: Vec<Option<Spline1D>>,
    /// Compact L1-resident `[repulsive_onset_a, sqrt(char_stiffness_npm)]` indexed by `pair_slot`.
    damping_table: [[f64; 2]; NUM_SPECIES_PAIRS],
    /// Shared shifted-force Wolf/DSF unit-charge Coulomb kernels (`short`, `long`).
    short_wolf_spline: Spline1D,
    long_wolf_spline: Spline1D,
}

impl PairForceTable {
    /// Builds a `PairForceTable` for the elements present in `elements`, automatically selecting
    /// the matching bundled Δ-NN model when `requested == AtomicContactPotentialKind::AutoDelta`
    /// (or using `custom_inter_pair` if provided).
    #[must_use]
    pub fn build(
        elements: &[Element],
        requested: AtomicContactPotentialKind,
        custom_inter_pair: Option<&InterPartPairPotential>,
        r_cut: f64,
    ) -> Self {
        let mut present = [false; NUM_ELEMENTS];
        let mut unique_elems = Vec::new();
        for &el in elements {
            let slot = element_slot(el);
            if !present[slot] {
                present[slot] = true;
                unique_elems.push(el);
            }
        }
        let is_ch_only = !unique_elems.is_empty()
            && unique_elems
                .iter()
                .all(|&e| matches!(e, Element::C | Element::H));

        let (resolved_kind, inter_pair_opt): (
            AtomicContactPotentialKind,
            Option<&InterPartPairPotential>,
        ) = match requested {
            AtomicContactPotentialKind::UffWolf => (AtomicContactPotentialKind::UffWolf, None),
            AtomicContactPotentialKind::CustomDelta => match custom_inter_pair {
                Some(ip) if ip.supports_elements(&unique_elems) => {
                    (AtomicContactPotentialKind::CustomDelta, Some(ip))
                }
                _ => (AtomicContactPotentialKind::UffWolf, None),
            },
            AtomicContactPotentialKind::AireboChDelta => match bundled_airebo_inter_pair() {
                Some(ip) if ip.supports_elements(&unique_elems) => {
                    (AtomicContactPotentialKind::AireboChDelta, Some(ip))
                }
                _ => (AtomicContactPotentialKind::UffWolf, None),
            },
            AtomicContactPotentialKind::Orb3D3HeteroDelta => match bundled_orb3_inter_pair() {
                Some(ip) if ip.supports_elements(&unique_elems) => {
                    (AtomicContactPotentialKind::Orb3D3HeteroDelta, Some(ip))
                }
                _ => (AtomicContactPotentialKind::UffWolf, None),
            },
            AtomicContactPotentialKind::AutoDelta => {
                if let Some(ip) = custom_inter_pair
                    && ip.supports_elements(&unique_elems)
                {
                    (AtomicContactPotentialKind::CustomDelta, Some(ip))
                } else if is_ch_only
                    && let Some(ip) = bundled_airebo_inter_pair()
                    && ip.supports_elements(&unique_elems)
                {
                    (AtomicContactPotentialKind::AireboChDelta, Some(ip))
                } else if let Some(ip) = bundled_orb3_inter_pair()
                    && ip.supports_elements(&unique_elems)
                {
                    (AtomicContactPotentialKind::Orb3D3HeteroDelta, Some(ip))
                } else {
                    (AtomicContactPotentialKind::UffWolf, None)
                }
            }
        };

        let effective_r_cut = match resolved_kind {
            AtomicContactPotentialKind::Orb3D3HeteroDelta
            | AtomicContactPotentialKind::CustomDelta => {
                if let Some(ip) = inter_pair_opt {
                    r_cut.max(ip.r_cut.clamp(6.5, 10.5))
                } else {
                    r_cut
                }
            }
            _ => r_cut,
        };
        let lj_r_cut = effective_r_cut.min(crate::forcefield::LJ_CUTOFF_ANGSTROM);

        let mut short_splines: Vec<Option<Spline1D>> = vec![None; NUM_SPECIES_PAIRS];
        let mut long_splines: Vec<Option<Spline1D>> = vec![None; NUM_SPECIES_PAIRS];
        let mut damping_table = [[2.6_f64, 5.0_f64.sqrt()]; NUM_SPECIES_PAIRS];

        for (i, &ea) in unique_elems.iter().enumerate() {
            for &eb in &unique_elems[i..] {
                let slot = species_pair_slot(ea, eb);
                let (sig_a, eps_a) = lj_params_for_element(ea);
                let (sig_b, eps_b) = lj_params_for_element(eb);
                let sigma = 0.5 * (sig_a + sig_b);
                let eps = (eps_a * eps_b).sqrt();

                let sr_c = sigma / lj_r_cut;
                let sr_c2 = sr_c * sr_c;
                let sr_c6 = sr_c2 * sr_c2 * sr_c2;
                let sr_c12 = sr_c6 * sr_c6;
                let u_lj_cut = 4.0 * eps * (sr_c12 - sr_c6);
                let f_lj_cut = (24.0 * eps / lj_r_cut) * (2.0 * sr_c12 - sr_c6);

                let taper_w = 0.8_f64.min(0.25 * effective_r_cut);
                let r_on = (effective_r_cut - taper_w).max(LUT_R_MIN_A);

                let eval_full = |r: f64| -> (f64, f64) {
                    let (u_lj, f_lj) = if r < lj_r_cut {
                        let sr = sigma / r;
                        let sr2 = sr * sr;
                        let sr6 = sr2 * sr2 * sr2;
                        let sr12 = sr6 * sr6;
                        (
                            4.0 * eps * (sr12 - sr6) - u_lj_cut + (r - lj_r_cut) * f_lj_cut,
                            (24.0 * eps / r) * (2.0 * sr12 - sr6) - f_lj_cut,
                        )
                    } else {
                        (0.0, 0.0)
                    };

                    let (du_tap, df_tap) = if let Some(ip) = inter_pair_opt {
                        let (du, df) = ip.eval_pair(ea, eb, r);
                        if effective_r_cut >= ip.r_cut || r <= r_on {
                            (du, df)
                        } else if r >= effective_r_cut {
                            (0.0, 0.0)
                        } else {
                            let (s, ds_dr) = quintic_switch(r, r_on, effective_r_cut);
                            (du * s, df * s - du * ds_dr)
                        }
                    } else {
                        (0.0, 0.0)
                    };
                    (u_lj + du_tap, f_lj + df_tap)
                };

                let short_cut = RESPA_SHORT_CUT_A.min(effective_r_cut);
                let short_on = RESPA_SHORT_ON_A.min(short_cut - 0.2);
                let core_cap = find_pauli_core_radius(
                    LUT_R_MIN_A,
                    short_on,
                    MAX_PAULI_PAIR_FORCE_EV_A,
                    &eval_full,
                );
                let eval_capped = |r: f64| -> (f64, f64) {
                    if let Some((r_core, u_core, f_core)) = core_cap
                        && r < r_core
                    {
                        let u_soft = u_core + 0.5 * (f_core / r_core) * (r_core * r_core - r * r);
                        let f_soft = f_core * (r / r_core);
                        return (u_soft, f_soft);
                    }
                    eval_full(r)
                };
                let short_sp = Spline1D::tabulate(LUT_R_MIN_A, short_cut, LUT_KNOTS, false, |r| {
                    let (u, f) = eval_capped(r);
                    let (s, ds_dr) = quintic_switch(r, short_on, short_cut);
                    (u * s, f * s - u * ds_dr)
                });
                damping_table[slot] = [
                    short_sp.repulsive_onset_a,
                    short_sp.char_stiffness_npm.sqrt(),
                ];
                let long_sp = if effective_r_cut > short_on + 0.2 {
                    Some(Spline1D::tabulate(
                        short_on,
                        effective_r_cut,
                        LUT_KNOTS,
                        true,
                        |r| {
                            let (u, f) = eval_capped(r);
                            let (s, ds_dr) = quintic_switch(r, short_on, short_cut);
                            let oms = 1.0 - s;
                            (u * oms, f * oms + u * ds_dr)
                        },
                    ))
                } else {
                    None
                };

                short_splines[slot] = Some(short_sp);
                long_splines[slot] = long_sp;
            }
        }

        let short_cut = RESPA_SHORT_CUT_A.min(effective_r_cut);
        let short_on = RESPA_SHORT_ON_A.min(short_cut - 0.2);
        let short_wolf_spline = Spline1D::tabulate(LUT_R_MIN_A, short_cut, LUT_KNOTS, false, |r| {
            let (u, f) = wolf_dsf_unit_eval(r, effective_r_cut, WOLF_ALPHA_INV_A);
            let (s, ds_dr) = quintic_switch(r, short_on, short_cut);
            (u * s, f * s - u * ds_dr)
        });
        let long_wolf_spline =
            Spline1D::tabulate(short_on, effective_r_cut, LUT_KNOTS, true, |r| {
                let (u, f) = wolf_dsf_unit_eval(r, effective_r_cut, WOLF_ALPHA_INV_A);
                let (s, ds_dr) = quintic_switch(r, short_on, short_cut);
                let oms = 1.0 - s;
                (u * oms, f * oms + u * ds_dr)
            });

        Self {
            resolved_kind,
            r_cut: effective_r_cut,
            short_splines,
            long_splines,
            damping_table,
            short_wolf_spline,
            long_wolf_spline,
        }
    }

    /// Evaluates the combined non-electrostatic pair `(U_eV, F_eV_per_A)` by summing the exact
    /// high-resolution short-range and long-range Hermite shells (`U_short + U_long`).
    #[inline]
    #[must_use]
    pub fn eval_pair_slot(&self, pair_slot: usize, r: f64) -> (f64, f64) {
        let r2 = r * r;
        let (us, fs) = self.eval_short_slot_r2(pair_slot, r2);
        let (ul, fl) = self.eval_long_slot_r2(pair_slot, r2);
        (us + ul, (fs + fl) * r)
    }

    /// Zero-`sqrt` evaluation of the r-RESPA short-range pair `(U_short_eV, F_short / r)`.
    #[inline]
    #[must_use]
    pub fn eval_short_slot_r2(&self, pair_slot: usize, r2: f64) -> (f64, f64) {
        self.short_splines
            .get(pair_slot)
            .and_then(|o| o.as_ref())
            .map_or((0.0, 0.0), |sp| sp.eval_r2(r2))
    }

    /// Fused zero-`sqrt` evaluation of short-range pair + optional Wolf/DSF (`|qp| > 1e-4`)
    /// sharing a single Hermite basis calculation.
    #[inline]
    #[must_use]
    fn eval_short_combined_r2(&self, pair_slot: usize, r2: f64, qp: f64) -> (f64, f64) {
        let Some(Some(sp)) = self.short_splines.get(pair_slot) else {
            return (0.0, 0.0);
        };
        if qp.abs() > 1.0e-4 {
            sp.eval_r2_with_wolf(&self.short_wolf_spline, r2, qp)
        } else {
            sp.eval_r2(r2)
        }
    }

    /// Zero-`sqrt` evaluation of the r-RESPA long-range pair `(U_long_eV, F_long / r)`.
    #[inline]
    #[must_use]
    pub fn eval_long_slot_r2(&self, pair_slot: usize, r2: f64) -> (f64, f64) {
        self.long_splines
            .get(pair_slot)
            .and_then(|o| o.as_ref())
            .map_or((0.0, 0.0), |sp| sp.eval_r2(r2))
    }

    /// Fused zero-`sqrt` evaluation of long-range pair + optional Wolf/DSF (`|qp| > 1e-4`)
    /// sharing a single Hermite basis calculation.
    #[inline]
    #[must_use]
    fn eval_long_combined_r2(&self, pair_slot: usize, r2: f64, qp: f64) -> (f64, f64) {
        let Some(Some(sp)) = self.long_splines.get(pair_slot) else {
            return (0.0, 0.0);
        };
        if qp.abs() > 1.0e-4 {
            sp.eval_r2_with_wolf(&self.long_wolf_spline, r2, qp)
        } else {
            sp.eval_r2(r2)
        }
    }

    /// Evaluates the r-RESPA short-range pair `(U_short_eV, F_short_eV_per_A)` (`r <= 4.2 Å`).
    #[inline]
    #[must_use]
    pub fn eval_short_slot(&self, pair_slot: usize, r: f64) -> (f64, f64) {
        self.short_splines
            .get(pair_slot)
            .and_then(|o| o.as_ref())
            .map_or((0.0, 0.0), |sp| sp.eval(r))
    }

    /// Evaluates the r-RESPA long-range pair `(U_long_eV, F_long_eV_per_A)` (`r in [3.2, r_cut]`).
    #[inline]
    #[must_use]
    pub fn eval_long_slot(&self, pair_slot: usize, r: f64) -> (f64, f64) {
        self.long_splines
            .get(pair_slot)
            .and_then(|o| o.as_ref())
            .map_or((0.0, 0.0), |sp| sp.eval(r))
    }

    /// Evaluates the combined non-electrostatic pair `(U_eV, F_eV_per_A)` for `(ea, eb)` at `r`.
    #[inline]
    #[must_use]
    pub fn eval_pair(&self, ea: Element, eb: Element, r: f64) -> (f64, f64) {
        self.eval_pair_slot(species_pair_slot(ea, eb), r)
    }

    /// Evaluates the shifted-force Wolf/DSF unit-charge Coulomb kernel `(g_eV, f_eV_per_A)` at `r`.
    #[inline]
    #[must_use]
    pub fn eval_wolf_unit(&self, r: f64) -> (f64, f64) {
        let r2 = r * r;
        let (us, fs) = self.short_wolf_spline.eval_r2(r2);
        let (ul, fl) = self.long_wolf_spline.eval_r2(r2);
        (us + ul, (fs + fl) * r)
    }

    /// Zero-`sqrt` short-range r-RESPA Wolf/DSF unit kernel `(g_eV, f_r / r)`.
    #[inline]
    #[must_use]
    pub fn eval_short_wolf_r2(&self, r2: f64) -> (f64, f64) {
        self.short_wolf_spline.eval_r2(r2)
    }

    /// Zero-`sqrt` long-range r-RESPA Wolf/DSF unit kernel `(g_eV, f_r / r)`.
    #[inline]
    #[must_use]
    pub fn eval_long_wolf_r2(&self, r2: f64) -> (f64, f64) {
        self.long_wolf_spline.eval_r2(r2)
    }

    /// Returns `(repulsive_onset_a, sqrt(char_stiffness_npm))` for `pair_slot` from L1 array.
    #[inline]
    #[must_use]
    fn damping_entry(&self, pair_slot: usize) -> (f64, f64) {
        let e = self.damping_table[pair_slot.min(NUM_SPECIES_PAIRS - 1)];
        (e[0], e[1])
    }
}

/// Computes deterministic Gasteiger–Marsili static partial charges (`e`) for every atom in
/// `assembly` using 6 damped iterations over covalent `atom.bonds`.
///
/// Strictly antisymmetric bond transfers guarantee exact charge neutrality (`Σ q_i == 0`) on
/// every connected covalent component and every assembly part.
#[must_use]
pub fn compute_gasteiger_charges(assembly: &Assembly) -> Vec<f64> {
    let n = assembly.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let mut q = vec![0.0_f64; n];
    let mut dq = vec![0.0_f64; n];
    let mut params: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n);
    for a in &assembly.atoms {
        params.push(gasteiger_abc_d(a.element, a.hybridization));
    }

    let mut damp = 0.5_f64;
    for _iter in 0..6 {
        dq.fill(0.0);
        for (i, atom) in assembly.atoms.iter().enumerate() {
            let (ai, bi, ci, di) = params[i];
            let qi = q[i];
            let chi_i = ai + bi * qi + ci * qi * qi;
            for b in &atom.bonds {
                let j = b.target();
                if j <= i || j >= n {
                    continue;
                }
                let (aj, bj, cj, dj) = params[j];
                let qj = q[j];
                let chi_j = aj + bj * qj + cj * qj * qj;
                let denom = if chi_j > chi_i { di } else { dj };
                if denom > 1.0e-6 {
                    let transfer = damp * (chi_j - chi_i) / denom;
                    // Positive transfer moves electron density from `i` (less EN) to `j` (more EN),
                    // making `i` more positive and `j` more negative.
                    dq[i] += transfer;
                    dq[j] -= transfer;
                }
            }
        }
        for i in 0..n {
            q[i] += dq[i];
        }
        damp *= 0.5;
    }
    q
}

/// Gasteiger–Marsili quadratic electronegativity parameters `(a, b, c, d_cation)` in `eV`.
/// `d_cation = a + b + c` (except H = `20.02 eV`) per Gasteiger & Marsili (1980).
const fn gasteiger_abc_d(el: Element, hyb: Hybridization) -> (f64, f64, f64, f64) {
    match (el, hyb) {
        (Element::H, _) => (7.17, 6.24, -0.56, 20.02),
        (Element::C, Hybridization::Sp) => (10.39, 9.45, 0.73, 20.57),
        (Element::C, Hybridization::Sp2) => (8.79, 9.32, 1.51, 19.62),
        (Element::C, _) => (7.98, 9.18, 1.88, 19.04),
        (Element::N, Hybridization::Sp2) => (12.87, 11.15, 0.85, 24.87),
        (Element::N, _) => (11.54, 10.82, 1.36, 23.72),
        (Element::O, Hybridization::Sp2) => (17.07, 13.79, 0.47, 31.33),
        (Element::O, _) => (14.18, 12.92, 1.39, 28.49),
        (Element::F, _) => (14.66, 13.85, 2.31, 30.82),
        (Element::Cl, _) => (11.00, 9.69, 1.35, 22.04),
        (Element::S, _) => (10.14, 9.13, 1.38, 20.65),
        (Element::P, _) => (8.90, 8.24, 0.96, 18.10),
        (Element::Si, _) => (6.00, 6.95, 1.40, 14.35),
        (Element::Ge, _) => (6.20, 7.10, 1.40, 14.70),
        (Element::B, _) => (5.98, 6.82, 1.60, 14.40),
        (Element::Al, _) => (5.40, 6.20, 1.30, 12.90),
    }
}

/// Pure-Rust `wasm32`-safe complementary error function `erfc(x)` (`x >= 0`, Abramowitz & Stegun
/// `7.1.26`, max error `< 1.5e-7`).
#[inline]
fn erfc_pos(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    poly * (-x * x).exp()
}

/// Evaluates the exact Fennell–Gezelter Damped-Shifted-Force (DSF) Wolf unit-charge Coulomb kernel
/// `(U_unit_eV, F_unit_eV_per_A)` at `r < r_cut`. Both `U` and `F` vanish identically at `r_cut`.
#[inline]
fn wolf_dsf_unit_eval(r: f64, r_cut: f64, alpha: f64) -> (f64, f64) {
    if r >= r_cut || r <= 1.0e-8 {
        return (0.0, 0.0);
    }
    let two_alpha_over_sqrt_pi = 2.0 * alpha / std::f64::consts::PI.sqrt();
    let ar = alpha * r;
    let ac = alpha * r_cut;
    let erfc_r = erfc_pos(ar);
    let erfc_c = erfc_pos(ac);
    let exp_r = (-ar * ar).exp();
    let exp_c = (-ac * ac).exp();

    let f_raw_r = erfc_r / (r * r) + two_alpha_over_sqrt_pi * exp_r / r;
    let f_raw_c = erfc_c / (r_cut * r_cut) + two_alpha_over_sqrt_pi * exp_c / r_cut;

    let u_unit = COULOMB_EV_A * (erfc_r / r - erfc_c / r_cut + f_raw_c * (r - r_cut));
    let f_unit = COULOMB_EV_A * (f_raw_r - f_raw_c);
    (u_unit, f_unit)
}

/// Computes the exact thresholded (`|q| >= 0.08 e`), per-part charge-neutralized partial
/// charges used by [`AtomicContactEngine`]'s Wolf/DSF polar electrostatics using the default
/// [`crate::PartialChargeMode`] (DFT-trained `EPOLR001` neural charges when bundled, otherwise
/// Gasteiger–Marsili).
#[must_use]
pub fn compute_contact_wolf_charges(assembly: &Assembly) -> Vec<f64> {
    compute_contact_wolf_charges_with_mode(assembly, crate::PartialChargeMode::default(), None)
}

/// Computes thresholded (`|q| >= 0.08 e`), per-part charge-neutralized Wolf/DSF partial charges
/// using an explicit [`crate::PartialChargeMode`] (`Neural`, `Gasteiger`, or `Off`) and optional
/// custom [`crate::PolarChargeModel`].
#[must_use]
pub fn compute_contact_wolf_charges_with_mode(
    assembly: &Assembly,
    charge_mode: crate::PartialChargeMode,
    custom_polar_model: Option<&crate::PolarChargeModel>,
) -> Vec<f64> {
    let raw = crate::compute_partial_charges(assembly, charge_mode, custom_polar_model);
    let n = assembly.atoms.len();
    let mut out = vec![0.0_f64; n];
    if charge_mode == crate::PartialChargeMode::Off {
        return out;
    }
    let num_parts = assembly.parts.len().max(1);
    let mut sum_q = vec![0.0_f64; num_parts];
    let mut count_q = vec![0usize; num_parts];
    for (i, atom) in assembly.atoms.iter().enumerate() {
        let pid = usize::from(atom.part_id);
        let q = raw.get(i).copied().unwrap_or(0.0);
        if pid < num_parts && q.abs() >= 0.08 {
            out[i] = q;
            sum_q[pid] += q;
            count_q[pid] += 1;
        }
    }
    for (i, atom) in assembly.atoms.iter().enumerate() {
        let pid = usize::from(atom.part_id);
        if pid < num_parts && out[i] != 0.0 && count_q[pid] > 0 && sum_q[pid].abs() > 1.0e-12 {
            out[i] -= sum_q[pid] / (count_q[pid] as f64);
        }
    }
    out
}

/// Evaluates exact inter-part (`part_ids[i] != part_ids[j]`) shifted-force Wolf/DSF electrostatic
/// energy (`eV`) and conservative forces (`eV / Å`) for `positions` and partial `charges` (`e`).
#[must_use]
pub fn evaluate_inter_part_wolf_dsf(
    positions: &[DVec3],
    part_ids: &[u16],
    charges: &[f64],
    r_cut: f64,
) -> (f64, Vec<DVec3>) {
    let n = positions.len().min(part_ids.len()).min(charges.len());
    let mut energy_ev = 0.0_f64;
    let mut forces = vec![DVec3::ZERO; positions.len()];
    let r_cut2 = r_cut * r_cut;
    for i in 0..n {
        let qi = charges[i];
        if qi == 0.0 {
            continue;
        }
        let pi = positions[i];
        let pid_i = part_ids[i];
        for j in (i + 1)..n {
            if part_ids[j] == pid_i {
                continue;
            }
            let qp = qi * charges[j];
            if qp.abs() <= 1.0e-8 {
                continue;
            }
            let d = positions[j] - pi;
            let r2 = d.length_squared();
            if r2 <= 1.0e-16 || r2 >= r_cut2 {
                continue;
            }
            let r = r2.sqrt();
            let (u_unit, f_unit) = wolf_dsf_unit_eval(r, r_cut, WOLF_ALPHA_INV_A);
            energy_ev += qp * u_unit;
            // `f_unit > 0` is repulsive along `d / r` (pushing `j` away from `i`).
            let f_on_j = (d / r) * (qp * f_unit);
            forces[j] += f_on_j;
            forces[i] -= f_on_j;
        }
    }
    (energy_ev, forces)
}

/// Precomputed surface-atom record belonging to one assembly part.
#[derive(Debug, Clone, Copy)]
struct SurfaceAtom {
    /// Local rest-frame position in Ångströms.
    rest_pos_a: DVec3,
    /// Element species for `PairForceTable` lookup.
    element: Element,
    /// Static partial charge (`e`) for Wolf/DSF polar electrostatics (strictly neutralized per part).
    charge_e: f64,
}

/// Per-part surface representation and rest-frame bounding sphere.
#[derive(Debug, Clone)]
struct PartContactCloud {
    /// Exposed surface atoms (`bonds.len() < 4` plus any strongly polarized `|q| >= 0.08 e` host
    /// atoms bonded to surface passivants so polar `C+F-` dipoles remain strictly charge-neutral).
    atoms: Vec<SurfaceAtom>,
    /// Rest-frame center of mass in Ångströms.
    rest_com_a: DVec3,
    /// Local bounding sphere center in Ångströms.
    bound_center_a: DVec3,
    /// Local bounding sphere radius in Ångströms.
    bound_radius_a: f64,
    /// Total rigid-body mass of this part (`kg`, used for scale-invariant phonon impact damping).
    part_mass_kg: f64,
    /// Whether this part is controlled by at least one active DOF.
    movable: bool,
}

/// Precomputed active part-pair candidate (at least one part is controlled by a movable DOF).
#[derive(Debug, Clone, Copy)]
struct ActivePartPair {
    part_a: usize,
    part_b: usize,
    /// Scale-invariant reduced rigid-body mass for phonon impact damping (`kg`).
    m_red_part_kg: f64,
}

/// Compact `16`-byte Verlet neighbor pair (4 pairs per 64-byte cache line) indexing directly
/// into `PairForceTable` and `world_pos` within a single `(pa, pb)` [`PairBlock`].
#[derive(Debug, Clone, Copy)]
struct CompactPair {
    ia: u32,
    ib: u32,
    /// Dense `0..78` index into `PairForceTable`.
    pair_slot: u16,
    _pad: u16,
    /// Product of partial charges `q_a * q_b` (`e²`; skipped when `|q_prod| < 1e-4`).
    q_prod: f32,
}

/// Contiguous cache-aligned block of neighbor pairs belonging to a single part pair `(pa, pb)`.
#[derive(Debug, Clone)]
struct PairBlock {
    pa: usize,
    pb: usize,
    /// `0.70 * sqrt(m_red_part_kg)` precomputed once per part pair for phonon impact damping.
    damp_mass_factor: f64,
    pairs: Vec<CompactPair>,
}

/// World-space kinematic state of one assembly part at the current integrator step.
#[derive(Debug, Clone, Copy, Default)]
pub struct PartSpatialState {
    /// World rigid transform (`Å`).
    pub transform: RigidTransform,
    /// World COM position (`Å`).
    pub world_com_a: DVec3,
    /// World linear velocity of COM (`m/s`).
    pub linear_vel_ms: DVec3,
    /// World angular velocity (`rad/s`).
    pub angular_vel_rad_s: DVec3,
}

/// World-space conservative and dissipative wrenches accumulated on one part.
#[derive(Debug, Clone, Copy, Default)]
pub struct PartWrench {
    /// Conservative net force on the part (`N`).
    pub force_cons_n: DVec3,
    /// Conservative net torque about the part's world COM (`N·m`).
    pub torque_cons_nm: DVec3,
    /// Dissipative contact-damping net force on the part (`N`).
    pub force_damp_n: DVec3,
    /// Dissipative contact-damping net torque about the part's world COM (`N·m`).
    pub torque_damp_nm: DVec3,
}

/// Zero-allocation reusable open-addressed 3D spatial hash table for Verlet list rebuilds.
#[derive(Debug, Clone)]
struct FastCellGrid {
    inv_cell: f64,
    heads: Vec<u32>,
    next: Vec<u32>,
    cell_keys: Vec<[i32; 3]>,
    dirty_buckets: Vec<usize>,
    mask: usize,
}

impl FastCellGrid {
    fn new(cell_size_a: f64, initial_capacity: usize) -> Self {
        let bucket_count = (initial_capacity.max(256) * 2).next_power_of_two();
        Self {
            inv_cell: 1.0 / cell_size_a.max(1.0),
            heads: vec![u32::MAX; bucket_count],
            next: Vec::with_capacity(initial_capacity),
            cell_keys: Vec::with_capacity(initial_capacity),
            dirty_buckets: Vec::with_capacity(initial_capacity),
            mask: bucket_count - 1,
        }
    }

    fn clear(&mut self) {
        for &b in &self.dirty_buckets {
            self.heads[b] = u32::MAX;
        }
        self.dirty_buckets.clear();
        self.next.clear();
        self.cell_keys.clear();
    }

    fn ensure_capacity(&mut self, n_atoms: usize) {
        let desired_buckets = (n_atoms.max(256) * 2).next_power_of_two();
        if desired_buckets > self.heads.len() {
            self.heads = vec![u32::MAX; desired_buckets];
            self.dirty_buckets.clear();
            self.mask = desired_buckets - 1;
        }
    }

    #[inline]
    fn cell_coord(&self, p: DVec3) -> [i32; 3] {
        [
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        ]
    }

    #[inline]
    fn hash_cell(&self, c: [i32; 3]) -> usize {
        let h = (c[0] as u64).wrapping_mul(73_856_093)
            ^ (c[1] as u64).wrapping_mul(19_349_663)
            ^ (c[2] as u64).wrapping_mul(83_492_791);
        (h as usize) & self.mask
    }

    fn insert(&mut self, idx: u32, pos: DVec3) {
        let key = self.cell_coord(pos);
        let bucket = self.hash_cell(key);
        let prev_head = self.heads[bucket];
        if prev_head == u32::MAX {
            self.dirty_buckets.push(bucket);
        }
        self.next.push(prev_head);
        self.cell_keys.push(key);
        self.heads[bucket] = idx;
    }

    #[inline]
    fn for_each_neighbor(&self, pos: DVec3, mut f: impl FnMut(usize)) {
        let [cx, cy, cz] = self.cell_coord(pos);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [cx + dx, cy + dy, cz + dz];
                    let bucket = self.hash_cell(key);
                    let mut cur = self.heads[bucket];
                    while cur != u32::MAX {
                        let idx = cur as usize;
                        if self.cell_keys[idx] == key {
                            f(idx);
                        }
                        cur = self.next[idx];
                    }
                }
            }
        }
    }
}

/// Real-time rigid-body atomistic contact engine precomputed once from an [`Assembly`].
///
/// Splits the exact pre-tabulated `UFF + Δ-NN + Wolf/DSF` pair potential into two `C²`-smooth
/// symplectic r-RESPA radial shells:
/// - **Short-range Pauli shell** (`r <= 4.4 Å`, L1-resident compact blocks) evaluated every `5 fs`.
/// - **Long-range dispersion/polar shell** (`r in [3.6, r_cut]`, multi-core parallel `rayon` blocks)
///   evaluated once per outer r-RESPA macro-step (`<= 45 fs`).
#[derive(Debug, Clone)]
pub struct AtomicContactEngine {
    /// Pre-tabulated `256`-knot cubic-Hermite pair LUT (`full`, `short`, `long`, `Wolf/DSF`).
    pair_table: PairForceTable,
    /// Per-part surface-atom clouds indexed by `part_id`.
    parts: Vec<PartContactCloud>,
    /// Interacting part pairs where at least one part is controlled by a movable DOF.
    active_pairs: Vec<ActivePartPair>,
    /// Reusable world-space coordinates per part (frozen parts initialized once).
    world_pos: Vec<Vec<DVec3>>,
    /// Reusable spatial hash grids for short-range and long-range Verlet list rebuilds.
    short_grid: FastCellGrid,
    long_grid: FastCellGrid,
    /// Broadphase & Verlet scratch buffers (zero per-step allocations).
    world_centers: Vec<DVec3>,
    world_aabb_min: Vec<DVec3>,
    world_aabb_max: Vec<DVec3>,
    needed_part: Vec<bool>,
    live_pairs: Vec<ActivePartPair>,
    inserted_indices: Vec<usize>,
    /// Output wrench buffers (`short`, `long`, and combined `total`).
    wrenches_short: Vec<PartWrench>,
    wrenches_long: Vec<PartWrench>,
    wrenches: Vec<PartWrench>,
    /// Short-range Verlet blocks (`r_list_short = RESPA_SHORT_CUT_A + VERLET_SKIN_SHORT_A`).
    short_blocks: Vec<PairBlock>,
    short_active_atoms: Vec<Vec<u32>>,
    short_active_marks: Vec<Vec<bool>>,
    short_list_valid: bool,
    short_build_transforms: Vec<RigidTransform>,
    short_build_centers: Vec<DVec3>,
    /// Long-range Verlet blocks (`r_list_long = cutoff_a + VERLET_SKIN_LONG_A`).
    long_blocks: Vec<PairBlock>,
    long_active_atoms: Vec<Vec<u32>>,
    long_active_marks: Vec<Vec<bool>>,
    long_list_valid: bool,
    long_build_transforms: Vec<RigidTransform>,
    long_build_centers: Vec<DVec3>,
    /// Full cutoff distance in Ångströms (`6.5 Å` for AIREBO/UFF, up to `10.5 Å` for ORB3-D3).
    cutoff_a: f64,
    /// Relative contact damping scale (`0.0` in pure NVE, `1.0` at finite T / damped runs).
    damping_scale: f64,
    /// Per-part mapping from each kept surface atom index to its part-local atom index
    /// (`0..part_atom_count`) for zero-copy modal shape attachment.
    part_local_atom_indices: Vec<Vec<usize>>,
    /// Optional per-part covalent modal shapes on kept surface atoms (`[pid][mode_idx][surf_idx]`).
    part_modal_shapes: Vec<Vec<Vec<DVec3>>>,
    /// Live modal amplitudes in Ångströms (`u_m / 1e-10`) per part (`[pid][mode_idx]`).
    part_modal_u_a: Vec<[f64; MAX_MODAL_MODES]>,
    /// Modal amplitudes at last short-shell Verlet rebuild (`Å`).
    short_build_modal_u_a: Vec<[f64; MAX_MODAL_MODES]>,
    /// Modal amplitudes at last long-shell Verlet rebuild (`Å`).
    long_build_modal_u_a: Vec<[f64; MAX_MODAL_MODES]>,
    /// Exact symplectic generalized modal forces from the short-range shell (`N`).
    modal_q_short_n: Vec<[f64; MAX_MODAL_MODES]>,
    /// Exact symplectic generalized modal forces from the long-range shell (`N`).
    modal_q_long_n: Vec<[f64; MAX_MODAL_MODES]>,
    /// Cached telemetry from the latest short-range and long-range evaluations.
    last_short_u_ev: f64,
    last_long_u_ev: f64,
    last_short_pairs: usize,
    last_long_pairs: usize,
    last_short_min_a: Option<f64>,
    last_long_min_a: Option<f64>,
    short_rebuilds: usize,
    long_rebuilds: usize,
    last_telemetry: AtomicContactTelemetry,
}

impl AtomicContactEngine {
    /// Builds a real-time surface-atom contact engine from `assembly` using `AutoDelta`
    /// (`AIREBO C/H` or `ORB3-D3 Hetero-9` bundled Δ-NN + Wolf/DSF polar electrostatics).
    #[must_use]
    pub fn from_assembly(
        assembly: &Assembly,
        num_parts: usize,
        part_coms_a: &[DVec3],
        movable_parts: &[bool],
        enable_contact_damping: bool,
    ) -> Self {
        Self::from_assembly_with_potential(
            assembly,
            num_parts,
            part_coms_a,
            movable_parts,
            enable_contact_damping,
            AtomicContactPotentialKind::AutoDelta,
            None,
        )
    }

    /// Builds a real-time surface-atom contact engine with an explicit potential selection and
    /// optional custom [`InterPartPairPotential`], using [`crate::PartialChargeMode::default()`].
    #[must_use]
    pub fn from_assembly_with_potential(
        assembly: &Assembly,
        num_parts: usize,
        part_coms_a: &[DVec3],
        movable_parts: &[bool],
        enable_contact_damping: bool,
        requested_potential: AtomicContactPotentialKind,
        custom_inter_pair: Option<&InterPartPairPotential>,
    ) -> Self {
        Self::from_assembly_with_options(
            assembly,
            num_parts,
            part_coms_a,
            movable_parts,
            enable_contact_damping,
            requested_potential,
            custom_inter_pair,
            crate::PartialChargeMode::default(),
            None,
        )
    }

    /// Builds a real-time surface-atom contact engine with explicit potential and polar surface
    /// charge model controls (`Neural`, `Gasteiger`, or `Off`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_assembly_with_options(
        assembly: &Assembly,
        num_parts: usize,
        part_coms_a: &[DVec3],
        movable_parts: &[bool],
        enable_contact_damping: bool,
        requested_potential: AtomicContactPotentialKind,
        custom_inter_pair: Option<&InterPartPairPotential>,
        charge_mode: crate::PartialChargeMode,
        custom_polar_model: Option<&crate::PolarChargeModel>,
    ) -> Self {
        let all_elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
        let pair_table = PairForceTable::build(
            &all_elements,
            requested_potential,
            custom_inter_pair,
            ATOMIC_CONTACT_CUTOFF_A,
        );

        let cutoff_a = pair_table.r_cut;
        // Apply Wolf/DSF polar electrostatics when running `UffWolf` (DFT-trained `ORB3-D3`
        // `inter_pair` already embeds quantum polar electrostatics for C–F/C–O/C–S/Si–O, so
        // gating Wolf avoids double-counting electrostatics on DFT Δ-NN models).
        let use_wolf = matches!(
            pair_table.resolved_kind,
            AtomicContactPotentialKind::UffWolf
        );
        let charges = if use_wolf {
            crate::compute_partial_charges(assembly, charge_mode, custom_polar_model)
        } else {
            Vec::new()
        };

        // Retain surface atoms matched to the potential's physical range:
        // - For `r_cut <= 6.6 Å` (`AIREBO C/H`, `UFF+Wolf`): keep outer-shell atoms (`bonds < 4`)
        //   PLUS their 1-hop covalently bonded subsurface host layer (first-layer sp³ C/Si atoms)
        //   PLUS strongly polarized sites (`|q| >= 0.08 e`) when Wolf/DSF is active.
        // - For long-range DFT potentials (`ORB3-D3`, `r_cut > 6.6 Å`): keep all atoms up to
        //   `25,000` (or 2-hop skin above that) so wide-gap heteroatomic bearings match full
        //   atomistic `compute_mate_pmf_with_delta` within `< 5%`.
        let n_atoms = assembly.atoms.len();
        let mut kept = vec![false; n_atoms];
        if cutoff_a > 6.6 && n_atoms <= 25_000 {
            kept.fill(true);
        } else {
            let mut hetero_hop1 = vec![false; n_atoms];
            for (i, atom) in assembly.atoms.iter().enumerate() {
                if atom.element != Element::C && atom.element != Element::H {
                    hetero_hop1[i] = true;
                    for b in &atom.bonds {
                        let j = b.target();
                        if j < n_atoms {
                            hetero_hop1[j] = true;
                        }
                    }
                }
            }
            for (i, atom) in assembly.atoms.iter().enumerate() {
                let polar_keep = use_wolf && charges.get(i).copied().unwrap_or(0.0).abs() >= 0.10;
                if atom.bonds.len() < 4 || hetero_hop1[i] || polar_keep {
                    kept[i] = true;
                    for b in &atom.bonds {
                        let j = b.target();
                        if j < n_atoms {
                            kept[j] = true;
                        }
                    }
                }
            }
            if cutoff_a > 6.6 {
                let first_hop = kept.clone();
                for (i, atom) in assembly.atoms.iter().enumerate() {
                    if first_hop[i] {
                        for b in &atom.bonds {
                            let j = b.target();
                            if j < n_atoms {
                                kept[j] = true;
                            }
                        }
                    }
                }
            }
        }
        let mut part_atoms: Vec<Vec<SurfaceAtom>> = vec![Vec::new(); num_parts];
        let mut part_local_atom_indices: Vec<Vec<usize>> = vec![Vec::new(); num_parts];
        let mut part_local_counters: Vec<usize> = vec![0; num_parts];
        let mut part_masses_kg: Vec<f64> = vec![0.0; num_parts];
        for (i, atom) in assembly.atoms.iter().enumerate() {
            let pid = usize::from(atom.part_id);
            if pid >= num_parts {
                continue;
            }
            let local_idx = part_local_counters[pid];
            part_local_counters[pid] += 1;
            let m_kg = atom.element.mass_amu() * crate::steric_bridge::AMU_TO_KG;
            part_masses_kg[pid] += m_kg;
            if !kept[i] {
                continue;
            }
            let q_i = if use_wolf {
                let q = charges.get(i).copied().unwrap_or(0.0);
                if q.abs() >= 0.08 { q } else { 0.0 }
            } else {
                0.0
            };
            part_atoms[pid].push(SurfaceAtom {
                rest_pos_a: DVec3::from_array(atom.pos),
                element: atom.element,
                charge_e: q_i,
            });
            part_local_atom_indices[pid].push(local_idx);
        }
        // Enforce exact per-part surface charge neutrality across charged polar surface sites.
        for atoms in &mut part_atoms {
            let mut sum_q = 0.0_f64;
            let mut n_charged = 0usize;
            for a in atoms.iter() {
                if a.charge_e != 0.0 {
                    sum_q += a.charge_e;
                    n_charged += 1;
                }
            }
            if n_charged > 0 && sum_q.abs() > 1.0e-12 {
                let shift = sum_q / (n_charged as f64);
                for a in atoms.iter_mut() {
                    if a.charge_e != 0.0 {
                        a.charge_e -= shift;
                    }
                }
            }
        }

        let mut parts = Vec::with_capacity(num_parts);
        let mut world_pos = Vec::with_capacity(num_parts);
        let mut world_aabb_min = vec![DVec3::ZERO; num_parts];
        let mut world_aabb_max = vec![DVec3::ZERO; num_parts];
        let mut short_active_atoms = Vec::with_capacity(num_parts);
        let mut short_active_marks = Vec::with_capacity(num_parts);
        let mut long_active_atoms = Vec::with_capacity(num_parts);
        let mut long_active_marks = Vec::with_capacity(num_parts);
        let mut max_part_atoms = 0usize;

        for (pid, atoms) in part_atoms.into_iter().enumerate() {
            let rest_com_a = part_coms_a.get(pid).copied().unwrap_or(DVec3::ZERO);
            let (bound_center_a, bound_radius_a) = compute_bounding_sphere(&atoms);
            max_part_atoms = max_part_atoms.max(atoms.len());
            let mut wp = Vec::with_capacity(atoms.len());
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            for a in &atoms {
                wp.push(a.rest_pos_a);
                bmin = bmin.min(a.rest_pos_a);
                bmax = bmax.max(a.rest_pos_a);
            }
            world_aabb_min[pid] = bmin;
            world_aabb_max[pid] = bmax;
            short_active_atoms.push(Vec::new());
            short_active_marks.push(vec![false; atoms.len()]);
            long_active_atoms.push(Vec::new());
            long_active_marks.push(vec![false; atoms.len()]);
            world_pos.push(wp);
            parts.push(PartContactCloud {
                atoms,
                rest_com_a,
                bound_center_a,
                bound_radius_a,
                part_mass_kg: part_masses_kg[pid].max(1.0e-26),
                movable: movable_parts.get(pid).copied().unwrap_or(false),
            });
        }

        let mut active_pairs = Vec::new();
        for a in 0..num_parts {
            if parts[a].atoms.is_empty() {
                continue;
            }
            let mov_a = parts[a].movable;
            for b in (a + 1)..num_parts {
                if parts[b].atoms.is_empty() {
                    continue;
                }
                let mov_b = parts[b].movable;
                if mov_a || mov_b {
                    let m_a = parts[a].part_mass_kg;
                    let m_b = parts[b].part_mass_kg;
                    let m_red_part_kg = match (mov_a, mov_b) {
                        (true, true) => (m_a * m_b) / (m_a + m_b).max(1.0e-30),
                        (true, false) => m_a,
                        (false, true) => m_b,
                        (false, false) => 0.0,
                    };
                    active_pairs.push(ActivePartPair {
                        part_a: a,
                        part_b: b,
                        m_red_part_kg,
                    });
                }
            }
        }

        let r_list_short = RESPA_SHORT_CUT_A.min(cutoff_a) + VERLET_SKIN_SHORT_A;
        let r_list_long = cutoff_a + VERLET_SKIN_LONG_A;
        let short_grid = FastCellGrid::new(r_list_short, max_part_atoms.max(256));
        let long_grid = FastCellGrid::new(r_list_long, max_part_atoms.max(256));
        let live_cap = active_pairs.len();

        Self {
            pair_table,
            parts,
            active_pairs,
            world_pos,
            short_grid,
            long_grid,
            world_centers: vec![DVec3::ZERO; num_parts],
            world_aabb_min,
            world_aabb_max,
            needed_part: vec![false; num_parts],
            live_pairs: Vec::with_capacity(live_cap),
            inserted_indices: Vec::with_capacity(max_part_atoms.max(64)),
            wrenches_short: vec![PartWrench::default(); num_parts],
            wrenches_long: vec![PartWrench::default(); num_parts],
            wrenches: vec![PartWrench::default(); num_parts],
            short_blocks: Vec::with_capacity(live_cap),
            short_active_atoms,
            short_active_marks,
            short_list_valid: false,
            short_build_transforms: vec![RigidTransform::IDENTITY; num_parts],
            short_build_centers: vec![DVec3::ZERO; num_parts],
            long_blocks: Vec::with_capacity(live_cap),
            long_active_atoms,
            long_active_marks,
            long_list_valid: false,
            long_build_transforms: vec![RigidTransform::IDENTITY; num_parts],
            long_build_centers: vec![DVec3::ZERO; num_parts],
            cutoff_a,
            damping_scale: if enable_contact_damping { 1.0 } else { 0.0 },
            part_local_atom_indices,
            part_modal_shapes: vec![Vec::new(); num_parts],
            part_modal_u_a: vec![[0.0; MAX_MODAL_MODES]; num_parts],
            short_build_modal_u_a: vec![[0.0; MAX_MODAL_MODES]; num_parts],
            long_build_modal_u_a: vec![[0.0; MAX_MODAL_MODES]; num_parts],
            modal_q_short_n: vec![[0.0; MAX_MODAL_MODES]; num_parts],
            modal_q_long_n: vec![[0.0; MAX_MODAL_MODES]; num_parts],
            last_short_u_ev: 0.0,
            last_long_u_ev: 0.0,
            last_short_pairs: 0,
            last_long_pairs: 0,
            last_short_min_a: None,
            last_long_min_a: None,
            short_rebuilds: 0,
            long_rebuilds: 0,
            last_telemetry: AtomicContactTelemetry::default(),
        }
    }

    /// Returns the resolved active potential kind (e.g. `AireboChDelta`, `Orb3D3HeteroDelta`, `UffWolf`).
    #[must_use]
    pub const fn resolved_potential_kind(&self) -> AtomicContactPotentialKind {
        self.pair_table.resolved_kind
    }

    /// Returns a reference to the pre-tabulated `256`-knot cubic-Hermite [`PairForceTable`].
    #[must_use]
    pub const fn pair_table(&self) -> &PairForceTable {
        &self.pair_table
    }

    /// Updates whether dissipative repulsive contact damping is enabled (disabled automatically
    /// in strict conservative NVE runs where `T == 0` and all joint drags are zero).
    pub fn set_contact_damping_enabled(&mut self, enabled: bool) {
        self.damping_scale = if enabled { 1.0 } else { 0.0 };
    }

    /// Invalidates both short-range and long-range Verlet neighbor lists (e.g. after a discrete pose reset).
    pub fn invalidate_neighbor_list(&mut self) {
        self.short_list_valid = false;
        self.long_list_valid = false;
    }

    /// Attaches a covalent [`ModalPartBasis`] to its owning part, enabling exact symplectic
    /// per-atom modal deflection and generalized modal force projection during contact evaluation.
    pub fn attach_modal_basis(&mut self, basis: &ModalPartBasis) {
        let pid = usize::from(basis.part_id);
        if pid >= self.parts.len() {
            return;
        }
        let n_modes = basis.modes.len().min(MAX_MODAL_MODES);
        let surf_indices = &self.part_local_atom_indices[pid];
        let mut mode_shapes = Vec::with_capacity(n_modes);
        for mode in basis.modes.iter().take(n_modes) {
            let mut surf_phi = Vec::with_capacity(surf_indices.len());
            for &local_idx in surf_indices {
                let v = mode
                    .shape
                    .get(local_idx)
                    .copied()
                    .map_or(DVec3::ZERO, DVec3::from_array);
                surf_phi.push(v);
            }
            mode_shapes.push(surf_phi);
        }
        self.part_modal_shapes[pid] = mode_shapes;
        self.part_modal_u_a[pid] = [0.0; MAX_MODAL_MODES];
        // Ensure deformable parts participate as movable clouds even if anchored by frozen atoms.
        if n_modes > 0 && !self.parts[pid].movable {
            self.parts[pid].movable = true;
            let num_parts = self.parts.len();
            for other in 0..num_parts {
                if other == pid
                    || self.parts[other].atoms.is_empty()
                    || self.parts[pid].atoms.is_empty()
                {
                    continue;
                }
                let (a, b) = if pid < other {
                    (pid, other)
                } else {
                    (other, pid)
                };
                if !self
                    .active_pairs
                    .iter()
                    .any(|p| p.part_a == a && p.part_b == b)
                {
                    let m_a = self.parts[a].part_mass_kg;
                    let m_b = self.parts[b].part_mass_kg;
                    let m_red = if self.parts[a].movable && self.parts[b].movable {
                        (m_a * m_b) / (m_a + m_b).max(1.0e-30)
                    } else if self.parts[a].movable {
                        m_a
                    } else {
                        m_b
                    };
                    self.active_pairs.push(ActivePartPair {
                        part_a: a,
                        part_b: b,
                        m_red_part_kg: m_red,
                    });
                }
            }
        }
        self.invalidate_neighbor_list();
    }

    /// Updates the live modal amplitudes (`u_m` in meters) for `part_id`.
    #[inline]
    pub fn set_part_modal_amplitudes_m(&mut self, part_id: usize, u_m: &[f64]) {
        if let Some(dst) = self.part_modal_u_a.get_mut(part_id) {
            *dst = [0.0; MAX_MODAL_MODES];
            for (slot, &val_m) in dst.iter_mut().zip(u_m.iter()) {
                *slot = val_m / ANGSTROM_TO_M;
            }
        }
    }

    /// Returns the exact symplectic generalized modal forces (`N`) from the latest short-range pass.
    #[inline]
    #[must_use]
    pub fn modal_short_forces_n(&self, part_id: usize) -> [f64; MAX_MODAL_MODES] {
        self.modal_q_short_n
            .get(part_id)
            .copied()
            .unwrap_or([0.0; MAX_MODAL_MODES])
    }

    /// Returns the exact symplectic generalized modal forces (`N`) from the latest long-range pass.
    #[inline]
    #[must_use]
    pub fn modal_long_forces_n(&self, part_id: usize) -> [f64; MAX_MODAL_MODES] {
        self.modal_q_long_n
            .get(part_id)
            .copied()
            .unwrap_or([0.0; MAX_MODAL_MODES])
    }

    /// Returns the most recent live atomic contact telemetry snapshot.
    #[must_use]
    pub const fn last_telemetry(&self) -> AtomicContactTelemetry {
        self.last_telemetry
    }

    /// Total number of surface atoms tracked across all parts.
    #[must_use]
    pub fn total_surface_atoms(&self) -> usize {
        self.parts.iter().map(|p| p.atoms.len()).sum()
    }

    /// Returns `(short_pair_count, long_pair_count, short_rebuilds, long_rebuilds)`.
    #[must_use]
    pub fn shell_pair_counts(&self) -> (usize, usize, usize, usize) {
        let s: usize = self.short_blocks.iter().map(|b| b.pairs.len()).sum();
        let l: usize = self.long_blocks.iter().map(|b| b.pairs.len()).sum();
        (s, l, self.short_rebuilds, self.long_rebuilds)
    }

    /// Checks whether a Verlet shell (`short` or `long`) needs rebuilding based on the exact
    /// analytical rigid-body + modal chord displacement bound `max1 + max2 >= skin`.
    fn shell_needs_rebuild(&self, part_states: &[PartSpatialState], is_long: bool) -> bool {
        let (valid, build_transforms, build_centers, build_modal_u_a, skin_a) = if is_long {
            (
                self.long_list_valid,
                &self.long_build_transforms,
                &self.long_build_centers,
                &self.long_build_modal_u_a,
                VERLET_SKIN_LONG_A,
            )
        } else {
            (
                self.short_list_valid,
                &self.short_build_transforms,
                &self.short_build_centers,
                &self.short_build_modal_u_a,
                VERLET_SKIN_SHORT_A,
            )
        };
        if !valid {
            return true;
        }
        let mut max1 = 0.0_f64;
        let mut max2 = 0.0_f64;
        for (pid, cloud) in self.parts.iter().enumerate() {
            if !cloud.movable {
                continue;
            }
            let tf = part_states[pid].transform;
            let cur_c = tf.transform_point(cloud.bound_center_a);
            let dc = cur_c.distance(build_centers[pid]);
            let dot = tf
                .rotation
                .dot(build_transforms[pid].rotation)
                .abs()
                .min(1.0);
            let sin_half = (1.0 - dot * dot).max(0.0).sqrt();
            let n_m = self.part_modal_shapes[pid].len();
            let mut modal_disp = 0.0_f64;
            for (&u_now, &u_old) in self.part_modal_u_a[pid]
                .iter()
                .zip(build_modal_u_a[pid].iter())
                .take(n_m)
            {
                modal_disp += (u_now - u_old).abs();
            }
            let disp = dc + 2.0 * cloud.bound_radius_a * sin_half + modal_disp;
            if disp >= max1 {
                max2 = max1;
                max1 = disp;
            } else if disp > max2 {
                max2 = disp;
            }
        }
        max1 + max2 >= skin_a
    }

    /// Rebuilds either the short-range (`is_long == false`) or long-range (`is_long == true`)
    /// grouped `PairBlock` Verlet neighbor list.
    fn rebuild_shell_list(&mut self, part_states: &[PartSpatialState], is_long: bool) {
        let num_parts = self.parts.len();
        let r_list = if is_long {
            self.cutoff_a + VERLET_SKIN_LONG_A
        } else {
            RESPA_SHORT_CUT_A.min(self.cutoff_a) + VERLET_SKIN_SHORT_A
        };
        let r_list2 = r_list * r_list;
        let list_vec = DVec3::splat(r_list);

        let (grid, blocks, active_atoms, active_marks, build_tfs, build_centers, build_modal_u) =
            if is_long {
                (
                    &mut self.long_grid,
                    &mut self.long_blocks,
                    &mut self.long_active_atoms,
                    &mut self.long_active_marks,
                    &mut self.long_build_transforms,
                    &mut self.long_build_centers,
                    &mut self.long_build_modal_u_a,
                )
            } else {
                (
                    &mut self.short_grid,
                    &mut self.short_blocks,
                    &mut self.short_active_atoms,
                    &mut self.short_active_marks,
                    &mut self.short_build_transforms,
                    &mut self.short_build_centers,
                    &mut self.short_build_modal_u_a,
                )
            };

        for (pid, cloud) in self.parts.iter().enumerate() {
            let tf = part_states[pid].transform;
            let c = tf.transform_point(cloud.bound_center_a);
            self.world_centers[pid] = c;
            build_tfs[pid] = tf;
            build_centers[pid] = c;
            build_modal_u[pid] = self.part_modal_u_a[pid];
            self.needed_part[pid] = false;
            for &idx in &active_atoms[pid] {
                active_marks[pid][idx as usize] = false;
            }
            active_atoms[pid].clear();
        }
        blocks.clear();
        self.live_pairs.clear();

        // 1. Broadphase bounding-sphere overlap at `r_list` (+ modal deflection margin).
        for &pair in &self.active_pairs {
            let ca = self.world_centers[pair.part_a];
            let cb = self.world_centers[pair.part_b];
            let mut modal_pad = 0.0_f64;
            for &p in &[pair.part_a, pair.part_b] {
                for &u_val in self.part_modal_u_a[p]
                    .iter()
                    .take(self.part_modal_shapes[p].len())
                {
                    modal_pad += u_val.abs();
                }
            }
            let reach = self.parts[pair.part_a].bound_radius_a
                + self.parts[pair.part_b].bound_radius_a
                + r_list
                + modal_pad;
            if ca.distance_squared(cb) <= reach * reach {
                self.needed_part[pair.part_a] = true;
                self.needed_part[pair.part_b] = true;
                self.live_pairs.push(pair);
            }
        }

        // 2. Transform movable participating parts (+ live modal deformations) & refresh world AABBs.
        for (pid, &needed) in self.needed_part.iter().enumerate() {
            if !needed || !self.parts[pid].movable {
                continue;
            }
            let tf = part_states[pid].transform;
            let src = &self.parts[pid].atoms;
            let dst = &mut self.world_pos[pid];
            let shapes = &self.part_modal_shapes[pid];
            let u_a = self.part_modal_u_a[pid];
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            if shapes.is_empty() {
                for (atom, out) in src.iter().zip(dst.iter_mut()) {
                    let p = tf.transform_point(atom.rest_pos_a);
                    *out = p;
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                }
            } else {
                for (i, (atom, out)) in src.iter().zip(dst.iter_mut()).enumerate() {
                    let mut local = atom.rest_pos_a;
                    for (m, phi_m) in shapes.iter().enumerate() {
                        local += phi_m[i] * u_a[m];
                    }
                    let p = tf.transform_point(local);
                    *out = p;
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                }
            }
            self.world_aabb_min[pid] = bmin;
            self.world_aabb_max[pid] = bmax;
        }

        // 3. Narrowphase spatial-hash scan at `r_list`, emitting compact 16-byte `PairBlock`s.
        for pair_idx in 0..self.live_pairs.len() {
            let pair = self.live_pairs[pair_idx];
            let ov_min =
                self.world_aabb_min[pair.part_a].max(self.world_aabb_min[pair.part_b]) - list_vec;
            let ov_max =
                self.world_aabb_max[pair.part_a].min(self.world_aabb_max[pair.part_b]) + list_vec;
            if ov_min.x > ov_max.x || ov_min.y > ov_max.y || ov_min.z > ov_max.z {
                continue;
            }

            let (pa, pb) =
                if self.parts[pair.part_a].atoms.len() <= self.parts[pair.part_b].atoms.len() {
                    (pair.part_a, pair.part_b)
                } else {
                    (pair.part_b, pair.part_a)
                };

            grid.clear();
            self.inserted_indices.clear();
            let pos_a = &self.world_pos[pa];
            let atoms_a = &self.parts[pa].atoms;
            let pos_b = &self.world_pos[pb];
            let atoms_b = &self.parts[pb].atoms;

            let mut ins_min = DVec3::splat(f64::INFINITY);
            let mut ins_max = DVec3::splat(f64::NEG_INFINITY);
            for (i, &p) in pos_a.iter().enumerate() {
                if p.x >= ov_min.x
                    && p.x <= ov_max.x
                    && p.y >= ov_min.y
                    && p.y <= ov_max.y
                    && p.z >= ov_min.z
                    && p.z <= ov_max.z
                {
                    self.inserted_indices.push(i);
                    ins_min = ins_min.min(p);
                    ins_max = ins_max.max(p);
                }
            }
            if self.inserted_indices.is_empty() {
                continue;
            }
            let q_min = ins_min - list_vec;
            let q_max = ins_max + list_vec;

            grid.ensure_capacity(self.inserted_indices.len());
            for (slot, &i) in self.inserted_indices.iter().enumerate() {
                if let Ok(slot_u32) = u32::try_from(slot) {
                    grid.insert(slot_u32, pos_a[i]);
                }
            }

            #[cfg(not(target_arch = "wasm32"))]
            let block_pairs: Vec<CompactPair> = if pos_b.len() >= 512 {
                let ins = &self.inserted_indices;
                let g = &*grid;
                let chunks: Vec<Vec<CompactPair>> = pos_b
                    .par_chunks(256)
                    .enumerate()
                    .map(|(chunk_idx, chunk)| {
                        let base_j = chunk_idx * 256;
                        let mut local = Vec::new();
                        for (off, &pj) in chunk.iter().enumerate() {
                            if pj.x < q_min.x
                                || pj.x > q_max.x
                                || pj.y < q_min.y
                                || pj.y > q_max.y
                                || pj.z < q_min.z
                                || pj.z > q_max.z
                            {
                                continue;
                            }
                            let j = base_j + off;
                            let Ok(ib_u32) = u32::try_from(j) else {
                                continue;
                            };
                            let aj = atoms_b[j];
                            g.for_each_neighbor(pj, |slot| {
                                let i = ins[slot];
                                let pi = pos_a[i];
                                let r2 = pi.distance_squared(pj);
                                if r2 >= r_list2 {
                                    return;
                                }
                                let Ok(ia_u32) = u32::try_from(i) else {
                                    return;
                                };
                                let ai = atoms_a[i];
                                let p_slot = species_pair_slot(ai.element, aj.element) as u16;
                                let q_prod = (ai.charge_e * aj.charge_e) as f32;
                                local.push(CompactPair {
                                    ia: ia_u32,
                                    ib: ib_u32,
                                    pair_slot: p_slot,
                                    _pad: 0,
                                    q_prod,
                                });
                            });
                        }
                        local
                    })
                    .collect();
                let total_len: usize = chunks.iter().map(Vec::len).sum();
                let mut merged = Vec::with_capacity(total_len);
                for ch in chunks {
                    merged.extend(ch);
                }
                for np in &merged {
                    let i = np.ia as usize;
                    let j = np.ib as usize;
                    if !active_marks[pa][i] {
                        active_marks[pa][i] = true;
                        active_atoms[pa].push(np.ia);
                    }
                    if !active_marks[pb][j] {
                        active_marks[pb][j] = true;
                        active_atoms[pb].push(np.ib);
                    }
                }
                merged
            } else {
                let mut local = Vec::new();
                for (j, &pj) in pos_b.iter().enumerate() {
                    if pj.x < q_min.x
                        || pj.x > q_max.x
                        || pj.y < q_min.y
                        || pj.y > q_max.y
                        || pj.z < q_min.z
                        || pj.z > q_max.z
                    {
                        continue;
                    }
                    let Ok(ib_u32) = u32::try_from(j) else {
                        continue;
                    };
                    let aj = atoms_b[j];
                    grid.for_each_neighbor(pj, |slot| {
                        let i = self.inserted_indices[slot];
                        let pi = pos_a[i];
                        let r2 = pi.distance_squared(pj);
                        if r2 >= r_list2 {
                            return;
                        }
                        let Ok(ia_u32) = u32::try_from(i) else {
                            return;
                        };
                        let ai = atoms_a[i];
                        let p_slot = species_pair_slot(ai.element, aj.element) as u16;
                        let q_prod = (ai.charge_e * aj.charge_e) as f32;
                        local.push(CompactPair {
                            ia: ia_u32,
                            ib: ib_u32,
                            pair_slot: p_slot,
                            _pad: 0,
                            q_prod,
                        });
                        if !active_marks[pa][i] {
                            active_marks[pa][i] = true;
                            active_atoms[pa].push(ia_u32);
                        }
                        if !active_marks[pb][j] {
                            active_marks[pb][j] = true;
                            active_atoms[pb].push(ib_u32);
                        }
                    });
                }
                local
            };

            #[cfg(target_arch = "wasm32")]
            let block_pairs: Vec<CompactPair> = {
                let mut local = Vec::new();
                for (j, &pj) in pos_b.iter().enumerate() {
                    if pj.x < q_min.x
                        || pj.x > q_max.x
                        || pj.y < q_min.y
                        || pj.y > q_max.y
                        || pj.z < q_min.z
                        || pj.z > q_max.z
                    {
                        continue;
                    }
                    let Ok(ib_u32) = u32::try_from(j) else {
                        continue;
                    };
                    let aj = atoms_b[j];
                    grid.for_each_neighbor(pj, |slot| {
                        let i = self.inserted_indices[slot];
                        let pi = pos_a[i];
                        let r2 = pi.distance_squared(pj);
                        if r2 >= r_list2 {
                            return;
                        }
                        let Ok(ia_u32) = u32::try_from(i) else {
                            return;
                        };
                        let ai = atoms_a[i];
                        let p_slot = species_pair_slot(ai.element, aj.element) as u16;
                        let q_prod = (ai.charge_e * aj.charge_e) as f32;
                        local.push(CompactPair {
                            ia: ia_u32,
                            ib: ib_u32,
                            pair_slot: p_slot,
                            _pad: 0,
                            q_prod,
                        });
                        if !active_marks[pa][i] {
                            active_marks[pa][i] = true;
                            active_atoms[pa].push(ia_u32);
                        }
                        if !active_marks[pb][j] {
                            active_marks[pb][j] = true;
                            active_atoms[pb].push(ib_u32);
                        }
                    });
                }
                local
            };

            if !block_pairs.is_empty() {
                blocks.push(PairBlock {
                    pa,
                    pb,
                    damp_mass_factor: 0.70 * pair.m_red_part_kg.sqrt(),
                    pairs: block_pairs,
                });
            }
        }

        for (pid, atoms) in active_atoms.iter_mut().enumerate().take(num_parts) {
            if self.parts[pid].movable && !atoms.is_empty() {
                atoms.sort_unstable();
            }
        }
        if is_long {
            self.long_list_valid = true;
            self.long_rebuilds += 1;
        } else {
            self.short_list_valid = true;
            self.short_rebuilds += 1;
        }
    }

    /// Evaluates the fast r-RESPA **short-range Pauli shell** (`r <= 4.4 Å`) + contact damping,
    /// returning `(u_short_j, short_wrenches_slice)`.
    pub fn evaluate_short_wrenches(
        &mut self,
        part_states: &[PartSpatialState],
    ) -> (f64, &[PartWrench]) {
        let num_parts = self.parts.len();
        for w in &mut self.wrenches_short {
            *w = PartWrench::default();
        }
        self.modal_q_short_n.fill([0.0; MAX_MODAL_MODES]);
        if self.active_pairs.is_empty() || part_states.len() < num_parts {
            self.last_short_u_ev = 0.0;
            self.last_short_pairs = 0;
            self.last_short_min_a = None;
            self.refresh_telemetry(0);
            return (0.0, &self.wrenches_short);
        }

        if self.shell_needs_rebuild(part_states, false) {
            self.rebuild_shell_list(part_states, false);
        } else {
            for (pid, cloud) in self.parts.iter().enumerate() {
                if !cloud.movable || self.short_active_atoms[pid].is_empty() {
                    continue;
                }
                let tf = part_states[pid].transform;
                let atoms = &cloud.atoms;
                let wp = &mut self.world_pos[pid];
                let shapes = &self.part_modal_shapes[pid];
                if shapes.is_empty() {
                    for &idx_u32 in &self.short_active_atoms[pid] {
                        let i = idx_u32 as usize;
                        wp[i] = tf.transform_point(atoms[i].rest_pos_a);
                    }
                } else {
                    let u_a = self.part_modal_u_a[pid];
                    for &idx_u32 in &self.short_active_atoms[pid] {
                        let i = idx_u32 as usize;
                        let mut local = atoms[i].rest_pos_a;
                        for (m, phi_m) in shapes.iter().enumerate() {
                            local += phi_m[i] * u_a[m];
                        }
                        wp[i] = tf.transform_point(local);
                    }
                }
            }
        }

        let short_cut = RESPA_SHORT_CUT_A.min(self.cutoff_a);
        let cut2 = short_cut * short_cut;
        let torque_scale = EV_PER_A_TO_N * ANGSTROM_TO_M;

        let mut total_u_ev = 0.0_f64;
        let mut min_dist2 = f64::INFINITY;
        let mut pairs_within = 0usize;
        let mut active_repulsive = 0usize;

        for block in &self.short_blocks {
            let pa = block.pa;
            let pb = block.pb;
            let pos_a = &self.world_pos[pa];
            let pos_b = &self.world_pos[pb];
            let state_a = part_states[pa];
            let state_b = part_states[pb];
            let com_a = state_a.world_com_a;
            let com_b = state_b.world_com_a;

            let mut f_cons_ev = DVec3::ZERO;
            let mut tau_a_ev = DVec3::ZERO;
            let shapes_a = &self.part_modal_shapes[pa];
            let shapes_b = &self.part_modal_shapes[pb];
            let has_modal_a = !shapes_a.is_empty();
            let has_modal_b = !shapes_b.is_empty();
            let mut qm_a_ev = [0.0_f64; MAX_MODAL_MODES];
            let mut qm_b_ev = [0.0_f64; MAX_MODAL_MODES];

            if !has_modal_a && !has_modal_b {
                for np in &block.pairs {
                    let ia = np.ia as usize;
                    let ib = np.ib as usize;
                    let pi = pos_a[ia];
                    let pj = pos_b[ib];
                    let diff = pi - pj;
                    let r2 = diff.length_squared();
                    if r2 >= cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    pairs_within += 1;
                    if r2 < min_dist2 {
                        min_dist2 = r2;
                    }

                    let p_slot = usize::from(np.pair_slot);
                    let (u_ev, f_over_r) =
                        self.pair_table
                            .eval_short_combined_r2(p_slot, r2, f64::from(np.q_prod));
                    total_u_ev += u_ev;
                    let f_vec_ev = diff * f_over_r;
                    f_cons_ev += f_vec_ev;
                    // Central-force torque identity: `-(pj - com_b) × F == -(pi - com_a) × F + (com_b - com_a) × F`.
                    tau_a_ev += (pi - com_a).cross(f_vec_ev);

                    if f_over_r > 0.0 {
                        let (r_rep_a, _) = self.pair_table.damping_entry(p_slot);
                        if r2 < r_rep_a * r_rep_a {
                            active_repulsive += 1;
                        }
                    }
                }
            } else {
                let rot_a_conj = state_a.transform.rotation.conjugate();
                let rot_b_conj = state_b.transform.rotation.conjugate();
                for np in &block.pairs {
                    let ia = np.ia as usize;
                    let ib = np.ib as usize;
                    let pi = pos_a[ia];
                    let pj = pos_b[ib];
                    let diff = pi - pj;
                    let r2 = diff.length_squared();
                    if r2 >= cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    pairs_within += 1;
                    if r2 < min_dist2 {
                        min_dist2 = r2;
                    }

                    let p_slot = usize::from(np.pair_slot);
                    let (u_ev, f_over_r) =
                        self.pair_table
                            .eval_short_combined_r2(p_slot, r2, f64::from(np.q_prod));
                    total_u_ev += u_ev;
                    let f_vec_ev = diff * f_over_r;
                    f_cons_ev += f_vec_ev;
                    tau_a_ev += (pi - com_a).cross(f_vec_ev);
                    if has_modal_a {
                        let f_loc_a = rot_a_conj * f_vec_ev;
                        for (m, phi_m) in shapes_a.iter().enumerate() {
                            qm_a_ev[m] += phi_m[ia].dot(f_loc_a);
                        }
                    }
                    if has_modal_b {
                        let f_loc_b = rot_b_conj * (-f_vec_ev);
                        for (m, phi_m) in shapes_b.iter().enumerate() {
                            qm_b_ev[m] += phi_m[ib].dot(f_loc_b);
                        }
                    }

                    if f_over_r > 0.0 {
                        let (r_rep_a, _) = self.pair_table.damping_entry(p_slot);
                        if r2 < r_rep_a * r_rep_a {
                            active_repulsive += 1;
                        }
                    }
                }
            }
            let tau_b_ev = -tau_a_ev + (com_b - com_a).cross(f_cons_ev);

            let f_cons_n = f_cons_ev * EV_PER_A_TO_N;
            self.wrenches_short[pa].force_cons_n += f_cons_n;
            self.wrenches_short[pa].torque_cons_nm += tau_a_ev * torque_scale;
            self.wrenches_short[pb].force_cons_n -= f_cons_n;
            self.wrenches_short[pb].torque_cons_nm += tau_b_ev * torque_scale;
            if has_modal_a {
                for (dst, &val) in self.modal_q_short_n[pa].iter_mut().zip(qm_a_ev.iter()) {
                    *dst += val * EV_PER_A_TO_N;
                }
            }
            if has_modal_b {
                for (dst, &val) in self.modal_q_short_n[pb].iter_mut().zip(qm_b_ev.iter()) {
                    *dst += val * EV_PER_A_TO_N;
                }
            }
        }

        self.last_short_u_ev = total_u_ev;
        self.last_short_pairs = pairs_within;
        self.last_short_min_a = min_dist2.is_finite().then(|| min_dist2.sqrt());
        self.refresh_telemetry(active_repulsive);

        (total_u_ev * EV_TO_J, &self.wrenches_short)
    }

    /// Evaluates smooth velocity-dependent short-range collision damping wrenches (`force_damp_n`,
    /// `torque_damp_nm`) using the already-transformed `world_pos` and true post-r-RESPA spatial
    /// velocities in `part_states`.
    ///
    /// Keeping collision damping strictly outside the r-RESPA micro-loop ensures that stationary
    /// wall contacts (where `F_short + F_long == 0` and true velocity is zero) never dissipate
    /// virtual `B_long` half-kick splitting velocities.
    pub fn evaluate_short_damping_wrenches(
        &mut self,
        part_states: &[PartSpatialState],
    ) -> &[PartWrench] {
        for w in &mut self.wrenches_short {
            w.force_damp_n = DVec3::ZERO;
            w.torque_damp_nm = DVec3::ZERO;
        }
        let damp_scale = self.damping_scale;
        if damp_scale <= 0.0
            || self.last_telemetry.active_repulsive_pairs == 0
            || self.active_pairs.is_empty()
            || part_states.len() < self.parts.len()
        {
            return &self.wrenches_short;
        }

        for block in &self.short_blocks {
            let pa = block.pa;
            let pb = block.pb;
            let pos_a = &self.world_pos[pa];
            let pos_b = &self.world_pos[pb];
            let state_a = part_states[pa];
            let state_b = part_states[pb];
            let com_a = state_a.world_com_a;
            let com_b = state_b.world_com_a;

            let mut f_damp_n = DVec3::ZERO;
            let mut tau_a_damp = DVec3::ZERO;
            let mut tau_b_damp = DVec3::ZERO;
            let mut sum_w = 0.0_f64;
            let mut sum_w2 = 0.0_f64;

            for np in &block.pairs {
                let p_slot = usize::from(np.pair_slot);
                let (r_rep_a, sqrt_k_char) = self.pair_table.damping_entry(p_slot);
                let pi = pos_a[np.ia as usize];
                let pj = pos_b[np.ib as usize];
                let diff = pi - pj;
                let r2 = diff.length_squared();
                if r2 >= r_rep_a * r_rep_a || r2 < 1.0e-12 {
                    continue;
                }
                let r = r2.sqrt();
                let frac = ((r_rep_a - r) / r_rep_a).clamp(0.0, 1.0);
                let w = frac * frac;
                if w > 0.0 {
                    sum_w += w;
                    sum_w2 += w * w;
                    let n_hat = diff / r;
                    let c_pref = block.damp_mass_factor * sqrt_k_char;
                    let ri_m = (pi - com_a) * ANGSTROM_TO_M;
                    let rj_m = (pj - com_b) * ANGSTROM_TO_M;
                    let vi = state_a.linear_vel_ms + state_a.angular_vel_rad_s.cross(ri_m);
                    let vj = state_b.linear_vel_ms + state_b.angular_vel_rad_s.cross(rj_m);
                    let v_n = (vi - vj).dot(n_hat);
                    let f_d = n_hat * (-(c_pref * w * damp_scale) * v_n);
                    f_damp_n += f_d;
                    tau_a_damp += ri_m.cross(f_d);
                    tau_b_damp -= rj_m.cross(f_d);
                }
            }

            // For N parallel contact springs (K_tot = N*k), per-pair critical damping scales as
            // C_crit / N = 2*sqrt(M*k) / sqrt(N), making the ringdown rate `gamma = C_eff / M`
            // strictly invariant to bearing length and radius. Using the continuous Kish effective
            // contact count `N_eff = (Σ w_i)² / (Σ w_i²)` eliminates discontinuous jumps when
            // grazing atoms barely cross `r_rep` while matching `1 / sqrt(N)` identically for
            // uniform contacts.
            if sum_w2 > 0.0 {
                let n_eff = ((sum_w * sum_w) / sum_w2).max(1.0);
                if n_eff > 1.0 {
                    let norm = 1.0 / n_eff.sqrt();
                    f_damp_n *= norm;
                    tau_a_damp *= norm;
                    tau_b_damp *= norm;
                }
            }

            self.wrenches_short[pa].force_damp_n += f_damp_n;
            self.wrenches_short[pa].torque_damp_nm += tau_a_damp;
            self.wrenches_short[pb].force_damp_n -= f_damp_n;
            self.wrenches_short[pb].torque_damp_nm += tau_b_damp;
        }

        &self.wrenches_short
    }

    /// Evaluates the smooth r-RESPA **long-range dispersion/polar shell** (`r in [3.6, r_cut]`),
    /// parallelizing across CPU cores via `rayon` on native targets, returning
    /// `(u_long_j, long_wrenches_slice)`.
    pub fn evaluate_long_wrenches(
        &mut self,
        part_states: &[PartSpatialState],
    ) -> (f64, &[PartWrench]) {
        let num_parts = self.parts.len();
        for w in &mut self.wrenches_long {
            *w = PartWrench::default();
        }
        self.modal_q_long_n.fill([0.0; MAX_MODAL_MODES]);
        if self.active_pairs.is_empty()
            || part_states.len() < num_parts
            || self.cutoff_a <= RESPA_SHORT_ON_A + 0.2
        {
            self.last_long_u_ev = 0.0;
            self.last_long_pairs = 0;
            self.last_long_min_a = None;
            return (0.0, &self.wrenches_long);
        }

        if self.shell_needs_rebuild(part_states, true) {
            self.rebuild_shell_list(part_states, true);
        } else {
            for (pid, cloud) in self.parts.iter().enumerate() {
                if !cloud.movable || self.long_active_atoms[pid].is_empty() {
                    continue;
                }
                let tf = part_states[pid].transform;
                let atoms = &cloud.atoms;
                let wp = &mut self.world_pos[pid];
                let shapes = &self.part_modal_shapes[pid];
                if shapes.is_empty() {
                    for &idx_u32 in &self.long_active_atoms[pid] {
                        let i = idx_u32 as usize;
                        wp[i] = tf.transform_point(atoms[i].rest_pos_a);
                    }
                } else {
                    let u_a = self.part_modal_u_a[pid];
                    for &idx_u32 in &self.long_active_atoms[pid] {
                        let i = idx_u32 as usize;
                        let mut local = atoms[i].rest_pos_a;
                        for (m, phi_m) in shapes.iter().enumerate() {
                            local += phi_m[i] * u_a[m];
                        }
                        wp[i] = tf.transform_point(local);
                    }
                }
            }
        }

        let r_min2 = RESPA_SHORT_ON_A * RESPA_SHORT_ON_A;
        let cut2 = self.cutoff_a * self.cutoff_a;
        let torque_scale = EV_PER_A_TO_N * ANGSTROM_TO_M;
        let pair_table = &self.pair_table;

        let mut total_u_ev = 0.0_f64;
        let mut pairs_within = 0usize;
        let mut min_dist2 = f64::INFINITY;

        type LongSliceResult = (
            f64,
            DVec3,
            DVec3,
            DVec3,
            [f64; MAX_MODAL_MODES],
            [f64; MAX_MODAL_MODES],
            usize,
            f64,
        );

        let eval_slice = |slice: &[CompactPair],
                          pos_a: &[DVec3],
                          pos_b: &[DVec3],
                          state_a: PartSpatialState,
                          state_b: PartSpatialState,
                          shapes_a: &[Vec<DVec3>],
                          shapes_b: &[Vec<DVec3>]|
         -> LongSliceResult {
            let com_a = state_a.world_com_a;
            let com_b = state_b.world_com_a;
            let has_ma = !shapes_a.is_empty();
            let has_mb = !shapes_b.is_empty();
            let mut u_sum = 0.0_f64;
            let mut f_sum = DVec3::ZERO;
            let mut ta_sum = DVec3::ZERO;
            let mut qma = [0.0_f64; MAX_MODAL_MODES];
            let mut qmb = [0.0_f64; MAX_MODAL_MODES];
            let mut cnt = 0usize;
            let mut md2 = f64::INFINITY;
            if !has_ma && !has_mb {
                for np in slice {
                    let ia = np.ia as usize;
                    let ib = np.ib as usize;
                    let pi = pos_a[ia];
                    let pj = pos_b[ib];
                    let diff = pi - pj;
                    let r2 = diff.length_squared();
                    if r2 >= cut2 || r2 <= r_min2 {
                        continue;
                    }
                    cnt += 1;
                    if r2 < md2 {
                        md2 = r2;
                    }
                    let (u_ev, f_over_r) = pair_table.eval_long_combined_r2(
                        usize::from(np.pair_slot),
                        r2,
                        f64::from(np.q_prod),
                    );
                    u_sum += u_ev;
                    let f_vec = diff * f_over_r;
                    f_sum += f_vec;
                    ta_sum += (pi - com_a).cross(f_vec);
                }
            } else {
                let rot_a_conj = state_a.transform.rotation.conjugate();
                let rot_b_conj = state_b.transform.rotation.conjugate();
                for np in slice {
                    let ia = np.ia as usize;
                    let ib = np.ib as usize;
                    let pi = pos_a[ia];
                    let pj = pos_b[ib];
                    let diff = pi - pj;
                    let r2 = diff.length_squared();
                    if r2 >= cut2 || r2 <= r_min2 {
                        continue;
                    }
                    cnt += 1;
                    if r2 < md2 {
                        md2 = r2;
                    }
                    let (u_ev, f_over_r) = pair_table.eval_long_combined_r2(
                        usize::from(np.pair_slot),
                        r2,
                        f64::from(np.q_prod),
                    );
                    u_sum += u_ev;
                    let f_vec = diff * f_over_r;
                    f_sum += f_vec;
                    ta_sum += (pi - com_a).cross(f_vec);
                    if has_ma {
                        let f_loc_a = rot_a_conj * f_vec;
                        for (m, phi_m) in shapes_a.iter().enumerate() {
                            qma[m] += phi_m[ia].dot(f_loc_a);
                        }
                    }
                    if has_mb {
                        let f_loc_b = rot_b_conj * (-f_vec);
                        for (m, phi_m) in shapes_b.iter().enumerate() {
                            qmb[m] += phi_m[ib].dot(f_loc_b);
                        }
                    }
                }
            }
            let tb_sum = -ta_sum + (com_b - com_a).cross(f_sum);
            (u_sum, f_sum, ta_sum, tb_sum, qma, qmb, cnt, md2)
        };

        #[cfg(not(target_arch = "wasm32"))]
        let total_long_pairs: usize = self.long_blocks.iter().map(|b| b.pairs.len()).sum();

        #[cfg(not(target_arch = "wasm32"))]
        if self.long_blocks.len() == 1 && total_long_pairs >= 8192 {
            // Single-block fast path: flat single-level `par_chunks(4096)` avoids nested rayon
            // dispatch and intermediate `Vec` allocation on 2-part bearings and gear pairs.
            let block = &self.long_blocks[0];
            let pa = block.pa;
            let pb = block.pb;
            let pos_a = &self.world_pos[pa];
            let pos_b = &self.world_pos[pb];
            let sa = part_states[pa];
            let sb = part_states[pb];
            let sha = &self.part_modal_shapes[pa];
            let shb = &self.part_modal_shapes[pb];
            let (u_b, f_b, ta_b, tb_b, qma_b, qmb_b, cnt_b, md2_b) = block
                .pairs
                .par_chunks(4096)
                .map(|ch| eval_slice(ch, pos_a, pos_b, sa, sb, sha, shb))
                .reduce(
                    || {
                        (
                            0.0,
                            DVec3::ZERO,
                            DVec3::ZERO,
                            DVec3::ZERO,
                            [0.0; MAX_MODAL_MODES],
                            [0.0; MAX_MODAL_MODES],
                            0,
                            f64::INFINITY,
                        )
                    },
                    |a, b| {
                        let mut qma = a.4;
                        let mut qmb = a.5;
                        for m in 0..MAX_MODAL_MODES {
                            qma[m] += b.4[m];
                            qmb[m] += b.5[m];
                        }
                        (
                            a.0 + b.0,
                            a.1 + b.1,
                            a.2 + b.2,
                            a.3 + b.3,
                            qma,
                            qmb,
                            a.6 + b.6,
                            a.7.min(b.7),
                        )
                    },
                );
            total_u_ev += u_b;
            pairs_within += cnt_b;
            min_dist2 = min_dist2.min(md2_b);
            let f_cons_n = f_b * EV_PER_A_TO_N;
            self.wrenches_long[pa].force_cons_n += f_cons_n;
            self.wrenches_long[pa].torque_cons_nm += ta_b * torque_scale;
            self.wrenches_long[pb].force_cons_n -= f_cons_n;
            self.wrenches_long[pb].torque_cons_nm += tb_b * torque_scale;
            for m in 0..MAX_MODAL_MODES {
                self.modal_q_long_n[pa][m] += qma_b[m] * EV_PER_A_TO_N;
                self.modal_q_long_n[pb][m] += qmb_b[m] * EV_PER_A_TO_N;
            }
        } else if total_long_pairs >= 8192 {
            struct LongBlockAccum {
                pa: usize,
                pb: usize,
                u_ev: f64,
                f_ev: DVec3,
                ta_ev: DVec3,
                tb_ev: DVec3,
                qma_ev: [f64; MAX_MODAL_MODES],
                qmb_ev: [f64; MAX_MODAL_MODES],
                cnt: usize,
                md2: f64,
            }
            // Parallel reduction across multi-block assemblies with coarse 4096-pair chunks.
            let world_pos = &self.world_pos;
            let modal_shapes = &self.part_modal_shapes;
            let block_results: Vec<LongBlockAccum> = self
                .long_blocks
                .par_iter()
                .map(|block| {
                    let pa = block.pa;
                    let pb = block.pb;
                    let pos_a = &world_pos[pa];
                    let pos_b = &world_pos[pb];
                    let sa = part_states[pa];
                    let sb = part_states[pb];
                    let sha = &modal_shapes[pa];
                    let shb = &modal_shapes[pb];
                    let (u_ev, f_ev, ta_ev, tb_ev, qma_ev, qmb_ev, cnt, md2) =
                        if block.pairs.len() >= 8192 {
                            block
                                .pairs
                                .par_chunks(4096)
                                .map(|ch| eval_slice(ch, pos_a, pos_b, sa, sb, sha, shb))
                                .reduce(
                                    || {
                                        (
                                            0.0,
                                            DVec3::ZERO,
                                            DVec3::ZERO,
                                            DVec3::ZERO,
                                            [0.0; MAX_MODAL_MODES],
                                            [0.0; MAX_MODAL_MODES],
                                            0,
                                            f64::INFINITY,
                                        )
                                    },
                                    |a, b| {
                                        let mut qma = a.4;
                                        let mut qmb = a.5;
                                        for m in 0..MAX_MODAL_MODES {
                                            qma[m] += b.4[m];
                                            qmb[m] += b.5[m];
                                        }
                                        (
                                            a.0 + b.0,
                                            a.1 + b.1,
                                            a.2 + b.2,
                                            a.3 + b.3,
                                            qma,
                                            qmb,
                                            a.6 + b.6,
                                            a.7.min(b.7),
                                        )
                                    },
                                )
                        } else {
                            eval_slice(&block.pairs, pos_a, pos_b, sa, sb, sha, shb)
                        };
                    LongBlockAccum {
                        pa,
                        pb,
                        u_ev,
                        f_ev,
                        ta_ev,
                        tb_ev,
                        qma_ev,
                        qmb_ev,
                        cnt,
                        md2,
                    }
                })
                .collect();

            for acc in block_results {
                total_u_ev += acc.u_ev;
                pairs_within += acc.cnt;
                min_dist2 = min_dist2.min(acc.md2);
                let f_cons_n = acc.f_ev * EV_PER_A_TO_N;
                self.wrenches_long[acc.pa].force_cons_n += f_cons_n;
                self.wrenches_long[acc.pa].torque_cons_nm += acc.ta_ev * torque_scale;
                self.wrenches_long[acc.pb].force_cons_n -= f_cons_n;
                self.wrenches_long[acc.pb].torque_cons_nm += acc.tb_ev * torque_scale;
                for m in 0..MAX_MODAL_MODES {
                    self.modal_q_long_n[acc.pa][m] += acc.qma_ev[m] * EV_PER_A_TO_N;
                    self.modal_q_long_n[acc.pb][m] += acc.qmb_ev[m] * EV_PER_A_TO_N;
                }
            }
        } else {
            for block in &self.long_blocks {
                let pa = block.pa;
                let pb = block.pb;
                let (u_b, f_b, ta_b, tb_b, qma_b, qmb_b, cnt_b, md2_b) = eval_slice(
                    &block.pairs,
                    &self.world_pos[pa],
                    &self.world_pos[pb],
                    part_states[pa],
                    part_states[pb],
                    &self.part_modal_shapes[pa],
                    &self.part_modal_shapes[pb],
                );
                total_u_ev += u_b;
                pairs_within += cnt_b;
                min_dist2 = min_dist2.min(md2_b);
                let f_cons_n = f_b * EV_PER_A_TO_N;
                self.wrenches_long[pa].force_cons_n += f_cons_n;
                self.wrenches_long[pa].torque_cons_nm += ta_b * torque_scale;
                self.wrenches_long[pb].force_cons_n -= f_cons_n;
                self.wrenches_long[pb].torque_cons_nm += tb_b * torque_scale;
                for m in 0..MAX_MODAL_MODES {
                    self.modal_q_long_n[pa][m] += qma_b[m] * EV_PER_A_TO_N;
                    self.modal_q_long_n[pb][m] += qmb_b[m] * EV_PER_A_TO_N;
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        for block in &self.long_blocks {
            let pa = block.pa;
            let pb = block.pb;
            let (u_b, f_b, ta_b, tb_b, qma_b, qmb_b, cnt_b, md2_b) = eval_slice(
                &block.pairs,
                &self.world_pos[pa],
                &self.world_pos[pb],
                part_states[pa],
                part_states[pb],
                &self.part_modal_shapes[pa],
                &self.part_modal_shapes[pb],
            );
            total_u_ev += u_b;
            pairs_within += cnt_b;
            min_dist2 = min_dist2.min(md2_b);
            let f_cons_n = f_b * EV_PER_A_TO_N;
            self.wrenches_long[pa].force_cons_n += f_cons_n;
            self.wrenches_long[pa].torque_cons_nm += ta_b * torque_scale;
            self.wrenches_long[pb].force_cons_n -= f_cons_n;
            self.wrenches_long[pb].torque_cons_nm += tb_b * torque_scale;
            for m in 0..MAX_MODAL_MODES {
                self.modal_q_long_n[pa][m] += qma_b[m] * EV_PER_A_TO_N;
                self.modal_q_long_n[pb][m] += qmb_b[m] * EV_PER_A_TO_N;
            }
        }

        self.last_long_u_ev = total_u_ev;
        self.last_long_pairs = pairs_within;
        self.last_long_min_a = min_dist2.is_finite().then(|| min_dist2.sqrt());
        self.refresh_telemetry(self.last_telemetry.active_repulsive_pairs);

        (total_u_ev * EV_TO_J, &self.wrenches_long)
    }

    /// Recomputes combined short + long telemetry without heap allocations.
    fn refresh_telemetry(&mut self, active_repulsive: usize) {
        let mut peak_f_n = 0.0_f64;
        for (ws, wl) in self.wrenches_short.iter().zip(&self.wrenches_long) {
            peak_f_n = peak_f_n.max((ws.force_cons_n + wl.force_cons_n).length());
        }
        let min_d = match (self.last_short_min_a, self.last_long_min_a) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        self.last_telemetry = AtomicContactTelemetry {
            pairs_within_cutoff: self.last_short_pairs.max(self.last_long_pairs),
            active_repulsive_pairs: active_repulsive,
            min_contact_dist_a: min_d,
            peak_part_force_nn: peak_f_n * 1.0e9,
            potential_ev: self.last_short_u_ev + self.last_long_u_ev,
        };
    }

    /// Evaluates exact combined (`short + long`) pre-tabulated `UFF + Δ-NN + Wolf/DSF` inter-part
    /// wrenches at `part_states`, returning `(total_potential_j, per_part_wrenches_slice)`.
    pub fn evaluate_wrenches(&mut self, part_states: &[PartSpatialState]) -> (f64, &[PartWrench]) {
        let (u_s, _) = self.evaluate_short_wrenches(part_states);
        let _ = self.evaluate_short_damping_wrenches(part_states);
        let (u_l, _) = self.evaluate_long_wrenches(part_states);
        for ((out, ws), wl) in self
            .wrenches
            .iter_mut()
            .zip(&self.wrenches_short)
            .zip(&self.wrenches_long)
        {
            out.force_cons_n = ws.force_cons_n + wl.force_cons_n;
            out.torque_cons_nm = ws.torque_cons_nm + wl.torque_cons_nm;
            out.force_damp_n = ws.force_damp_n + wl.force_damp_n;
            out.torque_damp_nm = ws.torque_damp_nm + wl.torque_damp_nm;
        }
        (u_s + u_l, &self.wrenches)
    }

    /// Returns the rest-frame center of mass (`Å`) stored for part `pid`.
    #[must_use]
    pub fn part_rest_com_a(&self, pid: usize) -> DVec3 {
        self.parts.get(pid).map_or(DVec3::ZERO, |p| p.rest_com_a)
    }
}

/// Computes a tight rest-frame bounding sphere `(center, radius)` for a part's surface atoms.
fn compute_bounding_sphere(atoms: &[SurfaceAtom]) -> (DVec3, f64) {
    if atoms.is_empty() {
        return (DVec3::ZERO, 0.0);
    }
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for a in atoms {
        min_p = min_p.min(a.rest_pos_a);
        max_p = max_p.max(a.rest_pos_a);
    }
    let center = 0.5 * (min_p + max_p);
    let mut r2_max = 0.0_f64;
    for a in atoms {
        r2_max = r2_max.max(a.rest_pos_a.distance_squared(center));
    }
    (center, r2_max.sqrt())
}

#[cfg(test)]
mod tests {
    use eutactic_core::{Atom, BondOrder, InlineBond, PartMeta};

    use super::*;

    #[test]
    fn pair_force_table_matches_central_differences_below_1e6_across_all_species() {
        let elems = [
            Element::C,
            Element::H,
            Element::F,
            Element::Si,
            Element::N,
            Element::O,
        ];
        let tbl = PairForceTable::build(
            &elems,
            AtomicContactPotentialKind::AutoDelta,
            None,
            ATOMIC_CONTACT_CUTOFF_A,
        );
        let r_cut = tbl.r_cut;
        let h = 1.0e-5;
        for (i, &ea) in elems.iter().enumerate() {
            for &eb in &elems[i..] {
                let slot = species_pair_slot(ea, eb);
                for &r in &[1.10, 1.35, 1.85, 2.35, 2.89, 3.55, 4.00, 4.45, 5.50] {
                    let (u_plus, _) = tbl.eval_pair(ea, eb, r + h);
                    let (u_minus, _) = tbl.eval_pair(ea, eb, r - h);
                    let (u_full, f_ana) = tbl.eval_pair(ea, eb, r);
                    let f_num = -(u_plus - u_minus) / (2.0 * h);
                    let rel = (f_ana - f_num).abs() / f_num.abs().max(1.0e-6);
                    assert!(
                        rel < 1.0e-6,
                        "PairForceTable full gradient mismatch for {ea:?}-{eb:?} at r={r:.3} Å: ana={f_ana:.8e}, num={f_num:.8e}, rel={rel:.3e}"
                    );

                    // Verify r-RESPA short + long exact partition of unity AND individual < 1e-6 gradients!
                    let (us, fs) = tbl.eval_short_slot(slot, r);
                    let (ul, fl) = tbl.eval_long_slot(slot, r);
                    let rel_sum = ((us + ul) - u_full).abs() / u_full.abs().max(1.0);
                    assert!(
                        rel_sum < 1.0e-4,
                        "r-RESPA U_short + U_long != U_full for {ea:?}-{eb:?} at r={r:.3} Å: {} vs {} (rel={rel_sum:.3e})",
                        us + ul,
                        u_full
                    );
                    let (us_p, _) = tbl.eval_short_slot(slot, r + h);
                    let (us_m, _) = tbl.eval_short_slot(slot, r - h);
                    let fs_num = -(us_p - us_m) / (2.0 * h);
                    let rel_s = (fs - fs_num).abs() / fs_num.abs().max(1.0e-6);
                    assert!(
                        rel_s < 1.0e-6,
                        "Short spline gradient mismatch for {ea:?}-{eb:?} at r={r:.3} Å: rel={rel_s:.3e}"
                    );
                    let (ul_p, _) = tbl.eval_long_slot(slot, r + h);
                    let (ul_m, _) = tbl.eval_long_slot(slot, r - h);
                    let fl_num = -(ul_p - ul_m) / (2.0 * h);
                    let rel_l = (fl - fl_num).abs() / fl_num.abs().max(1.0e-6);
                    assert!(
                        rel_l < 1.0e-6,
                        "Long spline gradient mismatch for {ea:?}-{eb:?} at r={r:.3} Å: rel={rel_l:.3e}"
                    );
                }
                let (u_c, f_c) = tbl.eval_pair(ea, eb, r_cut);
                assert!(u_c.abs() < 1.0e-12);
                assert!(f_c.abs() < 1.0e-12);
            }
        }
        // Wolf/DSF unit kernel gradient & cutoff continuity
        for &r in &[1.10, 1.80, 2.60, 3.40, 4.00, 5.40] {
            let (u_plus, _) = tbl.eval_wolf_unit(r + h);
            let (u_minus, _) = tbl.eval_wolf_unit(r - h);
            let (_, f_ana) = tbl.eval_wolf_unit(r);
            let f_num = -(u_plus - u_minus) / (2.0 * h);
            let rel = (f_ana - f_num).abs() / f_num.abs().max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "Wolf/DSF gradient mismatch at r={r:.3} Å: ana={f_ana:.8e}, num={f_num:.8e}, rel={rel:.3e}"
            );
        }
        let (uw_c, fw_c) = tbl.eval_wolf_unit(r_cut);
        assert!(uw_c.abs() < 1.0e-12);
        assert!(fw_c.abs() < 1.0e-12);

        // Also verify explicit Orb3D3HeteroDelta spline gradients remain < 1e-6.
        let tbl_orb = PairForceTable::build(
            &elems,
            AtomicContactPotentialKind::Orb3D3HeteroDelta,
            None,
            ATOMIC_CONTACT_CUTOFF_A,
        );
        for &r in &[1.85, 2.89, 3.60, 4.45, 6.20] {
            let (u_plus, _) = tbl_orb.eval_pair(Element::C, Element::O, r + h);
            let (u_minus, _) = tbl_orb.eval_pair(Element::C, Element::O, r - h);
            let (_, f_ana) = tbl_orb.eval_pair(Element::C, Element::O, r);
            let f_num = -(u_plus - u_minus) / (2.0 * h);
            let rel = (f_ana - f_num).abs() / f_num.abs().max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "Orb3D3HeteroDelta C-O gradient mismatch at r={r:.3} Å: rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn auto_delta_pair_tables_preserve_physical_repulsive_walls_and_vdw_wells() {
        // Pure C/H resolves to AIREBO C/H; heteroatomic resolves to UFF + Wolf/DSF.
        let ch = PairForceTable::build(
            &[Element::C, Element::H],
            AtomicContactPotentialKind::AutoDelta,
            None,
            ATOMIC_CONTACT_CUTOFF_A,
        );
        #[cfg(feature = "bundled-airebo")]
        assert_eq!(ch.resolved_kind, AtomicContactPotentialKind::AireboChDelta);
        #[cfg(not(feature = "bundled-airebo"))]
        assert_eq!(ch.resolved_kind, AtomicContactPotentialKind::UffWolf);
        assert!(
            ch.eval_pair(Element::C, Element::H, 2.50).0 > 0.01,
            "C-H at 2.50 Å must be repulsive"
        );
        assert!(
            ch.eval_pair(Element::C, Element::C, 3.00).0 > 0.01,
            "C-C at 3.00 Å must be repulsive"
        );

        let hetero_elems = [
            Element::C,
            Element::H,
            Element::Si,
            Element::Ge,
            Element::N,
            Element::O,
            Element::F,
            Element::S,
            Element::Cl,
        ];
        let hetero = PairForceTable::build(
            &hetero_elems,
            AtomicContactPotentialKind::AutoDelta,
            None,
            ATOMIC_CONTACT_CUTOFF_A,
        );
        #[cfg(feature = "bundled-dft-hetero")]
        assert_eq!(
            hetero.resolved_kind,
            AtomicContactPotentialKind::Orb3D3HeteroDelta
        );
        #[cfg(not(feature = "bundled-dft-hetero"))]
        assert_eq!(hetero.resolved_kind, AtomicContactPotentialKind::UffWolf);
        assert!(
            hetero.eval_pair(Element::C, Element::H, 2.50).0 > 0.01,
            "Heteroatomic AutoDelta C-H at 2.50 Å must be repulsive (no adhesive RBF artifact)"
        );
        assert!(
            hetero.eval_pair(Element::C, Element::C, 3.00).0 > 0.01,
            "Heteroatomic AutoDelta C-C at 3.00 Å must be repulsive"
        );
        assert!(
            hetero.eval_pair(Element::H, Element::H, 1.50).0 > 1.0,
            "Heteroatomic AutoDelta H-H at 1.50 Å must have strong Pauli repulsion"
        );
        // Non-bonded vdW well depth across all 9 species must stay physically modest (> -20 meV).
        for (i, &ea) in hetero_elems.iter().enumerate() {
            for &eb in &hetero_elems[i..] {
                let mut u_min = f64::INFINITY;
                for k in 150..650 {
                    let r = (k as f64) * 0.01;
                    u_min = u_min.min(hetero.eval_pair(ea, eb, r).0);
                }
                assert!(
                    u_min > -0.020,
                    "Unphysical deep non-bonded well for {ea:?}-{eb:?}: {:.1} meV",
                    u_min * 1e3
                );
            }
        }
    }

    #[test]
    fn gasteiger_charges_polarize_cf_bond_and_preserve_exact_neutrality() {
        let mut asm = Assembly::new("CF4 Polarity Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "CF4".to_string(),
            material_summary: "Fluorocarbon".to_string(),
            frozen: false,
            visible: true,
        });
        asm.atoms.push(Atom::new(
            [0.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            1,
        ));
        let dirs = [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        for (idx, d) in dirs.iter().enumerate() {
            let v = DVec3::from_array(*d).normalize() * 1.35;
            let f_idx = idx + 1;
            asm.atoms.push(Atom::new(
                v.to_array(),
                Element::F,
                Hybridization::Sp3,
                0,
                (f_idx + 1) as u32,
            ));
            if let Some(b) = InlineBond::new(f_idx as u32, BondOrder::Single) {
                asm.atoms[0].bonds.push(b);
            }
            if let Some(b) = InlineBond::new(0, BondOrder::Single) {
                asm.atoms[f_idx].bonds.push(b);
            }
        }
        let q = compute_gasteiger_charges(&asm);
        let net: f64 = q.iter().sum();
        assert!(net.abs() < 1.0e-12, "net charge must be 0, got {net:.3e}");
        assert!(
            q[0] > 0.30,
            "C in CF4 must be positively polarized, got {:.3}",
            q[0]
        );
        for &qf in &q[1..] {
            assert!(
                qf < -0.08,
                "F in CF4 must be negatively polarized, got {qf:.3}"
            );
        }
    }

    #[test]
    fn fused_wolf_spline_matches_separate_evaluation_to_machine_precision() {
        let elems = [Element::C, Element::N, Element::O, Element::S, Element::H];
        let tbl = PairForceTable::build(
            &elems,
            AtomicContactPotentialKind::UffWolf,
            None,
            ATOMIC_CONTACT_CUTOFF_A,
        );
        let slot = species_pair_slot(Element::C, Element::O);
        let qp = -0.18_f64;
        for &r in &[1.05, 1.85, 2.55, 3.25, 3.70, 4.15, 4.80, 5.80, 6.45] {
            let r2 = r * r;
            let (us_sep, fs_sep) = tbl.eval_short_slot_r2(slot, r2);
            let (uw_s, fw_s) = tbl.eval_short_wolf_r2(r2);
            let (us_fused, fs_fused) = tbl.eval_short_combined_r2(slot, r2, qp);
            let us_ref = us_sep + qp * uw_s;
            let fs_ref = fs_sep + qp * fw_s;
            assert!(
                (us_fused - us_ref).abs() <= 1.0e-12 * us_ref.abs().max(1.0),
                "short U mismatch at r={r}: {us_fused} vs {us_ref}"
            );
            assert!(
                (fs_fused - fs_ref).abs() <= 1.0e-12 * fs_ref.abs().max(1.0),
                "short F/r mismatch at r={r}: {fs_fused} vs {fs_ref}"
            );

            let (ul_sep, fl_sep) = tbl.eval_long_slot_r2(slot, r2);
            let (uw_l, fw_l) = tbl.eval_long_wolf_r2(r2);
            let (ul_fused, fl_fused) = tbl.eval_long_combined_r2(slot, r2, qp);
            let ul_ref = ul_sep + qp * uw_l;
            let fl_ref = fl_sep + qp * fw_l;
            assert!(
                (ul_fused - ul_ref).abs() <= 1.0e-12 * ul_ref.abs().max(1.0),
                "long U mismatch at r={r}: {ul_fused} vs {ul_ref}"
            );
            assert!(
                (fl_fused - fl_ref).abs() <= 1.0e-12 * fl_ref.abs().max(1.0),
                "long F/r mismatch at r={r}: {fl_fused} vs {fl_ref}"
            );
        }
    }

    #[test]
    fn kish_effective_contact_damping_is_grazing_continuous_and_scale_invariant() {
        use eutactic_core::{Atom, Hybridization, PartMeta, RigidTransform};

        // Build two assemblies: (a) 1 strongly overlapping C..C pair at r = 2.60 Å, and
        // (b) the same pair PLUS 15 barely-grazing C..C pairs just inside r_rep (~3.85 Å).
        // Under naive integer 1/sqrt(N) normalization, the 15 grazing pairs would cause a
        // sudden 4x drop in damping force; under Kish N_eff = (Σ w)² / (Σ w²), change is < 0.1%.
        let make_pair_asm = |n_grazing: usize| -> Assembly {
            let mut asm = Assembly::new("Kish Grazing Test");
            for (pid, name, frozen) in [(0u16, "Base", true), (1u16, "Slider", false)] {
                asm.parts.push(PartMeta {
                    id: pid,
                    name: name.to_string(),
                    material_summary: "C".to_string(),
                    visible: true,
                    frozen,
                });
            }
            let mut sid = 1u32;
            // Strong primary contact at r = 2.60 Å along X.
            asm.atoms.push(Atom::new(
                [0.0, 0.0, 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                sid,
            ));
            sid += 1;
            asm.atoms.push(Atom::new(
                [2.60, 0.0, 0.0],
                Element::C,
                Hybridization::Sp3,
                1,
                sid,
            ));
            sid += 1;
            // Add `n_grazing` pairs spaced far apart in Z at r = 3.84 Å (just inside C-C r_rep).
            for k in 0..n_grazing {
                let z = 12.0 * ((k + 1) as f64);
                asm.atoms.push(Atom::new(
                    [0.0, 0.0, z],
                    Element::C,
                    Hybridization::Sp3,
                    0,
                    sid,
                ));
                sid += 1;
                asm.atoms.push(Atom::new(
                    [3.84, 0.0, z],
                    Element::C,
                    Hybridization::Sp3,
                    1,
                    sid,
                ));
                sid += 1;
            }
            asm
        };

        let eval_f_damp_x = |asm: &Assembly| -> f64 {
            let coms = vec![DVec3::ZERO, DVec3::new(2.60, 0.0, 0.0)];
            let movable = vec![false, true];
            let mut eng = AtomicContactEngine::from_assembly_with_potential(
                asm,
                2,
                &coms,
                &movable,
                true,
                AtomicContactPotentialKind::UffWolf,
                None,
            );
            let states = vec![
                PartSpatialState {
                    transform: RigidTransform::IDENTITY,
                    world_com_a: coms[0],
                    linear_vel_ms: DVec3::ZERO,
                    angular_vel_rad_s: DVec3::ZERO,
                },
                PartSpatialState {
                    transform: RigidTransform::IDENTITY,
                    world_com_a: coms[1],
                    linear_vel_ms: DVec3::new(-100.0, 0.0, 0.0),
                    angular_vel_rad_s: DVec3::ZERO,
                },
            ];
            let _ = eng.evaluate_short_wrenches(&states);
            let w = eng.evaluate_short_damping_wrenches(&states);
            // Normalize by sqrt(m_red) so we isolate the contact-count factor cleanly.
            let m_part = ((asm.atoms.len() / 2) as f64) * Element::C.mass_amu();
            w[1].force_damp_n.x / m_part.sqrt()
        };

        let f_single = eval_f_damp_x(&make_pair_asm(0));
        let f_grazed = eval_f_damp_x(&make_pair_asm(15));
        let rel_jump = (f_grazed - f_single).abs() / f_single.abs().max(1.0e-30);
        assert!(
            f_single > 0.0 && rel_jump < 1.0e-2,
            "Kish N_eff damping must stay continuous across grazing contacts: single={f_single:.4e}, grazed={f_grazed:.4e}, rel={rel_jump:.4e}"
        );
    }
}

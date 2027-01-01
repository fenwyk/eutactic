//! Composable atom selection query language, set algebra, and spatial/topological combinators.
//!
//! Provides a pure-Rust, zero-dependency query DSL (`NSL`-inspired, tailored for atomistic CAD)
//! that scales to `100k+`-atom assemblies via packed `u64` bitsets and [`SpatialHash`] radius
//! lookups:
//!
//! - **Predicates:** `all`, `none`, `selected`, `@saved_name`, `element:F,Cl` (`el:`),
//!   `part:rotor` / `part:0`, `hyb:sp3,sp2`, `frozen`, `mobile`, `passivant`, `surface`,
//!   `bulk`, `active`, `dimer`, `concave`, `visible`, `hidden`, `heavy`, `dangling`,
//!   `index:1..100`, `drc:error|warning|advisory|any|clash|drag|dangling|strain|coldweld`.
//! - **Scalar comparisons (with `A`/`Å`/`nm` and `eV`/`meV` unit suffixes):**
//!   `x`, `y`, `z`, `r` (cylindrical XY radius), `radius` (3D distance from origin),
//!   `bonds`, `valence`, `clearance`, `strain`, `force`, `charge`, `abs_charge`, `drift`.
//! - **Spatial & topological combinators:**
//!   `within <dist> of <expr>`, `beyond <dist> of <expr>`,
//!   `within <N> bonds of <expr>`, `bonded to <expr>`, `molecule of <expr>` / `connected to <expr>`.
//! - **Boolean & set algebra:**
//!   `not` / `!`, `and` / `&` / `&&`, `or` / `|` / `||`, `xor` / `^`, `except`, and `(...)`.

use std::collections::{BTreeMap, VecDeque};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::Assembly;
use crate::drc::{DrcReport, DrcRule, DrcSeverity};
use crate::element::{AtomFlags, Element, Hybridization};
use crate::spatial::SpatialHash;

/// Set-algebra operation used when applying a query, marquee drag, or named set to the active
/// atom selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionCombineMode {
    /// Replace the current selection with the incoming set.
    #[default]
    Replace,
    /// Union (`current ∪ incoming`).
    Add,
    /// Set difference (`current \ incoming`).
    Subtract,
    /// Intersection (`current ∩ incoming`).
    Intersect,
}

impl SelectionCombineMode {
    /// Segmented-control index (`0` = Replace, `1` = Add, `2` = Subtract, `3` = Intersect).
    #[must_use]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Replace => 0,
            Self::Add => 1,
            Self::Subtract => 2,
            Self::Intersect => 3,
        }
    }

    /// Reconstructs the combine mode from a segmented-control index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Add,
            2 => Self::Subtract,
            3 => Self::Intersect,
            _ => Self::Replace,
        }
    }

    /// Plain-language display label for UI and CLI output.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Replace => "Replace",
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Intersect => "Intersect",
        }
    }

    /// Compact toolbar segment label.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Replace => "New",
            Self::Add => "Add",
            Self::Subtract => "Sub",
            Self::Intersect => "Int",
        }
    }
}

/// User-bookmarked atom selection persisted inside `.eutactic` project bundles and referenced in
/// queries via `@name`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedSelectionSet {
    /// Identifier without leading `@` (e.g. `"bore_rim"`).
    pub name: String,
    /// Optional query expression that created this set.
    #[serde(default)]
    pub query: Option<String>,
    /// Sorted, deduplicated 0-based atom indices belonging to this set.
    #[serde(default)]
    pub atom_indices: Vec<usize>,
}

/// Normalizes a user-entered named selection identifier for `@name` query references.
#[must_use]
pub fn sanitize_selection_name(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('@').trim();
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_sep = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '_' || ch == '-' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

/// Parse or evaluation error returned by [`SelectionExpr::parse`] or [`evaluate_selection`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct SelectionError {
    /// 0-based byte offset in the query string where the error occurred (if applicable).
    pub position: usize,
    /// Plain-language diagnostic message suitable for UI status badges and CLI stderr.
    pub message: String,
}

impl SelectionError {
    fn new(position: usize, message: impl Into<String>) -> Self {
        Self {
            position,
            message: message.into(),
        }
    }
}

/// Boolean atom-role predicate inside [`SelectionExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomRolePredicate {
    /// Atom is pinned (`FROZEN`) or belongs to a frozen part.
    Frozen,
    /// Atom is free to move (neither atom nor part frozen).
    Mobile,
    /// Atom is a surface passivant (`PASSIVANT`).
    Passivant,
    /// Surface atom (passivant, active site, reconstructed dimer, under-coordinated, or bonded to a passivant).
    Surface,
    /// Interior bulk atom (`not surface`).
    Bulk,
    /// Reactive / bare radical site (`ACTIVE_SITE` or unsatisfied covalent valence).
    Active,
    /// Reconstructed surface dimer atom (`RECONSTRUCTED`).
    Dimer,
    /// Concave-junction passivant bridge atom (`CONCAVE_BRIDGE`).
    Concave,
    /// Atom belongs to a currently visible part.
    Visible,
    /// Atom belongs to a currently hidden part.
    Hidden,
    /// Any non-hydrogen atom (`element != H`).
    Heavy,
    /// Atom with fewer covalent bonds than its nominal target valence.
    Dangling,
}

/// Atomic DRC filter category inside [`SelectionExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrcQueryKind {
    /// Any atom cited by any DRC finding.
    Any,
    /// Atoms cited by Error-severity DRC findings.
    Error,
    /// Atoms cited by Warning-severity DRC findings.
    Warning,
    /// Atoms cited by Advisory-severity DRC findings.
    Advisory,
    /// Inter-part or intra-part steric clashes.
    Clash,
    /// Inter-part high-drag tight-clearance findings.
    Drag,
    /// Unsatisfied-valence findings.
    Dangling,
    /// Bond-length, bond-angle, or small-ring strain findings.
    Strain,
    /// Cold-welding hazard findings.
    ColdWeld,
    /// Over-coordinated atom findings.
    OverCoordinated,
}

/// Per-atom numeric metric supported by comparison predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarMetric {
    /// Posed world X coordinate (Å).
    X,
    /// Posed world Y coordinate (Å).
    Y,
    /// Posed world Z coordinate (Å).
    Z,
    /// Cylindrical XY distance from the Z axis `sqrt(x² + y²)` (Å).
    RadialXY,
    /// Spherical 3D distance from the origin `sqrt(x² + y² + z²)` (Å).
    DistanceOrigin,
    /// Current covalent bond count.
    Bonds,
    /// Nominal covalent valence capacity.
    Valence,
    /// Nearest inter-part clearance distance from Atomic DRC (Å).
    Clearance,
    /// Per-atom mechanical strain energy (eV).
    Strain,
    /// Per-atom residual force magnitude (eV/Å).
    Force,
    /// Per-atom signed partial charge (e).
    Charge,
    /// Per-atom absolute partial charge magnitude `|q|` (e).
    AbsCharge,
    /// Relaxed-vs-CAD positional drift (Å).
    Drift,
}

/// Numeric comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Equal (`=` or `==`).
    Eq,
    /// Not equal (`!=`).
    Ne,
}

impl CompareOp {
    fn eval(self, lhs: f64, rhs: f64) -> bool {
        const EPS: f64 = 1e-6;
        match self {
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs + EPS,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs + EPS >= rhs,
            Self::Eq => (lhs - rhs).abs() <= EPS,
            Self::Ne => (lhs - rhs).abs() > EPS,
        }
    }
}

/// Parsed composable atom-selection expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum SelectionExpr {
    /// Matches all atoms in the assembly.
    All,
    /// Matches zero atoms.
    None,
    /// References the currently active selection (`selected`).
    CurrentSelected,
    /// References a saved [`NamedSelectionSet`] (`@name`).
    NamedSet(String),
    /// Matches any atom whose element is in the list (`element:F,Cl`).
    Elements(Vec<Element>),
    /// Matches atoms belonging to a specific numeric part ID (`part:1`).
    PartId(u16),
    /// Matches atoms belonging to any part whose name contains the substring (case-insensitive).
    PartName(String),
    /// Matches atoms with any of the listed hybridizations (`hyb:sp3,sp2`).
    Hybridizations(Vec<Hybridization>),
    /// Matches atoms satisfying an [`AtomRolePredicate`].
    Role(AtomRolePredicate),
    /// Matches atoms whose 1-based atom number falls in any inclusive `(start, end)` range.
    IndexRanges(Vec<(usize, usize)>),
    /// Matches atoms cited by matching Atomic DRC findings.
    Drc(DrcQueryKind),
    /// Numeric threshold comparison on a per-atom geometric, topology, or physics scalar.
    ScalarCmp {
        /// Metric being tested.
        metric: ScalarMetric,
        /// Comparison operator.
        op: CompareOp,
        /// Threshold value normalized to canonical units (Å for lengths, eV for energy, e for charge).
        value: f64,
    },
    /// Logical complement (`not expr` / `!expr`).
    Not(Box<Self>),
    /// Logical intersection (`a and b`).
    And(Box<Self>, Box<Self>),
    /// Logical union (`a or b`).
    Or(Box<Self>, Box<Self>),
    /// Logical symmetric difference (`a xor b`).
    Xor(Box<Self>, Box<Self>),
    /// Set difference (`a except b`).
    Except(Box<Self>, Box<Self>),
    /// Matches atoms within `radius_angstrom` (Euclidean posed 3D distance) of any atom in `target`.
    WithinDistance {
        /// Inclusive search radius in Ångströms.
        radius_angstrom: f64,
        /// Target reference atom expression.
        target: Box<Self>,
    },
    /// Matches atoms strictly farther than `radius_angstrom` from every atom in `target`.
    BeyondDistance {
        /// Exclusive cutoff distance in Ångströms.
        radius_angstrom: f64,
        /// Target reference atom expression.
        target: Box<Self>,
    },
    /// Matches atoms reachable within `hops` covalent bonds of `target`.
    BondedTo {
        /// Maximum covalent graph hop distance (`>= 1`).
        hops: usize,
        /// If `true`, includes the seed atoms in `target` (`within N bonds of`); if `false`,
        /// returns strict neighbors outside `target` (`bonded to`).
        inclusive: bool,
        /// Seed reference expression.
        target: Box<Self>,
    },
    /// Matches complete connected covalent molecules containing at least one atom from `target`.
    MoleculeOf(Box<Self>),
}

impl SelectionExpr {
    /// Parses a composable selection query string into a [`SelectionExpr`] AST.
    pub fn parse(input: &str) -> Result<Self, SelectionError> {
        let tokens = tokenize(input)?;
        if tokens.is_empty() {
            return Err(SelectionError::new(
                0,
                "Enter a selection query (for example: element:F and within 4A of part:rotor).",
            ));
        }
        let mut parser = Parser { tokens, pos: 0 };
        let expr = parser.parse_or()?;
        if let Some(tok) = parser.peek() {
            return Err(SelectionError::new(
                tok.pos,
                format!("Unexpected token '{}' in selection query.", tok.text),
            ));
        }
        Ok(expr)
    }

    /// Returns `true` when evaluating this expression reads per-atom strain or force metrics.
    #[must_use]
    pub fn needs_strain_or_force(&self) -> bool {
        match self {
            Self::ScalarCmp {
                metric: ScalarMetric::Strain | ScalarMetric::Force,
                ..
            } => true,
            Self::Not(inner)
            | Self::WithinDistance { target: inner, .. }
            | Self::BeyondDistance { target: inner, .. }
            | Self::BondedTo { target: inner, .. }
            | Self::MoleculeOf(inner) => inner.needs_strain_or_force(),
            Self::And(a, b) | Self::Or(a, b) | Self::Xor(a, b) | Self::Except(a, b) => {
                a.needs_strain_or_force() || b.needs_strain_or_force()
            }
            _ => false,
        }
    }

    /// Returns `true` when evaluating this expression reads per-atom partial charges.
    #[must_use]
    pub fn needs_partial_charges(&self) -> bool {
        match self {
            Self::ScalarCmp {
                metric: ScalarMetric::Charge | ScalarMetric::AbsCharge,
                ..
            } => true,
            Self::Not(inner)
            | Self::WithinDistance { target: inner, .. }
            | Self::BeyondDistance { target: inner, .. }
            | Self::BondedTo { target: inner, .. }
            | Self::MoleculeOf(inner) => inner.needs_partial_charges(),
            Self::And(a, b) | Self::Or(a, b) | Self::Xor(a, b) | Self::Except(a, b) => {
                a.needs_partial_charges() || b.needs_partial_charges()
            }
            _ => false,
        }
    }
}

/// Borrowed evaluation environment for [`evaluate_selection`].
pub struct SelectionContext<'a> {
    /// Target atomistic assembly.
    pub assembly: &'a Assembly,
    /// Optional precomputed posed world coordinates (Å). Computed on demand if `None`.
    pub posed_positions: Option<&'a [DVec3]>,
    /// Optional Atomic DRC audit report (for `drc:*` and `clearance`).
    pub drc: Option<&'a DrcReport>,
    /// Optional per-atom strain energies in eV.
    pub per_atom_strain_ev: &'a [f32],
    /// Optional per-atom residual force magnitudes in eV/Å.
    pub per_atom_force_ev_a: &'a [f32],
    /// Optional per-atom partial charges in elementary charge units (`e`).
    pub per_atom_charge_e: &'a [f32],
    /// Optional per-atom relaxed-vs-CAD displacement magnitudes in Å.
    pub per_atom_drift_a: &'a [f32],
    /// Currently selected 0-based atom indices (referenced by `selected`).
    pub current_selection: &'a [usize],
    /// Named selection sets available for `@name` lookups.
    pub named_sets: &'a [NamedSelectionSet],
}

impl<'a> SelectionContext<'a> {
    /// Builds a minimal context over `assembly` with optional DRC and empty physics overlays.
    #[must_use]
    pub const fn new(assembly: &'a Assembly, drc: Option<&'a DrcReport>) -> Self {
        Self {
            assembly,
            posed_positions: None,
            drc,
            per_atom_strain_ev: &[],
            per_atom_force_ev_a: &[],
            per_atom_charge_e: &[],
            per_atom_drift_a: &[],
            current_selection: &[],
            named_sets: &[],
        }
    }
}

/// Compact summary of an atom selection for Inspector readouts, camera framing, and CLI JSON output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionSummary {
    /// Total matched atoms.
    pub matched_atoms: usize,
    /// Total atoms in the assembly.
    pub total_atoms: usize,
    /// Per-element counts keyed by IUPAC symbol (`"C"`, `"F"`, ...).
    pub element_counts: BTreeMap<String, usize>,
    /// Per-part counts keyed by plain-language part display name.
    pub part_counts: BTreeMap<String, usize>,
    /// World-space bounding box center in Ångströms (`None` if empty).
    pub center_angstrom: Option<[f64; 3]>,
    /// Bounding sphere radius in Ångströms (`0.0` if empty).
    pub radius_angstrom: f64,
}

/// Summarizes `selection` over `assembly` (optionally reusing precomputed `posed_positions`).
#[must_use]
pub fn summarize_selection(
    assembly: &Assembly,
    selection: &[usize],
    posed_positions: Option<&[DVec3]>,
) -> SelectionSummary {
    let owned_posed;
    let posed = match posed_positions {
        Some(p) if p.len() == assembly.atoms.len() => p,
        _ => {
            owned_posed = assembly.posed_positions();
            &owned_posed
        }
    };
    let mut element_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut part_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    let mut matched_atoms = 0usize;

    for &idx in selection {
        if let Some(atom) = assembly.atoms.get(idx) {
            matched_atoms += 1;
            *element_counts
                .entry(atom.element.symbol().to_string())
                .or_insert(0) += 1;
            let part_label = assembly
                .parts
                .iter()
                .find(|p| p.id == atom.part_id)
                .map_or_else(|| format!("Part {}", atom.part_id), |p| p.name.clone());
            *part_counts.entry(part_label).or_insert(0) += 1;
            if let Some(&pos) = posed.get(idx) {
                min_p = min_p.min(pos);
                max_p = max_p.max(pos);
            }
        }
    }

    let (center_angstrom, radius_angstrom) =
        if matched_atoms > 0 && min_p.is_finite() && max_p.is_finite() {
            let c = 0.5 * (min_p + max_p);
            let half = 0.5 * (max_p - min_p);
            (Some([c.x, c.y, c.z]), half.length().max(2.0))
        } else {
            (None, 0.0)
        };

    SelectionSummary {
        matched_atoms,
        total_atoms: assembly.atoms.len(),
        element_counts,
        part_counts,
        center_angstrom,
        radius_angstrom,
    }
}

/// Parses and evaluates `query` against `ctx`, returning sorted deduplicated 0-based atom indices.
pub fn evaluate_selection_query(
    query: &str,
    ctx: &SelectionContext<'_>,
) -> Result<Vec<usize>, SelectionError> {
    let expr = SelectionExpr::parse(query)?;
    evaluate_selection(&expr, ctx)
}

/// Evaluates a parsed [`SelectionExpr`] against `ctx`, returning sorted deduplicated 0-based atom indices.
pub fn evaluate_selection(
    expr: &SelectionExpr,
    ctx: &SelectionContext<'_>,
) -> Result<Vec<usize>, SelectionError> {
    let owned_posed;
    let posed = match ctx.posed_positions {
        Some(p) if p.len() == ctx.assembly.atoms.len() => p,
        _ => {
            owned_posed = ctx.assembly.posed_positions();
            &owned_posed
        }
    };
    let mask = eval_expr(expr, ctx, posed)?;
    Ok(mask.to_indices())
}

/// Combines `current` and `incoming` atom selections according to `mode` in `O(N / 64)`.
#[must_use]
pub fn combine_selections(
    mode: SelectionCombineMode,
    current: &[usize],
    incoming: &[usize],
    atom_count: usize,
) -> Vec<usize> {
    let mut a = AtomMask::from_indices(atom_count, current);
    let b = AtomMask::from_indices(atom_count, incoming);
    match mode {
        SelectionCombineMode::Replace => b.to_indices(),
        SelectionCombineMode::Add => {
            a.or_assign(&b);
            a.to_indices()
        }
        SelectionCombineMode::Subtract => {
            a.subtract_assign(&b);
            a.to_indices()
        }
        SelectionCombineMode::Intersect => {
            a.and_assign(&b);
            a.to_indices()
        }
    }
}

/// Expands `selection` inclusively by `hops` covalent bond hops across `assembly`.
#[must_use]
pub fn grow_selection_by_bonds(
    assembly: &Assembly,
    selection: &[usize],
    hops: usize,
) -> Vec<usize> {
    let n = assembly.atoms.len();
    let seed = AtomMask::from_indices(n, selection);
    let grown = expand_bonds_mask(assembly, &seed, hops, true);
    grown.to_indices()
}

/// Expands `selection` to complete covalently connected molecules across `assembly`.
#[must_use]
pub fn expand_selection_to_molecules(assembly: &Assembly, selection: &[usize]) -> Vec<usize> {
    let n = assembly.atoms.len();
    let seed = AtomMask::from_indices(n, selection);
    let expanded = expand_molecules_mask(assembly, &seed);
    expanded.to_indices()
}

/// Returns the complement of `selection` over `0..atom_count`.
#[must_use]
pub fn invert_selection(atom_count: usize, selection: &[usize]) -> Vec<usize> {
    let mut mask = AtomMask::from_indices(atom_count, selection);
    mask.invert();
    mask.to_indices()
}

// =============================================================================
// Packed u64 Bitset (L1-resident set algebra for 100k+ atoms)
// =============================================================================

#[derive(Clone)]
struct AtomMask {
    len: usize,
    words: Vec<u64>,
}

impl AtomMask {
    fn empty(len: usize) -> Self {
        Self {
            len,
            words: vec![0u64; len.div_ceil(64)],
        }
    }

    fn all(len: usize) -> Self {
        let mut m = Self {
            len,
            words: vec![u64::MAX; len.div_ceil(64)],
        };
        m.trim_tail();
        m
    }

    fn from_indices(len: usize, indices: &[usize]) -> Self {
        let mut m = Self::empty(len);
        for &idx in indices {
            m.set(idx);
        }
        m
    }

    fn trim_tail(&mut self) {
        let rem = self.len % 64;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        if idx < self.len
            && let Some(w) = self.words.get_mut(idx / 64)
        {
            *w |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        self.words
            .get(idx / 64)
            .is_some_and(|w| (*w & (1u64 << (idx % 64))) != 0)
    }

    fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    fn invert(&mut self) {
        for w in &mut self.words {
            *w = !*w;
        }
        self.trim_tail();
    }

    fn and_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= *b;
        }
    }

    fn or_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= *b;
        }
    }

    fn xor_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a ^= *b;
        }
        self.trim_tail();
    }

    fn subtract_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= !*b;
        }
    }

    fn to_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.count());
        for (wi, &word) in self.words.iter().enumerate() {
            let mut bits = word;
            let base = wi * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < self.len {
                    out.push(idx);
                }
                bits &= bits - 1;
            }
        }
        out
    }
}

// =============================================================================
// Evaluator
// =============================================================================

fn eval_expr(
    expr: &SelectionExpr,
    ctx: &SelectionContext<'_>,
    posed: &[DVec3],
) -> Result<AtomMask, SelectionError> {
    let asm = ctx.assembly;
    let n = asm.atoms.len();
    match expr {
        SelectionExpr::All => Ok(AtomMask::all(n)),
        SelectionExpr::None => Ok(AtomMask::empty(n)),
        SelectionExpr::CurrentSelected => Ok(AtomMask::from_indices(n, ctx.current_selection)),
        SelectionExpr::NamedSet(name) => {
            let needle = sanitize_selection_name(name);
            let Some(found) = ctx
                .named_sets
                .iter()
                .find(|s| sanitize_selection_name(&s.name) == needle)
            else {
                return Err(SelectionError::new(
                    0,
                    format!("Unknown saved selection '@{name}'."),
                ));
            };
            Ok(AtomMask::from_indices(n, &found.atom_indices))
        }
        SelectionExpr::Elements(elems) => {
            let mut m = AtomMask::empty(n);
            for (idx, atom) in asm.atoms.iter().enumerate() {
                if elems.contains(&atom.element) {
                    m.set(idx);
                }
            }
            Ok(m)
        }
        SelectionExpr::PartId(pid) => {
            let mut m = AtomMask::empty(n);
            for (idx, atom) in asm.atoms.iter().enumerate() {
                if atom.part_id == *pid {
                    m.set(idx);
                }
            }
            Ok(m)
        }
        SelectionExpr::PartName(substr) => {
            let q = substr.to_ascii_lowercase();
            let matched_parts: Vec<u16> = asm
                .parts
                .iter()
                .filter(|p| p.name.to_ascii_lowercase().contains(&q))
                .map(|p| p.id)
                .collect();
            let mut m = AtomMask::empty(n);
            if !matched_parts.is_empty() {
                for (idx, atom) in asm.atoms.iter().enumerate() {
                    if matched_parts.contains(&atom.part_id) {
                        m.set(idx);
                    }
                }
            }
            Ok(m)
        }
        SelectionExpr::Hybridizations(hybs) => {
            let mut m = AtomMask::empty(n);
            for (idx, atom) in asm.atoms.iter().enumerate() {
                if hybs.contains(&atom.hybridization) {
                    m.set(idx);
                }
            }
            Ok(m)
        }
        SelectionExpr::Role(role) => Ok(eval_role(*role, asm)),
        SelectionExpr::IndexRanges(ranges) => {
            let mut m = AtomMask::empty(n);
            for &(lo1, hi1) in ranges {
                let start = lo1.saturating_sub(1);
                let end = hi1.min(n);
                for idx in start..end {
                    m.set(idx);
                }
            }
            Ok(m)
        }
        SelectionExpr::Drc(kind) => Ok(eval_drc(*kind, n, ctx.drc)),
        SelectionExpr::ScalarCmp { metric, op, value } => {
            Ok(eval_scalar(*metric, *op, *value, ctx, posed))
        }
        SelectionExpr::Not(inner) => {
            let mut m = eval_expr(inner, ctx, posed)?;
            m.invert();
            Ok(m)
        }
        SelectionExpr::And(a, b) => {
            let mut ma = eval_expr(a, ctx, posed)?;
            if ma.is_empty() {
                return Ok(ma);
            }
            let mb = eval_expr(b, ctx, posed)?;
            ma.and_assign(&mb);
            Ok(ma)
        }
        SelectionExpr::Or(a, b) => {
            let mut ma = eval_expr(a, ctx, posed)?;
            let mb = eval_expr(b, ctx, posed)?;
            ma.or_assign(&mb);
            Ok(ma)
        }
        SelectionExpr::Xor(a, b) => {
            let mut ma = eval_expr(a, ctx, posed)?;
            let mb = eval_expr(b, ctx, posed)?;
            ma.xor_assign(&mb);
            Ok(ma)
        }
        SelectionExpr::Except(a, b) => {
            let mut ma = eval_expr(a, ctx, posed)?;
            if ma.is_empty() {
                return Ok(ma);
            }
            let mb = eval_expr(b, ctx, posed)?;
            ma.subtract_assign(&mb);
            Ok(ma)
        }
        SelectionExpr::WithinDistance {
            radius_angstrom,
            target,
        } => {
            let seed = eval_expr(target, ctx, posed)?;
            Ok(eval_within_distance(posed, &seed, *radius_angstrom))
        }
        SelectionExpr::BeyondDistance {
            radius_angstrom,
            target,
        } => {
            let seed = eval_expr(target, ctx, posed)?;
            if seed.is_empty() {
                return Ok(AtomMask::all(n));
            }
            let mut inside = eval_within_distance(posed, &seed, *radius_angstrom);
            inside.invert();
            Ok(inside)
        }
        SelectionExpr::BondedTo {
            hops,
            inclusive,
            target,
        } => {
            let seed = eval_expr(target, ctx, posed)?;
            Ok(expand_bonds_mask(asm, &seed, *hops, *inclusive))
        }
        SelectionExpr::MoleculeOf(target) => {
            let seed = eval_expr(target, ctx, posed)?;
            Ok(expand_molecules_mask(asm, &seed))
        }
    }
}

fn eval_role(role: AtomRolePredicate, asm: &Assembly) -> AtomMask {
    let n = asm.atoms.len();
    let max_pid = asm
        .parts
        .iter()
        .map(|p| usize::from(p.id))
        .max()
        .unwrap_or(0);
    let mut part_frozen = vec![false; max_pid + 1];
    let mut part_visible = vec![true; max_pid + 1];
    for p in &asm.parts {
        let idx = usize::from(p.id);
        if let Some(slot) = part_frozen.get_mut(idx) {
            *slot = p.frozen;
        }
        if let Some(slot) = part_visible.get_mut(idx) {
            *slot = p.visible;
        }
    }

    let mut m = AtomMask::empty(n);
    for (idx, atom) in asm.atoms.iter().enumerate() {
        let pf = part_frozen
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(false);
        let pv = part_visible
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(true);
        let target_val = atom.target_valence();
        let is_dangling = atom.bonds.len() < target_val;
        let is_surface = || {
            atom.flags.contains(AtomFlags::SURFACE)
                || atom.flags.contains(AtomFlags::PASSIVANT)
                || atom.flags.contains(AtomFlags::ACTIVE_SITE)
                || atom.flags.contains(AtomFlags::RECONSTRUCTED)
                || is_dangling
                || atom.bonds.iter().any(|b| {
                    asm.atoms
                        .get(b.target())
                        .is_some_and(|nb| nb.flags.contains(AtomFlags::PASSIVANT))
                })
        };

        let matched = match role {
            AtomRolePredicate::Frozen => atom.flags.contains(AtomFlags::FROZEN) || pf,
            AtomRolePredicate::Mobile => !atom.flags.contains(AtomFlags::FROZEN) && !pf,
            AtomRolePredicate::Passivant => atom.flags.contains(AtomFlags::PASSIVANT),
            AtomRolePredicate::Surface => is_surface(),
            AtomRolePredicate::Bulk => !is_surface(),
            AtomRolePredicate::Active => atom.flags.contains(AtomFlags::ACTIVE_SITE) || is_dangling,
            AtomRolePredicate::Dimer => atom.flags.contains(AtomFlags::RECONSTRUCTED),
            AtomRolePredicate::Concave => atom.flags.contains(AtomFlags::CONCAVE_BRIDGE),
            AtomRolePredicate::Visible => pv,
            AtomRolePredicate::Hidden => !pv,
            AtomRolePredicate::Heavy => atom.element != Element::H,
            AtomRolePredicate::Dangling => is_dangling,
        };
        if matched {
            m.set(idx);
        }
    }
    m
}

fn eval_drc(kind: DrcQueryKind, atom_count: usize, drc: Option<&DrcReport>) -> AtomMask {
    let mut m = AtomMask::empty(atom_count);
    let Some(report) = drc else {
        return m;
    };
    for finding in &report.findings {
        let matches = match kind {
            DrcQueryKind::Any => true,
            DrcQueryKind::Error => finding.severity == DrcSeverity::Error,
            DrcQueryKind::Warning => finding.severity == DrcSeverity::Warning,
            DrcQueryKind::Advisory => finding.severity == DrcSeverity::Advisory,
            DrcQueryKind::Clash => matches!(
                finding.rule,
                DrcRule::InterPartHardClash | DrcRule::IntraPartStericClash
            ),
            DrcQueryKind::Drag => finding.rule == DrcRule::InterPartHighDrag,
            DrcQueryKind::Dangling => finding.rule == DrcRule::DanglingValence,
            DrcQueryKind::Strain => matches!(
                finding.rule,
                DrcRule::BondLengthStrain | DrcRule::BondAngleStrain | DrcRule::SmallRingStrain
            ),
            DrcQueryKind::ColdWeld => finding.rule == DrcRule::ColdWeldHazard,
            DrcQueryKind::OverCoordinated => finding.rule == DrcRule::OverCoordinated,
        };
        if matches {
            m.set(finding.primary_atom);
            if let Some(sec) = finding.secondary_atom {
                m.set(sec);
            }
        }
    }
    m
}

fn eval_scalar(
    metric: ScalarMetric,
    op: CompareOp,
    rhs: f64,
    ctx: &SelectionContext<'_>,
    posed: &[DVec3],
) -> AtomMask {
    let n = ctx.assembly.atoms.len();
    let mut m = AtomMask::empty(n);
    for (idx, atom) in ctx.assembly.atoms.iter().enumerate() {
        let lhs_opt: Option<f64> = match metric {
            ScalarMetric::X => posed.get(idx).map(|p| p.x),
            ScalarMetric::Y => posed.get(idx).map(|p| p.y),
            ScalarMetric::Z => posed.get(idx).map(|p| p.z),
            ScalarMetric::RadialXY => posed.get(idx).map(|p| p.x.hypot(p.y)),
            ScalarMetric::DistanceOrigin => posed.get(idx).map(|p| p.length()),
            #[allow(clippy::cast_precision_loss)]
            ScalarMetric::Bonds => Some(atom.bonds.len() as f64),
            #[allow(clippy::cast_precision_loss)]
            ScalarMetric::Valence => Some(atom.target_valence() as f64),
            ScalarMetric::Clearance => ctx
                .drc
                .and_then(|d| d.per_atom_clearance_angstrom.get(idx).copied())
                .filter(|v| v.is_finite())
                .map(f64::from),
            ScalarMetric::Strain => ctx.per_atom_strain_ev.get(idx).copied().map(f64::from),
            ScalarMetric::Force => ctx.per_atom_force_ev_a.get(idx).copied().map(f64::from),
            ScalarMetric::Charge => ctx.per_atom_charge_e.get(idx).copied().map(f64::from),
            ScalarMetric::AbsCharge => ctx
                .per_atom_charge_e
                .get(idx)
                .copied()
                .map(|q| f64::from(q.abs())),
            ScalarMetric::Drift => ctx.per_atom_drift_a.get(idx).copied().map(f64::from),
        };
        if let Some(lhs) = lhs_opt
            && op.eval(lhs, rhs)
        {
            m.set(idx);
        }
    }
    m
}

fn eval_within_distance(posed: &[DVec3], seed: &AtomMask, radius: f64) -> AtomMask {
    let n = posed.len();
    let mut out = AtomMask::empty(n);
    if seed.is_empty() || !radius.is_finite() || radius < 0.0 {
        return out;
    }
    let r2 = radius * radius;
    let seed_indices = seed.to_indices();
    // Choose cell edge = max(radius, 1.5 Å) so every radius query visits at most 3×3×3 = 27 cells.
    let cell_size = radius.max(1.5);
    if seed_indices.len() * 4 <= n {
        // Sparse seed set: index all atoms and probe around each seed atom.
        let mut grid = SpatialHash::with_capacity(cell_size, n.min(65_536));
        for (idx, &p) in posed.iter().enumerate() {
            grid.insert(idx, p);
        }
        for s_idx in seed_indices {
            if let Some(&sp) = posed.get(s_idx) {
                grid.for_each_in_radius(sp, radius, |cand| {
                    if !out.contains(cand)
                        && let Some(&cp) = posed.get(cand)
                        && cp.distance_squared(sp) <= r2
                    {
                        out.set(cand);
                    }
                });
            }
        }
    } else {
        // Dense seed set: index seed atoms and test each non-seed atom against nearby seeds.
        let mut grid = SpatialHash::with_capacity(cell_size, seed_indices.len().min(65_536));
        for s_idx in seed_indices {
            out.set(s_idx);
            if let Some(&sp) = posed.get(s_idx) {
                grid.insert(s_idx, sp);
            }
        }
        for (idx, &p) in posed.iter().enumerate() {
            if out.contains(idx) {
                continue;
            }
            let mut hit = false;
            grid.for_each_in_radius(p, radius, |s_idx| {
                if !hit
                    && let Some(&sp) = posed.get(s_idx)
                    && p.distance_squared(sp) <= r2
                {
                    hit = true;
                }
            });
            if hit {
                out.set(idx);
            }
        }
    }
    out
}

fn expand_bonds_mask(asm: &Assembly, seed: &AtomMask, hops: usize, inclusive: bool) -> AtomMask {
    let n = asm.atoms.len();
    if seed.is_empty() {
        return AtomMask::empty(n);
    }
    if hops == 0 {
        return if inclusive {
            seed.clone()
        } else {
            AtomMask::empty(n)
        };
    }

    let mut visited = seed.clone();
    let mut frontier: Vec<usize> = seed.to_indices();
    let mut next_frontier: Vec<usize> = Vec::new();

    for _ in 0..hops {
        next_frontier.clear();
        for &idx in &frontier {
            if let Some(atom) = asm.atoms.get(idx) {
                for bond in &atom.bonds {
                    let nb = bond.target();
                    if nb < n && !visited.contains(nb) {
                        visited.set(nb);
                        next_frontier.push(nb);
                    }
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    if !inclusive {
        visited.subtract_assign(seed);
    }
    visited
}

fn expand_molecules_mask(asm: &Assembly, seed: &AtomMask) -> AtomMask {
    let n = asm.atoms.len();
    let mut visited = seed.clone();
    let mut queue: VecDeque<usize> = seed.to_indices().into_iter().collect();
    while let Some(idx) = queue.pop_front() {
        if let Some(atom) = asm.atoms.get(idx) {
            for bond in &atom.bonds {
                let nb = bond.target();
                if nb < n && !visited.contains(nb) {
                    visited.set(nb);
                    queue.push_back(nb);
                }
            }
        }
    }
    visited
}

// =============================================================================
// Lexer & Recursive-Descent Parser
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    LParen,
    RParen,
    Colon,
    Comma,
    DotDot,
    Bang,
    Amp,
    Pipe,
    Caret,
    Op(CompareOp),
    Quoted,
    Word,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    text: String,
    pos: usize,
}

fn tokenize(input: &str) -> Result<Vec<Token>, SelectionError> {
    let mut out = Vec::new();
    let mut iter = input.char_indices().peekable();
    while let Some(&(pos, ch)) = iter.peek() {
        if ch.is_whitespace() {
            iter.next();
            continue;
        }
        match ch {
            '(' => {
                iter.next();
                out.push(Token {
                    kind: TokKind::LParen,
                    text: "(".to_string(),
                    pos,
                });
            }
            ')' => {
                iter.next();
                out.push(Token {
                    kind: TokKind::RParen,
                    text: ")".to_string(),
                    pos,
                });
            }
            ':' => {
                iter.next();
                out.push(Token {
                    kind: TokKind::Colon,
                    text: ":".to_string(),
                    pos,
                });
            }
            ',' => {
                iter.next();
                out.push(Token {
                    kind: TokKind::Comma,
                    text: ",".to_string(),
                    pos,
                });
            }
            '^' => {
                iter.next();
                out.push(Token {
                    kind: TokKind::Caret,
                    text: "^".to_string(),
                    pos,
                });
            }
            '!' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '=') {
                    iter.next();
                    out.push(Token {
                        kind: TokKind::Op(CompareOp::Ne),
                        text: "!=".to_string(),
                        pos,
                    });
                } else {
                    out.push(Token {
                        kind: TokKind::Bang,
                        text: "!".to_string(),
                        pos,
                    });
                }
            }
            '&' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '&') {
                    iter.next();
                }
                out.push(Token {
                    kind: TokKind::Amp,
                    text: "&".to_string(),
                    pos,
                });
            }
            '|' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '|') {
                    iter.next();
                }
                out.push(Token {
                    kind: TokKind::Pipe,
                    text: "|".to_string(),
                    pos,
                });
            }
            '<' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '=') {
                    iter.next();
                    out.push(Token {
                        kind: TokKind::Op(CompareOp::Le),
                        text: "<=".to_string(),
                        pos,
                    });
                } else {
                    out.push(Token {
                        kind: TokKind::Op(CompareOp::Lt),
                        text: "<".to_string(),
                        pos,
                    });
                }
            }
            '>' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '=') {
                    iter.next();
                    out.push(Token {
                        kind: TokKind::Op(CompareOp::Ge),
                        text: ">=".to_string(),
                        pos,
                    });
                } else {
                    out.push(Token {
                        kind: TokKind::Op(CompareOp::Gt),
                        text: ">".to_string(),
                        pos,
                    });
                }
            }
            '=' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '=') {
                    iter.next();
                }
                out.push(Token {
                    kind: TokKind::Op(CompareOp::Eq),
                    text: "=".to_string(),
                    pos,
                });
            }
            '"' | '\'' => {
                let quote = ch;
                iter.next();
                let mut val = String::new();
                let mut closed = false;
                while let Some((_, c)) = iter.next() {
                    if c == quote {
                        closed = true;
                        break;
                    }
                    if c == '\\'
                        && let Some((_, esc)) = iter.next()
                    {
                        val.push(esc);
                        continue;
                    }
                    val.push(c);
                }
                if !closed {
                    return Err(SelectionError::new(
                        pos,
                        "Unterminated quoted string in selection query.",
                    ));
                }
                out.push(Token {
                    kind: TokKind::Quoted,
                    text: val,
                    pos,
                });
            }
            '.' => {
                iter.next();
                if iter.peek().is_some_and(|&(_, next)| next == '.') {
                    iter.next();
                    out.push(Token {
                        kind: TokKind::DotDot,
                        text: "..".to_string(),
                        pos,
                    });
                } else {
                    let mut word = String::from('.');
                    while let Some(&(_, c)) = iter.peek() {
                        if is_word_char(c) {
                            word.push(c);
                            iter.next();
                        } else {
                            break;
                        }
                    }
                    out.push(Token {
                        kind: TokKind::Word,
                        text: word,
                        pos,
                    });
                }
            }
            _ => {
                let mut word = String::new();
                while let Some(&(_, c)) = iter.peek() {
                    if c == '.' {
                        // Stop before `..` range operator so `1..100` tokenizes as `1`, `..`, `100`.
                        let mut look = iter.clone();
                        look.next();
                        if look.peek().is_some_and(|&(_, next)| next == '.') {
                            break;
                        }
                        word.push(c);
                        iter.next();
                    } else if is_word_char(c) || (word.is_empty() && (c == '@' || c == '-')) {
                        word.push(c);
                        iter.next();
                    } else {
                        break;
                    }
                }
                if word.is_empty() {
                    return Err(SelectionError::new(
                        pos,
                        format!("Unexpected character '{ch}' in selection query."),
                    ));
                }
                out.push(Token {
                    kind: TokKind::Word,
                    text: word,
                    pos,
                });
            }
        }
    }
    Ok(out)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '+' | '@' | 'Å')
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_offset(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    fn next(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn is_word_ci(&self, kw: &str) -> bool {
        self.peek()
            .is_some_and(|t| t.kind == TokKind::Word && t.text.eq_ignore_ascii_case(kw))
    }

    fn parse_or(&mut self) -> Result<SelectionExpr, SelectionError> {
        let mut lhs = self.parse_and()?;
        loop {
            if self.peek().is_some_and(|t| t.kind == TokKind::Pipe) || self.is_word_ci("or") {
                self.next();
                let rhs = self.parse_and()?;
                lhs = SelectionExpr::Or(Box::new(lhs), Box::new(rhs));
            } else if self.peek().is_some_and(|t| t.kind == TokKind::Caret)
                || self.is_word_ci("xor")
            {
                self.next();
                let rhs = self.parse_and()?;
                lhs = SelectionExpr::Xor(Box::new(lhs), Box::new(rhs));
            } else if self.is_word_ci("except") {
                self.next();
                let rhs = self.parse_and()?;
                lhs = SelectionExpr::Except(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<SelectionExpr, SelectionError> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.peek().is_some_and(|t| t.kind == TokKind::Amp) || self.is_word_ci("and") {
                self.next();
                let rhs = self.parse_unary()?;
                lhs = SelectionExpr::And(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<SelectionExpr, SelectionError> {
        if self.peek().is_some_and(|t| t.kind == TokKind::Bang) || self.is_word_ci("not") {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(SelectionExpr::Not(Box::new(inner)));
        }
        if self.is_word_ci("within") {
            return self.parse_within_or_beyond(true);
        }
        if self.is_word_ci("beyond") {
            return self.parse_within_or_beyond(false);
        }
        if self.is_word_ci("bonded") {
            let kw = self.next();
            let err_pos = kw.map_or(0, |t| t.pos);
            let mut hops = 1usize;
            if let Some(tok) = self.peek()
                && tok.kind == TokKind::Word
                && let Ok(n) = tok.text.parse::<usize>()
            {
                hops = n.clamp(1, 32);
                self.next();
            }
            if !self.is_word_ci("to") {
                return Err(SelectionError::new(
                    err_pos,
                    "Expected 'to' after 'bonded' (for example: bonded to element:F).",
                ));
            }
            self.next();
            let target = self.parse_unary()?;
            return Ok(SelectionExpr::BondedTo {
                hops,
                inclusive: false,
                target: Box::new(target),
            });
        }
        if self.is_word_ci("molecule") || self.is_word_ci("connected") {
            let kw = self.next();
            let err_pos = kw.map_or(0, |t| t.pos);
            if self.is_word_ci("of") || self.is_word_ci("to") {
                self.next();
            } else {
                return Err(SelectionError::new(
                    err_pos,
                    "Expected 'of' or 'to' (for example: molecule of selected).",
                ));
            }
            let target = self.parse_unary()?;
            return Ok(SelectionExpr::MoleculeOf(Box::new(target)));
        }
        self.parse_primary()
    }

    fn parse_within_or_beyond(&mut self, is_within: bool) -> Result<SelectionExpr, SelectionError> {
        let kw = self.next();
        let kw_pos = kw.as_ref().map_or(0, |t| t.pos);
        let Some(val_tok) = self.next() else {
            return Err(SelectionError::new(
                kw_pos,
                "Expected a distance after 'within'/'beyond' (for example: within 4A of part:rotor).",
            ));
        };

        // Check `within <N> bonds of <expr>`
        if is_within
            && self.peek().is_some_and(|t| {
                t.kind == TokKind::Word
                    && (t.text.eq_ignore_ascii_case("bond") || t.text.eq_ignore_ascii_case("bonds"))
            })
        {
            let hops: usize = val_tok.text.parse().map_err(|_| {
                SelectionError::new(
                    val_tok.pos,
                    format!(
                        "Expected integer bond hop count before 'bonds', found '{}'.",
                        val_tok.text
                    ),
                )
            })?;
            self.next(); // consume `bond`/`bonds`
            if !self.is_word_ci("of") {
                return Err(SelectionError::new(
                    val_tok.pos,
                    "Expected 'of' after 'bonds' (for example: within 2 bonds of active).",
                ));
            }
            self.next();
            let target = self.parse_unary()?;
            return Ok(SelectionExpr::BondedTo {
                hops: hops.min(32),
                inclusive: true,
                target: Box::new(target),
            });
        }

        // Optional separated unit token (`within 4 A of ...` or `within 0.4 nm of ...`)
        let mut raw_dist = val_tok.text.clone();
        if let Some(unit_tok) = self.peek()
            && unit_tok.kind == TokKind::Word
            && is_length_unit_token(&unit_tok.text)
        {
            raw_dist.push_str(&unit_tok.text);
            self.next();
        }
        let radius_angstrom = parse_length_angstrom(&raw_dist, val_tok.pos)?;
        if radius_angstrom < 0.0 {
            return Err(SelectionError::new(
                val_tok.pos,
                "Distance radius cannot be negative.",
            ));
        }

        if !self.is_word_ci("of") {
            return Err(SelectionError::new(
                val_tok.pos,
                "Expected 'of' after distance (for example: within 4A of part:rotor).",
            ));
        }
        self.next();
        let target = self.parse_unary()?;
        if is_within {
            Ok(SelectionExpr::WithinDistance {
                radius_angstrom,
                target: Box::new(target),
            })
        } else {
            Ok(SelectionExpr::BeyondDistance {
                radius_angstrom,
                target: Box::new(target),
            })
        }
    }

    fn parse_primary(&mut self) -> Result<SelectionExpr, SelectionError> {
        let Some(tok) = self.peek().cloned() else {
            return Err(SelectionError::new(
                self.tokens.last().map_or(0, |t| t.pos),
                "Unexpected end of selection query.",
            ));
        };

        if tok.kind == TokKind::LParen {
            self.next();
            let inner = self.parse_or()?;
            if self.peek().is_some_and(|t| t.kind == TokKind::RParen) {
                self.next();
                return Ok(inner);
            }
            return Err(SelectionError::new(
                tok.pos,
                "Unclosed '(' in selection query.",
            ));
        }

        if tok.kind != TokKind::Word {
            return Err(SelectionError::new(
                tok.pos,
                format!("Expected a predicate or '(' near '{}'.", tok.text),
            ));
        }

        // Saved selection set `@name`
        if let Some(rest) = tok.text.strip_prefix('@') {
            self.next();
            if rest.is_empty() {
                return Err(SelectionError::new(
                    tok.pos,
                    "Expected a saved selection name after '@'.",
                ));
            }
            return Ok(SelectionExpr::NamedSet(rest.to_string()));
        }

        // Scalar comparison `<metric> <op> <value>` (e.g. `strain > 0.15`, `clearance < 0.34nm`)
        if let Some(metric) = parse_scalar_metric(&tok.text)
            && let Some(op_tok) = self.peek_offset(1)
            && let TokKind::Op(op) = op_tok.kind
        {
            self.next(); // metric
            self.next(); // op
            let Some(val_tok) = self.next() else {
                return Err(SelectionError::new(
                    tok.pos,
                    format!("Expected a numeric threshold after '{}'.", tok.text),
                ));
            };
            let mut raw = val_tok.text.clone();
            if let Some(unit_tok) = self.peek()
                && unit_tok.kind == TokKind::Word
                && is_unit_token_for_metric(metric, &unit_tok.text)
            {
                raw.push_str(&unit_tok.text);
                self.next();
            }
            let value = parse_metric_value(metric, &raw, val_tok.pos)?;
            return Ok(SelectionExpr::ScalarCmp { metric, op, value });
        }

        // Key-value predicate `<key>:<val>` or `<key>=<val>`
        let has_kv_sep = self
            .peek_offset(1)
            .is_some_and(|t| matches!(t.kind, TokKind::Colon | TokKind::Op(CompareOp::Eq)));
        if has_kv_sep {
            return self.parse_key_value();
        }

        // Bare keywords
        self.next();
        let lower = tok.text.to_ascii_lowercase();
        match lower.as_str() {
            "all" | "*" => Ok(SelectionExpr::All),
            "none" => Ok(SelectionExpr::None),
            "selected" | "selection" => Ok(SelectionExpr::CurrentSelected),
            "frozen" | "pinned" => Ok(SelectionExpr::Role(AtomRolePredicate::Frozen)),
            "mobile" | "unfrozen" => Ok(SelectionExpr::Role(AtomRolePredicate::Mobile)),
            "passivant" | "passivants" => Ok(SelectionExpr::Role(AtomRolePredicate::Passivant)),
            "surface" => Ok(SelectionExpr::Role(AtomRolePredicate::Surface)),
            "bulk" | "interior" => Ok(SelectionExpr::Role(AtomRolePredicate::Bulk)),
            "active" | "radical" | "radicals" => Ok(SelectionExpr::Role(AtomRolePredicate::Active)),
            "dimer" | "reconstructed" => Ok(SelectionExpr::Role(AtomRolePredicate::Dimer)),
            "concave" => Ok(SelectionExpr::Role(AtomRolePredicate::Concave)),
            "visible" => Ok(SelectionExpr::Role(AtomRolePredicate::Visible)),
            "hidden" => Ok(SelectionExpr::Role(AtomRolePredicate::Hidden)),
            "heavy" => Ok(SelectionExpr::Role(AtomRolePredicate::Heavy)),
            "dangling" => Ok(SelectionExpr::Role(AtomRolePredicate::Dangling)),
            _ => Err(SelectionError::new(
                tok.pos,
                format!(
                    "Unrecognized term '{}'. Try element:F, part:rotor, drc:error, strain > 0.15, or within 4A of part:rotor.",
                    tok.text
                ),
            )),
        }
    }

    fn parse_key_value(&mut self) -> Result<SelectionExpr, SelectionError> {
        let Some(key_tok) = self.next() else {
            return Err(SelectionError::new(0, "Missing predicate key."));
        };
        self.next(); // consume `:` or `=`
        let key = key_tok.text.to_ascii_lowercase();

        match key.as_str() {
            "element" | "el" | "e" | "elem" => {
                let items = self.parse_value_list(key_tok.pos)?;
                let mut elems = Vec::with_capacity(items.len());
                for (text, pos) in items {
                    let Some(el) = Element::from_symbol(&text).or_else(|| element_from_name(&text))
                    else {
                        return Err(SelectionError::new(
                            pos,
                            format!(
                                "Unknown element '{text}'. Supported elements: C, H, Si, Ge, N, O, F, S, P, Al, B, Cl."
                            ),
                        ));
                    };
                    if !elems.contains(&el) {
                        elems.push(el);
                    }
                }
                Ok(SelectionExpr::Elements(elems))
            }
            "part" | "p" | "subassembly" => {
                let Some(val) = self.next() else {
                    return Err(SelectionError::new(
                        key_tok.pos,
                        "Expected a part name or ID after 'part:'.",
                    ));
                };
                if val.kind == TokKind::Word
                    && let Ok(pid) = val.text.parse::<u16>()
                {
                    return Ok(SelectionExpr::PartId(pid));
                }
                Ok(SelectionExpr::PartName(val.text))
            }
            "hyb" | "hybridization" => {
                let items = self.parse_value_list(key_tok.pos)?;
                let mut hybs = Vec::with_capacity(items.len());
                for (text, pos) in items {
                    let hyb = match text.to_ascii_lowercase().as_str() {
                        "sp3" => Hybridization::Sp3,
                        "sp2" => Hybridization::Sp2,
                        "sp" => Hybridization::Sp,
                        "terminal" | "term" => Hybridization::Terminal,
                        _ => {
                            return Err(SelectionError::new(
                                pos,
                                format!(
                                    "Unknown hybridization '{text}'. Use sp3, sp2, sp, or terminal."
                                ),
                            ));
                        }
                    };
                    if !hybs.contains(&hyb) {
                        hybs.push(hyb);
                    }
                }
                Ok(SelectionExpr::Hybridizations(hybs))
            }
            "drc" => {
                let Some(val) = self.next() else {
                    return Err(SelectionError::new(
                        key_tok.pos,
                        "Expected a DRC category after 'drc:' (error, warning, any, clash, drag, dangling, strain).",
                    ));
                };
                let kind = match val.text.to_ascii_lowercase().as_str() {
                    "any" | "all" => DrcQueryKind::Any,
                    "error" | "errors" => DrcQueryKind::Error,
                    "warning" | "warnings" | "warn" => DrcQueryKind::Warning,
                    "advisory" | "info" => DrcQueryKind::Advisory,
                    "clash" | "clashes" => DrcQueryKind::Clash,
                    "drag" | "tight" => DrcQueryKind::Drag,
                    "dangling" | "valence" => DrcQueryKind::Dangling,
                    "strain" | "ring" => DrcQueryKind::Strain,
                    "coldweld" | "cold_weld" | "weld" => DrcQueryKind::ColdWeld,
                    "over" | "overcoordinated" | "over_coordinated" => {
                        DrcQueryKind::OverCoordinated
                    }
                    _ => {
                        return Err(SelectionError::new(
                            val.pos,
                            format!(
                                "Unknown DRC filter '{}'. Use error, warning, advisory, any, clash, drag, dangling, strain, or coldweld.",
                                val.text
                            ),
                        ));
                    }
                };
                Ok(SelectionExpr::Drc(kind))
            }
            "index" | "id" | "atom" => {
                let ranges = self.parse_index_ranges(key_tok.pos)?;
                Ok(SelectionExpr::IndexRanges(ranges))
            }
            "set" | "group" => {
                let Some(val) = self.next() else {
                    return Err(SelectionError::new(
                        key_tok.pos,
                        "Expected a saved selection name after 'set:'.",
                    ));
                };
                Ok(SelectionExpr::NamedSet(val.text))
            }
            _ => Err(SelectionError::new(
                key_tok.pos,
                format!(
                    "Unknown filter key '{}'. Supported keys: element, part, hyb, drc, index, set.",
                    key_tok.text
                ),
            )),
        }
    }

    fn parse_value_list(&mut self, err_pos: usize) -> Result<Vec<(String, usize)>, SelectionError> {
        let mut items = Vec::new();
        let Some(first) = self.next() else {
            return Err(SelectionError::new(err_pos, "Missing value after ':'."));
        };
        if !matches!(first.kind, TokKind::Word | TokKind::Quoted) {
            return Err(SelectionError::new(
                first.pos,
                format!("Expected a value, found '{}'.", first.text),
            ));
        }
        items.push((first.text, first.pos));
        while self.peek().is_some_and(|t| t.kind == TokKind::Comma) {
            self.next();
            let Some(next_tok) = self.next() else {
                return Err(SelectionError::new(
                    err_pos,
                    "Expected another value after ','.",
                ));
            };
            if !matches!(next_tok.kind, TokKind::Word | TokKind::Quoted) {
                return Err(SelectionError::new(
                    next_tok.pos,
                    format!("Expected a value after ',', found '{}'.", next_tok.text),
                ));
            }
            items.push((next_tok.text, next_tok.pos));
        }
        Ok(items)
    }

    fn parse_index_ranges(
        &mut self,
        err_pos: usize,
    ) -> Result<Vec<(usize, usize)>, SelectionError> {
        let mut ranges = Vec::new();
        loop {
            let Some(lo_tok) = self.next() else {
                return Err(SelectionError::new(
                    err_pos,
                    "Expected an atom number or range (for example: index:1..100).",
                ));
            };
            let lo = parse_positive_index(&lo_tok)?;
            let hi = if self.peek().is_some_and(|t| t.kind == TokKind::DotDot) {
                self.next();
                let Some(hi_tok) = self.next() else {
                    return Err(SelectionError::new(
                        lo_tok.pos,
                        "Expected upper bound after '..'.",
                    ));
                };
                parse_positive_index(&hi_tok)?
            } else {
                lo
            };
            ranges.push((lo.min(hi), lo.max(hi)));
            if self.peek().is_some_and(|t| t.kind == TokKind::Comma) {
                self.next();
            } else {
                break;
            }
        }
        Ok(ranges)
    }
}

fn parse_positive_index(tok: &Token) -> Result<usize, SelectionError> {
    let val: usize = tok.text.parse().map_err(|_| {
        SelectionError::new(
            tok.pos,
            format!("Expected a 1-based atom number, found '{}'.", tok.text),
        )
    })?;
    if val == 0 {
        return Err(SelectionError::new(
            tok.pos,
            "Atom indices are 1-based (start at 1).",
        ));
    }
    Ok(val)
}

fn element_from_name(name: &str) -> Option<Element> {
    let lower = name.to_ascii_lowercase();
    Element::ALL
        .into_iter()
        .find(|el| el.display_name().eq_ignore_ascii_case(&lower))
}

fn parse_scalar_metric(word: &str) -> Option<ScalarMetric> {
    match word.to_ascii_lowercase().as_str() {
        "x" => Some(ScalarMetric::X),
        "y" => Some(ScalarMetric::Y),
        "z" => Some(ScalarMetric::Z),
        "r" | "rho" | "radial" => Some(ScalarMetric::RadialXY),
        "radius" | "dist" => Some(ScalarMetric::DistanceOrigin),
        "bonds" | "degree" => Some(ScalarMetric::Bonds),
        "valence" => Some(ScalarMetric::Valence),
        "clearance" | "gap" => Some(ScalarMetric::Clearance),
        "strain" => Some(ScalarMetric::Strain),
        "force" => Some(ScalarMetric::Force),
        "charge" | "q" => Some(ScalarMetric::Charge),
        "abs_charge" | "abscharge" => Some(ScalarMetric::AbsCharge),
        "drift" => Some(ScalarMetric::Drift),
        _ => None,
    }
}

fn is_length_unit_token(s: &str) -> bool {
    s.eq_ignore_ascii_case("a")
        || s == "Å"
        || s.eq_ignore_ascii_case("angstrom")
        || s.eq_ignore_ascii_case("nm")
        || s.eq_ignore_ascii_case("pm")
}

fn is_unit_token_for_metric(metric: ScalarMetric, s: &str) -> bool {
    match metric {
        ScalarMetric::X
        | ScalarMetric::Y
        | ScalarMetric::Z
        | ScalarMetric::RadialXY
        | ScalarMetric::DistanceOrigin
        | ScalarMetric::Clearance
        | ScalarMetric::Drift => is_length_unit_token(s),
        ScalarMetric::Strain => s.eq_ignore_ascii_case("ev") || s.eq_ignore_ascii_case("mev"),
        ScalarMetric::Charge | ScalarMetric::AbsCharge => s.eq_ignore_ascii_case("e"),
        _ => false,
    }
}

fn parse_length_angstrom(raw: &str, pos: usize) -> Result<f64, SelectionError> {
    let trimmed = raw.trim();
    let (num_str, scale) = if let Some(s) = strip_suffix_ci(trimmed, "nm") {
        (s, 10.0)
    } else if let Some(s) = strip_suffix_ci(trimmed, "pm") {
        (s, 0.01)
    } else if let Some(s) = strip_suffix_ci(trimmed, "angstrom") {
        (s, 1.0)
    } else if let Some(s) = trimmed.strip_suffix('Å') {
        (s, 1.0)
    } else if let Some(s) = strip_suffix_ci(trimmed, "a") {
        (s, 1.0)
    } else {
        (trimmed, 1.0)
    };
    let val: f64 = num_str.parse().map_err(|_| {
        SelectionError::new(
            pos,
            format!("Invalid distance '{raw}'. Use a number with optional A, Å, or nm suffix."),
        )
    })?;
    if !val.is_finite() {
        return Err(SelectionError::new(
            pos,
            "Distance must be a finite number.",
        ));
    }
    Ok(val * scale)
}

fn parse_metric_value(metric: ScalarMetric, raw: &str, pos: usize) -> Result<f64, SelectionError> {
    match metric {
        ScalarMetric::X
        | ScalarMetric::Y
        | ScalarMetric::Z
        | ScalarMetric::RadialXY
        | ScalarMetric::DistanceOrigin
        | ScalarMetric::Clearance
        | ScalarMetric::Drift => parse_length_angstrom(raw, pos),
        ScalarMetric::Strain => {
            let trimmed = raw.trim();
            let (num_str, scale) = if let Some(s) = strip_suffix_ci(trimmed, "mev") {
                (s, 0.001)
            } else if let Some(s) = strip_suffix_ci(trimmed, "ev") {
                (s, 1.0)
            } else {
                (trimmed, 1.0)
            };
            let val: f64 = num_str.parse().map_err(|_| {
                SelectionError::new(
                    pos,
                    format!("Invalid energy '{raw}'. Use eV or meV (for example: 0.15 or 150meV)."),
                )
            })?;
            if !val.is_finite() {
                return Err(SelectionError::new(pos, "Energy value must be finite."));
            }
            Ok(val * scale)
        }
        ScalarMetric::Charge | ScalarMetric::AbsCharge => {
            let trimmed = raw.trim();
            let num_str = strip_suffix_ci(trimmed, "e").unwrap_or(trimmed);
            let val: f64 = num_str
                .parse()
                .map_err(|_| SelectionError::new(pos, format!("Invalid charge value '{raw}'.")))?;
            if !val.is_finite() {
                return Err(SelectionError::new(pos, "Charge value must be finite."));
            }
            Ok(val)
        }
        _ => {
            let val: f64 = raw.trim().parse().map_err(|_| {
                SelectionError::new(pos, format!("Invalid numeric threshold '{raw}'."))
            })?;
            if !val.is_finite() {
                return Err(SelectionError::new(pos, "Threshold must be finite."));
            }
            Ok(val)
        }
    }
}

fn strip_suffix_ci<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    if s.len() < suffix.len() {
        return None;
    }
    let split = s.len() - suffix.len();
    if !s.is_char_boundary(split) {
        return None;
    }
    let (head, tail) = s.split_at(split);
    if tail.eq_ignore_ascii_case(suffix) && !head.is_empty() {
        Some(head)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::PartMeta;
    use crate::drc::{DrcConfig, run_drc};
    use crate::edit::{AtomicEditOp, apply_atomic_edit};
    use crate::element::{Atom, BondOrder};

    fn sample_assembly() -> Assembly {
        let mut asm = Assembly::new("Test Bearing");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Outer Housing".to_string(),
            material_summary: "Diamond".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Inner Rotor".to_string(),
            material_summary: "Diamond".to_string(),
            visible: true,
            frozen: false,
        });

        // Housing: C0 at origin, bonded to F1 at (1.35, 0, 0) and H2 at (-1.1, 0, 0)
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = a0.flags.with(AtomFlags::FROZEN);
        let mut a1 = Atom::new([1.35, 0.0, 0.0], Element::F, Hybridization::Terminal, 0, 2);
        a1.flags = a1.flags.with(AtomFlags::PASSIVANT);
        let mut a2 = Atom::new([-1.1, 0.0, 0.0], Element::H, Hybridization::Terminal, 0, 3);
        a2.flags = a2.flags.with(AtomFlags::PASSIVANT);

        // Rotor: C3 at (4.5, 0, 0) bonded to F4 at (3.2, 0, 0) and O5 at (6.0, 0, 0)
        let mut a3 = Atom::new([4.5, 0.0, 0.0], Element::C, Hybridization::Sp3, 1, 4);
        a3.flags = a3.flags.with(AtomFlags::ACTIVE_SITE);
        let mut a4 = Atom::new([3.2, 0.0, 0.0], Element::F, Hybridization::Terminal, 1, 5);
        a4.flags = a4.flags.with(AtomFlags::PASSIVANT);
        let a5 = Atom::new([6.0, 0.0, 0.0], Element::O, Hybridization::Sp2, 1, 6);

        asm.atoms.extend([a0, a1, a2, a3, a4, a5]);
        asm.next_stable_id = 7;
        for (a, b, order) in [
            (0, 1, BondOrder::Single),
            (0, 2, BondOrder::Single),
            (3, 4, BondOrder::Single),
            (3, 5, BondOrder::Double),
        ] {
            let _ = apply_atomic_edit(&mut asm, &AtomicEditOp::AddBond { a, b, order });
        }
        asm
    }

    #[test]
    fn boolean_element_part_and_within_spatial_queries() {
        let asm = sample_assembly();
        let drc = run_drc(&asm, &DrcConfig::default());
        let ctx = SelectionContext::new(&asm, Some(&drc));

        // Element + part boolean intersection
        let f_housing = evaluate_selection_query("element:F and part:housing", &ctx).unwrap();
        assert_eq!(f_housing, vec![1]);

        // Spatial `within` in Ångströms and nanometers: F1 (x=1.35) is 1.85 Å from F4 (x=3.20)
        let near_rotor_f =
            evaluate_selection_query("element:F and within 0.25nm of part:rotor", &ctx).unwrap();
        assert_eq!(near_rotor_f, vec![1, 4]);

        // Housing atoms within 2.5 Å of rotor (only F1 at x=1.35 is within 2.5 Å of F4 at x=3.20)
        let iface = evaluate_selection_query("part:0 and within 2.5A of part:1", &ctx).unwrap();
        assert_eq!(iface, vec![1]);

        // `beyond` complement
        let far = evaluate_selection_query("beyond 2.5A of part:rotor", &ctx).unwrap();
        assert_eq!(far, vec![0, 2]);
    }

    #[test]
    fn topology_bonded_and_molecule_queries() {
        let asm = sample_assembly();
        let ctx = SelectionContext::new(&asm, None);

        // Strict 1-hop neighbors of C atoms -> F1, H2, F4, O5
        let bonded_to_c = evaluate_selection_query("bonded to element:C", &ctx).unwrap();
        assert_eq!(bonded_to_c, vec![1, 2, 4, 5]);

        // Inclusive 1-bond neighborhood of O5 -> C3 and O5
        let near_o = evaluate_selection_query("within 1 bond of element:O", &ctx).unwrap();
        assert_eq!(near_o, vec![3, 5]);

        // Connected component of O5 -> whole rotor {3, 4, 5}
        let mol = evaluate_selection_query("molecule of element:O", &ctx).unwrap();
        assert_eq!(mol, vec![3, 4, 5]);
    }

    #[test]
    fn scalar_metrics_drc_named_sets_and_set_algebra() {
        let asm = sample_assembly();
        let drc = run_drc(&asm, &DrcConfig::default());
        let strain = [0.02_f32, 0.22, 0.01, 0.18, 0.04, 0.09];
        let charges = [0.12_f32, -0.25, 0.08, 0.05, -0.21, -0.35];
        let saved = [NamedSelectionSet {
            name: "bore_rim".to_string(),
            query: Some("element:F".to_string()),
            atom_indices: vec![1, 4],
        }];
        let mut ctx = SelectionContext::new(&asm, Some(&drc));
        ctx.per_atom_strain_ev = &strain;
        ctx.per_atom_charge_e = &charges;
        ctx.current_selection = &[0, 1, 2];
        ctx.named_sets = &saved;

        // Energy unit conversion (150meV == 0.15 eV)
        assert_eq!(
            evaluate_selection_query("strain > 150meV", &ctx).unwrap(),
            vec![1, 3]
        );
        // Signed and absolute partial charge
        assert_eq!(
            evaluate_selection_query("charge < -0.22", &ctx).unwrap(),
            vec![1, 5]
        );
        assert_eq!(
            evaluate_selection_query("abs_charge >= 0.20 and not element:O", &ctx).unwrap(),
            vec![1, 4]
        );
        // Named set & current selection composition
        assert_eq!(
            evaluate_selection_query("@bore_rim and selected", &ctx).unwrap(),
            vec![1]
        );
        // 1-based index ranges
        assert_eq!(
            evaluate_selection_query("index:2..4,6", &ctx).unwrap(),
            vec![1, 2, 3, 5]
        );
        // Combine modes
        assert_eq!(
            combine_selections(SelectionCombineMode::Add, &[0, 1], &[1, 4], 6),
            vec![0, 1, 4]
        );
        assert_eq!(
            combine_selections(SelectionCombineMode::Subtract, &[0, 1, 4], &[1], 6),
            vec![0, 4]
        );
        assert_eq!(
            combine_selections(SelectionCombineMode::Intersect, &[0, 1, 4], &[1, 4, 5], 6),
            vec![1, 4]
        );
        assert_eq!(invert_selection(6, &[0, 2, 4]), vec![1, 3, 5]);
    }

    #[test]
    fn sanitize_and_error_diagnostics() {
        assert_eq!(sanitize_selection_name(" @Bore Rim #1 "), "bore_rim_1");
        assert!(SelectionExpr::parse("").is_err());
        assert!(SelectionExpr::parse("(element:C and part:0").is_err());
        assert!(SelectionExpr::parse("element:Unobtainium").is_err());
        assert!(SelectionExpr::parse("within 4A part:0").is_err());
        assert!(SelectionExpr::parse("index:0").is_err());
    }
}

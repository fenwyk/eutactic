//! M6 Declarative Assembly Recipe Schema, TOML/JSON Parser, Compiler, and Starter Templates.
//!
//! Enables authoring arbitrary multi-part crystal + chiral CNT + analytic CSG + heteroatomic
//! substitution + surface passivation + kinematic mate assemblies in clean, git-diffable
//! `.eutactic.toml` or `.eutactic.json` files without editing Rust source.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, Hybridization, ImportOptions, InlineBond, KinematicMate, MateCoupling,
    MaterializeError, MillerPlane, Motif, MotifSite, PartMeta, Passivant, PassivationOptions,
    PassivationRegion, RigidTransform, SpatialHash, StructureFormat, UnitCell, VolumeExpr,
    generate_cnt, import_structure_str, infer_part_bonds, materialize_crystal, passivate_part,
    run_drc,
};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::orthogonal_gears::{SpokedRingGearSpec, build_spoked_ring_gear_local};
use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::recipe_expr::{ExprError, ScalarExpr, Vec3Expr, eval_locals, eval_vec3};

/// Current declarative recipe schema version.
pub const RECIPE_SCHEMA_VERSION: u32 = 1;

/// Text serialization format for a declarative assembly recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecipeFormat {
    /// Human-friendly TOML (`.eutactic.toml` / `.toml`, supports `#` comments).
    Toml,
    /// Structured JSON (`.eutactic.json` / `.json`, ideal for programmatic/CI generation).
    Json,
}

impl RecipeFormat {
    /// Infers format from a file extension (`.json` -> JSON, otherwise TOML).
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("json") => Self::Json,
            _ => Self::Toml,
        }
    }
}

/// Plain-language errors returned while loading, validating, or building a declarative recipe.
#[derive(Debug, Error)]
pub enum RecipeError {
    /// Recipe file could not be read from disk.
    #[error("Could not read recipe file: {0}")]
    Io(#[from] std::io::Error),
    /// TOML parse failure.
    #[error("TOML recipe parse error: {0}")]
    TomlParse(#[from] toml::de::Error),
    /// TOML serialization failure.
    #[error("Could not serialize recipe to TOML: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
    /// JSON parse or serialization failure.
    #[error("JSON recipe error: {0}")]
    Json(#[from] serde_json::Error),
    /// Scalar expression evaluation error.
    #[error(transparent)]
    Expr(#[from] ExprError),
    /// Semantic validation failure (unknown part reference, bad schema version, invalid CNT).
    #[error("Invalid recipe: {0}")]
    Validation(String),
    /// Crystal materialization, passivation, or atom-budget error.
    #[error(transparent)]
    Materialize(#[from] MaterializeError),
}

/// Top-level declarative atomistic assembly recipe (`.eutactic.toml` / `.eutactic.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssemblyRecipe {
    /// Schema version (must equal [`RECIPE_SCHEMA_VERSION`] = `1`).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Plain-language assembly title shown in the workbench and CLI reports.
    pub name: String,
    /// Optional human-readable design description.
    #[serde(default)]
    pub description: String,
    /// Optional hard atom-count budget override (capped by the host circuit breaker).
    #[serde(default)]
    pub max_atoms: Option<usize>,
    /// Named parametric variables exposed live in the Inspector and via CLI `--set name=value`.
    #[serde(default)]
    pub params: BTreeMap<String, RecipeParam>,
    /// Derived read-only local expressions evaluated from `[params]` and other `[locals]`.
    #[serde(default)]
    pub locals: BTreeMap<String, ScalarExpr>,
    /// Ordered list of covalent subassembly parts (crystals or carbon nanotubes).
    pub parts: Vec<RecipePart>,
    /// Optional kinematic degree-of-freedom mates referencing parts by `id`.
    #[serde(default)]
    pub mates: Vec<RecipeMate>,
    /// Optional M11 multibody machine dynamics specification (`[machine]`, `[[machine.joints]]`, `[[machine.drives]]`).
    #[serde(default)]
    pub machine: Option<RecipeMachine>,
    /// Optional default hero 3D viewport camera framing (`[camera]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<RecipeCamera>,
    /// Optional base directory used to resolve relative `kind = "import"` structure paths.
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
}

/// Optional default hero 3D viewport camera framing declared under `[camera]` in a recipe.
///
/// When omitted, `eutactic-app` auto-fits the assembly bounds from the standard isometric angle.
/// When specified, `yaw_deg` / `pitch_deg` orient the fitted camera directly onto the author's
/// preferred viewing angle (e.g. `yaw_deg = -90.0` to face a front `-Y` cutaway window), and
/// optional `distance` / `target` override the auto-fitted framing.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RecipeCamera {
    /// Horizontal azimuth angle in degrees (`0°` = `+X`, `90°` = `+Y`, `-90°` = `-Y` front view).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f32>,
    /// Vertical elevation angle in degrees (`-87°..=87°`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_deg: Option<f32>,
    /// Optional camera distance from target in Ångströms (auto-fits bounds when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<f32>,
    /// Optional focal target `[x, y, z]` in Ångströms (auto-centers bounds when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 3]>,
}

const fn default_schema_version() -> u32 {
    RECIPE_SCHEMA_VERSION
}

/// Named scalar parameter exposed in a declarative recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeParam {
    /// Default/current numeric value.
    pub value: f64,
    /// Optional minimum clamp for Inspector UI controls.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional maximum clamp for Inspector UI controls.
    #[serde(default)]
    pub max: Option<f64>,
    /// Optional stepper increment for Inspector UI controls.
    #[serde(default)]
    pub step: Option<f64>,
    /// Optional display unit suffix (e.g. `"Å"`, `"°"`).
    #[serde(default)]
    pub unit: Option<String>,
    /// Optional plain-language UI label (falls back to formatted parameter key).
    #[serde(default)]
    pub label: Option<String>,
}

impl RecipeParam {
    /// Returns a human-friendly label for UI inspectors (converting `snake_case` if `label` is omitted).
    #[must_use]
    pub fn display_label(&self, key: &str) -> String {
        if let Some(ref lbl) = self.label
            && !lbl.trim().is_empty()
        {
            return lbl.clone();
        }
        let mut out = String::with_capacity(key.len());
        let mut cap_next = true;
        for ch in key.chars() {
            if ch == '_' || ch == '-' {
                out.push(' ');
            } else if cap_next {
                for up in ch.to_uppercase() {
                    out.push(up);
                }
                cap_next = false;
            } else {
                out.push(ch);
            }
        }
        if let Some(ref u) = self.unit
            && !u.trim().is_empty()
        {
            out.push_str(" (");
            out.push_str(u);
            out.push(')');
        }
        out
    }
}

/// Declarative subassembly part definition (crystal CSG or chiral CNT).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipePart {
    /// Unique slug identifier referenced by `[[mates]]` (e.g. `"housing"`, `"shaft"`).
    pub id: String,
    /// Plain-language display name shown in the Assembly tree and DRC table.
    pub name: String,
    /// Initial visibility in the 3D viewport (default `true`).
    #[serde(default = "default_true")]
    pub visible: bool,
    /// Whether this part is treated as a stationary/frozen housing (default `false`).
    #[serde(default)]
    pub frozen: bool,
    /// Crystal CSG or chiral nanotube geometry specification.
    #[serde(flatten)]
    pub geometry: RecipeGeometry,
    /// Optional surface chemistry & passivation rules (defaults to H passivation).
    #[serde(default)]
    pub passivation: Option<RecipePassivation>,
    /// Optional region-scoped heteroatomic element substitutions applied before passivation.
    #[serde(default)]
    pub substitutions: Vec<RecipeSubstitution>,
    /// Optional element filter when `frozen = true` (empty = freeze all atoms in the part;
    /// e.g. `freeze_elements = ["C"]` locks only carbon atoms while keeping surface H atoms mobile
    /// during full-atomistic MD).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub freeze_elements: Vec<Element>,
    /// Optional regions whose atoms are pinned with `AtomFlags::FROZEN` (optionally filtered by
    /// chemical `elements`).
    #[serde(default)]
    pub freeze_regions: Vec<RecipeFreezeRegion>,
    /// Optional regions whose exposed surface atoms are marked `AtomFlags::ACTIVE_SITE` (kept bare).
    #[serde(default)]
    pub active_site_regions: Vec<RecipeVolume>,
    /// Optional polar or linear pattern array stamping repeated rigid copies of this part.
    #[serde(default)]
    pub repeat: Option<RecipeRepeat>,
    /// Optional target part `id` to covalently weld/graft this part onto (for example,
    /// grafting a CNT axle directly into diamondoid endcaps under one monolithic `part_id`
    /// with zero air gap and inferred cross-interface covalent bonds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weld_to: Option<String>,
}

/// Polar or linear repetition pattern applied to a [`RecipePart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeRepeat {
    /// Stamps `count` copies around `(center, axis)` spaced by `step_deg` (default `360 / count`).
    Polar {
        /// Total number of patterned copies (`>= 1`).
        count: ScalarExpr,
        /// Rotation axis direction `[dx, dy, dz]`.
        axis: Vec3Expr,
        /// Optional rotation pivot `[x, y, z]` (`Å`, default `[0, 0, 0]`).
        #[serde(default)]
        center: Option<Vec3Expr>,
        /// Optional angular step between copies in degrees (default `360.0 / count`).
        #[serde(default)]
        step_deg: Option<ScalarExpr>,
        /// Emit each copy as its own `PartMeta` (`id_1..N`) instead of merging into one part.
        #[serde(default)]
        separate_parts: bool,
    },
    /// Stamps `count` copies translated by `k * step` (`k = 0..count`).
    Linear {
        /// Total number of patterned copies (`>= 1`).
        count: ScalarExpr,
        /// Per-copy translation stride `[dx, dy, dz]` (`Å`).
        step: Vec3Expr,
        /// Emit each copy as its own `PartMeta` (`id_1..N`) instead of merging into one part.
        #[serde(default)]
        separate_parts: bool,
    },
}

const fn default_true() -> bool {
    true
}

/// Geometry generator for a single [`RecipePart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeGeometry {
    /// Analytic half-space / SDF clipped crystal lattice.
    Crystal {
        /// Crystallographic motif and unit cell.
        motif: RecipeMotif,
        /// Optional Miller plane `[h, k, l]` aligned to `+Z` (applied before `rotation_deg`).
        #[serde(default)]
        align_miller_to_z: Option<[i32; 3]>,
        /// Optional intrinsic XYZ Euler rotation of the part (crystal lattice + local volume & regions) in degrees.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
        /// Optional world translation of the part (crystal lattice + local volume & regions) in Ångströms.
        #[serde(default)]
        translation: Option<Vec3Expr>,
        /// Optional crystal lattice phase offset in Ångströms (shifts only the lattice origin inside `volume`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lattice_offset: Option<Vec3Expr>,
        /// Analytic bounding volume clipping the crystal.
        volume: Box<RecipeVolume>,
        /// Prune undercoordinated boundary stubs with fewer than this many bonds (default `2`; `0` disables).
        #[serde(default)]
        prune_stubs_min_bonds: Option<usize>,
    },
    /// Exact chiral `(n, m)` carbon (or heteroatomic) nanotube, or concentric auto-selected armchair CNT.
    Cnt {
        /// Chiral index `n` (integer >= 2; optional when `around_radius` is provided).
        #[serde(default)]
        n: Option<ScalarExpr>,
        /// Chiral index `m` (integer >= 0; optional when `around_radius` is provided).
        #[serde(default)]
        m: Option<ScalarExpr>,
        /// Optional outer bore/housing radius (`Å`) to automatically select the largest armchair
        /// `(n, n)` CNT maintaining `target_clearance` (default `3.4 Å` vdW spacing).
        #[serde(default)]
        around_radius: Option<ScalarExpr>,
        /// Desired radial van der Waals clearance (`Å`, default `3.4 Å`) when using `around_radius`.
        #[serde(default)]
        target_clearance: Option<ScalarExpr>,
        /// Optional custom covalent wall bond length (`Å`, default `1.42 Å`).
        #[serde(default)]
        bond_length: Option<ScalarExpr>,
        /// Axial nanotube length in Ångströms.
        length: ScalarExpr,
        /// Optional wall element (defaults to Carbon `C`).
        #[serde(default)]
        element: Option<Element>,
        /// Optional world translation of the nanotube center in Ångströms.
        #[serde(default)]
        translation: Option<Vec3Expr>,
        /// Optional intrinsic XYZ Euler rotation in degrees.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
    },
    /// External atomic structure imported from `.xyz`, `.pdb`, `.mmp`, `.data`, `.cif`, `.gro`, `.sdf`, or `.mol2`.
    Import {
        /// Path to the structure file (resolved relative to the recipe file when non-absolute).
        path: String,
        /// Optional embedded structure file text (enables self-contained & browser `wasm32` recipes without disk access).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inline_content: Option<String>,
        /// Optional format override (`"xyz"`, `"pdb"`, `"mmp"`, `"lammps"`, `"cif"`, `"gro"`, `"sdf"`, `"mol2"`). Auto-detected when omitted.
        #[serde(default)]
        format: Option<String>,
        /// Center the imported structure's bounding box at the origin before rotation/translation.
        #[serde(default)]
        center_at_origin: bool,
        /// When `true`, preserve multiple imported chains/components as distinct subassembly parts.
        #[serde(default)]
        split_parts: bool,
        /// Optional intrinsic XYZ Euler rotation in degrees.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
        /// Optional world translation in Ångströms.
        #[serde(default)]
        translation: Option<Vec3Expr>,
    },
    /// Exact `C_N`-symmetric spoked diamondoid ring gear constructed via cylindrical sector
    /// mapping (inner bearing collar + narrow radial spokes + thin curved circular outer hoop +
    /// rounded tapered radial teeth) and relaxed to equilibrium with FIRE.
    SpokedRingGear {
        /// Number of quantized radial teeth (`4..=16`, default `8`).
        tooth_count: ScalarExpr,
        /// Axial face thickness in Ångströms (`6.0..=12.0`).
        face_width: ScalarExpr,
        /// Inner bearing-collar bore radius (`Å`).
        bore_radius: ScalarExpr,
        /// Outer radius of the inner bearing collar (`Å`).
        collar_outer_radius: ScalarExpr,
        /// Inner radius of the thin circular outer hoop (`Å`).
        hoop_inner_radius: ScalarExpr,
        /// Outer radius of the thin circular outer hoop (`Å`).
        hoop_outer_radius: ScalarExpr,
        /// Outer rounded tooth tip radius (`Å`).
        tip_radius: ScalarExpr,
        /// Optional slender tooth half-width at body (`Å`, default `2.0`).
        #[serde(default)]
        tooth_half_width: Option<ScalarExpr>,
        /// Optional narrow radial spoke half-width (`Å`, default `1.65`).
        #[serde(default)]
        spoke_half_width: Option<ScalarExpr>,
        /// Optional FIRE equilibrium relaxation steps (default `300`).
        #[serde(default)]
        relax_steps: Option<usize>,
        /// Optional intrinsic XYZ Euler rotation in degrees.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
        /// Optional world translation in Ångströms.
        #[serde(default)]
        translation: Option<Vec3Expr>,
    },
}

/// Declarative crystallographic motif selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RecipeMotif {
    /// Cubic diamond (`Fd-3m`, default `a = 3.567 Å`).
    CubicDiamond {
        /// Optional lattice constant override (`Å`).
        #[serde(default)]
        a: Option<ScalarExpr>,
    },
    /// Diamond-cubic silicon (`default a = 5.431 Å`).
    Silicon {
        /// Optional lattice constant override (`Å`).
        #[serde(default)]
        a: Option<ScalarExpr>,
    },
    /// Zinc-blende 3C silicon carbide (`default a = 4.3596 Å`).
    Sic3c {
        /// Optional lattice constant override (`Å`).
        #[serde(default)]
        a: Option<ScalarExpr>,
    },
    /// Hexagonal diamond / lonsdaleite (`P6_3/mmc`).
    Lonsdaleite,
    /// Custom triclinic/hexagonal/cubic unit cell with fractional motif sites.
    Custom {
        /// Display name of the crystal motif.
        name: String,
        /// Unit cell edge lengths `[a, b, c]` in Ångströms.
        abc: Vec3Expr,
        /// Optional inter-axial angles `[alpha, beta, gamma]` in degrees (default `[90, 90, 90]`).
        #[serde(default)]
        angles_deg: Option<Vec3Expr>,
        /// Fractional atomic sites inside the unit cell.
        sites: Vec<RecipeMotifSite>,
    },
}

/// One fractional atomic site inside [`RecipeMotif::Custom`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeMotifSite {
    /// Chemical element.
    pub element: Element,
    /// Fractional coordinates `[u, v, w]` inside `[0, 1)^3`.
    pub frac: Vec3Expr,
    /// Optional covalent hybridization (defaults to `Sp3`).
    #[serde(default)]
    pub hybridization: Option<Hybridization>,
}

/// Analytic half-space / SDF CSG volume expression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RecipeVolume {
    /// Axis-aligned bounding box `[min, max]`.
    Aabb {
        /// Minimum corner `[x, y, z]` (`Å`).
        min: Vec3Expr,
        /// Maximum corner `[x, y, z]` (`Å`).
        max: Vec3Expr,
    },
    /// Sphere centered at `center` with `radius` (`Å`).
    Sphere {
        /// Center `[x, y, z]` (`Å`).
        center: Vec3Expr,
        /// Radius (`Å`).
        radius: ScalarExpr,
    },
    /// Finite cylinder along `axis` with `radius` and `half_length` (`Å`).
    Cylinder {
        /// Center `[x, y, z]` (`Å`).
        center: Vec3Expr,
        /// Axis direction `[dx, dy, dz]`.
        axis: Vec3Expr,
        /// Cylinder radius (`Å`).
        radius: ScalarExpr,
        /// Half-length along `axis` (`Å`).
        half_length: ScalarExpr,
    },
    /// Annular hollow tube (outer cylinder minus inner bore).
    Tube {
        /// Center `[x, y, z]` (`Å`).
        center: Vec3Expr,
        /// Axis direction `[dx, dy, dz]`.
        axis: Vec3Expr,
        /// Inner bore radius (`Å`).
        inner_radius: ScalarExpr,
        /// Outer wall radius (`Å`).
        outer_radius: ScalarExpr,
        /// Half-length along `axis` (`Å`).
        half_length: ScalarExpr,
    },
    /// Finite tapered cone / frustum along `axis` with `base_radius`, `top_radius`, and `half_length` (`Å`).
    Cone {
        /// Center `[x, y, z]` (`Å`).
        center: Vec3Expr,
        /// Axis direction `[dx, dy, dz]` from base toward top.
        axis: Vec3Expr,
        /// Radius at `-half_length` (`Å`).
        base_radius: ScalarExpr,
        /// Radius at `+half_length` (`Å`).
        top_radius: ScalarExpr,
        /// Half-length along `axis` (`Å`).
        half_length: ScalarExpr,
    },
    /// Unbounded half-space `dot(p, normalize(normal)) <= offset`.
    HalfSpace {
        /// Outward normal `[nx, ny, nz]`.
        normal: Vec3Expr,
        /// Signed offset (`Å`).
        offset: ScalarExpr,
    },
    /// Crystallographic Miller half-space cut along `[h, k, l]` at `offset_d` interplanar `d`-spacings.
    MillerHalfSpace {
        /// Crystallographic Miller indices `[h, k, l]`.
        miller: [i32; 3],
        /// Signed plane offset in integer/fractional `d`-spacings from the crystal frame origin.
        offset_d: ScalarExpr,
    },
    /// Boolean union of two or more sub-volumes.
    Union {
        /// Child volumes to unite.
        items: Vec<RecipeVolume>,
    },
    /// Polynomial smooth fillet union blending two or more sub-volumes with radius `k` (`Å`).
    SmoothUnion {
        /// Fillet smoothing radius `k` (`Å`).
        k: ScalarExpr,
        /// Child volumes to smoothly blend.
        items: Vec<RecipeVolume>,
    },
    /// Boolean intersection of two or more sub-volumes.
    Intersect {
        /// Child volumes to intersect.
        items: Vec<RecipeVolume>,
    },
    /// Boolean difference `base \ cut`.
    Subtract {
        /// Base volume.
        base: Box<RecipeVolume>,
        /// Volume removed from `base`.
        cut: Box<RecipeVolume>,
    },
    /// Rigidly transformed child volume (translation + intrinsic XYZ Euler rotation).
    Transform {
        /// Inner volume expression.
        inner: Box<RecipeVolume>,
        /// Optional translation `[x, y, z]` (`Å`).
        #[serde(default)]
        translation: Option<Vec3Expr>,
        /// Optional intrinsic XYZ Euler rotation `[rx, ry, rz]` (`°`).
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
    },
}

/// Passivant species name used in recipe files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipePassivantKind {
    /// Terminate dangling bonds with Hydrogen (`H`).
    Hydrogen,
    /// Terminate dangling bonds with Fluorine (`F`).
    Fluorine,
    /// Terminate dangling bonds with Chlorine (`Cl`).
    Chlorine,
    /// Leave bare as intentional active radical sites.
    Bare,
}

impl From<RecipePassivantKind> for Passivant {
    fn from(value: RecipePassivantKind) -> Self {
        match value {
            RecipePassivantKind::Hydrogen => Self::Hydrogen,
            RecipePassivantKind::Fluorine => Self::Fluorine,
            RecipePassivantKind::Chlorine => Self::Chlorine,
            RecipePassivantKind::Bare => Self::BareActiveSite,
        }
    }
}

/// Concave-corner clash resolution policy in a declarative recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeConcavePolicy {
    /// Bridge colliding concave pockets with covalent Carbon (`C`).
    FillCarbon,
    /// Bridge colliding concave pockets with divalent Oxygen (`O`).
    FillOxygen,
    /// Bridge colliding concave pockets with Nitrogen (`N`).
    FillNitrogen,
    /// Skip inserting bridges and let Atomic DRC report clashes.
    FlagOnly,
}

impl From<RecipeConcavePolicy> for ConcavePolicy {
    fn from(value: RecipeConcavePolicy) -> Self {
        match value {
            RecipeConcavePolicy::FillCarbon => Self::FillWith(Element::C),
            RecipeConcavePolicy::FillOxygen => Self::FillWith(Element::O),
            RecipeConcavePolicy::FillNitrogen => Self::FillWith(Element::N),
            RecipeConcavePolicy::FlagOnly => Self::FlagOnly,
        }
    }
}

/// Region-scoped passivation override rule inside [`RecipePassivation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipePassivationRegion {
    /// Volume where this passivant applies.
    pub volume: RecipeVolume,
    /// Passivant species inside `volume`.
    pub passivant: RecipePassivantKind,
}

/// Surface chemistry and passivation configuration for a [`RecipePart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipePassivation {
    /// Default passivant species outside explicit `regions` (default `hydrogen`).
    #[serde(default = "default_passivant")]
    pub default: RecipePassivantKind,
    /// Enable diamond `(100) 2×1` dimer reconstruction before passivation.
    #[serde(default)]
    pub reconstruct_100_dimers: bool,
    /// Optional preferred dimer pairing axis (default `[1, 1, 0]`).
    #[serde(default)]
    pub dimer_axis: Option<Vec3Expr>,
    /// Concave-corner clash resolution policy.
    #[serde(default)]
    pub concave_policy: Option<RecipeConcavePolicy>,
    /// Ordered region-scoped passivation overrides (first matching region wins).
    #[serde(default)]
    pub regions: Vec<RecipePassivationRegion>,
}

const fn default_passivant() -> RecipePassivantKind {
    RecipePassivantKind::Hydrogen
}

/// Region-scoped atom freeze rule (`AtomFlags::FROZEN`), optionally filtered by element.
///
/// Backward-compatible with bare [`RecipeVolume`] tables (`op = "aabb"`, `op = "cylinder"`, etc.):
/// omit `elements` to freeze all atoms (including passivants bonded to frozen hosts) inside the
/// volume, or set e.g. `elements = ["C"]` to lock only the carbon skeleton while allowing surface
/// hydrogens to vibrate thermally during full-atomistic MD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeFreezeRegion {
    /// Volume selecting atoms to freeze.
    #[serde(flatten)]
    pub volume: RecipeVolume,
    /// Optional element filter (empty = freeze all elements + passivants on frozen hosts).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elements: Vec<Element>,
}

/// Region-scoped substitutional heteroatomic doping rule applied prior to passivation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeSubstitution {
    /// Volume selecting atoms to substitute (evaluated in world coordinates).
    pub volume: RecipeVolume,
    /// Optional source element filter (`None` matches any heavy lattice atom).
    #[serde(default)]
    pub from: Option<Element>,
    /// Replacement chemical element (e.g. `Si`, `Ge`, `O`, `S`, `N`).
    pub to: Element,
    /// Optional exact bond-count filter (e.g. `2` for divalent `C–O–C` / `C–S–C` bridges).
    #[serde(default)]
    pub only_bond_count: Option<usize>,
}

/// Declarative kinematic degree-of-freedom mate linking a movable part to the assembly frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeMate {
    /// Rigidly anchored part (0 DOF).
    Fixed {
        /// Optional unique mate slug referenced by `coupled_to`.
        #[serde(default)]
        id: Option<String>,
        /// Plain-language mate name.
        name: String,
        /// Target part `id` slug.
        part: String,
    },
    /// Rotational joint (1 rotational DOF in degrees).
    Revolute {
        /// Optional unique mate slug referenced by `coupled_to`.
        #[serde(default)]
        id: Option<String>,
        /// Plain-language mate name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Point on the rotation axis (`Å`).
        axis_origin: Vec3Expr,
        /// Rotation axis direction.
        axis_dir: Vec3Expr,
        /// Initial angle in degrees (default `0.0`).
        #[serde(default)]
        angle_deg: Option<ScalarExpr>,
        /// Minimum allowed angle in degrees.
        min_deg: ScalarExpr,
        /// Maximum allowed angle in degrees.
        max_deg: ScalarExpr,
        /// Optional driver mate `id` or `name` to couple this mate to in lockstep.
        #[serde(default)]
        coupled_to: Option<String>,
        /// Optional coupling transmission ratio (`follower = driver * ratio`, default `1.0`).
        #[serde(default)]
        ratio: Option<ScalarExpr>,
    },
    /// Linear sliding joint (1 translational DOF in Ångströms).
    Prismatic {
        /// Optional unique mate slug referenced by `coupled_to`.
        #[serde(default)]
        id: Option<String>,
        /// Plain-language mate name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Unit translation axis direction.
        axis_dir: Vec3Expr,
        /// Initial displacement in Ångströms (default `0.0`).
        #[serde(default)]
        offset_angstrom: Option<ScalarExpr>,
        /// Minimum displacement (`Å`).
        min_angstrom: ScalarExpr,
        /// Maximum displacement (`Å`).
        max_angstrom: ScalarExpr,
        /// Optional driver mate `id` or `name` to couple this mate to in lockstep.
        #[serde(default)]
        coupled_to: Option<String>,
        /// Optional coupling transmission ratio (`follower = driver * ratio`, default `1.0`).
        #[serde(default)]
        ratio: Option<ScalarExpr>,
    },
    /// Helical screw joint (1 coupled rotational+translational DOF).
    Helical {
        /// Optional unique mate slug referenced by `coupled_to`.
        #[serde(default)]
        id: Option<String>,
        /// Plain-language mate name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Point on the screw axis (`Å`).
        axis_origin: Vec3Expr,
        /// Screw axis direction.
        axis_dir: Vec3Expr,
        /// Axial advance per revolution (`Å`).
        pitch_angstrom: ScalarExpr,
        /// Initial turns (default `0.0`).
        #[serde(default)]
        turns: Option<ScalarExpr>,
        /// Minimum revolutions.
        min_turns: ScalarExpr,
        /// Maximum revolutions.
        max_turns: ScalarExpr,
        /// Optional driver mate `id` or `name` to couple this mate to in lockstep.
        #[serde(default)]
        coupled_to: Option<String>,
        /// Optional coupling transmission ratio (`follower = driver * ratio`, default `1.0`).
        #[serde(default)]
        ratio: Option<ScalarExpr>,
    },
}

/// Optional M11 declarative multibody machine dynamics section (`[machine]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeMachine {
    /// Langevin thermal bath temperature in Kelvin (default `300.0`; `0.0` = NVE).
    #[serde(default = "default_machine_temp_k")]
    pub temperature_k: f64,
    /// Integration timestep `Δt` in femtoseconds (default `20.0`).
    #[serde(default = "default_machine_dt_fs")]
    pub dt_fs: f64,
    /// Declarative joints and coupling constraints referencing part/joint string `id` slugs.
    #[serde(default)]
    pub joints: Vec<RecipeMachineJoint>,
    /// Declarative external mechanical drives targeting joints by string `id` or `name`.
    #[serde(default)]
    pub drives: Vec<RecipeMachineDrive>,
    /// Optional list of part `id` slugs to augment with Craig–Bampton FIRE-relaxed covalent modal
    /// elasticity (`ModalPartBasis`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modal_elastic_parts: Vec<String>,
    /// Optional explicit 6-DOF working-fluid / feedstock molecular zones (`[[machine.fluid_zones]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fluid_zones: Vec<RecipeFluidZone>,
}

/// Declarative explicit 6-DOF working-fluid / feedstock zone inside `[[machine.fluid_zones]]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeFluidZone {
    /// Plain-language chamber/zone name (e.g. `"Compression Chamber (Ne)"`).
    pub name: String,
    /// Molecular species (`"ne"`, `"ar"`, `"h2"`, `"ch4"`, `"h2o"`, `"c2h2"`, `"c2h4"`).
    pub species: String,
    /// Number of molecules to pack (`0` = derive from `target_pressure_mpa` via `PV=NkT`).
    #[serde(default)]
    pub molecule_count: usize,
    /// Optional target initial pressure (`MPa`) when `molecule_count == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pressure_mpa: Option<ScalarExpr>,
    /// Cavity shape (`"box"` or `"cylinder"`).
    pub shape: String,
    /// Box minimum corner (`Å`) for `shape = "box"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<Vec3Expr>,
    /// Box maximum corner (`Å`) for `shape = "box"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<Vec3Expr>,
    /// Cylinder center (`Å`) for `shape = "cylinder"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center: Option<Vec3Expr>,
    /// Cylinder axis direction for `shape = "cylinder"` (default `[0, 0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<Vec3Expr>,
    /// Cylinder radius (`Å`) for `shape = "cylinder"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<ScalarExpr>,
    /// Cylinder half-length (`Å`) for `shape = "cylinder"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_length: Option<ScalarExpr>,
    /// Initial gas temperature (`K`, default inherits `[machine].temperature_k` or `300.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<ScalarExpr>,
    /// Optional exhaust/flow sensing port plane origin (`Å`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_origin: Option<Vec3Expr>,
    /// Optional exhaust/flow sensing port plane outward normal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_normal: Option<Vec3Expr>,
    /// Optional transverse aperture radius (`Å`) for the port plane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_aperture_radius: Option<ScalarExpr>,
    /// Optional smooth containment walls along the declared volume boundary (default `false`).
    #[serde(default)]
    pub enforce_volume_walls: bool,
}

const fn default_machine_temp_k() -> f64 {
    300.0
}

const fn default_machine_dt_fs() -> f64 {
    20.0
}

/// Declarative joint or coupling constraint inside `[[machine.joints]]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeMachineJoint {
    /// Rotational nanobearing joint.
    RevoluteBearing {
        /// Unique slug identifier referenced by `GearMesh`, `HardStop`, `parent`, or `[[machine.drives]]`.
        id: String,
        /// Plain-language display name.
        name: String,
        /// Target part `id` slug from `[[parts]]`.
        part: String,
        /// Optional parent joint `id` slug.
        #[serde(default)]
        parent: Option<String>,
        /// Rotation axis origin (`Å`).
        axis_origin: Vec3Expr,
        /// Rotation axis direction.
        axis_dir: Vec3Expr,
        /// Peak-to-peak rotational PMF barrier (`meV`, default `12.0`).
        #[serde(default)]
        pmf_amplitude_mev: Option<ScalarExpr>,
        /// Harmonics per revolution (default `6`).
        #[serde(default)]
        pmf_harmonics: Option<u32>,
        /// Transverse radial bearing stiffness (`N/m`, default `250.0`).
        #[serde(default)]
        radial_stiffness_npm: Option<ScalarExpr>,
        /// Viscous rotational phonon drag (`N·m·s/rad`, default `1.5e-30`).
        #[serde(default)]
        drag_coeff_nms_rad: Option<ScalarExpr>,
    },
    /// Linear sliding sleeve joint.
    PrismaticSlide {
        /// Unique slug identifier.
        id: String,
        /// Plain-language display name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Optional parent joint `id` slug.
        #[serde(default)]
        parent: Option<String>,
        /// Unit sliding axis direction.
        axis_dir: Vec3Expr,
        /// Peak-to-peak linear PMF barrier (`meV`, default `14.0`).
        #[serde(default)]
        pmf_amplitude_mev: Option<ScalarExpr>,
        /// Spatial corrugation period (`Å`, default `2.46`).
        #[serde(default)]
        pmf_period_a: Option<ScalarExpr>,
        /// Transverse lateral stiffness (`N/m`, default `280.0`).
        #[serde(default)]
        lateral_stiffness_npm: Option<ScalarExpr>,
        /// Viscous linear phonon drag (`N·s/m`, default `1.5e-13`).
        #[serde(default)]
        drag_coeff_ns_m: Option<ScalarExpr>,
    },
    /// Helical screw joint.
    HelicalScrew {
        /// Unique slug identifier.
        id: String,
        /// Plain-language display name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Optional parent joint `id` slug.
        #[serde(default)]
        parent: Option<String>,
        /// Screw axis origin (`Å`).
        axis_origin: Vec3Expr,
        /// Screw axis direction.
        axis_dir: Vec3Expr,
        /// Axial advance per revolution (`Å`).
        pitch_a_per_rev: ScalarExpr,
        /// Peak-to-peak PMF barrier (`meV`).
        #[serde(default)]
        pmf_amplitude_mev: Option<ScalarExpr>,
        /// Harmonics per revolution.
        #[serde(default)]
        pmf_harmonics: Option<u32>,
        /// Viscous drag (`N·m·s/rad`).
        #[serde(default)]
        drag_coeff_nms_rad: Option<ScalarExpr>,
    },
    /// Elastic gear-tooth coupling between rotational joints (simple or planetary epicyclic).
    GearMesh {
        /// Plain-language mesh name.
        name: String,
        /// Driving joint `id` slug (`None` = fixed stationary outer ring gear).
        #[serde(default)]
        driving: Option<String>,
        /// Driven joint `id` slug.
        driven: String,
        /// Optional planetary carrier joint `id` slug.
        #[serde(default)]
        carrier: Option<String>,
        /// Ideal kinematic gear ratio (`Z_driving / Z_driven`).
        ratio: ScalarExpr,
        /// Torsional tooth mesh stiffness (`N·m/rad`, default `3.0e-17`).
        #[serde(default)]
        tooth_stiffness_nm_rad: Option<ScalarExpr>,
        /// Backlash deadband in radians (default `0.0`).
        #[serde(default)]
        backlash_rad: Option<ScalarExpr>,
        /// Relative mesh damping (`N·m·s/rad`, default `4.0e-31`).
        #[serde(default)]
        mesh_damping_nms_rad: Option<ScalarExpr>,
    },
    /// Compliant flexure joint (`U = 0.5 k2 q² + 0.25 k4 q⁴`).
    CompliantFlexure {
        /// Unique slug identifier.
        id: String,
        /// Plain-language flexure name.
        name: String,
        /// Target part `id` slug.
        part: String,
        /// Optional parent joint `id` slug.
        #[serde(default)]
        parent: Option<String>,
        /// Flexure axis origin (`Å`).
        axis_origin: Vec3Expr,
        /// Flexure axis direction.
        axis_dir: Vec3Expr,
        /// `true` for angular flexure (`rad`), `false` for linear flexure (`m`).
        #[serde(default)]
        is_rotational: bool,
        /// Harmonic stiffness (`N·m/rad` or `N/m`). Omit (`None`) to auto-calibrate from real
        /// atomic coordinates via constrained FIRE probe (`Calibrated (Δ-NN)`).
        #[serde(default)]
        stiffness_si: Option<ScalarExpr>,
        /// Quartic stiffening coefficient (`N·m/rad³` or `N/m³`, default `0.0`).
        #[serde(default)]
        cubic_stiffness_si: Option<ScalarExpr>,
        /// Viscous drag (`N·m·s/rad` or `N·s/m`, default `1.0e-13`).
        #[serde(default)]
        drag_coeff_si: Option<ScalarExpr>,
    },
    /// Conservative steric hard-stop constraint on a primary joint.
    HardStop {
        /// Plain-language stop name.
        name: String,
        /// Target primary joint `id` slug.
        target: String,
        /// Lower bound (`rad` or `m`).
        min_q: ScalarExpr,
        /// Upper bound (`rad` or `m`).
        max_q: ScalarExpr,
        /// Quadratic wall stiffness (`N·m/rad` or `N/m`).
        wall_stiffness_si: ScalarExpr,
    },
    /// Unconstrained 6-DOF free rigid body (quaternion BAOAB, restrained purely by atomic contacts).
    FreeRigidBody {
        /// Unique slug identifier referenced by `[[machine.drives]]`.
        id: String,
        /// Plain-language body name.
        name: String,
        /// Target part `id` slug from `[[parts]]`.
        part: String,
        /// Nominal reference origin (`Å`) for radial runout & axial play telemetry.
        #[serde(default)]
        reference_origin: Option<Vec3Expr>,
        /// Nominal reference spin/drive axis (default `[0, 0, 1]`).
        #[serde(default)]
        reference_axis: Option<Vec3Expr>,
        /// Translational Langevin phonon drag (`N·s/m`, default `1.0e-12`).
        #[serde(default)]
        drag_linear_ns_m: Option<ScalarExpr>,
        /// Rotational Langevin phonon drag (`N·m·s/rad`, default `1.5e-30`).
        #[serde(default)]
        drag_rotational_nms_rad: Option<ScalarExpr>,
        /// Initial COM offset from rest pose (`Å`).
        #[serde(default)]
        pos_init_a: Option<Vec3Expr>,
        /// Initial linear velocity (`m/s`).
        #[serde(default)]
        vel_init_m_s: Option<Vec3Expr>,
        /// Initial world angular velocity (`rad/s`).
        #[serde(default)]
        omega_init_rad_s: Option<Vec3Expr>,
        /// When `true`, drives apply pure axial linear force (`N`) instead of torque (`N·m`).
        #[serde(default)]
        drive_is_linear: bool,
    },
}

/// Declarative external drive inside `[[machine.drives]]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeMachineDrive {
    /// Constant applied torque (`N·m`) or force (`N`).
    ConstantTorque {
        /// Plain-language drive name.
        name: String,
        /// Target joint `id` slug.
        target: String,
        /// Torque (`N·m`) or force (`N`).
        effort_si: ScalarExpr,
    },
    /// Proportional velocity servo.
    VelocityServo {
        /// Plain-language drive name.
        name: String,
        /// Target joint `id` slug.
        target: String,
        /// Target velocity (`rad/s` or `m/s`).
        target_vel_si: ScalarExpr,
        /// Proportional gain (`N·m·s/rad` or `N·s/m`).
        kp_si: ScalarExpr,
        /// Effort clamp (`N·m` or `N`).
        max_effort_si: ScalarExpr,
    },
    /// Harmonic sinusoidal drive.
    HarmonicOscillator {
        /// Plain-language drive name.
        name: String,
        /// Target joint `id` slug.
        target: String,
        /// Effort amplitude (`N·m` or `N`).
        amplitude_si: ScalarExpr,
        /// Frequency (`Hz`).
        frequency_hz: ScalarExpr,
    },
}

impl AssemblyRecipe {
    /// Parses a declarative recipe from TOML or JSON text (auto-detecting JSON when trimmed
    /// input begins with `{` unless `format_hint` is supplied).
    pub fn parse_str(text: &str, format_hint: Option<RecipeFormat>) -> Result<Self, RecipeError> {
        let fmt = format_hint.unwrap_or_else(|| {
            if text.trim_start().starts_with('{') {
                RecipeFormat::Json
            } else {
                RecipeFormat::Toml
            }
        });
        let recipe: Self = match fmt {
            RecipeFormat::Toml => toml::from_str(text)?,
            RecipeFormat::Json => serde_json::from_str(text)?,
        };
        recipe.validate_structure()?;
        Ok(recipe)
    }

    /// Loads and parses a declarative recipe file from disk.
    pub fn from_file(path: &Path) -> Result<Self, RecipeError> {
        let text = std::fs::read_to_string(path)?;
        let mut recipe = Self::parse_str(&text, Some(RecipeFormat::from_path(path)))?;
        recipe.base_dir = path.parent().map(Path::to_path_buf);
        Ok(recipe)
    }

    /// Serializes this recipe to formatted TOML text.
    pub fn to_toml_string(&self) -> Result<String, RecipeError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Serializes this recipe to pretty-printed JSON text.
    pub fn to_json_string(&self) -> Result<String, RecipeError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Returns the resolved flat parameter lookup map (`name -> value`), including evaluated `[locals]`.
    pub fn resolved_env(&self) -> Result<BTreeMap<String, f64>, RecipeError> {
        let base = self.param_values();
        Ok(eval_locals(&base, &self.locals)?)
    }

    /// Returns the raw declared `[params]` values (`name -> value`).
    #[must_use]
    pub fn param_values(&self) -> BTreeMap<String, f64> {
        self.params
            .iter()
            .map(|(k, v)| (k.clone(), v.value))
            .collect()
    }

    /// Applies `(name, value)` parameter overrides (e.g. from CLI `--set key=val` or UI inputs).
    pub fn apply_param_overrides(
        &mut self,
        overrides: &[(String, f64)],
    ) -> Result<(), RecipeError> {
        for (key, val) in overrides {
            let Some(slot) = self.params.get_mut(key) else {
                let known: Vec<&str> = self.params.keys().map(String::as_str).collect();
                return Err(RecipeError::Validation(format!(
                    "Unknown parameter '{key}'. Declared parameters: [{}].",
                    known.join(", ")
                )));
            };
            if !val.is_finite() {
                return Err(RecipeError::Validation(format!(
                    "Parameter '{key}' must be finite."
                )));
            }
            let clamped = match (slot.min, slot.max) {
                (Some(lo), Some(hi)) => val.clamp(lo.min(hi), lo.max(hi)),
                (Some(lo), None) => val.max(lo),
                (None, Some(hi)) => val.min(hi),
                (None, None) => *val,
            };
            slot.value = clamped;
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), RecipeError> {
        if self.schema_version != RECIPE_SCHEMA_VERSION {
            return Err(RecipeError::Validation(format!(
                "Unsupported schema_version {} (expected {RECIPE_SCHEMA_VERSION}).",
                self.schema_version
            )));
        }
        if self.name.trim().is_empty() {
            return Err(RecipeError::Validation(
                "Recipe 'name' must not be empty.".to_string(),
            ));
        }
        if self.parts.is_empty() {
            return Err(RecipeError::Validation(
                "Recipe must declare at least one entry in [[parts]].".to_string(),
            ));
        }
        let mut seen = HashMap::new();
        for (idx, part) in self.parts.iter().enumerate() {
            if part.id.trim().is_empty() {
                return Err(RecipeError::Validation(format!(
                    "Part #{idx} is missing a non-empty 'id'."
                )));
            }
            if seen.insert(part.id.as_str(), idx).is_some() {
                return Err(RecipeError::Validation(format!(
                    "Duplicate part id '{}'. Each part id must be unique.",
                    part.id
                )));
            }
        }
        for part in &self.parts {
            if let Some(ref target_id) = part.weld_to {
                if target_id == &part.id {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}' cannot weld_to itself.",
                        part.id
                    )));
                }
                let Some(&target_idx) = seen.get(target_id.as_str()) else {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}' has weld_to referencing unknown part id '{target_id}'.",
                        part.id
                    )));
                };
                if self.parts[target_idx].weld_to.is_some() {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}' cannot weld_to '{target_id}' because '{target_id}' is itself welded to another part.",
                        part.id
                    )));
                }
            }
        }
        for mate in &self.mates {
            let pid = match mate {
                RecipeMate::Fixed { part, .. }
                | RecipeMate::Revolute { part, .. }
                | RecipeMate::Prismatic { part, .. }
                | RecipeMate::Helical { part, .. } => part.as_str(),
            };
            if !seen.contains_key(pid) {
                return Err(RecipeError::Validation(format!(
                    "Mate references unknown part id '{pid}'."
                )));
            }
        }
        Ok(())
    }
}

/// Covalently grafts `child_atoms` (for example a CNT journal shaft) onto `host_atoms`
/// (for example diamondoid thrust endcaps) under a single shared `part_id`.
///
/// 1. Removes host atoms closer than `1.38 Å` to any child atom (hard steric overlap) and
///    prunes under-coordinated host stubs.
/// 2. Merges `child_atoms` into `host_atoms` and infers all intra-part + cross-interface
///    covalent bonds (`1.38–1.85 Å`, e.g. `C(sp²)–C(sp³)` heterojunction bonds).
/// 3. Removes only *unbonded* (non-1-2, non-1-3) surface host atoms sitting in the
///    `[1.86, 2.75) Å` H–H collision dead zone of `child_atoms`—preserving the covalently
///    bonded interface atoms AND their 4-coordinated 1-3 diamond bilayer neighbors—then
///    re-infers clean covalent bonds for passivation.
pub(crate) fn weld_atoms_covalently(
    host_atoms: &mut Vec<Atom>,
    mut child_atoms: Vec<Atom>,
    part_id: u16,
) {
    let mut child_grid = SpatialHash::new(3.0);
    for (idx, a) in child_atoms.iter().enumerate() {
        child_grid.insert(idx, a.position());
    }
    // Step 1: Drop only true atomic collisions (< 1.15 Å) so covalent bond distances (1.15..1.85 Å,
    // which relax to ~1.52 Å under FIRE) and 1-3 bilayer neighbors survive intact into bond inference.
    host_atoms.retain(|ha| {
        let p = ha.position();
        let mut overlap = false;
        child_grid.for_each_in_radius(p, 1.15, |j| {
            if let Some(ca) = child_atoms.get(j)
                && p.distance(ca.position()) < 1.15
            {
                overlap = true;
            }
        });
        !overlap
    });
    prune_undercoordinated_stubs(host_atoms, part_id, 2);

    // Step 2: Merge and infer real cross-interface covalent bonds.
    let host_len = host_atoms.len();
    for a in &mut child_atoms {
        a.part_id = part_id;
        a.bonds.clear();
    }
    host_atoms.extend(child_atoms);
    infer_part_bonds(host_atoms, part_id);

    // Step 3: Iteratively prune any host atom that has a non-1-2, non-1-3 steric conflict
    // with any child atom:
    //   - `< 2.15 Å` against any non-1-2/non-1-3 child atom (prevents C-C intra-part clash)
    //   - `< 2.85 Å` whenever either atom still has open valence (prevents C-H / H-H clash
    //     once `passivate_part` caps the remaining dangling bonds).
    // Directly bonded (1-2) interface atoms and their 1-3 diamond bilayer neighbors are kept
    // intact so real C(sp²)-C(sp³) covalent heterojunction bonds survive cleanly.
    let is_12_or_13 = |atoms: &[Atom], u: usize, v: usize| -> bool {
        if atoms[u].bonds.iter().any(|b| b.target() == v) {
            return true;
        }
        atoms[u].bonds.iter().any(|b| {
            let mid = b.target();
            atoms
                .get(mid)
                .is_some_and(|am| am.bonds.iter().any(|b2| b2.target() == v))
        })
    };

    let mut cur_host_len = host_len;
    for _ in 0..8 {
        let mut drop_host = vec![false; cur_host_len];
        let mut any_dropped = false;
        for i in 0..cur_host_len {
            let ai = &host_atoms[i];
            let pi = ai.position();
            let host_bonded_to_child = ai.bonds.iter().any(|b| b.target() >= cur_host_len);
            let host_needs_h = ai.bond_count() < ai.target_valence();
            for c in cur_host_len..host_atoms.len() {
                let ac = &host_atoms[c];
                let d = pi.distance(ac.position());
                if d >= 3.10 {
                    continue;
                }
                if is_12_or_13(host_atoms, i, c) {
                    continue;
                }
                let child_needs_h = ac.bond_count() < ac.target_valence();
                let min_allowed = if host_bonded_to_child && !host_needs_h {
                    // Already covalently anchored to the CNT (0 H atoms on this carbon): only
                    // drop if there is a true non-1-3 steric collision (< 1.85 Å) so FIRE can
                    // relax `dz ~ 1.23 Å` heterojunction seams cleanly to 1.52 Å.
                    1.85
                } else if host_needs_h {
                    3.05
                } else if child_needs_h {
                    2.80
                } else {
                    2.15
                };
                if d < min_allowed {
                    drop_host[i] = true;
                    any_dropped = true;
                    break;
                }
            }
        }
        if !any_dropped {
            break;
        }
        let mut new_host: Vec<Atom> = Vec::with_capacity(cur_host_len);
        for (i, a) in host_atoms.drain(..cur_host_len).enumerate() {
            if !drop_host[i] {
                new_host.push(a);
            }
        }
        let kept_child: Vec<Atom> = std::mem::take(host_atoms);
        prune_undercoordinated_stubs(&mut new_host, part_id, 2);
        cur_host_len = new_host.len();
        *host_atoms = new_host;
        for mut a in kept_child {
            a.bonds.clear();
            host_atoms.push(a);
        }
        infer_part_bonds(host_atoms, part_id);
    }
}

/// Compiles and materializes a validated [`AssemblyRecipe`] into a full [`BuildOutput`]
/// (atoms, covalent bonds, passivation, kinematic mates, and Atomic DRC).
pub fn build_recipe(
    recipe: &AssemblyRecipe,
    host_budget: &BuildBudget,
) -> Result<BuildOutput, RecipeError> {
    recipe.validate_structure()?;
    let params = recipe.resolved_env()?;

    let effective_max = match recipe.max_atoms {
        Some(m) => m.min(host_budget.max_atoms),
        None => host_budget.max_atoms,
    };
    let budget = BuildBudget {
        max_atoms: effective_max,
        cancel: host_budget.cancel.clone(),
    };

    let mut asm = Assembly::new(recipe.name.clone());
    let mut part_id_lookup: HashMap<String, u16> = HashMap::new();
    let mut combined_stats = eutactic_core::PassivationStats::default();
    let mut next_pid_u16: u16 = 0;

    // Collect parts that covalently weld onto a host part so both are combined before passivation.
    let mut welded_children: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, p) in recipe.parts.iter().enumerate() {
        if let Some(ref target) = p.weld_to {
            welded_children
                .entry(target.as_str())
                .or_default()
                .push(idx);
        }
    }

    for part in &recipe.parts {
        if part.weld_to.is_some() {
            continue;
        }
        budget.check_cancelled()?;
        let pid = next_pid_u16;
        next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
            RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
        })?;
        part_id_lookup.insert(part.id.clone(), pid);

        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut extra_imported_parts: Vec<PartMeta> = Vec::new();
        let mut active_crystal_frame: Option<CrystalFrame> = None;
        let mut part_local_xform: Option<(DVec3, DQuat)> = None;

        let (mut part_atoms, mut material_summary, is_cnt, skip_default_passivation) = match &part
            .geometry
        {
            RecipeGeometry::Crystal {
                motif,
                align_miller_to_z,
                rotation_deg,
                translation,
                lattice_offset,
                volume,
                prune_stubs_min_bonds,
            } => {
                let (core_motif, mat_label) = build_motif(motif, &params)?;
                let mut miller_rot = DQuat::IDENTITY;
                if let Some([h, k, l]) = *align_miller_to_z
                    && let Some((normal, _)) = core_motif
                        .cell
                        .miller_plane_normal_and_d_spacing(MillerPlane { h, k, l })
                {
                    miller_rot = DQuat::from_rotation_arc(normal, DVec3::Z);
                }
                let part_rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let part_trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                let lat_off = match lattice_offset {
                    Some(lo) => eval_vec3(lo, &params)?,
                    None => DVec3::ZERO,
                };
                let rot = part_rot * miller_rot;
                let frame = CrystalFrame {
                    motif: core_motif,
                    transform: RigidTransform {
                        translation: part_trans + lat_off,
                        rotation: rot,
                    },
                };
                let raw_vol = build_volume(volume, &params, Some(&frame))?;
                // Preserve backward compatibility with legacy GUI recipes that duplicate the exact
                // part transform onto an outer `RecipeVolume::Transform`; otherwise apply
                // `translation` / `rotation_deg` uniformly to the clipping volume and local
                // chemistry/freeze regions — matching `kind = "cnt"` and `kind = "import"`.
                let volume_already_has_matching_xform = matches!(
                    volume.as_ref(),
                    RecipeVolume::Transform {
                        translation: vt,
                        rotation_deg: vr,
                        ..
                    } if vt == translation && vr == rotation_deg
                );
                let has_part_xform = part_trans != DVec3::ZERO || part_rot != DQuat::IDENTITY;
                let vol_expr = if has_part_xform && !volume_already_has_matching_xform {
                    part_local_xform = Some((part_trans, part_rot));
                    VolumeExpr::Transform {
                        inner: Box::new(raw_vol),
                        translation: part_trans,
                        rotation: part_rot,
                    }
                } else {
                    raw_vol
                };
                active_crystal_frame = Some(frame.clone());
                let mut atoms =
                    materialize_crystal(&frame, &vol_expr, pid, asm.next_stable_id, &budget)?;
                asm.next_stable_id = asm
                    .next_stable_id
                    .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                let min_bonds = prune_stubs_min_bonds.unwrap_or(2);
                if min_bonds > 0 {
                    prune_undercoordinated_stubs(&mut atoms, pid, min_bonds);
                }
                infer_part_bonds(&mut atoms, pid);
                (atoms, mat_label, false, false)
            }
            RecipeGeometry::Cnt {
                n,
                m,
                around_radius,
                target_clearance,
                bond_length,
                length,
                element,
                translation,
                rotation_deg,
            } => {
                let bond_a = match bond_length {
                    Some(bl) => bl.eval(&params)?,
                    None => 1.42,
                };
                if !(0.8..=3.0).contains(&bond_a) {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': CNT bond_length {bond_a} Å is outside [0.8, 3.0] Å.",
                        part.id
                    )));
                }
                let (n_u32, m_u32) = if let Some(outer_r_expr) = around_radius {
                    let outer_r = outer_r_expr.eval(&params)?;
                    let clear_a = match target_clearance {
                        Some(tc) => tc.eval(&params)?,
                        None => 3.4,
                    };
                    let target_r = (outer_r - clear_a).max(1.5);
                    // Armchair (n, n) radius R = 3 * bond_a * n / (2 * pi)
                    let est = (target_r * std::f64::consts::TAU / (3.0 * bond_a)).floor();
                    let best_n = est.clamp(3.0, 200.0) as u32;
                    (best_n, best_n)
                } else {
                    let nv = n
                        .as_ref()
                        .ok_or_else(|| {
                            RecipeError::Validation(format!(
                                "Part '{}': CNT requires either (n, m) or around_radius.",
                                part.id
                            ))
                        })?
                        .eval(&params)?
                        .round();
                    let mv = m
                        .as_ref()
                        .ok_or_else(|| {
                            RecipeError::Validation(format!(
                                "Part '{}': CNT requires either (n, m) or around_radius.",
                                part.id
                            ))
                        })?
                        .eval(&params)?
                        .round();
                    if nv < 2.0 || mv < 0.0 || nv > 200.0 || mv > 200.0 {
                        return Err(RecipeError::Validation(format!(
                            "Part '{}': invalid CNT chiral indices ({nv}, {mv}).",
                            part.id
                        )));
                    }
                    (nv as u32, mv as u32)
                };
                let len_a = length.eval(&params)?;
                if len_a <= 1.0 {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': CNT length must exceed 1.0 Å (got {len_a}).",
                        part.id
                    )));
                }
                let mut spec = CntSpec::carbon(n_u32, m_u32, len_a);
                spec.bond_length_angstrom = bond_a;
                if let Some(el) = *element {
                    spec.element = el;
                }
                let mut atoms = generate_cnt(&spec, pid, asm.next_stable_id, &budget)?;
                asm.next_stable_id = asm
                    .next_stable_id
                    .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));

                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                    for a in &mut atoms {
                        let p = rot * a.position() + trans;
                        a.pos = [p.x, p.y, p.z];
                    }
                }
                infer_part_bonds(&mut atoms, pid);
                (
                    atoms,
                    format!(
                        "Chiral ({n_u32},{m_u32}) {} nanotube",
                        spec.element.display_name()
                    ),
                    true,
                    false,
                )
            }
            RecipeGeometry::Import {
                path,
                inline_content,
                format,
                center_at_origin,
                split_parts,
                rotation_deg,
                translation,
            } => {
                let (text, filename_hint, display_source): (String, Option<String>, String) =
                    if let Some(embedded) = inline_content {
                        let fname = PathBuf::from(path)
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .or_else(|| (!path.is_empty()).then(|| path.clone()));
                        (embedded.clone(), fname, path.clone())
                    } else {
                        #[cfg(target_arch = "wasm32")]
                        {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': external path '{}' requires embedded inline_content in browser builds (import the structure file from the browser picker instead).",
                                part.id, path
                            )));
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let raw_path = PathBuf::from(path);
                            let resolved = if raw_path.is_absolute() {
                                raw_path
                            } else if let Some(ref base) = recipe.base_dir {
                                base.join(raw_path)
                            } else {
                                raw_path
                            };
                            let loaded = std::fs::read_to_string(&resolved).map_err(|e| {
                                RecipeError::Validation(format!(
                                    "Part '{}': could not read import file '{}': {e}",
                                    part.id,
                                    resolved.display()
                                ))
                            })?;
                            let fname = resolved
                                .file_name()
                                .map(|f| f.to_string_lossy().to_string());
                            let disp = resolved.display().to_string();
                            (loaded, fname, disp)
                        }
                    };
                let format_override = match format.as_deref() {
                    None => None,
                    Some(s) => match StructureFormat::from_hint(s) {
                        Some(f) => Some(f),
                        None => {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': unknown import format '{s}' (expected xyz, pdb, mmp, lammps, cif, gro, sdf, or mol2).",
                                part.id
                            )));
                        }
                    },
                };
                let opts = ImportOptions {
                    format: format_override,
                    split_disconnected_parts: *split_parts,
                    center_at_origin: *center_at_origin,
                    ..ImportOptions::default()
                };
                let (imported, summary) =
                    import_structure_str(&part.name, filename_hint.as_deref(), &text, &opts)
                        .map_err(|e| {
                            RecipeError::Validation(format!(
                                "Part '{}': failed to import '{}': {e}",
                                part.id, display_source
                            ))
                        })?;
                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                let mut atoms = imported.atoms;
                if *split_parts && imported.parts.len() > 1 {
                    let mut remap: HashMap<u16, u16> = HashMap::new();
                    for (k, imp_part) in imported.parts.iter().enumerate() {
                        let assigned = if k == 0 {
                            pid
                        } else {
                            let np = next_pid_u16;
                            next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
                                RecipeError::Validation(
                                    "Recipe exceeded maximum 65,535 parts.".to_string(),
                                )
                            })?;
                            extra_imported_parts.push(PartMeta {
                                id: np,
                                name: format!("{} · {}", part.name, imp_part.name),
                                material_summary: imp_part.material_summary.clone(),
                                visible: part.visible,
                                frozen: part.frozen,
                            });
                            np
                        };
                        remap.insert(imp_part.id, assigned);
                    }
                    for a in &mut atoms {
                        a.part_id = remap.get(&a.part_id).copied().unwrap_or(pid);
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            let p = rot * a.position() + trans;
                            a.pos = [p.x, p.y, p.z];
                        }
                    }
                } else {
                    for a in &mut atoms {
                        a.part_id = pid;
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            let p = rot * a.position() + trans;
                            a.pos = [p.x, p.y, p.z];
                        }
                    }
                }
                (
                    atoms,
                    format!("Imported {}", summary.format.display_name()),
                    false,
                    part.passivation.is_none(),
                )
            }
            RecipeGeometry::SpokedRingGear {
                tooth_count,
                face_width,
                bore_radius,
                collar_outer_radius,
                hoop_inner_radius,
                hoop_outer_radius,
                tip_radius,
                tooth_half_width,
                spoke_half_width,
                relax_steps,
                rotation_deg,
                translation,
            } => {
                let z = tooth_count.eval(&params)?.round().clamp(4.0, 16.0) as u32;
                let fw = face_width.eval(&params)?;
                let br = bore_radius.eval(&params)?;
                let co = collar_outer_radius.eval(&params)?;
                let hi = hoop_inner_radius.eval(&params)?;
                let ho = hoop_outer_radius.eval(&params)?;
                let tr = tip_radius.eval(&params)?;
                let thw = match tooth_half_width {
                    Some(e) => e.eval(&params)?,
                    None => 2.00,
                };
                let shw = match spoke_half_width {
                    Some(e) => e.eval(&params)?,
                    None => 1.65,
                };
                let pass =
                    part.passivation
                        .as_ref()
                        .map_or(Passivant::Hydrogen, |p| match p.default {
                            RecipePassivantKind::Hydrogen => Passivant::Hydrogen,
                            RecipePassivantKind::Fluorine => Passivant::Fluorine,
                            RecipePassivantKind::Chlorine => Passivant::Chlorine,
                            RecipePassivantKind::Bare => Passivant::BareActiveSite,
                        });
                let spec = SpokedRingGearSpec {
                    tooth_count: z,
                    face_width_a: fw,
                    bore_radius_a: br,
                    collar_outer_radius_a: co,
                    hoop_inner_radius_a: hi,
                    hoop_outer_radius_a: ho,
                    tip_radius_a: tr,
                    tooth_half_width_a: thw,
                    spoke_half_width_a: shw,
                    passivant: pass,
                    relax_steps: relax_steps.unwrap_or(300),
                };
                let (mut atoms, st) =
                    build_spoked_ring_gear_local(spec, pid, &mut asm.next_stable_id, &budget)?;
                combined_stats.passivants_added += st.passivants_added;
                combined_stats.concave_bridges_inserted += st.concave_bridges_inserted;
                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                    part_local_xform = Some((trans, rot));
                    for a in &mut atoms {
                        let p = rot * a.position() + trans;
                        a.pos = [p.x, p.y, p.z];
                    }
                }
                (
                    atoms,
                    format!("C{z} spoked cubic diamond ({})", pass.display_name()),
                    false,
                    true, // Already symmetrically passivated & FIRE-relaxed.
                )
            }
        };

        // Covalently graft any child parts declaring `weld_to = "<part.id>"` into this part
        // before chemistry/passivation so cross-interface C-C bonds form with zero air gap.
        if let Some(child_indices) = welded_children.get(part.id.as_str()) {
            for &cidx in child_indices {
                let child = &recipe.parts[cidx];
                part_id_lookup.insert(child.id.clone(), pid);
                let (child_atoms, child_summary) = match &child.geometry {
                    RecipeGeometry::Cnt {
                        n,
                        m,
                        around_radius,
                        target_clearance,
                        bond_length,
                        length,
                        element,
                        translation,
                        rotation_deg,
                    } => {
                        let bond_a = match bond_length {
                            Some(bl) => bl.eval(&params)?,
                            None => 1.42,
                        };
                        if !(0.8..=3.0).contains(&bond_a) {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': CNT bond_length {bond_a} Å is outside [0.8, 3.0] Å.",
                                child.id
                            )));
                        }
                        let (n_u32, m_u32) = if let Some(outer_r_expr) = around_radius {
                            let outer_r = outer_r_expr.eval(&params)?;
                            let clear_a = match target_clearance {
                                Some(tc) => tc.eval(&params)?,
                                None => 3.4,
                            };
                            let target_r = (outer_r - clear_a).max(1.5);
                            let est = (target_r * std::f64::consts::TAU / (3.0 * bond_a)).floor();
                            let best_n = est.clamp(3.0, 200.0) as u32;
                            (best_n, best_n)
                        } else {
                            let nv = n
                                .as_ref()
                                .ok_or_else(|| {
                                    RecipeError::Validation(format!(
                                        "Part '{}': CNT requires either (n, m) or around_radius.",
                                        child.id
                                    ))
                                })?
                                .eval(&params)?
                                .round();
                            let mv = m
                                .as_ref()
                                .ok_or_else(|| {
                                    RecipeError::Validation(format!(
                                        "Part '{}': CNT requires either (n, m) or around_radius.",
                                        child.id
                                    ))
                                })?
                                .eval(&params)?
                                .round();
                            if nv < 2.0 || mv < 0.0 || nv > 200.0 || mv > 200.0 {
                                return Err(RecipeError::Validation(format!(
                                    "Part '{}': invalid CNT chiral indices ({nv}, {mv}).",
                                    child.id
                                )));
                            }
                            (nv as u32, mv as u32)
                        };
                        let len_a = length.eval(&params)?;
                        if len_a <= 1.0 {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': CNT length must exceed 1.0 Å (got {len_a}).",
                                child.id
                            )));
                        }
                        let mut spec = CntSpec::carbon(n_u32, m_u32, len_a);
                        spec.bond_length_angstrom = bond_a;
                        if let Some(el) = *element {
                            spec.element = el;
                        }
                        let mut atoms = generate_cnt(&spec, pid, asm.next_stable_id, &budget)?;
                        asm.next_stable_id = asm
                            .next_stable_id
                            .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                        let rot = match rotation_deg {
                            Some(r_expr) => {
                                let r_deg = eval_vec3(r_expr, &params)?;
                                DQuat::from_euler(
                                    EulerRot::XYZ,
                                    r_deg.x.to_radians(),
                                    r_deg.y.to_radians(),
                                    r_deg.z.to_radians(),
                                )
                            }
                            None => DQuat::IDENTITY,
                        };
                        let trans = match translation {
                            Some(t) => eval_vec3(t, &params)?,
                            None => DVec3::ZERO,
                        };
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            for a in &mut atoms {
                                let p = rot * a.position() + trans;
                                a.pos = [p.x, p.y, p.z];
                            }
                        }
                        (atoms, format!("({n_u32},{m_u32}) CNT"))
                    }
                    RecipeGeometry::Crystal {
                        motif,
                        align_miller_to_z,
                        rotation_deg,
                        translation,
                        lattice_offset,
                        volume,
                        prune_stubs_min_bonds,
                    } => {
                        let (core_motif, mat_label) = build_motif(motif, &params)?;
                        let mut miller_rot = DQuat::IDENTITY;
                        if let Some([h, k, l]) = *align_miller_to_z
                            && let Some((normal, _)) = core_motif
                                .cell
                                .miller_plane_normal_and_d_spacing(MillerPlane { h, k, l })
                        {
                            miller_rot = DQuat::from_rotation_arc(normal, DVec3::Z);
                        }
                        let part_rot = match rotation_deg {
                            Some(r_expr) => {
                                let r_deg = eval_vec3(r_expr, &params)?;
                                DQuat::from_euler(
                                    EulerRot::XYZ,
                                    r_deg.x.to_radians(),
                                    r_deg.y.to_radians(),
                                    r_deg.z.to_radians(),
                                )
                            }
                            None => DQuat::IDENTITY,
                        };
                        let part_trans = match translation {
                            Some(t) => eval_vec3(t, &params)?,
                            None => DVec3::ZERO,
                        };
                        let lat_off = match lattice_offset {
                            Some(lo) => eval_vec3(lo, &params)?,
                            None => DVec3::ZERO,
                        };
                        let rot = part_rot * miller_rot;
                        let frame = CrystalFrame {
                            motif: core_motif,
                            transform: RigidTransform {
                                translation: part_trans + lat_off,
                                rotation: rot,
                            },
                        };
                        let raw_vol = build_volume(volume, &params, Some(&frame))?;
                        let has_xform = part_trans != DVec3::ZERO || part_rot != DQuat::IDENTITY;
                        let vol_expr = if has_xform {
                            VolumeExpr::Transform {
                                inner: Box::new(raw_vol),
                                translation: part_trans,
                                rotation: part_rot,
                            }
                        } else {
                            raw_vol
                        };
                        let mut atoms = materialize_crystal(
                            &frame,
                            &vol_expr,
                            pid,
                            asm.next_stable_id,
                            &budget,
                        )?;
                        asm.next_stable_id = asm
                            .next_stable_id
                            .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                        let min_bonds = prune_stubs_min_bonds.unwrap_or(2);
                        if min_bonds > 0 {
                            prune_undercoordinated_stubs(&mut atoms, pid, min_bonds);
                        }
                        (atoms, mat_label)
                    }
                    RecipeGeometry::Import { .. } | RecipeGeometry::SpokedRingGear { .. } => {
                        return Err(RecipeError::Validation(format!(
                            "Part '{}': weld_to currently supports 'cnt' and 'crystal' parts.",
                            child.id
                        )));
                    }
                };
                weld_atoms_covalently(&mut part_atoms, child_atoms, pid);
                material_summary = format!("{material_summary} + {child_summary}");
            }
        }

        let wrap_local_vol = |vol: VolumeExpr| -> VolumeExpr {
            if let Some((t, r)) = part_local_xform {
                VolumeExpr::Transform {
                    inner: Box::new(vol),
                    translation: t,
                    rotation: r,
                }
            } else {
                vol
            }
        };

        // Apply substitutional heteroatomic chemistry before passivation so valence adjusts cleanly.
        for sub in &part.substitutions {
            let vol = wrap_local_vol(build_volume(
                &sub.volume,
                &params,
                active_crystal_frame.as_ref(),
            )?);
            for atom in &mut part_atoms {
                if !vol.contains(atom.position()) {
                    continue;
                }
                if let Some(req_from) = sub.from
                    && atom.element != req_from
                {
                    continue;
                }
                if let Some(req_b) = sub.only_bond_count
                    && atom.bond_count() != req_b
                {
                    continue;
                }
                atom.element = sub.to;
            }
        }

        // Apply active-site radical regions prior to passivation so those sites stay bare.
        for active_vol_spec in &part.active_site_regions {
            let vol = wrap_local_vol(build_volume(
                active_vol_spec,
                &params,
                active_crystal_frame.as_ref(),
            )?);
            for atom in &mut part_atoms {
                if vol.contains(atom.position()) && atom.bond_count() < atom.target_valence() {
                    atom.flags = atom.flags.with(AtomFlags::ACTIVE_SITE);
                }
            }
        }

        // Apply unconditional freeze regions (or whole-part `frozen = true` without `freeze_elements`)
        // before passivation so legacy behavior and passivant propagation stay bit-for-bit identical.
        if !part.freeze_regions.is_empty() {
            for f_spec in &part.freeze_regions {
                if !f_spec.elements.is_empty() {
                    continue;
                }
                let vol = wrap_local_vol(build_volume(
                    &f_spec.volume,
                    &params,
                    active_crystal_frame.as_ref(),
                )?);
                for atom in &mut part_atoms {
                    if vol.contains(atom.position()) {
                        atom.flags = atom.flags.with(AtomFlags::FROZEN);
                    }
                }
            }
        } else if part.frozen && part.freeze_elements.is_empty() {
            for atom in &mut part_atoms {
                atom.flags = atom.flags.with(AtomFlags::FROZEN);
            }
        }

        // Passivate surface dangling bonds according to recipe options (skipped by default for imported files).
        let pass_opts = build_passivation_options(
            part.passivation.as_ref(),
            is_cnt,
            &params,
            active_crystal_frame.as_ref(),
            part_local_xform,
        )?;
        if !skip_default_passivation {
            let st = passivate_part(
                &mut part_atoms,
                pid,
                &pass_opts,
                &mut asm.next_stable_id,
                &budget,
            )?;
            combined_stats.dimers_formed += st.dimers_formed;
            combined_stats.concave_clashes_detected += st.concave_clashes_detected;
            combined_stats.concave_bridges_inserted += st.concave_bridges_inserted;
            combined_stats.passivants_added += st.passivants_added;
        }

        // Equilibrium-relax covalent weld junctions (`weld_to`) with FIRE so cross-interface
        // C(sp²)-C(sp³) bonds settle cleanly without unrelaxed bond-length/angle strain.
        if welded_children.contains_key(part.id.as_str()) && !part_atoms.is_empty() {
            let mut tmp_asm = Assembly::new("Welded Part Relax");
            tmp_asm.atoms = part_atoms;
            for a in &mut tmp_asm.atoms {
                a.flags = a.flags.without(AtomFlags::FROZEN);
            }
            tmp_asm.parts.push(PartMeta {
                id: pid,
                name: part.name.clone(),
                material_summary: material_summary.clone(),
                visible: true,
                frozen: false,
            });
            let topo = eutactic_phys::ForceFieldTopology::from_assembly(&tmp_asm, &[]);
            let init_pos: Vec<DVec3> = tmp_asm.atoms.iter().map(Atom::position).collect();
            let relaxed = eutactic_phys::relax_fire_cpu(
                &topo,
                &init_pos,
                &eutactic_phys::FireConfig {
                    max_steps: 80,
                    force_tol_ev_a: 0.08,
                    ..eutactic_phys::FireConfig::default()
                },
            );
            for (a, p) in tmp_asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
                a.pos = p.to_array();
                if part.frozen && part.freeze_regions.is_empty() && part.freeze_elements.is_empty()
                {
                    a.flags = a.flags.with(AtomFlags::FROZEN);
                }
            }
            part_atoms = tmp_asm.atoms;
        }

        // Propagate FROZEN flag to passivants bonded exclusively to unconditionally frozen hosts.
        let mut frozen_flags = vec![false; part_atoms.len()];
        for (i, a) in part_atoms.iter().enumerate() {
            frozen_flags[i] = a.flags.contains(AtomFlags::FROZEN);
        }
        for a in &mut part_atoms {
            if a.flags.contains(AtomFlags::PASSIVANT)
                && !a.bonds.is_empty()
                && a.bonds
                    .iter()
                    .all(|b| frozen_flags.get(b.target()).copied().unwrap_or(false))
            {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }

        // Apply element-selective freeze rules AFTER passivant propagation so e.g.
        // `freeze_elements = ["C"]` or `[[parts.freeze_regions]] elements = ["C"]` locks only the
        // listed elements while leaving unmentioned surface passivants thermally mobile in MD.
        if !part.freeze_regions.is_empty() {
            for f_spec in &part.freeze_regions {
                if f_spec.elements.is_empty() {
                    continue;
                }
                let vol = wrap_local_vol(build_volume(
                    &f_spec.volume,
                    &params,
                    active_crystal_frame.as_ref(),
                )?);
                for atom in &mut part_atoms {
                    if vol.contains(atom.position()) && f_spec.elements.contains(&atom.element) {
                        atom.flags = atom.flags.with(AtomFlags::FROZEN);
                    }
                }
            }
        } else if part.frozen && !part.freeze_elements.is_empty() {
            for atom in &mut part_atoms {
                if part.freeze_elements.contains(&atom.element) {
                    atom.flags = atom.flags.with(AtomFlags::FROZEN);
                }
            }
        }

        let summary_str = if skip_default_passivation {
            material_summary
        } else {
            format!(
                "{material_summary} ({})",
                pass_opts.default_passivant.display_name()
            )
        };

        // Optional polar or linear pattern repetition (`repeat`).
        if let Some(ref rep) = part.repeat {
            let (transforms, separate_parts) = eval_repeat_transforms(rep, &params)?;
            let template_atoms = part_atoms;
            for (copy_idx, tf) in transforms.into_iter().enumerate() {
                let copy_pid = if copy_idx == 0 || !separate_parts {
                    pid
                } else {
                    let np = next_pid_u16;
                    next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
                        RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
                    })?;
                    part_id_lookup.insert(format!("{}_{}", part.id, copy_idx + 1), np);
                    asm.parts.push(PartMeta {
                        id: np,
                        name: format!("{} #{}", part.name, copy_idx + 1),
                        material_summary: summary_str.clone(),
                        visible: part.visible,
                        frozen: part.frozen,
                    });
                    np
                };
                if copy_idx == 0 {
                    asm.parts.push(PartMeta {
                        id: pid,
                        name: if separate_parts {
                            format!("{} #1", part.name)
                        } else {
                            part.name.clone()
                        },
                        material_summary: summary_str.clone(),
                        visible: part.visible,
                        frozen: part.frozen,
                    });
                }
                let mut cloned = template_atoms.clone();
                for a in &mut cloned {
                    let p = tf.transform_point(a.position());
                    a.pos = [p.x, p.y, p.z];
                    a.part_id = copy_pid;
                    if copy_idx > 0 {
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                    }
                }
                budget.check_count(asm.atoms.len() + cloned.len())?;
                append_atoms_with_offset(&mut asm.atoms, cloned);
            }
        } else {
            budget.check_count(asm.atoms.len() + part_atoms.len())?;
            append_atoms_with_offset(&mut asm.atoms, part_atoms);
            asm.parts.push(PartMeta {
                id: pid,
                name: part.name.clone(),
                material_summary: summary_str,
                visible: part.visible,
                frozen: part.frozen,
            });
            asm.parts.extend(extra_imported_parts);
        }
    }

    // Build kinematic mates and resolve optional lockstep mate couplings (`coupled_to`, `ratio`).
    let mut mate_slug_to_idx: HashMap<String, usize> = HashMap::new();
    let mut pending_couplings: Vec<(usize, String, f64)> = Vec::new();
    for (mate_idx, mate_spec) in recipe.mates.iter().enumerate() {
        let (mate, slug_opt, coupled_opt, ratio_expr) = match mate_spec {
            RecipeMate::Fixed { id, name, part } => (
                KinematicMate::Fixed {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                },
                id.as_ref(),
                None,
                None,
            ),
            RecipeMate::Revolute {
                id,
                name,
                part,
                axis_origin,
                axis_dir,
                angle_deg,
                min_deg,
                max_deg,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Revolute {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_origin: eval_vec3(axis_origin, &params)?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    angle_deg: match angle_deg {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_deg: min_deg.eval(&params)?,
                    max_deg: max_deg.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
            RecipeMate::Prismatic {
                id,
                name,
                part,
                axis_dir,
                offset_angstrom,
                min_angstrom,
                max_angstrom,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Prismatic {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    offset_angstrom: match offset_angstrom {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_angstrom: min_angstrom.eval(&params)?,
                    max_angstrom: max_angstrom.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
            RecipeMate::Helical {
                id,
                name,
                part,
                axis_origin,
                axis_dir,
                pitch_angstrom,
                turns,
                min_turns,
                max_turns,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Helical {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_origin: eval_vec3(axis_origin, &params)?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    pitch_angstrom: pitch_angstrom.eval(&params)?,
                    turns: match turns {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_turns: min_turns.eval(&params)?,
                    max_turns: max_turns.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
        };
        mate_slug_to_idx.insert(mate.name().to_string(), mate_idx);
        if let Some(slug) = slug_opt {
            mate_slug_to_idx.insert(slug.clone(), mate_idx);
        }
        if let Some(driver_ref) = coupled_opt {
            let ratio_val = match ratio_expr {
                Some(r) => r.eval(&params)?,
                None => 1.0,
            };
            pending_couplings.push((mate_idx, driver_ref.clone(), ratio_val));
        }
        asm.mates.push(mate);
    }
    for (follower_idx, driver_ref, ratio) in pending_couplings {
        let Some(&driver_idx) = mate_slug_to_idx.get(&driver_ref) else {
            return Err(RecipeError::Validation(format!(
                "Mate coupling references unknown driver mate '{driver_ref}'."
            )));
        };
        if driver_idx == follower_idx {
            return Err(RecipeError::Validation(format!(
                "Mate '{driver_ref}' cannot couple to itself."
            )));
        }
        asm.mate_couplings.push(MateCoupling {
            driver_mate_idx: driver_idx,
            follower_mate_idx: follower_idx,
            ratio,
        });
    }

    let drc = if asm.atoms.len() <= 200_000 {
        run_drc(&asm, &DrcConfig::default())
    } else {
        eutactic_core::DrcReport {
            findings: Vec::new(),
            error_count: 0,
            warning_count: 0,
            advisory_count: 0,
            min_inter_part_clearance_angstrom: None,
            per_atom_clearance_angstrom: vec![f32::INFINITY; asm.atoms.len()],
        }
    };

    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: combined_stats,
    })
}

/// Compiles an [`AssemblyRecipe`]'s optional `[machine]` section into a validated
/// [`eutactic_phys::MachineSpec`] ready for [`eutactic_phys::MultibodySimulation`].
pub fn compile_recipe_machine(
    recipe: &AssemblyRecipe,
) -> Result<Option<eutactic_phys::MachineSpec>, RecipeError> {
    let Some(ref m) = recipe.machine else {
        return Ok(None);
    };
    let params = recipe.resolved_env()?;
    let mut part_lookup: HashMap<&str, u16> = HashMap::new();
    let mut next_pid: u16 = 0;
    for p in &recipe.parts {
        if p.weld_to.is_some() {
            continue;
        }
        let pid = next_pid;
        next_pid = next_pid.checked_add(1).ok_or_else(|| {
            RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
        })?;
        part_lookup.insert(p.id.as_str(), pid);
    }
    for p in &recipe.parts {
        if let Some(ref target) = p.weld_to
            && let Some(&pid) = part_lookup.get(target.as_str())
        {
            part_lookup.insert(p.id.as_str(), pid);
        }
    }

    // First pass: collect primary joint slug -> index mapping.
    let mut joint_lookup: HashMap<&str, usize> = HashMap::new();
    for (j_idx, j) in m.joints.iter().enumerate() {
        let id_opt = match j {
            RecipeMachineJoint::RevoluteBearing { id, .. }
            | RecipeMachineJoint::PrismaticSlide { id, .. }
            | RecipeMachineJoint::HelicalScrew { id, .. }
            | RecipeMachineJoint::CompliantFlexure { id, .. }
            | RecipeMachineJoint::FreeRigidBody { id, .. } => Some(id.as_str()),
            RecipeMachineJoint::GearMesh { .. } | RecipeMachineJoint::HardStop { .. } => None,
        };
        if let Some(slug) = id_opt
            && joint_lookup.insert(slug, j_idx).is_some()
        {
            return Err(RecipeError::Validation(format!(
                "Duplicate machine joint id '{slug}'."
            )));
        }
    }

    let lookup_part = |slug: &str| -> Result<u16, RecipeError> {
        part_lookup.get(slug).copied().ok_or_else(|| {
            RecipeError::Validation(format!(
                "Machine joint references unknown part id '{slug}'."
            ))
        })
    };
    let lookup_joint = |slug: &str| -> Result<usize, RecipeError> {
        joint_lookup.get(slug).copied().ok_or_else(|| {
            RecipeError::Validation(format!(
                "Machine constraint/drive references unknown joint id '{slug}'."
            ))
        })
    };

    let mut compiled_joints = Vec::with_capacity(m.joints.len());
    for j in &m.joints {
        let cj = match j {
            RecipeMachineJoint::RevoluteBearing {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                pmf_amplitude_mev,
                pmf_harmonics,
                radial_stiffness_npm,
                drag_coeff_nms_rad,
                ..
            } => eutactic_phys::MachineJointSpec::RevoluteBearing {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 12.0,
                },
                pmf_harmonics: pmf_harmonics.unwrap_or(6),
                radial_stiffness_npm: match radial_stiffness_npm {
                    Some(e) => e.eval(&params)?,
                    None => 250.0,
                },
                drag_coeff_nms_rad: match drag_coeff_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-30,
                },
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            RecipeMachineJoint::PrismaticSlide {
                name,
                part,
                parent,
                axis_dir,
                pmf_amplitude_mev,
                pmf_period_a,
                lateral_stiffness_npm,
                drag_coeff_ns_m,
                ..
            } => eutactic_phys::MachineJointSpec::PrismaticSlide {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 14.0,
                },
                pmf_period_a: match pmf_period_a {
                    Some(e) => e.eval(&params)?,
                    None => 2.46,
                },
                lateral_stiffness_npm: match lateral_stiffness_npm {
                    Some(e) => e.eval(&params)?,
                    None => 280.0,
                },
                drag_coeff_ns_m: match drag_coeff_ns_m {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-13,
                },
                q_init_m: 0.0,
                v_init_m_s: 0.0,
                min_m: None,
                max_m: None,
            },
            RecipeMachineJoint::HelicalScrew {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                pitch_a_per_rev,
                pmf_amplitude_mev,
                pmf_harmonics,
                drag_coeff_nms_rad,
                ..
            } => eutactic_phys::MachineJointSpec::HelicalScrew {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pitch_a_per_rev: pitch_a_per_rev.eval(&params)?,
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 18.0,
                },
                pmf_harmonics: pmf_harmonics.unwrap_or(6),
                drag_coeff_nms_rad: match drag_coeff_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 2.0e-30,
                },
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            RecipeMachineJoint::GearMesh {
                name,
                driving,
                driven,
                carrier,
                ratio,
                tooth_stiffness_nm_rad,
                backlash_rad,
                mesh_damping_nms_rad,
            } => eutactic_phys::MachineJointSpec::GearMesh {
                name: name.clone(),
                driving_joint: match driving {
                    Some(d) => Some(lookup_joint(d)?),
                    None => None,
                },
                driven_joint: lookup_joint(driven)?,
                carrier_joint: match carrier {
                    Some(c) => Some(lookup_joint(c)?),
                    None => None,
                },
                ratio: ratio.eval(&params)?,
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: match tooth_stiffness_nm_rad {
                    Some(e) => e.eval(&params)?,
                    None => 3.0e-17,
                },
                backlash_rad: match backlash_rad {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                mesh_damping_nms_rad: match mesh_damping_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 4.0e-31,
                },
                contact_profile: None,
            },
            RecipeMachineJoint::CompliantFlexure {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                is_rotational,
                stiffness_si,
                cubic_stiffness_si,
                drag_coeff_si,
                ..
            } => eutactic_phys::MachineJointSpec::CompliantFlexure {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                is_rotational: *is_rotational,
                stiffness_si: match stiffness_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                cubic_stiffness_si: match cubic_stiffness_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                drag_coeff_si: match drag_coeff_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                q_init: 0.0,
                v_init: 0.0,
                calibration_source: eutactic_phys::ComplianceCalibrationSource::HandTyped,
            },
            RecipeMachineJoint::HardStop {
                name,
                target,
                min_q,
                max_q,
                wall_stiffness_si,
            } => eutactic_phys::MachineJointSpec::HardStop {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                min_q: min_q.eval(&params)?,
                max_q: max_q.eval(&params)?,
                wall_stiffness_si: wall_stiffness_si.eval(&params)?,
                cubic_wall_si: 0.0,
            },
            RecipeMachineJoint::FreeRigidBody {
                name,
                part,
                reference_origin,
                reference_axis,
                drag_linear_ns_m,
                drag_rotational_nms_rad,
                pos_init_a,
                vel_init_m_s,
                omega_init_rad_s,
                drive_is_linear,
                ..
            } => eutactic_phys::MachineJointSpec::FreeRigidBody {
                name: name.clone(),
                part_id: lookup_part(part)?,
                reference_origin_a: match reference_origin {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                reference_axis: match reference_axis {
                    Some(v) => eval_vec3(v, &params)?.normalize_or(DVec3::Z).to_array(),
                    None => [0.0, 0.0, 1.0],
                },
                drag_linear_ns_m: match drag_linear_ns_m {
                    Some(e) => e.eval(&params)?,
                    None => 1.0e-12,
                },
                drag_rotational_nms_rad: match drag_rotational_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-30,
                },
                pos_init_a: match pos_init_a {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                vel_init_m_s: match vel_init_m_s {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                omega_init_rad_s: match omega_init_rad_s {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                drive_is_linear: *drive_is_linear,
            },
        };
        compiled_joints.push(cj);
    }

    let mut compiled_drives = Vec::with_capacity(m.drives.len());
    for d in &m.drives {
        let cd = match d {
            RecipeMachineDrive::ConstantTorque {
                name,
                target,
                effort_si,
            } => eutactic_phys::MachineDriveSpec::ConstantTorque {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                effort_si: effort_si.eval(&params)?,
            },
            RecipeMachineDrive::VelocityServo {
                name,
                target,
                target_vel_si,
                kp_si,
                max_effort_si,
            } => eutactic_phys::MachineDriveSpec::VelocityServo {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                target_vel_si: target_vel_si.eval(&params)?,
                kp_si: kp_si.eval(&params)?,
                max_effort_si: max_effort_si.eval(&params)?,
            },
            RecipeMachineDrive::HarmonicOscillator {
                name,
                target,
                amplitude_si,
                frequency_hz,
            } => eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                amplitude_si: amplitude_si.eval(&params)?,
                frequency_hz: frequency_hz.eval(&params)?,
                phase_rad: 0.0,
            },
        };
        compiled_drives.push(cd);
    }

    let mut compiled_fluid_zones = Vec::with_capacity(m.fluid_zones.len());
    for (z_idx, fz) in m.fluid_zones.iter().enumerate() {
        let species = eutactic_phys::FluidSpecies::from_name(&fz.species).ok_or_else(|| {
            RecipeError::Validation(format!(
                "fluid_zones[{z_idx}] unknown species '{}' (expected ne, ar, h2, n2, o2, co2, ch4, h2o, c2h2, c2h4)",
                fz.species
            ))
        })?;
        let volume = match fz.shape.trim().to_ascii_lowercase().as_str() {
            "box" | "aabb" => {
                let min_v = match fz.min.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [-10.0, -10.0, -10.0],
                };
                let max_v = match fz.max.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [10.0, 10.0, 10.0],
                };
                eutactic_phys::FluidVolumeSpec::Box {
                    min_a: min_v,
                    max_a: max_v,
                }
            }
            "cylinder" | "tube" => {
                let center_v = match fz.center.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                };
                let axis_v = match fz.axis.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.normalize_or(DVec3::Z).to_array(),
                    None => [0.0, 0.0, 1.0],
                };
                let r = match fz.radius.as_ref() {
                    Some(e) => e.eval(&params)?,
                    None => 10.0,
                };
                let hl = match fz.half_length.as_ref() {
                    Some(e) => e.eval(&params)?,
                    None => 8.0,
                };
                eutactic_phys::FluidVolumeSpec::Cylinder {
                    center_a: center_v,
                    axis: axis_v,
                    radius_a: r,
                    half_length_a: hl,
                }
            }
            other => {
                return Err(RecipeError::Validation(format!(
                    "fluid_zones[{z_idx}] unknown shape '{other}' (expected 'box' or 'cylinder')"
                )));
            }
        };
        let port_plane =
            if let (Some(po), Some(pn)) = (fz.port_origin.as_ref(), fz.port_normal.as_ref()) {
                let aperture = match fz.port_aperture_radius.as_ref() {
                    Some(e) => Some(e.eval(&params)?),
                    None => None,
                };
                Some(eutactic_phys::FluidPortPlane {
                    origin_a: eval_vec3(po, &params)?.to_array(),
                    normal: eval_vec3(pn, &params)?.normalize_or(DVec3::Z).to_array(),
                    aperture_radius_a: aperture,
                })
            } else {
                None
            };
        let temp_k = match fz.temperature_k.as_ref() {
            Some(e) => e.eval(&params)?,
            None => {
                if m.temperature_k > 0.0 {
                    m.temperature_k
                } else {
                    300.0
                }
            }
        };
        let target_p = match fz.target_pressure_mpa.as_ref() {
            Some(e) => Some(e.eval(&params)?),
            None => None,
        };
        compiled_fluid_zones.push(eutactic_phys::FluidZoneSpec {
            name: fz.name.clone(),
            species,
            molecule_count: fz.molecule_count,
            target_pressure_mpa: target_p,
            volume,
            temperature_k: temp_k,
            port_plane,
            enforce_volume_walls: fz.enforce_volume_walls,
            seed: 0xF101_D000_0000_0042_u64.wrapping_add(z_idx as u64 * 17),
        });
    }

    Ok(Some(eutactic_phys::MachineSpec {
        name: recipe.name.clone(),
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: m.temperature_k,
        dt_fs: m.dt_fs,
        seed: 0xE07A_C71C_0011_0001,
        joints: compiled_joints,
        drives: compiled_drives,
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: compiled_fluid_zones,
    }))
}

/// Compiles an [`AssemblyRecipe`]'s `[machine]` section AND automatically derives exact physical
/// van der Waals flank-contact deadbands from `assembly`'s real atomic coordinates for every
/// `GearMesh` whose `backlash_rad` was omitted (`None`) in the recipe.
pub fn compile_recipe_machine_for_assembly(
    recipe: &AssemblyRecipe,
    assembly: &Assembly,
) -> Result<Option<eutactic_phys::MachineSpec>, RecipeError> {
    let Some(mut spec) = compile_recipe_machine(recipe)? else {
        return Ok(None);
    };
    let Some(ref m) = recipe.machine else {
        return Ok(Some(spec));
    };
    let auto_indices: Vec<usize> = m
        .joints
        .iter()
        .enumerate()
        .filter_map(|(idx, j)| {
            matches!(
                j,
                RecipeMachineJoint::GearMesh {
                    backlash_rad: None,
                    ..
                }
            )
            .then_some(idx)
        })
        .collect();
    if !auto_indices.is_empty() {
        let mut calibrated_copy = spec.clone();
        let _ = calibrated_copy.calibrate_gear_meshes(assembly);
        for &idx in &auto_indices {
            if let (Some(src), Some(dst)) =
                (calibrated_copy.joints.get(idx), spec.joints.get_mut(idx))
            {
                *dst = src.clone();
            }
        }
    }
    let auto_flex_indices: Vec<usize> = m
        .joints
        .iter()
        .enumerate()
        .filter_map(|(idx, j)| {
            matches!(
                j,
                RecipeMachineJoint::CompliantFlexure {
                    stiffness_si: None,
                    ..
                }
            )
            .then_some(idx)
        })
        .collect();
    if !auto_flex_indices.is_empty() {
        let delta = eutactic_phys::select_bundled_delta_for_assembly(assembly);
        let cfg = eutactic_phys::FlexureProbeConfig {
            relax_steps: 70,
            ..eutactic_phys::FlexureProbeConfig::default()
        };
        let mut calibrated_copy = spec.clone();
        if eutactic_phys::calibrate_machine_compliance(
            assembly,
            &mut calibrated_copy,
            &cfg,
            delta.as_ref(),
        )
        .is_ok()
        {
            for &idx in &auto_flex_indices {
                if let (Some(src), Some(dst)) =
                    (calibrated_copy.joints.get(idx), spec.joints.get_mut(idx))
                {
                    *dst = src.clone();
                }
            }
        }
    }
    if !m.modal_elastic_parts.is_empty() {
        let mut modal_pids = Vec::new();
        for slug in &m.modal_elastic_parts {
            if let Some(pos) = recipe.parts.iter().position(|p| p.id == *slug)
                && let Ok(pid) = u16::try_from(pos)
            {
                modal_pids.push(pid);
            }
        }
        if !modal_pids.is_empty() {
            let delta = eutactic_phys::select_bundled_delta_for_assembly(assembly);
            let cfg = eutactic_phys::ModalElasticConfig::default();
            let _ = eutactic_phys::enable_modal_elasticity(
                assembly,
                &mut spec,
                &modal_pids,
                &cfg,
                delta.as_ref(),
            );
        }
    }
    Ok(Some(spec))
}

fn slugify_identifier(raw: &str, fallback_prefix: &str, index: usize) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        format!("{fallback_prefix}_{index}")
    } else {
        trimmed.to_string()
    }
}

/// Converts a live [`eutactic_phys::MachineSpec`] back into a declarative [`RecipeMachine`]
/// section referencing part `id` slugs from `recipe` (or `part_N` fallback slugs if `recipe` is
/// `None`), suitable for serializing cleanly back into `.eutactic.toml`.
#[must_use]
pub fn recipe_machine_from_spec(
    recipe: Option<&AssemblyRecipe>,
    spec: &eutactic_phys::MachineSpec,
) -> RecipeMachine {
    let part_slug = |part_id: u16| -> String {
        recipe
            .and_then(|r| r.parts.get(usize::from(part_id)).map(|p| p.id.clone()))
            .unwrap_or_else(|| format!("part_{part_id}"))
    };

    // Assign deterministic unique slugs for every joint in `spec.joints`.
    let mut used_slugs = std::collections::BTreeSet::new();
    let mut joint_slugs: Vec<String> = Vec::with_capacity(spec.joints.len());
    for (idx, j) in spec.joints.iter().enumerate() {
        let base = slugify_identifier(j.name(), "joint", idx);
        let mut candidate = base.clone();
        let mut suffix = 2usize;
        while !used_slugs.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        joint_slugs.push(candidate);
    }

    let lit_vec3 = |v: [f64; 3]| -> Vec3Expr {
        [
            ScalarExpr::Literal(v[0]),
            ScalarExpr::Literal(v[1]),
            ScalarExpr::Literal(v[2]),
        ]
    };

    let mut joints = Vec::with_capacity(spec.joints.len());
    for (idx, j) in spec.joints.iter().enumerate() {
        let id = joint_slugs[idx].clone();
        match j {
            eutactic_phys::MachineJointSpec::RevoluteBearing {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                pmf_amplitude_mev,
                pmf_harmonics,
                radial_stiffness_npm,
                drag_coeff_nms_rad,
                ..
            } => joints.push(RecipeMachineJoint::RevoluteBearing {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_harmonics: Some(*pmf_harmonics),
                radial_stiffness_npm: Some(ScalarExpr::Literal(*radial_stiffness_npm)),
                drag_coeff_nms_rad: Some(ScalarExpr::Literal(*drag_coeff_nms_rad)),
            }),
            eutactic_phys::MachineJointSpec::PrismaticSlide {
                name,
                part_id,
                parent_joint,
                axis_dir,
                pmf_amplitude_mev,
                pmf_period_a,
                lateral_stiffness_npm,
                drag_coeff_ns_m,
                ..
            } => joints.push(RecipeMachineJoint::PrismaticSlide {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_dir: lit_vec3(*axis_dir),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_period_a: Some(ScalarExpr::Literal(*pmf_period_a)),
                lateral_stiffness_npm: Some(ScalarExpr::Literal(*lateral_stiffness_npm)),
                drag_coeff_ns_m: Some(ScalarExpr::Literal(*drag_coeff_ns_m)),
            }),
            eutactic_phys::MachineJointSpec::HelicalScrew {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                pitch_a_per_rev,
                pmf_amplitude_mev,
                pmf_harmonics,
                drag_coeff_nms_rad,
                ..
            } => joints.push(RecipeMachineJoint::HelicalScrew {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                pitch_a_per_rev: ScalarExpr::Literal(*pitch_a_per_rev),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_harmonics: Some(*pmf_harmonics),
                drag_coeff_nms_rad: Some(ScalarExpr::Literal(*drag_coeff_nms_rad)),
            }),
            eutactic_phys::MachineJointSpec::GearMesh {
                name,
                driving_joint,
                driven_joint,
                carrier_joint,
                ratio,
                tooth_stiffness_nm_rad,
                backlash_rad,
                mesh_damping_nms_rad,
                ..
            } => {
                if let Some(driven) = joint_slugs.get(*driven_joint).cloned() {
                    joints.push(RecipeMachineJoint::GearMesh {
                        name: name.clone(),
                        driving: driving_joint.and_then(|d| joint_slugs.get(d).cloned()),
                        driven,
                        carrier: carrier_joint.and_then(|c| joint_slugs.get(c).cloned()),
                        ratio: ScalarExpr::Literal(*ratio),
                        tooth_stiffness_nm_rad: Some(ScalarExpr::Literal(*tooth_stiffness_nm_rad)),
                        backlash_rad: Some(ScalarExpr::Literal(*backlash_rad)),
                        mesh_damping_nms_rad: Some(ScalarExpr::Literal(*mesh_damping_nms_rad)),
                    });
                }
            }
            eutactic_phys::MachineJointSpec::CompliantFlexure {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                is_rotational,
                stiffness_si,
                cubic_stiffness_si,
                drag_coeff_si,
                ..
            } => joints.push(RecipeMachineJoint::CompliantFlexure {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                is_rotational: *is_rotational,
                stiffness_si: Some(ScalarExpr::Literal(*stiffness_si)),
                cubic_stiffness_si: Some(ScalarExpr::Literal(*cubic_stiffness_si)),
                drag_coeff_si: Some(ScalarExpr::Literal(*drag_coeff_si)),
            }),
            eutactic_phys::MachineJointSpec::HardStop {
                name,
                target_joint,
                min_q,
                max_q,
                wall_stiffness_si,
                ..
            } => {
                if let Some(target) = joint_slugs.get(*target_joint).cloned() {
                    joints.push(RecipeMachineJoint::HardStop {
                        name: name.clone(),
                        target,
                        min_q: ScalarExpr::Literal(*min_q),
                        max_q: ScalarExpr::Literal(*max_q),
                        wall_stiffness_si: ScalarExpr::Literal(*wall_stiffness_si),
                    });
                }
            }
            eutactic_phys::MachineJointSpec::FreeRigidBody {
                name,
                part_id,
                reference_origin_a,
                reference_axis,
                drag_linear_ns_m,
                drag_rotational_nms_rad,
                pos_init_a,
                vel_init_m_s,
                omega_init_rad_s,
                drive_is_linear,
            } => joints.push(RecipeMachineJoint::FreeRigidBody {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                reference_origin: Some(lit_vec3(*reference_origin_a)),
                reference_axis: Some(lit_vec3(*reference_axis)),
                drag_linear_ns_m: Some(ScalarExpr::Literal(*drag_linear_ns_m)),
                drag_rotational_nms_rad: Some(ScalarExpr::Literal(*drag_rotational_nms_rad)),
                pos_init_a: Some(lit_vec3(*pos_init_a)),
                vel_init_m_s: Some(lit_vec3(*vel_init_m_s)),
                omega_init_rad_s: Some(lit_vec3(*omega_init_rad_s)),
                drive_is_linear: *drive_is_linear,
            }),
            eutactic_phys::MachineJointSpec::StewartStrut { .. } => {
                // Stewart hexapod strut linkages are bound by the parametric workstation preset.
            }
        }
    }

    let mut drives = Vec::with_capacity(spec.drives.len());
    for d in &spec.drives {
        let Some(target) = joint_slugs.get(d.target_joint()).cloned() else {
            continue;
        };
        match d {
            eutactic_phys::MachineDriveSpec::ConstantTorque {
                name, effort_si, ..
            } => drives.push(RecipeMachineDrive::ConstantTorque {
                name: name.clone(),
                target,
                effort_si: ScalarExpr::Literal(*effort_si),
            }),
            eutactic_phys::MachineDriveSpec::VelocityServo {
                name,
                target_vel_si,
                kp_si,
                max_effort_si,
                ..
            } => drives.push(RecipeMachineDrive::VelocityServo {
                name: name.clone(),
                target,
                target_vel_si: ScalarExpr::Literal(*target_vel_si),
                kp_si: ScalarExpr::Literal(*kp_si),
                max_effort_si: ScalarExpr::Literal(*max_effort_si),
            }),
            eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                name,
                amplitude_si,
                frequency_hz,
                ..
            } => drives.push(RecipeMachineDrive::HarmonicOscillator {
                name: name.clone(),
                target,
                amplitude_si: ScalarExpr::Literal(*amplitude_si),
                frequency_hz: ScalarExpr::Literal(*frequency_hz),
            }),
        }
    }

    let modal_elastic_parts = spec
        .modal_parts
        .iter()
        .map(|mp| part_slug(mp.part_id))
        .collect();
    let fluid_zones = spec
        .fluid_zones
        .iter()
        .map(|fz| {
            let (shape, min, max, center, axis, radius, half_length) = match fz.volume {
                eutactic_phys::FluidVolumeSpec::Box { min_a, max_a } => (
                    "box".to_string(),
                    Some(lit_vec3(min_a)),
                    Some(lit_vec3(max_a)),
                    None,
                    None,
                    None,
                    None,
                ),
                eutactic_phys::FluidVolumeSpec::Cylinder {
                    center_a,
                    axis,
                    radius_a,
                    half_length_a,
                } => (
                    "cylinder".to_string(),
                    None,
                    None,
                    Some(lit_vec3(center_a)),
                    Some(lit_vec3(axis)),
                    Some(ScalarExpr::Literal(radius_a)),
                    Some(ScalarExpr::Literal(half_length_a)),
                ),
            };
            RecipeFluidZone {
                name: fz.name.clone(),
                species: fz.species.slug().to_string(),
                molecule_count: fz.molecule_count,
                target_pressure_mpa: fz.target_pressure_mpa.map(ScalarExpr::Literal),
                shape,
                min,
                max,
                center,
                axis,
                radius,
                half_length,
                temperature_k: Some(ScalarExpr::Literal(fz.temperature_k)),
                port_origin: fz.port_plane.map(|p| lit_vec3(p.origin_a)),
                port_normal: fz.port_plane.map(|p| lit_vec3(p.normal)),
                port_aperture_radius: fz
                    .port_plane
                    .and_then(|p| p.aperture_radius_a)
                    .map(ScalarExpr::Literal),
                enforce_volume_walls: fz.enforce_volume_walls,
            }
        })
        .collect();

    RecipeMachine {
        temperature_k: spec.temperature_k,
        dt_fs: spec.dt_fs,
        joints,
        drives,
        modal_elastic_parts,
        fluid_zones,
    }
}

/// Formats a standalone `[machine]` TOML snippet for copying into any `.eutactic.toml` recipe.
pub fn recipe_machine_to_toml_snippet(machine: &RecipeMachine) -> Result<String, RecipeError> {
    #[derive(Serialize)]
    struct Wrapper<'a> {
        machine: &'a RecipeMachine,
    }
    Ok(toml::to_string_pretty(&Wrapper { machine })?)
}

fn build_motif(
    spec: &RecipeMotif,
    params: &BTreeMap<String, f64>,
) -> Result<(Motif, String), RecipeError> {
    match spec {
        RecipeMotif::CubicDiamond { a } => {
            let lat = match a {
                Some(e) => e.eval(params)?,
                None => 3.567,
            };
            Ok((Motif::cubic_diamond(lat), "Cubic diamond".to_string()))
        }
        RecipeMotif::Silicon { a } => {
            let mut m = Motif::silicon();
            if let Some(e) = a {
                m.cell = UnitCell::cubic(e.eval(params)?);
            }
            Ok((m, "Diamond-cubic silicon".to_string()))
        }
        RecipeMotif::Sic3c { a } => {
            let mut m = Motif::sic_3c();
            if let Some(e) = a {
                m.cell = UnitCell::cubic(e.eval(params)?);
            }
            Ok((m, "3C silicon carbide".to_string()))
        }
        RecipeMotif::Lonsdaleite => Ok((Motif::lonsdaleite(), "Lonsdaleite".to_string())),
        RecipeMotif::Custom {
            name,
            abc,
            angles_deg,
            sites,
        } => {
            let lens = eval_vec3(abc, params)?;
            let ang = match angles_deg {
                Some(a) => eval_vec3(a, params)?,
                None => DVec3::splat(90.0),
            };
            if sites.is_empty() {
                return Err(RecipeError::Validation(format!(
                    "Custom motif '{name}' must contain at least one site."
                )));
            }
            let mut out_sites = Vec::with_capacity(sites.len());
            for s in sites {
                out_sites.push(MotifSite {
                    element: s.element,
                    frac: eval_vec3(&s.frac, params)?,
                    hybridization: s.hybridization.unwrap_or(Hybridization::Sp3),
                });
            }
            Ok((
                Motif {
                    name: name.clone(),
                    cell: UnitCell {
                        a: lens.x,
                        b: lens.y,
                        c: lens.z,
                        alpha_deg: ang.x,
                        beta_deg: ang.y,
                        gamma_deg: ang.z,
                    },
                    sites: out_sites,
                },
                name.clone(),
            ))
        }
    }
}

fn eval_repeat_transforms(
    repeat: &RecipeRepeat,
    params: &BTreeMap<String, f64>,
) -> Result<(Vec<RigidTransform>, bool), RecipeError> {
    match repeat {
        RecipeRepeat::Polar {
            count,
            axis,
            center,
            step_deg,
            separate_parts,
        } => {
            let n = count.eval(params)?.round() as isize;
            if !(1..=256).contains(&n) {
                return Err(RecipeError::Validation(format!(
                    "Polar repeat count {n} must be in 1..=256."
                )));
            }
            let n_usize = n as usize;
            let axis_dir = eval_vec3(axis, params)?.normalize_or(DVec3::Z);
            let origin = match center {
                Some(c) => eval_vec3(c, params)?,
                None => DVec3::ZERO,
            };
            let deg_step = match step_deg {
                Some(s) => s.eval(params)?,
                None => 360.0 / (n_usize as f64),
            };
            let mut out = Vec::with_capacity(n_usize);
            for k in 0..n_usize {
                let ang = (deg_step * (k as f64)).to_radians();
                let rot = DQuat::from_axis_angle(axis_dir, ang);
                let translation = origin - rot * origin;
                out.push(RigidTransform {
                    translation,
                    rotation: rot,
                });
            }
            Ok((out, *separate_parts))
        }
        RecipeRepeat::Linear {
            count,
            step,
            separate_parts,
        } => {
            let n = count.eval(params)?.round() as isize;
            if !(1..=256).contains(&n) {
                return Err(RecipeError::Validation(format!(
                    "Linear repeat count {n} must be in 1..=256."
                )));
            }
            let n_usize = n as usize;
            let stride = eval_vec3(step, params)?;
            let mut out = Vec::with_capacity(n_usize);
            for k in 0..n_usize {
                out.push(RigidTransform {
                    translation: stride * (k as f64),
                    rotation: DQuat::IDENTITY,
                });
            }
            Ok((out, *separate_parts))
        }
    }
}

fn build_volume(
    spec: &RecipeVolume,
    params: &BTreeMap<String, f64>,
    crystal_frame: Option<&CrystalFrame>,
) -> Result<VolumeExpr, RecipeError> {
    match spec {
        RecipeVolume::Aabb { min, max } => Ok(VolumeExpr::aabb(
            eval_vec3(min, params)?,
            eval_vec3(max, params)?,
        )),
        RecipeVolume::Sphere { center, radius } => Ok(VolumeExpr::Sphere {
            center: eval_vec3(center, params)?,
            radius: radius.eval(params)?,
        }),
        RecipeVolume::Cylinder {
            center,
            axis,
            radius,
            half_length,
        } => Ok(VolumeExpr::cylinder(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::Tube {
            center,
            axis,
            inner_radius,
            outer_radius,
            half_length,
        } => Ok(VolumeExpr::tube(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            inner_radius.eval(params)?,
            outer_radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::Cone {
            center,
            axis,
            base_radius,
            top_radius,
            half_length,
        } => Ok(VolumeExpr::cone(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            base_radius.eval(params)?,
            top_radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::HalfSpace { normal, offset } => Ok(VolumeExpr::half_space(
            eval_vec3(normal, params)?,
            offset.eval(params)?,
        )),
        RecipeVolume::MillerHalfSpace { miller, offset_d } => {
            let [h, k, l] = *miller;
            let d_off = offset_d.eval(params)?;
            let plane = MillerPlane { h, k, l };
            if let Some(frame) = crystal_frame {
                frame.miller_half_space(plane, d_off).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Degenerate Miller indices [{h}, {k}, {l}] in miller_half_space."
                    ))
                })
            } else {
                let fallback = CrystalFrame {
                    motif: Motif::cubic_diamond(3.567),
                    transform: RigidTransform::IDENTITY,
                };
                fallback.miller_half_space(plane, d_off).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Degenerate Miller indices [{h}, {k}, {l}] in miller_half_space."
                    ))
                })
            }
        }
        RecipeVolume::Union { items } => {
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'union' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.union(build_volume(item, params, crystal_frame)?);
            }
            Ok(acc)
        }
        RecipeVolume::SmoothUnion { k, items } => {
            let k_val = k.eval(params)?.max(0.0);
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'smooth_union' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.smooth_union(build_volume(item, params, crystal_frame)?, k_val);
            }
            Ok(acc)
        }
        RecipeVolume::Intersect { items } => {
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'intersect' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.intersect(build_volume(item, params, crystal_frame)?);
            }
            Ok(acc)
        }
        RecipeVolume::Subtract { base, cut } => Ok(build_volume(base, params, crystal_frame)?
            .difference(build_volume(cut, params, crystal_frame)?)),
        RecipeVolume::Transform {
            inner,
            translation,
            rotation_deg,
        } => {
            let trans = match translation {
                Some(t) => eval_vec3(t, params)?,
                None => DVec3::ZERO,
            };
            let rot = match rotation_deg {
                Some(r) => {
                    let deg = eval_vec3(r, params)?;
                    DQuat::from_euler(
                        EulerRot::XYZ,
                        deg.x.to_radians(),
                        deg.y.to_radians(),
                        deg.z.to_radians(),
                    )
                }
                None => DQuat::IDENTITY,
            };
            Ok(VolumeExpr::Transform {
                inner: Box::new(build_volume(inner, params, crystal_frame)?),
                translation: trans,
                rotation: rot,
            })
        }
    }
}

fn build_passivation_options(
    spec: Option<&RecipePassivation>,
    is_cnt: bool,
    params: &BTreeMap<String, f64>,
    crystal_frame: Option<&CrystalFrame>,
    part_local_xform: Option<(DVec3, DQuat)>,
) -> Result<PassivationOptions, RecipeError> {
    let default_concave = if is_cnt {
        ConcavePolicy::FlagOnly
    } else {
        ConcavePolicy::FillWith(Element::C)
    };
    let Some(s) = spec else {
        return Ok(PassivationOptions {
            concave_policy: default_concave,
            ..PassivationOptions::default()
        });
    };

    let mut regions = Vec::with_capacity(s.regions.len());
    for r in &s.regions {
        let base_vol = build_volume(&r.volume, params, crystal_frame)?;
        let vol = if let Some((t, rot)) = part_local_xform {
            VolumeExpr::Transform {
                inner: Box::new(base_vol),
                translation: t,
                rotation: rot,
            }
        } else {
            base_vol
        };
        regions.push(PassivationRegion {
            region: Some(vol),
            passivant: r.passivant.into(),
        });
    }
    let dimer_axis = match &s.dimer_axis {
        Some(v) => eval_vec3(v, params)?.normalize_or(DVec3::new(1.0, 1.0, 0.0).normalize()),
        None => DVec3::new(1.0, 1.0, 0.0).normalize(),
    };
    Ok(PassivationOptions {
        reconstruct_100_dimers: s.reconstruct_100_dimers,
        dimer_axis,
        concave_policy: s.concave_policy.map_or(default_concave, Into::into),
        regions,
        default_passivant: s.default.into(),
    })
}

fn append_atoms_with_offset(dest: &mut Vec<Atom>, mut src: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut src {
        let remapped: Vec<InlineBond> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }
    dest.extend(src);
}

/// Built-in starter templates for `eutactic init-recipe` and `eutactic-app` "New Recipe…".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecipeTemplate {
    /// Parametric cubic-diamond sleeve bearing with concentric `(10,10)` CNT shaft & revolute mate.
    SleeveBearing,
    /// Fluorinated / Si-doped diamondoid compliant flexure beam demonstrating CSG subtraction & doping.
    HeteroatomicFlexure,
    /// `(111)`-oriented cubic-diamond mechanosynthesis workpiece with central bare `ACTIVE_SITE` patch.
    Diamond111Workpiece,
}

impl RecipeTemplate {
    /// Ordered list of all starter templates.
    pub const ALL: [Self; 3] = [
        Self::SleeveBearing,
        Self::HeteroatomicFlexure,
        Self::Diamond111Workpiece,
    ];

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::SleeveBearing => "bearing",
            Self::HeteroatomicFlexure => "flexure",
            Self::Diamond111Workpiece => "workpiece",
        }
    }

    /// Parses a CLI template slug.
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "bearing" | "sleeve-bearing" => Some(Self::SleeveBearing),
            "flexure" | "heteroatomic-flexure" => Some(Self::HeteroatomicFlexure),
            "workpiece" | "diamond-111" => Some(Self::Diamond111Workpiece),
            _ => None,
        }
    }

    /// Plain-language display title.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SleeveBearing => "Parametric Diamond/CNT Bearing",
            Self::HeteroatomicFlexure => "Silicon-Doped Diamondoid Flexure",
            Self::Diamond111Workpiece => "Diamond (111) Active-Site Workpiece",
        }
    }

    /// Returns a clean, heavily commented `.eutactic.toml` starter file for this template.
    #[must_use]
    pub const fn toml_source(self) -> &'static str {
        match self {
            Self::SleeveBearing => STARTER_BEARING_TOML,
            Self::HeteroatomicFlexure => STARTER_FLEXURE_TOML,
            Self::Diamond111Workpiece => STARTER_WORKPIECE_TOML,
        }
    }
}

const STARTER_BEARING_TOML: &str = r#"# Declarative eutactic assembly recipe (schema v1)
# Edit and save this file while open in `eutactic-app` to hot-reload the 3D assembly.
schema_version = 1
name = "Custom Diamondoid/CNT Bearing"
description = "Parametric cubic-diamond housing with concentric (10,10) CNT rotor and revolute mate"

[params.outer_radius]
value = 21.0
min = 16.0
max = 30.0
step = 0.5
unit = "Å"
label = "Outer radius"

[params.bore_radius]
value = 11.9
min = 10.5
max = 16.0
step = 0.2
unit = "Å"
label = "Bore radius"

[params.housing_length]
value = 32.0
min = 16.0
max = 56.0
step = 2.0
unit = "Å"
label = "Housing length"

[params.shaft_overhang]
value = 8.0
min = 2.0
max = 18.0
step = 1.0
unit = "Å"
label = "Shaft overhang"

[[parts]]
id = "housing"
name = "Diamond Housing"
kind = "crystal"
frozen = true
motif = { type = "cubic_diamond" }
volume = { op = "tube", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], inner_radius = "bore_radius", outer_radius = "outer_radius", half_length = "housing_length * 0.5" }
passivation = { default = "hydrogen", concave_policy = "fill_carbon" }

[[parts]]
id = "shaft"
name = "Armchair (10,10) CNT Shaft"
kind = "cnt"
n = 10
m = 10
length = "housing_length + shaft_overhang * 2.0"
passivation = { default = "hydrogen" }

[[mates]]
kind = "revolute"
name = "Shaft rotation"
part = "shaft"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
angle_deg = 0.0
min_deg = -180.0
max_deg = 180.0
"#;

const STARTER_FLEXURE_TOML: &str = r#"# Silicon-doped diamondoid flexure beam with fluorinated end tab
schema_version = 1
name = "Silicon-Doped Diamondoid Flexure"
description = "Monolithic cubic-diamond leaf spring with Si tension core, pinned anchor, and fluorinated tip"

[params.beam_length]
value = 28.0
min = 18.0
max = 44.0
step = 2.0
unit = "Å"
label = "Beam length"

[params.beam_height]
value = 6.2
min = 4.5
max = 10.0
step = 0.4
unit = "Å"
label = "Blade thickness"

[params.beam_depth]
value = 10.0
min = 6.0
max = 16.0
step = 1.0
unit = "Å"
label = "Beam depth"

[[parts]]
id = "flexure"
name = "Diamondoid Leaf Spring"
kind = "crystal"
motif = { type = "cubic_diamond" }

[parts.volume]
op = "union"
items = [
  # Left anchor block
  { op = "aabb", min = ["-beam_length * 0.5 - 5.5", "-beam_depth * 0.5", "-beam_height"], max = ["-beam_length * 0.5", "beam_depth * 0.5", "beam_height"] },
  # Thin compliant leaf blade
  { op = "aabb", min = ["-beam_length * 0.5 - 0.5", "-beam_depth * 0.5", "-beam_height * 0.48"], max = ["beam_length * 0.5 + 0.5", "beam_depth * 0.5", "beam_height * 0.48"] },
  # Right end-effector tab
  { op = "aabb", min = ["beam_length * 0.5", "-beam_depth * 0.5", "-beam_height * 0.9"], max = ["beam_length * 0.5 + 5.5", "beam_depth * 0.5", "beam_height * 0.9"] },
]

# Pin the left anchor face during FIRE relaxation or LAMMPS dynamics
[[parts.freeze_regions]]
op = "aabb"
min = ["-beam_length * 0.5 - 6.0", "-beam_depth", "-beam_height * 1.2"]
max = ["-beam_length * 0.5 - 2.0", "beam_depth", "beam_height * 1.2"]

# Substitute a central Silicon tension band along the compliant mid-span
[[parts.substitutions]]
from = "C"
to = "Si"
volume = { op = "aabb", min = ["-3.0", "-beam_depth * 0.6", "-beam_height"], max = ["3.0", "beam_depth * 0.6", "beam_height"] }

[parts.passivation]
default = "hydrogen"
concave_policy = "fill_carbon"

# Fluorinate the right end-effector tab for low surface adhesion
[[parts.passivation.regions]]
passivant = "fluorine"
volume = { op = "aabb", min = ["beam_length * 0.5 + 1.0", "-beam_depth", "-beam_height * 1.2"], max = ["beam_length * 0.5 + 6.5", "beam_depth", "beam_height * 1.2"] }
"#;

const STARTER_WORKPIECE_TOML: &str = r#"# Oriented Diamond (111) Mechanosynthesis Workpiece with Central Active Radical Site
schema_version = 1
name = "Diamond (111) Active-Site Workpiece"
description = "H-passivated (111) cubic diamond substrate with pinned base and central bare C radical patch"

[params.disk_radius]
value = 11.0
min = 7.0
max = 18.0
step = 0.5
unit = "Å"
label = "Disk radius"

[params.half_height]
value = 4.2
min = 2.8
max = 8.0
step = 0.4
unit = "Å"
label = "Half thickness"

[params.active_radius]
value = 2.1
min = 1.0
max = 5.0
step = 0.2
unit = "Å"
label = "Active-site radius"

[[parts]]
id = "workpiece"
name = "Diamond (111) Substrate"
kind = "crystal"
align_miller_to_z = [1, 1, 1]
motif = { type = "cubic_diamond" }
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = "disk_radius", half_length = "half_height" }
passivation = { default = "hydrogen", concave_policy = "fill_carbon" }

[[parts.freeze_regions]]
op = "aabb"
min = ["-disk_radius - 2.0", "-disk_radius - 2.0", "-half_height - 2.0"]
max = ["disk_radius + 2.0", "disk_radius + 2.0", "-half_height + 2.4"]

[[parts.active_site_regions]]
op = "cylinder"
center = [0.0, 0.0, "half_height"]
axis = [0.0, 0.0, 1.0]
radius = "active_radius"
half_length = 1.6
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_starter_templates_parse_roundtrip_json_and_pass_zero_error_drc() {
        for tmpl in RecipeTemplate::ALL {
            let recipe = AssemblyRecipe::parse_str(tmpl.toml_source(), Some(RecipeFormat::Toml))
                .expect("starter toml parse");
            let json = recipe.to_json_string().expect("to json");
            let from_json =
                AssemblyRecipe::parse_str(&json, Some(RecipeFormat::Json)).expect("from json");
            assert_eq!(recipe, from_json);

            let out = build_recipe(&recipe, &BuildBudget::default()).expect("build recipe");
            assert!(
                out.assembly.atoms.len() >= 200,
                "template {:?} produced too few atoms: {}",
                tmpl,
                out.assembly.atoms.len()
            );
            assert_eq!(
                out.drc.error_count,
                0,
                "template {:?} had DRC errors: {:?}",
                tmpl,
                out.drc.findings.iter().take(5).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn param_override_changes_materialized_atom_count_deterministically() {
        let mut recipe =
            AssemblyRecipe::parse_str(RecipeTemplate::SleeveBearing.toml_source(), None)
                .expect("parse");
        let base = build_recipe(&recipe, &BuildBudget::default()).expect("base build");
        recipe
            .apply_param_overrides(&[("housing_length".to_string(), 44.0)])
            .expect("override");
        let longer = build_recipe(&recipe, &BuildBudget::default()).expect("longer build");
        assert!(
            longer.assembly.atoms.len() > base.assembly.atoms.len() + 1_000,
            "expected longer housing to increase atom count significantly"
        );
        assert_eq!(longer.drc.error_count, 0);
    }

    #[test]
    fn rejects_unknown_mate_part_and_bad_schema_version() {
        let bad_ver = r#"
schema_version = 99
name = "Bad"
[[parts]]
id = "a"
name = "A"
kind = "cnt"
n = 5
m = 5
length = 10.0
"#;
        assert!(AssemblyRecipe::parse_str(bad_ver, Some(RecipeFormat::Toml)).is_err());

        let bad_mate = r#"
schema_version = 1
name = "Bad Mate"
[[parts]]
id = "a"
name = "A"
kind = "cnt"
n = 5
m = 5
length = 10.0
[[mates]]
kind = "fixed"
name = "Pin"
part = "nonexistent"
"#;
        assert!(AssemblyRecipe::parse_str(bad_mate, Some(RecipeFormat::Toml)).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn imports_external_mmp_structure_part_in_recipe() {
        let dir = std::env::temp_dir().join("eutactic_m8_recipe_import_test");
        let _ = std::fs::create_dir_all(&dir);
        let mmp_path = dir.join("methane.mmp");
        let mmp = r#"mmpformat 050920 required; 051103 preferred
mol (Methane) def
atom 1 (6) (0, 0, 0) def
atom 2 (1) (629, 629, 629) def
bond1 1
atom 3 (1) (-629, -629, 629) def
bond1 1
atom 4 (1) (-629, 629, -629) def
bond1 1
atom 5 (1) (629, -629, -629) def
bond1 1
end
"#;
        std::fs::write(&mmp_path, mmp).expect("write mmp");

        let recipe_path = dir.join("imported_methane.eutactic.toml");
        let recipe_toml = r#"
schema_version = 1
name = "Imported Methane Assembly"

[params]
z_shift = { value = 5.0, min = -20.0, max = 20.0, step = 1.0, unit = "Å" }

[[parts]]
id = "ch4"
name = "Methane Molecule"
kind = "import"
path = "methane.mmp"
center_at_origin = true
translation = [0.0, 0.0, "z_shift"]
"#;
        std::fs::write(&recipe_path, recipe_toml).expect("write recipe");

        let recipe = AssemblyRecipe::from_file(&recipe_path).expect("load recipe");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build imported recipe");
        assert_eq!(out.assembly.atoms.len(), 5);
        assert_eq!(out.drc.error_count, 0);
        assert!((out.assembly.atoms[0].pos[2] - 5.0).abs() < 1e-3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase2_recipe_locals_math_repeat_cnt_autoselect_volumes_chlorine_and_coupled_mates() {
        let toml = r#"
schema_version = 1
name = "Phase 2 Expressive Mechanism"

[params.bore_r]
value = 10.5
min = 8.0
max = 16.0

[locals]
outer_r = "pow(bore_r, 1.0) + round(3.6) + (7 % 3)"
half_len = "atan2(1.0, 1.0) * 4.0 / pi + tan(0.0) + 5.0"

[[parts]]
id = "cone_pillar"
name = "Tapered Pillar"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "intersect", items = [
    { op = "cone", center = [14.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], base_radius = 4.2, top_radius = 2.6, half_length = "half_len" },
    { op = "miller_half_space", miller = [1, 1, 1], offset_d = 14.0 }
] }
passivation = { default = "chlorine" }
repeat = { kind = "polar", count = 3, axis = [0.0, 0.0, 1.0], separate_parts = true }

[[parts]]
id = "cnt_auto"
name = "Auto-Selected CNT Shaft"
kind = "cnt"
around_radius = "bore_r"
target_clearance = 3.4
bond_length = 1.42
length = 14.0

[[mates]]
id = "driver"
kind = "revolute"
name = "Drive Shaft"
part = "cnt_auto"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
min_deg = -180.0
max_deg = 180.0

[[mates]]
id = "follower"
kind = "revolute"
name = "Coupled Pillar"
part = "cone_pillar"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
min_deg = -180.0
max_deg = 180.0
coupled_to = "driver"
ratio = -0.5
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let env = recipe.resolved_env().expect("locals");
        assert!((env["outer_r"] - (10.5 + 4.0 + 1.0)).abs() < 1e-9);
        assert!((env["half_len"] - 6.0).abs() < 1e-9);

        let mut out = build_recipe(&recipe, &BuildBudget::default()).expect("build phase2 recipe");
        // 3 polar-repeated crystal pillars (separate_parts = true) + 1 auto-selected CNT = 4 parts!
        assert_eq!(out.assembly.parts.len(), 4);
        assert!(out.assembly.atoms.iter().any(|a| a.element == Element::Cl));
        assert_eq!(out.assembly.mate_couplings.len(), 1);

        // Driving mate 0 to +60° must drive coupled mate 1 to -30° in lockstep!
        out.assembly.set_mate_scalar(0, 60.0);
        let follower_val = out.assembly.mates[1].scalar_range().expect("follower").0;
        assert!((follower_val + 30.0).abs() < 1e-9);
    }

    #[test]
    fn declarative_machine_recipe_compiles_and_simulates_cleanly() {
        let toml = include_str!("../../../examples/recipes/planetary_gearbox.eutactic.toml");
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(out.drc.error_count, 0);
        let spec = compile_recipe_machine(&recipe)
            .expect("compile machine")
            .expect("has machine section");
        let mut sim = eutactic_phys::MultibodySimulation::new(&out.assembly, spec).expect("sim");
        sim.step_n(1_000).expect("step");
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-3,
            "expected First-Law residual < 1e-3, got {:.3e}",
            tel.first_law_residual
        );
        let q_drv = sim.joint_position(0).expect("driver");
        let q_fol = sim.joint_position(1).expect("follower");
        assert!(q_drv > 0.2);
        assert!((q_fol / q_drv + 1.0).abs() < 0.05);

        // Verify reverse conversion (`MachineSpec` -> `RecipeMachine` -> TOML -> `MachineSpec`).
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &sim.spec));
        let toml_out = synced.to_toml_string().expect("serialize synced recipe");
        let reparsed = AssemblyRecipe::parse_str(&toml_out, Some(RecipeFormat::Toml))
            .expect("reparse synced recipe");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile machine")
            .expect("has machine");
        assert_eq!(recompiled.joints.len(), sim.spec.joints.len());
        assert_eq!(recompiled.drives.len(), sim.spec.drives.len());
    }

    #[test]
    fn crystal_part_translation_and_recipe_camera_roundtrip() {
        let toml = r#"
schema_version = 1
name = "Translated Crystal + Hero Camera"

[camera]
yaw_deg = -90.0
pitch_deg = 20.0
distance = 85.0
target = [12.5, 0.0, 0.0]

[[parts]]
id = "origin_block"
name = "Origin Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 4.0 }

[[parts]]
id = "shifted_block"
name = "Shifted Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
translation = [25.0, 0.0, 0.0]
rotation_deg = [0.0, 0.0, 45.0]
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 4.0 }

[[parts.substitutions]]
from = "C"
to = "Si"
only_bond_count = 4
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 3.0, half_length = 4.0 }

[parts.passivation]
default = "hydrogen"
reconstruct_100_dimers = true
[[parts.passivation.regions]]
passivant = "fluorine"
volume = { op = "cylinder", center = [0.0, 0.0, 4.0], axis = [0.0, 0.0, 1.0], radius = 5.5, half_length = 1.5 }
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let cam = recipe.camera.as_ref().expect("camera hint");
        assert_eq!(cam.yaw_deg, Some(-90.0));
        assert_eq!(cam.pitch_deg, Some(20.0));
        assert_eq!(cam.distance, Some(85.0));
        assert_eq!(cam.target, Some([12.5, 0.0, 0.0]));

        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(
            out.drc.error_count, 0,
            "DRC must be clean: {:?}",
            out.drc.findings
        );

        // Verify part 1 atoms are centered near x = 25.0 Å and carried their local Si & F regions!
        let p1_atoms: Vec<&Atom> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 1)
            .collect();
        let mean_x = p1_atoms.iter().map(|a| a.pos[0]).sum::<f64>() / (p1_atoms.len() as f64);
        assert!(
            (mean_x - 25.0).abs() < 0.6,
            "expected shifted crystal mean_x ~25.0 Å, got {mean_x:.2} Å"
        );
        assert!(
            p1_atoms.iter().any(|a| a.element == Element::Si),
            "local-space Si substitution must follow crystal part translation"
        );
        assert!(
            p1_atoms.iter().any(|a| a.element == Element::F),
            "local-space F passivation region must follow crystal part translation"
        );

        // Verify TOML round-trip preserves [camera] verbatim.
        let rt_toml = recipe.to_toml_string().expect("serialize");
        let reparsed =
            AssemblyRecipe::parse_str(&rt_toml, Some(RecipeFormat::Toml)).expect("reparse");
        assert_eq!(reparsed.camera, recipe.camera);
    }

    #[test]
    fn molecular_pump_compresses_fluid_and_physically_lifts_passive_check_valve() {
        let toml = include_str!("../../../examples/recipes/molecular_pump.eutactic.toml");
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(
            out.drc.error_count, 0,
            "molecular_pump DRC must be clean: {:?}",
            out.drc.findings
        );
        let spec = compile_recipe_machine(&recipe)
            .expect("compile machine")
            .expect("has machine section");
        assert_eq!(spec.fluid_zones.len(), 1);
        assert_eq!(spec.fluid_zones[0].molecule_count, 64);

        // Verify bidirectional TOML round-trip preserves [[machine.fluid_zones]].
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &spec));
        let toml_out = synced.to_toml_string().expect("serialize synced recipe");
        let reparsed = AssemblyRecipe::parse_str(&toml_out, Some(RecipeFormat::Toml))
            .expect("reparse synced recipe");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile machine")
            .expect("has machine");
        assert_eq!(recompiled.fluid_zones.len(), 1);
        assert_eq!(recompiled.fluid_zones[0].molecule_count, 64);

        // Run wet compression stroke with 48 explicit 6-DOF Ne molecules.
        let mut sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, spec.clone()).expect("sim");
        let mut peak_pressure_mpa = 0.0_f64;
        let mut min_valve_a = f64::INFINITY;
        let mut max_valve_lift_a = f64::NEG_INFINITY;
        let mut max_piston_a = 0.0_f64;
        let t0 = std::time::Instant::now();
        let total_steps = 3_000usize;
        for _ in 0..(total_steps / 25) {
            sim.step_n(25).expect("step");
            let tel = sim.telemetry();
            peak_pressure_mpa = peak_pressure_mpa.max(tel.fluid_pressure_mpa);
            let q_piston_a = sim.joint_position(0).unwrap_or(0.0) * 1.0e10;
            let q_valve_a = sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_piston_a = max_piston_a.max(q_piston_a);
            min_valve_a = min_valve_a.min(q_valve_a);
            max_valve_lift_a = max_valve_lift_a.max(q_valve_a);
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1.0e6 / (total_steps as f64);
        let tel = sim.telemetry();
        let sites = sim.fluid_site_spheres();
        let (mut z_min, mut z_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut above_13 = 0usize;
        let mut below_neg12 = 0usize;
        for s in &sites {
            z_min = z_min.min(s.pos_a[2]);
            z_max = z_max.max(s.pos_a[2]);
            if s.pos_a[2] > 13.5 {
                above_13 += 1;
            }
            if s.pos_a[2] < -12.0 {
                below_neg12 += 1;
            }
        }
        eprintln!(
            "[Phase 4 Pump] Ne={}: piston={max_piston_a:.2} Å, peak_P={peak_pressure_mpa:.1} MPa, \
             valve=[{min_valve_a:.2}, {max_valve_lift_a:.2}] Å (end={:.2} Å), \
             Ne_z=[{z_min:.1}, {z_max:.1}] (>13.5:{above_13}, <-12:{below_neg12}), \
             ejected={}, throughput={:.1} mol/ns, first_law={:.2e}, {us_per_step:.1} µs/step",
            tel.fluid_molecule_count,
            sim.joint_position(1).unwrap_or(0.0) * 1.0e10,
            tel.fluid_ejected_count,
            tel.fluid_throughput_mol_per_ns,
            tel.first_law_residual
        );

        assert_eq!(tel.fluid_molecule_count, 64);
        assert!(
            max_piston_a > 6.0,
            "piston should compress into chamber, got {max_piston_a:.2} Å"
        );
        assert!(
            peak_pressure_mpa > 15.0,
            "compressed gas must generate real MPa chamber pressure, got {peak_pressure_mpa:.2} MPa"
        );
        assert!(
            max_valve_lift_a > 1.0 && max_valve_lift_a <= 5.0,
            "passive check-valve must physically lift > 1.0 Å purely from gas impacts while remaining bounded by the overhead atomic lift-limiter cage (<= 5.0 Å), got {max_valve_lift_a:.3} Å"
        );
        assert!(
            min_valve_a >= -0.6,
            "passive check-valve must seat cleanly on the valve flange with zero bore plunge (>= -0.6 Å), got {min_valve_a:.3} Å"
        );
        assert_eq!(
            below_neg12, 0,
            "concentric (17,17)/(12,12) CNT seal must prevent downward gas blow-by below the piston crown (found {below_neg12} molecules below z=-12 Å, z_min={z_min:.2} Å)"
        );
        assert!(
            tel.fluid_ejected_count > 0 && tel.fluid_throughput_mol_per_ns > 0.0,
            "gas molecules must physically eject past the exhaust port (ejected={}, throughput={:.2})",
            tel.fluid_ejected_count,
            tel.fluid_throughput_mol_per_ns
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "coupled fluid-solid First-Law residual must stay < 1e-3, got {:.3e}",
            tel.first_law_residual
        );

        // Negative control: 0 working-fluid molecules with identical piston drive.
        // The passive check-valve must remain seated (zero spurious actuation!).
        let mut dry_spec = spec;
        dry_spec.fluid_zones.clear();
        let mut dry_sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, dry_spec).expect("dry sim");
        let mut max_dry_valve_lift_a = 0.0_f64;
        for _ in 0..(total_steps / 20) {
            dry_sim.step_n(20).expect("dry step");
            let q_valve_a = dry_sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_dry_valve_lift_a = max_dry_valve_lift_a.max(q_valve_a);
        }
        eprintln!("[Phase 4 Pump Dry Control] max_valve_lift={max_dry_valve_lift_a:.4} Å");
        assert!(
            max_dry_valve_lift_a < 0.25,
            "without working fluid, passive check-valve must remain seated (< 0.25 Å thermal jitter), got {max_dry_valve_lift_a:.3} Å"
        );
    }

    #[test]
    fn inline_import_part_builds_without_filesystem_access() {
        let mmp = "\
mmpformat 050920 required; 051103 preferred
mol (Adamantane) def
atom 1 (6) (892, 892, 892) def
atom 2 (6) (-892, -892, 892) def
atom 3 (6) (-892, 892, -892) def
atom 4 (6) (892, -892, -892) def
atom 5 (6) (0, 0, 1784) def
bond1 1 2
atom 6 (6) (0, 1784, 0) def
bond1 1 3
atom 7 (6) (1784, 0, 0) def
bond1 1 4
atom 8 (6) (-1784, 0, 0) def
bond1 2 3
atom 9 (6) (0, -1784, 0) def
bond1 2 4
atom 10 (6) (0, 0, -1784) def
bond1 3 4
end
";
        let mut recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(RecipeFormat::Toml),
        )
        .expect("parse base recipe");
        let id = crate::recipe_builder::recipe_add_imported_part_with_content(
            &mut recipe,
            "nonexistent_browser_path/adamantane.mmp".to_string(),
            "Adamantane Cage".to_string(),
            Some(mmp.to_string()),
        );
        let toml = recipe.to_toml_string().expect("serialize inline recipe");
        assert!(toml.contains("inline_content"));
        let reparsed =
            AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml)).expect("reparse recipe");
        let built = build_recipe(&reparsed, &BuildBudget::default()).expect("build inline import");
        assert!(
            built
                .assembly
                .parts
                .iter()
                .any(|p| p.name == "Adamantane Cage")
        );
        assert!(built.assembly.atoms.len() > 10);
        assert!(!id.is_empty());
    }

    #[test]
    fn element_selective_freezing_locks_carbons_while_keeping_hydrogens_mobile() {
        let toml = r#"
schema_version = 1
name = "Element-Selective Freeze Test"

[[parts]]
id = "carbon_locked_plate"
name = "Carbon-Locked Plate"
kind = "crystal"
motif = { type = "cubic_diamond" }
frozen = true
freeze_elements = ["C"]
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 2.0 }

[[parts]]
id = "region_filtered_block"
name = "Region-Filtered Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "aabb", min = [10.0, -4.0, -2.0], max = [18.0, 4.0, 2.0] }

[[parts.freeze_regions]]
op = "aabb"
min = [10.0, -4.0, -2.0]
max = [14.0, 4.0, 2.0]
elements = ["C"]

[[parts]]
id = "legacy_region_block"
name = "Legacy Unfiltered Region"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "aabb", min = [-18.0, -4.0, -2.0], max = [-10.0, 4.0, 2.0] }

[[parts.freeze_regions]]
op = "aabb"
min = [-18.0, -4.0, -2.0]
max = [-14.0, 4.0, 2.0]
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml))
            .expect("parse element-selective freeze recipe");
        // Verify TOML round-trip preserves `freeze_elements` and flattened `freeze_regions.elements`.
        let serialized = recipe.to_toml_string().expect("serialize recipe");
        let reparsed = AssemblyRecipe::parse_str(&serialized, Some(RecipeFormat::Toml))
            .expect("reparse serialized recipe");
        assert_eq!(recipe, reparsed);

        let built = build_recipe(&reparsed, &BuildBudget::default()).expect("build recipe");
        let asm = &built.assembly;

        // Part 0: `frozen = true` + `freeze_elements = ["C"]` -> PartMeta frozen, ALL C frozen, ALL H mobile.
        assert!(asm.parts[0].frozen);
        let p0_c: Vec<_> = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::C)
            .collect();
        let p0_h: Vec<_> = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::H)
            .collect();
        assert!(!p0_c.is_empty() && !p0_h.is_empty());
        assert!(
            p0_c.iter().all(|a| a.flags.contains(AtomFlags::FROZEN)),
            "all part 0 C must be frozen"
        );
        assert!(
            p0_h.iter().all(|a| !a.flags.contains(AtomFlags::FROZEN)),
            "all part 0 H must stay mobile"
        );

        // Part 1: `freeze_regions` with `elements = ["C"]` -> C inside [10..14, -4..4, -2..2] frozen,
        // C outside x>14 mobile, ALL H mobile.
        let in_freeze_box = |a: &Atom| {
            a.pos[0] >= 10.0 && a.pos[0] <= 14.0 && a.pos[1].abs() <= 4.0 && a.pos[2].abs() <= 2.0
        };
        let p1_c_in = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 1 && a.element == Element::C && in_freeze_box(a))
            .count();
        let p1_c_in_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1
                    && a.element == Element::C
                    && in_freeze_box(a)
                    && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        let p1_c_out_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1
                    && a.element == Element::C
                    && a.pos[0] > 14.0
                    && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        let p1_h_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1 && a.element == Element::H && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        assert!(p1_c_in > 0 && p1_c_in == p1_c_in_frozen);
        assert_eq!(p1_c_out_frozen, 0);
        assert_eq!(p1_h_frozen, 0);

        // Part 2: legacy bare `freeze_regions` (no `elements`) -> propagates FROZEN to bonded H passivants.
        let p2_h_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 2 && a.element == Element::H && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        assert!(
            p2_h_frozen > 0,
            "legacy unfiltered freeze_regions must still freeze passivant H on frozen C hosts"
        );
    }

    #[test]
    fn co2_cam_filter_reciprocates_follower_via_tilted_cam_contact_and_compresses_co2_n2_mixture() {
        let toml = include_str!("../../../examples/recipes/co2_cam_filter.eutactic.toml");
        let recipe =
            AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse co2 cam");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build co2 cam");
        assert_eq!(
            out.drc.error_count, 0,
            "co2_cam_filter static DRC must be clean: {:?}",
            out.drc.findings
        );

        // Verify element-selective carbon locking on monolithic compressor_housing (part 0).
        assert!(out.assembly.parts[0].frozen);
        let c_atoms: Vec<_> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::C)
            .collect();
        let h_atoms: Vec<_> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::H)
            .collect();
        assert!(!c_atoms.is_empty() && !h_atoms.is_empty());
        assert!(c_atoms.iter().all(|a| a.flags.contains(AtomFlags::FROZEN)));
        assert!(h_atoms.iter().all(|a| !a.flags.contains(AtomFlags::FROZEN)));

        let spec = compile_recipe_machine(&recipe)
            .expect("compile co2 cam machine")
            .expect("has machine");
        assert_eq!(spec.fluid_zones.len(), 2);
        assert_eq!(
            spec.fluid_zones[0].species,
            eutactic_phys::FluidSpecies::Co2
        );
        assert_eq!(spec.fluid_zones[1].species, eutactic_phys::FluidSpecies::H2);
        // Mechanically real desmodromic swashplate: ZERO `parent` magic, ZERO phantom spring!
        assert_eq!(spec.joints[1].parent_joint(), None);

        // Verify TOML round-trip preserves `freeze_elements` and fluid zones.
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &spec));
        let serialized = synced.to_toml_string().expect("serialize co2 cam");
        let reparsed =
            AssemblyRecipe::parse_str(&serialized, Some(RecipeFormat::Toml)).expect("reparse");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile")
            .expect("has machine");
        assert_eq!(recompiled.fluid_zones.len(), 2);

        // Run ~1.5 revolutions in real AtomicContact + 32 explicit 5-DOF CO2 + N2 molecules.
        let mut sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, spec).expect("co2 cam sim");
        let mut max_lift_a = f64::NEG_INFINITY;
        let mut min_lift_after_peak_a = f64::INFINITY;
        let mut saw_peak = false;
        let mut peak_pressure_mpa = 0.0_f64;
        let total_steps = 12_000usize;
        let t0 = std::time::Instant::now();
        for _ in 0..(total_steps / 25) {
            sim.step_n(25).expect("step");
            let tel = sim.telemetry();
            peak_pressure_mpa = peak_pressure_mpa.max(tel.fluid_pressure_mpa);
            let theta_deg = sim.joint_position(0).unwrap_or(0.0).to_degrees();
            let q_lift_a = sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_lift_a = max_lift_a.max(q_lift_a);
            if theta_deg > 180.0 && max_lift_a > 2.5 {
                saw_peak = true;
            }
            if saw_peak {
                min_lift_after_peak_a = min_lift_after_peak_a.min(q_lift_a);
            }
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1.0e6 / (total_steps as f64);
        let tel = sim.telemetry();
        let final_deg = sim.joint_position(0).unwrap_or(0.0).to_degrees();
        let return_drop_a = max_lift_a - min_lift_after_peak_a;

        let mol_pos = sim.fluid_molecule_positions();
        // A molecule has exited the sealed chamber if it lies above the top polar throat
        // (`z > 49.5 Å`) or has drifted radially outside the barrel exterior (`r_xy > 16.0 Å`)
        // after venting through the throat.
        let is_outside_chamber = |p: [f64; 3]| p[2] > 49.5 || p[0].hypot(p[1]) > 16.0;
        let co2_ejected = mol_pos
            .iter()
            .filter(|(sp, p)| *sp == eutactic_phys::FluidSpecies::Co2 && is_outside_chamber(*p))
            .count();
        let h2_ejected = mol_pos
            .iter()
            .filter(|(sp, p)| *sp == eutactic_phys::FluidSpecies::H2 && is_outside_chamber(*p))
            .count();
        let co2_total = mol_pos
            .iter()
            .filter(|(sp, _)| *sp == eutactic_phys::FluidSpecies::Co2)
            .count();
        let h2_total = mol_pos
            .iter()
            .filter(|(sp, _)| *sp == eutactic_phys::FluidSpecies::H2)
            .count();
        eprintln!(
            "[CO2 Capture Filter] atoms={}, mols={} (CO2={co2_total}, H2={h2_total}), \
             rot={final_deg:.1}°, max_lift={max_lift_a:.2} Å, return_drop={return_drop_a:.2} Å, \
             peak_P={peak_pressure_mpa:.1} MPa, vented={} (H2={h2_ejected}/{h2_total} permeated, CO2={co2_ejected}/{co2_total} escaped -> {} CO2 captured), \
             first_law={:.2e}, {us_per_step:.1} µs/step",
            out.assembly.atoms.len(),
            tel.fluid_molecule_count,
            tel.fluid_ejected_count,
            co2_total - co2_ejected,
            tel.first_law_residual
        );

        assert_eq!(tel.fluid_molecule_count, 32);
        assert!(
            final_deg > 300.0,
            "swashplate rotor should complete nearly a full revolution, got {final_deg:.1}°"
        );
        assert!(
            max_lift_a > 3.0,
            "rotating swashplate must physically lift piston > 3.0 Å via atomic contact, got {max_lift_a:.2} Å"
        );
        assert!(
            saw_peak && return_drop_a > 2.0,
            "desmodromic yoke must physically pull piston back down > 2.0 Å with ZERO return spring (drop {return_drop_a:.2} Å)"
        );
        assert!(
            peak_pressure_mpa > 40.0,
            "sealed CO2+H2 chamber must compress to > 40 MPa, got {peak_pressure_mpa:.2} MPa"
        );
        // Under 300 K chaotic MD + DFT EPOLR001 fluorinated throat dipoles, 12k steps (~1.4 revs)
        // reliably permeates 2–3 H2 molecules while rejecting 100% of CO2 across x86-64/ARM64 libm.
        assert!(
            h2_ejected >= 2 && co2_ejected == 0,
            "polar fluorinated molecular sieve must trap 100% of CO2 while passing purified H2 (H2_permeated={h2_ejected}, CO2_escaped={co2_ejected})"
        );
        // Verify zero piston blow-by (no molecule slips downward past the gas-tight piston into the cam zone).
        let blowby_sites: Vec<_> = sim
            .fluid_site_spheres()
            .into_iter()
            .filter(|s| {
                let r_xy = f64::from(s.pos_a[0]).hypot(f64::from(s.pos_a[1]));
                s.pos_a[2] < 20.0 && r_xy < 16.0
            })
            .map(|s| s.pos_a)
            .collect();
        assert!(
            blowby_sites.is_empty(),
            "sealed barrel and 4.2 Å C-to-C piston seal must have zero downward blow-by, found: {blowby_sites:?}"
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "First-Law energy residual must stay < 1e-3, got {:.3e}",
            tel.first_law_residual
        );

        // Negative control: zero cam tilt (`cam_tilt_deg = 0.0`) must NOT lift the follower.
        let mut flat_recipe = recipe.clone();
        if let Some(p) = flat_recipe.params.get_mut("cam_tilt_deg") {
            p.value = 0.0;
        }
        let flat_out = build_recipe(&flat_recipe, &BuildBudget::default()).expect("build flat cam");
        let flat_spec = compile_recipe_machine(&flat_recipe)
            .expect("compile flat")
            .expect("has machine");
        let mut flat_sim = eutactic_phys::MultibodySimulation::new(&flat_out.assembly, flat_spec)
            .expect("flat sim");
        let mut flat_max_lift_a = f64::NEG_INFINITY;
        for _ in 0..(4_000 / 25) {
            flat_sim.step_n(25).expect("flat step");
            flat_max_lift_a =
                flat_max_lift_a.max(flat_sim.joint_position(1).unwrap_or(0.0) * 1.0e10);
        }
        assert!(
            flat_max_lift_a < 1.5,
            "flat (0° tilt) negative control must not undergo cam lift, got {flat_max_lift_a:.2} Å"
        );

        // Short full-atom 300 K MD check: locked C atoms on cam/backstop stay stationary while H vibrates!
        let topo = eutactic_phys::ForceFieldTopology::from_assembly(&out.assembly, &[]);
        let init_pos = out.assembly.posed_positions();
        let md_cfg = eutactic_phys::LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: 80.0,
            steps: 40,
            max_frames: 4,
            ..eutactic_phys::LangevinConfig::default()
        };
        let md_res = eutactic_phys::run_langevin_md_cpu(&topo, &init_pos, None, &md_cfg);
        let mut max_c_disp = 0.0_f64;
        let mut max_h_disp = 0.0_f64;
        for (i, atom) in out.assembly.atoms.iter().enumerate() {
            if atom.part_id == 0 {
                let d = (md_res.positions[i] - init_pos[i]).length();
                if atom.element == Element::C {
                    max_c_disp = max_c_disp.max(d);
                } else if atom.element == Element::H {
                    max_h_disp = max_h_disp.max(d);
                }
            }
        }
        assert!(
            max_c_disp < 1.0e-12,
            "carbon-locked backstop/cam C atoms must stay fixed in full-atom MD, got {max_c_disp:.3e} Å"
        );
        assert!(
            max_h_disp > 0.01,
            "surface H atoms on carbon-locked backstop/cam must vibrate thermally in full-atom MD, got {max_h_disp:.4} Å"
        );
    }
}

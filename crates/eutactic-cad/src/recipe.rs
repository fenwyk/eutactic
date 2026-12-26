//! M6 Declarative Assembly Recipe Schema, TOML/JSON Parser, Compiler, and Starter Templates.
//!
//! Enables authoring arbitrary multi-part crystal + chiral CNT + analytic CSG + heteroatomic
//! substitution + surface passivation + kinematic mate assemblies in clean, git-diffable
//! `.eutactic.toml` or `.eutactic.json` files without editing Rust source.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, Hybridization, ImportOptions, InlineBond, KinematicMate, MaterializeError,
    MillerPlane, Motif, MotifSite, PartMeta, Passivant, PassivationOptions, PassivationRegion,
    RigidTransform, StructureFormat, UnitCell, VolumeExpr, generate_cnt, import_structure_str,
    infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::recipe_expr::{ExprError, ScalarExpr, Vec3Expr, eval_vec3};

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
    /// Ordered list of covalent subassembly parts (crystals or carbon nanotubes).
    pub parts: Vec<RecipePart>,
    /// Optional kinematic degree-of-freedom mates referencing parts by `id`.
    #[serde(default)]
    pub mates: Vec<RecipeMate>,
    /// Optional base directory used to resolve relative `kind = "import"` structure paths.
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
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
    /// Optional regions whose atoms are pinned with `AtomFlags::FROZEN`.
    #[serde(default)]
    pub freeze_regions: Vec<RecipeVolume>,
    /// Optional regions whose exposed surface atoms are marked `AtomFlags::ACTIVE_SITE` (kept bare).
    #[serde(default)]
    pub active_site_regions: Vec<RecipeVolume>,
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
        /// Optional intrinsic XYZ Euler rotation of the crystal frame in degrees.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
        /// Optional world translation of the crystal frame in Ångströms.
        #[serde(default)]
        translation: Option<Vec3Expr>,
        /// Analytic bounding volume clipping the crystal.
        volume: Box<RecipeVolume>,
        /// Prune undercoordinated boundary stubs with fewer than this many bonds (default `2`; `0` disables).
        #[serde(default)]
        prune_stubs_min_bonds: Option<usize>,
    },
    /// Exact chiral `(n, m)` carbon (or heteroatomic) nanotube.
    Cnt {
        /// Chiral index `n` (integer >= 2).
        n: ScalarExpr,
        /// Chiral index `m` (integer >= 0).
        m: ScalarExpr,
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
    /// External atomic structure imported from `.xyz`, `.pdb`, NanoEngineer-1 `.mmp`, or LAMMPS `.data`.
    Import {
        /// Path to the structure file (resolved relative to the recipe file when non-absolute).
        path: String,
        /// Optional format override (`"xyz"`, `"pdb"`, `"mmp"`, or `"lammps"`). Auto-detected when omitted.
        #[serde(default)]
        format: Option<String>,
        /// Center the imported structure's bounding box at the origin before rotation/translation.
        #[serde(default)]
        center_at_origin: bool,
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
    /// Unbounded half-space `dot(p, normalize(normal)) <= offset`.
    HalfSpace {
        /// Outward normal `[nx, ny, nz]`.
        normal: Vec3Expr,
        /// Signed offset (`Å`).
        offset: ScalarExpr,
    },
    /// Boolean union of two or more sub-volumes.
    Union {
        /// Child volumes to unite.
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
    /// Leave bare as intentional active radical sites.
    Bare,
}

impl From<RecipePassivantKind> for Passivant {
    fn from(value: RecipePassivantKind) -> Self {
        match value {
            RecipePassivantKind::Hydrogen => Self::Hydrogen,
            RecipePassivantKind::Fluorine => Self::Fluorine,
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
        /// Plain-language mate name.
        name: String,
        /// Target part `id` slug.
        part: String,
    },
    /// Rotational joint (1 rotational DOF in degrees).
    Revolute {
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
    },
    /// Linear sliding joint (1 translational DOF in Ångströms).
    Prismatic {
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
    },
    /// Helical screw joint (1 coupled rotational+translational DOF).
    Helical {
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

    /// Returns the resolved flat parameter lookup map (`name -> value`).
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

/// Compiles and materializes a validated [`AssemblyRecipe`] into a full [`BuildOutput`]
/// (atoms, covalent bonds, passivation, kinematic mates, and Atomic DRC).
pub fn build_recipe(
    recipe: &AssemblyRecipe,
    host_budget: &BuildBudget,
) -> Result<BuildOutput, RecipeError> {
    recipe.validate_structure()?;
    let params = recipe.param_values();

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

    for (idx, part) in recipe.parts.iter().enumerate() {
        budget.check_cancelled()?;
        let pid = u16::try_from(idx).map_err(|_| {
            RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
        })?;
        part_id_lookup.insert(part.id.clone(), pid);

        let (mut part_atoms, material_summary, is_cnt, skip_default_passivation) = match &part
            .geometry
        {
            RecipeGeometry::Crystal {
                motif,
                align_miller_to_z,
                rotation_deg,
                translation,
                volume,
                prune_stubs_min_bonds,
            } => {
                let (core_motif, mat_label) = build_motif(motif, &params)?;
                let mut rot = DQuat::IDENTITY;
                if let Some([h, k, l]) = *align_miller_to_z
                    && let Some((normal, _)) = core_motif
                        .cell
                        .miller_plane_normal_and_d_spacing(MillerPlane { h, k, l })
                {
                    rot = DQuat::from_rotation_arc(normal, DVec3::Z);
                }
                if let Some(r_expr) = rotation_deg {
                    let r_deg = eval_vec3(r_expr, &params)?;
                    let extra = DQuat::from_euler(
                        EulerRot::XYZ,
                        r_deg.x.to_radians(),
                        r_deg.y.to_radians(),
                        r_deg.z.to_radians(),
                    );
                    rot = extra * rot;
                }
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                let frame = CrystalFrame {
                    motif: core_motif,
                    transform: RigidTransform {
                        translation: trans,
                        rotation: rot,
                    },
                };
                let vol_expr = build_volume(volume, &params)?;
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
                length,
                element,
                translation,
                rotation_deg,
            } => {
                let nv = n.eval(&params)?.round();
                let mv = m.eval(&params)?.round();
                if nv < 2.0 || mv < 0.0 || nv > 200.0 || mv > 200.0 {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': invalid CNT chiral indices ({nv}, {mv}).",
                        part.id
                    )));
                }
                let len_a = length.eval(&params)?;
                if len_a <= 1.0 {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': CNT length must exceed 1.0 Å (got {len_a}).",
                        part.id
                    )));
                }
                let n_u32 = nv as u32;
                let m_u32 = mv as u32;
                let mut spec = CntSpec::carbon(n_u32, m_u32, len_a);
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
                format,
                center_at_origin,
                rotation_deg,
                translation,
            } => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (
                        path,
                        format,
                        center_at_origin,
                        rotation_deg,
                        translation,
                        import_structure_str,
                        ImportOptions::default(),
                        StructureFormat::Xyz,
                    );
                    return Err(RecipeError::Validation(
                            "File-based 'import' parts require the desktop CLI or app (filesystem access is unavailable in WebAssembly)."
                                .to_string(),
                        ));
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
                    let text = std::fs::read_to_string(&resolved).map_err(|e| {
                        RecipeError::Validation(format!(
                            "Part '{}': could not read import file '{}': {e}",
                            part.id,
                            resolved.display()
                        ))
                    })?;
                    let format_override = match format.as_deref() {
                        None => None,
                        Some(s)
                            if s.eq_ignore_ascii_case("xyz")
                                || s.eq_ignore_ascii_case("extxyz") =>
                        {
                            Some(StructureFormat::Xyz)
                        }
                        Some(s)
                            if s.eq_ignore_ascii_case("pdb") || s.eq_ignore_ascii_case("ent") =>
                        {
                            Some(StructureFormat::Pdb)
                        }
                        Some(s) if s.eq_ignore_ascii_case("mmp") => {
                            Some(StructureFormat::NanoEngineerMmp)
                        }
                        Some(s)
                            if s.eq_ignore_ascii_case("lammps")
                                || s.eq_ignore_ascii_case("data")
                                || s.eq_ignore_ascii_case("lmpdata") =>
                        {
                            Some(StructureFormat::LammpsData)
                        }
                        Some(other) => {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': unknown import format '{other}' (expected xyz, pdb, mmp, or lammps).",
                                part.id
                            )));
                        }
                    };
                    let opts = ImportOptions {
                        format: format_override,
                        split_disconnected_parts: false,
                        center_at_origin: *center_at_origin,
                        ..ImportOptions::default()
                    };
                    let filename = resolved
                        .file_name()
                        .map(|f| f.to_string_lossy().to_string());
                    let (imported, summary) =
                        import_structure_str(&part.name, filename.as_deref(), &text, &opts)
                            .map_err(|e| {
                                RecipeError::Validation(format!(
                                    "Part '{}': failed to import '{}': {e}",
                                    part.id,
                                    resolved.display()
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
                    for a in &mut atoms {
                        a.part_id = pid;
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            let p = rot * a.position() + trans;
                            a.pos = [p.x, p.y, p.z];
                        }
                    }
                    (
                        atoms,
                        format!("Imported {}", summary.format.display_name()),
                        false,
                        part.passivation.is_none(),
                    )
                }
            }
        };

        // Apply substitutional heteroatomic chemistry before passivation so valence adjusts cleanly.
        for sub in &part.substitutions {
            let vol = build_volume(&sub.volume, &params)?;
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
            let vol = build_volume(active_vol_spec, &params)?;
            for atom in &mut part_atoms {
                if vol.contains(atom.position()) && atom.bond_count() < atom.target_valence() {
                    atom.flags = atom.flags.with(AtomFlags::ACTIVE_SITE);
                }
            }
        }

        // Apply freeze regions (or freeze entire part if `part.frozen && freeze_regions.is_empty()`).
        if !part.freeze_regions.is_empty() {
            for f_spec in &part.freeze_regions {
                let vol = build_volume(f_spec, &params)?;
                for atom in &mut part_atoms {
                    if vol.contains(atom.position()) {
                        atom.flags = atom.flags.with(AtomFlags::FROZEN);
                    }
                }
            }
        } else if part.frozen {
            for atom in &mut part_atoms {
                atom.flags = atom.flags.with(AtomFlags::FROZEN);
            }
        }

        // Passivate surface dangling bonds according to recipe options (skipped by default for imported files).
        let pass_opts = build_passivation_options(part.passivation.as_ref(), is_cnt, &params)?;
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

        // Propagate FROZEN flag to passivants bonded exclusively to frozen hosts.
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

        budget.check_count(asm.atoms.len() + part_atoms.len())?;
        append_atoms_with_offset(&mut asm.atoms, part_atoms);
        asm.parts.push(PartMeta {
            id: pid,
            name: part.name.clone(),
            material_summary: if skip_default_passivation {
                material_summary
            } else {
                format!(
                    "{material_summary} ({})",
                    pass_opts.default_passivant.display_name()
                )
            },
            visible: part.visible,
            frozen: part.frozen,
        });
    }

    // Build kinematic mates.
    for mate_spec in &recipe.mates {
        let mate = match mate_spec {
            RecipeMate::Fixed { name, part } => KinematicMate::Fixed {
                name: name.clone(),
                part_id: *part_id_lookup.get(part).ok_or_else(|| {
                    RecipeError::Validation(format!("Unknown mate part '{part}'."))
                })?,
            },
            RecipeMate::Revolute {
                name,
                part,
                axis_origin,
                axis_dir,
                angle_deg,
                min_deg,
                max_deg,
            } => KinematicMate::Revolute {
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
            RecipeMate::Prismatic {
                name,
                part,
                axis_dir,
                offset_angstrom,
                min_angstrom,
                max_angstrom,
            } => KinematicMate::Prismatic {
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
            RecipeMate::Helical {
                name,
                part,
                axis_origin,
                axis_dir,
                pitch_angstrom,
                turns,
                min_turns,
                max_turns,
            } => KinematicMate::Helical {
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
        };
        asm.mates.push(mate);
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

fn build_volume(
    spec: &RecipeVolume,
    params: &BTreeMap<String, f64>,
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
        RecipeVolume::HalfSpace { normal, offset } => Ok(VolumeExpr::half_space(
            eval_vec3(normal, params)?,
            offset.eval(params)?,
        )),
        RecipeVolume::Union { items } => {
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'union' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params)?;
            for item in iter {
                acc = acc.union(build_volume(item, params)?);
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
            let mut acc = build_volume(first, params)?;
            for item in iter {
                acc = acc.intersect(build_volume(item, params)?);
            }
            Ok(acc)
        }
        RecipeVolume::Subtract { base, cut } => {
            Ok(build_volume(base, params)?.difference(build_volume(cut, params)?))
        }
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
                inner: Box::new(build_volume(inner, params)?),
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
        regions.push(PassivationRegion {
            region: Some(build_volume(&r.volume, params)?),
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
}

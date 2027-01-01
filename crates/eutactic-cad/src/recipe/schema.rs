//! Declarative assembly recipe schema types, TOML/JSON serialization, and validation.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use eutactic_core::{ConcavePolicy, Element, Hybridization, MaterializeError, Passivant};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::recipe_expr::{ExprError, ScalarExpr, Vec3Expr, eval_locals};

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
    /// One subassembly part extracted from a built-in parametric preset builder, enabling
    /// compact, git-diffable recipes for complex heteroatomic or multi-part showcase presets
    /// with live sweepable `[params]` and per-part rigid transforms.
    PresetPart {
        /// Built-in preset CLI slug (e.g. `"heteroatomic-bearing"`, `"orthogonal-gears"`).
        preset: String,
        /// Zero-based part index inside the built-in preset assembly.
        part_index: usize,
        /// Optional scalar parameter overrides evaluated from `[params]` / `[locals]`.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        preset_params: BTreeMap<String, ScalarExpr>,
        /// Optional discrete option overrides (e.g. `passivant = "hydrogen"`, `oxygen_stripes = "true"`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        preset_options: BTreeMap<String, String>,
        /// Optional intrinsic XYZ Euler rotation in degrees applied on top of the preset part.
        #[serde(default)]
        rotation_deg: Option<Vec3Expr>,
        /// Optional world translation in Ångströms applied on top of the preset part.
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
    /// Diamond-cubic germanium (`Fd-3m`, default `a = 5.658 Å`).
    Germanium {
        /// Optional lattice constant override (`Å`).
        #[serde(default)]
        a: Option<ScalarExpr>,
    },
    /// Hexagonal boron nitride (`h-BN`, `P6_3/mmc`, `sp2` layered).
    HexagonalBn,
    /// Bernal AB-stacked graphite (`P6_3/mmc`, `sp2` layered carbon).
    Graphite,
    /// Wurtzite hexagonal silicon carbide (`2H-SiC`, `P6_3mc`).
    Sic2h,
    /// Trigonal α-Quartz (`SiO₂`, `P3_1 2 1`).
    AlphaQuartz,
    /// Orthorhombic black phosphorus (`Cmce`, puckered 2D P).
    BlackPhosphorus,
    /// Periodic crystal motif loaded directly from a Crystallographic Information File (`.cif`).
    Cif {
        /// Path to the `.cif` file on disk.
        path: String,
        /// Optional display name override.
        #[serde(default)]
        name: Option<String>,
    },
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

impl RecipeMotif {
    /// Converts any materialized [`eutactic_core::Motif`] (e.g. from CIF import or the visual
    /// Unit-Cell Editor) into a portable, self-contained [`RecipeMotif::Custom`].
    #[must_use]
    pub fn from_motif(motif: &eutactic_core::Motif) -> Self {
        let c = motif.cell;
        let is_ortho = (c.alpha_deg - 90.0).abs() < 1e-6
            && (c.beta_deg - 90.0).abs() < 1e-6
            && (c.gamma_deg - 90.0).abs() < 1e-6;
        Self::Custom {
            name: motif.name.clone(),
            abc: [
                ScalarExpr::Literal(c.a),
                ScalarExpr::Literal(c.b),
                ScalarExpr::Literal(c.c),
            ],
            angles_deg: (!is_ortho).then_some([
                ScalarExpr::Literal(c.alpha_deg),
                ScalarExpr::Literal(c.beta_deg),
                ScalarExpr::Literal(c.gamma_deg),
            ]),
            sites: motif
                .sites
                .iter()
                .map(|s| RecipeMotifSite {
                    element: s.element,
                    frac: [
                        ScalarExpr::Literal(s.frac.x),
                        ScalarExpr::Literal(s.frac.y),
                        ScalarExpr::Literal(s.frac.z),
                    ],
                    hybridization: Some(s.hybridization),
                })
                .collect(),
        }
    }

    /// Resolves this motif using literal parameters (for standalone Shape Fill and atom estimates).
    pub fn to_static_motif(&self) -> Result<(eutactic_core::Motif, String), String> {
        let lit_or = |e: &Option<ScalarExpr>, default: f64| -> f64 {
            e.as_ref()
                .and_then(|s| match s {
                    ScalarExpr::Literal(v) => Some(*v),
                    _ => None,
                })
                .unwrap_or(default)
        };
        let lit_vec3 = |v: &Vec3Expr| -> glam::DVec3 {
            let x = match v[0] {
                ScalarExpr::Literal(f) => f,
                _ => 0.0,
            };
            let y = match v[1] {
                ScalarExpr::Literal(f) => f,
                _ => 0.0,
            };
            let z = match v[2] {
                ScalarExpr::Literal(f) => f,
                _ => 0.0,
            };
            glam::DVec3::new(x, y, z)
        };
        match self {
            Self::CubicDiamond { a } => Ok((
                eutactic_core::Motif::cubic_diamond(lit_or(a, 3.567)),
                "Cubic Diamond".to_string(),
            )),
            Self::Silicon { a } => {
                let mut m = eutactic_core::Motif::silicon();
                if a.is_some() {
                    m.cell = eutactic_core::UnitCell::cubic(lit_or(a, 5.431));
                }
                Ok((m, "Silicon".to_string()))
            }
            Self::Sic3c { a } => {
                let mut m = eutactic_core::Motif::sic_3c();
                if a.is_some() {
                    m.cell = eutactic_core::UnitCell::cubic(lit_or(a, 4.3596));
                }
                Ok((m, "3C-SiC".to_string()))
            }
            Self::Lonsdaleite => Ok((
                eutactic_core::Motif::lonsdaleite(),
                "Lonsdaleite".to_string(),
            )),
            Self::Germanium { a } => {
                let mut m = eutactic_core::Motif::germanium();
                if a.is_some() {
                    m.cell = eutactic_core::UnitCell::cubic(lit_or(a, 5.658));
                }
                Ok((m, "Germanium (Ge)".to_string()))
            }
            Self::HexagonalBn => Ok((
                eutactic_core::Motif::hexagonal_bn(),
                "Hexagonal BN (h-BN)".to_string(),
            )),
            Self::Graphite => Ok((eutactic_core::Motif::graphite(), "Graphite".to_string())),
            Self::Sic2h => Ok((eutactic_core::Motif::sic_2h(), "2H-SiC".to_string())),
            Self::AlphaQuartz => Ok((
                eutactic_core::Motif::alpha_quartz(),
                "Alpha-Quartz (SiO2)".to_string(),
            )),
            Self::BlackPhosphorus => Ok((
                eutactic_core::Motif::black_phosphorus(),
                "Black Phosphorus".to_string(),
            )),
            Self::Cif { path, name } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let text = std::fs::read_to_string(path)
                        .map_err(|e| format!("Failed to read CIF motif '{path}': {e}"))?;
                    let fallback = std::path::Path::new(path)
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "CIF Crystal".to_string());
                    let title = name.as_deref().unwrap_or(&fallback);
                    let info =
                        eutactic_core::import_cif_motif(title, &text).map_err(|e| e.to_string())?;
                    let label = info.motif.name.clone();
                    Ok((info.motif, label))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, name);
                    Err("File-path CIF motifs are desktop-only; import the .cif in the Unit-Cell Editor to embed it portably.".to_string())
                }
            }
            Self::Custom {
                name,
                abc,
                angles_deg,
                sites,
            } => {
                let lens = lit_vec3(abc);
                let ang = angles_deg
                    .as_ref()
                    .map(lit_vec3)
                    .unwrap_or(glam::DVec3::splat(90.0));
                let motif = eutactic_core::Motif {
                    name: name.clone(),
                    cell: eutactic_core::UnitCell {
                        a: lens.x,
                        b: lens.y,
                        c: lens.z,
                        alpha_deg: ang.x,
                        beta_deg: ang.y,
                        gamma_deg: ang.z,
                    },
                    sites: sites
                        .iter()
                        .map(|s| eutactic_core::MotifSite {
                            element: s.element,
                            frac: lit_vec3(&s.frac),
                            hybridization: s.hybridization.unwrap_or(Hybridization::Sp3),
                        })
                        .collect(),
                };
                motif.validate()?;
                Ok((motif, name.clone()))
            }
        }
    }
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

    pub(super) fn validate_structure(&self) -> Result<(), RecipeError> {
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
            if let RecipeGeometry::PresetPart { preset, .. } = &part.geometry
                && crate::presets::PresetKind::from_cli_slug(preset).is_none()
            {
                return Err(RecipeError::Validation(format!(
                    "Part '{}' references unknown built-in preset '{}'.",
                    part.id, preset
                )));
            }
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

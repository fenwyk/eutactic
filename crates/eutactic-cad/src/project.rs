//! Phase 4 Unified `.eutactic` Project Bundle (`Save Project…` / `Open Project…`).
//!
//! Captures the complete workbench session — declarative recipe (`.eutactic.toml`), direct atomic
//! overrides & 3D calipers (`edits.json`), live-verified reactive `MotifCache` (`motif_cache.json`),
//! and camera pose, bookmarks, cutaways, lens, overlays & active mode (`view.json`) — in both
//! git-diffable directory bundles and single-file portable `.eutactic` JSON archives.

use std::path::Path;

use eutactic_core::{
    Assembly, BuildBudget, DrcConfig, NamedSelectionSet, PassivationStats, run_drc,
};
use eutactic_phys::{MachineSpec, MotifCache};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::presets::{BuildOutput, PresetParams, build_preset, default_machine_spec_for_preset};
use crate::recipe::{AssemblyRecipe, RecipeFormat, build_recipe, compile_recipe_machine};

/// Current `.eutactic` project bundle schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Errors returned while saving or loading a [`ProjectBundle`].
#[derive(Debug, Error)]
pub enum ProjectError {
    /// Filesystem I/O failure.
    #[error("Project file I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or deserialization failure.
    #[error("Project JSON codec error: {0}")]
    Json(#[from] serde_json::Error),
    /// Unsupported schema version or missing required bundle files.
    #[error("Invalid project bundle: {0}")]
    Invalid(String),
}

/// Named 3D camera bookmark saved inside [`ProjectViewState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraBookmark {
    /// Plain-language bookmark label (e.g. `"Bearing Cutaway"`, `"Tool-Tip Close-Up"`).
    pub name: String,
    /// Camera focal target in Ångströms.
    pub target: [f32; 3],
    /// Horizontal yaw angle in radians.
    pub yaw: f32,
    /// Vertical pitch angle in radians.
    pub pitch: f32,
    /// Distance from target in Ångströms.
    pub distance: f32,
}

/// Interpolation curve used along a keyframed 3D camera rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraRailInterpolation {
    /// Centripetal Catmull–Rom spline (`α = 0.5`) — smooth continuous velocity through keyframes.
    #[default]
    CatmullRom,
    /// Per-segment cubic smoothstep (`3t² − 2t³`) — eases in and out at every keyframe.
    EaseInOut,
    /// Constant-rate linear interpolation between keyframes (in unwrapped yaw & log-distance).
    Linear,
}

impl CameraRailInterpolation {
    /// Segmented-control index (`0` = Smooth Spline, `1` = Ease Each, `2` = Linear).
    #[must_use]
    pub const fn to_index(self) -> usize {
        match self {
            Self::CatmullRom => 0,
            Self::EaseInOut => 1,
            Self::Linear => 2,
        }
    }

    /// Reconstructs the interpolation curve from a segmented-control index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::EaseInOut,
            2 => Self::Linear,
            _ => Self::CatmullRom,
        }
    }

    /// Plain-language UI display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::CatmullRom => "Smooth Spline",
            Self::EaseInOut => "Ease Each",
            Self::Linear => "Linear",
        }
    }
}

/// Single 3D camera pose keyframe along a [`CameraRail`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframe {
    /// Plain-language keyframe label (e.g. `"Establishing"`, `"Bore Close-Up"`).
    pub name: String,
    /// Camera focal target in Ångströms.
    pub target: [f32; 3],
    /// Horizontal yaw angle in radians.
    pub yaw: f32,
    /// Vertical pitch angle in radians (`-1.52..=1.52`).
    pub pitch: f32,
    /// Distance from target in Ångströms.
    pub distance: f32,
    /// Relative duration weight for the segment leaving this keyframe (default `1.0`).
    #[serde(default = "default_one")]
    pub duration_weight: f32,
}

impl From<&CameraBookmark> for CameraKeyframe {
    fn from(bm: &CameraBookmark) -> Self {
        Self {
            name: bm.name.clone(),
            target: bm.target,
            yaw: bm.yaw,
            pitch: bm.pitch,
            distance: bm.distance,
            duration_weight: 1.0,
        }
    }
}

/// Multi-keyframe 3D camera path persisted inside `.eutactic` bundles and JSON camera-rail files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraRail {
    /// Ordered camera poses along the rail (`>= 2` keyframes required for playback/capture).
    #[serde(default)]
    pub keyframes: Vec<CameraKeyframe>,
    /// Curve interpolation mode between keyframes.
    #[serde(default)]
    pub interpolation: CameraRailInterpolation,
    /// Connect the last keyframe smoothly back to the first keyframe for seamless loops.
    #[serde(default)]
    pub closed_loop: bool,
    /// Apply gentle ease-in/ease-out at the start and end of open (non-looping) rails.
    #[serde(default = "default_true")]
    pub ease_ends: bool,
}

impl Default for CameraRail {
    fn default() -> Self {
        Self {
            keyframes: Vec::new(),
            interpolation: CameraRailInterpolation::CatmullRom,
            closed_loop: false,
            ease_ends: true,
        }
    }
}

impl CameraRail {
    /// Returns `true` when the rail contains at least 2 keyframes and can interpolate a path.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.keyframes.len() >= 2
    }

    /// Serializes this camera rail to pretty-printed JSON (for `--camera-rail` CLI reuse).
    pub fn to_json_string(&self) -> Result<String, ProjectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses a [`CameraRail`] from JSON text.
    pub fn from_json_str(json: &str) -> Result<Self, ProjectError> {
        let rail: Self = serde_json::from_str(json)?;
        Ok(rail)
    }
}

/// Persisted 3D viewport state, cutaways, active workflow mode, and camera bookmarks (`view.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectViewState {
    /// Active workflow mode slug (`"design"`, `"place"`, `"simulate"`, `"factory"`).
    #[serde(default = "default_mode_slug")]
    pub workbench_mode: String,
    /// Camera focal target in Ångströms.
    #[serde(default)]
    pub camera_target: [f32; 3],
    /// Horizontal yaw in radians.
    #[serde(default = "default_yaw")]
    pub camera_yaw: f32,
    /// Vertical pitch in radians.
    #[serde(default = "default_pitch")]
    pub camera_pitch: f32,
    /// Camera orbit distance in Ångströms.
    #[serde(default = "default_distance")]
    pub camera_distance: f32,
    /// Saved camera bookmarks.
    #[serde(default)]
    pub bookmarks: Vec<CameraBookmark>,
    /// Optional multi-keyframe camera rail for `F9` studio video capture.
    #[serde(default)]
    pub camera_rail: CameraRail,
    /// X/Y/Z cutaway plane fractions `[0.05, 1.0]`.
    #[serde(default = "default_slices")]
    pub slices: [f32; 3],
    /// Whether cutaways slice only frozen housing parts.
    #[serde(default)]
    pub cut_housing_only: bool,
    /// Whether surface hydrogen passivants are hidden.
    #[serde(default)]
    pub hide_hydrogens: bool,
    /// Active render style index (`0` = Space-Filling, `1` = Ball & Stick, `2` = Covalent Lattice).
    #[serde(default)]
    pub render_style_idx: usize,
    /// Active diagnostic lens index (`0` = Element CPK, `1` = Atomic DRC, etc.).
    #[serde(default)]
    pub lens_idx: usize,
    /// Physics overlay toggle: Bearing Clearance Glow.
    #[serde(default)]
    pub overlay_bearing_clearance: bool,
    /// Physics overlay toggle: Joint Drive Indicators.
    #[serde(default = "default_true")]
    pub overlay_joint_drives: bool,
    /// Physics overlay toggle: Reactive Event Markers.
    #[serde(default = "default_true")]
    pub overlay_reactive_events: bool,
}

fn default_mode_slug() -> String {
    "design".to_string()
}

const fn default_yaw() -> f32 {
    0.65
}

const fn default_pitch() -> f32 {
    0.42
}

const fn default_distance() -> f32 {
    78.0
}

const fn default_slices() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

const fn default_true() -> bool {
    true
}

const fn default_one() -> f32 {
    1.0
}

impl Default for ProjectViewState {
    fn default() -> Self {
        Self {
            workbench_mode: default_mode_slug(),
            camera_target: [0.0, 0.0, 0.0],
            camera_yaw: default_yaw(),
            camera_pitch: default_pitch(),
            camera_distance: default_distance(),
            bookmarks: Vec::new(),
            camera_rail: CameraRail::default(),
            slices: default_slices(),
            cut_housing_only: false,
            hide_hydrogens: false,
            render_style_idx: 0,
            lens_idx: 0,
            overlay_bearing_clearance: false,
            overlay_joint_drives: true,
            overlay_reactive_events: true,
        }
    }
}

/// Persisted atom-level edits, caliper selections, and optional exact structure snapshot (`edits.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProjectEdits {
    /// Ordered 3D caliper atom selection (`0..=4` atom indices).
    #[serde(default)]
    pub caliper_atoms: Vec<usize>,
    /// Currently selected subassembly part ID.
    #[serde(default)]
    pub selected_part: Option<u16>,
    /// Named atom selections bookmarked for `@name` composable queries.
    #[serde(default)]
    pub named_selections: Vec<NamedSelectionSet>,
    /// User-imported or authored custom periodic crystal motifs (`UnitCell` + fractional basis sites).
    #[serde(default)]
    pub custom_motifs: Vec<eutactic_core::Motif>,
    /// Active kinematic mate index.
    #[serde(default)]
    pub active_mate_idx: usize,
    /// Whether the saved assembly contains direct atom-level edits or imported geometry beyond the recipe/preset.
    #[serde(default)]
    pub has_direct_overrides: bool,
    /// Optional exact materialized [`Assembly`] snapshot preserving direct atomic edits or external imports.
    #[serde(default)]
    pub assembly_override: Option<Assembly>,
}

/// Complete portable `.eutactic` project workspace bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectBundle {
    /// Bundle schema version (must equal [`PROJECT_SCHEMA_VERSION`] = `1`).
    #[serde(default = "default_project_schema")]
    pub schema_version: u32,
    /// Plain-language project title.
    pub name: String,
    /// Optional declarative `.eutactic.toml` source (`assembly.eutactic.toml`).
    #[serde(default)]
    pub recipe_toml: Option<String>,
    /// Optional built-in preset parameters when the project originated from a parametric preset.
    #[serde(default)]
    pub preset_params: Option<PresetParams>,
    /// Direct atom-level overrides, caliper chain, and active selections (`edits.json`).
    #[serde(default)]
    pub edits: ProjectEdits,
    /// Verified reactive chemistry motif cache (`motif_cache.json`).
    #[serde(default)]
    pub motif_cache: MotifCache,
    /// Camera pose, bookmarks, cutaways, lens, physics overlays, and active mode (`view.json`).
    #[serde(default)]
    pub view: ProjectViewState,
}

const fn default_project_schema() -> u32 {
    PROJECT_SCHEMA_VERSION
}

#[derive(Debug, Serialize, Deserialize)]
struct BundleManifest {
    schema_version: u32,
    name: String,
    has_recipe: bool,
    preset_params: Option<PresetParams>,
}

impl ProjectBundle {
    /// Serializes this project bundle into a single portable pretty-printed JSON string
    /// (`.eutactic` / `.eutactic.json`, ideal for single-file desktop save or `wasm32` download).
    pub fn to_json_string(&self) -> Result<String, ProjectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses a single-file `.eutactic` JSON project bundle string.
    pub fn from_json_str(text: &str) -> Result<Self, ProjectError> {
        let bundle: Self = serde_json::from_str(text)?;
        if bundle.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(ProjectError::Invalid(format!(
                "Unsupported project schema version {} (expected {PROJECT_SCHEMA_VERSION}).",
                bundle.schema_version
            )));
        }
        Ok(bundle)
    }

    /// Writes this project as a git-diffable `.eutactic/` directory bundle containing
    /// `manifest.json`, `assembly.eutactic.toml` (if present), `edits.json`, `motif_cache.json`,
    /// and `view.json`.
    pub fn write_dir(&self, dir: &Path) -> Result<(), ProjectError> {
        std::fs::create_dir_all(dir)?;
        let manifest = BundleManifest {
            schema_version: self.schema_version,
            name: self.name.clone(),
            has_recipe: self.recipe_toml.is_some(),
            preset_params: self.preset_params,
        };
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        if let Some(ref toml) = self.recipe_toml {
            std::fs::write(dir.join("assembly.eutactic.toml"), toml)?;
        }
        std::fs::write(
            dir.join("edits.json"),
            serde_json::to_string_pretty(&self.edits)?,
        )?;
        std::fs::write(
            dir.join("motif_cache.json"),
            serde_json::to_string_pretty(&self.motif_cache)?,
        )?;
        std::fs::write(
            dir.join("view.json"),
            serde_json::to_string_pretty(&self.view)?,
        )?;
        Ok(())
    }

    /// Reads a `.eutactic` project from either a single-file `.eutactic` JSON archive or a
    /// `.eutactic/` directory bundle.
    pub fn read_path(path: &Path) -> Result<Self, ProjectError> {
        if path.is_dir() {
            let manifest_txt = std::fs::read_to_string(path.join("manifest.json"))?;
            let manifest: BundleManifest = serde_json::from_str(&manifest_txt)?;
            if manifest.schema_version != PROJECT_SCHEMA_VERSION {
                return Err(ProjectError::Invalid(format!(
                    "Unsupported project schema version {} (expected {PROJECT_SCHEMA_VERSION}).",
                    manifest.schema_version
                )));
            }
            let recipe_path = path.join("assembly.eutactic.toml");
            let recipe_toml = if recipe_path.exists() {
                Some(std::fs::read_to_string(recipe_path)?)
            } else {
                None
            };
            let edits_path = path.join("edits.json");
            let edits = if edits_path.exists() {
                serde_json::from_str(&std::fs::read_to_string(edits_path)?)?
            } else {
                ProjectEdits::default()
            };
            let cache_path = path.join("motif_cache.json");
            let motif_cache = if cache_path.exists() {
                serde_json::from_str(&std::fs::read_to_string(cache_path)?)?
            } else {
                MotifCache::new()
            };
            let view_path = path.join("view.json");
            let view = if view_path.exists() {
                serde_json::from_str(&std::fs::read_to_string(view_path)?)?
            } else {
                ProjectViewState::default()
            };
            Ok(Self {
                schema_version: manifest.schema_version,
                name: manifest.name,
                recipe_toml,
                preset_params: manifest.preset_params,
                edits,
                motif_cache,
                view,
            })
        } else {
            let text = std::fs::read_to_string(path)?;
            Self::from_json_str(&text)
        }
    }

    /// Compiles or hydrates this project bundle into a [`BuildOutput`], optional [`AssemblyRecipe`],
    /// and calibrated [`MachineSpec`], honoring any CLI `--set` parameter overrides when a recipe
    /// is present.
    pub fn compile_assembly(
        &self,
        overrides: &[(String, f64)],
        budget: &BuildBudget,
    ) -> Result<(BuildOutput, Option<AssemblyRecipe>, MachineSpec), ProjectError> {
        if let Some(ref toml_src) = self.recipe_toml {
            let mut recipe = AssemblyRecipe::parse_str(toml_src, Some(RecipeFormat::Toml))
                .map_err(|e| ProjectError::Invalid(format!("Invalid project recipe: {e}")))?;
            if !overrides.is_empty() {
                recipe
                    .apply_param_overrides(overrides)
                    .map_err(|e| ProjectError::Invalid(e.to_string()))?;
            }
            let built = if overrides.is_empty()
                && let Some(ref asm_override) = self.edits.assembly_override
            {
                let drc = run_drc(asm_override, &DrcConfig::default());
                BuildOutput {
                    assembly: asm_override.clone(),
                    drc,
                    passivation: PassivationStats::default(),
                }
            } else {
                build_recipe(&recipe, budget).map_err(|e| {
                    ProjectError::Invalid(format!("Failed to build project recipe: {e}"))
                })?
            };
            let spec = compile_recipe_machine(&recipe)
                .ok()
                .flatten()
                .unwrap_or_else(|| MachineSpec::from_assembly_mates(&built.assembly));
            Ok((built, Some(recipe), spec))
        } else if let Some(ref asm_override) = self.edits.assembly_override {
            let drc = run_drc(asm_override, &DrcConfig::default());
            let spec = self.preset_params.map_or_else(
                || MachineSpec::from_assembly_mates(asm_override),
                |p| default_machine_spec_for_preset(&p, asm_override),
            );
            Ok((
                BuildOutput {
                    assembly: asm_override.clone(),
                    drc,
                    passivation: PassivationStats::default(),
                },
                None,
                spec,
            ))
        } else if let Some(p) = self.preset_params {
            let built = build_preset(&p, budget).map_err(|e| {
                ProjectError::Invalid(format!("Failed to build project preset: {e}"))
            })?;
            let spec = default_machine_spec_for_preset(&p, &built.assembly);
            let recipe = crate::recipe_builder::preset_to_editable_recipe(&p);
            Ok((built, Some(recipe), spec))
        } else {
            Err(ProjectError::Invalid(
                "Project bundle contains neither a recipe, preset, nor assembly snapshot."
                    .to_string(),
            ))
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::recipe::RecipeTemplate;

    #[test]
    fn project_bundle_round_trips_both_single_file_and_directory_bundle() {
        let bundle = ProjectBundle {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "Bearing Review Project".to_string(),
            recipe_toml: Some(RecipeTemplate::SleeveBearing.toml_source().to_string()),
            preset_params: None,
            edits: ProjectEdits {
                caliper_atoms: vec![12, 48],
                selected_part: Some(1),
                named_selections: vec![NamedSelectionSet {
                    name: "bore_rim".to_string(),
                    query: Some("element:F and part:rotor".to_string()),
                    atom_indices: vec![12, 48, 96],
                }],
                custom_motifs: vec![eutactic_core::Motif::hexagonal_bn()],
                active_mate_idx: 0,
                has_direct_overrides: false,
                assembly_override: None,
            },
            motif_cache: MotifCache::new(),
            view: ProjectViewState {
                workbench_mode: "simulate".to_string(),
                camera_target: [1.0, 2.0, 3.0],
                camera_yaw: 1.25,
                camera_pitch: 0.35,
                camera_distance: 64.0,
                bookmarks: vec![CameraBookmark {
                    name: "Bore Cutaway".to_string(),
                    target: [0.0, 0.0, 4.0],
                    yaw: 0.5,
                    pitch: 0.2,
                    distance: 42.0,
                }],
                camera_rail: CameraRail {
                    keyframes: vec![
                        CameraKeyframe {
                            name: "Wide".to_string(),
                            target: [0.0, 0.0, 0.0],
                            yaw: 0.4,
                            pitch: 0.3,
                            distance: 82.0,
                            duration_weight: 1.0,
                        },
                        CameraKeyframe {
                            name: "Close-Up".to_string(),
                            target: [0.0, 0.0, 4.0],
                            yaw: 1.2,
                            pitch: 0.15,
                            distance: 28.0,
                            duration_weight: 1.0,
                        },
                    ],
                    interpolation: CameraRailInterpolation::CatmullRom,
                    closed_loop: true,
                    ease_ends: false,
                },
                slices: [0.55, 1.0, 1.0],
                cut_housing_only: true,
                hide_hydrogens: false,
                render_style_idx: 1,
                lens_idx: 2,
                overlay_bearing_clearance: true,
                overlay_joint_drives: true,
                overlay_reactive_events: true,
            },
        };

        // 1. Single-file JSON round-trip.
        let json = bundle.to_json_string().expect("serialize");
        let parsed = ProjectBundle::from_json_str(&json).expect("parse");
        assert_eq!(parsed.name, bundle.name);
        assert_eq!(parsed.edits.caliper_atoms, vec![12, 48]);
        assert_eq!(parsed.edits.named_selections.len(), 1);
        assert_eq!(parsed.edits.named_selections[0].name, "bore_rim");
        assert_eq!(
            parsed.edits.named_selections[0].atom_indices,
            vec![12, 48, 96]
        );
        assert_eq!(parsed.edits.custom_motifs.len(), 1);
        assert_eq!(parsed.edits.custom_motifs[0].formula(), "B2 N2");
        assert_eq!(parsed.view.workbench_mode, "simulate");
        assert_eq!(parsed.view.bookmarks.len(), 1);
        assert_eq!(parsed.view.camera_rail.keyframes.len(), 2);
        assert!(parsed.view.camera_rail.closed_loop);
        assert!(parsed.view.overlay_bearing_clearance);

        // 2. Directory bundle round-trip.
        let dir = std::env::temp_dir().join("eutactic_p4_project_bundle_test");
        let _ = std::fs::remove_dir_all(&dir);
        bundle.write_dir(&dir).expect("write dir");
        assert!(dir.join("assembly.eutactic.toml").exists());
        assert!(dir.join("edits.json").exists());
        assert!(dir.join("motif_cache.json").exists());
        assert!(dir.join("view.json").exists());
        let loaded = ProjectBundle::read_path(&dir).expect("read dir");
        assert_eq!(loaded.name, bundle.name);
        assert_eq!(loaded.view.slices, [0.55, 1.0, 1.0]);
        assert!(loaded.recipe_toml.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Shared application state and reactive UI signals for `eutactic-app`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use eutactic_cad::EngineeringReportConfig;
use eutactic_cad::{
    AssemblyRecipe, BuildOutput, CameraBookmark, EditablePartGeometry, FactoryTarget,
    FactoryTargetKind, NewMachineTemplate, PartInspectorSnapshot, PresetKind, PresetParams,
    ProjectBundle, ProjectEdits, ProjectViewState, ReactiveArmScale, ReactiveScenario,
    RecipeFormat, RecipeMotif, RecipePassivantKind, StewartWorkstationParams, VisualBooleanOp,
    VisualDopingPreset, VisualMateKind, VisualMateOptions, VisualPartTemplate, VisualSurfaceZone,
    build_new_machine_recipe, build_preset, compute_coaxial_auto_align_with_options,
    preset_has_exact_recipe, preset_to_editable_recipe, recipe_add_imported_part_with_content,
    recipe_add_mate_with_options, recipe_add_part_with_reference, recipe_add_passivation_region,
    recipe_add_substitution, recipe_apply_boolean, recipe_delete_part, recipe_duplicate_part,
    recipe_inspect_part, recipe_link_concentric_clearance, recipe_remove_csg_feature,
    recipe_remove_mate, recipe_remove_passivation_region, recipe_remove_substitution,
    recipe_rotate_part, recipe_scale_assembly, recipe_set_part_miller_align,
    recipe_set_part_polar_array, recipe_set_part_transform, recipe_subtract_crystal_parts,
    recipe_translate_part, recipe_update_part_geometry, recipe_update_part_material,
    recipe_weld_crystal_parts,
};
use eutactic_core::{
    Assembly, AtomFlags, AtomicCamPlan, AtomicEditOp, AtomicEditSummary, BondDiff, BuildBudget,
    CamPreflightReport, CamStepOp, CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, DfmBuildMode,
    DfmConfig, DfmReport, DrcConfig, DrcReport, DynamicBond, Element, ImportOptions, ImportSummary,
    KinematicMate, MateCoupling, MechanosyntheticOp, MotifGraftOptions, NanomechMotif, PartMeta,
    PartPairClearance, PassivationStats, SiteApproachCone, SweptDrcFinding, SweptDrcReport,
    TooltipKind, TooltipRack, apply_atomic_edit, apply_cam_step,
    auto_align_assembly_to_build_plate, diff_dynamic_bonds, evaluate_site_approach,
    extract_part_assembly, find_diamond_100_epitaxial_pairs, graft_nanomech_motif,
    import_structure_str, infer_dynamic_bonds, preflight_cam_target, resolve_dimer_partner,
    resolve_mechanosynthetic_target, run_atomic_dfm, run_drc,
};
use eutactic_phys::{
    BoundarySpringCalibration, DisplacerStepReport, EnergyBreakdown, FactoryExecutionReport,
    FireConfig, ForceFieldTopology, GpuFireSolver, LammpsExportOptions, LammpsPotential,
    LangevinConfig, LocalPatchConfig, LocalPatchDisplacer, MechanosynthConfig,
    MechanosynthStrokeReport, MotifCache, PartStiffnessReport, PmfCurve, ReactiveBackendKind,
    ReactiveRunReport, RelaxedComparisonReport, StewartPose, StiffnessProbeConfig, Trajectory,
    TwoScaleDeltaPotential, apply_relaxed_positions, compare_relaxed_structure, evaluate_forces,
    evaluate_forces_with_two_scale_delta, md_drives_from_assembly_mates_with_options,
    measure_part_rotation_deg, settle_local_patch_with_warmstart, solve_stewart_mechanics,
};
use glam::{DQuat, DVec3, Mat4, Quat, Vec3};
use lumina::Signal;
use lumina_ui::widgets::{
    CodeEditorState, ColorSwatchState, NumberInputState, ScrollController, SelectState,
    TextFieldState, ToastHost,
};
use serde::{Deserialize, Serialize};
use web_time::{Duration, Instant};

use crate::freehand_author::FreehandAuthorState;
use crate::preferences::{
    FrameRateLimit, MateGizmoMode, SizePreset, ThemeChoice, UserPreferences, WorkspaceProfile,
};
use crate::recipe_editor::{RecipeCompileStatus, install_toml_highlighter};
use crate::renderer::{
    ApproachConeOverlay, AtomicRenderer, ChemistryZoneOverlay, ClosestPairOverlay,
    DriveOverlayKind, JointDriveOverlay, RenderStyle, SceneDiagnostics, TransformGizmoAxis,
    TransformGizmoMode, TransformGizmoOverlay, ViewportLens, ViewportSettings,
};
use crate::theme::{DEFAULT_ACCENT_COLOR, format_hex_color, parse_hex_color};
use crate::worker::{BuildWorker, DesignSweepReport, WorkerPayload};

/// Anchor / freeze state for a part in the 3D viewport and full-atomistic MD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartAnchorMode {
    /// Part is fully mobile.
    Free,
    /// Entire part (all atoms) is rigidly anchored (`AtomFlags::FROZEN`).
    AllAtoms,
    /// Carbon skeleton (`Element::C`) is locked while surface passivants (`H`/`F`/`Cl`) stay
    /// thermally mobile in full-atomistic MD.
    CarbonBackboneOnly,
}

/// Top-level studio workflow mode surfaced in the toolbar mode switcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WorkbenchMode {
    /// Parametric CAD authoring, Atomic DRC, DFM, PMF, Trajectory, Reactive Sub-Box, and Recipe Editor.
    #[default]
    Design,
    /// Interactive live reactive mechanosynthetic placement (`Build / Place`, M10).
    Place,
    /// Live 60 fps coupled BAOAB multibody machine co-simulator (`Machine Sim`, M11).
    Simulate,
    /// Layer-by-layer Atomic CAM & live-verified motif-cached additive nanofactory (`Factory`, M12).
    Factory,
}

impl WorkbenchMode {
    /// All workbench modes in toolbar order.
    pub const ALL: [Self; 4] = [Self::Design, Self::Place, Self::Simulate, Self::Factory];

    /// Short plain-language label for the top toolbar switcher.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Design => "Design",
            Self::Place => "Place",
            Self::Simulate => "Simulate",
            Self::Factory => "Factory",
        }
    }

    /// Plain-language tooltip explaining what this workflow mode does.
    #[must_use]
    pub const fn tooltip(self) -> &'static str {
        match self {
            Self::Design => {
                "Design parts, inspect clearances, run energy relaxation, and edit recipes"
            }
            Self::Place => "Run step-by-step reactive mechanosynthesis with live tool-tips",
            Self::Simulate => "Simulate coupled multi-part nanomachines live with atomic contact",
            Self::Factory => "Compile and simulate layer-by-layer additive nanofactory builds",
        }
    }

    /// Stable widget key for layout tests and Lumina DevTools automation.
    #[must_use]
    pub const fn widget_key(self) -> &'static str {
        match self {
            Self::Design => "workbench-mode-switcher-0",
            Self::Place => "workbench-mode-switcher-1",
            Self::Simulate => "workbench-mode-switcher-2",
            Self::Factory => "workbench-mode-switcher-3",
        }
    }

    /// Vector SVG icon paired with this workflow mode in the toolbar switcher.
    #[must_use]
    pub const fn icon(self) -> lumina_ui::widgets::IconSource {
        match self {
            Self::Design => crate::icons::EMBLEM,
            Self::Place => crate::icons::ATOM_PLACE,
            Self::Simulate => crate::icons::MACHINE,
            Self::Factory => crate::icons::FACTORY,
        }
    }

    /// Stable lowercase slug for `.eutactic` project bundle serialization.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Design => "design",
            Self::Place => "place",
            Self::Simulate => "simulate",
            Self::Factory => "factory",
        }
    }

    /// Parses a `.eutactic` project bundle mode slug into a [`WorkbenchMode`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Self {
        match slug {
            "place" => Self::Place,
            "simulate" => Self::Simulate,
            "factory" => Self::Factory,
            _ => Self::Design,
        }
    }
}

/// Display unit for lengths in inspector and status bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    /// Nanometers (`1 nm = 10 Å`).
    Nanometers,
    /// Ångströms (`1 Å = 0.1 nm`).
    Angstroms,
}

impl LengthUnit {
    /// Short unit suffix for tabular readouts.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Nanometers => "nm",
            Self::Angstroms => "Å",
        }
    }

    /// Scale factor multiplying an Ångström value to produce this display unit.
    #[must_use]
    pub const fn factor_from_angstrom(self) -> f64 {
        match self {
            Self::Nanometers => 0.1,
            Self::Angstroms => 1.0,
        }
    }

    /// Converts an Ångström value into a display-unit `f32` for numeric inputs.
    #[must_use]
    pub fn from_angstrom_f32(self, val_a: f64) -> f32 {
        (val_a * self.factor_from_angstrom()) as f32
    }

    /// Converts a display-unit `f32` back into canonical Ångströms.
    #[must_use]
    pub fn to_angstrom_f64(self, display_val: f32) -> f64 {
        f64::from(display_val) / self.factor_from_angstrom()
    }

    /// Formats a length given in Ångströms into the active display unit.
    #[must_use]
    pub fn format_angstrom(self, val_a: f64) -> String {
        match self {
            Self::Nanometers => format!("{:.3} nm", val_a * 0.1),
            Self::Angstroms => format!("{:.2} Å", val_a),
        }
    }

    /// Formats a signed displacement given in Ångströms into the active display unit.
    #[must_use]
    pub fn format_signed_angstrom(self, val_a: f64) -> String {
        match self {
            Self::Nanometers => format!("{:+.3} nm", val_a * 0.1),
            Self::Angstroms => format!("{:+.2} Å", val_a),
        }
    }

    /// Formats a viewport physical vertical span (given in Ångströms) with adaptive precision
    /// in the active display unit (`nm` or `Å`) for compact status-bar readouts.
    #[must_use]
    pub fn format_view_span(self, span_a: f64) -> String {
        let (val, suffix) = match self {
            Self::Nanometers => (span_a.abs() * 0.1, "nm"),
            Self::Angstroms => (span_a.abs(), "Å"),
        };
        if val >= 100.0 {
            format!("{val:.0} {suffix}")
        } else if val >= 10.0 {
            format!("{val:.1} {suffix}")
        } else {
            format!("{val:.2} {suffix}")
        }
    }
}

/// Active interatomic force model driving interactive strain, FIRE relaxation, PMF, and steric calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForceModelKind {
    /// Classical UFF/MM3 covalent + shifted-force Lennard-Jones baseline (all supported elements).
    UffBaseline,
    /// UFF baseline plus the bundled two-scale AIREBO `C/H` Δ-NN residual (`0.01 meV` PMF RMSE).
    BundledAireboDelta,
    /// UFF baseline plus the bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) DFT-class Δ-NN residual
    /// (`orb-v3-conservative-inf-omat` + PBE-D3(BJ), compact `280.7 KB` `.edelta` pack).
    BundledDftHeteroDelta,
    /// UFF baseline plus a user-loaded two-scale Δ-NN `.edelta` or `.json` weight pack.
    CustomDelta,
}

impl ForceModelKind {
    /// Converts a dropdown selector index into a [`ForceModelKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::BundledAireboDelta,
            2 => Self::BundledDftHeteroDelta,
            3 => Self::CustomDelta,
            _ => Self::UffBaseline,
        }
    }

    /// Dropdown selector index corresponding to this force model.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::UffBaseline => 0,
            Self::BundledAireboDelta => 1,
            Self::BundledDftHeteroDelta => 2,
            Self::CustomDelta => 3,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::UffBaseline => "UFF Baseline",
            Self::BundledAireboDelta => "Two-Scale Δ-NN (AIREBO C/H)",
            Self::BundledDftHeteroDelta => "Two-Scale Δ-NN (DFT 9-Elem)",
            Self::CustomDelta => "Custom Δ-NN Weights",
        }
    }

    /// Stable internal cache-key tag for non-custom force models.
    #[must_use]
    pub const fn cache_key(self) -> &'static str {
        match self {
            Self::UffBaseline => "uff_baseline",
            Self::BundledAireboDelta => "bundled_airebo_delta",
            Self::BundledDftHeteroDelta => "bundled_dft_hetero_delta",
            Self::CustomDelta => "custom_delta",
        }
    }
}

/// Snapshot stored on Export dialog open so Cancel / Escape cleanly reverts previewed edits.
#[derive(Debug, Clone, Copy)]
pub struct ExportDraft {
    /// Selected potential index (`0` = AIREBO, `1` = AIREBO-M, `2` = Tersoff, `3` = Bonded Molecular, `4` = ReaxFF, `5` = MLIP / MACE-MP).
    pub potential_idx: usize,
    /// Equilibration temperature in Kelvin.
    pub temperature_k: f32,
    /// NVT/NVE step count.
    pub steps: f32,
    /// Emit per-part named LAMMPS groups, COM/force computes & mate drive blocks.
    pub include_part_groups: bool,
    /// Driven mate actuation steps (`0` = commented ready-to-enable drive block).
    pub actuation_steps: f32,
    /// Rotation period (picoseconds per full revolution) for driven revolute/helical mates (`1000.0` = `1 GHz`).
    pub actuation_period_ps: f32,
    /// Also emit a binary CHARMM/NAMD `.dcd` trajectory dump alongside `dump.lammpstrj`.
    pub dump_dcd: bool,
}

impl Default for ExportDraft {
    fn default() -> Self {
        Self {
            potential_idx: 3,
            temperature_k: 300.0,
            steps: 2_000.0,
            include_part_groups: true,
            actuation_steps: 0.0,
            actuation_period_ps: 50.0,
            dump_dcd: false,
        }
    }
}

impl ExportDraft {
    /// Converts the UI draft into [`LammpsExportOptions`].
    #[must_use]
    pub fn to_options(self) -> LammpsExportOptions {
        let potential = match self.potential_idx {
            1 => LammpsPotential::AireboMorse,
            2 => LammpsPotential::Tersoff,
            3 => LammpsPotential::BondedMolecular,
            4 => LammpsPotential::Reaxff,
            5 => LammpsPotential::MlipMace,
            _ => LammpsPotential::Airebo,
        };
        let steps = (self.steps.max(0.0).round()) as usize;
        let actuation_steps = (self.actuation_steps.max(0.0).round()) as usize;
        LammpsExportOptions {
            potential,
            temperature_k: f64::from(self.temperature_k.clamp(1.0, 5_000.0)),
            nvt_steps: steps,
            nve_steps: steps,
            include_part_groups: self.include_part_groups,
            actuation_steps,
            actuation_period_ps: f64::from(self.actuation_period_ps.clamp(1.0, 100_000.0)),
            dump_dcd: self.dump_dcd,
            ..LammpsExportOptions::default()
        }
    }
}

/// Single mutable workbench state cell shared across viewport, worker, and UI callbacks.
pub struct WorkbenchState {
    /// Active parametric preset configuration.
    pub params: PresetParams,
    /// Latest relaxed-structure round-trip verification report (LAMMPS / SAMSON -> eutactic).
    pub roundtrip_report: Option<RelaxedComparisonReport>,
    /// Active declarative `.eutactic.toml` / `.eutactic.json` recipe (overrides built-in preset when `Some`).
    pub active_recipe: Option<AssemblyRecipe>,
    /// Monotonic revision bumped on every recipe mutation/rebuild so inspector inputs stay synced.
    pub recipe_rev: u64,
    /// Filesystem path of the active declarative recipe for live reload polling.
    pub active_recipe_path: Option<PathBuf>,
    /// Whether live file watching is active for `active_recipe_path`.
    pub recipe_live_watch: bool,
    /// Latest recipe parse/validation error while live-reloading (keeps last valid 3D model visible).
    pub recipe_error: Option<String>,
    /// Last timestamp when `active_recipe_path` was polled for edits.
    pub last_watch_poll: Instant,
    /// Content fingerprint `(len, fnv1a_hash)` of the last loaded recipe text for atomic-save detection.
    pub last_recipe_fingerprint: Option<(u64, u64)>,
    /// Currently materialized assembly.
    pub assembly: Assembly,
    /// Latest Atomic DRC report for `assembly` at its active mate pose.
    pub drc: DrcReport,
    /// Latest dynamic swept-envelope collision & clearance audit report, if run.
    pub swept_drc: Option<SweptDrcReport>,
    /// Active Atomic DFM tooltip/build-mode configuration.
    pub dfm_config: DfmConfig,
    /// Latest Atomic DFM 5-axis tooltip reachability report, if run.
    pub dfm: Option<DfmReport>,
    /// Active M5b carved reactive sub-box (carries per-atom boundary role classification).
    pub active_subbox: Option<CarvedSubbox>,
    /// Active M4 `6×6` stiffness-tensor boundary spring calibration for `active_subbox`.
    pub subbox_calibration: Option<BoundarySpringCalibration>,
    /// Latest completed M5b reactive coupling run telemetry (LAMMPS AIREBO or MLIP HTTP).
    pub reactive_report: Option<ReactiveRunReport>,
    /// M10 stateful tooltip rack (`Loaded` / `Spent` / `Recharge` lifecycle).
    pub tooltip_rack: TooltipRack,
    /// Active M10 Build / Place operation index (`0` = H-Abstraction, `1` = C2 Deposit, `2` = H-Donation).
    pub mechanosynth_op_idx: usize,
    /// Active M10 arm stiffness scale index (`0` = 12 nm 1.0×, `1` = 20 nm 0.35×, `2` = Degraded 0.002×).
    pub mechanosynth_stiffness_idx: usize,
    /// Active M10 reactive backend (`LammpsAirebo` or `MlipHttp`).
    pub mechanosynth_backend: ReactiveBackendKind,
    /// Saved full parent assembly while previewing an M10 reactive sub-box stroke trajectory.
    pub mechanosynth_preview_parent: Option<Assembly>,
    /// Latest completed M10 live mechanosynthetic stroke report awaiting Commit or Discard.
    pub mechanosynth_report: Option<MechanosynthStrokeReport>,
    /// Chronological log of committed M10 mechanosynthetic strokes.
    pub mechanosynth_history: Vec<String>,
    /// Active M11 live coupled BAOAB multibody machine simulator (zero-CPU-rewrite GPU `Mat4` fast path).
    pub machine_sim: Option<eutactic_phys::MultibodySimulation>,
    /// `geometry_rev` of the `assembly` from which `machine_sim` was constructed, so any Design
    /// edit (3D gizmo drag, Relax, Sculpt, CSG, Undo/Redo) forces a clean simulator rebuild.
    pub machine_sim_geometry_rev: u64,
    /// Dedicated native background simulation thread (loan/reclaim ownership during live playback).
    pub sim_worker: crate::sim_worker::MachineSimWorker,
    /// Cached UI-readable metadata snapshot of `machine_sim` while checked out on `sim_worker`.
    pub machine_ui_snapshot: Option<crate::sim_worker::MachineUiSnapshot>,
    /// Whether live M11 multibody dynamics are actively stepping each render frame.
    pub machine_playing: bool,
    /// When `true`, promotes primary 1-DOF joints into unconstrained 6-DOF `FreeRigidBody`s.
    pub machine_free_6dof: bool,
    /// When `true`, augments movable parts with Craig–Bampton covalent modal elasticity.
    pub machine_modal_elastic: bool,
    /// Cached covalent modal bases keyed by `(geometry_rev, force_model_key)`.
    pub machine_modal_cache: Option<(u64, String, Vec<eutactic_phys::ModalPartBasis>)>,
    /// Cached auto-calibrated flexure compliance summaries keyed by `(geometry_rev, force_model_key)`.
    pub machine_compliance_cache:
        Option<(u64, String, Vec<eutactic_phys::FlexureCalibrationSummary>)>,
    /// When `true`, automatically initializes and starts `machine_sim` as soon as the pending build lands (used by `?tour=simulate`).
    pub pending_auto_play_machine: bool,
    /// Number of BAOAB substeps integrated per display frame during live M11 playback.
    pub machine_substeps_per_frame: usize,
    /// Smoothed wall-clock cost (`ms/step`) of `machine_sim.step_n` for budget-adaptive frame pacing.
    pub machine_step_ms_ema: f64,
    /// Smoothed wall-clock physics throughput (`steps/s`) surfaced in the Machine Sim HUD.
    pub machine_steps_per_sec: f64,
    /// Latest M11 thermodynamic, First-Law, and per-joint telemetry snapshot.
    pub machine_telemetry: Option<eutactic_phys::MultibodyTelemetry>,
    /// Atomic flank-contact audits for every `GearMesh` in `machine_sim`.
    pub machine_mesh_audits: Vec<eutactic_phys::GearMeshContactAudit>,
    /// Active top-level studio workflow mode (mirrored from `WorkbenchUi::workbench_mode`).
    pub active_mode: WorkbenchMode,
    /// Selected primary joint index for interactive setup controls in `Simulate`.
    pub machine_selected_joint_idx: usize,
    /// Latest per-part `Mat4` GPU transforms emitted by `machine_sim`.
    pub machine_part_transforms: Vec<[[f32; 4]; 4]>,
    /// Live world-space explicit working-fluid interaction spheres emitted by `machine_sim`.
    pub machine_fluid_sites: Vec<eutactic_phys::FluidSiteRender>,
    /// Lightweight GPU-only dirty flag for pushing `machine_part_transforms` without rewriting `atom_buf`.
    pub machine_transforms_dirty: bool,
    /// Selected Additive Nanofactory target (`ActiveAssembly` or built-in showcase preset).
    pub factory_target: FactoryTarget,
    /// Cached Atomic CAM preflight report for the user's active design assembly.
    pub factory_preflight: Option<CamPreflightReport>,
    /// Stashed user design assembly while the 17-part Factory workstation scene is mounted.
    pub factory_saved_design_assembly: Option<Assembly>,
    /// Selected built-in M12 showcase target preset (`DiamondRod` or `SteppedAnvil`).
    pub factory_target_kind: FactoryTargetKind,
    /// Selected M12 arm stiffness scale index (`0` = 12 nm 1.0×, `1` = 20 nm 0.35×, `2` = Degraded 0.002×).
    pub factory_stiffness_idx: usize,
    /// Selected M12 playback speed index (`0` = 1×, `1` = 10×, `2` = 50×).
    pub factory_speed_idx: usize,
    /// Active compiled M12 Atomic CAM build plan.
    pub factory_plan: Option<AtomicCamPlan>,
    /// Latest live-verified M12 factory execution & Freitas–Merkle reliability report.
    pub factory_report: Option<FactoryExecutionReport>,
    /// Persistent symmetry-hashed verified motif cache across factory builds.
    pub factory_cache: MotifCache,
    /// Base 16-part 6-DOF Stewart workstation hosting the live-growing diamondoid workpiece.
    pub factory_workstation_base: Option<Assembly>,
    /// Live-growing diamondoid workpiece at `factory_step_idx`.
    pub factory_workpiece: Option<Assembly>,
    /// Vertical Z offset placing the workpiece cleanly on top of the Central Workpiece Chuck (Å).
    pub factory_workpiece_z_offset: f64,
    /// Current playback step index (`0..=plan.steps.len()`).
    pub factory_step_idx: usize,
    /// Whether live M12 layer-by-layer factory playback is currently running.
    pub factory_playing: bool,
    /// Whether the 3D viewport currently displays the mounted 17-part Additive Nanofactory scene.
    pub factory_scene_mounted: bool,
    /// Part ID of the downward mechanosynthetic tooltip probe rigidly mounted to the Stewart platform.
    pub factory_tooltip_part_id: u16,
    /// Rest-pose Z coordinate (`Å`) of the downward tooltip's active apex.
    pub factory_tooltip_apex_z: f64,
    /// Continuous fractional progress (`0.0..1.0`) within the active animated CAM stroke.
    pub factory_anim_phase: f64,
    /// Whether the current animated stroke has already committed its atomic patch at contact.
    pub factory_step_committed: bool,
    /// Starting 6-DOF pose of the current interpolated stroke.
    pub factory_prev_pose: StewartPose,
    /// Starting rotary carousel angle (`rad`) of the current interpolated stroke.
    pub factory_prev_carousel_rad: f64,
    /// Stable IDs of the most recently placed/active atoms highlighted in Optical Teal under the tip.
    pub factory_highlight_sids: Vec<u32>,
    /// Lightweight GPU flag to patch ONLY the growing workpiece tail (`< 0.1 ms`) without rebuilding the workstation.
    pub factory_wp_patch_dirty: bool,
    /// Non-blocking desktop turntable/simulation video capture job stepped once per pre-render tick.
    #[cfg(not(target_arch = "wasm32"))]
    pub active_capture: Option<crate::capture_job::ActiveCaptureJob>,
    /// Cooperative cancellation flag for an active `wasm32` WebGPU/WebCodecs capture coroutine.
    #[cfg(target_arch = "wasm32")]
    pub wasm_capture_cancel: Option<Rc<std::cell::Cell<bool>>>,
    /// Selected M5b reactive scenario (`None` = carve from active assembly).
    pub reactive_scenario: Option<ReactiveScenario>,
    /// Selected M4 arm stiffness scale for M5b boundary spring calibration.
    pub reactive_arm_scale: ReactiveArmScale,
    /// Selected M5b reactive backend (`LAMMPS AIREBO`, `MLIP HTTP`, or `Export Deck`).
    pub reactive_backend: ReactiveBackendKind,
    /// Configured localhost MLIP HTTP server endpoint URL.
    pub mlip_endpoint_url: String,
    /// Whether per-frame dynamic covalent bond inference is enabled during trajectory playback.
    pub dynamic_bonds_enabled: bool,
    /// Frame-0 dynamically inferred covalent bonds for reactive `+formed / -broken` diffing.
    pub ref_dynamic_bonds: Vec<DynamicBond>,
    /// Active trajectory frame's dynamically inferred covalent bonds.
    pub frame_dynamic_bonds: Vec<DynamicBond>,
    /// Per-frame dynamic covalent bond diff (`+formed / -broken`) against frame 0.
    pub frame_bond_diff: Option<BondDiff>,
    /// Passivation summary from the last build.
    pub passivation: PassivationStats,
    /// Per-atom strain energy (`eV/atom`) from the latest force evaluation or FIRE relaxation.
    pub per_atom_strain_ev: Vec<f32>,
    /// Per-atom net force magnitude (`eV/Å`) from the latest force evaluation or FIRE relaxation.
    pub per_atom_force_mag: Vec<f32>,
    /// Latest total/bond/angle/vdW energy and convergence breakdown.
    pub energy: EnergyBreakdown,
    /// Active interatomic force model (`UFF Baseline`, bundled AIREBO/DFT Δ-NN, or custom pack).
    pub force_model: ForceModelKind,
    /// Bundled `C/H` two-scale AIREBO Δ-potential (embedded at compile time for native & `wasm32`).
    pub bundled_delta: Option<Arc<TwoScaleDeltaPotential>>,
    /// Bundled 9-element DFT-class (`ORB-v3 + PBE-D3(BJ)`) two-scale Δ-potential.
    pub bundled_dft_delta: Option<Arc<TwoScaleDeltaPotential>>,
    /// User-loaded custom two-scale Δ-potential `.edelta` or `.json` pack, if any.
    pub custom_delta: Option<Arc<TwoScaleDeltaPotential>>,
    /// Plain-language display name / filename of the loaded custom Δ-potential pack.
    pub custom_delta_label: Option<String>,
    /// Plain-language notice when the selected Δ-potential fell back to UFF for unsupported elements.
    pub force_model_notice: Option<String>,
    /// Whether the compact equivariant neural FIRE warm-starter & preconditioner is enabled
    /// for relaxation, stiffness probing, and live sculpting (`false` = plain standard FIRE).
    pub use_neural_fire_warmstart: bool,
    /// Active partial atomic charge model (`Neural` DFT-trained `EPOLR001`, `Gasteiger`, or `Off`).
    pub polar_charge_mode: eutactic_phys::PartialChargeMode,
    /// Cached per-atom partial charges (`e`) for the active assembly & `polar_charge_mode`.
    pub cached_partial_charges: Vec<f32>,
    /// Cache key `(geometry_rev, polar_charge_mode)` guarding `cached_partial_charges`.
    pub cached_charges_key: Option<(u64, eutactic_phys::PartialChargeMode)>,
    /// Latest empirically measured `6×6` part stiffness & 300 K thermal jitter report.
    pub stiffness_report: Option<PartStiffnessReport>,
    /// Mean kinetic temperature from the latest 300 K Langevin MD run (Kelvin).
    pub last_md_temp_k: Option<f64>,
    /// Flag requesting the UI thread to open the Trajectory drawer tab after 300 K MD finishes.
    pub pending_open_traj_tab: bool,
    /// Shared-device `wgpu 31` compute solver (`fire_compute.wgsl` + `delta_compute.wgsl`).
    pub gpu_solver: Option<Arc<GpuFireSolver>>,
    /// Whether the active assembly has been relaxed via FIRE since its last build.
    pub is_relaxed: bool,
    /// Latest computed kinematic PMF sweep curve, if any.
    pub pmf_curve: Option<PmfCurve>,
    /// Loaded or recorded molecular trajectory for playback and thermal-jitter / RMSD analysis.
    pub trajectory: Option<Trajectory>,
    /// Active frame index within `trajectory`.
    pub traj_frame: usize,
    /// Minimum atomic gap (`Å`) between the primary coupled gear pair at `traj_frame`.
    pub traj_frame_contact_gap_a: Option<f64>,
    /// Unwrapped cumulative rotation (`°`) of each revolute mate up to `traj_frame`.
    pub traj_frame_mate_rotations: Vec<(String, f64)>,
    /// Whether trajectory playback is currently advancing frames.
    pub traj_playing: bool,
    /// Last trajectory playback frame advance timestamp.
    pub last_traj_tick: Instant,
    /// Last build or relaxation duration in milliseconds.
    pub last_build_ms: f64,
    /// Pending toast message emitted by the background worker for the UI thread to show.
    pub pending_toast: Option<(bool, String)>,
    /// Pending toast message queued by asynchronous UI-thread callbacks (e.g. non-blocking save dialogs).
    pub async_pending_toast: Rc<RefCell<Option<(bool, String)>>>,
    /// Last build error message (e.g. circuit-breaker or invalid parameter), if any.
    pub build_error: Option<String>,
    /// Active viewport rendering settings (lens, cutaways, selection).
    pub view: ViewportSettings,
    /// Ordered 3D caliper atom selection (up to 4 atoms for Distance / Angle / Dihedral).
    pub caliper_atoms: Vec<usize>,
    /// Optional batch multi-selection (e.g. from "Select Part" or "Select Element") for bulk edits.
    pub batch_selected_atoms: Vec<usize>,
    /// Bounded undo stack of pre-edit assembly snapshots for direct atomic & visual CAD editing.
    pub undo_stack: Vec<Assembly>,
    /// Bounded redo stack of undone assembly snapshots for direct atomic & visual CAD editing.
    pub redo_stack: Vec<Assembly>,
    /// Parallel recipe AST undo stack synchronized with `undo_stack` for bi-directional visual CAD edits.
    pub recipe_undo_stack: Vec<Option<AssemblyRecipe>>,
    /// Parallel recipe AST redo stack synchronized with `redo_stack`.
    pub recipe_redo_stack: Vec<Option<AssemblyRecipe>>,
    /// Active 3D Part Transform Gizmo or Freehand / Box-Fill Authoring mode.
    pub transform_gizmo_mode: TransformGizmoMode,
    /// Freehand atom/bond drawing, 3D Box/Shape Fill, 2D marquee selection, and cluster clipboard state.
    pub authoring: FreehandAuthorState,
    /// Currently hovered or actively dragged 3D transform gizmo axis (`X`, `Y`, `Z`).
    pub transform_gizmo_axis: Option<TransformGizmoAxis>,
    /// Whether the user is actively dragging a 3D transform gizmo handle.
    pub gizmo_dragging: bool,
    /// Active bounded-radius live-FIRE `Displacer` session while dragging an atom in `Sculpt` mode.
    pub sculpt_session: Option<LocalPatchDisplacer>,
    /// Whether the user is actively dragging an atom in `Sculpt` mode.
    pub sculpt_dragging: bool,
    /// Anchor atom index currently grabbed in `Sculpt` mode.
    pub sculpt_anchor_atom: Option<usize>,
    /// Part ID of the anchor atom being sculpted (for mate-frame world ↔ rest conversion).
    pub sculpt_anchor_part_id: u16,
    /// World-space plane anchor point (`Å`) locked at pointer-down for 1:1 view-plane dragging.
    pub sculpt_plane_world: Vec3,
    /// Latest live-FIRE telemetry report from the active `Sculpt` drag (for the floating HUD chip).
    pub sculpt_last_report: Option<DisplacerStepReport>,
    /// Part ID currently being transformed via the 3D gizmo.
    pub gizmo_drag_part_id: u16,
    /// Part centroid (`Å`) at the start of the active gizmo drag.
    pub gizmo_drag_origin: Vec3,
    /// Live accumulated world translation (`Å`) during an active gizmo drag.
    pub gizmo_drag_delta_a: Vec3,
    /// Live accumulated XYZ Euler rotation (`°`) during an active gizmo drag.
    pub gizmo_drag_angle_deg: Vec3,
    /// Live minimum inter-part atomic clearance (`Å`) computed during an active gizmo drag.
    pub gizmo_drag_min_clearance_a: Option<f64>,
    /// Live 3D wireframe boundary preview for the active Surface Chemistry & Doping zone.
    pub chem_zone_preview: Option<ChemistryZoneOverlay>,
    /// Most recent Parametric Design-Space Sweep & Auto-Optimizer report.
    pub design_sweep: Option<DesignSweepReport>,
    /// Guided Build Playbook milestone: user picked or isolated a part in 3D.
    pub playbook_picked_3d: bool,
    /// Guided Build Playbook milestone: user snapped clearance, linked/scaled, or ran Design Sweep.
    pub playbook_optimized: bool,
    /// Guided Build Playbook milestone: user ran physics verification or exported.
    pub playbook_verified: bool,
    /// Last normalized viewport UV during an active gizmo drag.
    pub gizmo_last_uv: [f32; 2],
    /// Active kinematic mate index for Inspector scrubbing, PMF sweeps, steric calibration, and 3D gizmos.
    pub active_mate_idx: usize,
    /// Metadata for the currently imported external structure file, if loaded via Import / `--input`.
    pub last_import_summary: Option<ImportSummary>,
    /// Original filename of the currently imported external structure (for toolbar & Inspector).
    pub last_import_filename: Option<String>,
    /// `true` when the active assembly came from an imported file or a standalone `.eutactic`
    /// snapshot with no recipe or built-in preset backing (prevents stale preset specs from
    /// hijacking `Simulate` or direct authoring).
    pub is_standalone_assembly: bool,
    /// Selected part index in the left assembly tree.
    pub selected_part: Option<u16>,
    /// Active display length unit (`nm` or `Å`).
    pub length_unit: LengthUnit,
    /// Shared-device `wgpu 31` analytical impostor renderer (initialized on GPU setup).
    pub renderer: Option<AtomicRenderer>,
    /// Cancel-safe background build worker.
    pub worker: BuildWorker,
    /// Whether the GPU atom/bond buffers need re-upload before the next render.
    pub gpu_dirty: bool,
    /// Monotonic revision bumped whenever rest atom coordinates/topology change, so
    /// selection/lens/gizmo/overlay re-uploads reuse baked cavity AO instead of rebuilding the spatial hash.
    pub geometry_rev: u64,
    /// Debounced deadline for submitting an off-thread Atomic DRC + force evaluation after live mate scrubbing.
    pub pending_pose_eval_at: Option<Instant>,
    /// Whether the camera should refit bounds on the next GPU upload.
    pub pending_refit: bool,
    /// Pointer drag tracking inside the 3D viewport.
    pub pointer_down: bool,
    /// Whether the current drag is panning (`Shift` or secondary mouse button).
    pub pan_mode: bool,
    /// Whether the current viewport pointer gesture started with the secondary (right) mouse button.
    pub right_button_down: bool,
    /// Last pointer position in viewport-local logical pixels.
    pub last_pos: [f32; 2],
    /// Most recent pointer UV `[0, 1]²` inside the 3D viewport for cursor-anchored scroll/pinch zoom.
    pub last_hover_uv: Option<[f32; 2]>,
    /// Last plain left-click `(timestamp, local_px)` inside the 3D viewport for double-click focus.
    pub last_left_click: Option<(Instant, [f32; 2])>,
    /// Cached 3D zoom-anchor `(timestamp, cursor_uv, world_anchor)` reused across continuous
    /// trackpad scroll/pinch frames so hovered atoms stay pixel-locked without per-frame picking.
    pub zoom_gesture_anchor: Option<(Instant, [f32; 2], Vec3)>,
    /// Optional fallback vertical viewport span in Ångströms used only when no GPU renderer is
    /// attached (e.g. headless `TestHarness` layout tests).
    pub headless_view_span_a: Option<f32>,
    /// Cumulative drag distance to distinguish clicks from orbits.
    pub drag_distance: f32,
    /// Rolling FPS measurement.
    pub fps: f32,
    /// Last rounded FPS value pushed to the status-bar FPS readout.
    pub last_reported_fps: u32,
    /// Whether the status-bar FPS readout last reported `"Idle"`.
    pub last_reported_idle: bool,
    /// Last frame timestamp for FPS calculation (`web_time::Instant` for `wasm32`).
    pub last_frame: Instant,
    /// Last timestamp when a 3D frame rendered or continuous animation/playback was active.
    pub last_active_frame: Instant,
    /// Last HUD sync timestamp (throttled to ~5 Hz).
    pub last_hud_sync: Instant,
    /// Optional startup CLI `--max-fps` override (custom numeric cap `10..=1000` fps; cleared if
    /// the user explicitly saves a new limit in Preferences).
    pub cli_frame_rate_override: Option<u16>,
    /// Snapshot captured when the Export dialog opens so Cancel/Escape reverts cleanly.
    pub export_snapshot: Option<ExportDraft>,
    /// Active persisted user preferences.
    pub preferences: UserPreferences,
    /// Snapshot captured when the Preferences dialog opens so Cancel/Escape reverts cleanly.
    pub prefs_snapshot: Option<UserPreferences>,
    /// Whether preference changes should be persisted to disk (disabled in headless unit tests).
    pub persist_preferences: bool,
    /// Expiration timestamp for temporary mate-axis gizmo illumination in `WhileScrubbing` mode.
    pub mate_gizmo_until: Option<Instant>,
    /// Named 3D camera bookmarks persisted inside `.eutactic` project bundles.
    pub camera_bookmarks: Vec<CameraBookmark>,
    /// Filesystem path of the most recently saved or opened `.eutactic` project bundle.
    pub active_project_path: Option<PathBuf>,
    /// Deferred 3D camera pose loaded from a startup `--project` bundle before GPU setup finishes.
    pub pending_camera_pose: Option<CameraBookmark>,
}

/// Authoritative classification of what backs the active assembly in [`WorkbenchState`].
///
/// Every authoring mutator, simulation builder, and export path dispatches on this enum
/// rather than probing `active_recipe.is_none()` and silently falling back to `self.params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentSourceKind {
    /// A built-in preset (either recipe-exact or procedural showcase).
    Preset(PresetKind),
    /// An explicit declarative `.eutactic.toml` [`AssemblyRecipe`].
    Recipe,
    /// An imported external structure (`.pdb`, `.mmp`, `.mol2`, `.xyz`, LAMMPS `.data`)
    /// or standalone `.eutactic` assembly snapshot.
    ImportedStandalone,
}

impl WorkbenchState {
    /// Boots immediately into the DRC-clean Heteroatomic Strained-Shell Bearing (`C, Si, O, S, N, F, H`)
    /// using default in-memory preferences (used by deterministic headless tests).
    #[must_use]
    pub fn new_default() -> Self {
        Self::new_with_preferences(UserPreferences::default(), false)
    }

    /// Boots the workbench initialized from `prefs`.
    #[must_use]
    pub fn new_with_preferences(prefs: UserPreferences, persist_preferences: bool) -> Self {
        let prefs = prefs.sanitized();
        let params = PresetParams::default_for(PresetKind::HeteroatomicBearing);
        let start = Instant::now();
        let initial =
            build_preset(&params, &BuildBudget::default()).unwrap_or_else(|_| BuildOutput {
                assembly: Assembly::new("Empty Assembly"),
                drc: DrcReport {
                    findings: Vec::new(),
                    error_count: 0,
                    warning_count: 0,
                    advisory_count: 0,
                    min_inter_part_clearance_angstrom: None,
                    per_atom_clearance_angstrom: Vec::new(),
                },
                passivation: PassivationStats::default(),
            });
        let build_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let (strain, fmag, energy) = if initial.assembly.atoms.len() <= 100_000 {
            let topo = ForceFieldTopology::from_assembly(&initial.assembly, &[]);
            let eval = evaluate_forces(&topo, &initial.assembly.posed_positions());
            (
                eval.per_atom_strain_ev,
                eval.per_atom_force_mag,
                eval.energy,
            )
        } else {
            let n = initial.assembly.atoms.len();
            (vec![0.0; n], vec![0.0; n], EnergyBreakdown::default())
        };
        let bundled_delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1()
            .ok()
            .map(Arc::new);
        let bundled_dft_delta = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
            .ok()
            .map(Arc::new);
        let now = Instant::now();

        let view = ViewportSettings {
            is_dark: prefs.dark_mode,
            render_style: prefs.default_render_style,
            cut_housing_only: prefs.cut_housing_only,
            hide_hydrogens: prefs.hide_hydrogens,
            show_mate_gizmo: prefs.mate_gizmo_mode == MateGizmoMode::Always,
            show_cutaway_frame: prefs.show_cutaway_frame,
            pathtrace_denoiser: if prefs.pathtrace_denoiser && cfg!(feature = "bundled-denoiser") {
                crate::pathtracer_denoiser::DenoiserMode::Neural
            } else {
                crate::pathtracer_denoiser::DenoiserMode::Off
            },
            cavity_ao: prefs
                .cavity_ao_mode
                .effective(cfg!(feature = "bundled-cavity-ao")),
            ..ViewportSettings::default()
        };

        let mut st = Self {
            params,
            roundtrip_report: None,
            active_recipe: None,
            recipe_rev: 0,
            active_recipe_path: None,
            recipe_live_watch: true,
            recipe_error: None,
            last_watch_poll: now,
            last_recipe_fingerprint: None,
            assembly: initial.assembly,
            drc: initial.drc,
            swept_drc: None,
            dfm_config: DfmConfig::default(),
            dfm: None,
            active_subbox: None,
            subbox_calibration: None,
            reactive_report: None,
            tooltip_rack: TooltipRack::new_loaded(),
            mechanosynth_op_idx: 0,
            mechanosynth_stiffness_idx: 0,
            mechanosynth_backend: prefs.default_reactive_backend,
            mechanosynth_preview_parent: None,
            mechanosynth_report: None,
            mechanosynth_history: Vec::new(),
            machine_sim: None,
            machine_sim_geometry_rev: 0,
            sim_worker: crate::sim_worker::MachineSimWorker::new(),
            machine_ui_snapshot: None,
            machine_playing: false,
            machine_free_6dof: false,
            machine_modal_elastic: false,
            machine_modal_cache: None,
            machine_compliance_cache: None,
            pending_auto_play_machine: false,
            machine_substeps_per_frame: 40,
            machine_step_ms_ema: 0.0,
            machine_steps_per_sec: 0.0,
            machine_telemetry: None,
            machine_mesh_audits: Vec::new(),
            active_mode: WorkbenchMode::Design,
            machine_selected_joint_idx: 0,
            machine_part_transforms: Vec::new(),
            machine_fluid_sites: Vec::new(),
            machine_transforms_dirty: false,
            factory_target: FactoryTarget::ActiveAssembly,
            factory_preflight: None,
            factory_saved_design_assembly: None,
            factory_target_kind: FactoryTargetKind::DiamondRod,
            factory_stiffness_idx: 0,
            factory_speed_idx: 1,
            factory_plan: None,
            factory_report: None,
            factory_cache: MotifCache::new(),
            factory_workstation_base: None,
            factory_workpiece: None,
            factory_workpiece_z_offset: 8.5,
            factory_step_idx: 0,
            factory_playing: false,
            factory_scene_mounted: false,
            factory_tooltip_part_id: 16,
            factory_tooltip_apex_z: 32.0,
            factory_anim_phase: 0.0,
            factory_step_committed: false,
            factory_prev_pose: StewartPose::default(),
            factory_prev_carousel_rad: 0.0,
            factory_highlight_sids: Vec::new(),
            factory_wp_patch_dirty: false,
            #[cfg(not(target_arch = "wasm32"))]
            active_capture: None,
            #[cfg(target_arch = "wasm32")]
            wasm_capture_cancel: None,
            reactive_scenario: Some(ReactiveScenario::C2Deposition),
            reactive_arm_scale: ReactiveArmScale::Interactive12nm,
            reactive_backend: prefs.default_reactive_backend,
            mlip_endpoint_url: "http://127.0.0.1:8765/evaluate".to_string(),
            dynamic_bonds_enabled: true,
            ref_dynamic_bonds: Vec::new(),
            frame_dynamic_bonds: Vec::new(),
            frame_bond_diff: None,
            passivation: initial.passivation,
            per_atom_strain_ev: strain,
            per_atom_force_mag: fmag,
            energy,
            force_model: prefs.default_force_model,
            bundled_delta,
            bundled_dft_delta,
            custom_delta: None,
            custom_delta_label: None,
            force_model_notice: None,
            use_neural_fire_warmstart: prefs.use_neural_fire_warmstart,
            polar_charge_mode: prefs
                .polar_charge_mode
                .effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some()),
            cached_partial_charges: Vec::new(),
            cached_charges_key: None,
            stiffness_report: None,
            last_md_temp_k: None,
            pending_open_traj_tab: false,
            gpu_solver: None,
            is_relaxed: false,
            pmf_curve: None,
            trajectory: None,
            traj_frame: 0,
            traj_frame_contact_gap_a: None,
            traj_frame_mate_rotations: Vec::new(),
            traj_playing: false,
            last_traj_tick: now,
            last_build_ms: build_ms,
            pending_toast: None,
            async_pending_toast: Rc::new(RefCell::new(None)),
            build_error: None,
            view,
            caliper_atoms: Vec::new(),
            batch_selected_atoms: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            recipe_undo_stack: Vec::new(),
            recipe_redo_stack: Vec::new(),
            transform_gizmo_mode: TransformGizmoMode::Off,
            authoring: FreehandAuthorState::default(),
            transform_gizmo_axis: None,
            gizmo_dragging: false,
            sculpt_session: None,
            sculpt_dragging: false,
            sculpt_anchor_atom: None,
            sculpt_anchor_part_id: 0,
            sculpt_plane_world: Vec3::ZERO,
            sculpt_last_report: None,
            gizmo_drag_part_id: 0,
            gizmo_drag_origin: Vec3::ZERO,
            gizmo_drag_delta_a: Vec3::ZERO,
            gizmo_drag_angle_deg: Vec3::ZERO,
            gizmo_drag_min_clearance_a: None,
            chem_zone_preview: None,
            design_sweep: None,
            playbook_picked_3d: false,
            playbook_optimized: false,
            playbook_verified: false,
            gizmo_last_uv: [0.0, 0.0],
            active_mate_idx: 0,
            last_import_summary: None,
            last_import_filename: None,
            is_standalone_assembly: false,
            selected_part: None,
            length_unit: prefs.length_unit,
            renderer: None,
            worker: BuildWorker::new(),
            gpu_dirty: true,
            geometry_rev: 1,
            pending_pose_eval_at: None,
            pending_refit: true,
            pointer_down: false,
            pan_mode: false,
            right_button_down: false,
            last_pos: [0.0, 0.0],
            last_hover_uv: None,
            last_left_click: None,
            zoom_gesture_anchor: None,
            headless_view_span_a: None,
            drag_distance: 0.0,
            fps: 60.0,
            last_reported_fps: 60,
            last_reported_idle: false,
            last_frame: now,
            last_active_frame: now,
            last_hud_sync: now,
            cli_frame_rate_override: None,
            export_snapshot: None,
            preferences: prefs,
            prefs_snapshot: None,
            persist_preferences,
            mate_gizmo_until: None,
            camera_bookmarks: Vec::new(),
            active_project_path: None,
            pending_camera_pose: None,
        };
        if st.force_model != ForceModelKind::UffBaseline {
            st.recompute_active_forces();
        }
        st
    }

    /// Persists active [`UserPreferences`] when disk persistence is enabled, queuing a toast
    /// notice if writing fails.
    pub fn save_preferences_if_enabled(&mut self) {
        if self.persist_preferences
            && let Err(err) = self.preferences.save()
        {
            self.pending_toast = Some((true, format!("Could not save preferences: {err}")));
        }
    }

    /// Returns `true` when the active assembly is an imported external structure or a standalone
    /// `.eutactic` assembly snapshot (not backed by a recipe or built-in preset).
    #[must_use]
    pub const fn is_imported_or_standalone(&self) -> bool {
        self.is_standalone_assembly
            || self.last_import_summary.is_some()
            || self.last_import_filename.is_some()
    }

    /// Returns the authoritative [`DocumentSourceKind`] backing the current assembly.
    #[must_use]
    pub const fn document_source_kind(&self) -> DocumentSourceKind {
        if self.active_recipe.is_some() {
            DocumentSourceKind::Recipe
        } else if self.is_imported_or_standalone() {
            DocumentSourceKind::ImportedStandalone
        } else {
            DocumentSourceKind::Preset(self.params.kind())
        }
    }

    /// Exports the complete active workbench session into a portable `.eutactic` [`ProjectBundle`].
    #[must_use]
    pub fn export_project_bundle(&self, mode: WorkbenchMode) -> ProjectBundle {
        let recipe_toml = self
            .active_recipe
            .as_ref()
            .and_then(|r| r.to_toml_string().ok());
        let preset_params = if self.active_recipe.is_none() && !self.is_imported_or_standalone() {
            Some(self.params)
        } else {
            None
        };
        let has_direct_overrides = !self.undo_stack.is_empty()
            || self.is_imported_or_standalone()
            || self.is_relaxed
            || !self.mechanosynth_history.is_empty();
        let assembly_override = if has_direct_overrides {
            Some(self.assembly.clone())
        } else {
            None
        };

        let (cam_target, cam_yaw, cam_pitch, cam_dist) =
            self.renderer
                .as_ref()
                .map_or(([0.0, 0.0, 0.0], 0.65, 0.42, 78.0), |r| {
                    (
                        r.camera.target.to_array(),
                        r.camera.yaw,
                        r.camera.pitch,
                        r.camera.distance,
                    )
                });

        ProjectBundle {
            schema_version: eutactic_cad::PROJECT_SCHEMA_VERSION,
            name: self.assembly.name.clone(),
            recipe_toml,
            preset_params,
            edits: ProjectEdits {
                caliper_atoms: self.caliper_atoms.clone(),
                selected_part: self.selected_part,
                active_mate_idx: self.active_mate_idx,
                has_direct_overrides,
                assembly_override,
            },
            motif_cache: self.factory_cache.clone(),
            view: ProjectViewState {
                workbench_mode: mode.slug().to_string(),
                camera_target: cam_target,
                camera_yaw: cam_yaw,
                camera_pitch: cam_pitch,
                camera_distance: cam_dist,
                bookmarks: self.camera_bookmarks.clone(),
                slices: [self.view.slice_x, self.view.slice_y, self.view.slice_z],
                cut_housing_only: self.view.cut_housing_only,
                hide_hydrogens: self.view.hide_hydrogens,
                render_style_idx: self.view.render_style as usize,
                lens_idx: self.view.lens as usize,
                overlay_bearing_clearance: self.view.overlay_bearing_clearance,
                overlay_joint_drives: self.view.overlay_joint_drives,
                overlay_reactive_events: self.view.overlay_reactive_events,
            },
        }
    }

    /// Loads a `.eutactic` [`ProjectBundle`] into the workbench and returns the restored [`WorkbenchMode`].
    pub fn load_project_bundle(&mut self, bundle: ProjectBundle) -> Result<WorkbenchMode, String> {
        let budget = BuildBudget::default();
        self.factory_cache = bundle.motif_cache;
        self.camera_bookmarks = bundle.view.bookmarks;
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.recipe_live_watch = false;
        self.recipe_error = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.is_standalone_assembly = false;

        if let Some(ref toml_src) = bundle.recipe_toml {
            let rec = AssemblyRecipe::parse_str(toml_src, Some(RecipeFormat::Toml))
                .map_err(|e| format!("Invalid recipe inside project bundle: {e}"))?;
            if let Some(asm_override) = bundle.edits.assembly_override {
                self.active_recipe = Some(rec);
                self.assembly = asm_override;
                self.drc = run_drc(&self.assembly, &DrcConfig::default());
            } else {
                let built = eutactic_cad::build_recipe(&rec, &budget)
                    .map_err(|e| format!("Failed to compile project recipe: {e}"))?;
                self.active_recipe = Some(rec);
                self.assembly = built.assembly;
                self.drc = built.drc;
                self.passivation = built.passivation;
            }
        } else if let Some(asm_override) = bundle.edits.assembly_override {
            if let Some(p) = bundle.preset_params {
                self.params = p;
            } else {
                self.is_standalone_assembly = true;
            }
            self.assembly = asm_override;
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
        } else if let Some(p) = bundle.preset_params {
            self.params = p;
            let built = build_preset(&p, &budget)
                .map_err(|e| format!("Failed to build project preset: {e}"))?;
            self.assembly = built.assembly;
            self.drc = built.drc;
            self.passivation = built.passivation;
        } else {
            return Err(
                "Project bundle contains neither a recipe, preset, nor assembly snapshot."
                    .to_string(),
            );
        }

        let n_atoms = self.assembly.atoms.len();
        self.caliper_atoms = bundle
            .edits
            .caliper_atoms
            .into_iter()
            .filter(|&i| i < n_atoms)
            .take(4)
            .collect();
        self.selected_part = bundle.edits.selected_part;
        self.active_mate_idx = bundle
            .edits
            .active_mate_idx
            .min(self.assembly.mates.len().saturating_sub(1));

        self.view.slice_x = bundle.view.slices[0].clamp(0.05, 1.0);
        self.view.slice_y = bundle.view.slices[1].clamp(0.05, 1.0);
        self.view.slice_z = bundle.view.slices[2].clamp(0.05, 1.0);
        self.view.cut_housing_only = bundle.view.cut_housing_only;
        self.view.hide_hydrogens = bundle.view.hide_hydrogens;
        self.view.render_style = RenderStyle::from_index(bundle.view.render_style_idx);
        self.view.lens = ViewportLens::from_index(bundle.view.lens_idx);
        self.view.overlay_bearing_clearance = bundle.view.overlay_bearing_clearance;
        self.view.overlay_joint_drives = bundle.view.overlay_joint_drives;
        self.view.overlay_reactive_events = bundle.view.overlay_reactive_events;
        self.view.active_mate_idx = self.active_mate_idx;

        if let Some(ref mut renderer) = self.renderer {
            renderer.camera.target = Vec3::from_array(bundle.view.camera_target);
            renderer.camera.yaw = bundle.view.camera_yaw;
            renderer.camera.pitch = bundle.view.camera_pitch.clamp(-1.52, 1.52);
            renderer.camera.distance = renderer.camera.clamp_distance(bundle.view.camera_distance);
            self.pending_refit = false;
            self.pending_camera_pose = None;
        } else {
            self.pending_refit = false;
            self.pending_camera_pose = Some(CameraBookmark {
                name: "Startup Pose".to_string(),
                target: bundle.view.camera_target,
                yaw: bundle.view.camera_yaw,
                pitch: bundle.view.camera_pitch,
                distance: bundle.view.camera_distance,
            });
        }

        self.undo_stack.clear();
        self.redo_stack.clear();
        self.recipe_undo_stack.clear();
        self.recipe_redo_stack.clear();
        self.swept_drc = None;
        self.dfm = None;
        self.pmf_curve = None;
        self.trajectory = None;
        self.recompute_active_forces();
        self.gpu_dirty = true;

        Ok(WorkbenchMode::from_slug(&bundle.view.workbench_mode))
    }

    /// Saves the current 3D camera viewpoint as a named bookmark for `.eutactic` projects.
    pub fn add_camera_bookmark(&mut self, name: impl Into<String>) {
        let (target, yaw, pitch, distance) =
            self.renderer
                .as_ref()
                .map_or(([0.0, 0.0, 0.0], 0.65, 0.42, 78.0), |r| {
                    (
                        r.camera.target.to_array(),
                        r.camera.yaw,
                        r.camera.pitch,
                        r.camera.distance,
                    )
                });
        self.camera_bookmarks.push(CameraBookmark {
            name: name.into(),
            target,
            yaw,
            pitch,
            distance,
        });
    }

    /// Moves the live 3D camera to a previously saved [`CameraBookmark`].
    pub fn jump_to_camera_bookmark(&mut self, idx: usize) -> bool {
        let Some(bm) = self.camera_bookmarks.get(idx).cloned() else {
            return false;
        };
        if let Some(ref mut renderer) = self.renderer {
            renderer.camera.target = Vec3::from_array(bm.target);
            renderer.camera.yaw = bm.yaw;
            renderer.camera.pitch = bm.pitch.clamp(-1.52, 1.52);
            renderer.camera.distance = renderer.camera.clamp_distance(bm.distance);
            self.zoom_gesture_anchor = None;
            return true;
        }
        false
    }

    /// Removes a saved [`CameraBookmark`] by index.
    pub fn remove_camera_bookmark(&mut self, idx: usize) -> Option<CameraBookmark> {
        if idx < self.camera_bookmarks.len() {
            Some(self.camera_bookmarks.remove(idx))
        } else {
            None
        }
    }

    /// Applies updated [`UserPreferences`] to the active workbench state.
    pub fn apply_preferences(&mut self, prefs: UserPreferences, save: bool) {
        let prefs = prefs.sanitized();
        let force_changed = self.force_model != prefs.default_force_model;
        let limit_changed = self.preferences.frame_rate_limit != prefs.frame_rate_limit;
        self.length_unit = prefs.length_unit;
        self.view.render_style = prefs.default_render_style;
        self.view.cut_housing_only = prefs.cut_housing_only;
        self.view.hide_hydrogens = prefs.hide_hydrogens;
        self.view.show_cutaway_frame = prefs.show_cutaway_frame;
        self.view.pathtrace_denoiser =
            if prefs.pathtrace_denoiser && cfg!(feature = "bundled-denoiser") {
                crate::pathtracer_denoiser::DenoiserMode::Neural
            } else {
                crate::pathtracer_denoiser::DenoiserMode::Off
            };
        self.view.cavity_ao = prefs
            .cavity_ao_mode
            .effective(cfg!(feature = "bundled-cavity-ao"));
        self.use_neural_fire_warmstart = prefs.use_neural_fire_warmstart;
        self.polar_charge_mode = prefs
            .polar_charge_mode
            .effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some());
        self.cached_charges_key = None;
        if self.preferences.default_reactive_backend != prefs.default_reactive_backend {
            self.reactive_backend = prefs.default_reactive_backend;
            self.mechanosynth_backend = prefs.default_reactive_backend;
        }
        self.mate_gizmo_until = None;
        self.view.show_mate_gizmo = prefs.mate_gizmo_mode == MateGizmoMode::Always;
        self.preferences = prefs;
        if limit_changed {
            self.cli_frame_rate_override = None;
        }
        if force_changed {
            self.force_model = self.preferences.default_force_model;
            self.recompute_active_forces();
        }
        self.gpu_dirty = true;
        if save {
            self.save_preferences_if_enabled();
        }
    }

    /// Recomputes cached per-atom partial charges (`e`) whenever `(geometry_rev, polar_charge_mode)`
    /// changed (`O(N)`, zero recomputation on camera orbits or selection clicks).
    pub fn ensure_partial_charges(&mut self) {
        let key = (self.geometry_rev, self.polar_charge_mode);
        if self.cached_charges_key == Some(key)
            && self.cached_partial_charges.len() == self.assembly.atoms.len()
        {
            return;
        }
        let raw =
            eutactic_phys::compute_partial_charges(&self.assembly, self.polar_charge_mode, None);
        self.cached_partial_charges = raw.into_iter().map(|q| q as f32).collect();
        self.cached_charges_key = Some(key);
    }

    /// Switches the active partial atomic charge model (`Neural` DFT-trained / `Gasteiger` / `Off`),
    /// persists it to [`UserPreferences`], refreshes cached charges, and marks the 3D viewport dirty.
    pub fn set_polar_charge_mode(&mut self, mode: eutactic_phys::PartialChargeMode) {
        let eff = mode.effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some());
        self.polar_charge_mode = eff;
        self.preferences.polar_charge_mode = eff;
        self.cached_charges_key = None;
        if self.view.lens == ViewportLens::SurfaceCharge || self.view.selected_atom.is_some() {
            self.ensure_partial_charges();
        }
        self.save_preferences_if_enabled();
        self.gpu_dirty = true;
    }

    /// Briefly illuminates the 3D mate axis gizmo when in [`MateGizmoMode::WhileScrubbing`].
    pub fn pulse_mate_gizmo(&mut self) {
        if self.preferences.mate_gizmo_mode == MateGizmoMode::WhileScrubbing {
            self.mate_gizmo_until = Some(Instant::now() + Duration::from_millis(1_600));
            if !self.view.show_mate_gizmo {
                self.view.show_mate_gizmo = true;
                self.gpu_dirty = true;
            }
        }
    }

    /// Toggles pinned mate axis gizmo visibility (`Always` ↔ `WhileScrubbing`).
    pub fn toggle_mate_gizmo(&mut self) -> MateGizmoMode {
        let next = if self.preferences.mate_gizmo_mode == MateGizmoMode::Always {
            MateGizmoMode::WhileScrubbing
        } else {
            MateGizmoMode::Always
        };
        self.preferences.mate_gizmo_mode = next;
        self.mate_gizmo_until = None;
        self.view.show_mate_gizmo = next == MateGizmoMode::Always;
        self.gpu_dirty = true;
        self.save_preferences_if_enabled();
        next
    }

    /// Updates cutaway plane boundary frame visibility and persists the preference.
    pub fn set_cutaway_frame(&mut self, enabled: bool) {
        self.preferences.show_cutaway_frame = enabled;
        self.view.show_cutaway_frame = enabled;
        self.gpu_dirty = true;
        self.save_preferences_if_enabled();
    }

    /// Returns the currently selected [`TwoScaleDeltaPotential`] (if not in `UFF Baseline` mode).
    #[must_use]
    pub fn selected_delta(&self) -> Option<Arc<TwoScaleDeltaPotential>> {
        match self.force_model {
            ForceModelKind::UffBaseline => None,
            ForceModelKind::BundledAireboDelta => self.bundled_delta.clone(),
            ForceModelKind::BundledDftHeteroDelta => self.bundled_dft_delta.clone(),
            ForceModelKind::CustomDelta => self
                .custom_delta
                .clone()
                .or_else(|| self.bundled_dft_delta.clone())
                .or_else(|| self.bundled_delta.clone()),
        }
    }

    /// Returns the active [`TwoScaleDeltaPotential`] if selected and compatible with every element
    /// in `assembly`, plus an optional plain-language fallback notice otherwise.
    #[must_use]
    pub fn active_delta_for_assembly(
        &self,
        assembly: &Assembly,
    ) -> (Option<Arc<TwoScaleDeltaPotential>>, Option<String>) {
        let Some(delta) = self.selected_delta() else {
            return (None, None);
        };
        let elements: Vec<Element> = assembly.atoms.iter().map(|a| a.element).collect();
        match delta.check_elements_supported(&elements) {
            Ok(()) => (Some(delta), None),
            Err(el) => (
                None,
                Some(format!(
                    "Loaded Δ-NN weights support {} only; using UFF Baseline because this assembly contains {} ({}).",
                    delta.supported_species_label(),
                    el.display_name(),
                    el.symbol()
                )),
            ),
        }
    }

    /// Short plain-language label of the force model currently applied to `self.assembly`.
    #[must_use]
    pub fn effective_force_model_label(&self) -> String {
        if self.force_model == ForceModelKind::UffBaseline || self.force_model_notice.is_some() {
            return "UFF Baseline".to_string();
        }
        match self.force_model {
            ForceModelKind::UffBaseline => "UFF Baseline".to_string(),
            ForceModelKind::BundledAireboDelta => "Two-Scale Δ-NN (AIREBO)".to_string(),
            ForceModelKind::BundledDftHeteroDelta => "Two-Scale Δ-NN (DFT 9-Elem)".to_string(),
            ForceModelKind::CustomDelta => self
                .custom_delta_label
                .clone()
                .unwrap_or_else(|| "Custom Δ-NN".to_string()),
        }
    }

    /// Parses and activates a custom [`TwoScaleDeltaPotential`] `.edelta` binary or JSON weight pack.
    pub fn load_custom_delta_bytes(
        &mut self,
        label: String,
        bytes: &[u8],
    ) -> Result<String, String> {
        let pot = TwoScaleDeltaPotential::from_bytes(bytes)
            .map_err(|e| format!("Invalid Δ-NN weight pack: {e}"))?;
        let summary = format!(
            "{} ({}, {} params)",
            pot.metadata.name,
            pot.supported_species_label(),
            format_count(pot.parameter_count())
        );
        self.custom_delta = Some(Arc::new(pot));
        self.custom_delta_label = Some(label);
        self.force_model = ForceModelKind::CustomDelta;
        self.recompute_active_forces();
        if self.has_machine_sim() {
            self.init_machine_sim();
        }
        Ok(summary)
    }

    /// Parses and activates a custom [`TwoScaleDeltaPotential`] JSON weight pack.
    pub fn load_custom_delta_json(&mut self, label: String, json: &str) -> Result<String, String> {
        self.load_custom_delta_bytes(label, json.as_bytes())
    }

    /// Re-evaluates forces and energetics on `self.assembly` using the active force model.
    pub fn recompute_active_forces(&mut self) {
        self.pmf_curve = None;
        if self.assembly.atoms.len() > 50_000 {
            let (_, notice) = self.active_delta_for_assembly(&self.assembly);
            self.force_model_notice = notice;
            self.energy = EnergyBreakdown::default();
            self.per_atom_strain_ev.clear();
            self.per_atom_force_mag.clear();
            self.is_relaxed = false;
            return;
        }
        let topo = ForceFieldTopology::from_assembly(&self.assembly, &[]);
        let posed = self.assembly.posed_positions();
        let (active_delta, notice) = self.active_delta_for_assembly(&self.assembly);
        self.force_model_notice = notice;
        let eval = if let Some(ref d) = active_delta {
            let elements: Vec<Element> = self.assembly.atoms.iter().map(|a| a.element).collect();
            let part_ids: Vec<u16> = self.assembly.atoms.iter().map(|a| a.part_id).collect();
            evaluate_forces_with_two_scale_delta(&topo, &posed, &elements, &part_ids, d)
                .unwrap_or_else(|_| evaluate_forces(&topo, &posed))
        } else {
            evaluate_forces(&topo, &posed)
        };
        self.per_atom_strain_ev = eval.per_atom_strain_ev;
        self.per_atom_force_mag = eval.per_atom_force_mag;
        self.energy = eval.energy;
        self.gpu_dirty = true;
    }

    /// Re-runs Atomic DRC and force evaluation at the current kinematic mate pose.
    pub fn refresh_pose_and_drc(&mut self) {
        self.pending_pose_eval_at = None;
        self.machine_part_transforms.clear();
        self.machine_transforms_dirty = false;
        if self.assembly.atoms.len() <= 200_000 {
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
        }
        if self.assembly.atoms.len() <= 50_000 {
            let topo = ForceFieldTopology::from_assembly(&self.assembly, &[]);
            let posed = self.assembly.posed_positions();
            let (active_delta, notice) = self.active_delta_for_assembly(&self.assembly);
            self.force_model_notice = notice;
            let eval = if let Some(ref d) = active_delta {
                let elements: Vec<Element> =
                    self.assembly.atoms.iter().map(|a| a.element).collect();
                let part_ids: Vec<u16> = self.assembly.atoms.iter().map(|a| a.part_id).collect();
                evaluate_forces_with_two_scale_delta(&topo, &posed, &elements, &part_ids, d)
                    .unwrap_or_else(|_| evaluate_forces(&topo, &posed))
            } else {
                evaluate_forces(&topo, &posed)
            };
            self.per_atom_strain_ev = eval.per_atom_strain_ev;
            self.per_atom_force_mag = eval.per_atom_force_mag;
            self.energy = eval.energy;
        }
        self.gpu_dirty = true;
    }

    /// Zero-stall interactive kinematic mate scrubber for the Inspector slider.
    ///
    /// Pauses any active live simulation playback so the scrubber never fights the simulator,
    /// pushes `< 1 KB` GPU `part_transforms` (`< 5 µs`, zero `atom_buf` rewrite, zero cavity AO
    /// rebake), synchronizes any initialized M11 multibody simulator without breaking First-Law
    /// energy accounting, and schedules a debounced off-thread Atomic DRC + force evaluation.
    ///
    /// Returns `true` when an active playback state transitioned from playing to paused (so the
    /// caller can refresh Play/Pause controls once without rebuilding the shell on every drag tick).
    pub fn scrub_mate_scalar(&mut self, mate_idx: usize, value: f64) -> bool {
        let was_playing = self.machine_playing || self.traj_playing || self.factory_playing;
        let current = self
            .assembly
            .mates
            .get(mate_idx)
            .and_then(eutactic_core::KinematicMate::scalar_range)
            .map(|(v, _, _, _)| v);
        if !was_playing && current.is_some_and(|cur| (cur - value).abs() < 1e-5) {
            return false;
        }

        self.machine_playing = false;
        self.traj_playing = false;
        self.factory_playing = false;

        self.assembly.set_mate_scalar(mate_idx, value);

        self.reclaim_machine_sim();
        let mate_transforms = || -> Vec<[[f32; 4]; 4]> {
            self.assembly
                .part_rigid_transforms()
                .into_iter()
                .map(eutactic_phys::rigid_to_mat4_f32)
                .collect()
        };
        if let Some(ref mut sim) = self.machine_sim {
            if sim.sync_from_assembly_mates(&self.assembly) {
                self.machine_part_transforms = sim.compute_part_transforms_f32();
                self.machine_telemetry = Some(sim.telemetry());
                self.refresh_machine_ui_snapshot();
            } else {
                self.machine_part_transforms = mate_transforms();
            }
        } else {
            self.machine_part_transforms = mate_transforms();
        }
        self.machine_transforms_dirty = true;
        self.pulse_mate_gizmo();
        self.pending_pose_eval_at = Some(Instant::now() + Duration::from_millis(180));
        was_playing
    }

    /// Jumps a kinematic mate to `value` with immediate `< 5 µs` GPU transform update and
    /// non-blocking off-thread DRC + force refresh (used by PMF click-to-jump and swept findings).
    pub fn jump_mate_scalar(&mut self, mate_idx: usize, value: f64) {
        let _ = self.scrub_mate_scalar(mate_idx, value);
        if !self.worker.is_busy() {
            self.pending_pose_eval_at = None;
            let delta = self.selected_delta();
            self.worker.submit_pose_eval(self.assembly.clone(), delta);
        } else {
            self.pending_pose_eval_at = Some(Instant::now());
        }
    }

    /// Submits a background rebuild for `self.params` (or `self.active_recipe` when in recipe mode).
    pub fn request_rebuild(&mut self, refit: bool) {
        self.request_rebuild_inner(refit, false);
    }

    /// Submits a background rebuild while preserving the bi-directional Undo/Redo history
    /// (used by visual part authoring, click-to-mate, and 3D transform gizmo commits).
    pub fn request_rebuild_preserving_undo(&mut self, refit: bool) {
        self.request_rebuild_inner(refit, true);
    }

    fn request_rebuild_inner(&mut self, refit: bool, preserve_undo: bool) {
        self.recipe_rev = self.recipe_rev.wrapping_add(1);
        self.pending_refit = self.pending_refit || refit;
        self.build_error = None;
        self.is_relaxed = false;
        self.dfm = None;
        self.swept_drc = None;
        self.active_subbox = None;
        self.subbox_calibration = None;
        self.reactive_report = None;
        self.ref_dynamic_bonds.clear();
        self.frame_dynamic_bonds.clear();
        self.frame_bond_diff = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.last_md_temp_k = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.is_standalone_assembly = false;
        if !preserve_undo {
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.recipe_undo_stack.clear();
            self.recipe_redo_stack.clear();
            self.active_mate_idx = 0;
            self.view.active_mate_idx = 0;
        }
        self.clear_caliper();
        let delta = self.selected_delta();
        if let Some(ref recipe) = self.active_recipe {
            self.worker
                .submit_recipe_build(recipe.clone(), 5_000_000, delta);
        } else {
            self.worker.submit_build(self.params, 5_000_000, delta);
        }
    }

    /// Loads a declarative recipe from `text` and optional disk `path`, triggering a background build.
    pub fn load_recipe_text(
        &mut self,
        text: &str,
        path: Option<PathBuf>,
        refit: bool,
    ) -> Result<AssemblyRecipe, String> {
        let fmt = path.as_deref().map(RecipeFormat::from_path);
        let mut recipe = AssemblyRecipe::parse_str(text, fmt).map_err(|e| e.to_string())?;
        recipe.base_dir = path
            .as_deref()
            .and_then(std::path::Path::parent)
            .map(std::path::Path::to_path_buf);
        self.push_undo_snapshot();
        self.last_recipe_fingerprint = Some(recipe_fingerprint(text));
        self.active_recipe = Some(recipe.clone());
        self.active_recipe_path = path;
        self.recipe_error = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.is_standalone_assembly = false;
        self.active_mate_idx = 0;
        self.view.active_mate_idx = 0;
        self.clear_caliper();
        self.request_rebuild_preserving_undo(refit);
        Ok(recipe)
    }

    /// Returns a filesystem-safe export slug matching the active imported file, recipe, or preset.
    #[must_use]
    pub fn active_export_slug(&self) -> String {
        let raw = if self.is_imported_or_standalone() {
            self.last_import_filename
                .as_deref()
                .and_then(|f| std::path::Path::new(f).file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or(&self.assembly.name)
        } else if let Some(ref path) = self.active_recipe_path {
            path.file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.strip_suffix(".eutactic").unwrap_or(s))
                .unwrap_or(&self.assembly.name)
        } else if let Some(ref recipe) = self.active_recipe {
            &recipe.name
        } else {
            return self.params.kind().cli_slug().to_string();
        };
        let mut slug = String::with_capacity(raw.len());
        let mut prev_dash = false;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_dash = false;
            } else if !prev_dash && !slug.is_empty() {
                slug.push('-');
                prev_dash = true;
            }
        }
        let slug = slug.trim_matches('-').to_string();
        if slug.is_empty() {
            self.params.kind().cli_slug().to_string()
        } else {
            slug
        }
    }

    /// Synchronizes `self.caliper_atoms` into `self.view` for 3D halo & strut rendering.
    pub fn sync_caliper_to_view(&mut self) {
        let mut arr = [None; 4];
        for (slot, &idx) in arr.iter_mut().zip(self.caliper_atoms.iter()) {
            *slot = Some(idx);
        }
        self.view.caliper_atoms = arr;
        self.view.selected_atom = self.caliper_atoms.last().copied();
        self.gpu_dirty = true;
    }

    /// Clears the active assembly part selection, turning off any part-targeted Translate/Rotate
    /// transform gizmo while preserving freehand Draw/ShapeFill/Sculpt tools.
    pub fn deselect_part(&mut self) {
        if self.selected_part.take().is_some()
            && matches!(
                self.transform_gizmo_mode,
                crate::renderer::TransformGizmoMode::Translate
                    | crate::renderer::TransformGizmoMode::Rotate
            )
        {
            self.transform_gizmo_mode = crate::renderer::TransformGizmoMode::Off;
            self.transform_gizmo_axis = None;
            self.gpu_dirty = true;
        }
    }

    /// Updates the 3D caliper / atom selection from a viewport click (`append = true` on `Shift+Click`).
    pub fn select_atom_for_caliper(&mut self, picked: Option<usize>, append: bool) {
        self.batch_selected_atoms.clear();
        match picked {
            None => {
                if !append {
                    self.caliper_atoms.clear();
                    if !matches!(
                        self.transform_gizmo_mode,
                        crate::renderer::TransformGizmoMode::Draw
                            | crate::renderer::TransformGizmoMode::ShapeFill
                            | crate::renderer::TransformGizmoMode::Sculpt
                    ) {
                        self.deselect_part();
                    }
                }
            }
            Some(idx) => {
                if !append {
                    self.caliper_atoms.clear();
                    self.caliper_atoms.push(idx);
                    if let Some(atom) = self.assembly.atoms.get(idx) {
                        self.selected_part = Some(atom.part_id);
                        self.playbook_picked_3d = true;
                    }
                } else if let Some(pos) = self.caliper_atoms.iter().position(|&a| a == idx) {
                    self.caliper_atoms.remove(pos);
                } else {
                    if self.caliper_atoms.len() >= 4 {
                        self.caliper_atoms.remove(0);
                    }
                    self.caliper_atoms.push(idx);
                }
            }
        }
        self.sync_caliper_to_view();
    }

    /// Selects every atom belonging to `part_id` for batch direct editing.
    pub fn select_part_atoms(&mut self, part_id: u16) -> usize {
        self.batch_selected_atoms = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.part_id == part_id).then_some(i))
            .collect();
        if let Some(&first) = self.batch_selected_atoms.first() {
            self.view.selected_atom = Some(first);
        }
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Selects every atom matching `element` across the active assembly for batch direct editing.
    pub fn select_element_atoms(&mut self, element: Element) -> usize {
        self.batch_selected_atoms = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element == element).then_some(i))
            .collect();
        if let Some(&first) = self.batch_selected_atoms.first() {
            self.view.selected_atom = Some(first);
        }
        self.gpu_dirty = true;
        self.batch_selected_atoms.len()
    }

    /// Returns the effective target atom list for direct edits (batch selection if non-empty, else caliper selection).
    #[must_use]
    pub fn active_edit_atoms(&self) -> Vec<usize> {
        if !self.batch_selected_atoms.is_empty() {
            self.batch_selected_atoms.clone()
        } else {
            self.caliper_atoms.clone()
        }
    }

    /// Returns the clamped active kinematic mate index, if the assembly has any movable mate.
    #[must_use]
    pub fn clamped_mate_index(&self) -> Option<usize> {
        if self.assembly.mates.is_empty() {
            return None;
        }
        let idx = self.active_mate_idx.min(self.assembly.mates.len() - 1);
        if self.assembly.mates[idx].scalar_range().is_some() {
            Some(idx)
        } else {
            self.assembly
                .mates
                .iter()
                .position(|m| m.scalar_range().is_some())
        }
    }

    /// Clears all selected atoms and 3D caliper highlights.
    pub fn clear_caliper(&mut self) {
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.sync_caliper_to_view();
    }

    /// Imports an external atomic structure (`.xyz`, `.pdb`, `.mmp`, or LAMMPS `.data`) directly
    /// into the workbench, running Atomic DRC and force evaluation immediately.
    pub fn import_structure_text(
        &mut self,
        filename: &str,
        content: &str,
    ) -> Result<ImportSummary, String> {
        let stem = std::path::Path::new(filename)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Imported Structure".to_string());
        let start = Instant::now();
        let (asm, summary) =
            import_structure_str(&stem, Some(filename), content, &ImportOptions::default())
                .map_err(|e| e.to_string())?;
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.recipe_error = None;
        self.build_error = None;
        self.is_relaxed = false;
        self.swept_drc = None;
        self.dfm = None;
        self.active_subbox = None;
        self.subbox_calibration = None;
        self.reactive_report = None;
        self.ref_dynamic_bonds.clear();
        self.frame_dynamic_bonds.clear();
        self.frame_bond_diff = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.last_md_temp_k = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.active_mate_idx = 0;
        self.view.active_mate_idx = 0;
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.assembly = asm;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.passivation = PassivationStats::default();
        self.last_import_summary = Some(summary.clone());
        self.last_import_filename = Some(filename.to_string());
        self.is_standalone_assembly = true;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_playing = false;
        self.machine_part_transforms.clear();
        self.machine_fluid_sites.clear();
        self.factory_playing = false;
        self.factory_scene_mounted = false;
        self.factory_saved_design_assembly = None;
        self.selected_part = None;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        self.last_build_ms = start.elapsed().as_secs_f64() * 1_000.0;
        self.pending_refit = true;
        self.gpu_dirty = true;
        Ok(summary)
    }

    /// Applies a direct atomic edit with bounded undo snapshot capture and live DRC/force refresh.
    pub fn apply_direct_edit(&mut self, op: &AtomicEditOp) -> AtomicEditSummary {
        self.push_undo_snapshot();
        let summary = apply_atomic_edit(&mut self.assembly, op);
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if matches!(
            op,
            AtomicEditOp::DeleteAtoms { .. } | AtomicEditOp::DeletePart { .. }
        ) {
            self.caliper_atoms.clear();
            self.batch_selected_atoms.clear();
        } else {
            let n = self.assembly.atoms.len();
            self.caliper_atoms.retain(|&idx| idx < n);
            self.batch_selected_atoms.retain(|&idx| idx < n);
        }
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        summary
    }

    /// Pushes paired assembly & recipe snapshots onto the bounded 20-step Undo stack.
    pub fn push_undo_snapshot(&mut self) {
        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
            if !self.recipe_undo_stack.is_empty() {
                self.recipe_undo_stack.remove(0);
            }
        }
        self.undo_stack.push(self.assembly.clone());
        self.recipe_undo_stack.push(self.active_recipe.clone());
        self.redo_stack.clear();
        self.recipe_redo_stack.clear();
    }

    /// Discards the most recent paired undo snapshot (used when a direct edit aborts cleanly).
    fn discard_last_undo_snapshot(&mut self) {
        let _ = self.undo_stack.pop();
        let _ = self.recipe_undo_stack.pop();
    }

    /// Rolls back a failed recipe mutation, restoring any auto-forked `active_recipe` and
    /// popping the paired undo snapshot.
    fn rollback_failed_recipe_edit(&mut self) {
        let _ = self.undo_stack.pop();
        if let Some(prev_rec) = self.recipe_undo_stack.pop() {
            self.active_recipe = prev_rec;
        }
    }

    /// Reverts the most recent direct atomic or visual CAD edit snapshot, returning `true` if restored.
    pub fn undo_direct_edit(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let prev_rec = self.recipe_undo_stack.pop();
        if self.redo_stack.len() >= 20 {
            self.redo_stack.remove(0);
            if !self.recipe_redo_stack.is_empty() {
                self.recipe_redo_stack.remove(0);
            }
        }
        self.redo_stack.push(self.assembly.clone());
        self.recipe_redo_stack.push(self.active_recipe.clone());
        self.assembly = prev;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if let Some(rec_opt) = prev_rec {
            self.active_recipe = rec_opt;
        }
        if self.active_recipe.is_some()
            || (!self.assembly.atoms.is_empty()
                && self.last_import_filename.as_deref() == Some("Freehand Canvas"))
        {
            self.is_standalone_assembly = false;
            self.last_import_filename = None;
        }
        if let Some(sel) = self.selected_part
            && usize::from(sel) >= self.assembly.parts.len()
        {
            self.selected_part = self.assembly.parts.first().map(|p| p.id);
        }
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        true
    }

    /// Re-applies the most recently undone direct atomic or visual CAD edit snapshot.
    pub fn redo_direct_edit(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let next_rec = self.recipe_redo_stack.pop();
        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
            if !self.recipe_undo_stack.is_empty() {
                self.recipe_undo_stack.remove(0);
            }
        }
        self.undo_stack.push(self.assembly.clone());
        self.recipe_undo_stack.push(self.active_recipe.clone());
        self.assembly = next;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        if let Some(rec_opt) = next_rec {
            self.active_recipe = rec_opt;
        }
        if self.active_recipe.is_some() {
            self.is_standalone_assembly = false;
            self.last_import_filename = None;
        } else if self.assembly.atoms.is_empty() && self.assembly.name == "Freehand Canvas" {
            self.is_standalone_assembly = true;
            self.last_import_filename = Some("Freehand Canvas".to_string());
        }
        if let Some(sel) = self.selected_part
            && usize::from(sel) >= self.assembly.parts.len()
        {
            self.selected_part = self.assembly.parts.first().map(|p| p.id);
        }
        self.caliper_atoms.clear();
        self.batch_selected_atoms.clear();
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();
        true
    }

    /// Converts the active built-in preset into an editable `.eutactic.toml` recipe AST,
    /// returning `(recipe_name, formatted_toml)`.
    pub fn fork_preset_as_editable_recipe(&mut self) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let rec = preset_to_editable_recipe(&self.params);
        let name = rec.name.clone();
        let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
        self.active_recipe = Some(rec);
        self.active_recipe_path = None;
        self.recipe_error = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.is_standalone_assembly = false;
        self.request_rebuild_preserving_undo(false);
        Ok((name, toml))
    }

    /// Verifies that the active document supports recipe-only parametric mutations without
    /// silently overwriting an imported file or procedural showcase preset.
    fn check_editable_recipe_allowed(&self, action_label: &str) -> Result<(), String> {
        match self.document_source_kind() {
            DocumentSourceKind::Recipe => Ok(()),
            DocumentSourceKind::Preset(kind) if preset_has_exact_recipe(kind) => Ok(()),
            DocumentSourceKind::ImportedStandalone => Err(format!(
                "{action_label} requires a parametric crystal recipe. Imported structures support direct atomic editing, mates, and simulation."
            )),
            DocumentSourceKind::Preset(_) => Err(format!(
                "{action_label} requires an editable recipe (click Fork or File → New Machine…)."
            )),
        }
    }

    /// Returns a mutable handle to the active declarative [`AssemblyRecipe`], auto-forking only
    /// when the current document is a recipe-exact built-in preset. Never overwrites imported
    /// files or procedural showcase presets.
    fn require_editable_recipe_mut(
        &mut self,
        action_label: &str,
    ) -> Result<&mut AssemblyRecipe, String> {
        self.check_editable_recipe_allowed(action_label)?;
        if self.active_recipe.is_none() {
            let rec = preset_to_editable_recipe(&self.params);
            self.active_recipe = Some(rec);
            self.active_recipe_path = None;
            self.recipe_error = None;
            self.last_import_summary = None;
            self.last_import_filename = None;
            self.is_standalone_assembly = false;
        }
        self.active_recipe
            .as_mut()
            .ok_or_else(|| "Active editable recipe is unavailable.".to_string())
    }

    /// Focuses the 3D camera smoothly onto atom `atom_idx` in posed world coordinates.
    pub fn focus_atom(&mut self, atom_idx: usize) {
        let posed = self.assembly.posed_positions();
        if let Some(&p) = posed.get(atom_idx)
            && let Some(r) = self.renderer.as_mut()
        {
            r.camera.target = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        }
    }

    /// Returns `true` when `part_id` is currently the only visible part in a multi-part assembly.
    #[must_use]
    pub fn is_part_isolated(&self, part_id: u16) -> bool {
        self.assembly.parts.len() > 1
            && self
                .assembly
                .parts
                .iter()
                .all(|p| p.visible == (p.id == part_id))
    }

    /// Toggles solo visibility on `part_id` (hides all other parts, or restores all parts if already isolated).
    pub fn toggle_isolate_part(&mut self, part_id: u16) -> String {
        if self.assembly.parts.len() <= 1 {
            return "Single-part assembly (nothing else to isolate).".to_string();
        }
        let already_isolated = self.is_part_isolated(part_id);
        let part_name = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());
        for p in &mut self.assembly.parts {
            p.visible = already_isolated || p.id == part_id;
        }
        self.gpu_dirty = true;
        self.playbook_picked_3d = true;
        if already_isolated {
            format!("Showing all {} parts", self.assembly.parts.len())
        } else {
            format!("Isolated '{part_name}' (right-click → Show All Parts to restore)")
        }
    }

    /// Smoothly frames the 3D viewport camera around `part_id`'s bounding sphere.
    pub fn focus_part(&mut self, part_id: u16) {
        let posed = self.assembly.posed_positions();
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == part_id {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count > 0
            && let Some(r) = self.renderer.as_mut()
        {
            let c = 0.5 * (min_p + max_p);
            let rad = (0.5 * (max_p - min_p).length()).max(8.0) as f32;
            r.camera
                .focus_point([c.x, c.y, c.z], (rad * 2.8).clamp(18.0, 260.0));
        }
    }

    /// Applies a one-click automated remediation for an Atomic DRC finding.
    pub fn auto_fix_drc_finding(
        &mut self,
        rule: eutactic_core::DrcRule,
        primary_atom: usize,
    ) -> Result<String, String> {
        use eutactic_core::{AtomicEditOp, DrcRule, Passivant};
        let part_id = self
            .assembly
            .atoms
            .get(primary_atom)
            .map_or(0, |a| a.part_id);
        let part_name = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .map_or_else(|| format!("Part {part_id}"), |p| p.name.clone());

        match rule {
            DrcRule::DanglingValence | DrcRule::ColdWeldHazard => {
                let sum = self.apply_direct_edit(&AtomicEditOp::RePassivatePart {
                    part_id,
                    passivant: Passivant::Hydrogen,
                });
                Ok(format!("Passivated '{part_name}' ({})", sum.description))
            }
            DrcRule::BondLengthStrain
            | DrcRule::BondAngleStrain
            | DrcRule::SmallRingStrain
            | DrcRule::IntraPartStericClash => {
                self.request_relax();
                Ok(format!(
                    "Running GPU FIRE relaxation to relieve strain on '{part_name}'"
                ))
            }
            DrcRule::InterPartHardClash
            | DrcRule::InterPartHighDrag
            | DrcRule::SlidingClearanceLoose => {
                self.select_atom_for_caliper(Some(primary_atom), false);
                self.focus_atom(primary_atom);
                self.activate_transform_gizmo_mode(TransformGizmoMode::Translate);
                Ok(format!(
                    "Selected '{part_name}' with Move gizmo — drag arrows to dial clearance into 0.32–0.38 nm"
                ))
            }
            DrcRule::OverCoordinated => {
                self.select_atom_for_caliper(Some(primary_atom), false);
                self.focus_atom(primary_atom);
                Ok(format!(
                    "Focused over-coordinated atom #{} on '{part_name}' for inspection",
                    primary_atom + 1
                ))
            }
        }
    }

    /// Compares an external relaxed structure file (`.mol2`, `.pdb`, `.xyz`, `.data`, `.lammpstrj`)
    /// against the active CAD assembly and caches the verification report for the modal.
    pub fn compare_relaxed_structure_text(
        &mut self,
        relaxed_text: &str,
        filename: &str,
    ) -> Result<RelaxedComparisonReport, String> {
        let report = compare_relaxed_structure(&self.assembly, relaxed_text, filename)?;
        self.roundtrip_report = Some(report.clone());
        Ok(report)
    }

    /// Applies the cached round-trip relaxed coordinates to the active assembly (with full Undo
    /// support) and re-runs Atomic DRC so clearances and bonds update immediately in 3D.
    pub fn apply_roundtrip_relaxed_coordinates(&mut self) -> Result<String, String> {
        let Some(rep) = self.roundtrip_report.clone() else {
            return Err("No relaxed-structure report available to apply.".to_string());
        };
        if rep.relaxed_positions.len() != self.assembly.atoms.len() {
            return Err("Active assembly changed since relaxed comparison was run.".to_string());
        }
        self.push_undo_snapshot();
        apply_relaxed_positions(&mut self.assembly, &rep.relaxed_positions);
        self.drc = run_drc(&self.assembly, &DrcConfig::default());
        self.is_relaxed = true;
        self.gpu_dirty = true;
        Ok(format!(
            "Applied relaxed coordinates from '{}' (RMSD {} · {} DRC {}).",
            rep.source_filename,
            self.length_unit.format_angstrom(rep.overall_rmsd_a),
            self.drc.error_count,
            if self.drc.error_count == 1 {
                "error"
            } else {
                "errors"
            }
        ))
    }

    /// Initializes a brand-new editable nanomechanical machine from `template` (`File → New Machine…`).
    pub fn create_new_machine(
        &mut self,
        template: NewMachineTemplate,
        custom_name: Option<&str>,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let rec = build_new_machine_recipe(template, custom_name);
        let name = rec.name.clone();
        let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
        self.active_recipe = Some(rec);
        self.active_recipe_path = None;
        self.active_project_path = None;
        self.recipe_error = None;
        self.selected_part = Some(0);
        self.active_mate_idx = 0;
        self.view.active_mate_idx = 0;
        self.clear_machine_sim();
        self.machine_fluid_sites.clear();
        self.machine_playing = false;
        self.request_rebuild_preserving_undo(true);
        Ok((name, toml))
    }

    /// Returns `true` when visual CAD authoring actions should mutate `self.assembly` directly
    /// rather than auto-forking into a generic starter recipe (true for imported `.pdb`/`.mmp`
    /// structures and procedural showcase presets whose geometry is not represented 1:1 by
    /// `preset_to_editable_recipe`).
    #[must_use]
    pub fn should_edit_assembly_directly(&self) -> bool {
        match self.document_source_kind() {
            DocumentSourceKind::Recipe => false,
            DocumentSourceKind::ImportedStandalone => true,
            DocumentSourceKind::Preset(kind) => !preset_has_exact_recipe(kind),
        }
    }

    /// Adds a visual CAD primitive part to the active recipe (or directly onto the live assembly
    /// for procedural showcase presets and imported structures), placing it at a non-clashing `+X`
    /// clearance offset (or coaxially for `AutoFitCntSleeve`).
    pub fn visual_add_part(
        &mut self,
        template: VisualPartTemplate,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let (offset, around_r) = if template == VisualPartTemplate::AutoFitCntSleeve {
            // Auto-fit coaxially around the currently selected part's inner bore or outer radius.
            let sel_pid = self
                .selected_part
                .or_else(|| self.assembly.parts.first().map(|p| p.id))
                .unwrap_or(0);
            let posed = self.assembly.posed_positions();
            let mut min_p = DVec3::splat(f64::INFINITY);
            let mut max_p = DVec3::splat(f64::NEG_INFINITY);
            let mut count = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == sel_pid {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                    count += 1;
                }
            }
            if count > 0 {
                let center = 0.5 * (min_p + max_p);
                let mut min_r = f64::INFINITY;
                let mut max_r = 0.0_f64;
                for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                    if a.part_id == sel_pid {
                        let r = (p.x - center.x).hypot(p.y - center.y);
                        min_r = min_r.min(r);
                        max_r = max_r.max(r);
                    }
                }
                // If the selected part has a hollow bore (`min_r >= 7.0`), fit the CNT inside the bore;
                // otherwise place it cleanly beside the assembly sized to clear `max_r`.
                if min_r >= 7.0 && min_r.is_finite() {
                    (center.to_array(), Some(min_r))
                } else {
                    let x_off = self
                        .assembly
                        .posed_bounds()
                        .map_or(0.0, |bb| bb.max.x + max_r.max(10.0) + 5.2);
                    ([x_off, 0.0, 0.0], Some(max_r.max(10.2)))
                }
            } else {
                ([0.0, 0.0, 0.0], Some(10.2))
            }
        } else {
            let est_r = match template {
                VisualPartTemplate::DiamondTube => 18.0,
                VisualPartTemplate::FlexureBlade | VisualPartTemplate::LinearGuideRail => 16.5,
                VisualPartTemplate::DiamondGear => 13.6,
                VisualPartTemplate::DiamondCone => 9.0,
                VisualPartTemplate::DiamondBox => 8.5,
                VisualPartTemplate::DiamondCylinder => 7.5,
                VisualPartTemplate::ChiralCnt | VisualPartTemplate::AutoFitCntSleeve => 6.8,
            };
            let x_offset = self
                .assembly
                .posed_bounds()
                .map_or(0.0, |bb| bb.max.x + est_r + 5.2);
            ([x_offset, 0.0, 0.0], None)
        };
        if self.should_edit_assembly_directly() {
            let mut single = eutactic_cad::build_new_machine_recipe(
                eutactic_cad::NewMachineTemplate::BlankDiamondBlock,
                Some("Direct Part"),
            );
            let new_id = recipe_add_part_with_reference(&mut single, template, offset, around_r);
            let built = match eutactic_cad::build_recipe(&single, &BuildBudget::default()) {
                Ok(b) => b,
                Err(err) => {
                    self.discard_last_undo_snapshot();
                    return Err(format!(
                        "Failed to build {}: {err}",
                        template.display_name()
                    ));
                }
            };
            let new_part_idx = self.assembly.parts.len();
            let new_pid = u16::try_from(new_part_idx).map_err(|_| {
                self.discard_last_undo_snapshot();
                "Maximum part count exceeded.".to_string()
            })?;
            let mut new_meta =
                built
                    .assembly
                    .parts
                    .into_iter()
                    .next()
                    .unwrap_or(eutactic_core::PartMeta {
                        id: new_pid,
                        name: template.display_name().to_string(),
                        material_summary: "Diamondoid".to_string(),
                        visible: true,
                        frozen: false,
                    });
            new_meta.id = new_pid;
            let atom_offset = self.assembly.atoms.len();
            for mut a in built.assembly.atoms {
                a.part_id = new_pid;
                a.stable_id = self.assembly.next_stable_id;
                self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        u32::try_from(b.target() + atom_offset)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
                self.assembly.atoms.push(a);
            }
            self.assembly.parts.push(new_meta);
            self.selected_part = Some(new_pid);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((
                format!("Added {} ({new_id}) to assembly.", template.display_name()),
                String::new(),
            ));
        }
        let rec = match self.require_editable_recipe_mut("Add part") {
            Ok(rec) => rec,
            Err(err) => {
                self.discard_last_undo_snapshot();
                return Err(err);
            }
        };
        let new_id = recipe_add_part_with_reference(rec, template, offset, around_r);
        let new_part_idx = rec.parts.len().saturating_sub(1);
        let toml = match rec.to_toml_string() {
            Ok(t) => t,
            Err(e) => {
                self.rollback_failed_recipe_edit();
                return Err(e.to_string());
            }
        };
        self.selected_part = u16::try_from(new_part_idx).ok();
        self.request_rebuild_preserving_undo(false);
        Ok((
            format!("Added {} ({new_id}) to recipe.", template.display_name()),
            toml,
        ))
    }

    /// Duplicates `part_idx` with a non-clashing `+X` clearance offset and selects the new copy.
    pub fn visual_duplicate_part(&mut self, part_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let pid = u16::try_from(part_idx).unwrap_or(0);
        let posed = self.assembly.posed_positions();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
            }
        }
        let span_x = if max_x > min_x { max_x - min_x } else { 20.0 };
        if self.should_edit_assembly_directly() {
            let Some(orig_meta) = self.assembly.parts.get(part_idx).cloned() else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let new_part_idx = self.assembly.parts.len();
            let Ok(new_pid) = u16::try_from(new_part_idx) else {
                self.discard_last_undo_snapshot();
                return Err("Maximum part count exceeded.".to_string());
            };
            let shift_x = span_x + 4.5;
            let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
            let mut clones: Vec<eutactic_core::Atom> = Vec::new();
            let base_offset = self.assembly.atoms.len();
            for (old_idx, a) in self.assembly.atoms.iter().enumerate() {
                if a.part_id == pid {
                    old_to_new[old_idx] = Some(base_offset + clones.len());
                    let mut c = a.clone();
                    c.part_id = new_pid;
                    c.pos[0] += shift_x;
                    c.stable_id = self.assembly.next_stable_id;
                    self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                    clones.push(c);
                }
            }
            for c in &mut clones {
                let remapped: Vec<eutactic_core::InlineBond> = c
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                        u32::try_from(ni)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                c.bonds.clear();
                for b in remapped {
                    c.bonds.push(b);
                }
            }
            let copy_name = format!("{} (Copy)", orig_meta.name);
            self.assembly.atoms.extend(clones);
            self.assembly.parts.push(eutactic_core::PartMeta {
                id: new_pid,
                name: copy_name.clone(),
                material_summary: orig_meta.material_summary,
                visible: true,
                frozen: orig_meta.frozen,
            });
            self.selected_part = Some(new_pid);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((
                format!("Duplicated {} as {copy_name}.", orig_meta.name),
                String::new(),
            ));
        }
        let rec = match self.require_editable_recipe_mut("Duplicate part") {
            Ok(rec) => rec,
            Err(err) => {
                self.discard_last_undo_snapshot();
                return Err(err);
            }
        };
        let (new_idx, desc) = match recipe_duplicate_part(rec, part_idx, [span_x + 4.5, 0.0, 0.0]) {
            Ok(v) => v,
            Err(err) => {
                self.rollback_failed_recipe_edit();
                return Err(err);
            }
        };
        let toml = match rec.to_toml_string() {
            Ok(t) => t,
            Err(e) => {
                self.rollback_failed_recipe_edit();
                return Err(e.to_string());
            }
        };
        self.selected_part = u16::try_from(new_idx).ok();
        self.request_rebuild_preserving_undo(false);
        Ok((desc, toml))
    }

    /// Updates editable base geometry dimensions of `part_idx` in the active recipe.
    pub fn visual_update_part_geometry(
        &mut self,
        part_idx: usize,
        geom: EditablePartGeometry,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Editing part dimensions")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Editing part dimensions")
            .and_then(|rec| {
                let desc = recipe_update_part_geometry(rec, part_idx, geom)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets exact absolute translation (`Å`) and XYZ Euler rotation (`°`) on `part_idx`.
    pub fn visual_set_part_transform(
        &mut self,
        part_idx: usize,
        translation_a: [f64; 3],
        rotation_deg: [f64; 3],
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Setting parametric part transform")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Setting parametric part transform")
            .and_then(|rec| {
                let desc = recipe_set_part_transform(rec, part_idx, translation_a, rotation_deg)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets the crystallographic Miller plane aligned to `+Z` on crystal part `part_idx`.
    pub fn visual_set_part_miller_align(
        &mut self,
        part_idx: usize,
        miller: Option<[i32; 3]>,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Aligning crystallographic Miller plane")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Aligning crystallographic Miller plane")
            .and_then(|rec| {
                let desc = recipe_set_part_miller_align(rec, part_idx, miller)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Sets or clears a symmetric polar array repeat around `+Z` on `part_idx`.
    pub fn visual_set_part_polar_array(
        &mut self,
        part_idx: usize,
        count: u32,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Applying polar array repeat")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Applying polar array repeat")
            .and_then(|rec| {
                let desc = recipe_set_part_polar_array(rec, part_idx, count, false)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes CSG feature layer `depth` from crystal part `part_idx`.
    pub fn visual_remove_csg_feature(
        &mut self,
        part_idx: usize,
        depth: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing CSG feature")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing CSG feature")
            .and_then(|rec| {
                let desc = recipe_remove_csg_feature(rec, part_idx, depth)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes kinematic mate `mate_idx` from the active recipe and rebuilds.
    pub fn visual_remove_mate(&mut self, mate_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            if mate_idx >= self.assembly.mates.len() {
                self.discard_last_undo_snapshot();
                return Err(format!("Mate index {mate_idx} is out of range."));
            }
            let removed = self.assembly.mates.remove(mate_idx);
            self.assembly.mate_couplings.retain_mut(|c| {
                if c.driver_mate_idx == mate_idx || c.follower_mate_idx == mate_idx {
                    return false;
                }
                if c.driver_mate_idx > mate_idx {
                    c.driver_mate_idx -= 1;
                }
                if c.follower_mate_idx > mate_idx {
                    c.follower_mate_idx -= 1;
                }
                true
            });
            self.active_mate_idx = 0;
            self.view.active_mate_idx = 0;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((format!("Removed mate '{}'.", removed.name()), String::new()));
        }
        let res = self
            .require_editable_recipe_mut("Removing mate")
            .and_then(|rec| {
                let desc = recipe_remove_mate(rec, mate_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.active_mate_idx = 0;
                self.view.active_mate_idx = 0;
                self.clear_machine_sim();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds a region-scoped surface passivation override to `part_idx` in the active recipe.
    pub fn visual_add_passivation_region(
        &mut self,
        part_idx: usize,
        zone: VisualSurfaceZone,
        passivant: RecipePassivantKind,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Adding surface passivation zone")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Adding surface passivation zone")
            .and_then(|rec| {
                let desc = recipe_add_passivation_region(rec, part_idx, zone, passivant)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes surface passivation region `region_idx` from `part_idx`.
    pub fn visual_remove_passivation_region(
        &mut self,
        part_idx: usize,
        region_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing surface passivation zone")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing surface passivation zone")
            .and_then(|rec| {
                let desc = recipe_remove_passivation_region(rec, part_idx, region_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds a valence-safe heteroatomic substitutional doping rule to `part_idx`.
    pub fn visual_add_substitution(
        &mut self,
        part_idx: usize,
        zone: VisualSurfaceZone,
        preset: VisualDopingPreset,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Adding heteroatomic doping rule")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Adding heteroatomic doping rule")
            .and_then(|rec| {
                let desc = recipe_add_substitution(rec, part_idx, zone, preset)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Removes heteroatomic doping rule `sub_idx` from `part_idx`.
    pub fn visual_remove_substitution(
        &mut self,
        part_idx: usize,
        sub_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Removing heteroatomic doping rule")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Removing heteroatomic doping rule")
            .and_then(|rec| {
                let desc = recipe_remove_substitution(rec, part_idx, sub_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Covalently welds `source_part_idx` into `target_part_idx` via `SmoothUnion` / `Union`.
    pub fn visual_weld_crystal_parts(
        &mut self,
        target_part_idx: usize,
        source_part_idx: usize,
        fillet_radius_a: f64,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Welding crystal parts")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Welding crystal parts")
            .and_then(|rec| {
                let desc = recipe_weld_crystal_parts(
                    rec,
                    target_part_idx,
                    source_part_idx,
                    fillet_radius_a,
                )?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                let new_sel = if source_part_idx < target_part_idx {
                    target_part_idx.saturating_sub(1)
                } else {
                    target_part_idx
                };
                self.selected_part = u16::try_from(new_sel).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Carves `cutter_part_idx` out of `target_part_idx` via analytic CSG `Subtract` (`A − B`).
    pub fn visual_subtract_crystal_parts(
        &mut self,
        target_part_idx: usize,
        cutter_part_idx: usize,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Subtracting crystal parts")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Subtracting crystal parts")
            .and_then(|rec| {
                let desc = recipe_subtract_crystal_parts(rec, target_part_idx, cutter_part_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                let new_sel = if cutter_part_idx < target_part_idx {
                    target_part_idx.saturating_sub(1)
                } else {
                    target_part_idx
                };
                self.selected_part = u16::try_from(new_sel).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Links `housing_idx` and `rotor_idx` via shared parametric `[params]` locking `target_gap_a`.
    pub fn visual_link_concentric_clearance(
        &mut self,
        housing_idx: usize,
        rotor_idx: usize,
        target_gap_a: f64,
    ) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Linking concentric clearance")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Linking concentric clearance")
            .and_then(|rec| {
                let desc =
                    recipe_link_concentric_clearance(rec, housing_idx, rotor_idx, target_gap_a)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Scales the active recipe geometry by `scale_factor` while preserving atomic vdW clearances.
    pub fn visual_scale_assembly(&mut self, scale_factor: f64) -> Result<(String, String), String> {
        self.check_editable_recipe_allowed("Parametric assembly scaling")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Parametric assembly scaling")
            .and_then(|rec| {
                let desc = recipe_scale_assembly(rec, scale_factor)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(true);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Adds an external structure file as a new part in the active recipe (or directly onto
    /// the live assembly for imported standalone structures and procedural showcase presets).
    pub fn visual_import_part(
        &mut self,
        path: String,
        display_name: String,
        inline_content: Option<String>,
    ) -> Result<(String, String), String> {
        if self.should_edit_assembly_directly() {
            let text = match inline_content {
                Some(t) => t,
                None => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        std::fs::read_to_string(&path)
                            .map_err(|e| format!("Failed to read '{path}': {e}"))?
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        return Err(
                            "Inline file contents are required to import parts in the browser."
                                .to_string(),
                        );
                    }
                }
            };
            let stem = std::path::Path::new(&display_name)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| display_name.clone());
            let (imp_asm, summary) =
                import_structure_str(&stem, Some(&path), &text, &ImportOptions::default())
                    .map_err(|e| e.to_string())?;
            if imp_asm.atoms.is_empty() {
                return Err(format!(
                    "Imported structure '{display_name}' contains no atoms."
                ));
            }
            let existing_max_x = self
                .assembly
                .posed_positions()
                .iter()
                .map(|p| p.x)
                .fold(f64::NEG_INFINITY, f64::max);
            let imp_min_x = imp_asm
                .atoms
                .iter()
                .map(|a| a.pos[0])
                .fold(f64::INFINITY, f64::min);
            let shift_x = if existing_max_x.is_finite() && imp_min_x.is_finite() {
                (existing_max_x - imp_min_x) + 4.5
            } else {
                0.0
            };
            let base_part_idx = self.assembly.parts.len();
            let first_new_pid = u16::try_from(base_part_idx)
                .map_err(|_| "Maximum part count exceeded.".to_string())?;
            let max_new_pid = base_part_idx.saturating_add(imp_asm.parts.len().max(1));
            if u16::try_from(max_new_pid).is_err() {
                return Err("Maximum part count exceeded.".to_string());
            }
            self.push_undo_snapshot();
            let base_atom_offset = self.assembly.atoms.len();
            let added_parts = imp_asm.parts.len().max(1);
            let added_atoms = imp_asm.atoms.len();
            for (local_idx, p) in imp_asm.parts.into_iter().enumerate() {
                let new_pid = u16::try_from(base_part_idx + local_idx).unwrap_or(first_new_pid);
                self.assembly.parts.push(eutactic_core::PartMeta {
                    id: new_pid,
                    name: if added_parts == 1 {
                        display_name.clone()
                    } else {
                        format!("{stem} · {}", p.name)
                    },
                    material_summary: p.material_summary,
                    visible: true,
                    frozen: p.frozen,
                });
            }
            for mut a in imp_asm.atoms {
                a.part_id = first_new_pid.saturating_add(a.part_id);
                a.pos[0] += shift_x;
                a.stable_id = self.assembly.next_stable_id;
                self.assembly.next_stable_id = self.assembly.next_stable_id.wrapping_add(1);
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        u32::try_from(b.target() + base_atom_offset)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
                self.assembly.atoms.push(a);
            }
            self.selected_part = Some(first_new_pid);
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            self.refresh_pose_and_drc();
            return Ok((
                format!(
                    "Imported '{display_name}' ({added_atoms} atoms, {} parts) into assembly.",
                    summary.part_count.max(added_parts)
                ),
                String::new(),
            ));
        }
        self.check_editable_recipe_allowed("Importing a part into recipe")?;
        self.push_undo_snapshot();
        let res = self
            .require_editable_recipe_mut("Importing a part into recipe")
            .and_then(|rec| {
                let new_id = recipe_add_imported_part_with_content(
                    rec,
                    path,
                    display_name.clone(),
                    inline_content,
                );
                let new_part_idx = rec.parts.len().saturating_sub(1);
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((new_id, new_part_idx, toml))
            });
        match res {
            Ok((new_id, new_part_idx, toml)) => {
                self.selected_part = u16::try_from(new_part_idx).ok();
                self.request_rebuild_preserving_undo(false);
                Ok((
                    format!("Added imported part '{display_name}' ({new_id})."),
                    toml,
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Applies a CSG boolean operation to `part_idx` in the active recipe and triggers rebuild.
    /// Applies a subtractive CSG boolean cut directly onto the live atoms of `part_idx` inside
    /// `self.assembly` (preserving procedural showcase presets and imported `.pdb`/`.mmp` structures
    /// without replacing the canvas with a generic starter recipe).
    fn apply_direct_assembly_boolean(
        &mut self,
        part_idx: usize,
        op: VisualBooleanOp,
    ) -> Result<String, String> {
        let Some(part_meta) = self.assembly.parts.get(part_idx).cloned() else {
            return Err(format!(
                "Part index {part_idx} not found in active assembly."
            ));
        };
        let pid = part_meta.id;
        let part_name = part_meta.name.clone();

        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        let mut cz = 0.0_f64;
        let mut count = 0usize;
        let mut min_r = f64::INFINITY;
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                cx += a.pos[0];
                cy += a.pos[1];
                cz += a.pos[2];
                count += 1;
            }
        }
        if count == 0 {
            return Err(format!("Part '{part_name}' has no atoms."));
        }
        let center = glam::DVec3::new(
            cx / (count as f64),
            cy / (count as f64),
            cz / (count as f64),
        );
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                min_r = min_r.min((a.pos[0] - center.x).hypot(a.pos[1] - center.y));
            }
        }

        let (desc, mut should_cut): (String, Box<dyn FnMut(glam::DVec3) -> bool>) = match op {
            VisualBooleanOp::ConcentricBore { radius_a } => {
                let r2 = radius_a * radius_a;
                (
                    format!("Cut {radius_a:.1} Å concentric bore through {part_name}."),
                    Box::new(move |p: glam::DVec3| {
                        let dx = p.x - center.x;
                        let dy = p.y - center.y;
                        dx * dx + dy * dy <= r2
                    }),
                )
            }
            VisualBooleanOp::MillerPlaneCut { miller, offset_d } => {
                let n = glam::DVec3::new(
                    f64::from(miller[0]),
                    f64::from(miller[1]),
                    f64::from(miller[2]),
                )
                .normalize_or(glam::DVec3::Z);
                let d_hkl = 3.567
                    / ((miller[0] * miller[0] + miller[1] * miller[1] + miller[2] * miller[2])
                        .max(1) as f64)
                        .sqrt();
                let thresh = offset_d * d_hkl;
                (
                    format!(
                        "Applied ({}{}{}) facet cut at {offset_d:.1} d to {part_name}.",
                        miller[0], miller[1], miller[2]
                    ),
                    Box::new(move |p: glam::DVec3| (p - center).dot(n) > thresh),
                )
            }
            VisualBooleanOp::PolarHoleArray {
                count: n_holes,
                orbit_r,
                hole_r,
            } => {
                let hr2 = hole_r * hole_r;
                let holes: Vec<(f64, f64)> = (0..n_holes)
                    .map(|k| {
                        let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n_holes.max(1));
                        (
                            center.x + orbit_r * ang.cos(),
                            center.y + orbit_r * ang.sin(),
                        )
                    })
                    .collect();
                (
                    format!(
                        "Drilled {n_holes}× polar bolt holes (R={hole_r:.1} Å) in {part_name}."
                    ),
                    Box::new(move |p: glam::DVec3| {
                        holes
                            .iter()
                            .any(|&(hx, hy)| (p.x - hx).powi(2) + (p.y - hy).powi(2) <= hr2)
                    }),
                )
            }
            VisualBooleanOp::UnionFlange { .. } => {
                return Err(
                    "Additive collar flanges require an editable recipe (click Fork or use File → New Machine…)."
                        .to_string(),
                );
            }
        };

        let mut kept_part: Vec<eutactic_core::Atom> = Vec::with_capacity(count);
        let mut other_atoms: Vec<eutactic_core::Atom> =
            Vec::with_capacity(self.assembly.atoms.len().saturating_sub(count));
        let mut cut_count = 0usize;
        for a in &self.assembly.atoms {
            if a.part_id == pid {
                if should_cut(a.position()) {
                    cut_count += 1;
                } else {
                    let mut c = a.clone();
                    c.bonds.clear();
                    kept_part.push(c);
                }
            } else {
                other_atoms.push(a.clone());
            }
        }
        if cut_count == 0 {
            if let VisualBooleanOp::ConcentricBore { radius_a } = op {
                return Err(format!(
                    "No atoms inside {radius_a:.1} Å bore of {part_name} (inner clearance is already {min_r:.1} Å) — increase R above {min_r:.1} Å or select a solid part."
                ));
            }
            return Err(format!(
                "Boolean cut did not intersect any atoms of {part_name}."
            ));
        }
        if kept_part.is_empty() {
            return Err(format!(
                "Boolean cut would remove every atom of {part_name} — reduce the cut radius."
            ));
        }

        // Remove orphaned passivants and under-coordinated stubs on the cut face, then re-passivate.
        eutactic_core::infer_part_bonds(&mut kept_part, pid);
        kept_part.retain(|a| {
            !(a.flags.contains(eutactic_core::AtomFlags::PASSIVANT) && a.bonds.is_empty())
        });
        for a in &mut kept_part {
            a.bonds.clear();
        }
        eutactic_core::infer_part_bonds(&mut kept_part, pid);
        let pass_opts = eutactic_core::PassivationOptions {
            default_passivant: eutactic_core::Passivant::Hydrogen,
            reconstruct_100_dimers: false,
            concave_policy: eutactic_core::ConcavePolicy::FillWith(eutactic_core::Element::C),
            ..eutactic_core::PassivationOptions::default()
        };
        let budget = BuildBudget::default();
        let _ = eutactic_core::passivate_part(
            &mut kept_part,
            pid,
            &pass_opts,
            &mut self.assembly.next_stable_id,
            &budget,
        );

        // Rebuild global atom list preserving intra-part bond indices cleanly.
        let mut merged: Vec<eutactic_core::Atom> =
            Vec::with_capacity(other_atoms.len() + kept_part.len());
        let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
        for (old_idx, a) in self.assembly.atoms.iter().enumerate() {
            if a.part_id != pid {
                old_to_new[old_idx] = Some(merged.len());
                merged.push(a.clone());
            }
        }
        for a in &mut merged {
            let remapped: Vec<eutactic_core::InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                    u32::try_from(ni)
                        .ok()
                        .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
        }
        let part_offset = merged.len();
        for mut a in kept_part {
            let remapped: Vec<eutactic_core::InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    u32::try_from(b.target() + part_offset)
                        .ok()
                        .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
            merged.push(a);
        }

        self.assembly.atoms = merged;
        self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        self.clear_machine_sim();
        self.machine_fluid_sites.clear();
        self.machine_playing = false;
        Ok(desc)
    }

    /// Applies a CSG boolean operation to `part_idx` (directly on the live assembly for
    /// procedural showcase presets / imported files, or in the active recipe otherwise).
    pub fn visual_apply_boolean(
        &mut self,
        part_idx: usize,
        op: VisualBooleanOp,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            match self.apply_direct_assembly_boolean(part_idx, op) {
                Ok(desc) => return Ok((desc, String::new())),
                Err(err) => {
                    self.discard_last_undo_snapshot();
                    return Err(err);
                }
            }
        }
        let res = self
            .require_editable_recipe_mut("Applying CSG boolean")
            .and_then(|rec| {
                let desc = recipe_apply_boolean(rec, part_idx, op)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Updates crystal motif, passivant, or frozen anchor state on `part_idx` in the active recipe
    /// (or directly on the live assembly for procedural showcase presets & imported files).
    pub fn visual_update_part_material(
        &mut self,
        part_idx: usize,
        motif: Option<RecipeMotif>,
        passivant: Option<RecipePassivantKind>,
        frozen: Option<bool>,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            let Some(part_meta) = self.assembly.parts.get_mut(part_idx) else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let pid = part_meta.id;
            let part_name = part_meta.name.clone();
            if let Some(frz) = frozen {
                part_meta.frozen = frz;
                for a in &mut self.assembly.atoms {
                    if a.part_id == pid {
                        if frz {
                            a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
                        } else {
                            a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
                        }
                    }
                }
                self.geometry_rev = self.geometry_rev.wrapping_add(1);
                self.gpu_dirty = true;
                self.clear_machine_sim();
                self.machine_fluid_sites.clear();
                self.machine_playing = false;
                return Ok((
                    format!(
                        "{} {part_name}.",
                        if frz { "Anchored (frozen)" } else { "Unfroze" }
                    ),
                    String::new(),
                ));
            }
            if let Some(pass) = passivant {
                let target_el = match pass {
                    RecipePassivantKind::Hydrogen => Some(eutactic_core::Element::H),
                    RecipePassivantKind::Fluorine => Some(eutactic_core::Element::F),
                    RecipePassivantKind::Chlorine => Some(eutactic_core::Element::Cl),
                    RecipePassivantKind::Bare => None,
                };
                if let Some(el) = target_el {
                    for a in &mut self.assembly.atoms {
                        if a.part_id == pid && a.flags.contains(eutactic_core::AtomFlags::PASSIVANT)
                        {
                            a.element = el;
                        }
                    }
                    self.drc = eutactic_core::run_drc(
                        &self.assembly,
                        &eutactic_core::DrcConfig::default(),
                    );
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.gpu_dirty = true;
                    self.clear_machine_sim();
                    self.machine_fluid_sites.clear();
                    self.machine_playing = false;
                    return Ok((
                        format!(
                            "Updated surface passivants on {part_name} to {}.",
                            el.symbol()
                        ),
                        String::new(),
                    ));
                }
            }
            self.discard_last_undo_snapshot();
            let _ = motif;
            return Err(
                "Changing bulk crystal lattice on a procedural showcase preset or imported structure requires an editable recipe (click Fork or File → New Machine…)."
                    .to_string(),
            );
        }
        let res = self
            .require_editable_recipe_mut("Updating part material")
            .and_then(|rec| {
                let desc = recipe_update_part_material(rec, part_idx, motif, passivant, frozen)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Deletes `part_idx` from the active recipe (or directly from the live assembly).
    pub fn visual_delete_part(&mut self, part_idx: usize) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            if self.assembly.parts.len() <= 1 {
                self.discard_last_undo_snapshot();
                return Err("Cannot delete the last remaining part in the assembly.".to_string());
            }
            let Some(part_meta) = self.assembly.parts.get(part_idx).cloned() else {
                self.discard_last_undo_snapshot();
                return Err(format!("Part index {part_idx} not found."));
            };
            let removed_pid = part_meta.id;
            let mut old_to_new: Vec<Option<usize>> = vec![None; self.assembly.atoms.len()];
            let mut kept: Vec<eutactic_core::Atom> = Vec::with_capacity(self.assembly.atoms.len());
            for (i, a) in self.assembly.atoms.iter().enumerate() {
                if a.part_id != removed_pid {
                    old_to_new[i] = Some(kept.len());
                    let mut c = a.clone();
                    if c.part_id > removed_pid {
                        c.part_id -= 1;
                    }
                    kept.push(c);
                }
            }
            for a in &mut kept {
                let remapped: Vec<eutactic_core::InlineBond> = a
                    .bonds
                    .iter()
                    .filter_map(|b| {
                        let ni = old_to_new.get(b.target()).and_then(|o| *o)?;
                        u32::try_from(ni)
                            .ok()
                            .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
                    })
                    .collect();
                a.bonds.clear();
                for b in remapped {
                    a.bonds.push(b);
                }
            }
            self.assembly.atoms = kept;
            self.assembly.parts.remove(part_idx);
            for (new_idx, p) in self.assembly.parts.iter_mut().enumerate() {
                p.id = u16::try_from(new_idx).unwrap_or(0);
            }
            self.selected_part = Some(0);
            self.drc = eutactic_core::run_drc(&self.assembly, &eutactic_core::DrcConfig::default());
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_fluid_sites.clear();
            self.machine_playing = false;
            return Ok((format!("Deleted {}.", part_meta.name), String::new()));
        }
        let res = self
            .require_editable_recipe_mut("Deleting part")
            .and_then(|rec| {
                let desc = recipe_delete_part(rec, part_idx)?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, toml))
            });
        match res {
            Ok((desc, toml)) => {
                self.selected_part = Some(0);
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Coaxially aligns `moving_part_id` to `ref_part_id` (or meshes gear pitch circles at `0.34 nm`),
    /// mutating the active recipe if loaded or applying a direct part translation otherwise.
    pub fn visual_coaxial_auto_align(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
    ) -> Result<(String, Option<String>), String> {
        self.visual_coaxial_auto_align_with_options(
            moving_part_id,
            ref_part_id,
            mate_kind,
            VisualMateOptions::default(),
        )
    }

    /// Coaxially aligns `moving_part_id` to `ref_part_id` along a custom axis & clearance target.
    pub fn visual_coaxial_auto_align_with_options(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
        options: VisualMateOptions,
    ) -> Result<(String, Option<String>), String> {
        let align = compute_coaxial_auto_align_with_options(
            &self.assembly,
            moving_part_id,
            ref_part_id,
            mate_kind,
            options,
        );
        let d = align.delta_translation_a;
        let gap_txt = align
            .estimated_clearance_a
            .map_or_else(String::new, |g| format!(" (est. clearance {:.2} Å)", g));
        if self.active_recipe.is_some() {
            self.push_undo_snapshot();
            let part_idx = usize::from(moving_part_id);
            if let Some(ref mut rec) = self.active_recipe {
                recipe_translate_part(rec, part_idx, d.to_array())?;
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                self.request_rebuild_preserving_undo(false);
                return Ok((
                    format!(
                        "Auto-aligned part by ({:+.1}, {:+.1}, {:+.1}) Å{gap_txt}.",
                        d.x, d.y, d.z
                    ),
                    Some(toml),
                ));
            }
        }
        let atom_indices: Vec<usize> = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.part_id == moving_part_id).then_some(i))
            .collect();
        if atom_indices.is_empty() {
            return Err("Selected part contains no atoms to align.".to_string());
        }
        let _ = self.apply_direct_edit(&AtomicEditOp::NudgeAtoms {
            atom_indices,
            delta_angstrom: d,
        });
        Ok((
            format!(
                "Auto-aligned part by ({:+.1}, {:+.1}, {:+.1}) Å{gap_txt}.",
                d.x, d.y, d.z
            ),
            None,
        ))
    }

    /// Creates a kinematic mate between `moving_part_id` and `ref_part_id` (or Ground) inside the
    /// active recipe, illuminating the 3D mate axis gizmo and unlocking `Simulate`.
    pub fn visual_add_mate(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
    ) -> Result<(String, String), String> {
        self.visual_add_mate_with_options(
            moving_part_id,
            ref_part_id,
            mate_kind,
            VisualMateOptions::default(),
        )
    }

    /// Creates a kinematic mate with custom axis, gear ratio, screw pitch, or stroke limit.
    pub fn visual_add_mate_with_options(
        &mut self,
        moving_part_id: u16,
        ref_part_id: Option<u16>,
        mate_kind: VisualMateKind,
        options: VisualMateOptions,
    ) -> Result<(String, String), String> {
        self.push_undo_snapshot();
        let moving_centroid = {
            let posed = self.assembly.posed_positions();
            let mut min_p = DVec3::splat(f64::INFINITY);
            let mut max_p = DVec3::splat(f64::NEG_INFINITY);
            let mut cnt = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == moving_part_id {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                0.5 * (min_p + max_p)
            } else {
                DVec3::ZERO
            }
        };
        let axis_origin_a = if ref_part_id.is_some() && mate_kind != VisualMateKind::GearMesh {
            let align = compute_coaxial_auto_align_with_options(
                &self.assembly,
                moving_part_id,
                ref_part_id,
                mate_kind,
                options,
            );
            align.axis_origin_a
        } else {
            moving_centroid
        };
        if self.should_edit_assembly_directly() {
            let axis_dir = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
            let moving_name = self.assembly.part_name(moving_part_id).to_string();
            let stroke = options.stroke_limit_a.abs().clamp(0.5, 100.0);
            let pitch = options.screw_pitch_a.abs().clamp(0.5, 50.0);
            let (new_mate, desc) = match mate_kind {
                VisualMateKind::RevoluteBearing => (
                    KinematicMate::Revolute {
                        name: format!("{moving_name} Revolute"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        angle_deg: 0.0,
                        min_deg: -180.0,
                        max_deg: 180.0,
                    },
                    format!(
                        "Added revolute bearing mate on '{moving_name}' about ({:.2}, {:.2}, {:.2}) Å.",
                        axis_origin_a.x, axis_origin_a.y, axis_origin_a.z
                    ),
                ),
                VisualMateKind::PrismaticSlide => (
                    KinematicMate::Prismatic {
                        name: format!("{moving_name} Slide"),
                        part_id: moving_part_id,
                        axis_dir,
                        offset_angstrom: 0.0,
                        min_angstrom: -stroke,
                        max_angstrom: stroke,
                    },
                    format!("Added prismatic slide mate (±{stroke:.1} Å) on '{moving_name}'."),
                ),
                VisualMateKind::HelicalScrew => (
                    KinematicMate::Helical {
                        name: format!("{moving_name} Helical"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        pitch_angstrom: pitch,
                        turns: 0.0,
                        min_turns: -1.0,
                        max_turns: 1.0,
                    },
                    format!("Added helical screw mate ({pitch:.1} Å/rev) on '{moving_name}'."),
                ),
                VisualMateKind::GearMesh => (
                    KinematicMate::Revolute {
                        name: format!("{moving_name} Gear"),
                        part_id: moving_part_id,
                        axis_origin: axis_origin_a,
                        axis_dir,
                        angle_deg: 0.0,
                        min_deg: -180.0,
                        max_deg: 180.0,
                    },
                    format!("Added meshing gear mate on '{moving_name}'."),
                ),
            };
            // Replace any existing mate targeting the same part so Simulate never duplicates DOFs.
            let new_mate_idx = if let Some(existing_idx) = self
                .assembly
                .mates
                .iter()
                .position(|m| m.part_id() == moving_part_id)
            {
                self.assembly.mates[existing_idx] = new_mate;
                existing_idx
            } else {
                self.assembly.mates.push(new_mate);
                self.assembly.mates.len().saturating_sub(1)
            };
            if mate_kind == VisualMateKind::GearMesh
                && let Some(ref_pid) = ref_part_id
                && let Some(driver_idx) = self
                    .assembly
                    .mates
                    .iter()
                    .position(|m| m.part_id() == ref_pid)
                && driver_idx != new_mate_idx
            {
                self.assembly
                    .mate_couplings
                    .retain(|c| c.follower_mate_idx != new_mate_idx);
                self.assembly.mate_couplings.push(MateCoupling {
                    driver_mate_idx: driver_idx,
                    follower_mate_idx: new_mate_idx,
                    ratio: options.gear_ratio,
                });
            }
            self.active_mate_idx = new_mate_idx;
            self.view.active_mate_idx = new_mate_idx;
            self.view.show_mate_gizmo = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((desc, String::new()));
        }
        let moving_idx = usize::from(moving_part_id);
        let ref_idx = ref_part_id.map(usize::from);
        let res = self
            .require_editable_recipe_mut("Adding kinematic mate")
            .and_then(|rec| {
                let desc = recipe_add_mate_with_options(
                    rec,
                    moving_idx,
                    ref_idx,
                    mate_kind,
                    axis_origin_a,
                    options,
                )?;
                let new_mate_idx = rec.mates.len().saturating_sub(1);
                let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
                Ok((desc, new_mate_idx, toml))
            });
        match res {
            Ok((desc, new_mate_idx, toml)) => {
                self.active_mate_idx = new_mate_idx;
                self.view.active_mate_idx = new_mate_idx;
                self.view.show_mate_gizmo = true;
                self.clear_machine_sim();
                self.request_rebuild_preserving_undo(false);
                Ok((desc, toml))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// One-click coaxial bearing setup for any multi-part assembly (especially imported `.pdb`,
    /// `.mmp`, `.mol2`, or LAMMPS `.data` bearings with zero authored mates).
    ///
    /// Detects the symmetry axis (`+Z`, `+X`, or `+Y`) from radial circularity, anchors (freezes)
    /// the enclosing outer housing part (largest radial extent), adds a coaxial `Revolute` mate
    /// on the innermost rotor part, initializes `MachineSim`, and begins live simulation.
    pub fn auto_setup_bearing_from_parts(&mut self) -> Result<String, String> {
        if self.assembly.parts.len() < 2 {
            return Err(
                "Auto-Setup Bearing requires at least 2 parts (an outer housing and an inner rotor)."
                    .to_string(),
            );
        }
        let posed = self.assembly.posed_positions();
        if posed.is_empty() {
            return Err("Assembly contains no atoms.".to_string());
        }
        let total_n = posed.len() as f64;
        let center = posed.iter().copied().fold(DVec3::ZERO, |acc, p| acc + p) / total_n;

        // Detect symmetry axis among (+Z, +X, +Y) by perpendicular-plane circularity.
        let canonical_axes = [
            (DVec3::Z, DVec3::X, DVec3::Y, "+Z"),
            (DVec3::X, DVec3::Y, DVec3::Z, "+X"),
            (DVec3::Y, DVec3::Z, DVec3::X, "+Y"),
        ];
        let mut best_axis = canonical_axes[0];
        let mut best_circ = -1.0_f64;
        for cand in canonical_axes {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &posed {
                let rel = p - center;
                let u = rel.dot(cand.1);
                let v = rel.dot(cand.2);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let su = (max_u - min_u).max(1.0e-6);
            let sv = (max_v - min_v).max(1.0e-6);
            let circ = su.min(sv) / su.max(sv);
            // Prefer +Z on near-ties (within 5%), matching standard bearing coordinates.
            let bonus = if cand.0 == DVec3::Z { 0.05 } else { 0.0 };
            if circ + bonus > best_circ {
                best_circ = circ + bonus;
                best_axis = cand;
            }
        }
        let axis_dir = best_axis.0;
        let axis_label = best_axis.3;

        // Compute per-part mean radial distance from the symmetry axis & atom count.
        let mut part_stats: Vec<(usize, u16, f64, usize, DVec3)> = Vec::new();
        for (idx, pm) in self.assembly.parts.iter().enumerate() {
            let mut r_sum = 0.0_f64;
            let mut centroid_sum = DVec3::ZERO;
            let mut cnt = 0usize;
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id == pm.id {
                    let rel = p - center;
                    let radial = rel - axis_dir * rel.dot(axis_dir);
                    r_sum += radial.length();
                    centroid_sum += p;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                part_stats.push((
                    idx,
                    pm.id,
                    r_sum / cnt as f64,
                    cnt,
                    centroid_sum / cnt as f64,
                ));
            }
        }
        if part_stats.len() < 2 {
            return Err("Need at least two non-empty parts to set up a bearing.".to_string());
        }

        // Outer housing = largest mean radius (ties broken by larger atom count);
        // Inner rotor = smallest mean radius (distinct from outer housing).
        part_stats.sort_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        let rotor = part_stats[0];
        let outer = part_stats[part_stats.len() - 1];
        let rotor_idx = rotor.0;
        let rotor_pid = rotor.1;
        let rotor_centroid = rotor.4;
        let outer_idx = outer.0;
        let outer_pid = outer.1;

        let rotor_name = self.assembly.part_name(rotor_pid).to_string();
        let outer_name = self.assembly.part_name(outer_pid).to_string();

        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            // Anchor outer housing, ensure inner rotor is mobile.
            if let Some(p) = self.assembly.parts.get_mut(outer_idx) {
                p.frozen = true;
            }
            if let Some(p) = self.assembly.parts.get_mut(rotor_idx) {
                p.frozen = false;
            }
            for a in &mut self.assembly.atoms {
                if a.part_id == outer_pid {
                    a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
                } else if a.part_id == rotor_pid {
                    a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
                }
            }
            let new_mate = KinematicMate::Revolute {
                name: format!("{rotor_name} Revolute"),
                part_id: rotor_pid,
                axis_origin: rotor_centroid,
                axis_dir,
                angle_deg: 0.0,
                min_deg: -180.0,
                max_deg: 180.0,
            };
            let new_mate_idx = if let Some(existing) = self
                .assembly
                .mates
                .iter()
                .position(|m| m.part_id() == rotor_pid)
            {
                self.assembly.mates[existing] = new_mate;
                existing
            } else {
                self.assembly.mates.push(new_mate);
                self.assembly.mates.len().saturating_sub(1)
            };
            self.selected_part = Some(rotor_pid);
            self.active_mate_idx = new_mate_idx;
            self.view.active_mate_idx = new_mate_idx;
            self.view.show_mate_gizmo = true;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.refresh_pose_and_drc();
            self.init_machine_sim();
            self.machine_playing = self
                .machine_telemetry
                .as_ref()
                .is_some_and(|t| !t.joints.is_empty());
            return Ok(format!(
                "Auto-setup bearing: anchored '{outer_name}', added {axis_label} revolute mate on '{rotor_name}'."
            ));
        }

        // Recipe / recipe-exact preset path.
        let opts = VisualMateOptions {
            axis_dir: axis_dir.to_array(),
            ..VisualMateOptions::default()
        };
        let res = self
            .require_editable_recipe_mut("Auto-setup bearing")
            .and_then(|rec| {
                let _ = recipe_update_part_material(rec, outer_idx, None, None, Some(true))?;
                let _ = recipe_update_part_material(rec, rotor_idx, None, None, Some(false))?;
                let _ = recipe_add_mate_with_options(
                    rec,
                    rotor_idx,
                    Some(outer_idx),
                    VisualMateKind::RevoluteBearing,
                    rotor_centroid,
                    opts,
                )?;
                let new_mate_idx = rec.mates.len().saturating_sub(1);
                Ok(new_mate_idx)
            });
        match res {
            Ok(new_mate_idx) => {
                self.selected_part = Some(rotor_pid);
                self.active_mate_idx = new_mate_idx;
                self.view.active_mate_idx = new_mate_idx;
                self.view.show_mate_gizmo = true;
                self.clear_machine_sim();
                self.request_rebuild_preserving_undo(false);
                Ok(format!(
                    "Auto-setup bearing: anchored '{outer_name}', added {axis_label} revolute mate on '{rotor_name}'."
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Classifies a part's current anchor state (`Free`, `AllAtoms`, or `CarbonBackboneOnly`).
    #[must_use]
    pub fn part_anchor_mode(&self, part_id: u16) -> PartAnchorMode {
        let meta_frozen = self
            .assembly
            .parts
            .iter()
            .find(|p| p.id == part_id)
            .is_some_and(|p| p.frozen);
        let mut c_total = 0usize;
        let mut c_frozen = 0usize;
        let mut non_c_total = 0usize;
        let mut non_c_frozen = 0usize;
        for a in &self.assembly.atoms {
            if a.part_id != part_id {
                continue;
            }
            let frz = a.flags.contains(eutactic_core::AtomFlags::FROZEN);
            if a.element == Element::C {
                c_total += 1;
                if frz {
                    c_frozen += 1;
                }
            } else {
                non_c_total += 1;
                if frz {
                    non_c_frozen += 1;
                }
            }
        }
        if c_total > 0 && c_frozen == c_total && non_c_total > 0 && non_c_frozen == 0 {
            return PartAnchorMode::CarbonBackboneOnly;
        }
        if meta_frozen
            || (c_total + non_c_total > 0 && c_frozen + non_c_frozen == c_total + non_c_total)
        {
            PartAnchorMode::AllAtoms
        } else {
            PartAnchorMode::Free
        }
    }

    /// Returns `true` if `part_id` currently carries a rotary (`Revolute`/`Helical`) mate or drive.
    #[must_use]
    pub fn part_has_rotary_motor(&self, part_id: u16) -> bool {
        self.assembly.mates.iter().any(|m| {
            m.part_id() == part_id
                && matches!(
                    m,
                    KinematicMate::Revolute { .. } | KinematicMate::Helical { .. }
                )
        }) || self
            .machine_spec_and_drive_scale()
            .is_some_and(|(spec, _)| {
                spec.drives.iter().any(|d| {
                    spec.joints
                        .get(d.target_joint())
                        .is_some_and(|j| j.part_id() == Some(part_id) && j.is_rotational())
                })
            })
    }

    /// Returns `true` if `part_id` currently carries a linear (`Prismatic`) mate or drive.
    #[must_use]
    pub fn part_has_linear_actuator(&self, part_id: u16) -> bool {
        self.assembly
            .mates
            .iter()
            .any(|m| m.part_id() == part_id && matches!(m, KinematicMate::Prismatic { .. }))
            || self
                .machine_spec_and_drive_scale()
                .is_some_and(|(spec, _)| {
                    spec.drives.iter().any(|d| {
                        spec.joints
                            .get(d.target_joint())
                            .is_some_and(|j| j.part_id() == Some(part_id) && !j.is_rotational())
                    })
                })
    }

    /// Detects the best canonical symmetry axis (`+Z`, `+X`, or `+Y`) and centroid for `part_id`.
    fn detect_part_principal_axis(&self, part_id: u16) -> (DVec3, DVec3, &'static str) {
        let posed = self.assembly.posed_positions();
        let mut pts = Vec::new();
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == part_id {
                pts.push(p);
            }
        }
        if pts.is_empty() {
            return (DVec3::ZERO, DVec3::Z, "+Z");
        }
        let center = pts.iter().copied().fold(DVec3::ZERO, |acc, p| acc + p) / (pts.len() as f64);
        let canonical_axes = [
            (DVec3::Z, DVec3::X, DVec3::Y, "+Z"),
            (DVec3::X, DVec3::Y, DVec3::Z, "+X"),
            (DVec3::Y, DVec3::Z, DVec3::X, "+Y"),
        ];
        let mut best = canonical_axes[0];
        let mut best_score = -1.0_f64;
        for cand in canonical_axes {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &pts {
                let rel = p - center;
                let u = rel.dot(cand.1);
                let v = rel.dot(cand.2);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let su = (max_u - min_u).max(1.0e-6);
            let sv = (max_v - min_v).max(1.0e-6);
            let circ = su.min(sv) / su.max(sv);
            let bonus = if cand.0 == DVec3::Z { 0.05 } else { 0.0 };
            if circ + bonus > best_score {
                best_score = circ + bonus;
                best = cand;
            }
        }
        (center, best.0, best.3)
    }

    /// Sets `part_id`'s anchor mode (`Free`, `AllAtoms`, or `CarbonBackboneOnly`) across all
    /// document sources (`Recipe`, `Preset`, and `ImportedStandalone`) with undo support.
    pub fn set_part_anchor_mode(
        &mut self,
        part_id: u16,
        mode: PartAnchorMode,
    ) -> Result<(String, Option<String>), String> {
        let part_idx = self
            .assembly
            .parts
            .iter()
            .position(|p| p.id == part_id)
            .ok_or_else(|| "Selected part is no longer present in the assembly.".to_string())?;
        let part_name = self.assembly.parts[part_idx].name.clone();

        self.push_undo_snapshot();
        let is_frozen = mode != PartAnchorMode::Free;
        self.assembly.parts[part_idx].frozen = is_frozen;
        for a in &mut self.assembly.atoms {
            if a.part_id != part_id {
                continue;
            }
            let freeze_atom = match mode {
                PartAnchorMode::Free => false,
                PartAnchorMode::AllAtoms => true,
                PartAnchorMode::CarbonBackboneOnly => a.element == Element::C,
            };
            if freeze_atom {
                a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
            } else {
                a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
            }
        }

        let mut updated_toml = None;
        if !self.should_edit_assembly_directly()
            && let Some(rec) = self.active_recipe.as_mut()
            && let Some(rp) = rec.parts.get_mut(part_idx)
        {
            rp.frozen = is_frozen;
            rp.freeze_elements = match mode {
                PartAnchorMode::CarbonBackboneOnly => vec![Element::C],
                PartAnchorMode::Free | PartAnchorMode::AllAtoms => Vec::new(),
            };
            updated_toml = rec.to_toml_string().ok();
        }

        self.view.overlay_joint_drives = true;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        if self.active_mode == WorkbenchMode::Simulate || self.has_machine_sim() {
            self.machine_playing = false;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.init_machine_sim();
        }

        let msg = match mode {
            PartAnchorMode::Free => format!("Unfroze '{part_name}' (all atoms mobile)."),
            PartAnchorMode::AllAtoms => format!("Anchored '{part_name}' (all atoms locked)."),
            PartAnchorMode::CarbonBackboneOnly => format!(
                "Locked carbon skeleton of '{part_name}' (C fixed, surface H thermally mobile)."
            ),
        };
        Ok((msg, updated_toml))
    }

    /// Attaches or removes a 1-click virtual **Rotary Motor** or **Linear Actuator** directly on
    /// `part_id`, working seamlessly across Recipes, Presets, and imported `.pdb`/`.mmp` files.
    pub fn toggle_part_motor(
        &mut self,
        part_id: u16,
        is_rotary: bool,
    ) -> Result<(String, Option<String>), String> {
        let part_idx = self
            .assembly
            .parts
            .iter()
            .position(|p| p.id == part_id)
            .ok_or_else(|| "Selected part is no longer present in the assembly.".to_string())?;
        let part_name = self.assembly.parts[part_idx].name.clone();

        let existing_idx = self.assembly.mates.iter().position(|m| {
            m.part_id() == part_id
                && if is_rotary {
                    matches!(
                        m,
                        KinematicMate::Revolute { .. } | KinematicMate::Helical { .. }
                    )
                } else {
                    matches!(m, KinematicMate::Prismatic { .. })
                }
        });

        let kind_label = if is_rotary {
            "Rotary Motor"
        } else {
            "Linear Actuator"
        };

        let mate_matches_slug = |m: &eutactic_cad::RecipeMate, slug: &str| match m {
            eutactic_cad::RecipeMate::Fixed { part, .. }
            | eutactic_cad::RecipeMate::Revolute { part, .. }
            | eutactic_cad::RecipeMate::Prismatic { part, .. }
            | eutactic_cad::RecipeMate::Helical { part, .. } => part == slug,
        };
        let joint_matches_slug = |j: &eutactic_cad::RecipeMachineJoint, slug: &str| match j {
            eutactic_cad::RecipeMachineJoint::RevoluteBearing { part, .. }
            | eutactic_cad::RecipeMachineJoint::PrismaticSlide { part, .. }
            | eutactic_cad::RecipeMachineJoint::HelicalScrew { part, .. }
            | eutactic_cad::RecipeMachineJoint::FreeRigidBody { part, .. }
            | eutactic_cad::RecipeMachineJoint::CompliantFlexure { part, .. } => part == slug,
            eutactic_cad::RecipeMachineJoint::GearMesh { .. }
            | eutactic_cad::RecipeMachineJoint::HardStop { .. } => false,
        };

        self.push_undo_snapshot();
        if let Some(m_idx) = existing_idx {
            self.assembly.mates.remove(m_idx);
            let mut updated_toml = None;
            if !self.should_edit_assembly_directly()
                && let Some(rec) = self.active_recipe.as_mut()
                && let Some(slug) = rec.parts.get(part_idx).map(|p| p.id.clone())
            {
                rec.mates.retain(|m| !mate_matches_slug(m, &slug));
                if let Some(ref mut mach) = rec.machine {
                    mach.joints.retain(|j| !joint_matches_slug(j, &slug));
                }
                updated_toml = rec.to_toml_string().ok();
            }
            self.active_mate_idx = self
                .active_mate_idx
                .min(self.assembly.mates.len().saturating_sub(1));
            self.view.active_mate_idx = self.active_mate_idx;
            self.machine_playing = false;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_fluid_sites.clear();
            self.gpu_dirty = true;
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((
                format!("Removed {kind_label} from '{part_name}'."),
                updated_toml,
            ));
        }

        let (centroid, axis_dir, axis_label) = self.detect_part_principal_axis(part_id);
        self.assembly.parts[part_idx].frozen = false;
        for a in &mut self.assembly.atoms {
            if a.part_id == part_id {
                a.flags = a.flags.without(eutactic_core::AtomFlags::FROZEN);
            }
        }

        let new_mate = if is_rotary {
            KinematicMate::Revolute {
                name: format!("{part_name} Rotary Motor"),
                part_id,
                axis_origin: centroid,
                axis_dir,
                angle_deg: 0.0,
                min_deg: -180.0,
                max_deg: 180.0,
            }
        } else {
            KinematicMate::Prismatic {
                name: format!("{part_name} Linear Actuator"),
                part_id,
                axis_dir,
                offset_angstrom: 0.0,
                min_angstrom: -12.0,
                max_angstrom: 12.0,
            }
        };

        let new_mate_idx = if let Some(prev) = self
            .assembly
            .mates
            .iter()
            .position(|m| m.part_id() == part_id)
        {
            self.assembly.mates[prev] = new_mate;
            prev
        } else {
            self.assembly.mates.push(new_mate);
            self.assembly.mates.len().saturating_sub(1)
        };

        let mut updated_toml = None;
        if !self.should_edit_assembly_directly()
            && let Some(rec) = self.active_recipe.as_mut()
        {
            if let Some(rp) = rec.parts.get_mut(part_idx) {
                rp.frozen = false;
                rp.freeze_elements.clear();
            }
            let opts = VisualMateOptions {
                axis_dir: axis_dir.to_array(),
                ..VisualMateOptions::default()
            };
            let vkind = if is_rotary {
                VisualMateKind::RevoluteBearing
            } else {
                VisualMateKind::PrismaticSlide
            };
            let _ = recipe_add_mate_with_options(rec, part_idx, None, vkind, centroid, opts);
            let slug = rec.parts.get(part_idx).map(|p| p.id.clone());
            if let Some(ref s) = slug
                && let Some(ref mach) = rec.machine
                && !mach.joints.iter().any(|j| joint_matches_slug(j, s))
            {
                rec.machine = None;
            }
            updated_toml = rec.to_toml_string().ok();
        }

        self.selected_part = Some(part_id);
        self.active_mate_idx = new_mate_idx;
        self.view.active_mate_idx = new_mate_idx;
        self.view.overlay_joint_drives = true;
        self.active_mode = WorkbenchMode::Simulate;
        self.machine_playing = false;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_fluid_sites.clear();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.gpu_dirty = true;
        self.init_machine_sim();

        Ok((
            format!("Attached {axis_label} {kind_label} to '{part_name}'."),
            updated_toml,
        ))
    }

    /// Sets the active 3D Part Transform Gizmo or Freehand / Box-Fill Authoring mode (toggling
    /// back to `Off` if `mode` is already active).
    pub fn set_transform_gizmo_mode(&mut self, mode: TransformGizmoMode) {
        let next = if self.transform_gizmo_mode == mode {
            TransformGizmoMode::Off
        } else {
            mode
        };
        self.activate_transform_gizmo_mode(next);
    }

    /// Idempotently activates `mode` without toggling it off when already selected.
    pub fn activate_transform_gizmo_mode(&mut self, mode: TransformGizmoMode) {
        self.transform_gizmo_mode = mode;
        self.transform_gizmo_axis = None;
        self.gizmo_dragging = false;
        self.sculpt_session = None;
        self.sculpt_dragging = false;
        self.sculpt_anchor_atom = None;
        self.sculpt_last_report = None;
        self.authoring.clear_transient();
        if self.transform_gizmo_mode == TransformGizmoMode::ShapeFill {
            let posed = self.assembly.posed_positions();
            if !posed.is_empty() {
                let mut min_p = DVec3::splat(f64::INFINITY);
                let mut max_p = DVec3::splat(f64::NEG_INFINITY);
                for p in posed {
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
                let c = (min_p + max_p) * 0.5;
                if self.authoring.shape_spec.mode == eutactic_cad::ShapeFillMode::CarveFromSelected
                {
                    self.authoring.shape_spec.center_a = [c.x, c.y, c.z];
                } else {
                    // Place the new reference box cleanly beside existing geometry at a clash-free
                    // 4.5 Å gap so 1-click `Fill Shape` yields 0 DRC errors out of the box.
                    let hx = self.authoring.shape_spec.half_extents_a[0].abs().max(1.5);
                    self.authoring.shape_spec.center_a = [max_p.x + hx + 4.5, c.y, c.z];
                }
            } else if let Some(r) = self.renderer.as_ref() {
                self.authoring.shape_spec.center_a = [
                    f64::from(r.camera.target.x),
                    f64::from(r.camera.target.y),
                    f64::from(r.camera.target.z),
                ];
            }
            self.frame_shape_fill_in_view();
        }
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.gizmo_drag_min_clearance_a = None;
        self.gpu_dirty = true;
    }

    /// Computes `(part_id, world_centroid, handle_scale)` for the currently selected part.
    #[must_use]
    pub fn selected_part_centroid_and_scale(&self) -> Option<(u16, Vec3, f32)> {
        if self.factory_scene_mounted || self.active_mode != WorkbenchMode::Design {
            return None;
        }
        let mut pid = match self.selected_part {
            Some(id) => id,
            None if self.assembly.parts.len() == 1 => self.assembly.parts[0].id,
            None => return None,
        };
        if !self.assembly.atoms.iter().any(|a| a.part_id == pid) {
            if self.assembly.parts.len() == 1 {
                pid = self.assembly.parts.first().map(|p| p.id)?;
            } else {
                return None;
            }
        }
        let posed = self.assembly.posed_positions();
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                min_p = min_p.min(pf);
                max_p = max_p.max(pf);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let mut centroid = 0.5 * (min_p + max_p);
        if self.gizmo_dragging && self.gizmo_drag_part_id == pid {
            centroid += self.gizmo_drag_delta_a;
        }
        let half_ext = (max_p - min_p) * 0.5;
        let max_half = half_ext.x.max(half_ext.y).max(half_ext.z).max(6.0);
        // Extend gizmo handles cleanly outside the selected part's envelope so all 3 RGB
        // arrows and rotation rings stay completely unobstructed and easy to grab.
        let scale = (max_half + 10.0).clamp(14.0, 62.0);
        Some((pid, centroid, scale))
    }

    /// Updates the live 3D wireframe boundary overlay for the Surface Chemistry & Doping zone.
    pub fn sync_chemistry_zone_preview(&mut self, open: bool, zone_idx: usize, zone_val: f64) {
        if !open || self.active_recipe.is_none() {
            if self.chem_zone_preview.is_some() {
                self.chem_zone_preview = None;
                self.gpu_dirty = true;
            }
            return;
        }
        let pid = match self.selected_part {
            Some(id) => id,
            None if self.assembly.parts.len() == 1 => self.assembly.parts[0].id,
            None => {
                if self.chem_zone_preview.is_some() {
                    self.chem_zone_preview = None;
                    self.gpu_dirty = true;
                }
                return;
            }
        };
        let posed = self.assembly.posed_positions();
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count == 0 {
            self.chem_zone_preview = None;
            self.gpu_dirty = true;
            return;
        }
        let c = 0.5 * (min_p + max_p);
        let half_h = (0.5 * (max_p.z - min_p.z)).max(4.0) as f32;
        let outer_r = (0.5 * (max_p.x - min_p.x).max(max_p.y - min_p.y)).max(5.0) as f32;
        let is_planar = zone_idx >= 2;
        let next = Some(ChemistryZoneOverlay {
            origin: Vec3::new(c.x as f32, c.y as f32, c.z as f32),
            radius_a: if is_planar {
                outer_r + 1.5
            } else {
                zone_val.clamp(2.0, 120.0) as f32
            },
            half_height_a: half_h + 1.0,
            plane_z_a: zone_val.clamp(-120.0, 120.0) as f32,
            is_planar,
            is_outer: zone_idx == 1,
        });
        if self.chem_zone_preview != next {
            self.chem_zone_preview = next;
            self.gpu_dirty = true;
        }
    }

    /// Returns the live 3D Part Transform Gizmo overlay descriptor for `SceneDiagnostics`.
    #[must_use]
    pub fn active_transform_gizmo_overlay(&self) -> Option<TransformGizmoOverlay> {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) {
            return None;
        }
        let (_pid, origin, scale) = self.selected_part_centroid_and_scale()?;
        Some(TransformGizmoOverlay {
            origin,
            scale,
            mode: self.transform_gizmo_mode,
            active_axis: self.transform_gizmo_axis,
        })
    }

    /// Updates hovered 3D transform gizmo axis highlight (`gold`) while moving pointer without dragging.
    /// Returns `true` only when the hovered axis actually changed, avoiding redundant GPU uploads.
    pub fn update_gizmo_hover(&mut self, u: f32, v: f32) -> bool {
        if self.gizmo_dragging
            || self.sculpt_dragging
            || !matches!(
                self.transform_gizmo_mode,
                TransformGizmoMode::Translate | TransformGizmoMode::Rotate
            )
        {
            return false;
        }
        let hit = self
            .selected_part_centroid_and_scale()
            .and_then(|(_, origin, scale)| {
                self.renderer.as_ref().and_then(|r| {
                    r.pick_transform_gizmo_axis(u, v, origin, scale, self.transform_gizmo_mode)
                })
            });
        if hit != self.transform_gizmo_axis {
            self.transform_gizmo_axis = hit;
            self.gpu_dirty = true;
            return true;
        }
        false
    }

    /// Attempts to begin an interactive 3D gizmo drag at normalized viewport UV `(u, v)`.
    pub fn try_begin_gizmo_drag(&mut self, u: f32, v: f32) -> bool {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) {
            return false;
        }
        let Some((pid, origin, scale)) = self.selected_part_centroid_and_scale() else {
            return false;
        };
        let hit = self.renderer.as_ref().and_then(|r| {
            r.pick_transform_gizmo_axis(u, v, origin, scale, self.transform_gizmo_mode)
        });
        let Some(axis) = hit else {
            return false;
        };
        self.gizmo_dragging = true;
        self.gizmo_drag_part_id = pid;
        self.gizmo_drag_origin = origin;
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.transform_gizmo_axis = Some(axis);
        self.gizmo_last_uv = [u, v];
        self.gizmo_drag_min_clearance_a = self.compute_dragged_part_min_clearance();
        self.gpu_dirty = true;
        true
    }

    /// Advances an active 3D Part Transform Gizmo drag, pushing `< 1 KB` GPU `Mat4` transforms
    /// at 60–120 fps and updating the live minimum inter-part clearance readout.
    pub fn update_gizmo_drag(&mut self, u: f32, v: f32, dx_px: f32) {
        if !self.gizmo_dragging {
            return;
        }
        let Some(axis) = self.transform_gizmo_axis else {
            return;
        };
        let [u0, v0] = self.gizmo_last_uv;
        self.gizmo_last_uv = [u, v];
        match self.transform_gizmo_mode {
            TransformGizmoMode::Translate => {
                let delta_s = self.renderer.as_ref().map_or(0.0, |r| {
                    r.gizmo_axis_drag_delta_a(
                        u0,
                        v0,
                        u,
                        v,
                        self.gizmo_drag_origin + self.gizmo_drag_delta_a,
                        axis,
                    )
                });
                self.gizmo_drag_delta_a += axis.unit_dir() * delta_s;
            }
            TransformGizmoMode::Rotate => {
                let d_deg = dx_px * 0.45;
                match axis {
                    TransformGizmoAxis::X => self.gizmo_drag_angle_deg.x += d_deg,
                    TransformGizmoAxis::Y => self.gizmo_drag_angle_deg.y += d_deg,
                    TransformGizmoAxis::Z => self.gizmo_drag_angle_deg.z += d_deg,
                }
            }
            TransformGizmoMode::Off
            | TransformGizmoMode::Sculpt
            | TransformGizmoMode::Draw
            | TransformGizmoMode::ShapeFill
            | TransformGizmoMode::BoxSelect => return,
        }

        let mate_tfs = self.assembly.part_rigid_transforms();
        let num_parts = self.assembly.parts.len().max(mate_tfs.len()).max(1);
        let mut transforms: Vec<[[f32; 4]; 4]> = (0..num_parts)
            .map(|i| {
                mate_tfs.get(i).copied().map_or(
                    Mat4::IDENTITY.to_cols_array_2d(),
                    eutactic_phys::rigid_to_mat4_f32,
                )
            })
            .collect();
        let pid_idx = usize::from(self.gizmo_drag_part_id);
        if let Some(slot) = transforms.get_mut(pid_idx) {
            let rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                self.gizmo_drag_angle_deg.x.to_radians(),
                self.gizmo_drag_angle_deg.y.to_radians(),
                self.gizmo_drag_angle_deg.z.to_radians(),
            );
            let o = self.gizmo_drag_origin;
            let delta_mat = Mat4::from_translation(o + self.gizmo_drag_delta_a)
                * Mat4::from_quat(rot)
                * Mat4::from_translation(-o);
            let base_mat = Mat4::from_cols_array_2d(slot);
            *slot = (delta_mat * base_mat).to_cols_array_2d();
        }
        self.machine_part_transforms = transforms;
        self.machine_transforms_dirty = true;
        self.gizmo_drag_min_clearance_a = self.compute_dragged_part_min_clearance();
    }

    /// Commits the completed 3D Part Transform Gizmo drag cleanly into the active recipe (or direct
    /// atom edit when no recipe is loaded) and resets temporary GPU preview transforms.
    pub fn finish_gizmo_drag(&mut self) -> Option<(String, Option<String>)> {
        if !self.gizmo_dragging {
            return None;
        }
        self.gizmo_dragging = false;
        let pid = self.gizmo_drag_part_id;
        let delta_a = self.gizmo_drag_delta_a;
        let angle_deg = self.gizmo_drag_angle_deg;
        let mode = self.transform_gizmo_mode;
        self.transform_gizmo_axis = None;
        self.gizmo_drag_delta_a = Vec3::ZERO;
        self.gizmo_drag_angle_deg = Vec3::ZERO;
        self.gizmo_drag_min_clearance_a = None;
        self.machine_part_transforms.clear();
        self.machine_transforms_dirty = false;
        self.gpu_dirty = true;

        match mode {
            TransformGizmoMode::Translate if delta_a.length() > 0.05 => {
                let d = [
                    f64::from(delta_a.x),
                    f64::from(delta_a.y),
                    f64::from(delta_a.z),
                ];
                if self.active_recipe.is_some() {
                    self.push_undo_snapshot();
                    if let Some(ref mut rec) = self.active_recipe
                        && recipe_translate_part(rec, usize::from(pid), d).is_ok()
                        && let Ok(toml) = rec.to_toml_string()
                    {
                        self.request_rebuild_preserving_undo(false);
                        return Some((
                            format!(
                                "Moved part by ({:+.2}, {:+.2}, {:+.2}) Å.",
                                d[0], d[1], d[2]
                            ),
                            Some(toml),
                        ));
                    }
                }
                let atom_indices: Vec<usize> = self
                    .assembly
                    .atoms
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| (a.part_id == pid).then_some(i))
                    .collect();
                let sum = self.apply_direct_edit(&AtomicEditOp::NudgeAtoms {
                    atom_indices,
                    delta_angstrom: DVec3::from_array(d),
                });
                Some((sum.description, None))
            }
            TransformGizmoMode::Rotate if angle_deg.length() > 0.5 => {
                let r = [
                    f64::from(angle_deg.x),
                    f64::from(angle_deg.y),
                    f64::from(angle_deg.z),
                ];
                if self.active_recipe.is_some() {
                    self.push_undo_snapshot();
                    if let Some(ref mut rec) = self.active_recipe
                        && recipe_rotate_part(rec, usize::from(pid), r).is_ok()
                        && let Ok(toml) = rec.to_toml_string()
                    {
                        self.request_rebuild_preserving_undo(false);
                        return Some((
                            format!(
                                "Rotated part by ({:+.1}°, {:+.1}°, {:+.1}°).",
                                r[0], r[1], r[2]
                            ),
                            Some(toml),
                        ));
                    }
                }
                let (axis, deg) = if r[0].abs() >= r[1].abs() && r[0].abs() >= r[2].abs() {
                    ([1.0, 0.0, 0.0], r[0])
                } else if r[1].abs() >= r[2].abs() {
                    ([0.0, 1.0, 0.0], r[1])
                } else {
                    ([0.0, 0.0, 1.0], r[2])
                };
                let origin_d = DVec3::new(
                    f64::from(self.gizmo_drag_origin.x),
                    f64::from(self.gizmo_drag_origin.y),
                    f64::from(self.gizmo_drag_origin.z),
                );
                let sum = self.apply_direct_edit(&AtomicEditOp::RotatePart {
                    part_id: pid,
                    axis_origin: origin_d,
                    axis_dir: DVec3::from_array(axis),
                    angle_deg: deg,
                });
                Some((sum.description, None))
            }
            _ => None,
        }
    }

    /// Computes the exact closest inter-part atom pair `(pos_on_part, pos_on_neighbor, dist_a)`
    /// between `pid` and all other visible parts (applying any active gizmo drag when `apply_drag`).
    #[must_use]
    pub fn compute_part_closest_interpart_pair(
        &self,
        pid: u16,
        apply_drag: bool,
    ) -> Option<(Vec3, Vec3, f64)> {
        if self.assembly.parts.len() < 2 {
            return None;
        }
        let rot = if apply_drag {
            Quat::from_euler(
                glam::EulerRot::XYZ,
                self.gizmo_drag_angle_deg.x.to_radians(),
                self.gizmo_drag_angle_deg.y.to_radians(),
                self.gizmo_drag_angle_deg.z.to_radians(),
            )
        } else {
            Quat::IDENTITY
        };
        let o = self.gizmo_drag_origin;
        let delta = if apply_drag {
            self.gizmo_drag_delta_a
        } else {
            Vec3::ZERO
        };
        let posed = self.assembly.posed_positions();
        let vis: Vec<bool> = self.assembly.parts.iter().map(|p| p.visible).collect();

        let mut moved_pts: Vec<Vec3> = Vec::new();
        let mut moved_min = Vec3::splat(f32::INFINITY);
        let mut moved_max = Vec3::splat(f32::NEG_INFINITY);
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                let tp = if apply_drag {
                    rot * (pf - o) + o + delta
                } else {
                    pf
                };
                moved_min = moved_min.min(tp);
                moved_max = moved_max.max(tp);
                moved_pts.push(tp);
            }
        }
        if moved_pts.is_empty() {
            return None;
        }
        let mut pad = Vec3::splat(8.0);
        let mut other_pts: Vec<Vec3> = Vec::new();
        for _ in 0..2 {
            let box_min = moved_min - pad;
            let box_max = moved_max + pad;
            other_pts.clear();
            for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
                if a.part_id != pid && vis.get(usize::from(a.part_id)).copied().unwrap_or(true) {
                    let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                    if pf.cmpge(box_min).all() && pf.cmple(box_max).all() {
                        other_pts.push(pf);
                    }
                }
            }
            if !other_pts.is_empty() {
                break;
            }
            pad = Vec3::splat(80.0);
        }
        if other_pts.is_empty() {
            return None;
        }
        let step_m = (moved_pts.len() / 800).max(1);
        let step_o = (other_pts.len() / 800).max(1);
        let mut best_d2 = f32::INFINITY;
        let mut best_a = moved_pts[0];
        let mut best_b = other_pts[0];
        for &mp in moved_pts.iter().step_by(step_m) {
            for &op in other_pts.iter().step_by(step_o) {
                let d2 = mp.distance_squared(op);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_a = mp;
                    best_b = op;
                }
            }
        }
        // Local refinement around the coarse winner so Snap 0.34 nm is exact!
        if step_m > 1 || step_o > 1 {
            let refine_r2 = (best_d2.sqrt() + 3.5).powi(2);
            let near_m: Vec<Vec3> = moved_pts
                .iter()
                .copied()
                .filter(|p| p.distance_squared(best_b) <= refine_r2)
                .collect();
            let near_o: Vec<Vec3> = other_pts
                .iter()
                .copied()
                .filter(|p| p.distance_squared(best_a) <= refine_r2)
                .collect();
            for &mp in &near_m {
                for &op in &near_o {
                    let d2 = mp.distance_squared(op);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_a = mp;
                        best_b = op;
                    }
                }
            }
        }
        best_d2
            .is_finite()
            .then(|| (best_a, best_b, f64::from(best_d2.sqrt())))
    }

    /// Attempts to begin an interactive live-FIRE local-patch `Sculpt` drag on the atom picked at
    /// normalized viewport UV `(u, v)`. Returns `true` when an atom was grabbed.
    pub fn try_begin_sculpt_drag(&mut self, u: f32, v: f32) -> bool {
        if self.transform_gizmo_mode != TransformGizmoMode::Sculpt
            || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
        {
            return false;
        }
        let view_settings = self.view;
        let Some(picked) = self
            .renderer
            .as_ref()
            .and_then(|r| r.pick_atom_at_uv(u, v, view_settings))
        else {
            return false;
        };
        let Some(atom) = self.assembly.atoms.get(picked) else {
            return false;
        };
        let pid = atom.part_id;
        let (delta, _) = self.active_delta_for_assembly(&self.assembly);
        let Ok(session) = LocalPatchDisplacer::new(
            &self.assembly,
            &[picked],
            LocalPatchConfig {
                use_neural_warmstart: self.use_neural_fire_warmstart,
                ..LocalPatchConfig::default()
            },
            delta,
        ) else {
            return false;
        };
        let rest_c = session.anchor_start_centroid();
        let rest_c_f32 = Vec3::new(rest_c.x as f32, rest_c.y as f32, rest_c.z as f32);
        let world_plane = self
            .renderer
            .as_ref()
            .map_or(rest_c_f32, |r| r.part_rest_to_world(pid, rest_c_f32));

        self.select_atom_for_caliper(Some(picked), false);
        self.sculpt_session = Some(session);
        self.sculpt_dragging = true;
        self.sculpt_anchor_atom = Some(picked);
        self.sculpt_anchor_part_id = pid;
        self.sculpt_plane_world = world_plane;
        self.sculpt_last_report = None;
        true
    }

    /// Advances an active live-FIRE `Sculpt` drag toward cursor UV `(u, v)`, stepping the bounded
    /// local patch (`< 2 ms`) and patching only the touched GPU atom & bond slots (`< 50 µs`).
    pub fn update_sculpt_drag(&mut self, u: f32, v: f32) {
        if !self.sculpt_dragging {
            return;
        }
        let Some(world_target) = self
            .renderer
            .as_ref()
            .and_then(|r| r.ray_plane_intersection_at_uv(u, v, self.sculpt_plane_world))
        else {
            return;
        };
        let rest_target_f32 = self.renderer.as_ref().map_or(world_target, |r| {
            r.world_to_part_rest(self.sculpt_anchor_part_id, world_target)
        });
        let rest_target = DVec3::new(
            f64::from(rest_target_f32.x),
            f64::from(rest_target_f32.y),
            f64::from(rest_target_f32.z),
        );
        let report = {
            let Some(session) = self.sculpt_session.as_mut() else {
                return;
            };
            session.step_toward(rest_target)
        };
        if let Some(renderer) = self.renderer.as_mut() {
            let patch: Vec<(usize, [f32; 3])> = report
                .updates
                .iter()
                .map(|&(idx, p)| (idx, [p.x as f32, p.y as f32, p.z as f32]))
                .collect();
            renderer.patch_local_positions(&patch, self.sculpt_anchor_atom);
        }
        self.sculpt_last_report = Some(report);
    }

    /// Commits a completed live-FIRE `Sculpt` drag into a single `⌘Z` Undo step
    /// (`AtomicEditOp::ApplyLocalPositions`), refreshing Atomic DRC and full GPU buffers.
    pub fn finish_sculpt_drag(&mut self) -> Option<String> {
        if !self.sculpt_dragging {
            return None;
        }
        self.sculpt_dragging = false;
        let session = self.sculpt_session.take();
        let last_report = self.sculpt_last_report.take();
        self.sculpt_anchor_atom = None;

        let Some(session) = session else {
            self.gpu_dirty = true;
            return None;
        };
        let moved = last_report
            .as_ref()
            .is_some_and(|r| r.anchor_displacement_angstrom > 0.02);
        if !moved {
            self.gpu_dirty = true;
            return None;
        }
        let updates = session.commit_updates();
        let disp_a = last_report
            .as_ref()
            .map_or(0.0, |r| r.anchor_displacement_angstrom);
        let stretch_pct = last_report.as_ref().map_or(0.0, |r| r.max_bond_stretch_pct);
        let label = format!(
            "Sculpted {} local atoms (Δ {disp_a:.2} Å, peak bond stretch {stretch_pct:.1}%).",
            updates.len()
        );
        let sum = self.apply_direct_edit(&AtomicEditOp::ApplyLocalPositions {
            updates,
            label: label.clone(),
        });
        Some(sum.description)
    }

    /// Covalently grafts a [`NanomechMotif`] onto `atom_idx` (replacing a selected terminal
    /// passivant automatically) and optionally runs 1-click bounded-radius FIRE settling (`settle`)
    /// inside a single atomic `⌘Z` Undo step.
    pub fn graft_motif_and_settle(
        &mut self,
        atom_idx: usize,
        motif: NanomechMotif,
        twist_deg: f64,
        settle: bool,
    ) -> Result<String, String> {
        let mut working = self.assembly.clone();
        let opts = MotifGraftOptions {
            twist_deg,
            auto_optimize_twist: true,
            replace_terminal_passivant: true,
        };
        let graft = graft_nanomech_motif(&mut working, atom_idx, motif, opts)?;
        let mut settle_note = String::new();
        if settle && !graft.added_atom_indices.is_empty() {
            let mut seeds = Vec::with_capacity(graft.added_atom_indices.len() + 1);
            seeds.push(graft.host_atom_index);
            seeds.extend_from_slice(&graft.added_atom_indices);
            let (delta, _) = self.active_delta_for_assembly(&working);
            if let Ok(rep) = settle_local_patch_with_warmstart(
                &working,
                &seeds,
                2,
                80,
                delta,
                self.use_neural_fire_warmstart,
            ) {
                let _ = apply_atomic_edit(
                    &mut working,
                    &AtomicEditOp::ApplyLocalPositions {
                        updates: rep.updates,
                        label: "Post-graft local settle".to_string(),
                    },
                );
                settle_note = format!(
                    " Settled {} local atoms ({:.1} ms, max F {:.2} eV/Å).",
                    rep.mobile_atoms, rep.elapsed_ms, rep.final_max_force_ev_a
                );
            }
        }

        self.push_undo_snapshot();
        self.assembly = working;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.stiffness_report = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.batch_selected_atoms.clear();
        self.caliper_atoms = vec![graft.host_atom_index];
        self.refresh_pose_and_drc();
        self.sync_caliper_to_view();

        let drc_note = if self.drc.error_count == 0 {
            "DRC clean (0 errors)."
        } else {
            "Check Atomic DRC drawer for tight contacts."
        };
        Ok(format!("{}{settle_note} {drc_note}", graft.description))
    }

    /// Runs 1-click bounded-radius FIRE relaxation around `atoms` and commits one `⌘Z` Undo step.
    pub fn settle_selected_local_patch(&mut self, atoms: &[usize]) -> Result<String, String> {
        let (delta, _) = self.active_delta_for_assembly(&self.assembly);
        let rep = settle_local_patch_with_warmstart(
            &self.assembly,
            atoms,
            2,
            80,
            delta,
            self.use_neural_fire_warmstart,
        )?;
        let label = format!(
            "Settled {} local atoms ({} steps, ΔE {:+.2} eV, max F {:.2} eV/Å in {:.1} ms).",
            rep.mobile_atoms,
            rep.steps_taken,
            rep.final_energy_ev - rep.initial_energy_ev,
            rep.final_max_force_ev_a,
            rep.elapsed_ms
        );
        let sum = self.apply_direct_edit(&AtomicEditOp::ApplyLocalPositions {
            updates: rep.updates,
            label,
        });
        Ok(sum.description)
    }

    /// Extracts the currently selected part (including sculpted edits and grafted motifs) as a
    /// standalone centered [`Assembly`] ready to export to `.mmp` or `.mol2` for reuse as
    /// `kind = "import"` in `.eutactic.toml` recipes.
    pub fn extract_selected_part(&self) -> Result<(Assembly, String), String> {
        let pid = self
            .selected_part
            .or_else(|| {
                self.view
                    .selected_atom
                    .and_then(|idx| self.assembly.atoms.get(idx).map(|a| a.part_id))
            })
            .or_else(|| self.assembly.parts.first().map(|p| p.id))
            .ok_or_else(|| "No part is currently selected to export.".to_string())?;
        let part_asm = extract_part_assembly(&self.assembly, pid)?;
        let slug: String = part_asm
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect::<String>()
            .trim_matches('_')
            .to_string();
        let clean_slug = if slug.is_empty() {
            format!("part_{pid}")
        } else {
            slug
        };
        Ok((part_asm, clean_slug))
    }

    /// Returns the live 3D closest-pair clearance laser overlay when the Transform Gizmo is active.
    #[must_use]
    pub fn active_closest_pair_overlay(&self) -> Option<ClosestPairOverlay> {
        if !matches!(
            self.transform_gizmo_mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) || self.active_mode != WorkbenchMode::Design
            || self.factory_scene_mounted
            || self.assembly.parts.len() < 2
        {
            return None;
        }
        let pid = if self.gizmo_dragging {
            self.gizmo_drag_part_id
        } else {
            self.selected_part
                .or_else(|| self.assembly.parts.first().map(|p| p.id))?
        };
        let (pos_a, pos_b, dist) =
            self.compute_part_closest_interpart_pair(pid, self.gizmo_dragging)?;
        Some(ClosestPairOverlay {
            pos_a,
            pos_b,
            distance_a: dist as f32,
        })
    }

    /// Snaps `part_id` along the exact closest inter-part atom normal to hit `target_gap_a` (`3.40 Å`).
    pub fn visual_snap_part_to_clearance(
        &mut self,
        part_id: u16,
        target_gap_a: f64,
    ) -> Result<(String, String), String> {
        let Some((pa, pb, dist)) = self.compute_part_closest_interpart_pair(part_id, false) else {
            return Err(
                "Need at least two visible parts to snap inter-part van der Waals clearance."
                    .to_string(),
            );
        };
        let sep = pa - pb;
        let dir = if sep.length_squared() > 1.0e-6 {
            sep.normalize()
        } else {
            Vec3::X
        };
        let shift = (target_gap_a - dist).clamp(-25.0, 25.0);
        if shift.abs() < 0.02 {
            self.playbook_optimized = true;
            let toml = self
                .active_recipe
                .as_ref()
                .and_then(|r| r.to_toml_string().ok())
                .unwrap_or_default();
            return Ok((
                format!(
                    "Part already at ideal {:.2} Å ({:.3} nm) clearance",
                    dist,
                    dist * 0.1
                ),
                toml,
            ));
        }
        let delta = [
            f64::from(dir.x) * shift,
            f64::from(dir.y) * shift,
            f64::from(dir.z) * shift,
        ];
        self.push_undo_snapshot();
        if self.should_edit_assembly_directly() {
            for a in &mut self.assembly.atoms {
                if a.part_id == part_id {
                    a.pos[0] += delta[0];
                    a.pos[1] += delta[1];
                    a.pos[2] += delta[2];
                }
            }
            let d_vec = DVec3::from_array(delta);
            for mate in &mut self.assembly.mates {
                match mate {
                    KinematicMate::Revolute {
                        part_id: mp,
                        axis_origin,
                        ..
                    }
                    | KinematicMate::Helical {
                        part_id: mp,
                        axis_origin,
                        ..
                    } if *mp == part_id => {
                        *axis_origin += d_vec;
                    }
                    _ => {}
                }
            }
            self.playbook_optimized = true;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.gpu_dirty = true;
            self.clear_machine_sim();
            self.machine_telemetry = None;
            self.machine_playing = false;
            self.refresh_pose_and_drc();
            if self.active_mode == WorkbenchMode::Simulate {
                self.init_machine_sim();
            }
            return Ok((
                format!(
                    "Snapped part clearance {:.2} Å → {:.2} Å (Δ {:.2} Å)",
                    dist, target_gap_a, shift
                ),
                String::new(),
            ));
        }
        let res = self
            .require_editable_recipe_mut("Snap part clearance")
            .and_then(|rec| {
                recipe_translate_part(rec, usize::from(part_id), delta)?;
                rec.to_toml_string().map_err(|e| e.to_string())
            });
        match res {
            Ok(toml) => {
                self.playbook_optimized = true;
                self.request_rebuild_preserving_undo(false);
                Ok((
                    format!(
                        "Snapped part clearance {:.2} Å → {:.2} Å (Δ {:.2} Å)",
                        dist, target_gap_a, shift
                    ),
                    toml,
                ))
            }
            Err(err) => {
                self.rollback_failed_recipe_edit();
                Err(err)
            }
        }
    }

    /// Submits an off-thread Parametric Design-Space Sweep across `param_name`.
    pub fn request_design_sweep(
        &mut self,
        param_name: String,
        min_val: f64,
        max_val: f64,
        samples: usize,
    ) {
        let Some(rec) = self.active_recipe.clone() else {
            self.pending_toast = Some((
                true,
                "Fork the preset as an editable recipe to run a Parametric Design Sweep."
                    .to_string(),
            ));
            return;
        };
        self.playbook_optimized = true;
        self.worker
            .submit_design_sweep(rec, param_name, min_val, max_val, samples);
    }

    /// Fast real-time minimum inter-part atomic clearance (`Å`) between the currently dragged part
    /// and all other visible parts, using AABB overlap culling so dragging stays locked at 60–120 fps.
    #[must_use]
    pub fn compute_dragged_part_min_clearance(&self) -> Option<f64> {
        if self.assembly.parts.len() < 2 {
            return None;
        }
        let pid = self.gizmo_drag_part_id;
        let rot = Quat::from_euler(
            glam::EulerRot::XYZ,
            self.gizmo_drag_angle_deg.x.to_radians(),
            self.gizmo_drag_angle_deg.y.to_radians(),
            self.gizmo_drag_angle_deg.z.to_radians(),
        );
        let o = self.gizmo_drag_origin;
        let delta = self.gizmo_drag_delta_a;
        let posed = self.assembly.posed_positions();

        let mut moved_pts: Vec<Vec3> = Vec::new();
        let mut moved_min = Vec3::splat(f32::INFINITY);
        let mut moved_max = Vec3::splat(f32::NEG_INFINITY);
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                let tp = rot * (pf - o) + o + delta;
                moved_min = moved_min.min(tp);
                moved_max = moved_max.max(tp);
                moved_pts.push(tp);
            }
        }
        if moved_pts.is_empty() {
            return None;
        }
        let pad = Vec3::splat(6.5);
        let box_min = moved_min - pad;
        let box_max = moved_max + pad;

        let mut other_pts: Vec<Vec3> = Vec::new();
        for (a, &p) in self.assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id != pid {
                let pf = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                if pf.cmpge(box_min).all() && pf.cmple(box_max).all() {
                    other_pts.push(pf);
                }
            }
        }
        if other_pts.is_empty() {
            return Some(6.5);
        }
        // Stride-cap very dense multi-part assemblies so drag HUD stays < 0.5 ms per frame.
        let step_m = (moved_pts.len() / 600).max(1);
        let step_o = (other_pts.len() / 600).max(1);
        let mut min_d2 = f32::INFINITY;
        for &mp in moved_pts.iter().step_by(step_m) {
            for &op in other_pts.iter().step_by(step_o) {
                let d2 = mp.distance_squared(op);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
        min_d2.is_finite().then(|| f64::from(min_d2.sqrt()))
    }

    /// Reads and loads a declarative recipe from disk, enabling live file watching.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_recipe_from_path(
        &mut self,
        path: PathBuf,
        refit: bool,
    ) -> Result<AssemblyRecipe, String> {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
        self.recipe_live_watch = true;
        self.load_recipe_text(&text, Some(path), refit)
    }

    /// Applies coordinate snapshot `frame_idx` from the active trajectory onto the 3D assembly
    /// and updates per-frame dynamic covalent bond inference when enabled.
    pub fn apply_trajectory_frame(&mut self, frame_idx: usize) {
        let Some(ref traj) = self.trajectory else {
            return;
        };
        if traj.frames.is_empty() {
            return;
        }
        let clamped = frame_idx.min(traj.frames.len() - 1);
        self.traj_frame = clamped;
        if let Some(frame) = traj.frames.get(clamped)
            && frame.positions.len() == self.assembly.atoms.len()
        {
            for (atom, p) in self.assembly.atoms.iter_mut().zip(frame.positions.iter()) {
                atom.pos = [p.x, p.y, p.z];
            }
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            for mate in &mut self.assembly.mates {
                mate.set_scalar(0.0);
            }
            self.refresh_dynamic_bonds_for_active_frame();
            // Update live per-frame rotation and inter-gear contact telemetry.
            let (mate_rots, contact_gap) = if let Some(ref traj) = self.trajectory
                && let Some(frame) = traj.frames.get(clamped)
            {
                let part_ids: Vec<u16> = self.assembly.atoms.iter().map(|a| a.part_id).collect();
                let rots = self
                    .assembly
                    .mates
                    .iter()
                    .filter_map(|m| {
                        if let eutactic_core::KinematicMate::Revolute {
                            name,
                            part_id,
                            axis_origin,
                            axis_dir,
                            ..
                        } = m
                        {
                            let deg = measure_part_rotation_deg(
                                &traj.frames[..=clamped],
                                &part_ids,
                                *part_id,
                                axis_origin.to_array(),
                                axis_dir.to_array(),
                            );
                            let short = name
                                .split_whitespace()
                                .take(2)
                                .collect::<Vec<_>>()
                                .join(" ");
                            Some((short, deg))
                        } else {
                            None
                        }
                    })
                    .collect();
                let gap = self.assembly.mate_couplings.first().and_then(|c| {
                    let pa = self.assembly.mates.get(c.driver_mate_idx)?.part_id();
                    let pb = self.assembly.mates.get(c.follower_mate_idx)?.part_id();
                    eutactic_phys::measure_frame_min_inter_part_gap_a(
                        &frame.positions,
                        &part_ids,
                        pa,
                        pb,
                    )
                });
                (rots, gap)
            } else {
                (Vec::new(), None)
            };
            self.traj_frame_mate_rotations = mate_rots;
            self.traj_frame_contact_gap_a = contact_gap;
            self.gpu_dirty = true;
        }
    }

    /// Recomputes dynamic covalent bonds and frame-0 bond diff for the active trajectory frame.
    pub fn refresh_dynamic_bonds_for_active_frame(&mut self) {
        if !self.dynamic_bonds_enabled
            || self.assembly.atoms.len() > 20_000
            || (self.view.render_style == RenderStyle::SpaceFilling
                && self.assembly.atoms.len() > 4_000)
        {
            self.frame_dynamic_bonds.clear();
            self.frame_bond_diff = None;
            return;
        }
        let Some(ref traj) = self.trajectory else {
            self.frame_dynamic_bonds.clear();
            self.frame_bond_diff = None;
            return;
        };
        let elements: Vec<Element> = self.assembly.atoms.iter().map(|a| a.element).collect();
        if self.ref_dynamic_bonds.is_empty()
            && let Some(f0) = traj.frames.first()
            && f0.positions.len() == elements.len()
        {
            self.ref_dynamic_bonds =
                infer_dynamic_bonds(&elements, &f0.positions, DEFAULT_DYNAMIC_BOND_SCALE);
        }
        if let Some(frame) = traj.frames.get(self.traj_frame)
            && frame.positions.len() == elements.len()
        {
            let cur = infer_dynamic_bonds(&elements, &frame.positions, DEFAULT_DYNAMIC_BOND_SCALE);
            self.frame_bond_diff = Some(diff_dynamic_bonds(&self.ref_dynamic_bonds, &cur));
            self.frame_dynamic_bonds = cur;
        }
    }

    /// Submits a background M5b reactive sub-box carve + M4 `6×6` spring calibration.
    pub fn request_carve_subbox(&mut self) {
        self.build_error = None;
        self.worker.submit_carve_subbox(
            self.reactive_scenario,
            self.assembly.clone(),
            self.reactive_arm_scale,
        );
    }

    /// Submits a background M5b live reactive coupling run (LAMMPS AIREBO or localhost MLIP HTTP).
    pub fn request_reactive_run(&mut self) {
        let Some(subbox) = self.active_subbox.clone() else {
            self.request_carve_subbox();
            return;
        };
        let cal = self.subbox_calibration.clone().unwrap_or_else(|| {
            let mech = self.reactive_arm_scale.mechanics_report();
            BoundarySpringCalibration::from_stiffness_6x6(&subbox, mech.stiffness_6x6)
        });
        self.build_error = None;
        self.worker.submit_reactive_run(
            subbox,
            cal,
            self.reactive_backend,
            self.mlip_endpoint_url.clone(),
        );
    }

    /// Submits a background FIRE energy minimization pass on the current assembly.
    pub fn request_relax(&mut self) {
        self.build_error = None;
        let delta = self.selected_delta();
        let gpu = self.gpu_solver.clone();
        let fire_cfg = FireConfig {
            use_neural_warmstart: self.use_neural_fire_warmstart,
            ..FireConfig::default()
        };
        self.worker
            .submit_relax(self.assembly.clone(), fire_cfg, delta, gpu);
    }

    /// Submits a background 300 K BAOAB Langevin thermal dynamics simulation on the current assembly.
    pub fn request_thermal_md(&mut self) {
        self.build_error = None;
        let delta = self.selected_delta();
        let gpu = self.gpu_solver.clone();
        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: 80.0,
            steps: 240,
            max_frames: 36,
            ..LangevinConfig::default()
        };
        self.worker
            .submit_thermal_md(self.assembly.clone(), cfg, delta, gpu);
    }

    /// Submits a background GPU-accelerated full-atomistic driven MD simulation using the
    /// assembly's primary authored mates (leaving coupled follower gears unconstrained so they
    /// spin purely from interatomic tooth-on-tooth contact).
    pub fn request_driven_md(&mut self) {
        self.build_error = None;
        // Prefer the bundled AIREBO C/H Two-Scale Δ-NN whenever the active assembly is pure C/H
        // (matching our diamondoid + CNT gears), otherwise fall back to the selected force model.
        let is_ch_only = !self.assembly.atoms.is_empty()
            && self.assembly.atoms.iter().all(|a| {
                matches!(
                    a.element,
                    eutactic_core::Element::C | eutactic_core::Element::H
                )
            });
        let elements: Vec<Element> = self.assembly.atoms.iter().map(|a| a.element).collect();
        let delta = self
            .selected_delta()
            .filter(|d| d.check_elements_supported(&elements).is_ok())
            .or_else(|| {
                if is_ch_only {
                    self.bundled_delta.clone()
                } else {
                    self.bundled_dft_delta
                        .as_ref()
                        .filter(|d| d.check_elements_supported(&elements).is_ok())
                        .cloned()
                }
            });
        let gpu = self.gpu_solver.clone();
        // Auto-pre-position coupled gear assemblies just ~1.5° before real atomic Pauli flank
        // contact (`2.45 Å` H-H onset, zero magic numbers) so the trajectory shows the visible
        // collision kiss followed by ~18° of continuous physical tooth-on-tooth torque transfer.
        let mut md_asm = self.assembly.clone();
        if let Some((drv_idx, lead_deg)) =
            eutactic_phys::compute_coupled_mate_contact_lead_deg(&md_asm, 2.45)
            && lead_deg > 2.0
            && let Some(eutactic_core::KinematicMate::Revolute { angle_deg, .. }) =
                md_asm.mates.get_mut(drv_idx)
        {
            *angle_deg += lead_deg - 1.5;
        }
        let has_coupled_followers = !md_asm.mate_couplings.is_empty();
        // On standalone bearings/rotors with no coupled follower gears, restrict the kinematic
        // motor drive to the inner 35% radial hub so the outer bearing raceway and sliding
        // interface remain elastically free to respond to interatomic forces.
        let elastic_hub = (!has_coupled_followers).then_some(0.35);
        let drives = md_drives_from_assembly_mates_with_options(
            &md_asm,
            std::f64::consts::TAU / 48.0, // 7.5°/ps (~380 m/s smooth C² ramped nanomechanical drive)
            0.5,
            elastic_hub,
        );
        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: if drives.is_empty() {
                80.0
            } else if has_coupled_followers {
                0.0
            } else {
                100.0
            },
            steps: if drives.is_empty() { 240 } else { 6_400 },
            max_frames: 60,
            drives,
            ..LangevinConfig::default()
        };
        self.worker.submit_thermal_md(md_asm, cfg, delta, gpu);
    }

    /// Submits a background numerical `6×6` Cartesian stiffness & 300 K jitter probe on the active part.
    pub fn request_stiffness_probe(&mut self) {
        self.build_error = None;
        let target_part = self
            .selected_part
            .or_else(|| self.assembly.mates.first().map(|m| m.part_id()))
            .or_else(|| self.assembly.parts.last().map(|p| p.id))
            .unwrap_or(0);
        let delta = self.selected_delta();
        let cfg = StiffnessProbeConfig {
            relax_steps: 20,
            ..StiffnessProbeConfig::default()
        };
        self.worker
            .submit_stiffness_probe(self.assembly.clone(), target_part, cfg, delta);
    }

    /// Submits a background kinematic PMF sweep along the active movable mate.
    pub fn request_pmf_sweep(&mut self, samples: usize) {
        self.build_error = None;
        let mate_idx = self.clamped_mate_index().unwrap_or(0);
        let delta = self.selected_delta();
        self.worker
            .submit_pmf(self.assembly.clone(), mate_idx, samples, delta);
    }

    /// Submits a background 5-axis Atomic DFM tooltip accessibility audit.
    pub fn request_dfm(&mut self) {
        self.build_error = None;
        self.worker
            .submit_dfm(self.assembly.clone(), self.dfm_config);
    }

    /// Returns the active M10 arm stiffness multiplier (`1.0`, `0.35`, or `0.002`).
    #[must_use]
    pub const fn mechanosynth_stiffness_scale(&self) -> f64 {
        match self.mechanosynth_stiffness_idx {
            1 => 0.35,
            2 => 0.002,
            _ => 1.0,
        }
    }

    /// Returns the active M10 [`TooltipKind`] matching `mechanosynth_op_idx`.
    #[must_use]
    pub const fn mechanosynth_active_tooltip(&self) -> TooltipKind {
        match self.mechanosynth_op_idx {
            1 => TooltipKind::Dcb6Ge,
            2 => TooltipKind::HDonation,
            _ => TooltipKind::HAbstraction,
        }
    }

    /// Returns a reference to the true parent workpiece (excluding any active sub-box preview).
    #[must_use]
    pub fn mechanosynth_parent_assembly(&self) -> &Assembly {
        self.mechanosynth_preview_parent
            .as_ref()
            .unwrap_or(&self.assembly)
    }

    /// Builds a [`MechanosynthConfig`] reflecting current UI backend, stiffness scale, and MLIP URL.
    #[must_use]
    pub fn mechanosynth_config(&self) -> MechanosynthConfig {
        MechanosynthConfig {
            stiffness_scale: self.mechanosynth_stiffness_scale(),
            backend: self.mechanosynth_backend,
            mlip_endpoint_url: self.mlip_endpoint_url.clone(),
            use_heteroatomic_ge_tips: self.mechanosynth_backend.supports_germanium_tips(),
            ..MechanosynthConfig::default()
        }
    }

    /// Resolves the currently selected atom + Build/Place operation into a validated [`MechanosyntheticOp`].
    pub fn resolve_selected_mechanosynth_op(&self) -> Result<MechanosyntheticOp, String> {
        let parent = self.mechanosynth_parent_assembly();
        let target = self
            .view
            .selected_atom
            .filter(|&idx| idx < parent.atoms.len())
            .ok_or_else(|| {
                "Click a surface atom in the 3D viewport or click Auto-Pick Site.".to_string()
            })?;
        let candidate = match self.mechanosynth_op_idx {
            1 => {
                let partner = if self.caliper_atoms.len() >= 2
                    && self.caliper_atoms[0] < parent.atoms.len()
                    && self.caliper_atoms[1] < parent.atoms.len()
                    && self.caliper_atoms[0] != self.caliper_atoms[1]
                {
                    let a = self.caliper_atoms[0];
                    let b = self.caliper_atoms[1];
                    return resolve_mechanosynthetic_target(
                        parent,
                        MechanosyntheticOp::DepositDimer {
                            site_a: a,
                            site_b: b,
                        },
                    )
                    .map(|r| r.canonical_op)
                    .map_err(|e| e.to_string());
                } else {
                    resolve_dimer_partner(parent, target).ok_or_else(|| {
                        "Select two bare surface radical carbons (or abstract two adjacent hydrogens first)."
                            .to_string()
                    })?
                };
                MechanosyntheticOp::DepositDimer {
                    site_a: target,
                    site_b: partner,
                }
            }
            2 => MechanosyntheticOp::DonateHydrogen {
                target_atom: target,
            },
            _ => MechanosyntheticOp::AbstractHydrogen {
                target_atom: target,
            },
        };
        resolve_mechanosynthetic_target(parent, candidate)
            .map(|r| r.canonical_op)
            .map_err(|e| e.to_string())
    }

    /// Evaluates the live 5-axis Atomic DFM approach cone for the active target site and tooltip.
    #[must_use]
    pub fn preview_selected_approach_cone(&self) -> Option<SiteApproachCone> {
        let parent = self.mechanosynth_parent_assembly();
        let target = self
            .view
            .selected_atom
            .filter(|&idx| idx < parent.atoms.len())?;
        let cfg = DfmConfig {
            tooltip: self.mechanosynth_active_tooltip(),
            mode: DfmBuildMode::FinalState,
            approach_rays: 26,
            ..DfmConfig::default()
        };
        evaluate_site_approach(parent, target, &cfg)
    }

    /// Smart one-click site picker: walks through `H-Abstraction × 2 -> C2 Deposit -> H-Passivation × 2`
    /// on the central diamond `(100) 2×1` epitaxial dimer-row site, updating selection & camera focus.
    pub fn auto_pick_next_mechanosynth_site(&mut self) -> Result<(usize, usize), String> {
        if self.mechanosynth_preview_parent.is_some() {
            self.discard_mechanosynth_preview();
        }
        // 1. If a newly deposited C2 dimer carbon (sp2 / double-bonded active site) needs H-passivation, pick it.
        if let Some(c_idx) = self.assembly.atoms.iter().position(|a| {
            a.element == Element::C
                && a.flags.contains(AtomFlags::ACTIVE_SITE)
                && a.bond_count() < a.target_valence()
                && a.bonds
                    .iter()
                    .any(|b| b.order() == eutactic_core::BondOrder::Double)
        }) {
            self.mechanosynth_op_idx = 2;
            self.select_atom_for_caliper(Some(c_idx), false);
            return Ok((2, c_idx));
        }

        // 2. If two bare epitaxial dimer-row radicals exist, pick them for C2 Dimer Deposition!
        let pairs = find_diamond_100_epitaxial_pairs(&self.assembly);
        if let Some(bare) = pairs
            .iter()
            .find(|p| p.hydrogen_a.is_none() && p.hydrogen_b.is_none())
        {
            self.mechanosynth_op_idx = 1;
            self.caliper_atoms = vec![bare.carbon_a, bare.carbon_b];
            self.sync_caliper_to_view();
            return Ok((1, bare.carbon_a));
        }

        // 3. If one side of a central epitaxial pair is already bare, abstract its partner's H next.
        if let Some(half) = pairs
            .iter()
            .find(|p| p.hydrogen_a.is_none() ^ p.hydrogen_b.is_none())
            && let Some(h_idx) = half.hydrogen_a.or(half.hydrogen_b)
        {
            self.mechanosynth_op_idx = 0;
            self.select_atom_for_caliper(Some(h_idx), false);
            return Ok((0, h_idx));
        }

        // 4. Otherwise pick the central passivated epitaxial dimer-row H for Hydrogen Abstraction #1.
        if let Some(first) = pairs
            .iter()
            .find(|p| p.hydrogen_a.is_some() && p.hydrogen_b.is_some())
            && let Some(h_idx) = first.hydrogen_a
        {
            self.mechanosynth_op_idx = 0;
            self.select_atom_for_caliper(Some(h_idx), false);
            return Ok((0, h_idx));
        }

        // 5. General assembly fallback: evaluate exposed surface sites with 5-axis DFM reachability
        // so "Auto-Pick Best Exposed Site" works cleanly on any loaded bearing, gear, or custom part.
        let cfg = DfmConfig {
            tooltip: TooltipKind::HDonation,
            mode: DfmBuildMode::FinalState,
            approach_rays: 18,
            ..DfmConfig::default()
        };
        let mut best_radical: Option<(usize, f32)> = None;
        for (i, a) in self.assembly.atoms.iter().enumerate() {
            if a.element == Element::C
                && (a.flags.contains(AtomFlags::ACTIVE_SITE) || a.bond_count() < a.target_valence())
            {
                let score = evaluate_site_approach(&self.assembly, i, &cfg)
                    .map_or(0.0, |c| c.accessibility_fraction);
                if best_radical.is_none_or(|(_, s)| score > s) {
                    best_radical = Some((i, score));
                }
            }
        }
        if let Some((rad_c, _)) = best_radical {
            self.mechanosynth_op_idx = 2;
            self.select_atom_for_caliper(Some(rad_c), false);
            return Ok((2, rad_c));
        }

        // Scan the most exposed surface hydrogens (highest Z and outermost radial distance) via 5-axis approach.
        let mut h_candidates: Vec<(usize, f64)> = self
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element == Element::H && !a.bonds.is_empty())
            .map(|(i, a)| {
                let radial = a.pos[0].hypot(a.pos[1]);
                (i, a.pos[2] + 0.35 * radial)
            })
            .collect();
        h_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        h_candidates.truncate(48);

        let abs_cfg = DfmConfig {
            tooltip: TooltipKind::HAbstraction,
            mode: DfmBuildMode::FinalState,
            approach_rays: 18,
            ..DfmConfig::default()
        };
        let mut best_h: Option<(usize, f32, f64)> = None;
        for (h_idx, height_score) in h_candidates {
            if let Some(cone) = evaluate_site_approach(&self.assembly, h_idx, &abs_cfg) {
                let acc = cone.accessibility_fraction;
                let better = match best_h {
                    None => true,
                    Some((_, best_acc, best_h_score)) => {
                        acc > best_acc + 0.02
                            || ((acc - best_acc).abs() <= 0.02 && height_score > best_h_score)
                    }
                };
                if better {
                    best_h = Some((h_idx, acc, height_score));
                }
            }
        }
        if let Some((h_idx, _, _)) = best_h {
            self.mechanosynth_op_idx = 0;
            self.select_atom_for_caliper(Some(h_idx), false);
            return Ok((0, h_idx));
        }
        Err("No accessible surface hydrogen or radical site found on this assembly.".to_string())
    }

    /// Representative 300 K 3D RMS tip jitter (in picometers) for the active `Place` arm stiffness.
    #[must_use]
    pub const fn mechanosynth_arm_jitter_pm(&self) -> f64 {
        match self.mechanosynth_stiffness_idx {
            1 => 24.9,
            2 => 235.0,
            _ => 14.7,
        }
    }

    /// Builds the live 3D 5-axis tooltip approach cone and 300 K thermal jitter sphere overlay
    /// for the selected surface atom when `Place` mode is active.
    #[must_use]
    pub fn active_place_approach_overlay(&self) -> Option<ApproachConeOverlay> {
        if self.active_mode != WorkbenchMode::Place
            || self.factory_scene_mounted
            || self.mechanosynth_preview_parent.is_some()
        {
            return None;
        }
        let target_idx = self
            .caliper_atoms
            .first()
            .copied()
            .or(self.view.selected_atom)
            .filter(|&i| i < self.assembly.atoms.len())?;
        let cone = self.preview_selected_approach_cone()?;
        let posed = self.assembly.posed_positions();
        let pos_d = posed.get(target_idx).copied()?;
        let site_pos = Vec3::new(pos_d.x as f32, pos_d.y as f32, pos_d.z as f32);

        let approach_dir = if let Some(d) = cone.best_approach_dir {
            Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32).normalize_or(Vec3::Z)
        } else {
            // Even when blocked, orient the crimson cone outward from the assembly center so
            // the user sees why the tooltip envelope collides.
            let bb_center = self.assembly.posed_bounds().map_or(Vec3::ZERO, |b| {
                let c = 0.5 * (b.min + b.max);
                Vec3::new(c.x as f32, c.y as f32, c.z as f32)
            });
            (site_pos - bb_center).normalize_or(Vec3::Z)
        };
        let env = self.mechanosynth_active_tooltip().envelope();
        Some(ApproachConeOverlay {
            site_pos,
            approach_dir,
            half_angle_rad: (env.shank_half_angle_deg as f32).to_radians(),
            standoff_a: env.standoff_angstrom as f32,
            status: cone.status,
            jitter_radius_a: (self.mechanosynth_arm_jitter_pm() * 0.01) as f32,
        })
    }

    /// Validates tooltip state and target chemistry, then submits a live background M10 stroke.
    pub fn request_mechanosynth_stroke(&mut self) -> Result<(), String> {
        let op = self.resolve_selected_mechanosynth_op()?;
        let tooltip = op.tooltip_kind();
        if !self.tooltip_rack.is_loaded(tooltip) {
            return Err(format!(
                "{} is spent. Click Recharge Tooltip before running the next stroke.",
                tooltip.display_name()
            ));
        }
        let parent = self.mechanosynth_parent_assembly().clone();
        let cfg = self.mechanosynth_config();
        self.build_error = None;
        self.worker.submit_mechanosynth_stroke(parent, op, cfg);
        Ok(())
    }

    /// Commits the latest `TransferSucceeded` stroke into the full parent assembly with full Undo support.
    pub fn commit_mechanosynth_stroke(&mut self) -> Result<String, String> {
        let Some(report) = self.mechanosynth_report.take() else {
            return Err("No completed mechanosynthetic stroke to commit.".to_string());
        };
        let mut parent = self
            .mechanosynth_preview_parent
            .take()
            .unwrap_or_else(|| self.assembly.clone());
        let pre_snapshot = parent.clone();

        let commit = match report.commit_to_assembly(&mut parent, &mut self.tooltip_rack) {
            Ok(c) => c,
            Err(err) => {
                self.mechanosynth_preview_parent = Some(parent);
                self.mechanosynth_report = Some(report);
                return Err(err.to_string());
            }
        };

        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(pre_snapshot);
        self.redo_stack.clear();

        self.assembly = parent;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.drc = commit.post_commit_drc;
        self.dfm = None;
        self.active_subbox = None;
        self.subbox_calibration = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.ref_dynamic_bonds.clear();
        self.frame_dynamic_bonds.clear();
        self.frame_bond_diff = None;
        self.recompute_active_forces();
        self.caliper_atoms.clear();
        self.view.caliper_atoms = [None; 4];
        self.view.selected_atom = None;
        self.gpu_dirty = true;

        self.mechanosynth_history.push(commit.description.clone());
        if self.mechanosynth_history.len() > 24 {
            self.mechanosynth_history.remove(0);
        }
        Ok(commit.description)
    }

    /// Discards the active M10 reactive stroke preview and restores the full parent assembly.
    pub fn discard_mechanosynth_preview(&mut self) {
        if let Some(parent) = self.mechanosynth_preview_parent.take() {
            self.assembly = parent;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
            self.recompute_active_forces();
        }
        self.mechanosynth_report = None;
        self.active_subbox = None;
        self.subbox_calibration = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.ref_dynamic_bonds.clear();
        self.frame_dynamic_bonds.clear();
        self.frame_bond_diff = None;
        self.gpu_dirty = true;
    }

    /// Recharges the active operation's tooltip (or all spent tooltips) at the feedstock station.
    pub fn recharge_active_tooltip(&mut self) -> &'static str {
        let active = self.mechanosynth_active_tooltip();
        if !self.tooltip_rack.is_loaded(active) {
            self.tooltip_rack.recharge(active);
            return active.display_name();
        }
        for kind in TooltipKind::ALL {
            if !self.tooltip_rack.is_loaded(kind) {
                self.tooltip_rack.recharge(kind);
                return kind.display_name();
            }
        }
        self.tooltip_rack.recharge(active);
        active.display_name()
    }

    /// Returns `true` when any live playback, background worker, or video capture is running
    /// and needs periodic HUD telemetry refreshes.
    #[must_use]
    pub fn has_live_hud_activity(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        let capturing = self.active_capture.is_some();
        #[cfg(target_arch = "wasm32")]
        let capturing = self.wasm_capture_cancel.is_some();
        self.machine_playing
            || self.traj_playing
            || self.factory_playing
            || self.worker.is_busy()
            || capturing
    }

    /// Returns `true` when the viewport needs continuous paced redraws (live playback, background
    /// workers, pending GPU uploads, or short-lived UI timers) rather than sleeping at idle.
    #[must_use]
    pub fn needs_continuous_redraw(&self) -> bool {
        self.has_live_hud_activity()
            || self.gpu_dirty
            || self.machine_transforms_dirty
            || self.factory_wp_patch_dirty
            || self.pending_pose_eval_at.is_some()
            || self.mate_gizmo_until.is_some()
            || self.pending_toast.is_some()
            || self.async_pending_toast.borrow().is_some()
            || self
                .renderer
                .as_ref()
                .is_some_and(|r| r.needs_live_pathtrace_step(self.view))
    }

    /// Returns `true` when the viewport has been stationary long enough to display `"Idle"`.
    #[must_use]
    pub fn is_render_idle(&self) -> bool {
        !self.needs_continuous_redraw()
            && Instant::now().saturating_duration_since(self.last_active_frame)
                >= Duration::from_millis(500)
    }

    /// Active minimum frame interval for the native software pacer.
    #[must_use]
    pub fn active_frame_interval(
        &self,
        display_refresh_hz: Option<f64>,
        hw_vsync_active: bool,
    ) -> Option<std::time::Duration> {
        if let Some(custom_fps) = self.cli_frame_rate_override {
            let hz = f64::from(custom_fps.clamp(10, 1000));
            return Some(std::time::Duration::from_secs_f64(1.0 / hz));
        }
        self.preferences
            .frame_rate_limit
            .min_frame_interval(display_refresh_hz, hw_vsync_active)
    }

    /// Human-readable label for the active viewport frame-rate limit.
    #[must_use]
    pub fn effective_frame_rate_label(&self) -> String {
        if let Some(custom_fps) = self.cli_frame_rate_override {
            format!("{custom_fps} fps (CLI)")
        } else {
            self.preferences.frame_rate_limit.display_name().to_owned()
        }
    }

    /// Cancels any active non-blocking turntable or simulation video capture cleanly.
    pub fn cancel_active_capture(&mut self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(job) = self.active_capture.take() {
                job.cancel(self);
                return true;
            }
            false
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(flag) = self.wasm_capture_cancel.take() {
                flag.set(true);
                return true;
            }
            false
        }
    }

    /// Polls the background worker and renders one impostor frame if the renderer is initialized.
    pub fn tick_and_render(&mut self) -> (Option<wgpu::CommandBuffer>, bool) {
        let mut state_changed = false;
        if let Some(res) = self.worker.poll() {
            match res.outcome {
                Ok(WorkerPayload::Built {
                    output,
                    initial_strain_ev,
                    initial_force_mag,
                    initial_energy,
                    force_model_notice,
                }) => {
                    self.assembly = output.assembly;
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.pending_pose_eval_at = None;
                    self.drc = output.drc;
                    self.dfm = None;
                    self.passivation = output.passivation;
                    self.per_atom_strain_ev = initial_strain_ev;
                    self.per_atom_force_mag = initial_force_mag;
                    self.energy = initial_energy;
                    self.force_model_notice = force_model_notice;
                    self.is_relaxed = false;
                    self.pmf_curve = None;
                    self.trajectory = None;
                    self.traj_frame = 0;
                    self.traj_playing = false;
                    self.last_build_ms = res.elapsed_ms;
                    self.build_error = None;
                    self.mechanosynth_preview_parent = None;
                    self.mechanosynth_report = None;
                    self.machine_playing = false;
                    self.clear_machine_sim();
                    self.machine_telemetry = None;
                    self.machine_part_transforms.clear();
                    self.machine_fluid_sites.clear();
                    self.machine_transforms_dirty = false;
                    self.factory_playing = false;
                    self.factory_scene_mounted = false;
                    self.factory_saved_design_assembly = None;
                    self.factory_preflight = None;
                    self.machine_selected_joint_idx = 0;
                    self.view.selected_atom = None;
                    self.caliper_atoms.clear();
                    self.view.caliper_atoms = [None; 4];
                    // Preserve the user's selected part across visual CAD rebuilds whenever it still exists.
                    let sel_valid = self
                        .selected_part
                        .is_some_and(|pid| self.assembly.parts.iter().any(|p| p.id == pid));
                    if !sel_valid {
                        self.selected_part = self.assembly.parts.first().map(|p| p.id);
                    }
                    // Keep active_mate_idx within bounds and synced to the 3D mate axis gizmo.
                    if self.assembly.mates.is_empty() {
                        self.active_mate_idx = 0;
                    } else if self.active_mate_idx >= self.assembly.mates.len() {
                        self.active_mate_idx = self.assembly.mates.len() - 1;
                    }
                    self.view.active_mate_idx = self.active_mate_idx;
                    self.gpu_dirty = true;
                    if self.pending_auto_play_machine {
                        self.pending_auto_play_machine = false;
                        self.init_machine_sim();
                        self.machine_playing = true;
                    } else if self.active_mode == WorkbenchMode::Simulate {
                        self.init_machine_sim();
                    }
                    state_changed = true;
                }
                Ok(WorkerPayload::Relaxed {
                    result,
                    drc,
                    trajectory,
                    model_label,
                    used_gpu,
                    force_model_notice,
                }) => {
                    self.push_undo_snapshot();
                    for (atom, p) in self.assembly.atoms.iter_mut().zip(result.positions.iter()) {
                        atom.pos = [p.x, p.y, p.z];
                    }
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.pending_pose_eval_at = None;
                    for mate in &mut self.assembly.mates {
                        mate.set_scalar(0.0);
                    }
                    let delta = result.final_energy.total_ev - result.initial_energy.total_ev;
                    let accel = if used_gpu { "GPU" } else { "CPU" };
                    self.drc = drc;
                    self.per_atom_strain_ev = result.per_atom_strain_ev;
                    self.per_atom_force_mag = result.per_atom_force_mag;
                    self.energy = result.final_energy;
                    self.force_model_notice = force_model_notice;
                    self.is_relaxed = true;
                    self.pmf_curve = None;
                    self.traj_frame = trajectory.frames.len().saturating_sub(1);
                    self.traj_playing = false;
                    self.trajectory = Some(trajectory);
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "FIRE [{accel} · {model_label}] ({} steps, {:.0} ms) · ΔE = {:.1} eV · max |F| = {:.2} eV/Å",
                            result.steps_taken,
                            res.elapsed_ms,
                            delta,
                            result.final_energy.max_force_ev_a
                        ),
                    ));
                    self.gpu_dirty = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::ThermalMd {
                    result,
                    model_label,
                    used_gpu,
                    force_model_notice,
                }) => {
                    let accel = if used_gpu { "GPU" } else { "CPU" };
                    let mean_t = result.mean_temperature_k;
                    let max_jit_pm = result.max_atom_jitter_angstrom * 100.0;
                    let n_steps = result.steps_taken;
                    let part_ids: Vec<u16> =
                        self.assembly.atoms.iter().map(|a| a.part_id).collect();
                    let rot_summary: Vec<String> = self
                        .assembly
                        .mates
                        .iter()
                        .filter_map(|m| {
                            if let eutactic_core::KinematicMate::Revolute {
                                part_id,
                                axis_origin,
                                axis_dir,
                                ..
                            } = m
                            {
                                let deg = measure_part_rotation_deg(
                                    &result.trajectory.frames,
                                    &part_ids,
                                    *part_id,
                                    axis_origin.to_array(),
                                    axis_dir.to_array(),
                                );
                                (deg.abs() >= 1.0).then(|| format!("P{part_id} {deg:+.1}°"))
                            } else {
                                None
                            }
                        })
                        .collect();
                    self.force_model_notice = force_model_notice;
                    self.last_md_temp_k = Some(mean_t);
                    self.machine_playing = false;
                    self.machine_part_transforms.clear();
                    self.machine_transforms_dirty = true;
                    self.trajectory = Some(result.trajectory);
                    self.dynamic_bonds_enabled = false;
                    self.ref_dynamic_bonds.clear();
                    self.frame_dynamic_bonds.clear();
                    self.frame_bond_diff = None;
                    self.traj_frame = 0;
                    self.traj_playing = true;
                    self.pending_open_traj_tab = true;
                    self.apply_trajectory_frame(0);
                    self.last_build_ms = res.elapsed_ms;
                    let toast_msg = if rot_summary.is_empty() {
                        format!(
                            "300 K MD [{accel} · {model_label}] ({n_steps} steps, {:.0} ms) · mean {mean_t:.0} K · max jitter {max_jit_pm:.1} pm",
                            res.elapsed_ms
                        )
                    } else {
                        format!(
                            "Driven Full-Atom MD [{accel} · {model_label}] ({n_steps} steps, {:.0} ms) · {} · mean {mean_t:.0} K",
                            res.elapsed_ms,
                            rot_summary.join(" → ")
                        )
                    };
                    self.pending_toast = Some((false, toast_msg));
                    self.gpu_dirty = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::StiffnessMeasured {
                    report,
                    force_model_notice,
                }) => {
                    let part_name = report.part_name.clone();
                    let [kx, ky, kz] = report.translational_stiffness_npm;
                    let jit_pm = report.rms_jitter_3d_nm * 1_000.0;
                    self.force_model_notice = force_model_notice;
                    self.stiffness_report = Some(*report);
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "6×6 Stiffness [{part_name}] ({:.0} ms) · K_xyz = {kx:.1} / {ky:.1} / {kz:.1} N/m · 300 K jitter {jit_pm:.1} pm",
                            res.elapsed_ms
                        ),
                    ));
                    state_changed = true;
                }
                Ok(WorkerPayload::Pmf {
                    curve,
                    force_model_notice,
                }) => {
                    self.force_model_notice = force_model_notice;
                    if let Some(ref c) = curve {
                        let model_lbl = self.effective_force_model_label();
                        self.pending_toast = Some((
                            false,
                            format!(
                                "PMF [{model_lbl}] ready ({:.0} ms) · barrier {:.2} meV",
                                res.elapsed_ms,
                                c.barrier_ev * 1_000.0
                            ),
                        ));
                    }
                    self.pmf_curve = curve;
                    state_changed = true;
                }
                Ok(WorkerPayload::Dfm(report)) => {
                    self.pending_toast = Some((
                        report.blocked_count > 0,
                        format!(
                            "Atomic DFM ({:.0} ms) · {:.1}% reachable ({} blocked)",
                            res.elapsed_ms, report.manufacturability_pct, report.blocked_count
                        ),
                    ));
                    self.dfm = Some(report);
                    self.gpu_dirty = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::SweptDrc(report)) => {
                    let gap_str = report.worst_clearance_angstrom.map_or_else(
                        || "n/a".to_string(),
                        |g| self.length_unit.format_angstrom(g),
                    );
                    self.pending_toast = Some((
                        !report.is_clean(),
                        format!(
                            "Motion envelope ({:.0} ms · {} poses): {} · min clearance {gap_str}",
                            res.elapsed_ms,
                            report.sample_count,
                            if report.is_clean() {
                                "Clean".to_string()
                            } else {
                                format!("{} clash(es)", report.error_count)
                            }
                        ),
                    ));
                    self.swept_drc = Some(*report);
                    state_changed = true;
                }
                Ok(WorkerPayload::ReactiveSubboxCarved {
                    subbox,
                    calibration,
                    drc,
                }) => {
                    let n_atoms = subbox.assembly.atoms.len();
                    let n_caps = subbox.severed_bonds_capped;
                    let n_spr = subbox.spring_coupled_count;
                    self.assembly = subbox.assembly.clone();
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.pending_pose_eval_at = None;
                    self.drc = drc;
                    self.dfm = None;
                    self.per_atom_strain_ev = vec![0.0; n_atoms];
                    self.per_atom_force_mag = vec![0.0; n_atoms];
                    self.energy = EnergyBreakdown::default();
                    self.trajectory = None;
                    self.traj_frame = 0;
                    self.traj_playing = false;
                    self.ref_dynamic_bonds.clear();
                    self.frame_dynamic_bonds.clear();
                    self.frame_bond_diff = None;
                    self.active_subbox = Some(subbox);
                    self.subbox_calibration = Some(*calibration);
                    self.reactive_report = None;
                    self.view.selected_atom = None;
                    self.caliper_atoms.clear();
                    self.view.caliper_atoms = [None; 4];
                    // Preserve the user's selected part across visual CAD rebuilds whenever it still exists.
                    let sel_valid = self
                        .selected_part
                        .is_some_and(|pid| self.assembly.parts.iter().any(|p| p.id == pid));
                    if !sel_valid {
                        self.selected_part = self.assembly.parts.first().map(|p| p.id);
                    }
                    // Keep active_mate_idx within bounds and synced to the 3D mate axis gizmo.
                    if self.assembly.mates.is_empty() {
                        self.active_mate_idx = 0;
                    } else if self.active_mate_idx >= self.assembly.mates.len() {
                        self.active_mate_idx = self.assembly.mates.len() - 1;
                    }
                    self.view.active_mate_idx = self.active_mate_idx;
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "Carved reactive sub-box ({n_atoms} atoms · {n_spr} spring-coupled · {n_caps} H-caps)"
                        ),
                    ));
                    self.gpu_dirty = true;
                    self.pending_refit = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::ReactiveSubboxCompleted {
                    subbox,
                    drc,
                    report,
                }) => {
                    let n_frames = report.trajectory.frames.len();
                    let n_formed = report.bonds_formed_final.len();
                    let n_broken = report.bonds_broken_final.len();
                    let peak_f = report.peak_tip_force_nn;
                    let backend_lbl = report.backend_name.clone();
                    self.assembly = subbox.assembly.clone();
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.pending_pose_eval_at = None;
                    self.drc = drc;
                    self.dfm = None;
                    self.per_atom_strain_ev = vec![0.0; self.assembly.atoms.len()];
                    self.per_atom_force_mag = vec![0.0; self.assembly.atoms.len()];
                    self.active_subbox = Some(subbox);
                    self.subbox_calibration = Some(report.calibration.clone());
                    self.trajectory = Some(report.trajectory.clone());
                    self.reactive_report = Some(*report);
                    self.dynamic_bonds_enabled = true;
                    self.ref_dynamic_bonds.clear();
                    self.traj_frame = n_frames.saturating_sub(1);
                    self.traj_playing = false;
                    self.apply_trajectory_frame(self.traj_frame);
                    self.view.render_style = RenderStyle::BallAndStick;
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "{backend_lbl} done ({:.1} s · {n_frames} frames) · +{n_formed} formed / -{n_broken} broken · peak {peak_f:.1} nN",
                            res.elapsed_ms * 1e-3
                        ),
                    ));
                    self.gpu_dirty = true;
                    self.pending_refit = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::MechanosynthCompleted { report }) => {
                    if self.mechanosynth_preview_parent.is_none() {
                        self.mechanosynth_preview_parent = Some(self.assembly.clone());
                    }
                    let n_frames = report.reactive.trajectory.frames.len();
                    let verdict = report.outcome.verdict;
                    let peak_f = report.reactive.peak_tip_force_nn;
                    let op_name = report.op.display_name();
                    let subbox = report.plan.subbox.clone();
                    let cal = report.plan.calibration.clone();

                    self.assembly = subbox.assembly.clone();
                    self.geometry_rev = self.geometry_rev.wrapping_add(1);
                    self.pending_pose_eval_at = None;
                    self.drc = run_drc(&self.assembly, &DrcConfig::default());
                    self.dfm = None;
                    self.per_atom_strain_ev = vec![0.0; self.assembly.atoms.len()];
                    self.per_atom_force_mag = vec![0.0; self.assembly.atoms.len()];
                    self.active_subbox = Some(subbox);
                    self.subbox_calibration = Some(cal);
                    self.trajectory = Some(report.reactive.trajectory.clone());
                    self.dynamic_bonds_enabled = true;
                    self.ref_dynamic_bonds.clear();
                    self.traj_frame = 0;
                    self.traj_playing = n_frames > 1;
                    self.apply_trajectory_frame(0);
                    self.view.render_style = RenderStyle::BallAndStick;
                    self.mechanosynth_report = Some(*report);
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        !verdict.is_success(),
                        format!(
                            "{op_name}: {} ({:.1} s · peak {peak_f:.1} nN)",
                            verdict.display_name(),
                            res.elapsed_ms * 1e-3
                        ),
                    ));
                    self.gpu_dirty = true;
                    self.pending_refit = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::FactoryBuildCompleted {
                    plan,
                    report,
                    cache,
                    workstation,
                    tooltip_part_id,
                    tooltip_apex_z,
                }) => {
                    let chuck_top_z = workstation
                        .atoms
                        .iter()
                        .filter(|a| a.part_id == 15)
                        .map(|a| a.pos[2])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let seed_min_z = plan
                        .seed_assembly
                        .atoms
                        .iter()
                        .map(|a| a.pos[2])
                        .fold(f64::INFINITY, f64::min);
                    let z_offset = if chuck_top_z.is_finite() && seed_min_z.is_finite() {
                        (chuck_top_z - seed_min_z) + 3.2
                    } else {
                        8.5
                    };
                    let part_name = plan.part_name.clone();
                    let live_n = report.live_reactive_steps;
                    let cached_n = report.cached_motif_steps;
                    let hit_pct = report.cache_hit_rate * 100.0;
                    let defects = report.defect_count;
                    let drc_err = report.final_drc_errors;
                    let final_atoms = report.final_atoms;

                    self.factory_workpiece = Some(plan.seed_assembly.clone());
                    self.factory_workpiece_z_offset = z_offset;
                    self.factory_tooltip_part_id = tooltip_part_id;
                    self.factory_tooltip_apex_z = tooltip_apex_z;
                    self.factory_plan = Some(*plan);
                    self.factory_report = Some(*report);
                    self.factory_cache = *cache;
                    self.factory_workstation_base = Some(*workstation);
                    self.factory_step_idx = 0;
                    self.factory_anim_phase = 0.0;
                    self.factory_step_committed = false;
                    self.factory_prev_pose = StewartPose::default();
                    self.factory_prev_carousel_rad = 0.0;
                    self.factory_highlight_sids.clear();
                    self.factory_wp_patch_dirty = false;
                    self.factory_playing = false;
                    self.machine_playing = false;
                    self.clear_machine_sim();
                    self.machine_fluid_sites.clear();
                    self.traj_playing = false;
                    self.trajectory = None;
                    self.last_build_ms = res.elapsed_ms;
                    self.build_error = None;
                    self.mount_factory_scene(true);
                    self.pending_toast = Some((
                        defects > 0 || drc_err > 0,
                        format!(
                            "Factory verified '{part_name}' ({final_atoms} atoms · {live_n} Live / {cached_n} Cached [{hit_pct:.1}%] · {defects} defects · {drc_err} DRC)"
                        ),
                    ));
                    state_changed = true;
                }
                Ok(WorkerPayload::StericCalibrated {
                    filename,
                    json,
                    model_label,
                    stiffness_npm,
                    r_squared,
                }) => {
                    let toast_slot = Rc::clone(&self.async_pending_toast);
                    crate::platform_io::save_json_file(&filename, json, move |res| match res {
                        Ok(Some(dest)) => {
                            *toast_slot.borrow_mut() = Some((
                                false,
                                format!(
                                    "Exported steric PDK [{model_label}] ({stiffness_npm:.1} N/m, R² = {r_squared:.3}) to {dest}"
                                ),
                            ));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            *toast_slot.borrow_mut() = Some((true, err));
                        }
                    });
                    state_changed = true;
                }
                Ok(WorkerPayload::JointPmfMeasured {
                    joint_idx,
                    barrier_mev,
                    model_label,
                    force_model_notice,
                }) => {
                    self.force_model_notice = force_model_notice;
                    self.reclaim_machine_sim();
                    let joint_name = if let Some(ref mut sim) = self.machine_sim {
                        sim.set_joint_pmf_amplitude(joint_idx, barrier_mev);
                        self.machine_telemetry = Some(sim.telemetry());
                        let jn = sim
                            .spec
                            .joints
                            .get(joint_idx)
                            .map(|j| j.name().to_string())
                            .unwrap_or_else(|| format!("Joint {}", joint_idx + 1));
                        self.refresh_machine_ui_snapshot();
                        jn
                    } else {
                        format!("Joint {}", joint_idx + 1)
                    };
                    self.pending_toast = Some((
                        false,
                        format!(
                            "Measured PMF barrier for '{joint_name}': {barrier_mev:.2} meV [{model_label}]"
                        ),
                    ));
                    state_changed = true;
                }
                Ok(WorkerPayload::ComplianceCalibrated {
                    spec,
                    summaries,
                    geometry_rev,
                    force_model_key,
                }) => {
                    let msg = if let Some(first) = summaries.first() {
                        format!(
                            "Calibrated {} flexure(s): '{}' k₂ = {:.1} N/m [{}]",
                            summaries.len(),
                            first.joint_name,
                            first.stiffness_si,
                            first.calibration_source.badge_label()
                        )
                    } else {
                        "No CompliantFlexure joints found to calibrate.".to_string()
                    };
                    self.machine_compliance_cache =
                        Some((geometry_rev, force_model_key, summaries));
                    if geometry_rev == self.geometry_rev {
                        let custom_delta = (self.force_model == ForceModelKind::CustomDelta)
                            .then_some(self.custom_delta.as_deref())
                            .flatten();
                        if let Ok(sim) = eutactic_phys::MultibodySimulation::new_with_options(
                            &self.assembly,
                            *spec,
                            eutactic_phys::AtomicContactPotentialKind::AutoDelta,
                            custom_delta,
                            self.polar_charge_mode,
                            None,
                        ) {
                            self.clear_machine_sim();
                            self.machine_mesh_audits = sim.audit_gear_meshes(&self.assembly);
                            self.machine_part_transforms = sim.compute_part_transforms_f32();
                            self.machine_telemetry = Some(sim.telemetry());
                            self.machine_ui_snapshot =
                                Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                            self.machine_sim = Some(sim);
                            self.machine_transforms_dirty = true;
                        }
                    }
                    self.pending_toast = Some((false, msg));
                    state_changed = true;
                }
                Ok(WorkerPayload::ModalModesBuilt {
                    bases,
                    geometry_rev,
                    force_model_key,
                }) => {
                    let n_parts = bases.len();
                    let min_ghz = bases
                        .iter()
                        .flat_map(|b| b.modes.iter().map(|m| m.freq_ghz))
                        .fold(f64::INFINITY, f64::min);
                    self.machine_modal_cache = Some((geometry_rev, force_model_key, bases));
                    if geometry_rev == self.geometry_rev && self.machine_modal_elastic {
                        self.init_machine_sim();
                    }
                    self.pending_toast = Some((
                        false,
                        if n_parts > 0 && min_ghz.is_finite() {
                            format!(
                                "Modal elasticity active on {n_parts} part(s) (lowest bending mode {min_ghz:.0} GHz)."
                            )
                        } else {
                            "No deformable non-frozen parts available for modal elasticity."
                                .to_string()
                        },
                    ));
                    state_changed = true;
                }
                Ok(WorkerPayload::PoseEvaluated {
                    drc,
                    strain_ev,
                    force_mag,
                    energy,
                    force_model_notice,
                }) => {
                    if let Some(drc) = drc {
                        self.drc = drc;
                    }
                    if !strain_ev.is_empty() {
                        self.per_atom_strain_ev = strain_ev;
                    }
                    if !force_mag.is_empty() {
                        self.per_atom_force_mag = force_mag;
                    }
                    self.energy = energy;
                    self.force_model_notice = force_model_notice;
                    let lens_needs_colors = matches!(
                        self.view.lens,
                        ViewportLens::ClearanceMap
                            | ViewportLens::AtomicDrc
                            | ViewportLens::StrainEnergy
                            | ViewportLens::ResidualForce
                    ) || self.view.overlay_bearing_clearance;
                    if lens_needs_colors {
                        self.gpu_dirty = true;
                    }
                    state_changed = true;
                }
                Ok(WorkerPayload::EngineeringPackageExported {
                    out_dir,
                    files_written,
                    passed_all_gates,
                }) => {
                    let gate = if passed_all_gates {
                        "PASS"
                    } else {
                        "REVIEW NEEDED"
                    };
                    self.playbook_verified = true;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "Exported Engineering Review Package ({files_written} files · {gate}) to {}",
                            out_dir.display()
                        ),
                    ));
                    state_changed = true;
                }
                Ok(WorkerPayload::DesignSweepCompleted(report)) => {
                    let clean_cnt = report.points.iter().filter(|p| p.drc_errors == 0).count();
                    let best_txt = report
                        .best_idx
                        .and_then(|i| report.points.get(i))
                        .map_or_else(String::new, |p| {
                            format!(" · optimal {} = {:.2}", report.param_label, p.value)
                        });
                    self.pending_toast = Some((
                        false,
                        format!(
                            "Design Sweep finished ({clean_cnt}/{} DRC-clean{best_txt})",
                            report.points.len()
                        ),
                    ));
                    self.design_sweep = Some(report);
                    self.playbook_optimized = true;
                    state_changed = true;
                }
                Err(err) => {
                    if !matches!(err, eutactic_core::MaterializeError::Cancelled) {
                        let msg = err.to_string();
                        self.build_error = Some(msg.clone());
                        self.pending_toast = Some((true, msg));
                        state_changed = true;
                    }
                }
            }
        }

        let now = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        if self.recipe_live_watch
            && let Some(ref path) = self.active_recipe_path.clone()
            && (now - self.last_watch_poll).as_millis() >= 250
        {
            self.last_watch_poll = now;
            if let Ok(text) = std::fs::read_to_string(path) {
                let fp = recipe_fingerprint(&text);
                if self.last_recipe_fingerprint != Some(fp) {
                    self.last_recipe_fingerprint = Some(fp);
                    match AssemblyRecipe::parse_str(&text, Some(RecipeFormat::from_path(path))) {
                        Ok(recipe) => {
                            let name = recipe.name.clone();
                            self.active_recipe = Some(recipe);
                            self.recipe_error = None;
                            self.request_rebuild(false);
                            self.pending_toast =
                                Some((false, format!("Reloaded recipe '{name}'.")));
                            state_changed = true;
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            self.recipe_error = Some(msg.clone());
                            self.pending_toast = Some((true, msg));
                            state_changed = true;
                        }
                    }
                }
            }
        }
        if self.machine_playing {
            if !self.has_machine_sim() {
                self.init_machine_sim();
            }
            let max_steps = self.machine_substeps_per_frame.clamp(1, 200);
            // On native desktop, check out `MultibodySimulation` onto the dedicated background
            // worker thread so `on_pre_render` only performs a `< 2 µs` latest-snapshot swap.
            if let Some(sim) = self.machine_sim.take() {
                self.machine_ui_snapshot =
                    Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                match self.sim_worker.start(sim, max_steps) {
                    Ok(()) => {}
                    Err(sim_back) => {
                        self.machine_sim = Some(*sim_back);
                    }
                }
            }
            if self.sim_worker.is_active() {
                self.sim_worker.set_substeps_per_frame(max_steps);
                if let Some(snap) = self.sim_worker.take_latest() {
                    self.machine_part_transforms = snap.part_transforms;
                    self.machine_fluid_sites = snap.fluid_sites;
                    self.machine_telemetry = Some(snap.telemetry);
                    self.machine_step_ms_ema = snap.perf.step_ms_ema;
                    self.machine_steps_per_sec = snap.perf.steps_per_sec;
                    self.machine_transforms_dirty = true;
                    if let Some(err) = snap.error {
                        self.machine_playing = false;
                        self.reclaim_machine_sim();
                        self.pending_toast = Some((true, err));
                        state_changed = true;
                    }
                }
            } else if let Some(ref mut sim) = self.machine_sim {
                // `wasm32` / synchronous fallback: budget-adaptive chunks within a 6.0 ms budget.
                let frame_start = Instant::now();
                let budget_ms = 6.0_f64;
                let mut done = 0usize;
                let mut step_err = None;
                while done < max_steps {
                    let elapsed_ms = frame_start.elapsed().as_secs_f64() * 1_000.0;
                    let remaining_ms = budget_ms - elapsed_ms;
                    if done > 0 && remaining_ms <= 0.0 {
                        break;
                    }
                    let take = if self.machine_step_ms_ema <= 0.0 {
                        1
                    } else {
                        let fit =
                            (remaining_ms / self.machine_step_ms_ema).floor().max(1.0) as usize;
                        fit.min(3).min(max_steps - done)
                    };
                    let chunk_start = Instant::now();
                    if let Err(err) = sim.step_n(take) {
                        step_err = Some(err);
                        break;
                    }
                    let per_step_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0 / (take as f64);
                    self.machine_step_ms_ema = if self.machine_step_ms_ema <= 0.0 {
                        per_step_ms
                    } else {
                        self.machine_step_ms_ema * 0.75 + per_step_ms * 0.25
                    };
                    done += take;
                    if frame_start.elapsed().as_secs_f64() * 1_000.0 >= budget_ms {
                        break;
                    }
                }
                if done > 0 && self.machine_step_ms_ema > 0.0 {
                    let inst_sps = (done as f64) * 60.0;
                    self.machine_steps_per_sec = if self.machine_steps_per_sec <= 0.0 {
                        inst_sps
                    } else {
                        self.machine_steps_per_sec * 0.75 + inst_sps * 0.25
                    };
                }
                if let Some(err) = step_err {
                    self.machine_playing = false;
                    self.pending_toast = Some((true, err.to_string()));
                    state_changed = true;
                } else {
                    self.machine_part_transforms = sim.compute_part_transforms_f32();
                    self.machine_fluid_sites = sim.fluid_site_spheres();
                    self.machine_telemetry = Some(sim.telemetry());
                    self.machine_transforms_dirty = true;
                }
            }
        } else if self.sim_worker.is_active() {
            self.reclaim_machine_sim();
        }
        if self.traj_playing
            && let Some(ref traj) = self.trajectory
            && traj.frames.len() > 1
            && (now - self.last_traj_tick).as_millis() >= 110
        {
            self.last_traj_tick = now;
            let next_frame = (self.traj_frame + 1) % traj.frames.len();
            self.apply_trajectory_frame(next_frame);
            state_changed = true;
        }
        if self.preferences.mate_gizmo_mode == MateGizmoMode::WhileScrubbing
            && let Some(until) = self.mate_gizmo_until
            && now >= until
        {
            self.mate_gizmo_until = None;
            if self.view.show_mate_gizmo {
                self.view.show_mate_gizmo = false;
                self.gpu_dirty = true;
            }
        }
        if let Some(due) = self.pending_pose_eval_at
            && now >= due
            && !self.worker.is_busy()
        {
            self.pending_pose_eval_at = None;
            let delta = self.selected_delta();
            self.worker.submit_pose_eval(self.assembly.clone(), delta);
        }
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 1e-4 && dt < 0.20 {
            let inst_fps = 1.0 / dt;
            self.fps = self.fps * 0.88 + inst_fps * 0.12;
        }
        if self.factory_playing {
            let dt_s = f64::from(dt.clamp(0.001, 0.05));
            self.tick_factory_animation(dt_s);
        }

        let drive_overlays = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_joint_drive_overlays()
        } else {
            Vec::new()
        };
        let place_cone_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_place_approach_overlay()
        } else {
            None
        };
        let transform_gizmo_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_transform_gizmo_overlay()
        } else {
            None
        };
        let closest_pair_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_closest_pair_overlay()
        } else {
            None
        };
        let ghost_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_freehand_ghost_overlay()
        } else {
            None
        };
        let shape_overlay = if self.gpu_dirty && !self.factory_scene_mounted {
            self.active_shape_fill_overlay()
        } else {
            None
        };
        if self.gpu_dirty
            && !self.factory_scene_mounted
            && self.view.lens == ViewportLens::SurfaceCharge
        {
            self.ensure_partial_charges();
        }
        let cmd = if let Some(r) = self.renderer.as_mut() {
            if self.gpu_dirty {
                if self.factory_scene_mounted
                    && let (Some(ws), Some(wp)) = (
                        self.factory_workstation_base.as_ref(),
                        self.factory_workpiece.as_ref(),
                    )
                {
                    let wp_part_id = u16::try_from(ws.parts.len()).unwrap_or(17);
                    r.upload_factory_base(
                        ws,
                        wp,
                        wp_part_id,
                        self.factory_workpiece_z_offset,
                        &self.factory_highlight_sids,
                        self.view,
                        self.pending_refit,
                    );
                    self.factory_wp_patch_dirty = false;
                } else {
                    let dyn_bonds_slice =
                        if self.dynamic_bonds_enabled && !self.frame_dynamic_bonds.is_empty() {
                            Some(self.frame_dynamic_bonds.as_slice())
                        } else {
                            None
                        };
                    let formed_slice = self.frame_bond_diff.as_ref().map(|d| d.formed.as_slice());
                    let broken_slice = self.frame_bond_diff.as_ref().map(|d| d.broken.as_slice());
                    let roles_slice = self.active_subbox.as_ref().and_then(|sb| {
                        (sb.roles.len() == self.assembly.atoms.len()).then_some(sb.roles.as_slice())
                    });
                    let drift_slice = self
                        .roundtrip_report
                        .as_ref()
                        .map_or(&[][..], |rep| rep.per_atom_disp_a.as_slice());
                    let charge_slice =
                        if self.cached_partial_charges.len() == self.assembly.atoms.len() {
                            self.cached_partial_charges.as_slice()
                        } else {
                            &[]
                        };
                    r.upload_assembly(
                        &self.assembly,
                        SceneDiagnostics {
                            drc: &self.drc,
                            dfm: self.dfm.as_ref(),
                            subbox_roles: roles_slice,
                            dynamic_bonds: dyn_bonds_slice,
                            formed_bonds: formed_slice,
                            broken_bonds: broken_slice,
                            joint_drives: &drive_overlays,
                            approach_cone: place_cone_overlay,
                            transform_gizmo: transform_gizmo_overlay,
                            chemistry_zone: self.chem_zone_preview,
                            closest_pair: closest_pair_overlay,
                            freehand_ghost: ghost_overlay.as_ref(),
                            shape_fill: shape_overlay.as_ref(),
                            per_atom_strain: &self.per_atom_strain_ev,
                            per_atom_force: &self.per_atom_force_mag,
                            per_atom_drift_a: drift_slice,
                            per_atom_charge_e: charge_slice,
                            geometry_rev: self.geometry_rev,
                            reuse_cached_ao: self.trajectory.is_some() || self.factory_playing,
                        },
                        self.view,
                        self.pending_refit,
                    );
                    if self.pending_refit {
                        if let Some(cam_hint) = self
                            .active_recipe
                            .as_ref()
                            .and_then(|rec| rec.camera.as_ref())
                        {
                            apply_recipe_camera_hint(&mut r.camera, cam_hint);
                        } else if self.active_recipe.is_none()
                            && matches!(self.params, PresetParams::OrthogonalGears(_))
                        {
                            r.camera.yaw = (-68.0_f32).to_radians();
                            r.camera.pitch = (13.0_f32).to_radians();
                            r.camera.distance *= 1.18;
                        }
                    }
                }
                if self.pending_refit {
                    state_changed = true;
                    self.zoom_gesture_anchor = None;
                }
                self.gpu_dirty = false;
                self.pending_refit = false;
                if !self.machine_part_transforms.is_empty() {
                    self.machine_transforms_dirty = true;
                }
            } else if self.factory_wp_patch_dirty
                && self.factory_scene_mounted
                && let (Some(ws), Some(wp)) = (
                    self.factory_workstation_base.as_ref(),
                    self.factory_workpiece.as_ref(),
                )
            {
                let wp_part_id = u16::try_from(ws.parts.len()).unwrap_or(17);
                if !r.patch_factory_workpiece(
                    wp,
                    wp_part_id,
                    self.factory_workpiece_z_offset,
                    &self.factory_highlight_sids,
                    self.view,
                ) {
                    r.upload_factory_base(
                        ws,
                        wp,
                        wp_part_id,
                        self.factory_workpiece_z_offset,
                        &self.factory_highlight_sids,
                        self.view,
                        false,
                    );
                }
                self.factory_wp_patch_dirty = false;
            }
            if self.machine_transforms_dirty && !self.machine_part_transforms.is_empty() {
                r.update_part_transforms(&self.machine_part_transforms);
                r.patch_fluid_sites(&self.machine_fluid_sites, self.view);
                self.machine_transforms_dirty = false;
            }
            let animating = self.machine_playing || self.traj_playing || self.factory_playing;
            r.render_if_dirty_with_activity(self.view, animating)
        } else {
            None
        };

        if cmd.is_some() || self.has_live_hud_activity() {
            self.last_active_frame = now;
        }

        (cmd, state_changed)
    }

    /// Resolves the authoritative [`eutactic_phys::MachineSpec`] for the active assembly:
    /// active recipe `[machine]` -> authored assembly mates (for imported / standalone assemblies)
    /// -> calibrated built-in preset spec.
    #[must_use]
    pub fn resolved_machine_spec(&self) -> (eutactic_phys::MachineSpec, Option<String>) {
        if let Some(ref recipe) = self.active_recipe {
            match eutactic_cad::compile_recipe_machine_for_assembly(recipe, &self.assembly) {
                Ok(Some(s)) => (s, None),
                Ok(None) => (
                    eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                    None,
                ),
                Err(err) => (
                    eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                    Some(err.to_string()),
                ),
            }
        } else if self.is_imported_or_standalone() {
            (
                eutactic_phys::MachineSpec::from_assembly_mates(&self.assembly),
                None,
            )
        } else {
            (
                eutactic_cad::default_machine_spec_for_preset(&self.params, &self.assembly),
                None,
            )
        }
    }

    /// Returns `true` if an up-to-date multibody simulator is active locally or on `sim_worker`
    /// matching the current `geometry_rev`.
    #[must_use]
    pub fn has_machine_sim(&self) -> bool {
        (self.machine_sim.is_some() || self.sim_worker.is_active())
            && self.machine_sim_geometry_rev == self.geometry_rev
    }

    /// Returns a read-only `(MachineSpec, drive_scale)` view without reclaiming from `sim_worker`.
    #[must_use]
    pub fn machine_spec_and_drive_scale(&self) -> Option<(&eutactic_phys::MachineSpec, f64)> {
        if let Some(ref sim) = self.machine_sim {
            Some((&sim.spec, sim.drive_scale))
        } else {
            self.machine_ui_snapshot
                .as_ref()
                .map(|snap| (&snap.spec, snap.drive_scale))
        }
    }

    /// Refreshes the cached UI metadata snapshot from `self.machine_sim` when locally owned.
    pub fn refresh_machine_ui_snapshot(&mut self) {
        if let Some(ref sim) = self.machine_sim {
            self.machine_ui_snapshot = Some(crate::sim_worker::MachineUiSnapshot::from_sim(sim));
        }
    }

    /// Reclaims exclusive ownership of `MultibodySimulation` from the background worker thread
    /// if currently checked out, updating local transforms & telemetry cleanly.
    pub fn reclaim_machine_sim(&mut self) {
        if let Some(sim) = self.sim_worker.reclaim() {
            self.machine_part_transforms = sim.compute_part_transforms_f32();
            self.machine_fluid_sites = sim.fluid_site_spheres();
            self.machine_telemetry = Some(sim.telemetry());
            self.machine_ui_snapshot = Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
            self.machine_sim = Some(sim);
            self.machine_transforms_dirty = true;
        }
    }

    /// Reclaims `machine_sim` from the background worker if needed and returns a mutable borrow.
    pub fn ensure_machine_sim_mut(&mut self) -> Option<&mut eutactic_phys::MultibodySimulation> {
        self.reclaim_machine_sim();
        self.machine_sim.as_mut()
    }

    /// Stops any active worker checkout and drops the active multibody simulator cleanly.
    pub fn clear_machine_sim(&mut self) {
        let _ = self.sim_worker.reclaim();
        let _ = self.machine_sim.take();
        self.machine_ui_snapshot = None;
        self.machine_sim_geometry_rev = 0;
        self.machine_step_ms_ema = 0.0;
        self.machine_steps_per_sec = 0.0;
    }

    /// Initializes (or re-initializes) the M11 coupled BAOAB multibody simulator for the active
    /// assembly, using `[machine]` from the active recipe if present, authored mates on imported
    /// structures, or the calibrated preset spec.
    pub fn init_machine_sim(&mut self) {
        let _ = self.sim_worker.reclaim();
        self.machine_sim_geometry_rev = self.geometry_rev;
        let (mut spec, compile_err) = self.resolved_machine_spec();
        if let Some(err) = compile_err {
            self.pending_toast = Some((true, err));
        }
        if self.machine_free_6dof {
            spec = spec.promote_to_free_6dof();
        }
        let fm_key = self.compliance_cache_key();
        if let Some((rev, ref key, ref summaries)) = self.machine_compliance_cache
            && rev == self.geometry_rev
            && *key == fm_key
        {
            for s in summaries {
                if let Some(eutactic_phys::MachineJointSpec::CompliantFlexure {
                    stiffness_si,
                    cubic_stiffness_si,
                    drag_coeff_si,
                    calibration_source,
                    ..
                }) = spec.joints.get_mut(s.joint_index)
                {
                    *stiffness_si = s.stiffness_si;
                    *cubic_stiffness_si = s.cubic_stiffness_si;
                    if *drag_coeff_si <= 0.0 {
                        *drag_coeff_si = s.drag_coeff_si;
                    }
                    *calibration_source = s.calibration_source.clone();
                }
            }
        }
        if self.machine_modal_elastic {
            if let Some((rev, ref key, ref cached_bases)) = self.machine_modal_cache
                && rev == self.geometry_rev
                && *key == fm_key
            {
                spec.modal_parts = cached_bases.clone();
            }
        } else {
            spec.modal_parts.clear();
        }
        let custom_delta = (self.force_model == ForceModelKind::CustomDelta)
            .then_some(self.custom_delta.as_deref())
            .flatten();
        match eutactic_phys::MultibodySimulation::new_with_options(
            &self.assembly,
            spec,
            eutactic_phys::AtomicContactPotentialKind::AutoDelta,
            custom_delta,
            self.polar_charge_mode,
            None,
        ) {
            Ok(mut sim) => {
                let any_non_zero_mate = self
                    .assembly
                    .mates
                    .iter()
                    .filter_map(eutactic_core::KinematicMate::scalar_range)
                    .any(|(v, _, _, _)| v.abs() > 1e-6);
                if any_non_zero_mate {
                    sim.sync_from_assembly_mates(&self.assembly);
                }
                self.machine_mesh_audits = sim.audit_gear_meshes(&self.assembly);
                self.machine_part_transforms = sim.compute_part_transforms_f32();
                self.machine_fluid_sites = sim.fluid_site_spheres();
                self.machine_telemetry = Some(sim.telemetry());
                self.machine_ui_snapshot =
                    Some(crate::sim_worker::MachineUiSnapshot::from_sim(&sim));
                self.machine_sim = Some(sim);
                self.machine_step_ms_ema = 0.0;
                self.machine_steps_per_sec = 0.0;
                self.machine_transforms_dirty = true;
                if self.view.overlay_joint_drives {
                    self.gpu_dirty = true;
                }
            }
            Err(err) => {
                self.machine_playing = false;
                self.machine_mesh_audits.clear();
                self.pending_toast = Some((true, err.to_string()));
            }
        }
    }

    /// Re-derives every `GearMesh` backlash deadband in `machine_sim` directly from the real
    /// atomic coordinates of `self.assembly` (eliminating any phantom-gap warnings).
    pub fn calibrate_machine_gear_meshes(&mut self) {
        self.reclaim_machine_sim();
        if let Some(ref mut sim) = self.machine_sim {
            self.machine_mesh_audits = sim.calibrate_gear_meshes(&self.assembly);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
            self.pending_toast = Some((
                false,
                "Calibrated gear-mesh contact deadbands directly from atomic positions."
                    .to_string(),
            ));
        }
    }

    /// Advances the active M11 multibody machine simulation by `n_steps` and pushes GPU transforms.
    pub fn step_machine_sim(&mut self, n_steps: usize) {
        self.reclaim_machine_sim();
        if !self.has_machine_sim() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            let t0 = Instant::now();
            match sim.step_n(n_steps) {
                Ok(()) => {
                    if n_steps > 0 {
                        let elapsed_s = t0.elapsed().as_secs_f64();
                        let per_step_ms = (elapsed_s * 1_000.0) / (n_steps as f64);
                        self.machine_step_ms_ema = if self.machine_step_ms_ema <= 0.0 {
                            per_step_ms
                        } else {
                            self.machine_step_ms_ema * 0.75 + per_step_ms * 0.25
                        };
                        if elapsed_s > 1.0e-9 {
                            self.machine_steps_per_sec = (n_steps as f64) / elapsed_s;
                        }
                    }
                    self.machine_part_transforms = sim.compute_part_transforms_f32();
                    self.machine_fluid_sites = sim.fluid_site_spheres();
                    self.machine_telemetry = Some(sim.telemetry());
                    self.machine_transforms_dirty = true;
                }
                Err(err) => {
                    self.machine_playing = false;
                    self.pending_toast = Some((true, err.to_string()));
                }
            }
        }
    }

    /// Resets the active M11 multibody machine simulation back to `t = 0` rest transforms.
    pub fn reset_machine_sim(&mut self) {
        self.machine_playing = false;
        self.reclaim_machine_sim();
        if let Some(ref mut sim) = self.machine_sim {
            sim.reset();
            self.machine_part_transforms = sim.compute_part_transforms_f32();
            self.machine_fluid_sites = sim.fluid_site_spheres();
            self.machine_telemetry = Some(sim.telemetry());
            self.machine_step_ms_ema = 0.0;
            self.machine_steps_per_sec = 0.0;
            self.refresh_machine_ui_snapshot();
            self.machine_transforms_dirty = true;
        } else {
            self.init_machine_sim();
        }
    }

    /// Updates bath temperature (`K`) on the active M11 multibody simulator (`0 K` = pure NVE).
    pub fn set_machine_temperature(&mut self, temp_k: f64) {
        if self.sim_worker.is_active() {
            self.sim_worker.set_temperature(temp_k);
            if let Some(ref mut snap) = self.machine_ui_snapshot {
                snap.spec.temperature_k = temp_k.max(0.0);
            }
            if let Some(ref mut tel) = self.machine_telemetry {
                tel.temperature_k = temp_k.max(0.0);
            }
            return;
        }
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            sim.set_temperature_k(temp_k);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
        }
    }

    /// Toggles the live multibody simulator between real-time pairwise `AtomicContact` and
    /// `IdealizedKinematic` analytical couplings.
    pub fn toggle_machine_physics_mode(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            let next = sim.physics_mode().toggle();
            if next == eutactic_phys::MachinePhysicsMode::IdealizedKinematic
                && self.machine_free_6dof
            {
                self.machine_free_6dof = false;
                self.init_machine_sim();
                if let Some(ref mut sim2) = self.machine_sim {
                    sim2.set_physics_mode(next);
                    self.machine_telemetry = Some(sim2.telemetry());
                    self.refresh_machine_ui_snapshot();
                }
                return;
            }
            sim.set_physics_mode(next);
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
        }
    }

    /// Stable cache key combining active force model selection & custom Δ-NN label.
    fn compliance_cache_key(&self) -> String {
        match self.force_model {
            ForceModelKind::CustomDelta => self
                .custom_delta_label
                .clone()
                .unwrap_or_else(|| "custom_delta".to_string()),
            other => other.cache_key().to_string(),
        }
    }

    /// Toggles unconstrained 6-DOF `FreeRigidBody` quaternion BAOAB mode (bearing-only atomic
    /// restraint with zero invisible 1-DOF axis rails).
    pub fn toggle_machine_free_6dof(&mut self) {
        self.machine_free_6dof = !self.machine_free_6dof;
        self.machine_playing = false;
        self.init_machine_sim();
        self.pending_toast = Some((
            false,
            if self.machine_free_6dof {
                "Unconstrained 6-DOF active — parts are held solely by atomic bearing & end-cap contacts."
                    .to_string()
            } else {
                "Switched back to 1-DOF axis-guided Atomic Contact.".to_string()
            },
        ));
    }

    /// Toggles Craig–Bampton covalent modal elasticity on movable parts, reusing cached modes
    /// keyed by `(geometry_rev, force_model_id)` or computing them off-thread in the worker.
    pub fn toggle_machine_modal_elastic(&mut self) {
        self.machine_modal_elastic = !self.machine_modal_elastic;
        self.machine_playing = false;
        if !self.machine_modal_elastic {
            self.init_machine_sim();
            self.pending_toast = Some((
                false,
                "Modal elasticity disabled (rigid-body sub-parts).".to_string(),
            ));
            return;
        }
        let fm_key = self.compliance_cache_key();
        let cache_hit = self
            .machine_modal_cache
            .as_ref()
            .is_some_and(|(rev, key, _)| *rev == self.geometry_rev && *key == fm_key);
        if cache_hit {
            self.init_machine_sim();
            self.pending_toast = Some((
                false,
                "Modal elasticity active (loaded from geometry cache).".to_string(),
            ));
        } else {
            self.reclaim_machine_sim();
            if self.machine_sim.is_none() {
                self.init_machine_sim();
            }
            if let Some(ref sim) = self.machine_sim {
                let (delta, _) = self.active_delta_for_assembly(&self.assembly);
                self.worker.submit_build_modal_modes(
                    self.assembly.clone(),
                    sim.spec.clone(),
                    delta,
                    self.geometry_rev,
                    fm_key,
                );
            }
        }
    }

    /// Dispatches background atomistic compliance calibration for every `CompliantFlexure` joint.
    pub fn request_calibrate_machine_compliance(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref sim) = self.machine_sim {
            let fm_key = self.compliance_cache_key();
            let (delta, _) = self.active_delta_for_assembly(&self.assembly);
            self.worker.submit_calibrate_machine_compliance(
                self.assembly.clone(),
                sim.spec.clone(),
                delta,
                self.geometry_rev,
                fm_key,
            );
        }
    }

    /// Updates the global external drive torque / speed multiplier on the M11 simulator.
    pub fn set_machine_drive_scale(&mut self, scale: f64) {
        if self.sim_worker.is_active() {
            self.sim_worker.set_drive_scale(scale);
            if let Some(ref mut snap) = self.machine_ui_snapshot {
                snap.drive_scale = scale;
            }
            if self.view.overlay_joint_drives {
                self.gpu_dirty = true;
            }
            return;
        }
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref mut sim) = self.machine_sim {
            sim.drive_scale = scale;
            self.machine_telemetry = Some(sim.telemetry());
            self.refresh_machine_ui_snapshot();
            if self.view.overlay_joint_drives {
                self.gpu_dirty = true;
            }
        }
    }

    /// Submits a background dynamic swept-envelope DRC audit from `Design` (active trajectory if
    /// loaded, otherwise sweeping the active movable mate across its full travel range).
    pub fn request_swept_drc_design(&mut self) {
        if let Some(ref traj) = self.trajectory
            && traj.frames.len() >= 2
        {
            self.worker
                .submit_swept_drc_trajectory(self.assembly.clone(), traj.clone(), 16);
            return;
        }
        if let Some(mate_idx) = self.clamped_mate_index() {
            self.worker
                .submit_swept_drc_mate(self.assembly.clone(), mate_idx, 17);
        }
    }

    /// Submits a background dynamic swept-envelope DRC audit across a 1,000-step multibody rollout
    /// of the active machine in `Simulate`.
    pub fn request_swept_drc_machine(&mut self) {
        self.reclaim_machine_sim();
        if self.machine_sim.is_none() {
            self.init_machine_sim();
        }
        if let Some(ref sim) = self.machine_sim {
            self.worker
                .submit_swept_drc_machine(self.assembly.clone(), sim.clone(), 1_000, 12);
        }
    }

    /// Jumps the 3D viewport directly to a dynamic swept-envelope DRC finding's worst pose,
    /// highlights the clashing atom pair with the 2-atom 3D caliper, and frames the clash midpoint.
    pub fn jump_to_swept_finding(&mut self, finding: &SweptDrcFinding) {
        self.machine_playing = false;
        self.traj_playing = false;
        if let Some((mate_idx, val)) = finding.mate_value {
            self.jump_mate_scalar(mate_idx, val);
        } else if let Some(ref tfs) = finding.part_transforms {
            self.machine_part_transforms = tfs
                .iter()
                .copied()
                .map(eutactic_phys::rigid_to_mat4_f32)
                .collect();
            self.machine_transforms_dirty = true;
        } else if self.trajectory.is_some() {
            self.apply_trajectory_frame(finding.frame_index);
        }
        self.caliper_atoms.clear();
        self.caliper_atoms.push(finding.primary_atom);
        self.caliper_atoms.push(finding.secondary_atom);
        self.sync_caliper_to_view();
        if let Some(r) = self.renderer.as_mut() {
            r.camera.focus_point(finding.focus_pos, 18.0);
        }
    }

    /// Jumps the 3D viewport to the worst-clearance pose and closest atom pair of a
    /// [`PartPairClearance`] row from the latest swept-envelope audit.
    pub fn jump_to_swept_pair(&mut self, pair: &PartPairClearance) {
        self.machine_playing = false;
        self.traj_playing = false;
        if let Some(ref rep) = self.swept_drc {
            if let Some(matching) = rep.findings.iter().find(|f| {
                (f.primary_atom == pair.atom_a && f.secondary_atom == pair.atom_b)
                    || (f.primary_atom == pair.atom_b && f.secondary_atom == pair.atom_a)
            }) {
                let cloned = matching.clone();
                self.jump_to_swept_finding(&cloned);
                return;
            }
            if let Some((mate_idx, val)) = rep.worst_mate_value
                && rep.worst_frame_index == Some(pair.worst_frame_index)
            {
                self.jump_mate_scalar(mate_idx, val);
            } else if let Some(ref tfs) = rep.worst_part_transforms
                && rep.worst_frame_index == Some(pair.worst_frame_index)
            {
                self.machine_part_transforms = tfs
                    .iter()
                    .copied()
                    .map(eutactic_phys::rigid_to_mat4_f32)
                    .collect();
                self.machine_transforms_dirty = true;
            } else if self.trajectory.is_some() {
                self.apply_trajectory_frame(pair.worst_frame_index);
            }
        }
        self.caliper_atoms.clear();
        self.caliper_atoms.push(pair.atom_a);
        self.caliper_atoms.push(pair.atom_b);
        self.sync_caliper_to_view();
        if let Some(r) = self.renderer.as_mut() {
            r.camera.focus_point(pair.focus_pos, 20.0);
        }
    }

    /// Builds 3D directional torque/thrust indicator overlays for actively driven joints when
    /// `Machine Sim` has an active multibody simulation.
    #[must_use]
    pub fn active_joint_drive_overlays(&self) -> Vec<JointDriveOverlay> {
        if !self.view.overlay_joint_drives || self.active_mode != WorkbenchMode::Simulate {
            return Vec::new();
        }
        let Some((spec, drive_scale)) = self.machine_spec_and_drive_scale() else {
            return Vec::new();
        };
        let bb = self.assembly.posed_bounds();
        let diag = bb.map_or(40.0_f32, |b| {
            let ext = b.max - b.min;
            Vec3::new(ext.x as f32, ext.y as f32, ext.z as f32)
                .length()
                .max(12.0)
        });
        let z_top = bb.map_or(14.0_f32, |b| b.max.z as f32 + 4.0);
        let intensity = (drive_scale.abs() as f32 / 2.0).clamp(0.25, 1.0);
        let mut overlays = Vec::new();

        if drive_scale.abs() >= 1e-6 {
            for drive in &spec.drives {
                let j_idx = drive.target_joint();
                let Some(joint) = spec.joints.get(j_idx) else {
                    continue;
                };
                let sign_raw = match drive {
                    eutactic_phys::MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                        *effort_si * drive_scale
                    }
                    eutactic_phys::MachineDriveSpec::VelocityServo { target_vel_si, .. } => {
                        *target_vel_si * drive_scale
                    }
                    eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                        amplitude_si, ..
                    } => *amplitude_si * drive_scale,
                };
                let direction_sign = if sign_raw < 0.0 { -1.0 } else { 1.0 };

                match joint {
                    eutactic_phys::MachineJointSpec::RevoluteBearing {
                        part_id,
                        axis_origin_a,
                        axis_dir,
                        ..
                    }
                    | eutactic_phys::MachineJointSpec::HelicalScrew {
                        part_id,
                        axis_origin_a,
                        axis_dir,
                        ..
                    } => {
                        let dir =
                            Vec3::new(axis_dir[0] as f32, axis_dir[1] as f32, axis_dir[2] as f32)
                                .normalize_or(Vec3::Z);
                        let mut origin = Vec3::new(
                            axis_origin_a[0] as f32,
                            axis_origin_a[1] as f32,
                            axis_origin_a[2] as f32,
                        );
                        let mut part_max_z = f32::NEG_INFINITY;
                        let mut part_max_r = 0.0_f32;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                let az = a.pos[2] as f32;
                                if az > part_max_z {
                                    part_max_z = az;
                                }
                                let dx = a.pos[0] as f32 - origin.x;
                                let dy = a.pos[1] as f32 - origin.y;
                                let r = dx.hypot(dy);
                                if r > part_max_r {
                                    part_max_r = r;
                                }
                            }
                        }
                        if dir.z.abs() > 0.85 {
                            origin.z = if part_max_z.is_finite() {
                                part_max_z + 3.5
                            } else {
                                z_top
                            };
                        }
                        let ring_r = if part_max_r > 3.0 {
                            (part_max_r * 0.82).clamp(8.0, 30.0)
                        } else {
                            (diag * 0.16).clamp(8.0, 26.0)
                        };
                        overlays.push(JointDriveOverlay {
                            origin,
                            dir,
                            radius: ring_r,
                            kind: DriveOverlayKind::RotaryMotor,
                            direction_sign,
                            intensity,
                        });
                    }
                    eutactic_phys::MachineJointSpec::PrismaticSlide {
                        part_id, axis_dir, ..
                    } => {
                        let dir =
                            Vec3::new(axis_dir[0] as f32, axis_dir[1] as f32, axis_dir[2] as f32)
                                .normalize_or(Vec3::Z);
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                sum += Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                                cnt += 1;
                            }
                        }
                        let origin = if cnt > 0 {
                            sum / (cnt as f32)
                        } else {
                            Vec3::ZERO
                        };
                        overlays.push(JointDriveOverlay {
                            origin,
                            dir,
                            radius: (diag * 0.22).clamp(8.0, 28.0),
                            kind: DriveOverlayKind::LinearActuator,
                            direction_sign,
                            intensity,
                        });
                    }
                    eutactic_phys::MachineJointSpec::FreeRigidBody {
                        part_id,
                        reference_origin_a,
                        reference_axis,
                        drive_is_linear,
                        ..
                    } => {
                        let dir = Vec3::new(
                            reference_axis[0] as f32,
                            reference_axis[1] as f32,
                            reference_axis[2] as f32,
                        )
                        .normalize_or(Vec3::Z);
                        let mut origin = Vec3::new(
                            reference_origin_a[0] as f32,
                            reference_origin_a[1] as f32,
                            reference_origin_a[2] as f32,
                        );
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        let mut part_max_z = f32::NEG_INFINITY;
                        let mut part_max_r = 0.0_f32;
                        for a in &self.assembly.atoms {
                            if a.part_id == *part_id {
                                let p =
                                    Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                                sum += p;
                                cnt += 1;
                                part_max_z = part_max_z.max(p.z);
                                part_max_r = part_max_r.max((p.x - origin.x).hypot(p.y - origin.y));
                            }
                        }
                        if *drive_is_linear {
                            if cnt > 0 {
                                origin = sum / (cnt as f32);
                            }
                            overlays.push(JointDriveOverlay {
                                origin,
                                dir,
                                radius: (diag * 0.22).clamp(8.0, 28.0),
                                kind: DriveOverlayKind::LinearActuator,
                                direction_sign,
                                intensity,
                            });
                        } else {
                            if dir.z.abs() > 0.85 && part_max_z.is_finite() {
                                origin.z = part_max_z + 3.5;
                            }
                            let ring_r = if part_max_r > 3.0 {
                                (part_max_r * 0.82).clamp(8.0, 30.0)
                            } else {
                                (diag * 0.16).clamp(8.0, 26.0)
                            };
                            overlays.push(JointDriveOverlay {
                                origin,
                                dir,
                                radius: ring_r,
                                kind: DriveOverlayKind::RotaryMotor,
                                direction_sign,
                                intensity,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        // Emit subtle machined 3D anchor pin markers on anchored/carbon-locked parts.
        for pm in &self.assembly.parts {
            let mode = self.part_anchor_mode(pm.id);
            if mode == PartAnchorMode::Free {
                continue;
            }
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            let mut max_z = f32::NEG_INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            for a in &self.assembly.atoms {
                if a.part_id == pm.id {
                    let p = Vec3::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32);
                    sum += p;
                    cnt += 1;
                    max_z = max_z.max(p.z);
                    max_x = max_x.max(p.x);
                }
            }
            if cnt == 0 {
                continue;
            }
            let com = sum / (cnt as f32);
            let origin = Vec3::new(max_x + 2.2, com.y, max_z.min(com.z + 3.0));
            overlays.push(JointDriveOverlay {
                origin,
                dir: Vec3::Z,
                radius: (diag * 0.14).clamp(6.0, 18.0),
                kind: if mode == PartAnchorMode::CarbonBackboneOnly {
                    DriveOverlayKind::CarbonLockAnchor
                } else {
                    DriveOverlayKind::AnchorPin
                },
                direction_sign: 1.0,
                intensity: 0.7,
            });
        }
        overlays
    }

    /// Returns the active M12 arm stiffness multiplier (`1.0`, `0.35`, or `0.002`).
    #[must_use]
    pub const fn factory_stiffness_scale(&self) -> f64 {
        match self.factory_stiffness_idx {
            1 => 0.35,
            2 => 0.002,
            _ => 1.0,
        }
    }

    /// Returns the user's underlying design assembly (even when the 17-part Factory workstation
    /// scene is mounted in the 3D viewport).
    #[must_use]
    pub fn design_assembly_for_factory(&self) -> &Assembly {
        self.factory_saved_design_assembly
            .as_ref()
            .unwrap_or(&self.assembly)
    }

    /// Computes and caches the Atomic CAM manufacturability preflight report on the active design assembly.
    pub fn refresh_factory_preflight(&mut self) {
        let rep = preflight_cam_target(self.design_assembly_for_factory());
        self.factory_preflight = Some(rep);
    }

    /// Unmounts the 17-part Factory workstation scene and cleanly restores the user's stashed
    /// design assembly without losing any edits, imports, or recipes.
    pub fn unmount_factory_scene_restore_design(&mut self) {
        self.factory_playing = false;
        if !self.factory_scene_mounted {
            return;
        }
        self.factory_scene_mounted = false;
        if let Some(saved) = self.factory_saved_design_assembly.take() {
            self.assembly = saved;
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
            self.recompute_active_forces();
            self.machine_part_transforms.clear();
            self.machine_transforms_dirty = false;
            self.gpu_dirty = true;
            self.pending_refit = true;
        }
    }

    /// Captures the current 3D orbit camera pose as the active recipe's default `[camera]` hero view.
    ///
    /// Automatically forks the current preset into an editable recipe if none is active yet.
    pub fn capture_hero_camera_to_recipe(&mut self) -> Result<(String, String), String> {
        let Some(cam) = self.renderer.as_ref().map(|r| r.camera) else {
            return Err("3D viewport camera is not initialized yet.".to_string());
        };
        let round1 = |v: f32| (v * 10.0).round() * 0.1;
        let yaw_deg = round1(cam.yaw.to_degrees());
        let pitch_deg = round1(cam.pitch.to_degrees().clamp(-87.0, 87.0));
        let distance = round1(cam.distance.clamp(5.0, 2_000.0));
        let target = [
            round1(cam.target.x),
            round1(cam.target.y),
            round1(cam.target.z),
        ];
        if self.should_edit_assembly_directly() {
            let bm = CameraBookmark {
                name: "Hero View".to_string(),
                target,
                yaw: cam.yaw,
                pitch: cam.pitch.clamp(-1.52, 1.52),
                distance,
            };
            if let Some(existing) = self
                .camera_bookmarks
                .iter_mut()
                .find(|b| b.name == "Hero View")
            {
                *existing = bm;
            } else {
                self.camera_bookmarks.push(bm);
            }
            return Ok((
                format!(
                    "Saved 'Hero View' camera bookmark (yaw {yaw_deg:.1}°, pitch {pitch_deg:.1}°)"
                ),
                String::new(),
            ));
        }
        let rec = self.require_editable_recipe_mut("Save recipe hero camera")?;
        rec.camera = Some(eutactic_cad::RecipeCamera {
            yaw_deg: Some(yaw_deg),
            pitch_deg: Some(pitch_deg),
            distance: Some(distance),
            target: Some(target),
        });
        let toml = rec
            .to_toml_string()
            .map_err(|e| format!("Failed to serialize recipe: {e}"))?;
        Ok((
            format!("Saved recipe [camera] hero view (yaw {yaw_deg:.1}°, pitch {pitch_deg:.1}°)"),
            toml,
        ))
    }

    /// Current visible vertical viewport span at the camera focal plane in Ångströms.
    #[must_use]
    pub fn current_view_span_angstrom(&self) -> Option<f32> {
        self.renderer
            .as_ref()
            .map(|r| r.camera.visible_vertical_span())
            .or(self.headless_view_span_a)
    }

    /// Invalidates the cached cursor-zoom 3D gesture anchor (called on orbit, pan, fit, or focus).
    pub fn clear_zoom_anchor(&mut self) {
        self.zoom_gesture_anchor = None;
    }

    /// Cursor-anchored 3D zoom for scroll wheel and trackpad pinch gestures.
    ///
    /// Anchors to the hovered 3D atom position at gesture start (cached across consecutive frames
    /// within `250 ms` and `1.5%` viewport UV so continuous trackpad gestures pay zero per-frame
    /// picking cost), falling back cleanly in O(1) to the camera-facing focal plane through
    /// `camera.target`.
    pub fn zoom_viewport_at_cursor(&mut self, factor: f32) {
        const MAX_PICK_ATOMS_FOR_ZOOM_ANCHOR: usize = 50_000;
        const GESTURE_CACHE_MS: u64 = 250;
        const GESTURE_UV_TOL: f32 = 0.015;

        let hover_uv = self.last_hover_uv;
        let view_settings = self.view;
        let now = Instant::now();

        let Some([u, v]) = hover_uv else {
            if let Some(r) = self.renderer.as_mut() {
                r.camera.zoom_by_factor(factor);
            }
            return;
        };

        let cached_anchor = self
            .zoom_gesture_anchor
            .filter(|(ts, [au, av], _)| {
                now.saturating_duration_since(*ts)
                    <= std::time::Duration::from_millis(GESTURE_CACHE_MS)
                    && (u - *au).hypot(v - *av) <= GESTURE_UV_TOL
            })
            .map(|(_, _, anchor)| anchor);

        let resolved_anchor = if let Some(anchor) = cached_anchor {
            Some(anchor)
        } else if let Some(r) = self.renderer.as_ref() {
            let atom_anchor = if r.cached_atom_count() <= MAX_PICK_ATOMS_FOR_ZOOM_ANCHOR {
                r.pick_atom_at_uv(u, v, view_settings)
                    .and_then(|idx| self.assembly.posed_atom_position(idx))
                    .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32))
            } else {
                None
            };
            atom_anchor.or_else(|| r.camera.zoom_anchor_at_uv(u, v, r.viewport_aspect()))
        } else {
            None
        };

        if let Some(r) = self.renderer.as_mut() {
            if let Some(anchor) = resolved_anchor {
                r.camera.zoom_toward(anchor, factor);
                self.zoom_gesture_anchor = Some((now, [u, v], anchor));
            } else {
                r.camera.zoom_by_factor(factor);
            }
        }
    }

    /// Re-centers the camera on the double-clicked 3D atom (or view-plane point) and dives in.
    pub fn focus_double_click_at_uv(&mut self, u: f32, v: f32, picked: Option<usize>) -> bool {
        self.zoom_gesture_anchor = None;
        let atom_pos = picked
            .and_then(|idx| self.assembly.posed_atom_position(idx))
            .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32));
        let Some(r) = self.renderer.as_mut() else {
            return false;
        };
        let target_pt = atom_pos.or_else(|| r.camera.zoom_anchor_at_uv(u, v, r.viewport_aspect()));
        let Some(pt) = target_pt else {
            return false;
        };
        r.camera.target = pt;
        r.camera.distance = r.camera.clamp_distance(r.camera.distance * 0.45);
        true
    }

    /// Fits the 3D viewport camera to the active assembly bounds (honoring any authored recipe `[camera]` hint).
    pub fn fit_camera_with_recipe_hint(&mut self) {
        self.zoom_gesture_anchor = None;
        if let Some(bb) = self.assembly.posed_bounds()
            && let Some(r) = self.renderer.as_mut()
        {
            r.camera.fit_bounds(bb);
            if !self.factory_scene_mounted {
                if let Some(cam_hint) = self
                    .active_recipe
                    .as_ref()
                    .and_then(|rec| rec.camera.as_ref())
                {
                    apply_recipe_camera_hint(&mut r.camera, cam_hint);
                } else if self.active_recipe.is_none()
                    && matches!(self.params, PresetParams::OrthogonalGears(_))
                {
                    r.camera.yaw = (-68.0_f32).to_radians();
                    r.camera.pitch = (13.0_f32).to_radians();
                    r.camera.distance *= 1.18;
                }
            }
        }
    }

    /// Auto-aligns the active design assembly to cubic-diamond `(001)` `+Z` and seats `min_z = 0.0`
    /// on the build plate, recording an undo snapshot and refreshing preflight.
    pub fn auto_align_active_for_factory(&mut self) -> bool {
        if self.factory_scene_mounted {
            self.unmount_factory_scene_restore_design();
        }
        let snapshot = self.assembly.clone();
        let changed = auto_align_assembly_to_build_plate(&mut self.assembly);
        if changed {
            self.geometry_rev = self.geometry_rev.wrapping_add(1);
            if self.undo_stack.len() >= 20 {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(snapshot);
            self.redo_stack.clear();
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
            self.dfm = None;
            self.recompute_active_forces();
            self.gpu_dirty = true;
            self.pending_refit = true;
        }
        self.refresh_factory_preflight();
        changed
    }

    /// Highlights any unreachable / overhanging surface atoms from the latest CAM preflight directly
    /// in the 3D viewport using the Atomic DFM lens (`LayerByLayerZ`).
    pub fn highlight_unreachable_factory_atoms(&mut self) -> usize {
        if self.factory_scene_mounted {
            self.unmount_factory_scene_restore_design();
        }
        if self.factory_preflight.is_none() {
            self.refresh_factory_preflight();
        }
        let unreachable = self
            .factory_preflight
            .as_ref()
            .map(|p| p.unreachable_atom_indices.clone())
            .unwrap_or_default();
        self.dfm_config = DfmConfig {
            tooltip: TooltipKind::Dcb6Ge,
            mode: DfmBuildMode::LayerByLayerZ,
            approach_rays: 18,
            ..DfmConfig::default()
        };
        if self.assembly.atoms.len() <= 8_000 {
            self.dfm = Some(run_atomic_dfm(&self.assembly, &self.dfm_config));
        }
        self.view.lens = ViewportLens::AtomicDfm;
        self.batch_selected_atoms = unreachable.clone();
        if let Some(&first) = unreachable.first() {
            self.select_atom_for_caliper(Some(first), false);
            if let Some(pos) = self.assembly.posed_positions().get(first).copied()
                && let Some(r) = self.renderer.as_mut()
            {
                r.camera.focus_point([pos.x, pos.y, pos.z], 18.0);
            }
        }
        self.gpu_dirty = true;
        unreachable.len()
    }

    /// Loads the live-grown diamondoid workpiece directly back into `Design` mode as the active
    /// assembly with full Atomic DRC, strain evaluation, and Undo history.
    pub fn open_grown_part_in_design(&mut self) -> Result<String, String> {
        let grown = self
            .factory_report
            .as_ref()
            .and_then(|r| r.grown_assembly.clone())
            .or_else(|| self.factory_workpiece.clone())
            .ok_or_else(|| {
                "No grown workpiece is ready yet. Run Compile & Verify first.".to_string()
            })?;

        let prev_design = self
            .factory_saved_design_assembly
            .take()
            .unwrap_or_else(|| self.assembly.clone());
        if self.undo_stack.len() >= 20 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(prev_design);
        self.redo_stack.clear();

        let part_name = grown.name.clone();
        let n_atoms = grown.atoms.len();
        self.assembly = grown;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.active_recipe = None;
        self.active_recipe_path = None;
        self.last_import_summary = None;
        self.last_import_filename = None;
        self.factory_playing = false;
        self.factory_scene_mounted = false;
        self.factory_saved_design_assembly = None;
        self.machine_playing = false;
        self.clear_machine_sim();
        self.machine_telemetry = None;
        self.machine_part_transforms.clear();
        self.machine_fluid_sites.clear();
        self.machine_transforms_dirty = false;
        self.drc = run_drc(&self.assembly, &DrcConfig::default());
        self.swept_drc = None;
        self.dfm = None;
        self.recompute_active_forces();
        self.refresh_factory_preflight();
        self.selected_part = self.assembly.parts.first().map(|p| p.id);
        self.view.lens = ViewportLens::AtomicDrc;
        self.gpu_dirty = true;
        self.pending_refit = true;
        Ok(format!(
            "Opened grown '{part_name}' ({n_atoms} atoms · {} DRC errors) in Design.",
            self.drc.error_count
        ))
    }

    /// Submits a background M12 Atomic CAM compile + live LAMMPS/MLIP motif verification job for
    /// either the user's active design assembly or a built-in showcase target.
    pub fn request_factory_build(&mut self) {
        self.build_error = None;
        self.factory_playing = false;
        self.machine_playing = false;
        let active_target = match self.factory_target {
            FactoryTarget::ActiveAssembly => Some(self.design_assembly_for_factory().clone()),
            FactoryTarget::Preset { .. } => None,
        };
        let preset_kind = self
            .factory_target
            .preset_kind()
            .unwrap_or(self.factory_target_kind);
        self.worker.submit_factory_build(
            active_target,
            preset_kind,
            self.factory_stiffness_scale(),
            self.mechanosynth_backend,
            self.mlip_endpoint_url.clone(),
            self.factory_cache.clone(),
        );
    }

    /// Measures the real atomistic PMF corrugation barrier (`meV`) for `joint_idx` by sweeping its
    /// corresponding `KinematicMate` on the background worker and writing the barrier straight into `machine_sim`.
    pub fn request_measure_joint_pmf(&mut self, joint_idx: usize) -> Result<(), String> {
        let Some((spec, _)) = self.machine_spec_and_drive_scale() else {
            return Err("No active multibody simulation to calibrate.".to_string());
        };
        let part_id = spec
            .joints
            .get(joint_idx)
            .and_then(|j| j.part_id())
            .ok_or_else(|| "Selected joint does not map to a primary movable part.".to_string())?;
        let mate_idx = self
            .assembly
            .mates
            .iter()
            .position(|m| m.part_id() == part_id && m.scalar_range().is_some())
            .ok_or_else(|| {
                format!(
                    "Part {part_id} has no movable kinematic mate in the active assembly to sweep."
                )
            })?;
        let delta = self.selected_delta();
        self.worker
            .submit_joint_pmf_measure(self.assembly.clone(), joint_idx, mate_idx, 19, delta);
        Ok(())
    }

    /// Exports the live `MachineSpec` from `Simulate` back into a clean `[machine]` TOML section.
    /// Returns `(toml_text, updated_active_recipe)`.
    pub fn sync_machine_to_recipe(&mut self) -> Result<(String, bool), String> {
        let Some((spec, _)) = self.machine_spec_and_drive_scale() else {
            return Err("No active machine simulation to sync.".to_string());
        };
        let rm = eutactic_cad::recipe_machine_from_spec(self.active_recipe.as_ref(), spec);
        if let Some(ref mut rec) = self.active_recipe {
            rec.machine = Some(rm);
            let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
            Ok((toml, true))
        } else {
            let snippet =
                eutactic_cad::recipe_machine_to_toml_snippet(&rm).map_err(|e| e.to_string())?;
            Ok((snippet, false))
        }
    }

    /// Resets M12 factory playback to the starting passivated seed crystal (`step 0`).
    pub fn reset_factory_to_seed(&mut self) {
        self.factory_playing = false;
        self.factory_step_idx = 0;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_prev_pose = StewartPose::default();
        self.factory_prev_carousel_rad = 0.0;
        self.factory_highlight_sids.clear();
        if let Some(ref plan) = self.factory_plan {
            self.factory_workpiece = Some(plan.seed_assembly.clone());
        }
        self.mount_factory_scene(false);
    }

    /// Focuses the 3D orbit camera cleanly through the wide open front bay between hexapod struts 0 & 1
    /// (`yaw = 0.0`) onto the downward Ge/S/C₂ tooltip apex and growing diamondoid crystal top.
    pub fn focus_factory_tip(&mut self) {
        let wp_top_z = self
            .factory_workpiece
            .as_ref()
            .map(|wp| {
                wp.atoms
                    .iter()
                    .map(|a| a.pos[2] + self.factory_workpiece_z_offset)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .filter(|z| z.is_finite())
            .unwrap_or(18.0);
        if let Some(ref mut r) = self.renderer {
            r.camera.focus_point([0.0, 0.0, wp_top_z + 6.5], 70.0);
            r.camera.yaw = 0.0;
            r.camera.pitch = 0.22;
        }
    }

    /// Refreshes Atomic DRC on the growing workpiece (called on pause, manual step, or completion).
    pub fn refresh_factory_drc(&mut self) {
        if let Some(ref wp) = self.factory_workpiece {
            self.drc = run_drc(wp, &DrcConfig::default());
        }
    }

    /// Advances smooth 60–120 fps quintic minimum-jerk 3-phase tooltip slewing (`1×` / `10×` / `50×`).
    /// Updates ONLY the `< 1 KB` GPU `Mat4` transforms each frame and patches the tiny workpiece tail
    /// (`< 0.1 ms`) right at tip contact so live playback stays locked at `60–120 fps`.
    pub fn tick_factory_animation(&mut self, dt_s: f64) {
        let Some(total_steps) = self.factory_plan.as_ref().map(|p| p.steps.len()) else {
            self.factory_playing = false;
            return;
        };
        if self.factory_step_idx >= total_steps {
            self.factory_playing = false;
            self.refresh_factory_drc();
            return;
        }

        // 50× Layer Lapse mode: smoothly glide the downward tooltip along the crystal growth front
        // (~60 CAM steps/sec) without violent per-step carousel detours.
        if self.factory_speed_idx >= 2 {
            let steps_per_sec = 65.0;
            self.factory_anim_phase += dt_s * steps_per_sec;
            let whole = self.factory_anim_phase.floor() as usize;
            if whole > 0 {
                self.factory_anim_phase -= whole as f64;
                let target_idx = (self.factory_step_idx + whole).min(total_steps);
                let mut last_reaction_step = None;
                let mut latest_sids: Vec<u32> = Vec::new();
                if let (Some(plan), Some(wp)) =
                    (self.factory_plan.as_ref(), self.factory_workpiece.as_mut())
                {
                    let records = self
                        .factory_report
                        .as_ref()
                        .map(|r| r.step_records.as_slice());
                    for idx in self.factory_step_idx..target_idx {
                        let ok = records
                            .and_then(|recs| recs.get(idx))
                            .is_none_or(|rec| rec.succeeded);
                        if ok && let Some(step) = plan.steps.get(idx) {
                            let _ = apply_cam_step(wp, step);
                            if !matches!(step.op, CamStepOp::RechargeTooltip { .. }) {
                                last_reaction_step = Some(step.clone());
                                latest_sids = step
                                    .geometry_delta
                                    .added_atoms
                                    .iter()
                                    .map(|a| a.stable_id)
                                    .collect();
                            }
                        }
                    }
                }
                self.factory_step_idx = target_idx;
                self.factory_highlight_sids = latest_sids;
                self.factory_wp_patch_dirty = true;
                if let Some(step) = last_reaction_step {
                    let (target_pose, _) = self.factory_contact_and_safe_pose(&step);
                    // Smooth low-pass glide so the tooltip paints across the crystal fluidly.
                    let alpha = (dt_s * 14.0).clamp(0.12, 0.55);
                    let blended = lerp_stewart_pose(self.factory_prev_pose, target_pose, alpha);
                    let next_car = self.factory_prev_carousel_rad + dt_s * 0.45;
                    self.factory_prev_pose = blended;
                    self.factory_prev_carousel_rad = next_car;
                    self.apply_factory_transforms(blended, next_car);
                }
                if self.factory_step_idx >= total_steps {
                    self.factory_playing = false;
                    self.factory_highlight_sids.clear();
                    self.factory_wp_patch_dirty = true;
                    self.refresh_factory_drc();
                }
            }
            return;
        }

        // At 10× (Fast), skip intermediate carousel detours visually (advancing straight through
        // non-periodic recharge steps) so the tooltip paints smoothly across the crystal face and
        // swings gracefully to the rotary carousel once every 12 reaction strokes instead of
        // whipping back and forth 5 times per second.
        if self.factory_speed_idx == 1 {
            while self.factory_step_idx < total_steps {
                let Some(s) = self
                    .factory_plan
                    .as_ref()
                    .and_then(|p| p.steps.get(self.factory_step_idx))
                else {
                    break;
                };
                if matches!(s.op, CamStepOp::RechargeTooltip { .. }) && s.step_index % 24 != 1 {
                    self.factory_step_idx += 1;
                } else {
                    break;
                }
            }
            if self.factory_step_idx >= total_steps {
                self.factory_playing = false;
                self.factory_highlight_sids.clear();
                self.factory_wp_patch_dirty = true;
                self.refresh_factory_drc();
                return;
            }
        }

        // 1× (Inspect: 1.15 s/stroke) and 10× (Fast: 0.18 s/stroke):
        // Smooth 3-phase quintic minimum-jerk pick-and-place trajectory:
        //   0.00..0.38 -> Horizontal slew at safe clearance Z + smooth carousel indexing
        //   0.38..0.56 -> Vertical plunge (-Z) until downward tooltip apex kisses target site
        //   0.56       -> Commit covalent placement/abstraction right at contact!
        //   0.56..1.00 -> Vertical retract (+Z) back to safe clearance height
        let stroke_duration_s = if self.factory_speed_idx == 0 {
            1.15
        } else {
            0.18
        };
        self.factory_anim_phase += dt_s / stroke_duration_s;

        let step = match self
            .factory_plan
            .as_ref()
            .and_then(|p| p.steps.get(self.factory_step_idx))
        {
            Some(s) => s.clone(),
            None => {
                self.factory_playing = false;
                return;
            }
        };

        let (contact_pose, safe_pose, target_carousel_rad) = self.factory_step_poses(&step);
        let u = self.factory_anim_phase.clamp(0.0, 1.0);

        let (live_pose, live_carousel) = if u < 0.38 {
            let t = quintic_ease(u / 0.38);
            let start_safe = StewartPose {
                tz_angstrom: self
                    .factory_prev_pose
                    .tz_angstrom
                    .max(safe_pose.tz_angstrom),
                ..self.factory_prev_pose
            };
            (
                lerp_stewart_pose(start_safe, safe_pose, t),
                lerp_angle_shortest(self.factory_prev_carousel_rad, target_carousel_rad, t),
            )
        } else if u < 0.56 {
            let t = quintic_ease((u - 0.38) / 0.18);
            (
                lerp_stewart_pose(safe_pose, contact_pose, t),
                target_carousel_rad,
            )
        } else {
            if !self.factory_step_committed {
                self.commit_active_factory_step(&step);
            }
            let t = quintic_ease((u - 0.56) / 0.44);
            (
                lerp_stewart_pose(contact_pose, safe_pose, t),
                target_carousel_rad,
            )
        };

        self.apply_factory_transforms(live_pose, live_carousel);

        if self.factory_anim_phase >= 1.0 {
            if !self.factory_step_committed {
                self.commit_active_factory_step(&step);
            }
            self.factory_prev_pose = safe_pose;
            self.factory_prev_carousel_rad = target_carousel_rad;
            self.factory_step_idx += 1;
            self.factory_anim_phase = 0.0;
            self.factory_step_committed = false;
            if self.factory_step_idx >= total_steps {
                self.factory_playing = false;
                self.factory_highlight_sids.clear();
                self.factory_wp_patch_dirty = true;
                self.refresh_factory_drc();
            }
        }
    }

    fn commit_active_factory_step(&mut self, step: &eutactic_core::CamStep) {
        self.factory_step_committed = true;
        let ok = self
            .factory_report
            .as_ref()
            .and_then(|r| r.step_records.get(step.step_index))
            .is_none_or(|rec| rec.succeeded);
        if ok && let Some(ref mut wp) = self.factory_workpiece {
            let _ = apply_cam_step(wp, step);
            self.factory_highlight_sids = step
                .geometry_delta
                .added_atoms
                .iter()
                .map(|a| a.stable_id)
                .collect();
            self.factory_wp_patch_dirty = true;
        }
    }

    /// Advances M12 additive nanofactory playback by `count` discrete CAM steps (used by `Step +25`).
    pub fn advance_factory_steps(&mut self, count: usize) {
        let Some(ref plan) = self.factory_plan else {
            self.factory_playing = false;
            return;
        };
        let total = plan.steps.len();
        if self.factory_step_idx >= total {
            self.factory_playing = false;
            return;
        }
        let target_idx = (self.factory_step_idx + count).min(total);
        let records = self
            .factory_report
            .as_ref()
            .map(|r| r.step_records.as_slice());
        let mut latest_sids = Vec::new();
        if let Some(ref mut wp) = self.factory_workpiece {
            for idx in self.factory_step_idx..target_idx {
                let succeeded = records
                    .and_then(|recs| recs.get(idx))
                    .is_none_or(|rec| rec.succeeded);
                if succeeded && let Some(step) = plan.steps.get(idx) {
                    let _ = apply_cam_step(wp, step);
                    if !step.geometry_delta.added_atoms.is_empty() {
                        latest_sids = step
                            .geometry_delta
                            .added_atoms
                            .iter()
                            .map(|a| a.stable_id)
                            .collect();
                    }
                }
            }
        }
        self.factory_step_idx = target_idx;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_highlight_sids = latest_sids;
        if self.factory_step_idx >= total {
            self.factory_playing = false;
        }
        self.refresh_factory_drc();
        if let Some(step) = self
            .factory_plan
            .as_ref()
            .and_then(|p| p.steps.get(self.factory_step_idx.saturating_sub(1)))
            .cloned()
        {
            let (contact_pose, _, car_rad) = self.factory_step_poses(&step);
            self.factory_prev_pose = contact_pose;
            self.factory_prev_carousel_rad = car_rad;
            self.apply_factory_transforms(contact_pose, car_rad);
        }
        self.factory_wp_patch_dirty = true;
    }

    /// Fast-forwards the growing workpiece to the final verified part and refreshes Atomic DRC.
    pub fn jump_factory_to_end(&mut self) {
        self.factory_playing = false;
        self.factory_anim_phase = 0.0;
        self.factory_step_committed = false;
        self.factory_highlight_sids.clear();
        let total = self.factory_plan.as_ref().map_or(0, |p| p.steps.len());
        if let Some(ref rep) = self.factory_report
            && let Some(ref grown) = rep.grown_assembly
        {
            self.factory_workpiece = Some(grown.clone());
            self.factory_step_idx = total;
            self.refresh_factory_drc();
            self.apply_factory_transforms(StewartPose::default(), 0.0);
            self.factory_wp_patch_dirty = true;
            return;
        }
        let remaining = total.saturating_sub(self.factory_step_idx);
        if remaining > 0 {
            self.advance_factory_steps(remaining);
        }
    }

    fn factory_contact_and_safe_pose(
        &self,
        step: &eutactic_core::CamStep,
    ) -> (StewartPose, StewartPose) {
        let (c, s, _) = self.factory_step_poses(step);
        (c, s)
    }

    fn factory_step_poses(&self, step: &eutactic_core::CamStep) -> (StewartPose, StewartPose, f64) {
        let tip_home_z = self.factory_tooltip_apex_z;
        match step.op {
            CamStepOp::RechargeTooltip { carousel_pocket } => {
                let pocket_ang = std::f64::consts::TAU * ((carousel_pocket % 6) as f64) / 6.0;
                // Slew outward and tilt gently toward the indexed rotary carousel pocket boss.
                let dir_x = pocket_ang.cos();
                let dir_y = pocket_ang.sin();
                let safe = StewartPose {
                    tx_angstrom: 14.0 * dir_x,
                    ty_angstrom: 14.0 * dir_y,
                    tz_angstrom: -4.0,
                    rx_deg: -7.5 * dir_y,
                    ry_deg: 7.5 * dir_x,
                    rz_deg: 0.0,
                };
                let contact = StewartPose {
                    tz_angstrom: -16.0,
                    rx_deg: -11.0 * dir_y,
                    ry_deg: 11.0 * dir_x,
                    ..safe
                };
                (contact, safe, -pocket_ang)
            }
            _ => {
                let wx = step.target_pos_a[0].clamp(-12.5, 12.5);
                let wy = step.target_pos_a[1].clamp(-12.5, 12.5);
                let wz = step.target_pos_a[2] + self.factory_workpiece_z_offset;
                // Plunge so the downward tooltip's active C₂/Ge apex physically contacts the crystal site (~1.8 Å).
                let tz_contact = ((wz + 1.8) - tip_home_z).clamp(-18.0, 4.0);
                let tz_safe = ((wz + 7.5) - tip_home_z).clamp(-12.0, 6.0);
                let rx = (wy * 0.12).clamp(-2.5, 2.5);
                let ry = (-wx * 0.12).clamp(-2.5, 2.5);
                let contact = StewartPose {
                    tx_angstrom: wx,
                    ty_angstrom: wy,
                    tz_angstrom: tz_contact,
                    rx_deg: rx,
                    ry_deg: ry,
                    rz_deg: 0.0,
                };
                let safe = StewartPose {
                    tz_angstrom: tz_safe,
                    ..contact
                };
                (contact, safe, self.factory_prev_carousel_rad)
            }
        }
    }

    /// Computes and stages exact 6-DOF Stewart IK + downward tooltip + rotary carousel GPU `Mat4` transforms.
    fn apply_factory_transforms(&mut self, pose: StewartPose, carousel_angle_rad: f64) {
        let num_parts = self.assembly.parts.len().max(18);
        let mut transforms = vec![Mat4::IDENTITY.to_cols_array_2d(); num_parts];
        let sp = StewartWorkstationParams::default().stewart_params();
        let geom = sp.geometry();
        let home_ik = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
        let live_ik = solve_stewart_mechanics(&geom, pose, 300.0);

        let home_p = DVec3::new(0.0, 0.0, geom.nominal_height_angstrom);
        let live_rot = pose.rotation();
        let live_p = home_p + DVec3::new(pose.tx_angstrom, pose.ty_angstrom, pose.tz_angstrom);
        let plat_t = live_p - live_rot * home_p;
        let plat_mat = rigid_to_mat4(plat_t, live_rot);
        if transforms.len() > 1 {
            transforms[1] = plat_mat;
        }
        // Downward mechanosynthetic tooltip probe moves rigidly with the End-Effector Platform!
        let tip_idx = usize::from(self.factory_tooltip_part_id);
        if tip_idx < transforms.len() {
            transforms[tip_idx] = plat_mat;
        }
        for s in 0..6 {
            let base_a = home_ik.struts[s].base_anchor;
            let dir_home = home_ik.struts[s].axis;
            let dir_live = live_ik.struts[s].axis;
            let rot_strut = DQuat::from_rotation_arc(dir_home, dir_live);
            let outer_t = base_a - rot_strut * base_a;
            if 2 + s < transforms.len() {
                transforms[2 + s] = rigid_to_mat4(outer_t, rot_strut);
            }
            let stroke_a = live_ik.struts[s].stroke_delta_angstrom;
            let inner_t = outer_t + dir_live * stroke_a;
            if 8 + s < transforms.len() {
                transforms[8 + s] = rigid_to_mat4(inner_t, rot_strut);
            }
        }
        if transforms.len() > 14 {
            transforms[14] = rigid_to_mat4(DVec3::ZERO, DQuat::from_rotation_z(carousel_angle_rad));
        }

        self.machine_part_transforms = transforms;
        self.machine_transforms_dirty = true;
    }

    /// Mounts the 17-part 6-DOF Stewart workstation + downward tooltip probe + growing diamondoid
    /// workpiece (`Part 17`) once into the workbench, using the fast GPU tail-patch architecture.
    pub fn mount_factory_scene(&mut self, refit: bool) {
        if !self.factory_scene_mounted && self.factory_saved_design_assembly.is_none() {
            self.factory_saved_design_assembly = Some(self.assembly.clone());
        }
        let (Some(ws_base), Some(wp)) = (
            self.factory_workstation_base.as_ref(),
            self.factory_workpiece.as_ref(),
        ) else {
            return;
        };

        let mut summary_asm = Assembly::new(format!(
            "Additive Nanofactory — {}",
            self.factory_plan
                .as_ref()
                .map_or("Diamondoid Part", |p| p.part_name.as_str())
        ));
        summary_asm.parts = ws_base.parts.clone();
        let wp_part_id = u16::try_from(summary_asm.parts.len()).unwrap_or(17);
        summary_asm.parts.push(PartMeta {
            id: wp_part_id,
            name: format!("Growing Workpiece ({} atoms)", wp.atoms.len()),
            material_summary: "Additive Diamondoid (M12 CAM)".to_string(),
            visible: true,
            frozen: false,
        });
        summary_asm.atoms = Vec::with_capacity(ws_base.atoms.len() + wp.atoms.len());
        summary_asm.atoms.extend_from_slice(&ws_base.atoms);
        for a in &wp.atoms {
            let mut copy = a.clone();
            copy.part_id = wp_part_id;
            copy.pos[2] += self.factory_workpiece_z_offset;
            summary_asm.atoms.push(copy);
        }

        let n_atoms = summary_asm.atoms.len();
        self.assembly = summary_asm;
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.per_atom_strain_ev = vec![0.0; n_atoms];
        self.per_atom_force_mag = vec![0.0; n_atoms];
        self.drc = run_drc(wp, &DrcConfig::default());
        self.factory_scene_mounted = true;
        self.apply_factory_transforms(self.factory_prev_pose, self.factory_prev_carousel_rad);
        self.gpu_dirty = true;
        if refit {
            self.pending_refit = true;
        }
    }
}

fn apply_recipe_camera_hint(
    camera: &mut crate::camera::OrbitCamera,
    hint: &eutactic_cad::RecipeCamera,
) {
    if let Some(yaw_deg) = hint.yaw_deg
        && yaw_deg.is_finite()
    {
        camera.yaw = yaw_deg.to_radians();
    }
    if let Some(pitch_deg) = hint.pitch_deg
        && pitch_deg.is_finite()
    {
        camera.pitch = pitch_deg.to_radians().clamp(-1.52, 1.52);
    }
    if let Some(dist) = hint.distance
        && dist.is_finite()
    {
        camera.distance = camera.clamp_distance(dist);
    }
    if let Some(t) = hint.target
        && t.iter().all(|v| v.is_finite())
    {
        camera.target = Vec3::from_array(t);
    }
}

fn quintic_ease(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

fn lerp_stewart_pose(a: StewartPose, b: StewartPose, t: f64) -> StewartPose {
    StewartPose {
        tx_angstrom: a.tx_angstrom + (b.tx_angstrom - a.tx_angstrom) * t,
        ty_angstrom: a.ty_angstrom + (b.ty_angstrom - a.ty_angstrom) * t,
        tz_angstrom: a.tz_angstrom + (b.tz_angstrom - a.tz_angstrom) * t,
        rx_deg: a.rx_deg + (b.rx_deg - a.rx_deg) * t,
        ry_deg: a.ry_deg + (b.ry_deg - a.ry_deg) * t,
        rz_deg: a.rz_deg + (b.rz_deg - a.rz_deg) * t,
    }
}

fn lerp_angle_shortest(a: f64, b: f64, t: f64) -> f64 {
    let mut diff = (b - a) % std::f64::consts::TAU;
    if diff > std::f64::consts::PI {
        diff -= std::f64::consts::TAU;
    } else if diff < -std::f64::consts::PI {
        diff += std::f64::consts::TAU;
    }
    a + diff * t
}

fn rigid_to_mat4(translation: DVec3, rotation: DQuat) -> [[f32; 4]; 4] {
    let q = Quat::from_xyzw(
        rotation.x as f32,
        rotation.y as f32,
        rotation.z as f32,
        rotation.w as f32,
    );
    let t = Vec3::new(
        translation.x as f32,
        translation.y as f32,
        translation.z as f32,
    );
    Mat4::from_rotation_translation(q, t).to_cols_array_2d()
}

/// Reactive UI signal bundle driving `lumina-ui` components cleanly without duplicating state.
///
/// Internally reference-counted (`8` bytes on stack per `Clone`) so every reactive UI closure
/// clones in O(1) without bloating stack frames.
#[derive(Clone)]
pub struct WorkbenchUi(Rc<WorkbenchUiInner>);

impl std::ops::Deref for WorkbenchUi {
    type Target = WorkbenchUiInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Inner storage for [`WorkbenchUi`] signals and persistent widget controllers.
pub struct WorkbenchUiInner {
    /// Active dark/light appearance mode.
    pub dark_mode: Signal<bool>,
    /// Active top-level studio workflow mode (`Design`, `Place`, `Simulate`, or `Factory`).
    pub workbench_mode: Signal<WorkbenchMode>,
    /// Bottom Atomic DRC / Kinematic PMF drawer open state.
    pub drawer_open: Signal<bool>,
    /// Persistent height (in logical pixels) of the resizable bottom analysis drawer.
    pub drawer_height: Signal<f32>,
    /// Active bottom drawer tab (`0` = Atomic DRC, `1` = Kinematic PMF, `2` = Trajectory, `3` = Atomic DFM, `4` = Reactive Sub-Box, `5` = Recipe Editor).
    pub drawer_tab: Signal<usize>,
    /// Persistent rope-backed TOML code editor for the embedded Live Recipe Editor drawer tab.
    pub recipe_editor: CodeEditorState,
    /// Starter template dropdown state for the embedded Live Recipe Editor.
    pub recipe_template_select: SelectState,
    /// Latest compilation/build status displayed in the Live Recipe Editor header.
    pub recipe_editor_status: Signal<RecipeCompileStatus>,
    /// Export to LAMMPS modal open state.
    pub export_open: Signal<bool>,
    /// Active tab index inside the Export modal (`0` LAMMPS, `1` SAMSON/Review, `2` Topologies, `3` Atomic CAD).
    pub export_tab: Signal<usize>,
    /// Active severity filter in the Atomic DFM drawer (`0` All, `1` Blocked, `2` Tight).
    pub dfm_filter: Signal<usize>,
    /// Studio Still (`F9`) & Video Capture modal open state.
    pub studio_open: Signal<bool>,
    /// Studio Capture render engine selector (`0` = Path-Traced, `1` = Studio PCF Shadows, `2` = Interactive).
    pub studio_mode_select: SelectState,
    /// Studio Capture output video format selector (`0` = MP4 AV1, `1` = APNG, `2` = PNG Sequence).
    pub studio_format_select: SelectState,
    /// Studio Capture output resolution selector (`0` = Viewport 1×, `1` = HD, `2` = Full HD, `3` = 2×).
    pub studio_res_select: SelectState,
    /// Studio Path-Tracer samples per pixel (`8..=128`).
    pub studio_spp_input: NumberInputState,
    /// Turntable / Simulation clip frame count (`12..=600`).
    pub studio_frames_input: NumberInputState,
    /// Turntable / Simulation video playback rate (`10..=60` fps).
    pub studio_fps_input: NumberInputState,
    /// Optional camera orbit angle (`0..=360°`) swept smoothly during simulation video capture.
    pub studio_orbit_input: NumberInputState,
    /// Burn anti-aliased `fs`/`ps` simulation clock into exported simulation frames & video clips.
    pub studio_burn_clock: Signal<bool>,
    /// Enable compact WebGPU neural denoiser on path-traced stills, videos, and live GI.
    pub studio_denoise_toggle: Signal<bool>,
    /// Live progress snapshot while a non-blocking turntable or simulation capture is running.
    pub capture_progress: Signal<Option<crate::capture_job::CaptureProgress>>,
    /// Preferences modal open state.
    pub prefs_open: Signal<bool>,
    /// Active category tab inside the Preferences modal (`0` = General, `1` = Neural Models).
    pub prefs_tab: Signal<usize>,
    /// Keyboard Shortcuts directory modal open state.
    pub shortcuts_open: Signal<bool>,
    /// Shared, runtime-remappable keyboard shortcut registry.
    pub actions: lumina_ui::ActionRegistry,
    /// Interactive state for the Keyboard Shortcuts editor modal.
    pub shortcuts: crate::shortcuts_dialog::ShortcutsDialogState,
    /// Preferences dialog theme family dropdown state.
    pub prefs_theme_select: SelectState,
    /// Preferences dialog custom theme file path (or session filename on web).
    pub prefs_custom_theme_path: Signal<String>,
    /// Optional in-memory custom theme `(filename_or_path, raw_text)` loaded via file picker.
    pub prefs_custom_theme_source: Signal<Option<(String, String)>>,
    /// Plain-language inline error when a custom theme file fails to load.
    pub prefs_theme_error: Signal<Option<String>>,
    /// Preferences dialog dark appearance draft toggle.
    pub prefs_dark_toggle: Signal<bool>,
    /// Preferences dialog UI magnification preset dropdown state.
    pub prefs_ui_size_select: SelectState,
    /// Active UI magnification preset (`Compact` / `Default` / `Large` / `ExtraLarge`).
    pub ui_size: Signal<SizePreset>,
    /// Preferences dialog custom accent color toggle.
    pub prefs_accent_enabled: Signal<bool>,
    /// Preferences dialog custom accent color swatch state.
    pub prefs_accent_swatch: ColorSwatchState,
    /// Preferences dialog length unit dropdown state.
    pub prefs_unit_select: SelectState,
    /// Preferences dialog default render style dropdown state.
    pub prefs_style_select: SelectState,
    /// Preferences dialog default force model dropdown state.
    pub prefs_force_select: SelectState,
    /// Preferences draft toggle for the neural FIRE warm-starter & preconditioner.
    pub prefs_fire_warmstart_toggle: Signal<bool>,
    /// Preferences dialog default reactive backend selector (`Offline Neural`, `LAMMPS`, `MLIP`).
    pub prefs_reactive_select: SelectState,
    /// Preferences dialog mate axis gizmo mode dropdown state.
    pub prefs_gizmo_select: SelectState,
    /// Preferences dialog viewport frame-rate limit dropdown state.
    pub prefs_fps_limit_select: SelectState,
    /// Preferences dialog cutaway boundary frame draft toggle.
    pub prefs_cut_frame_toggle: Signal<bool>,
    /// Preferences dialog hide surface hydrogens draft toggle.
    pub prefs_hide_h_toggle: Signal<bool>,
    /// Preferences dialog slice housing only draft toggle.
    pub prefs_cut_housing_toggle: Signal<bool>,
    /// Preferences dialog neural path-trace denoiser draft toggle.
    pub prefs_denoise_toggle: Signal<bool>,
    /// Preferences dialog viewport cavity-shading (AO) mode selector.
    pub prefs_cavity_ao_select: SelectState,
    /// Preferences dialog polar surface-charge model selector.
    pub prefs_polar_charge_select: SelectState,
    /// Inspector Energetics polar surface-charge model selector.
    pub inspector_polar_charge_select: SelectState,
    /// Preferences dialog workspace complexity profile (`Full` engineering vs. `Simple` beginner).
    pub prefs_profile_select: SelectState,
    /// Active workspace complexity profile (`Full` vs. `Simple` beginner sandbox).
    pub workspace_profile: Signal<WorkspaceProfile>,
    /// Active length display unit (`nm` or `Å`) mirrored from [`WorkbenchState::length_unit`].
    pub length_unit: Signal<LengthUnit>,
    /// Simple Mode Inspector toggle: auto-cap newly placed freehand atoms with terminal hydrogens.
    pub simple_auto_h_toggle: Signal<bool>,
    /// Simple Mode Inspector toggle: run fast local FIRE settle after each placed freehand atom.
    pub simple_auto_relax_toggle: Signal<bool>,
    /// 3D Box/Shape Fill full width along X (`Å`).
    pub shape_width_x: NumberInputState,
    /// 3D Box/Shape Fill full depth along Y (`Å`).
    pub shape_depth_y: NumberInputState,
    /// 3D Box/Shape Fill full height along Z (`Å`).
    pub shape_height_z: NumberInputState,
    /// 3D Box/Shape Fill center X (`Å`).
    pub shape_center_x: NumberInputState,
    /// 3D Box/Shape Fill center Y (`Å`).
    pub shape_center_y: NumberInputState,
    /// 3D Box/Shape Fill center Z (`Å` or `nm`).
    pub shape_center_z: NumberInputState,
    /// 3D Box/Shape Fill hollow shell wall thickness (`Å` or `nm`).
    pub shape_wall_thickness: NumberInputState,
    /// 3D Box/Shape Fill crystal lattice motif selector.
    pub shape_motif_select: SelectState,
    /// 3D Box/Shape Fill surface passivant selector.
    pub shape_passivant_select: SelectState,
    /// Scroll controller for the Keyboard Shortcuts directory modal.
    pub shortcuts_scroll: ScrollController,
    /// Scroll controller for the Preferences modal General tab.
    pub prefs_scroll: ScrollController,
    /// Scroll controller for the Preferences modal Neural Models tab.
    pub prefs_neural_scroll: ScrollController,
    /// Revision bumped whenever the assembly, DRC, or selection changes.
    pub scene_rev: Signal<u64>,
    /// Revision bumped at low rate for live simulation / factory / gizmo-drag telemetry.
    pub hud_rev: Signal<u64>,
    /// Dedicated low-rate signal for the status-bar FPS counter so idle FPS updates never
    /// rebuild drawers, toolbars, or tooltipped status-bar buttons.
    pub fps_rev: Signal<u64>,
    /// Dedicated high-frequency signal for the status-bar viewport span readout so 120 Hz
    /// trackpad scroll/pinch zoom never rebuilds the Inspector or Simulate panels.
    pub view_span_rev: Signal<u64>,
    /// Toolbar preset dropdown state.
    pub preset_select: SelectState,
    /// Toolbar molecular representation style dropdown state (`Space-Filling`, `Ball & Stick`, `Covalent Lattice`).
    pub style_select: SelectState,
    /// Toolbar visualization lens dropdown state.
    pub lens_select: SelectState,
    /// Atomic DFM drawer tooltip dropdown state.
    pub dfm_tooltip_select: SelectState,
    /// Atomic DFM drawer build mode dropdown state.
    pub dfm_mode_select: SelectState,
    /// Reactive Sub-Box drawer scenario selector (`0` = C2 Deposition, `1` = H-Abstraction, `2` = Carved M4 Tip, `3` = Carve Active Assembly).
    pub reactive_scenario_select: SelectState,
    /// Reactive Sub-Box drawer M4 arm stiffness selector (`0` = Interactive 12 nm, `1` = Full 20 nm).
    pub reactive_arm_select: SelectState,
    /// Reactive Sub-Box drawer backend selector (`0` = LAMMPS AIREBO, `1` = MLIP HTTP, `2` = Export Deck).
    pub reactive_backend_select: SelectState,
    /// Build / Place (M10) operation selector (`0` = H-Abstraction, `1` = C2 Deposit, `2` = H-Donation).
    pub mechanosynth_op_select: SelectState,
    /// Build / Place (M10) arm stiffness scale selector (`0` = 12 nm 1.0×, `1` = 20 nm 0.35×, `2` = Degraded 0.002×).
    pub mechanosynth_stiffness_select: SelectState,
    /// Build / Place (M10) reactive backend selector (`0` = LAMMPS REBO-2, `1` = MLIP HTTP).
    pub mechanosynth_backend_select: SelectState,
    /// Machine Sim (M11) thermal bath selector (`0` = 300 K BAOAB, `1` = 0 K NVE).
    pub machine_temp_select: SelectState,
    /// Machine Sim (M11) drive effort multiplier selector (`0` = 0× Coast, `1` = 0.5×, `2` = 1.0× Nominal, `3` = 2.0× High).
    pub machine_drive_select: SelectState,
    /// Additive Nanofactory (M12) target part selector (`0` = Diamondoid Rod, `1` = Stepped Anvil).
    pub factory_target_select: SelectState,
    /// Additive Nanofactory (M12) arm stiffness selector (`0` = 12 nm 1.0×, `1` = 20 nm 0.35×, `2` = Degraded 0.002×).
    pub factory_stiffness_select: SelectState,
    /// Additive Nanofactory (M12) playback speed selector (`0` = 1×, `1` = 10×, `2` = 50×).
    pub factory_speed_select: SelectState,
    /// Trajectory drawer toggle for dynamic per-frame covalent bond inference.
    pub dynamic_bonds_toggle: Signal<bool>,
    /// Localhost MLIP server URL input state.
    pub mlip_url_state: TextFieldState,
    /// Declarative recipe live file-watch toggle signal.
    pub recipe_watch_toggle: Signal<bool>,
    /// Persistent `NumberInputState` map keyed by declarative recipe parameter name.
    pub recipe_param_inputs: Rc<RefCell<BTreeMap<String, NumberInputState>>>,
    /// Export modal potential dropdown state.
    pub export_pot_select: SelectState,
    /// Export modal temperature input state.
    pub export_temp_input: NumberInputState,
    /// Export modal step count input state.
    pub export_steps_input: NumberInputState,
    /// Export modal toggle for emitting per-part named groups, COM/force computes & mate drives.
    pub export_part_groups_toggle: Signal<bool>,
    /// Export modal driven mate actuation step count (`0` = commented ready-to-enable drive block).
    pub export_actuation_input: NumberInputState,
    /// Export modal rotation period in picoseconds per revolution (`1000` = `1 GHz`).
    pub export_actuation_period_input: NumberInputState,
    /// Export modal toggle for also writing a binary CHARMM/NAMD `.dcd` trajectory.
    pub export_dump_dcd_toggle: Signal<bool>,
    /// Scroll controller for the Export modal body.
    pub export_scroll: ScrollController,
    /// Relaxed-Structure Round-Trip Verification modal visibility.
    pub roundtrip_open: Signal<bool>,
    /// Scroll controller for the Relaxed-Structure Verification modal.
    pub roundtrip_scroll: ScrollController,
    /// Split ratio for left assembly sidebar.
    pub left_split: Signal<f32>,
    /// Split ratio for right inspector sidebar.
    pub right_split: Signal<f32>,
    /// Persistent scroll controller for the left Assembly parts sidebar.
    pub left_scroll: ScrollController,
    /// Persistent scroll controller for the right Inspector sidebar.
    pub inspector_scroll: ScrollController,
    /// Persistent scroll controller for the Atomic DRC findings list.
    pub drc_scroll: ScrollController,
    /// Whether repeated DRC warnings/advisories are expanded individually instead of grouped.
    pub drc_show_all_warnings: Signal<bool>,
    /// Persistent scroll controller for the Atomic DFM hotspot list.
    pub dfm_scroll: ScrollController,
    /// Persistent scroll controller for the Reactive Sub-Box drawer body.
    pub reactive_scroll: ScrollController,
    /// Persistent scroll controller for the Build / Place mechanosynthesis drawer body.
    pub mechanosynth_scroll: ScrollController,
    /// Persistent scroll controller for the Machine Sim multibody co-simulator drawer body.
    pub machine_scroll: ScrollController,
    /// Persistent scroll controller for the Machine Sim joint telemetry list.
    pub machine_joints_scroll: ScrollController,
    /// Persistent scroll controller for the Additive Nanofactory drawer body.
    pub factory_scroll: ScrollController,
    /// Cutaway X/Y/Z normalized sliders (`0.05..=1.0`).
    pub slice_x: Signal<f32>,
    /// Cutaway Y normalized slider (`0.05..=1.0`).
    pub slice_y: Signal<f32>,
    /// Cutaway Z normalized slider (`0.05..=1.0`).
    pub slice_z: Signal<f32>,
    /// Cutaway mode toggle: when `true`, slices only frozen housing parts while keeping moving internals intact.
    pub cut_housing_toggle: Signal<bool>,
    /// Toggle to hide terminal surface Hydrogen passivants for uncluttered crystallographic inspection.
    pub hide_h_toggle: Signal<bool>,
    /// Toggle to show/hide the 3D cutaway plane boundary wireframe overlay while slicing.
    pub show_cutaway_frame_toggle: Signal<bool>,
    /// Active kinematic mate scalar slider value.
    pub mate_val: Signal<f32>,
    /// Active trajectory playback frame slider value.
    pub traj_frame_sig: Signal<f32>,
    /// Inspector numeric inputs (synced from `state.params` without rebuilding during edits).
    pub num_outer_r: NumberInputState,
    /// Inspector bore radius / inner CNT index.
    pub num_bore_r: NumberInputState,
    /// Inspector axial length / span.
    pub num_length: NumberInputState,
    /// Inspector CNT chiral index `n`.
    pub num_cnt_n: NumberInputState,
    /// Stewart Platform 6-DOF end-effector X offset (`Å`).
    pub num_pose_tx: NumberInputState,
    /// Stewart Platform 6-DOF end-effector Y offset (`Å`).
    pub num_pose_ty: NumberInputState,
    /// Stewart Platform 6-DOF end-effector Z offset (`Å`).
    pub num_pose_tz: NumberInputState,
    /// Stewart Platform 6-DOF end-effector Roll (`°`).
    pub num_pose_rx: NumberInputState,
    /// Stewart Platform 6-DOF end-effector Pitch (`°`).
    pub num_pose_ry: NumberInputState,
    /// Stewart Platform 6-DOF end-effector Yaw (`°`).
    pub num_pose_rz: NumberInputState,
    /// Surface reconstruction toggle signal.
    pub recon_toggle: Signal<bool>,
    /// Heteroatomic bearing Oxygen exterior stripes toggle.
    pub o_stripes_toggle: Signal<bool>,
    /// Heteroatomic bearing Silicon outer tension bands toggle.
    pub si_shell_toggle: Signal<bool>,
    /// Passivation species selector (`0` = Hydrogen, `1` = Fluorine, `2` = Bare active site).
    pub passivant_select: SelectState,
    /// Inspector force model selector (`0` = UFF Baseline, `1` = Two-Scale Δ-NN (AIREBO), `2` = Two-Scale Δ-NN (DFT 9-Elem), `3` = Custom Δ-NN).
    pub force_model_select: SelectState,
    /// Live Inspector toggle enabling or disabling the compact neural FIRE warm-starter.
    pub fire_warmstart_toggle: Signal<bool>,
    /// Direct atomic edit element transmutation selector (indexed by `Element::ALL`).
    pub transmute_select: SelectState,
    /// Direct atomic edit functional group attachment selector (indexed by `FunctionalGroup::ALL`).
    pub group_select: SelectState,
    /// Nanomechanics Motif Palette selector (indexed by `NanomechMotif::ALL`).
    pub motif_select: SelectState,
    /// Nanomechanics Motif Palette axial twist angle input (`0°..=360°`).
    pub motif_twist_input: NumberInputState,
    /// Active kinematic mate selector when an assembly has multiple movable mates.
    pub mate_select: SelectState,
    /// Visual CAD primitive selector (`VisualPartTemplate::ALL`).
    pub cad_part_template_select: SelectState,
    /// Visual CAD CSG boolean operation selector (`0` = Concentric Bore, `1` = (111) Cut, `2` = Polar Holes, `3` = Flange).
    pub cad_boolean_select: SelectState,
    /// Visual CAD crystal motif selector (`0` = Cubic Diamond, `1` = Silicon, `2` = 3C-SiC, `3` = Lonsdaleite).
    pub cad_motif_select: SelectState,
    /// Visual CAD per-part passivant selector (`0` = H, `1` = F, `2` = Cl, `3` = Bare).
    pub cad_part_passivant_select: SelectState,
    /// Click-to-Mate reference part selector (`0` = Ground, `1..` = other assembly parts).
    pub mate_ref_part_select: SelectState,
    /// Click-to-Mate joint kind selector (`VisualMateKind::ALL`).
    pub mate_kind_select: SelectState,
    /// Click-to-Mate axis selector (`0` = +Z, `1` = +X, `2` = +Y).
    pub mate_axis_select: SelectState,
    /// Click-to-Mate target clearance (`Å`, default `3.4`).
    pub mate_clearance_input: NumberInputState,
    /// Click-to-Mate contextual parameter (`gear_ratio`, `screw_pitch`, or `stroke_limit`).
    pub mate_param_input: NumberInputState,
    /// Parameterized CSG boolean primary dimension (`bore R` / `plane offset` / `hole count` / `flange R`).
    pub cad_bool_param: NumberInputState,
    /// New Nanomechanical Machine starter wizard modal visibility.
    pub new_machine_open: Signal<bool>,
    /// Selected starter index inside the New Machine wizard.
    pub new_machine_template: Signal<usize>,
    /// Optional custom machine name inside the New Machine wizard.
    pub new_machine_name: TextFieldState,
    /// Scroll controller for the New Machine wizard modal.
    pub new_machine_scroll: ScrollController,
    /// Selected-part editable geometry dimension slots (`A..D`).
    pub part_dim_a: NumberInputState,
    /// Selected-part editable geometry dimension B.
    pub part_dim_b: NumberInputState,
    /// Selected-part editable geometry dimension C.
    pub part_dim_c: NumberInputState,
    /// Selected-part editable geometry dimension D.
    pub part_dim_d: NumberInputState,
    /// Selected-part world translation X (`Å`).
    pub part_tx: NumberInputState,
    /// Selected-part world translation Y (`Å`).
    pub part_ty: NumberInputState,
    /// Selected-part world translation Z (`Å`).
    pub part_tz: NumberInputState,
    /// Selected-part Euler rotation Rx (`°`).
    pub part_rx: NumberInputState,
    /// Selected-part Euler rotation Ry (`°`).
    pub part_ry: NumberInputState,
    /// Selected-part Euler rotation Rz (`°`).
    pub part_rz: NumberInputState,
    /// Selected-part crystallographic Z-axis alignment (`0` = `(001)`, `1` = `(110)`, `2` = `(111)`).
    pub part_miller_select: SelectState,
    /// Selected-part polar repeat count (`1` = none, `2..12` = polar array).
    pub part_polar_count: NumberInputState,
    /// Last synced `(part_idx, recipe_rev)` pair to avoid clobbering active typing.
    pub synced_part_key: Rc<RefCell<Option<(usize, u64)>>>,
    /// Wave 3 surface chemistry zone selector (`Inner Bore`, `Outer Rim`, `Top Cap`, `Bottom Cap`).
    pub chem_zone_select: SelectState,
    /// Wave 3 surface chemistry zone threshold (`Å`).
    pub chem_zone_value: NumberInputState,
    /// Wave 3 region passivation species selector (`F`, `Cl`, `H`, `Bare`).
    pub chem_passivant_select: SelectState,
    /// Wave 3 heteroatomic doping preset selector.
    pub chem_doping_select: SelectState,
    /// Wave 3 covalent weld partner part selector.
    pub chem_weld_part_select: SelectState,
    /// Wave 3 covalent weld `SmoothUnion` fillet radius (`Å`).
    pub chem_weld_fillet: NumberInputState,
    /// Wave 3 parametric clearance link partner part selector.
    pub chem_link_part_select: SelectState,
    /// Wave 3 parametric clearance link target gap (`Å`).
    pub chem_link_gap: NumberInputState,
    /// Collapsible Inspector accordion state: Selected Part Properties.
    pub sec_part_props_open: Signal<bool>,
    /// Collapsible Inspector accordion state: Click-to-Mate.
    pub sec_mate_open: Signal<bool>,
    /// Collapsible Inspector accordion state: Surface Chemistry, Welding & Scaling.
    pub sec_chemistry_open: Signal<bool>,
    /// Collapsible Inspector accordion state: Cutaway Planes.
    pub sec_cutaway_open: Signal<bool>,
    /// Universal `⌘K` Command Palette modal visibility.
    pub cmd_palette_open: Signal<bool>,
    /// Command Palette live fuzzy search input state.
    pub cmd_palette_query: TextFieldState,
    /// Highlighted row index inside the Command Palette list.
    pub cmd_palette_idx: Signal<usize>,
    /// Scroll controller for the Command Palette results list.
    pub cmd_palette_scroll: ScrollController,
    /// Whether the unified right-click part context menu overlay is currently open.
    pub part_context_menu_open: Signal<bool>,
    /// Target `part_id` for the unified part context menu overlay.
    pub part_context_menu_part: Signal<Option<u16>>,
    /// Window logical `(x, y)` anchor coordinates for the unified part context menu overlay.
    pub part_context_menu_pos: Signal<(f32, f32)>,
    /// Floating Guided Nanomachine Build Playbook visibility.
    pub playbook_open: Signal<bool>,
    /// Design Sweep parameter selector dropdown.
    pub sweep_param_select: SelectState,
    /// Last parameter name seeded into `sweep_min_input`/`sweep_max_input`.
    pub sweep_last_param: Rc<RefCell<Option<String>>>,
    /// Design Sweep minimum value input.
    pub sweep_min_input: NumberInputState,
    /// Design Sweep maximum value input.
    pub sweep_max_input: NumberInputState,
    /// Design Sweep sample count (`3..=11`).
    pub sweep_steps_input: NumberInputState,
    /// Scroll controller for Design Sweep table.
    pub sweep_scroll: ScrollController,
    /// When `true`, clicking atoms appends them to the 3D caliper without holding `Shift`.
    pub caliper_mode: Signal<bool>,
    /// Active OS file drag-and-drop hover filename (`Some(filename)` while dragging a file over the window).
    pub file_drop_hover: Signal<Option<String>>,
    /// Toast notification host.
    pub toasts: ToastHost,
}

impl WorkbenchUi {
    /// Initializes all UI signals synchronized with the default Heteroatomic Bearing preset.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_preferences(UserPreferences::default())
    }

    /// Initializes all UI signals synchronized with persisted [`UserPreferences`].
    ///
    /// Uses factory-default keybindings with disk persistence disabled so unit and headless
    /// tests never read or modify the host user's `keybindings.json`.
    #[must_use]
    pub fn new_with_preferences(prefs: UserPreferences) -> Self {
        Self::new_with_preferences_and_actions(prefs, crate::keybindings::default_registry(), false)
    }

    /// Initializes all UI signals synchronized with persisted [`UserPreferences`] and a
    /// shared [`lumina_ui::ActionRegistry`].
    #[must_use]
    pub fn new_with_preferences_and_actions(
        prefs: UserPreferences,
        actions: lumina_ui::ActionRegistry,
        persist_keybindings: bool,
    ) -> Self {
        let prefs = prefs.sanitized();
        let hetero = eutactic_cad::HeteroatomicBearingParams::default();
        let draft = ExportDraft::default();
        let unit_idx = usize::from(prefs.length_unit == LengthUnit::Angstroms);
        let seed_accent = prefs
            .accent_color
            .as_deref()
            .and_then(parse_hex_color)
            .unwrap_or(DEFAULT_ACCENT_COLOR);
        let recipe_editor =
            CodeEditorState::new(eutactic_cad::RecipeTemplate::SleeveBearing.toml_source());
        install_toml_highlighter(&recipe_editor);
        Self(Rc::new(WorkbenchUiInner {
            dark_mode: Signal::new(prefs.dark_mode),
            workbench_mode: Signal::new(WorkbenchMode::Design),
            drawer_open: Signal::new(false),
            drawer_height: Signal::new(236.0_f32),
            drawer_tab: Signal::new(0),
            recipe_editor,
            recipe_template_select: SelectState::new(Some(0)),
            recipe_editor_status: Signal::new(RecipeCompileStatus::Idle),
            export_open: Signal::new(false),
            export_tab: Signal::new(0),
            dfm_filter: Signal::new(0),
            studio_open: Signal::new(false),
            studio_mode_select: SelectState::new(Some(0)),
            studio_format_select: SelectState::new(Some(0)),
            studio_res_select: SelectState::new(Some(1)),
            studio_spp_input: NumberInputState::new(if prefs.pathtrace_denoiser {
                16.0
            } else {
                32.0
            }),
            studio_frames_input: NumberInputState::new(48.0),
            studio_fps_input: NumberInputState::new(24.0),
            studio_orbit_input: NumberInputState::new(0.0),
            studio_burn_clock: Signal::new(true),
            studio_denoise_toggle: Signal::new(prefs.pathtrace_denoiser),
            capture_progress: Signal::new(None),
            prefs_open: Signal::new(false),
            prefs_tab: Signal::new(0),
            shortcuts_open: Signal::new(false),
            shortcuts: crate::shortcuts_dialog::ShortcutsDialogState::new(
                actions.clone(),
                persist_keybindings,
            ),
            actions,
            prefs_theme_select: SelectState::new(Some(prefs.theme.to_index())),
            prefs_custom_theme_path: Signal::new(
                prefs.theme.custom_file_path().unwrap_or("").to_owned(),
            ),
            prefs_custom_theme_source: Signal::new(None),
            prefs_theme_error: Signal::new(None),
            prefs_dark_toggle: Signal::new(prefs.dark_mode),
            prefs_ui_size_select: SelectState::new(Some(prefs.ui_size.index())),
            ui_size: Signal::new(prefs.ui_size),
            prefs_accent_enabled: Signal::new(prefs.accent_color.is_some()),
            prefs_accent_swatch: ColorSwatchState::new(seed_accent),
            prefs_unit_select: SelectState::new(Some(unit_idx)),
            prefs_style_select: SelectState::new(Some(prefs.default_render_style as usize)),
            prefs_force_select: SelectState::new(Some(prefs.default_force_model.index())),
            prefs_fire_warmstart_toggle: Signal::new(prefs.use_neural_fire_warmstart),
            prefs_reactive_select: SelectState::new(Some(
                prefs.default_reactive_backend.live_index(),
            )),
            prefs_gizmo_select: SelectState::new(Some(prefs.mate_gizmo_mode.index())),
            prefs_fps_limit_select: SelectState::new(Some(prefs.frame_rate_limit.index())),
            prefs_cut_frame_toggle: Signal::new(prefs.show_cutaway_frame),
            prefs_hide_h_toggle: Signal::new(prefs.hide_hydrogens),
            prefs_cut_housing_toggle: Signal::new(prefs.cut_housing_only),
            prefs_denoise_toggle: Signal::new(prefs.pathtrace_denoiser),
            prefs_cavity_ao_select: SelectState::new(Some(prefs.cavity_ao_mode.index())),
            prefs_polar_charge_select: SelectState::new(Some(prefs.polar_charge_mode.index())),
            inspector_polar_charge_select: SelectState::new(Some(prefs.polar_charge_mode.index())),
            prefs_profile_select: SelectState::new(Some(prefs.workspace_profile.index())),
            workspace_profile: Signal::new(prefs.workspace_profile),
            length_unit: Signal::new(prefs.length_unit),
            simple_auto_h_toggle: Signal::new(true),
            simple_auto_relax_toggle: Signal::new(true),
            shape_width_x: NumberInputState::new(12.0),
            shape_depth_y: NumberInputState::new(12.0),
            shape_height_z: NumberInputState::new(9.0),
            shape_center_x: NumberInputState::new(0.0),
            shape_center_y: NumberInputState::new(0.0),
            shape_center_z: NumberInputState::new(0.0),
            shape_wall_thickness: NumberInputState::new(3.5),
            shape_motif_select: SelectState::new(Some(0)),
            shape_passivant_select: SelectState::new(Some(0)),
            shortcuts_scroll: ScrollController::new(0.0, 0.0),
            prefs_scroll: ScrollController::new(0.0, 0.0),
            prefs_neural_scroll: ScrollController::new(0.0, 0.0),
            scene_rev: Signal::new(0),
            hud_rev: Signal::new(0),
            fps_rev: Signal::new(0),
            view_span_rev: Signal::new(0),
            preset_select: SelectState::new(Some(0)),
            style_select: SelectState::new(Some(prefs.default_render_style as usize)),
            lens_select: SelectState::new(Some(0)),
            dfm_tooltip_select: SelectState::new(Some(0)),
            dfm_mode_select: SelectState::new(Some(0)),
            reactive_scenario_select: SelectState::new(Some(0)),
            reactive_arm_select: SelectState::new(Some(0)),
            reactive_backend_select: SelectState::new(Some(prefs.default_reactive_backend.index())),
            mechanosynth_op_select: SelectState::new(Some(0)),
            mechanosynth_stiffness_select: SelectState::new(Some(0)),
            mechanosynth_backend_select: SelectState::new(Some(
                prefs.default_reactive_backend.live_index(),
            )),
            machine_temp_select: SelectState::new(Some(0)),
            machine_drive_select: SelectState::new(Some(2)),
            factory_target_select: SelectState::new(Some(0)),
            factory_stiffness_select: SelectState::new(Some(0)),
            factory_speed_select: SelectState::new(Some(1)),
            dynamic_bonds_toggle: Signal::new(true),
            mlip_url_state: TextFieldState::new("http://127.0.0.1:8765/evaluate"),
            recipe_watch_toggle: Signal::new(true),
            recipe_param_inputs: Rc::new(RefCell::new(BTreeMap::new())),
            export_pot_select: SelectState::new(Some(draft.potential_idx)),
            export_temp_input: NumberInputState::new(draft.temperature_k),
            export_steps_input: NumberInputState::new(draft.steps),
            export_part_groups_toggle: Signal::new(draft.include_part_groups),
            export_actuation_input: NumberInputState::new(draft.actuation_steps),
            export_actuation_period_input: NumberInputState::new(draft.actuation_period_ps),
            export_dump_dcd_toggle: Signal::new(draft.dump_dcd),
            export_scroll: ScrollController::new(0.0, 0.0),
            roundtrip_open: Signal::new(false),
            roundtrip_scroll: ScrollController::new(0.0, 0.0),
            left_split: Signal::new(0.18),
            right_split: Signal::new(0.75),
            left_scroll: ScrollController::new(0.0, 0.0),
            inspector_scroll: ScrollController::new(0.0, 0.0),
            drc_scroll: ScrollController::new(0.0, 0.0),
            drc_show_all_warnings: Signal::new(false),
            dfm_scroll: ScrollController::new(0.0, 0.0),
            reactive_scroll: ScrollController::new(0.0, 0.0),
            mechanosynth_scroll: ScrollController::new(0.0, 0.0),
            machine_scroll: ScrollController::new(0.0, 0.0),
            machine_joints_scroll: ScrollController::new(0.0, 0.0),
            factory_scroll: ScrollController::new(0.0, 0.0),
            slice_x: Signal::new(1.0),
            slice_y: Signal::new(1.0),
            slice_z: Signal::new(1.0),
            cut_housing_toggle: Signal::new(prefs.cut_housing_only),
            hide_h_toggle: Signal::new(prefs.hide_hydrogens),
            show_cutaway_frame_toggle: Signal::new(prefs.show_cutaway_frame),
            mate_val: Signal::new(0.0),
            traj_frame_sig: Signal::new(0.0),
            num_outer_r: NumberInputState::new(
                prefs
                    .length_unit
                    .from_angstrom_f32(hetero.outer_radius_angstrom),
            ),
            num_bore_r: NumberInputState::new(
                prefs
                    .length_unit
                    .from_angstrom_f32(hetero.bore_radius_angstrom),
            ),
            num_length: NumberInputState::new(
                prefs
                    .length_unit
                    .from_angstrom_f32(hetero.housing_length_angstrom),
            ),
            num_cnt_n: NumberInputState::new(10.0),
            num_pose_tx: NumberInputState::new(0.0),
            num_pose_ty: NumberInputState::new(0.0),
            num_pose_tz: NumberInputState::new(0.0),
            num_pose_rx: NumberInputState::new(0.0),
            num_pose_ry: NumberInputState::new(0.0),
            num_pose_rz: NumberInputState::new(0.0),
            recon_toggle: Signal::new(true),
            o_stripes_toggle: Signal::new(hetero.oxygen_stripes),
            si_shell_toggle: Signal::new(hetero.silicon_shell),
            passivant_select: SelectState::new(Some(0)),
            force_model_select: SelectState::new(Some(prefs.default_force_model.index())),
            fire_warmstart_toggle: Signal::new(prefs.use_neural_fire_warmstart),
            transmute_select: SelectState::new(Some(0)),
            group_select: SelectState::new(Some(0)),
            motif_select: SelectState::new(Some(0)),
            motif_twist_input: NumberInputState::new(0.0),
            mate_select: SelectState::new(Some(0)),
            cad_part_template_select: SelectState::new(Some(0)),
            cad_boolean_select: SelectState::new(Some(0)),
            cad_motif_select: SelectState::new(Some(0)),
            cad_part_passivant_select: SelectState::new(Some(0)),
            mate_ref_part_select: SelectState::new(Some(0)),
            mate_kind_select: SelectState::new(Some(0)),
            mate_axis_select: SelectState::new(Some(0)),
            mate_clearance_input: NumberInputState::new(prefs.length_unit.from_angstrom_f32(3.4)),
            mate_param_input: NumberInputState::new(-1.0),
            cad_bool_param: NumberInputState::new(prefs.length_unit.from_angstrom_f32(4.5)),
            new_machine_open: Signal::new(false),
            new_machine_template: Signal::new(1),
            new_machine_name: TextFieldState::new(""),
            new_machine_scroll: ScrollController::new(0.0, 0.0),
            part_dim_a: NumberInputState::new(prefs.length_unit.from_angstrom_f32(7.5)),
            part_dim_b: NumberInputState::new(prefs.length_unit.from_angstrom_f32(18.0)),
            part_dim_c: NumberInputState::new(prefs.length_unit.from_angstrom_f32(24.0)),
            part_dim_d: NumberInputState::new(prefs.length_unit.from_angstrom_f32(9.0)),
            part_tx: NumberInputState::new(0.0),
            part_ty: NumberInputState::new(0.0),
            part_tz: NumberInputState::new(0.0),
            part_rx: NumberInputState::new(0.0),
            part_ry: NumberInputState::new(0.0),
            part_rz: NumberInputState::new(0.0),
            part_miller_select: SelectState::new(Some(0)),
            part_polar_count: NumberInputState::new(1.0),
            synced_part_key: Rc::new(RefCell::new(None)),
            chem_zone_select: SelectState::new(Some(0)),
            chem_zone_value: NumberInputState::new(prefs.length_unit.from_angstrom_f32(12.5)),
            chem_passivant_select: SelectState::new(Some(0)),
            chem_doping_select: SelectState::new(Some(0)),
            chem_weld_part_select: SelectState::new(Some(0)),
            chem_weld_fillet: NumberInputState::new(prefs.length_unit.from_angstrom_f32(2.0)),
            chem_link_part_select: SelectState::new(Some(0)),
            chem_link_gap: NumberInputState::new(prefs.length_unit.from_angstrom_f32(3.4)),
            sec_part_props_open: Signal::new(true),
            sec_mate_open: Signal::new(false),
            sec_chemistry_open: Signal::new(false),
            sec_cutaway_open: Signal::new(false),
            cmd_palette_open: Signal::new(false),
            cmd_palette_query: TextFieldState::new(""),
            cmd_palette_idx: Signal::new(0),
            cmd_palette_scroll: ScrollController::new(0.0, 0.0),
            part_context_menu_open: Signal::new(false),
            part_context_menu_part: Signal::new(None),
            part_context_menu_pos: Signal::new((0.0, 0.0)),
            playbook_open: Signal::new(false),
            sweep_param_select: SelectState::new(Some(0)),
            sweep_last_param: Rc::new(RefCell::new(None)),
            sweep_min_input: NumberInputState::new(9.5),
            sweep_max_input: NumberInputState::new(14.5),
            sweep_steps_input: NumberInputState::new(5.0),
            sweep_scroll: ScrollController::new(0.0, 0.0),
            caliper_mode: Signal::new(false),
            file_drop_hover: Signal::new(None),
            toasts: ToastHost::new(),
        }))
    }

    /// Synchronizes the live 3D Surface Chemistry zone preview wireframe from current UI controls.
    pub fn sync_chemistry_preview(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let open = self.sec_chemistry_open.get_untracked();
        let z_idx = self
            .chem_zone_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        let unit = self.length_unit.get_untracked();
        let z_val = unit.to_angstrom_f64(self.chem_zone_value.get_untracked());
        state
            .borrow_mut()
            .sync_chemistry_zone_preview(open, z_idx, z_val);
    }

    /// Opens the unified part context menu for `part_id` at window logical coordinates `(x, y)`.
    pub fn open_part_context_menu(&self, part_id: u16, x: f32, y: f32) {
        self.part_context_menu_part.set(Some(part_id));
        self.part_context_menu_pos.set((x, y));
        self.part_context_menu_open.set(true);
    }

    /// Dismisses the unified part context menu if currently open.
    pub fn close_part_context_menu(&self) {
        self.part_context_menu_open.set(false);
        self.part_context_menu_part.set(None);
    }

    /// Returns whether the unified part context menu is currently visible.
    #[must_use]
    pub fn is_part_context_menu_open(&self) -> bool {
        self.part_context_menu_open.get_untracked()
    }

    /// Opens the universal `⌘K` Command Palette with a fresh query.
    pub fn open_command_palette(&self) {
        self.close_part_context_menu();
        self.cmd_palette_query.set("");
        self.cmd_palette_idx.set(0);
        self.cmd_palette_open.set(true);
    }

    /// Opens the Studio Still (`F9`) & Turntable Capture modal.
    pub fn open_studio_capture_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        self.close_part_context_menu();
        if self.export_open.get_untracked() {
            self.cancel_export_dialog(state);
        }
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.shortcuts_open.set(false);
        self.new_machine_open.set(false);
        self.roundtrip_open.set(false);
        self.cmd_palette_open.set(false);
        self.studio_open.set(true);
    }

    /// Returns `true` when any modal dialog is currently open.
    #[must_use]
    pub fn any_modal_open(&self) -> bool {
        self.export_open.get_untracked()
            || self.studio_open.get_untracked()
            || self.prefs_open.get_untracked()
            || self.shortcuts_open.get_untracked()
            || self.new_machine_open.get_untracked()
            || self.roundtrip_open.get_untracked()
            || self.cmd_palette_open.get_untracked()
    }

    /// Prompts for an external LAMMPS/SAMSON relaxed structure and opens the verification modal.
    pub fn compare_relaxed_structure_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_relaxed_structure_file(move |result| match result {
            Ok((name, text)) => {
                let res = state
                    .borrow_mut()
                    .compare_relaxed_structure_text(&text, &name);
                match res {
                    Ok(_) => {
                        if ui.export_open.get_untracked() {
                            ui.cancel_export_dialog(&state);
                        }
                        if ui.prefs_open.get_untracked() {
                            ui.cancel_preferences_dialog(&state);
                        }
                        ui.shortcuts_open.set(false);
                        ui.new_machine_open.set(false);
                        ui.roundtrip_open.set(true);
                        ui.bump_scene();
                    }
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Opens the New Nanomechanical Machine starter wizard (`File → New Machine…`, `⌘N`).
    pub fn open_new_machine_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.export_open.get_untracked() {
            self.cancel_export_dialog(state);
        }
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.shortcuts_open.set(false);
        self.new_machine_name.set("");
        self.new_machine_open.set(true);
    }

    /// Synchronizes Selected-Part Inspector `NumberInputState` controls from the active recipe.
    pub fn sync_selected_part_inputs(&self, state: &WorkbenchState) {
        let sel_pid = state
            .selected_part
            .or_else(|| state.assembly.parts.first().map(|p| p.id))
            .unwrap_or(0);
        if let Some(ref rec) = state.active_recipe
            && let Some(snap) = recipe_inspect_part(rec, usize::from(sel_pid))
        {
            *self.synced_part_key.borrow_mut() = None;
            self.sync_part_inputs_from_snapshot(&snap, state.recipe_rev);
        }
    }

    /// Synchronizes Selected-Part Inspector inputs from `snap` when `(part_idx, recipe_rev)` changed.
    pub fn sync_part_inputs_from_snapshot(&self, snap: &PartInspectorSnapshot, recipe_rev: u64) {
        let key = (snap.part_idx, recipe_rev);
        if *self.synced_part_key.borrow() == Some(key) {
            return;
        }
        *self.synced_part_key.borrow_mut() = Some(key);
        let unit = self.length_unit.get_untracked();
        match &snap.geometry {
            EditablePartGeometry::CrystalCylinder { radius_a, length_a } => {
                self.part_dim_a.sync(unit.from_angstrom_f32(*radius_a));
                self.part_dim_b.sync(unit.from_angstrom_f32(*length_a));
            }
            EditablePartGeometry::CrystalTube {
                inner_radius_a,
                outer_radius_a,
                length_a,
            } => {
                self.part_dim_a
                    .sync(unit.from_angstrom_f32(*inner_radius_a));
                self.part_dim_b
                    .sync(unit.from_angstrom_f32(*outer_radius_a));
                self.part_dim_c.sync(unit.from_angstrom_f32(*length_a));
            }
            EditablePartGeometry::CrystalBox {
                size_x_a,
                size_y_a,
                size_z_a,
            } => {
                self.part_dim_a.sync(unit.from_angstrom_f32(*size_x_a));
                self.part_dim_b.sync(unit.from_angstrom_f32(*size_y_a));
                self.part_dim_c.sync(unit.from_angstrom_f32(*size_z_a));
            }
            EditablePartGeometry::CrystalCone {
                base_radius_a,
                top_radius_a,
                length_a,
            } => {
                self.part_dim_a.sync(unit.from_angstrom_f32(*base_radius_a));
                self.part_dim_b.sync(unit.from_angstrom_f32(*top_radius_a));
                self.part_dim_c.sync(unit.from_angstrom_f32(*length_a));
            }
            EditablePartGeometry::CrystalSphere { radius_a } => {
                self.part_dim_a.sync(unit.from_angstrom_f32(*radius_a));
            }
            EditablePartGeometry::CrystalGear {
                hub_radius_a,
                teeth,
                tooth_radius_a,
                thickness_a,
            } => {
                self.part_dim_a.sync(unit.from_angstrom_f32(*hub_radius_a));
                self.part_dim_b.sync(*teeth as f32);
                self.part_dim_c
                    .sync(unit.from_angstrom_f32(*tooth_radius_a));
                self.part_dim_d.sync(unit.from_angstrom_f32(*thickness_a));
            }
            EditablePartGeometry::Cnt {
                n,
                m,
                length_a,
                around_radius_a,
                target_clearance_a,
            } => {
                if let Some(ar) = around_radius_a {
                    self.part_dim_a.sync(unit.from_angstrom_f32(*ar));
                    self.part_dim_b
                        .sync(unit.from_angstrom_f32(*target_clearance_a));
                } else {
                    self.part_dim_a.sync(*n as f32);
                    self.part_dim_b.sync(*m as f32);
                }
                self.part_dim_c.sync(unit.from_angstrom_f32(*length_a));
            }
            EditablePartGeometry::Imported { .. } | EditablePartGeometry::CompoundCrystal => {}
        }
        self.part_tx
            .sync(unit.from_angstrom_f32(snap.translation_a[0]));
        self.part_ty
            .sync(unit.from_angstrom_f32(snap.translation_a[1]));
        self.part_tz
            .sync(unit.from_angstrom_f32(snap.translation_a[2]));
        self.part_rx.sync(snap.rotation_deg[0] as f32);
        self.part_ry.sync(snap.rotation_deg[1] as f32);
        self.part_rz.sync(snap.rotation_deg[2] as f32);
        let miller_idx = match snap.align_miller_to_z {
            Some([1, 1, 0]) => 1,
            Some([1, 1, 1]) => 2,
            _ => 0,
        };
        self.part_miller_select
            .selected_signal()
            .set(Some(miller_idx));
        self.part_polar_count.sync(snap.polar_repeat_count as f32);
    }

    /// Applies the selected theme, polarity, and optional accent color to `lumina-ui`'s
    /// global [`ThemeContext`](lumina_ui::theme::ThemeContext) and updates 3D viewport settings.
    pub fn apply_theme_preferences(
        &self,
        prefs: &UserPreferences,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let accent = prefs.accent_color.as_deref().and_then(parse_hex_color);
        let custom_source = self.prefs_custom_theme_source.get_untracked();
        let custom_ref = custom_source
            .as_ref()
            .map(|(name, src)| (name.as_str(), src.as_str()));
        let applied = crate::theme::apply_theme(
            &prefs.theme,
            prefs.dark_mode,
            prefs.ui_size,
            accent,
            custom_ref,
        );
        self.dark_mode.set(applied.is_dark);
        self.ui_size.set(prefs.ui_size);
        self.prefs_theme_error.set(applied.error);
        let mut st = state.borrow_mut();
        st.view.is_dark = applied.is_dark;
        st.view.clear_color = applied.clear_color;
        st.view.selection_accent = applied.selection_accent;
        st.gpu_dirty = true;
    }

    /// Syncs all workbench UI controls from a [`UserPreferences`] snapshot.
    pub fn sync_from_preferences(
        &self,
        prefs: &UserPreferences,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let prefs = prefs.clone().sanitized();
        self.apply_theme_preferences(&prefs, state);
        self.style_select
            .selected_signal()
            .set(Some(prefs.default_render_style as usize));
        self.force_model_select
            .selected_signal()
            .set(Some(prefs.default_force_model.index()));
        self.fire_warmstart_toggle
            .set(prefs.use_neural_fire_warmstart);
        self.reactive_backend_select
            .selected_signal()
            .set(Some(prefs.default_reactive_backend.index()));
        self.mechanosynth_backend_select
            .selected_signal()
            .set(Some(prefs.default_reactive_backend.live_index()));
        self.show_cutaway_frame_toggle.set(prefs.show_cutaway_frame);
        self.hide_h_toggle.set(prefs.hide_hydrogens);
        self.cut_housing_toggle.set(prefs.cut_housing_only);
        self.length_unit.set(prefs.length_unit);
        self.workspace_profile.set(prefs.workspace_profile);
        let cur_params = state.borrow().params;
        self.sync_inspector_from_params(cur_params);
        if prefs.workspace_profile.is_simple() {
            if self.workbench_mode.get_untracked() != WorkbenchMode::Design {
                self.set_workbench_mode(WorkbenchMode::Design, state);
            }
            self.drawer_open.set(false);
            let mut st = state.borrow_mut();
            st.machine_playing = false;
            st.traj_playing = false;
            st.factory_playing = false;
            st.reclaim_machine_sim();
            if !st.machine_part_transforms.is_empty() {
                st.machine_part_transforms = st
                    .assembly
                    .part_rigid_transforms()
                    .into_iter()
                    .map(eutactic_phys::rigid_to_mat4_f32)
                    .collect();
                st.machine_transforms_dirty = true;
            }
            if st.transform_gizmo_mode == TransformGizmoMode::Off {
                st.activate_transform_gizmo_mode(TransformGizmoMode::Draw);
            }
        }
        self.sync_prefs_draft_controls(&prefs);
    }

    /// Syncs the Preferences modal's draft controls from `prefs`.
    pub fn sync_prefs_draft_controls(&self, prefs: &UserPreferences) {
        let prefs = prefs.clone().sanitized();
        let unit_idx = usize::from(prefs.length_unit == LengthUnit::Angstroms);
        self.prefs_theme_select
            .selected_signal()
            .set(Some(prefs.theme.to_index()));
        self.prefs_custom_theme_path
            .set(prefs.theme.custom_file_path().unwrap_or("").to_owned());
        self.prefs_dark_toggle.set(prefs.dark_mode);
        self.prefs_ui_size_select
            .selected_signal()
            .set(Some(prefs.ui_size.index()));
        self.prefs_accent_enabled.set(prefs.accent_color.is_some());
        let seed_accent = prefs
            .accent_color
            .as_deref()
            .and_then(parse_hex_color)
            .unwrap_or(DEFAULT_ACCENT_COLOR);
        self.prefs_accent_swatch.seed(seed_accent);
        self.prefs_unit_select.selected_signal().set(Some(unit_idx));
        self.prefs_style_select
            .selected_signal()
            .set(Some(prefs.default_render_style as usize));
        self.prefs_force_select
            .selected_signal()
            .set(Some(prefs.default_force_model.index()));
        self.prefs_fire_warmstart_toggle
            .set(prefs.use_neural_fire_warmstart);
        self.prefs_reactive_select
            .selected_signal()
            .set(Some(prefs.default_reactive_backend.live_index()));
        self.prefs_gizmo_select
            .selected_signal()
            .set(Some(prefs.mate_gizmo_mode.index()));
        self.prefs_fps_limit_select
            .selected_signal()
            .set(Some(prefs.frame_rate_limit.index()));
        self.prefs_cut_frame_toggle.set(prefs.show_cutaway_frame);
        self.prefs_hide_h_toggle.set(prefs.hide_hydrogens);
        self.prefs_cut_housing_toggle.set(prefs.cut_housing_only);
        self.prefs_denoise_toggle.set(prefs.pathtrace_denoiser);
        self.studio_denoise_toggle.set(prefs.pathtrace_denoiser);
        self.prefs_cavity_ao_select
            .selected_signal()
            .set(Some(prefs.cavity_ao_mode.index()));
        self.prefs_polar_charge_select
            .selected_signal()
            .set(Some(prefs.polar_charge_mode.index()));
        self.inspector_polar_charge_select
            .selected_signal()
            .set(Some(prefs.polar_charge_mode.index()));
        self.prefs_profile_select
            .selected_signal()
            .set(Some(prefs.workspace_profile.index()));
    }

    /// Reads the current draft [`UserPreferences`] from the Preferences modal controls.
    #[must_use]
    pub fn draft_preferences(&self) -> UserPreferences {
        let theme_idx = self
            .prefs_theme_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        let custom_path = self.prefs_custom_theme_path.get_untracked();
        let theme = ThemeChoice::from_index(theme_idx, &custom_path);
        let accent_color = if self.prefs_accent_enabled.get_untracked() {
            Some(format_hex_color(self.prefs_accent_swatch.color()))
        } else {
            None
        };
        let unit = match self
            .prefs_unit_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0)
        {
            1 => LengthUnit::Angstroms,
            _ => LengthUnit::Nanometers,
        };
        let render_style = RenderStyle::from_index(
            self.prefs_style_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let force_model = ForceModelKind::from_index(
            self.prefs_force_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let gizmo_mode = MateGizmoMode::from_index(
            self.prefs_gizmo_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(1),
        );
        let workspace_profile = WorkspaceProfile::from_index(
            self.prefs_profile_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let frame_rate_limit = FrameRateLimit::from_index(
            self.prefs_fps_limit_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(FrameRateLimit::default().index()),
        );
        let ui_size = SizePreset::from_index(
            self.prefs_ui_size_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let cavity_ao_mode = crate::cavity_ao::CavityAoMode::from_index(
            self.prefs_cavity_ao_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let polar_charge_mode = eutactic_phys::PartialChargeMode::from_index(
            self.prefs_polar_charge_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0),
        );
        let reactive_backend = ReactiveBackendKind::from_live_index(
            self.prefs_reactive_select
                .selected_signal()
                .get_untracked()
                .unwrap_or_else(|| ReactiveBackendKind::default_for_build().live_index()),
        );
        UserPreferences {
            theme,
            accent_color,
            dark_mode: self.prefs_dark_toggle.get_untracked(),
            ui_size,
            length_unit: unit,
            default_render_style: render_style,
            default_force_model: force_model,
            use_neural_fire_warmstart: self.prefs_fire_warmstart_toggle.get_untracked(),
            default_reactive_backend: reactive_backend,
            mate_gizmo_mode: gizmo_mode,
            show_cutaway_frame: self.prefs_cut_frame_toggle.get_untracked(),
            hide_hydrogens: self.prefs_hide_h_toggle.get_untracked(),
            cut_housing_only: self.prefs_cut_housing_toggle.get_untracked(),
            workspace_profile,
            frame_rate_limit,
            pathtrace_denoiser: self.prefs_denoise_toggle.get_untracked(),
            cavity_ao_mode,
            polar_charge_mode,
        }
        .sanitized()
    }

    /// Live-previews the current Preferences modal theme/accent draft without persisting.
    pub fn preview_preferences_draft(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let draft = self.draft_preferences();
        self.apply_theme_preferences(&draft, state);
        self.bump_hud();
    }

    /// Opens a file picker to load a custom `.theme.toml` or `.theme.json` file and live-previews it.
    pub fn browse_custom_theme_file(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let st = Rc::clone(state);
        crate::platform_io::open_theme_file(move |result| match result {
            Ok((path_or_name, content)) => {
                ui.prefs_custom_theme_path.set(path_or_name.clone());
                ui.prefs_custom_theme_source
                    .set(Some((path_or_name, content)));
                ui.prefs_theme_select
                    .selected_signal()
                    .set(Some(ThemeChoice::CUSTOM_FILE_INDEX));
                ui.preview_preferences_draft(&st);
            }
            Err(err) => {
                ui.prefs_theme_error.set(Some(err));
            }
        });
    }

    /// Exports the currently active theme as a `.theme.toml` or `.theme.json` starter file.
    pub fn export_current_theme(&self) {
        let toml = match crate::theme::export_active_theme_text(false) {
            Ok(t) => t,
            Err(err) => {
                let _ = self.toasts.error(err);
                return;
            }
        };
        let json = match crate::theme::export_active_theme_text(true) {
            Ok(j) => j,
            Err(err) => {
                let _ = self.toasts.error(err);
                return;
            }
        };
        let ui = self.clone();
        crate::platform_io::save_theme_file(
            "eutactic.theme.toml",
            toml,
            json,
            move |res| match res {
                Ok(Some(name)) => {
                    let _ = ui.toasts.success(format!("Exported theme to {name}."));
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            },
        );
    }

    /// Opens the Preferences modal, capturing a snapshot for Cancel/Escape revert.
    pub fn open_preferences_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.export_open.get_untracked() {
            self.cancel_export_dialog(state);
        }
        self.shortcuts_open.set(false);
        let current = {
            let mut st = state.borrow_mut();
            let snap = st.preferences.clone();
            st.prefs_snapshot = Some(snap.clone());
            snap
        };
        self.sync_prefs_draft_controls(&current);
        self.prefs_tab.set(0);
        self.prefs_open.set(true);
    }

    /// Cancels the Preferences modal and restores the pre-open draft controls and theme.
    pub fn cancel_preferences_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let snap = state.borrow_mut().prefs_snapshot.take();
        if let Some(snap) = snap {
            self.sync_prefs_draft_controls(&snap);
            self.apply_theme_preferences(&snap, state);
        }
        self.prefs_open.set(false);
        self.bump_hud();
    }

    /// Commits the Preferences draft to live state and persists to disk.
    pub fn save_preferences_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let next = self.draft_preferences();
        {
            let mut st = state.borrow_mut();
            st.prefs_snapshot = None;
            st.apply_preferences(next.clone(), true);
        }
        self.sync_from_preferences(&next, state);
        self.prefs_open.set(false);
        let _ = self.toasts.success("Preferences saved.");
        self.bump_fps();
        self.bump_scene();
    }

    /// Resets the Preferences modal draft controls to factory defaults and live-previews (reversible with Cancel).
    pub fn reset_preferences_draft(&self, state: &Rc<RefCell<WorkbenchState>>) {
        self.prefs_custom_theme_source.set(None);
        self.prefs_theme_error.set(None);
        self.sync_prefs_draft_controls(&UserPreferences::default());
        self.preview_preferences_draft(state);
    }

    /// Switches all six local neural-model draft controls in Preferences to their classical/off
    /// fallbacks without modifying theme or viewport settings (reversible with Cancel).
    pub fn disable_all_neural_preferences_draft(&self) {
        self.prefs_force_select
            .selected_signal()
            .set(Some(ForceModelKind::UffBaseline.index()));
        self.prefs_fire_warmstart_toggle.set(false);
        self.prefs_polar_charge_select
            .selected_signal()
            .set(Some(eutactic_phys::PartialChargeMode::Gasteiger.index()));
        self.prefs_reactive_select.selected_signal().set(Some(
            eutactic_phys::ReactiveBackendKind::LammpsAirebo.live_index(),
        ));
        self.prefs_cavity_ao_select
            .selected_signal()
            .set(Some(crate::cavity_ao::CavityAoMode::ClassicCpu.index()));
        self.prefs_denoise_toggle.set(false);
    }

    /// Restores all six local neural-model draft controls in Preferences to their recommended
    /// factory defaults without modifying theme or viewport settings (reversible with Cancel).
    pub fn restore_neural_preferences_draft(&self) {
        let def = UserPreferences::default();
        self.prefs_force_select
            .selected_signal()
            .set(Some(def.default_force_model.index()));
        self.prefs_fire_warmstart_toggle
            .set(def.use_neural_fire_warmstart);
        self.prefs_polar_charge_select
            .selected_signal()
            .set(Some(def.polar_charge_mode.index()));
        self.prefs_reactive_select
            .selected_signal()
            .set(Some(def.default_reactive_backend.live_index()));
        self.prefs_cavity_ao_select
            .selected_signal()
            .set(Some(def.cavity_ao_mode.index()));
        self.prefs_denoise_toggle.set(def.pathtrace_denoiser);
    }

    /// Opens or toggles the interactive Keyboard Shortcuts modal.
    pub fn toggle_shortcuts_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.shortcuts_open.get_untracked() {
            self.shortcuts.close(&self.shortcuts_open);
            return;
        }
        if self.export_open.get_untracked() {
            self.cancel_export_dialog(state);
        }
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.shortcuts.open(&self.shortcuts_open);
    }

    /// Bumps the reactive scene revision signal.
    pub fn bump_scene(&self) {
        self.scene_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps the lightweight live-telemetry HUD revision signal.
    pub fn bump_hud(&self) {
        self.hud_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps only the status-bar FPS label without rebuilding surrounding chrome or tooltips.
    pub fn bump_fps(&self) {
        self.fps_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps only the status-bar viewport scale readout (`View … nm/Å`) without rebuilding sidebars.
    pub fn bump_view_span(&self) {
        self.view_span_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Sets dark/light appearance, updates `lumina-ui` theme context, and persists.
    pub fn set_dark_mode(&self, enabled: bool, state: &Rc<RefCell<WorkbenchState>>) {
        let next_prefs = {
            let mut st = state.borrow_mut();
            st.preferences.dark_mode = enabled;
            st.save_preferences_if_enabled();
            st.preferences.clone()
        };
        self.apply_theme_preferences(&next_prefs, state);
        self.bump_scene();
    }

    /// Toggles dark/light appearance and updates `lumina-ui` theme context.
    pub fn toggle_theme(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let supports_dark = state.borrow().preferences.theme.supports_dark_mode();
        if !supports_dark {
            let _ = self.toasts.info(
                "The active theme has a fixed appearance — switch to a light/dark theme in Preferences to toggle.",
            );
            return;
        }
        let next = !self.dark_mode.get_untracked();
        self.set_dark_mode(next, state);
    }

    /// Applies and persists a global UI magnification [`SizePreset`].
    pub fn set_ui_size(&self, size: SizePreset, state: &Rc<RefCell<WorkbenchState>>) {
        let next_prefs = {
            let mut st = state.borrow_mut();
            if st.preferences.ui_size == size {
                return;
            }
            st.preferences.ui_size = size;
            st.save_preferences_if_enabled();
            st.preferences.clone()
        };
        self.prefs_ui_size_select
            .selected_signal()
            .set(Some(size.index()));
        self.apply_theme_preferences(&next_prefs, state);
        self.bump_scene();
        let _ = self.toasts.info(format!(
            "UI size: {} ({}%)",
            size.display_name(),
            size.percent()
        ));
    }

    /// Steps UI magnification up one tier (saturates at [`SizePreset::ExtraLarge`]).
    pub fn increase_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        let next = current.next();
        if next != current {
            self.set_ui_size(next, state);
        }
    }

    /// Steps UI magnification down one tier (saturates at [`SizePreset::Compact`]).
    pub fn decrease_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        let prev = current.prev();
        if prev != current {
            self.set_ui_size(prev, state);
        }
    }

    /// Resets UI magnification to [`SizePreset::Compact`] (`100%`).
    pub fn reset_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        if current != SizePreset::Compact {
            self.set_ui_size(SizePreset::Compact, state);
        }
    }

    /// Cycles UI magnification through all four presets (`Compact → Default → Large → Extra Large → Compact`).
    pub fn cycle_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let next = self.ui_size.get_untracked().cycle();
        self.set_ui_size(next, state);
    }

    /// Sets the active length display unit (`nm` or `Å`) and persists the preference.
    pub fn set_length_unit(&self, unit: LengthUnit, state: &Rc<RefCell<WorkbenchState>>) {
        let prev_unit = self.length_unit.get_untracked();
        self.length_unit.set(unit);
        let (params, rec_opt) = {
            let mut st = state.borrow_mut();
            st.length_unit = unit;
            st.preferences.length_unit = unit;
            st.save_preferences_if_enabled();
            (st.params, st.active_recipe.clone())
        };
        self.sync_inspector_from_params(params);
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
        }
        self.sync_selected_part_inputs(&state.borrow());
        if prev_unit != unit {
            let rescale = |input: &NumberInputState| {
                let canonical_a = prev_unit.to_angstrom_f64(input.get_untracked());
                input.sync(unit.from_angstrom_f32(canonical_a));
            };
            rescale(&self.chem_zone_value);
            rescale(&self.chem_weld_fillet);
            rescale(&self.chem_link_gap);
            rescale(&self.mate_clearance_input);
            rescale(&self.cad_bool_param);
            let mate_kind = self
                .mate_kind_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0);
            if matches!(mate_kind, 1 | 2) {
                rescale(&self.mate_param_input);
            }
            *self.sweep_last_param.borrow_mut() = None;
        }
        self.bump_scene();
    }

    /// Synchronizes inspector numeric inputs with the active preset parameters in the active display unit.
    pub fn sync_inspector_from_params(&self, params: PresetParams) {
        let u = self.length_unit.get_untracked();
        match params {
            PresetParams::HeteroatomicBearing(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.outer_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.housing_length_angstrom));
                self.o_stripes_toggle.set(p.oxygen_stripes);
                self.si_shell_toggle.set(p.silicon_shell);
            }
            PresetParams::SleeveBearing(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.outer_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.housing_length_angstrom));
                self.num_cnt_n.sync(p.shaft_cnt_n as f32);
                self.recon_toggle.set(p.reconstruct_100_dimers);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::TelescopingStrut(p) => {
                self.num_outer_r.sync(p.outer_cnt_n as f32);
                self.num_bore_r.sync(p.inner_cnt_n as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.sleeve_length_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::StewartArm(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.base_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.platform_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.arm_height_angstrom));
                self.num_pose_tx
                    .sync(u.from_angstrom_f32(p.pose.tx_angstrom));
                self.num_pose_ty
                    .sync(u.from_angstrom_f32(p.pose.ty_angstrom));
                self.num_pose_tz
                    .sync(u.from_angstrom_f32(p.pose.tz_angstrom));
                self.num_pose_rx.sync(p.pose.rx_deg as f32);
                self.num_pose_ry.sync(p.pose.ry_deg as f32);
                self.num_pose_rz.sync(p.pose.rz_deg as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::ReactiveSubbox(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.patch_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.approach_gap_angstrom));
            }
            PresetParams::Diamond100Seed(p) => {
                self.num_outer_r.sync(u.from_angstrom_f32(p.width_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.thickness_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::PlanetaryReducer(p) => {
                self.num_cnt_n.sync(p.sun_teeth as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::OrthogonalGears(p) => {
                self.num_cnt_n.sync(p.tooth_count as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.face_width_angstrom));
                self.num_bore_r.sync(p.bearing_cnt_n as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::StewartWorkstation(p) => {
                self.num_cnt_n.sync(p.carousel_pockets as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk0Interlock(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.rod_width_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.rod_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.initial_gap_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk1Rotary(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.arm_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_cnt_n.sync(p.pivot_cnt_n as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::FlexureHinge(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.blade_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.blade_thickness_angstrom));
                self.num_length.sync(u.from_angstrom_f32(p.depth_angstrom));
                self.num_cnt_n
                    .sync(u.from_angstrom_f32(p.tip_deflection_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::InvoluteGear(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.pitch_radius_angstrom));
                self.num_cnt_n.sync(p.tooth_count as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.face_width_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::ConcaveChannel(p) => {
                self.num_outer_r.sync(u.from_angstrom_f32(p.span_angstrom));
                self.num_length.sync(u.from_angstrom_f32(p.depth_angstrom));
                self.recon_toggle.set(p.reconstruct_100_dimers);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::MillionAtomBenchmark => {}
        }
    }

    /// Opens the Export to LAMMPS modal, capturing a snapshot for Cancel/Escape revert.
    pub fn open_export_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.shortcuts_open.set(false);
        let has_heteroatoms = state.borrow().assembly.atoms.iter().any(|a| {
            !matches!(
                a.element,
                eutactic_core::Element::C | eutactic_core::Element::H
            )
        });
        let mut pot_idx = self
            .export_pot_select
            .selected_signal()
            .get_untracked()
            .unwrap_or(0);
        if has_heteroatoms && !matches!(pot_idx, 3..=5) {
            pot_idx = 3;
            self.export_pot_select.selected_signal().set(Some(3));
        }
        let draft = ExportDraft {
            potential_idx: pot_idx,
            temperature_k: self.export_temp_input.get_untracked(),
            steps: self.export_steps_input.get_untracked(),
            include_part_groups: self.export_part_groups_toggle.get_untracked(),
            actuation_steps: self.export_actuation_input.get_untracked(),
            actuation_period_ps: self.export_actuation_period_input.get_untracked(),
            dump_dcd: self.export_dump_dcd_toggle.get_untracked(),
        };
        state.borrow_mut().export_snapshot = Some(draft);
        self.export_open.set(true);
    }

    /// Fits the 3D viewport camera to the active assembly bounds (honoring any authored recipe `[camera]` hero view).
    pub fn fit_camera(&self, state: &Rc<RefCell<WorkbenchState>>) {
        state.borrow_mut().fit_camera_with_recipe_hint();
        self.bump_view_span();
    }

    /// Reverts the last atomic or visual CAD edit and resynchronizes all UI inputs and the Live Recipe Editor.
    pub fn undo_and_sync(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let undone = state.borrow_mut().undo_direct_edit();
        if !undone {
            return false;
        }
        let rec_opt = state.borrow().active_recipe.clone();
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
            if let Ok(toml) = rec.to_toml_string() {
                self.sync_recipe_editor_text(&toml);
            }
        }
        self.sync_selected_part_inputs(&state.borrow());
        self.sync_chemistry_preview(state);
        let _ = self.toasts.info("Reverted last edit.");
        self.bump_scene();
        true
    }

    /// Re-applies the last undone atomic or visual CAD edit and resynchronizes all UI inputs and the Live Recipe Editor.
    pub fn redo_and_sync(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let redone = state.borrow_mut().redo_direct_edit();
        if !redone {
            return false;
        }
        let rec_opt = state.borrow().active_recipe.clone();
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
            if let Ok(toml) = rec.to_toml_string() {
                self.sync_recipe_editor_text(&toml);
            }
        }
        self.sync_selected_part_inputs(&state.borrow());
        self.sync_chemistry_preview(state);
        let _ = self.toasts.info("Re-applied edit.");
        self.bump_scene();
        true
    }

    /// Toggles active playback (`Simulate`, `Factory`, or `Trajectory`) on `Space`.
    pub fn toggle_playback_space(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let mode = self.workbench_mode.get_untracked();
        let mut st = state.borrow_mut();
        match mode {
            WorkbenchMode::Simulate => {
                if !st.has_machine_sim() {
                    st.init_machine_sim();
                }
                let has_dofs = st
                    .machine_telemetry
                    .as_ref()
                    .is_some_and(|t| !t.joints.is_empty());
                if !has_dofs {
                    return false;
                }
                st.machine_playing = !st.machine_playing;
                if !st.machine_playing {
                    st.reclaim_machine_sim();
                }
                drop(st);
                self.bump_scene();
                self.bump_hud();
                true
            }
            WorkbenchMode::Factory => {
                if st.factory_plan.is_none() || st.factory_report.is_none() {
                    return false;
                }
                if st.factory_step_idx >= st.factory_plan.as_ref().map_or(0, |p| p.steps.len()) {
                    st.reset_factory_to_seed();
                }
                st.factory_playing = !st.factory_playing;
                if !st.factory_playing {
                    st.refresh_factory_drc();
                }
                st.machine_playing = false;
                drop(st);
                self.bump_scene();
                self.bump_hud();
                true
            }
            WorkbenchMode::Design | WorkbenchMode::Place => {
                if st.machine_playing {
                    st.machine_playing = false;
                    st.reclaim_machine_sim();
                    drop(st);
                    self.bump_scene();
                    self.bump_hud();
                    return true;
                }
                if st.trajectory.as_ref().is_some_and(|t| t.frames.len() > 1) {
                    st.traj_playing = !st.traj_playing;
                    st.last_traj_tick = web_time::Instant::now();
                    drop(st);
                    self.bump_scene();
                    self.bump_hud();
                    return true;
                }
                false
            }
        }
    }

    /// Opens the embedded Live Recipe Editor bottom drawer tab.
    pub fn open_recipe_editor(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.workspace_profile.get_untracked().is_simple() {
            self.set_workspace_profile(WorkspaceProfile::Full, state);
        }
        let maybe_active = state.borrow().active_recipe.clone();
        if let Some(rec) = maybe_active
            && let Ok(toml_src) = rec.to_toml_string()
        {
            self.sync_recipe_editor_text(&toml_src);
        }
        if self.drawer_height.get_untracked() < 260.0 {
            self.drawer_height.set(280.0);
        }
        self.set_workbench_mode(WorkbenchMode::Design, state);
        self.drawer_tab.set(5);
        self.drawer_open.set(true);
    }

    /// Switches the top-level studio workflow mode (`Design`, `Place`, `Simulate`, `Factory`)
    /// **non-destructively**, preserving the user's active assembly across all four modes.
    pub fn set_workbench_mode(&self, mode: WorkbenchMode, state: &Rc<RefCell<WorkbenchState>>) {
        if mode != WorkbenchMode::Design && self.workspace_profile.get_untracked().is_simple() {
            self.workspace_profile.set(WorkspaceProfile::Full);
            self.prefs_profile_select
                .selected_signal()
                .set(Some(WorkspaceProfile::Full.index()));
            let mut st = state.borrow_mut();
            st.preferences.workspace_profile = WorkspaceProfile::Full;
            st.save_preferences_if_enabled();
            drop(st);
            let _ = self
                .toasts
                .info("Switched to Full Engineering Mode so all studio controls stay accessible.");
        }
        let prev = self.workbench_mode.get_untracked();
        self.workbench_mode.set(mode);
        {
            let mut st = state.borrow_mut();
            st.active_mode = mode;
            st.gpu_dirty = true;
        }
        match mode {
            WorkbenchMode::Design => {
                if self.drawer_tab.get_untracked() >= 6 {
                    self.drawer_tab.set(0);
                }
                if prev != WorkbenchMode::Design {
                    state.borrow_mut().unmount_factory_scene_restore_design();
                    self.drawer_open.set(false);
                }
            }
            WorkbenchMode::Place => {
                self.drawer_tab.set(6);
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.machine_playing = false;
                st.unmount_factory_scene_restore_design();
            }
            WorkbenchMode::Simulate => {
                self.drawer_tab.set(7);
                if self.drawer_height.get_untracked() < 264.0 {
                    self.drawer_height.set(264.0);
                }
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.unmount_factory_scene_restore_design();
                if !st.has_machine_sim() {
                    st.init_machine_sim();
                } else if let Some(ref sim) = st.machine_sim {
                    st.machine_part_transforms = sim.compute_part_transforms_f32();
                    st.machine_transforms_dirty = true;
                }
            }
            WorkbenchMode::Factory => {
                self.drawer_tab.set(8);
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.machine_playing = false;
                st.refresh_factory_preflight();
            }
        }
        self.bump_scene();
    }

    /// Opens the live-grown Factory workpiece back in `Design` mode with the Atomic DRC tab active.
    pub fn open_grown_part_in_design(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state.borrow_mut().open_grown_part_in_design();
        match res {
            Ok(msg) => {
                self.preset_select.selected_signal().set(None);
                self.workbench_mode.set(WorkbenchMode::Design);
                state.borrow_mut().active_mode = WorkbenchMode::Design;
                self.drawer_tab.set(0);
                self.drawer_open.set(true);
                let _ = self.toasts.success(msg);
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Syncs the live `Simulate` joint/drive configuration cleanly back into the active `.eutactic.toml`
    /// recipe (or opens a formatted `[machine]` snippet in the Live Recipe Editor).
    pub fn sync_machine_to_recipe(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state.borrow_mut().sync_machine_to_recipe();
        match res {
            Ok((toml_text, updated_recipe)) => {
                if updated_recipe {
                    self.sync_recipe_editor_text(&toml_text);
                    self.recipe_editor_status.set(RecipeCompileStatus::Success(
                        "Synced [machine] from Simulate".to_string(),
                    ));
                    let _ = self
                        .toasts
                        .success("Synced [machine] joints and drives into the active recipe.");
                } else {
                    self.sync_recipe_editor_text(&toml_text);
                    self.recipe_editor_status.set(RecipeCompileStatus::Success(
                        "Generated [machine] TOML snippet".to_string(),
                    ));
                    let _ = self.toasts.success(
                        "Generated [machine] TOML snippet in the Recipe Editor (copy into any .eutactic.toml).",
                    );
                }
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Replaces the Live Recipe Editor buffer contents and clears stale diagnostics.
    /// No-op when `text` is empty (e.g. direct-assembly edits on procedural presets).
    pub fn sync_recipe_editor_text(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.recipe_editor.set_text(text);
        self.recipe_editor.set_diagnostics(Vec::new());
    }

    /// Applies a loaded declarative recipe text and optional disk path into the active workbench.
    pub fn apply_opened_recipe(
        &self,
        path: Option<std::path::PathBuf>,
        text: &str,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        self.sync_recipe_editor_text(text);
        let res = state.borrow_mut().load_recipe_text(text, path, true);
        match res {
            Ok(rec) => {
                self.preset_select.selected_signal().set(None);
                self.sync_recipe_param_inputs(&rec);
                self.recipe_editor_status
                    .set(RecipeCompileStatus::Success(format!("Opened {}", rec.name)));
                #[cfg(not(target_arch = "wasm32"))]
                let msg = format!("Opened recipe '{}' (live reload enabled).", rec.name);
                #[cfg(target_arch = "wasm32")]
                let msg = format!("Opened recipe '{}'.", rec.name);
                let _ = self.toasts.success(msg);
            }
            Err(err) => {
                self.recipe_editor_status
                    .set(RecipeCompileStatus::Error(err.clone()));
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Opens a declarative recipe file via the native or browser file picker.
    pub fn open_recipe_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_recipe_file(move |result| match result {
            Ok((path, text)) => {
                #[cfg(not(target_arch = "wasm32"))]
                let path_opt = Some(path);
                #[cfg(target_arch = "wasm32")]
                let path_opt = {
                    let _ = path;
                    None
                };
                ui.apply_opened_recipe(path_opt, &text, &state);
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies an imported external atomic structure text into the active workbench.
    pub fn apply_imported_structure(
        &self,
        name: &str,
        text: &str,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let res = state.borrow_mut().import_structure_text(name, text);
        match res {
            Ok(sum) => {
                self.preset_select.selected_signal().set(None);
                if self.workbench_mode.get_untracked() != WorkbenchMode::Design {
                    self.workbench_mode.set(WorkbenchMode::Design);
                    state.borrow_mut().active_mode = WorkbenchMode::Design;
                    if self.drawer_tab.get_untracked() >= 6 {
                        self.drawer_tab.set(0);
                        self.drawer_open.set(false);
                    }
                }
                let _ = self.toasts.success(format!(
                    "Imported {} ({} atoms · {} bonds · {} part(s)).",
                    sum.format.display_name(),
                    format_count(sum.atom_count),
                    format_count(sum.bond_count),
                    sum.part_count,
                ));
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Imports an external atomic structure file via the native or browser file picker.
    pub fn import_structure_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_structure_file(move |result| match result {
            Ok((name, text)) => ui.apply_imported_structure(&name, &text, &state),
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies a loaded trajectory byte buffer and opens the Trajectory drawer tab.
    pub fn apply_loaded_trajectory(
        &self,
        name: &str,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        match eutactic_phys::parse_trajectory_bytes_auto(name, bytes) {
            Ok(traj) => {
                let n_frames = traj.frames.len();
                let atom_mismatch = traj
                    .frames
                    .first()
                    .is_some_and(|f| f.positions.len() != state.borrow().assembly.atoms.len());
                if atom_mismatch {
                    let _ = self.toasts.error(format!(
                        "Trajectory '{name}' atom count does not match the active assembly."
                    ));
                } else {
                    {
                        let mut st = state.borrow_mut();
                        st.trajectory = Some(traj);
                        st.traj_playing = false;
                        st.ref_dynamic_bonds.clear();
                        st.apply_trajectory_frame(0);
                    }
                    self.traj_frame_sig.set(0.0);
                    self.drawer_tab.set(2);
                    self.drawer_open.set(true);
                    let _ = self
                        .toasts
                        .success(format!("Loaded trajectory '{name}' ({n_frames} frames)."));
                    self.bump_scene();
                }
            }
            Err(err) => {
                let _ = self.toasts.error(err.to_string());
            }
        }
    }

    /// Loads an external molecular trajectory (`.xyz`, `.dump`, `.dcd`, `.gro`) and opens the Trajectory tab.
    pub fn load_trajectory_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_trajectory_file(move |result| match result {
            Ok((name, bytes)) => ui.apply_loaded_trajectory(&name, &bytes, &state),
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Loads custom Δ-NN weight bytes (`.edelta` or JSON) and switches the active force model.
    pub fn apply_custom_delta_bytes(
        &self,
        name: String,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let res = state.borrow_mut().load_custom_delta_bytes(name, bytes);
        match res {
            Ok(summary) => {
                self.force_model_select
                    .selected_signal()
                    .set(Some(ForceModelKind::CustomDelta.index()));
                let _ = self
                    .toasts
                    .success(format!("Loaded Δ-NN weights: {summary}"));
                self.bump_scene();
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
    }

    /// Routes a native filesystem path dropped onto the desktop window into the matching workbench
    /// loader, preserving disk paths for `.eutactic` project saves and `.eutactic.toml` live reload.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn handle_dropped_path(&self, path: &std::path::Path, state: &Rc<RefCell<WorkbenchState>>) {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| path.display().to_string());
        let lower = name.trim().to_ascii_lowercase();
        if path.is_dir() {
            if lower.ends_with(".eutactic") {
                match ProjectBundle::read_path(path) {
                    Ok(bundle) => {
                        self.apply_opened_project(Some(path.to_path_buf()), bundle, state)
                    }
                    Err(err) => {
                        let _ = self.toasts.error(err.to_string());
                    }
                }
            } else {
                let _ = self
                    .toasts
                    .error(format!("Drop a supported file, not a folder ('{name}')."));
            }
            return;
        }
        match std::fs::read(path) {
            Ok(bytes) => {
                self.handle_dropped_file_with_path(&name, &bytes, Some(path.to_path_buf()), state);
            }
            Err(err) => {
                let _ = self.toasts.error(format!("Could not read '{name}': {err}"));
            }
        }
    }

    /// Routes a file dropped onto the viewport by extension into the matching workbench loader.
    pub fn handle_dropped_file(
        &self,
        name: &str,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        self.handle_dropped_file_with_path(name, bytes, None, state);
    }

    fn handle_dropped_file_with_path(
        &self,
        name: &str,
        bytes: &[u8],
        source_path: Option<std::path::PathBuf>,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let lower = name.trim().to_ascii_lowercase();
        if lower.ends_with(".edelta") {
            self.apply_custom_delta_bytes(name.to_string(), bytes, state);
            return;
        }
        if lower.ends_with(".dcd") || lower.ends_with(".lammpstrj") || lower.ends_with(".dump") {
            self.apply_loaded_trajectory(name, bytes, state);
            return;
        }
        let is_structure_ext = lower.ends_with(".xyz")
            || lower.ends_with(".extxyz")
            || lower.ends_with(".pdb")
            || lower.ends_with(".ent")
            || lower.ends_with(".mmp")
            || lower.ends_with(".data")
            || lower.ends_with(".lmpdata")
            || lower.ends_with(".cif")
            || lower.ends_with(".mcif")
            || lower.ends_with(".mmcif")
            || lower.ends_with(".gro")
            || lower.ends_with(".mol")
            || lower.ends_with(".sdf")
            || lower.ends_with(".mol2");
        let text_cow = match std::str::from_utf8(bytes) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) if is_structure_ext && !bytes.contains(&0) => String::from_utf8_lossy(bytes),
            Err(_) => {
                let _ = self.toasts.error(format!(
                    "Could not read '{name}' as UTF-8 text or supported binary trajectory/weight format."
                ));
                return;
            }
        };
        let text = text_cow.strip_prefix('\u{feff}').unwrap_or(&text_cow);
        if lower.ends_with(".eutactic") {
            match ProjectBundle::from_json_str(text) {
                Ok(bundle) => self.apply_opened_project(source_path, bundle, state),
                Err(err) => {
                    let _ = self.toasts.error(err.to_string());
                }
            }
            return;
        }
        if lower.ends_with(".toml") {
            self.apply_opened_recipe(source_path, text, state);
            return;
        }
        if lower.ends_with(".json") {
            if !lower.ends_with(".eutactic.json")
                && let Ok(bundle) = ProjectBundle::from_json_str(text)
            {
                self.apply_opened_project(source_path, bundle, state);
                return;
            }
            if AssemblyRecipe::parse_str(text, Some(RecipeFormat::Json)).is_ok() {
                self.apply_opened_recipe(source_path, text, state);
                return;
            }
            if TwoScaleDeltaPotential::from_json_str(text).is_ok() {
                self.apply_custom_delta_bytes(name.to_string(), bytes, state);
                return;
            }
            let _ = self.toasts.error(format!(
                "Could not recognize '{name}' as a Eutactic project, recipe, or Δ-NN weight pack."
            ));
            return;
        }
        if is_structure_ext {
            self.apply_imported_structure(name, text, state);
            return;
        }
        let _ = self.toasts.error(format!(
            "Unsupported file '{name}'. Drop a structure (.mmp, .pdb, .xyz, .mol2, .data), recipe (.eutactic.toml), project (.eutactic), trajectory (.dcd, .lammpstrj), or Δ-NN weights (.edelta)."
        ));
    }

    /// Toggles pinned mate axis gizmo visibility and emits a subtle toast.
    pub fn toggle_mate_gizmo_with_toast(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let mode = state.borrow_mut().toggle_mate_gizmo();
        let msg = match mode {
            MateGizmoMode::Always => "Mate axis gizmo pinned on.",
            MateGizmoMode::WhileScrubbing => "Mate axis gizmo set to show while scrubbing.",
            MateGizmoMode::Off => "Mate axis gizmo hidden.",
        };
        let _ = self.toasts.info(msg);
        self.bump_scene();
    }

    /// Cancels the Export modal and reverts draft controls to the captured snapshot.
    pub fn cancel_export_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if let Some(snap) = state.borrow_mut().export_snapshot.take() {
            self.export_pot_select
                .selected_signal()
                .set(Some(snap.potential_idx));
            self.export_temp_input.set(snap.temperature_k);
            self.export_steps_input.set(snap.steps);
            self.export_part_groups_toggle.set(snap.include_part_groups);
            self.export_actuation_input.set(snap.actuation_steps);
            self.export_actuation_period_input
                .set(snap.actuation_period_ps);
            self.export_dump_dcd_toggle.set(snap.dump_dcd);
        }
        self.export_open.set(false);
    }

    /// Switches to a new preset, preserving `Simulate` mode when already simulating and syncing
    /// the workbench mode for dedicated workflow presets otherwise.
    pub fn select_preset(&self, kind: PresetKind, state: &Rc<RefCell<WorkbenchState>>) {
        let cur_mode = self.workbench_mode.get_untracked();
        let is_simple = self.workspace_profile.get_untracked().is_simple();
        self.select_preset_without_mode_override(kind, state);
        if is_simple {
            // Stay cleanly in Simple Design mode; never pop open engineering drawers that lack a mode switcher.
            self.workbench_mode.set(WorkbenchMode::Design);
            state.borrow_mut().active_mode = WorkbenchMode::Design;
            self.bump_scene();
            return;
        }
        if cur_mode == WorkbenchMode::Simulate {
            self.set_workbench_mode(WorkbenchMode::Simulate, state);
            return;
        }
        match kind {
            PresetKind::Diamond100Seed => {
                self.set_workbench_mode(WorkbenchMode::Place, state);
            }
            PresetKind::PlanetaryReducer
            | PresetKind::OrthogonalGears
            | PresetKind::StewartWorkstation => {
                self.set_workbench_mode(WorkbenchMode::Simulate, state);
            }
            _ => {
                if cur_mode != WorkbenchMode::Design {
                    self.set_workbench_mode(WorkbenchMode::Design, state);
                }
            }
        }
        self.bump_scene();
    }

    /// Switches to a new preset and kicks off a cancel-safe background build without changing `workbench_mode`.
    pub fn select_preset_without_mode_override(
        &self,
        kind: PresetKind,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let new_params = PresetParams::default_for(kind);
        self.sync_inspector_from_params(new_params);
        {
            let mut st = state.borrow_mut();
            st.active_recipe = None;
            st.active_recipe_path = None;
            st.recipe_error = None;
            st.last_recipe_fingerprint = None;
            st.last_import_summary = None;
            st.last_import_filename = None;
            st.is_standalone_assembly = false;
            st.factory_playing = false;
            st.factory_scene_mounted = false;
            st.params = new_params;
            st.request_rebuild(true);
        }
        self.bump_scene();
    }

    /// Synchronizes persistent `NumberInputState` slots for every `[params.*]` entry in `recipe`.
    pub fn sync_recipe_param_inputs(&self, recipe: &AssemblyRecipe) {
        let unit = self.length_unit.get_untracked();
        let to_sync: Vec<(NumberInputState, f32)> = {
            let mut map = self.recipe_param_inputs.borrow_mut();
            map.retain(|k, _| recipe.params.contains_key(k));
            let mut pending = Vec::new();
            for (k, p) in &recipe.params {
                let target = if p.unit.as_deref() == Some("Å") {
                    unit.from_angstrom_f32(p.value)
                } else {
                    p.value as f32
                };
                if let Some(existing) = map.get(k) {
                    if (existing.get_untracked() - target).abs() > 1e-5 {
                        pending.push((existing.clone(), target));
                    }
                } else {
                    map.insert(k.clone(), NumberInputState::new(target));
                }
            }
            pending
        };
        for (input, target) in to_sync {
            input.sync(target);
        }
    }

    /// Applies the selected viewport lens index.
    pub fn select_lens(&self, idx: usize, state: &Rc<RefCell<WorkbenchState>>) {
        let mut st = state.borrow_mut();
        st.view.lens = ViewportLens::from_index(idx);
        if st.view.lens == ViewportLens::AtomicDfm && st.dfm.is_none() && !st.worker.is_busy() {
            st.request_dfm();
        }
        st.gpu_dirty = true;
        drop(st);
        self.bump_scene();
    }

    /// Applies the selected interatomic force model index and re-evaluates active energetics.
    pub fn select_force_model(&self, idx: usize, state: &Rc<RefCell<WorkbenchState>>) {
        let next = ForceModelKind::from_index(idx);
        let mut st = state.borrow_mut();
        st.force_model = next;
        st.recompute_active_forces();
        if st.machine_sim.is_some() {
            st.init_machine_sim();
        }
        let notice = st.force_model_notice.clone();
        let effective = st.effective_force_model_label();
        drop(st);
        if let Some(msg) = notice {
            let _ = self.toasts.info(msg);
        } else {
            let _ = self
                .toasts
                .success(format!("Active force model: {effective}"));
        }
        self.bump_scene();
    }

    /// Applies the selected molecular representation style index.
    pub fn select_render_style(&self, idx: usize, state: &Rc<RefCell<WorkbenchState>>) {
        let mut st = state.borrow_mut();
        st.view.render_style = RenderStyle::from_index(idx);
        st.gpu_dirty = true;
        drop(st);
        self.bump_scene();
    }

    /// Saves the complete active session in place when a `.eutactic` project path is already active,
    /// or prompts via [`Self::save_project_as_via_dialog`] for a new project file.
    pub fn save_project_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let existing = state.borrow().active_project_path.clone();
            if let Some(path) = existing {
                let mode = self.workbench_mode.get_untracked();
                let bundle = state.borrow().export_project_bundle(mode);
                let res = if path.is_dir() {
                    bundle.write_dir(&path).map_err(|e| e.to_string())
                } else {
                    bundle
                        .to_json_string()
                        .map_err(|e| e.to_string())
                        .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()))
                };
                match res {
                    Ok(()) => {
                        let label = path
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .unwrap_or_else(|| path.display().to_string());
                        let _ = self.toasts.success(format!("Saved project '{label}'."));
                    }
                    Err(err) => {
                        let _ = self.toasts.error(err);
                    }
                }
                return;
            }
        }
        self.save_project_as_via_dialog(state);
    }

    /// Prompts for a destination path and saves the complete active session as a `.eutactic` project bundle.
    pub fn save_project_as_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let mode = self.workbench_mode.get_untracked();
        let (default_name, bundle) = {
            let st = state.borrow();
            let slug = st.active_export_slug();
            (format!("{slug}.eutactic"), st.export_project_bundle(mode))
        };
        let state = Rc::clone(state);
        let ui = self.clone();
        crate::platform_io::save_project_file(&default_name, bundle, move |res| match res {
            Ok(Some(path)) => {
                state.borrow_mut().active_project_path = Some(path.clone());
                let _ = ui
                    .toasts
                    .success(format!("Saved project bundle to {}", path.display()));
            }
            Ok(None) => {}
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies a loaded `.eutactic` project bundle into the active workbench.
    pub fn apply_opened_project(
        &self,
        path: Option<std::path::PathBuf>,
        bundle: ProjectBundle,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let name = bundle.name.clone();
        let res = state.borrow_mut().load_project_bundle(bundle);
        match res {
            Ok(restored_mode) => {
                state.borrow_mut().active_project_path = path;
                let (style_idx, lens_idx, recipe_opt, preset_idx, restored_params) = {
                    let st = state.borrow();
                    let p_idx = if st.active_recipe.is_none() && !st.is_imported_or_standalone() {
                        PresetKind::ALL.iter().position(|&k| k == st.params.kind())
                    } else {
                        None
                    };
                    (
                        st.view.render_style as usize,
                        st.view.lens as usize,
                        st.active_recipe.clone(),
                        p_idx,
                        st.params,
                    )
                };
                self.style_select.selected_signal().set(Some(style_idx));
                self.lens_select.selected_signal().set(Some(lens_idx));
                self.preset_select.selected_signal().set(preset_idx);
                self.sync_inspector_from_params(restored_params);
                if let Some(ref rec) = recipe_opt {
                    self.sync_recipe_param_inputs(rec);
                    if let Ok(toml) = rec.to_toml_string() {
                        self.sync_recipe_editor_text(&toml);
                    }
                }
                self.set_workbench_mode(restored_mode, state);
                let _ = self.toasts.success(format!("Opened project '{name}'."));
                self.bump_scene();
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
    }

    /// Opens a `.eutactic` project bundle and restores recipe, direct overrides, calipers, motif
    /// cache, camera pose, cutaways, diagnostic lens, physics overlays, and active workflow mode.
    pub fn open_project_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_project_file(move |result| match result {
            Ok((path, bundle)) => {
                #[cfg(not(target_arch = "wasm32"))]
                let path_opt = Some(path);
                #[cfg(target_arch = "wasm32")]
                let path_opt = {
                    let _ = path;
                    None
                };
                ui.apply_opened_project(path_opt, bundle, &state);
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Exports a self-contained Engineering Review Package (`REPORT.md`, `report.json`, PDB, MMP,
    /// LAMMPS deck, recipe TOML, and GPU Perspective + Top-Down PNG renders).
    pub fn export_engineering_package_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let folder_name = format!("{}_review_package", state.borrow().active_export_slug());
            let state = Rc::clone(state);
            let ui = self.clone();
            crate::platform_io::pick_engineering_package_dir(folder_name, move |out_dir| {
                let Some(out_dir) = out_dir else {
                    return;
                };

                let (assembly, recipe_opt, machine_spec, png_buffers) = {
                    let mut st = state.borrow_mut();
                    let asm = st.assembly.clone();
                    let rec = st.active_recipe.clone();
                    let (spec, _) = st.resolved_machine_spec();
                    let settings = st.view;
                    let mut snaps: Vec<(&'static str, Vec<u8>)> = Vec::new();
                    if let Some(ref mut renderer) = st.renderer {
                        if let Ok(persp) = renderer.capture_view_png(settings, None) {
                            snaps.push(("perspective.png", persp));
                        }
                        let mut top_cam = renderer.camera;
                        top_cam.yaw = 0.0;
                        top_cam.pitch = 1.48;
                        if let Ok(top) = renderer.capture_view_png(settings, Some(top_cam)) {
                            snaps.push(("top_down.png", top));
                        }
                    }
                    (asm, rec, spec, snaps)
                };

                {
                    let mut st = state.borrow_mut();
                    st.export_snapshot = None;
                    st.worker.submit_engineering_package(
                        assembly,
                        recipe_opt,
                        machine_spec,
                        png_buffers,
                        out_dir,
                    );
                }
                ui.export_open.set(false);
                let _ = ui
                    .toasts
                    .info("Exporting Engineering Review Package in background…");
                ui.bump_scene();
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            let (slug, assembly, machine_spec) = {
                let st = state.borrow();
                let asm = st.assembly.clone();
                let (spec, _) = st.resolved_machine_spec();
                (st.active_export_slug(), asm, spec)
            };
            let report = eutactic_cad::generate_engineering_report(
                &assembly,
                Some(&machine_spec),
                &EngineeringReportConfig::default(),
            );
            let md = report.to_markdown();
            let json = match serde_json::to_string_pretty(&report) {
                Ok(j) => j,
                Err(e) => {
                    let _ = self.toasts.error(e.to_string());
                    return;
                }
            };
            match crate::platform_io::download_engineering_report_web(&slug, &md, &json) {
                Ok(names) => {
                    state.borrow_mut().export_snapshot = None;
                    self.export_open.set(false);
                    let _ = self
                        .toasts
                        .success(format!("Downloaded Engineering Report ({names})."));
                }
                Err(err) => {
                    let _ = self.toasts.error(err);
                }
            }
        }
    }
}

impl Default for WorkbenchUi {
    fn default() -> Self {
        Self::new()
    }
}

/// Converts a [`eutactic_core::Passivant`] into its selector index.
#[must_use]
pub const fn passivant_to_idx(p: eutactic_core::Passivant) -> usize {
    match p {
        eutactic_core::Passivant::Hydrogen => 0,
        eutactic_core::Passivant::Fluorine => 1,
        eutactic_core::Passivant::Chlorine => 2,
        eutactic_core::Passivant::BareActiveSite => 3,
    }
}

/// Converts a selector index back into a [`eutactic_core::Passivant`].
#[must_use]
pub const fn idx_to_passivant(idx: usize) -> eutactic_core::Passivant {
    match idx {
        1 => eutactic_core::Passivant::Fluorine,
        2 => eutactic_core::Passivant::Chlorine,
        3 => eutactic_core::Passivant::BareActiveSite,
        _ => eutactic_core::Passivant::Hydrogen,
    }
}

/// Deterministic FNV-1a 64-bit content fingerprint `(len, hash)` for atomic-save reload detection.
#[must_use]
pub fn recipe_fingerprint(text: &str) -> (u64, u64) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in text.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (text.len() as u64, hash)
}

/// Plain-language helper formatting an atom count with thousands separators.
#[must_use]
pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

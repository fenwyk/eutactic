//! Shared application state and reactive UI signals for `eutactic-app`.

mod analysis_place;
mod editing;
mod factory;
mod gizmo_sculpt;
mod machine;
mod part_mechanics;
mod tick;
mod types;
mod ui;
mod ui_actions;
mod visual_cad;

pub use types::{
    DocumentSourceKind, ExportDraft, ForceModelKind, LengthUnit, PartAnchorMode, WorkbenchMode,
    format_count, idx_to_passivant, passivant_to_idx, recipe_fingerprint,
};
pub use ui::WorkbenchUi;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, CameraBookmark, CameraKeyframe, CameraRail, FactoryTarget,
    FactoryTargetKind, PresetKind, PresetParams, ProjectBundle, ProjectEdits, ProjectViewState,
    ReactiveArmScale, ReactiveScenario, RecipeFormat, build_preset,
};
use eutactic_core::{
    Assembly, AtomicCamPlan, BondDiff, BuildBudget, CamPreflightReport, CarvedSubbox, DfmConfig,
    DfmReport, DrcConfig, DrcReport, DynamicBond, Element, ImportSummary, PassivationStats,
    SweptDrcReport, TooltipRack, run_drc,
};
use eutactic_phys::{
    BoundarySpringCalibration, DisplacerStepReport, EnergyBreakdown, FactoryExecutionReport,
    ForceFieldTopology, GpuFireSolver, LocalPatchDisplacer, MechanosynthStrokeReport, MotifCache,
    PartStiffnessReport, PmfCurve, ReactiveBackendKind, ReactiveRunReport, RelaxedComparisonReport,
    StewartPose, Trajectory, TwoScaleDeltaPotential, evaluate_forces,
    evaluate_forces_with_two_scale_delta,
};
use glam::Vec3;
use web_time::{Duration, Instant};

use crate::freehand_author::FreehandAuthorState;
use crate::preferences::{MateGizmoMode, UserPreferences};
use crate::renderer::{
    AtomicRenderer, ChemistryZoneOverlay, RenderStyle, TransformGizmoAxis, TransformGizmoMode,
    ViewportLens, ViewportSettings,
};
use crate::worker::{BuildWorker, DesignSweepReport};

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
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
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
    /// Whether the runtime pure-Rust Gaussian Process surrogate & Bayesian optimizer is enabled
    /// in Design Sweep (`false` = uniform grid sweeps only).
    pub use_design_sweep_surrogate: bool,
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
    /// Optional batch multi-selection (e.g. from "Select Part", marquee, or composable query) for bulk edits.
    pub batch_selected_atoms: Vec<usize>,
    /// Active set-algebra combine mode (`Replace`, `Add`, `Subtract`, `Intersect`) for queries, marquee, and saved sets.
    pub selection_combine_mode: eutactic_core::SelectionCombineMode,
    /// User-bookmarked named atom selections persisted inside `.eutactic` project bundles (`@name`).
    pub named_selections: Vec<eutactic_core::NamedSelectionSet>,
    /// User-imported or authored custom periodic crystal motifs persisted inside `.eutactic` bundles.
    pub custom_motifs: Vec<eutactic_core::Motif>,
    /// Last applied composable atom selection query expression.
    pub last_selection_query: String,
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
    /// Last pointer local coordinates `(x, y)` inside the 3D viewport (anchors keyboard Radial Wheel).
    pub last_pointer_local: Option<[f32; 2]>,
    /// Most recent 3D viewport logical dimensions `[width, height]` in logical pixels.
    pub viewport_logical_size: [f32; 2],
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
    /// Multi-keyframe 3D camera rail for `F9` Studio video capture & `.eutactic` persistence.
    pub camera_rail: CameraRail,
    /// `true` while live-previewing [`Self::camera_rail`] in the 3D viewport.
    pub camera_rail_preview_playing: bool,
    /// Normalized preview progress `u ∈ [0.0, 1.0]` along [`Self::camera_rail`].
    pub camera_rail_preview_u: f32,
    /// Camera pose saved before starting a live rail preview (restored on stop when requested).
    pub camera_rail_preview_saved_cam: Option<crate::camera::OrbitCamera>,
    /// Filesystem path of the most recently saved or opened `.eutactic` project bundle.
    pub active_project_path: Option<PathBuf>,
    /// Deferred 3D camera pose loaded from a startup `--project` bundle before GPU setup finishes.
    pub pending_camera_pose: Option<CameraBookmark>,
}

impl WorkbenchState {
    /// Boots immediately into the DRC-clean Heteroatomic Strained-Shell Bearing (`C, Si, O, S, N, F, H`)
    /// using default in-memory preferences (used by deterministic headless tests).
    #[cfg(test)]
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
            element_palette: prefs.element_palette,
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
            dfm_config: DfmConfig {
                yield_mode: prefs.chemical_yield_mode,
                ..DfmConfig::default()
            },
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
            use_design_sweep_surrogate: prefs.use_design_sweep_surrogate,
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
            selection_combine_mode: eutactic_core::SelectionCombineMode::Replace,
            named_selections: Vec::new(),
            custom_motifs: Vec::new(),
            last_selection_query: String::new(),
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
            last_pointer_local: None,
            viewport_logical_size: [840.0, 620.0],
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
            camera_rail: CameraRail::default(),
            camera_rail_preview_playing: false,
            camera_rail_preview_u: 0.0,
            camera_rail_preview_saved_cam: None,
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
                named_selections: self.named_selections.clone(),
                custom_motifs: self.custom_motifs.clone(),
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
                camera_rail: self.camera_rail.clone(),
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
        self.camera_rail = bundle.view.camera_rail;
        self.camera_rail_preview_playing = false;
        self.camera_rail_preview_u = 0.0;
        self.camera_rail_preview_saved_cam = None;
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
        self.named_selections = bundle
            .edits
            .named_selections
            .into_iter()
            .map(|mut s| {
                s.atom_indices.retain(|&i| i < n_atoms);
                s
            })
            .collect();
        self.custom_motifs = bundle.edits.custom_motifs;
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

    /// Captures the current live 3D camera pose as a keyframe on [`Self::camera_rail`].
    pub fn add_camera_rail_keyframe(&mut self, label: Option<String>) -> String {
        let idx = self.camera_rail.keyframes.len() + 1;
        let name = label.unwrap_or_else(|| format!("Key {idx}"));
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
        self.camera_rail.keyframes.push(CameraKeyframe {
            name: name.clone(),
            target,
            yaw,
            pitch,
            distance,
            duration_weight: 1.0,
        });
        name
    }

    /// Imports all saved Inspector [`CameraBookmark`]s into [`Self::camera_rail`].
    pub fn import_bookmarks_into_camera_rail(&mut self) -> usize {
        let count = self.camera_bookmarks.len();
        for bm in &self.camera_bookmarks {
            self.camera_rail.keyframes.push(CameraKeyframe::from(bm));
        }
        count
    }

    /// Moves the live 3D camera to keyframe `idx` on [`Self::camera_rail`].
    pub fn jump_to_camera_rail_keyframe(&mut self, idx: usize) -> bool {
        let Some(kf) = self.camera_rail.keyframes.get(idx).cloned() else {
            return false;
        };
        self.camera_rail_preview_playing = false;
        if let Some(ref mut renderer) = self.renderer {
            renderer.camera.target = Vec3::from_array(kf.target);
            renderer.camera.yaw = kf.yaw;
            renderer.camera.pitch = kf.pitch.clamp(-1.52, 1.52);
            renderer.camera.distance = renderer.camera.clamp_distance(kf.distance);
            renderer.force_dirty();
            self.zoom_gesture_anchor = None;
            return true;
        }
        false
    }

    /// Overwrites keyframe `idx` on [`Self::camera_rail`] with the current live 3D camera pose.
    pub fn update_camera_rail_keyframe(&mut self, idx: usize) -> bool {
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
        let Some(kf) = self.camera_rail.keyframes.get_mut(idx) else {
            return false;
        };
        kf.target = target;
        kf.yaw = yaw;
        kf.pitch = pitch;
        kf.distance = distance;
        true
    }

    /// Reorders keyframe `idx` by `delta` (`-1` earlier, `+1` later).
    pub fn move_camera_rail_keyframe(&mut self, idx: usize, delta: isize) -> bool {
        let len = self.camera_rail.keyframes.len();
        if idx >= len {
            return false;
        }
        let target_i = idx as isize + delta;
        if target_i < 0 || (target_i as usize) >= len {
            return false;
        }
        self.camera_rail.keyframes.swap(idx, target_i as usize);
        true
    }

    /// Removes keyframe `idx` from [`Self::camera_rail`].
    pub fn remove_camera_rail_keyframe(&mut self, idx: usize) -> bool {
        if idx < self.camera_rail.keyframes.len() {
            self.camera_rail.keyframes.remove(idx);
            if !self.camera_rail.is_ready() {
                self.camera_rail_preview_playing = false;
            }
            true
        } else {
            false
        }
    }

    /// Clears all keyframes on [`Self::camera_rail`] and stops any active preview.
    pub fn clear_camera_rail(&mut self) {
        self.camera_rail.keyframes.clear();
        self.camera_rail_preview_playing = false;
        self.camera_rail_preview_u = 0.0;
        self.camera_rail_preview_saved_cam = None;
    }

    /// Scrubs the live 3D viewport camera to normalized progress `u ∈ [0.0, 1.0]` along the rail.
    pub fn scrub_camera_rail(&mut self, u: f32) {
        if !self.camera_rail.is_ready() {
            return;
        }
        self.camera_rail_preview_playing = false;
        self.camera_rail_preview_u = u.clamp(0.0, 1.0);
        if let Some(ref mut renderer) = self.renderer {
            renderer.camera = crate::camera_rail::evaluate_camera_rail(
                &self.camera_rail,
                renderer.camera,
                self.camera_rail_preview_u,
            );
            renderer.force_dirty();
            self.zoom_gesture_anchor = None;
        }
    }

    /// Starts or stops live 60 fps camera-rail flythrough preview in the 3D viewport.
    pub fn toggle_camera_rail_preview(&mut self) -> bool {
        if self.camera_rail_preview_playing {
            self.stop_camera_rail_preview(false);
            return false;
        }
        if !self.camera_rail.is_ready() {
            return false;
        }
        self.camera_rail_preview_saved_cam = self.renderer.as_ref().map(|r| r.camera);
        self.camera_rail_preview_u = 0.0;
        self.camera_rail_preview_playing = true;
        if let Some(ref mut renderer) = self.renderer {
            renderer.camera =
                crate::camera_rail::evaluate_camera_rail(&self.camera_rail, renderer.camera, 0.0);
            renderer.force_dirty();
        }
        true
    }

    /// Stops live camera-rail preview, optionally restoring the pre-preview camera pose.
    pub fn stop_camera_rail_preview(&mut self, restore_camera: bool) {
        self.camera_rail_preview_playing = false;
        if restore_camera
            && let Some(saved) = self.camera_rail_preview_saved_cam.take()
            && let Some(ref mut renderer) = self.renderer
        {
            renderer.camera = saved;
            renderer.force_dirty();
        } else {
            self.camera_rail_preview_saved_cam = None;
        }
    }

    /// Applies updated [`UserPreferences`] to the active workbench state.
    pub fn apply_preferences(&mut self, prefs: UserPreferences, save: bool) {
        let prefs = prefs.sanitized();
        let force_changed = self.force_model != prefs.default_force_model;
        let limit_changed = self.preferences.frame_rate_limit != prefs.frame_rate_limit;
        self.length_unit = prefs.length_unit;
        self.view.render_style = prefs.default_render_style;
        self.view.element_palette = prefs.element_palette;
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
        self.use_design_sweep_surrogate = prefs.use_design_sweep_surrogate;
        self.polar_charge_mode = prefs
            .polar_charge_mode
            .effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some());
        self.cached_charges_key = None;
        if self.dfm_config.yield_mode != prefs.chemical_yield_mode {
            self.dfm_config.yield_mode = prefs.chemical_yield_mode;
            self.dfm = None;
        }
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

    /// Switches the advisory chemical yield & side-reaction risk predictor mode (`Neural` / `Off`),
    /// persists it to [`UserPreferences`], refreshes DFM if currently populated, and marks GPU dirty.
    pub fn set_chemical_yield_mode(&mut self, mode: eutactic_core::ChemicalYieldMode) {
        self.dfm_config.yield_mode = mode;
        self.preferences.chemical_yield_mode = mode;
        if self.dfm.is_some() {
            self.request_dfm();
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

    /// Runs Atomic DRC synchronously for assemblies up to `200_000` atoms, and resets to an
    /// empty report sized to `self.assembly.atoms.len()` for larger assemblies so interactive UI
    /// edits never freeze the main thread.
    pub fn refresh_drc_bounded(&mut self) {
        let n = self.assembly.atoms.len();
        if n <= 200_000 {
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
        } else {
            self.drc = DrcReport {
                findings: Vec::new(),
                error_count: 0,
                warning_count: 0,
                advisory_count: 0,
                min_inter_part_clearance_angstrom: None,
                per_atom_clearance_angstrom: vec![f32::INFINITY; n],
            };
        }
    }

    /// Re-runs Atomic DRC and force evaluation at the current kinematic mate pose.
    pub fn refresh_pose_and_drc(&mut self) {
        self.pending_pose_eval_at = None;
        self.machine_part_transforms.clear();
        self.machine_transforms_dirty = false;
        self.refresh_drc_bounded();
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
            self.mechanosynth_history.clear();
            self.authoring.has_freehand_edits = false;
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

    /// Clears transient analysis, trajectory, simulation, mechanosynthesis, factory, and
    /// selection state whenever a freshly built assembly replaces the active scene.
    pub(crate) fn reset_analysis_and_modes_for_new_assembly(&mut self) {
        self.dfm = None;
        self.is_relaxed = false;
        self.pmf_curve = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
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
    }
}

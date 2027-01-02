//! Reactive [`WorkbenchUi`] signal store, persistent widget controllers, and preference synchronization.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use eutactic_cad::{EditablePartGeometry, PartInspectorSnapshot, recipe_inspect_part};
use eutactic_phys::ReactiveBackendKind;
use lumina::Signal;
use lumina_ui::widgets::{
    CodeEditorState, ColorSwatchState, NumberInputState, ScrollController, SelectState,
    TextFieldState, ToastHost,
};

use crate::preferences::{
    FrameRateLimit, MateGizmoMode, SizePreset, ThemeChoice, UserPreferences, WorkspaceProfile,
};
use crate::recipe_editor::{RecipeCompileStatus, install_toml_highlighter};
use crate::renderer::{RenderStyle, TransformGizmoMode};
use crate::theme::{DEFAULT_ACCENT_COLOR, format_hex_color, parse_hex_color};

use super::{ExportDraft, ForceModelKind, LengthUnit, WorkbenchMode, WorkbenchState};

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
    /// Active bottom drawer tab (`0` = Atomic DRC, `1` = Kinematic PMF, `2` = Trajectory, `3` = Atomic DFM, `4` = Reactive Sub-Box, `5` = Recipe Editor, `6` = Design Sweep).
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
    /// Active tab inside the Studio Still & Video Capture modal (`0` = Render & Video, `1` = Camera Rail).
    pub studio_tab: Signal<usize>,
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
    /// Studio Capture camera motion selector (`0` = 360° Turntable, `1` = Keyframed Rail).
    pub studio_motion_select: SelectState,
    /// Studio Capture camera-rail closed-loop toggle mirror.
    pub studio_rail_loop_toggle: Signal<bool>,
    /// Studio Capture live camera-rail preview scrubber (`0.0..=1.0`).
    pub studio_rail_preview_u: Signal<f32>,
    /// Scroll controller for the Studio Capture keyframe list.
    pub studio_rail_scroll: ScrollController,
    /// Scroll controller for the Studio Capture modal body.
    pub studio_body_scroll: ScrollController,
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
    /// Preferences dialog chemical element color palette dropdown state.
    pub prefs_element_palette_select: SelectState,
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
    /// Preferences dialog toggle for the on-the-fly Design-Sweep GP surrogate & Bayesian optimizer.
    pub prefs_design_surrogate_toggle: Signal<bool>,
    /// Preferences dialog advisory chemical yield & risk predictor selector.
    pub prefs_yield_mode_select: SelectState,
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
    /// 3D Box/Shape Fill Euler X rotation (`°`).
    pub shape_rot_x: NumberInputState,
    /// 3D Box/Shape Fill Euler Y rotation (`°`).
    pub shape_rot_y: NumberInputState,
    /// 3D Box/Shape Fill Euler Z rotation (`°`).
    pub shape_rot_z: NumberInputState,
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
    /// Atomic DFM drawer manipulator compliance selector (`12 nm` / `20 nm` / `Degraded`).
    pub dfm_compliance_select: SelectState,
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
    /// Custom Crystal & Unit-Cell Editor modal visibility.
    pub unit_cell_open: Signal<bool>,
    /// Revision counter bumped when fractional basis site rows or CIF provenance change.
    pub unit_cell_rev: Signal<u64>,
    /// Custom Crystal motif name draft input.
    pub unit_cell_name: TextFieldState,
    /// Custom Crystal unit-cell length `a` in active display length unit.
    pub unit_cell_a: NumberInputState,
    /// Custom Crystal unit-cell length `b` in active display length unit.
    pub unit_cell_b: NumberInputState,
    /// Custom Crystal unit-cell length `c` in active display length unit.
    pub unit_cell_c: NumberInputState,
    /// Custom Crystal inter-axial angle `α` (°).
    pub unit_cell_alpha: NumberInputState,
    /// Custom Crystal inter-axial angle `β` (°).
    pub unit_cell_beta: NumberInputState,
    /// Custom Crystal inter-axial angle `γ` (°).
    pub unit_cell_gamma: NumberInputState,
    /// Starter crystal preset selector inside the Unit-Cell Editor modal.
    pub unit_cell_template_select: SelectState,
    /// Editable fractional basis site rows & CIF provenance draft.
    pub unit_cell_draft: Rc<RefCell<crate::unit_cell_dialog::UnitCellEditorDraft>>,
    /// Scroll controller for the fractional basis site table inside the Unit-Cell Editor.
    pub unit_cell_sites_scroll: ScrollController,
    /// Scroll controller for the Unit-Cell Editor modal body.
    pub unit_cell_body_scroll: ScrollController,
    /// Selected starter index inside the New Machine wizard.
    pub new_machine_template: Signal<usize>,
    /// Optional custom machine name inside the New Machine wizard.
    pub new_machine_name: TextFieldState,
    /// Persistent text input for the Composable Atom Selection query bar.
    pub selection_query_input: TextFieldState,
    /// Persistent text input for naming a bookmarked `@set` atom selection.
    pub selection_set_name_input: TextFieldState,
    /// Monotonic counter bumped to request one-shot keyboard focus on the selection query input.
    pub selection_query_focus_rev: Signal<u64>,
    /// Last focus revision already consumed by the selection query input.
    pub selection_query_last_focus_rev: Rc<std::cell::Cell<u64>>,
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
    /// Whether the Simple-Mode Radial Tool Wheel overlay is currently open.
    pub radial_wheel_open: Signal<bool>,
    /// Optional viewport-local `(x, y)` center for the Radial Tool Wheel (`None` = viewport center).
    pub radial_wheel_pos: Signal<Option<(f32, f32)>>,
    /// Floating Guided Nanomachine Build Playbook visibility.
    pub playbook_open: Signal<bool>,
    /// Design Sweep primary parameter (Axis X) selector dropdown.
    pub sweep_param_select: SelectState,
    /// Last primary parameter name seeded into `sweep_min_input`/`sweep_max_input`.
    pub sweep_last_param: Rc<RefCell<Option<String>>>,
    /// Design Sweep Axis X minimum value input.
    pub sweep_min_input: NumberInputState,
    /// Design Sweep Axis X maximum value input.
    pub sweep_max_input: NumberInputState,
    /// Design Sweep optional secondary parameter (Axis Y) selector (`0 = None (1D)`).
    pub sweep_param_y_select: SelectState,
    /// Last secondary parameter name seeded into `sweep_min_y_input`/`sweep_max_y_input`.
    pub sweep_last_param_y: Rc<RefCell<Option<String>>>,
    /// Design Sweep Axis Y minimum value input.
    pub sweep_min_y_input: NumberInputState,
    /// Design Sweep Axis Y maximum value input.
    pub sweep_max_y_input: NumberInputState,
    /// Design Sweep optimization objective selector.
    pub sweep_objective_select: SelectState,
    /// Design Sweep initial sample count (`3..=15`).
    pub sweep_steps_input: NumberInputState,
    /// Design Sweep sequential Bayesian EI refinement steps (`0..=12`).
    pub sweep_bo_steps_input: NumberInputState,
    /// Design Sweep GP surrogate & Bayesian optimization toggle (`false` = uniform grid opt-out).
    pub sweep_surrogate_toggle: Signal<bool>,
    /// Design Sweep fast rigid kinematic PMF barrier evaluation toggle.
    pub sweep_include_pmf_toggle: Signal<bool>,
    /// Design Sweep fast rigid 300 K thermal jitter probe toggle.
    pub sweep_include_jitter_toggle: Signal<bool>,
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
            studio_tab: Signal::new(0),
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
            studio_motion_select: SelectState::new(Some(0)),
            studio_rail_loop_toggle: Signal::new(false),
            studio_rail_preview_u: Signal::new(0.0),
            studio_rail_scroll: ScrollController::new(0.0, 0.0),
            studio_body_scroll: ScrollController::new(0.0, 0.0),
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
            prefs_element_palette_select: SelectState::new(Some(prefs.element_palette.index())),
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
            prefs_design_surrogate_toggle: Signal::new(prefs.use_design_sweep_surrogate),
            prefs_yield_mode_select: SelectState::new(Some(prefs.chemical_yield_mode.index())),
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
            shape_rot_x: NumberInputState::new(0.0),
            shape_rot_y: NumberInputState::new(0.0),
            shape_rot_z: NumberInputState::new(0.0),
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
            dfm_compliance_select: SelectState::new(Some(0)),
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
            unit_cell_open: Signal::new(false),
            unit_cell_rev: Signal::new(0),
            unit_cell_name: TextFieldState::new("Hexagonal Boron Nitride (h-BN)"),
            unit_cell_a: NumberInputState::new(prefs.length_unit.from_angstrom_f32(2.504)),
            unit_cell_b: NumberInputState::new(prefs.length_unit.from_angstrom_f32(2.504)),
            unit_cell_c: NumberInputState::new(prefs.length_unit.from_angstrom_f32(6.661)),
            unit_cell_alpha: NumberInputState::new(90.0),
            unit_cell_beta: NumberInputState::new(90.0),
            unit_cell_gamma: NumberInputState::new(120.0),
            unit_cell_template_select: SelectState::new(Some(5)),
            unit_cell_draft: Rc::new(RefCell::new(
                crate::unit_cell_dialog::UnitCellEditorDraft::default(),
            )),
            unit_cell_sites_scroll: ScrollController::new(0.0, 0.0),
            unit_cell_body_scroll: ScrollController::new(0.0, 0.0),
            new_machine_template: Signal::new(1),
            new_machine_name: TextFieldState::new(""),
            selection_query_input: TextFieldState::new(""),
            selection_set_name_input: TextFieldState::new(""),
            selection_query_focus_rev: Signal::new(0),
            selection_query_last_focus_rev: Rc::new(std::cell::Cell::new(0)),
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
            radial_wheel_open: Signal::new(false),
            radial_wheel_pos: Signal::new(None),
            playbook_open: Signal::new(false),
            sweep_param_select: SelectState::new(Some(0)),
            sweep_last_param: Rc::new(RefCell::new(None)),
            sweep_min_input: NumberInputState::new(9.5),
            sweep_max_input: NumberInputState::new(14.5),
            sweep_param_y_select: SelectState::new(Some(0)),
            sweep_last_param_y: Rc::new(RefCell::new(None)),
            sweep_min_y_input: NumberInputState::new(18.0),
            sweep_max_y_input: NumberInputState::new(24.0),
            sweep_objective_select: SelectState::new(Some(0)),
            sweep_steps_input: NumberInputState::new(6.0),
            sweep_bo_steps_input: NumberInputState::new(4.0),
            sweep_surrogate_toggle: Signal::new(prefs.use_design_sweep_surrogate),
            sweep_include_pmf_toggle: Signal::new(true),
            sweep_include_jitter_toggle: Signal::new(false),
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
        self.close_radial_wheel();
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

    /// Opens the Radial Tool Wheel at viewport-local coordinates `pos` (or centered when `None`).
    pub fn open_radial_wheel(&self, pos: Option<(f32, f32)>) {
        self.close_part_context_menu();
        self.radial_wheel_pos.set(pos);
        self.radial_wheel_open.set(true);
    }

    /// Closes the Radial Tool Wheel if currently open.
    pub fn close_radial_wheel(&self) {
        self.radial_wheel_open.set(false);
    }

    /// Toggles the Radial Tool Wheel open/closed at viewport-local coordinates `pos`.
    pub fn toggle_radial_wheel(&self, pos: Option<(f32, f32)>) {
        if self.radial_wheel_open.get_untracked() {
            self.close_radial_wheel();
        } else {
            self.open_radial_wheel(pos);
        }
    }

    /// Returns whether the Radial Tool Wheel overlay is currently open.
    #[must_use]
    pub fn is_radial_wheel_open(&self) -> bool {
        self.radial_wheel_open.get_untracked()
    }

    /// Opens the universal `⌘K` Command Palette with a fresh query.
    pub fn open_command_palette(&self) {
        self.close_part_context_menu();
        self.close_radial_wheel();
        self.cmd_palette_query.set("");
        self.cmd_palette_idx.set(0);
        self.cmd_palette_open.set(true);
    }

    /// Opens the Studio Still (`F9`) & Turntable Capture modal.
    pub fn open_studio_capture_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        self.close_part_context_menu();
        self.close_radial_wheel();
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
            || self.unit_cell_open.get_untracked()
            || self.roundtrip_open.get_untracked()
            || self.cmd_palette_open.get_untracked()
    }

    /// Opens the Custom Crystal & Unit-Cell Editor modal, preloaded with the active Box Fill motif
    /// (or Hexagonal BN by default).
    pub fn open_unit_cell_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.export_open.get_untracked() {
            self.cancel_export_dialog(state);
        }
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.studio_open.set(false);
        self.shortcuts_open.set(false);
        self.new_machine_open.set(false);
        self.roundtrip_open.set(false);
        self.cmd_palette_open.set(false);
        let (unit, initial_motif) = {
            let st = state.borrow();
            let m = st
                .authoring
                .shape_spec
                .motif
                .to_static_motif()
                .map(|(m, _)| m)
                .unwrap_or_else(|_| eutactic_core::Motif::hexagonal_bn());
            (st.length_unit, m)
        };
        crate::unit_cell_dialog::load_motif_into_editor(self, &initial_motif, unit, None);
        self.unit_cell_open.set(true);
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
            EditablePartGeometry::Imported { .. }
            | EditablePartGeometry::PresetPart { .. }
            | EditablePartGeometry::CompoundCrystal => {}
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
        st.view.semantic_colors = applied.semantic_colors;
        st.view.element_palette = prefs.element_palette;
        st.gpu_dirty = true;
    }

    /// Switches the active 3D chemical element color palette immediately and persists it.
    pub fn set_element_palette(
        &self,
        palette: eutactic_core::ElementPalette,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        {
            let mut st = state.borrow_mut();
            st.view.element_palette = palette;
            st.preferences.element_palette = palette;
            st.save_preferences_if_enabled();
            st.gpu_dirty = true;
        }
        self.prefs_element_palette_select
            .selected_signal()
            .set(Some(palette.index()));
        self.bump_scene();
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
        self.sweep_surrogate_toggle
            .set(prefs.use_design_sweep_surrogate);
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
        self.prefs_element_palette_select
            .selected_signal()
            .set(Some(prefs.element_palette.index()));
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
        self.prefs_design_surrogate_toggle
            .set(prefs.use_design_sweep_surrogate);
        self.prefs_yield_mode_select
            .selected_signal()
            .set(Some(prefs.chemical_yield_mode.index()));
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
        let element_palette = eutactic_core::ElementPalette::from_index(
            self.prefs_element_palette_select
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
        let chemical_yield_mode = eutactic_core::ChemicalYieldMode::from_index(
            self.prefs_yield_mode_select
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
            element_palette,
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
            use_design_sweep_surrogate: self.prefs_design_surrogate_toggle.get_untracked(),
            chemical_yield_mode,
        }
        .sanitized()
    }

    /// Live-previews the current Preferences modal theme/accent/palette draft without persisting.
    pub fn preview_preferences_draft(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let draft = self.draft_preferences();
        self.apply_theme_preferences(&draft, state);
        self.bump_scene();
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

    /// Switches all eight local neural & surrogate draft controls in Preferences to their
    /// classical/off fallbacks without modifying theme or viewport settings (reversible with Cancel).
    pub fn disable_all_neural_preferences_draft(&self) {
        self.prefs_force_select
            .selected_signal()
            .set(Some(ForceModelKind::UffBaseline.index()));
        self.prefs_fire_warmstart_toggle.set(false);
        self.prefs_polar_charge_select
            .selected_signal()
            .set(Some(eutactic_phys::PartialChargeMode::Gasteiger.index()));
        self.prefs_yield_mode_select
            .selected_signal()
            .set(Some(eutactic_core::ChemicalYieldMode::Off.index()));
        self.prefs_reactive_select.selected_signal().set(Some(
            eutactic_phys::ReactiveBackendKind::LammpsAirebo.live_index(),
        ));
        self.prefs_cavity_ao_select
            .selected_signal()
            .set(Some(crate::cavity_ao::CavityAoMode::ClassicCpu.index()));
        self.prefs_denoise_toggle.set(false);
        self.prefs_design_surrogate_toggle.set(false);
    }

    /// Restores all eight local neural & surrogate draft controls in Preferences to their
    /// recommended factory defaults without modifying theme or viewport settings.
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
        self.prefs_yield_mode_select
            .selected_signal()
            .set(Some(def.chemical_yield_mode.index()));
        self.prefs_reactive_select
            .selected_signal()
            .set(Some(def.default_reactive_backend.live_index()));
        self.prefs_cavity_ao_select
            .selected_signal()
            .set(Some(def.cavity_ao_mode.index()));
        self.prefs_denoise_toggle.set(def.pathtrace_denoiser);
        self.prefs_design_surrogate_toggle
            .set(def.use_design_sweep_surrogate);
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
}

impl Default for WorkbenchUi {
    fn default() -> Self {
        Self::new()
    }
}

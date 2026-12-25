//! Shared application state and reactive UI signals for `eutactic-app`.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{BuildOutput, PresetKind, PresetParams, build_preset};
use eutactic_core::{
    Assembly, BuildBudget, DfmConfig, DfmReport, DrcConfig, DrcReport, PassivationStats, run_drc,
};
use eutactic_phys::{
    EnergyBreakdown, FireConfig, ForceFieldTopology, LammpsExportOptions, LammpsPotential,
    PmfCurve, Trajectory, evaluate_forces,
};
use lumina::{ColorScheme, PreferenceOverrides, Signal};
use lumina_ui::widgets::{NumberInputState, SelectState, ToastHost};
use web_time::Instant;

use crate::renderer::{
    AtomicRenderer, RenderStyle, SceneDiagnostics, ViewportLens, ViewportSettings,
};
use crate::worker::{BuildWorker, WorkerPayload};

/// Display unit for lengths in inspector and status bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

    /// Formats a length given in Ångströms into the active display unit.
    #[must_use]
    pub fn format_angstrom(self, val_a: f64) -> String {
        match self {
            Self::Nanometers => format!("{:.3} nm", val_a * 0.1),
            Self::Angstroms => format!("{:.2} Å", val_a),
        }
    }
}

/// Snapshot stored on Export dialog open so Cancel / Escape cleanly reverts previewed edits.
#[derive(Debug, Clone, Copy)]
pub struct ExportDraft {
    /// Selected potential index (`0` = AIREBO, `1` = AIREBO-M, `2` = Tersoff, `3` = Bonded Molecular).
    pub potential_idx: usize,
    /// Equilibration temperature in Kelvin.
    pub temperature_k: f32,
    /// NVT/NVE step count.
    pub steps: f32,
}

impl Default for ExportDraft {
    fn default() -> Self {
        Self {
            potential_idx: 3,
            temperature_k: 300.0,
            steps: 2_000.0,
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
            _ => LammpsPotential::Airebo,
        };
        let steps = (self.steps.max(0.0).round()) as usize;
        LammpsExportOptions {
            potential,
            temperature_k: f64::from(self.temperature_k.clamp(1.0, 5_000.0)),
            nvt_steps: steps,
            nve_steps: steps,
            ..LammpsExportOptions::default()
        }
    }
}

/// Single mutable workbench state cell shared across viewport, worker, and UI callbacks.
pub struct WorkbenchState {
    /// Active parametric preset configuration.
    pub params: PresetParams,
    /// Currently materialized assembly.
    pub assembly: Assembly,
    /// Latest Atomic DRC report for `assembly` at its active mate pose.
    pub drc: DrcReport,
    /// Active Atomic DFM tooltip/build-mode configuration.
    pub dfm_config: DfmConfig,
    /// Latest Atomic DFM 5-axis tooltip reachability report, if run.
    pub dfm: Option<DfmReport>,
    /// Passivation summary from the last build.
    pub passivation: PassivationStats,
    /// Per-atom strain energy (`eV/atom`) from the latest force evaluation or FIRE relaxation.
    pub per_atom_strain_ev: Vec<f32>,
    /// Per-atom net force magnitude (`eV/Å`) from the latest force evaluation or FIRE relaxation.
    pub per_atom_force_mag: Vec<f32>,
    /// Latest total/bond/angle/vdW energy and convergence breakdown.
    pub energy: EnergyBreakdown,
    /// Whether the active assembly has been relaxed via FIRE since its last build.
    pub is_relaxed: bool,
    /// Latest computed kinematic PMF sweep curve, if any.
    pub pmf_curve: Option<PmfCurve>,
    /// Loaded or recorded molecular trajectory for playback and thermal-jitter / RMSD analysis.
    pub trajectory: Option<Trajectory>,
    /// Active frame index within `trajectory`.
    pub traj_frame: usize,
    /// Whether trajectory playback is currently advancing frames.
    pub traj_playing: bool,
    /// Last trajectory playback frame advance timestamp.
    pub last_traj_tick: Instant,
    /// Last build or relaxation duration in milliseconds.
    pub last_build_ms: f64,
    /// Pending toast message emitted by the background worker for the UI thread to show.
    pub pending_toast: Option<(bool, String)>,
    /// Last build error message (e.g. circuit-breaker or invalid parameter), if any.
    pub build_error: Option<String>,
    /// Active viewport rendering settings (lens, cutaways, selection).
    pub view: ViewportSettings,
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
    /// Whether the camera should refit bounds on the next GPU upload.
    pub pending_refit: bool,
    /// Pointer drag tracking inside the 3D viewport.
    pub pointer_down: bool,
    /// Whether the current drag is panning (`Shift` or secondary mouse button).
    pub pan_mode: bool,
    /// Last pointer position in viewport-local logical pixels.
    pub last_pos: [f32; 2],
    /// Cumulative drag distance to distinguish clicks from orbits.
    pub drag_distance: f32,
    /// Rolling FPS measurement.
    pub fps: f32,
    /// Last frame timestamp for FPS calculation (`web_time::Instant` for `wasm32`).
    pub last_frame: Instant,
    /// Last HUD sync timestamp (throttled to ~10 Hz).
    pub last_hud_sync: Instant,
    /// Snapshot captured when the Export dialog opens so Cancel/Escape reverts cleanly.
    pub export_snapshot: Option<ExportDraft>,
}

impl WorkbenchState {
    /// Boots immediately into the DRC-clean Heteroatomic Strained-Shell Bearing (`C, Si, O, S, N, F, H`).
    #[must_use]
    pub fn new_default() -> Self {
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
        let now = Instant::now();

        Self {
            params,
            assembly: initial.assembly,
            drc: initial.drc,
            dfm_config: DfmConfig::default(),
            dfm: None,
            passivation: initial.passivation,
            per_atom_strain_ev: strain,
            per_atom_force_mag: fmag,
            energy,
            is_relaxed: false,
            pmf_curve: None,
            trajectory: None,
            traj_frame: 0,
            traj_playing: false,
            last_traj_tick: now,
            last_build_ms: build_ms,
            pending_toast: None,
            build_error: None,
            view: ViewportSettings::default(),
            selected_part: Some(0),
            length_unit: LengthUnit::Nanometers,
            renderer: None,
            worker: BuildWorker::new(),
            gpu_dirty: true,
            pending_refit: true,
            pointer_down: false,
            pan_mode: false,
            last_pos: [0.0, 0.0],
            drag_distance: 0.0,
            fps: 60.0,
            last_frame: now,
            last_hud_sync: now,
            export_snapshot: None,
        }
    }

    /// Re-runs Atomic DRC and force evaluation at the current kinematic mate pose.
    pub fn refresh_pose_and_drc(&mut self) {
        if self.assembly.atoms.len() <= 200_000 {
            self.drc = run_drc(&self.assembly, &DrcConfig::default());
        }
        if self.assembly.atoms.len() <= 50_000 {
            let topo = ForceFieldTopology::from_assembly(&self.assembly, &[]);
            let eval = evaluate_forces(&topo, &self.assembly.posed_positions());
            self.per_atom_strain_ev = eval.per_atom_strain_ev;
            self.per_atom_force_mag = eval.per_atom_force_mag;
            self.energy = eval.energy;
        }
        self.gpu_dirty = true;
    }

    /// Submits a background rebuild for `self.params`.
    pub fn request_rebuild(&mut self, refit: bool) {
        self.pending_refit = self.pending_refit || refit;
        self.build_error = None;
        self.is_relaxed = false;
        self.dfm = None;
        self.pmf_curve = None;
        self.trajectory = None;
        self.traj_frame = 0;
        self.traj_playing = false;
        self.worker.submit_build(self.params, 5_000_000);
    }

    /// Applies coordinate snapshot `frame_idx` from the active trajectory onto the 3D assembly.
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
            for mate in &mut self.assembly.mates {
                mate.set_scalar(0.0);
            }
            self.gpu_dirty = true;
        }
    }

    /// Submits a background FIRE energy minimization pass on the current assembly.
    pub fn request_relax(&mut self) {
        self.build_error = None;
        self.worker
            .submit_relax(self.assembly.clone(), FireConfig::default());
    }

    /// Submits a background kinematic PMF sweep along the primary movable mate.
    pub fn request_pmf_sweep(&mut self, samples: usize) {
        self.build_error = None;
        self.worker.submit_pmf(self.assembly.clone(), 0, samples);
    }

    /// Submits a background 5-axis Atomic DFM tooltip accessibility audit.
    pub fn request_dfm(&mut self) {
        self.build_error = None;
        self.worker
            .submit_dfm(self.assembly.clone(), self.dfm_config);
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
                }) => {
                    self.assembly = output.assembly;
                    self.drc = output.drc;
                    self.dfm = None;
                    self.passivation = output.passivation;
                    self.per_atom_strain_ev = initial_strain_ev;
                    self.per_atom_force_mag = initial_force_mag;
                    self.energy = initial_energy;
                    self.is_relaxed = false;
                    self.pmf_curve = None;
                    self.trajectory = None;
                    self.traj_frame = 0;
                    self.traj_playing = false;
                    self.last_build_ms = res.elapsed_ms;
                    self.build_error = None;
                    self.view.selected_atom = None;
                    self.selected_part = self.assembly.parts.first().map(|p| p.id);
                    self.gpu_dirty = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::Relaxed {
                    result,
                    drc,
                    trajectory,
                }) => {
                    for (atom, p) in self.assembly.atoms.iter_mut().zip(result.positions.iter()) {
                        atom.pos = [p.x, p.y, p.z];
                    }
                    for mate in &mut self.assembly.mates {
                        mate.set_scalar(0.0);
                    }
                    let delta = result.final_energy.total_ev - result.initial_energy.total_ev;
                    self.drc = drc;
                    self.per_atom_strain_ev = result.per_atom_strain_ev;
                    self.per_atom_force_mag = result.per_atom_force_mag;
                    self.energy = result.final_energy;
                    self.is_relaxed = true;
                    self.pmf_curve = None;
                    self.traj_frame = trajectory.frames.len().saturating_sub(1);
                    self.traj_playing = false;
                    self.trajectory = Some(trajectory);
                    self.last_build_ms = res.elapsed_ms;
                    self.pending_toast = Some((
                        false,
                        format!(
                            "FIRE relaxed ({} steps, {:.0} ms) · ΔE = {:.1} eV · max |F| = {:.2} eV/Å",
                            result.steps_taken,
                            res.elapsed_ms,
                            delta,
                            result.final_energy.max_force_ev_a
                        ),
                    ));
                    self.gpu_dirty = true;
                    state_changed = true;
                }
                Ok(WorkerPayload::Pmf(curve)) => {
                    if let Some(ref c) = curve {
                        self.pending_toast = Some((
                            false,
                            format!(
                                "PMF sweep ready ({:.0} ms) · barrier {:.2} meV",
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
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 1e-4 && dt < 1.0 {
            let inst_fps = 1.0 / dt;
            self.fps = self.fps * 0.88 + inst_fps * 0.12;
        }

        let cmd = if let Some(r) = self.renderer.as_mut() {
            if self.gpu_dirty {
                r.upload_assembly(
                    &self.assembly,
                    SceneDiagnostics {
                        drc: &self.drc,
                        dfm: self.dfm.as_ref(),
                        per_atom_strain: &self.per_atom_strain_ev,
                        per_atom_force: &self.per_atom_force_mag,
                    },
                    self.view,
                    self.pending_refit,
                );
                self.gpu_dirty = false;
                self.pending_refit = false;
            }
            Some(r.render(self.view))
        } else {
            None
        };

        (cmd, state_changed)
    }
}

/// Reactive UI signal bundle driving `lumina-ui` components cleanly without duplicating state.
#[derive(Clone)]
pub struct WorkbenchUi {
    /// Active dark/light appearance mode.
    pub dark_mode: Signal<bool>,
    /// Bottom Atomic DRC / Kinematic PMF drawer open state.
    pub drawer_open: Signal<bool>,
    /// Active bottom drawer tab (`0` = Atomic DRC, `1` = Kinematic PMF).
    pub drawer_tab: Signal<usize>,
    /// Export to LAMMPS modal open state.
    pub export_open: Signal<bool>,
    /// Revision bumped whenever the assembly, DRC, or selection changes.
    pub scene_rev: Signal<u64>,
    /// Revision bumped at low rate for status bar FPS / worker progress.
    pub hud_rev: Signal<u64>,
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
    /// Export modal potential dropdown state.
    pub export_pot_select: SelectState,
    /// Export modal temperature input state.
    pub export_temp_input: NumberInputState,
    /// Export modal step count input state.
    pub export_steps_input: NumberInputState,
    /// Split ratio for left assembly sidebar.
    pub left_split: Signal<f32>,
    /// Split ratio for right inspector sidebar.
    pub right_split: Signal<f32>,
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
    /// Toast notification host.
    pub toasts: ToastHost,
}

impl WorkbenchUi {
    /// Initializes all UI signals synchronized with the default Heteroatomic Bearing preset.
    #[must_use]
    pub fn new() -> Self {
        let hetero = eutactic_cad::HeteroatomicBearingParams::default();
        let draft = ExportDraft::default();
        Self {
            dark_mode: Signal::new(true),
            drawer_open: Signal::new(false),
            drawer_tab: Signal::new(0),
            export_open: Signal::new(false),
            scene_rev: Signal::new(0),
            hud_rev: Signal::new(0),
            preset_select: SelectState::new(Some(0)),
            style_select: SelectState::new(Some(0)),
            lens_select: SelectState::new(Some(0)),
            dfm_tooltip_select: SelectState::new(Some(0)),
            dfm_mode_select: SelectState::new(Some(0)),
            export_pot_select: SelectState::new(Some(draft.potential_idx)),
            export_temp_input: NumberInputState::new(draft.temperature_k),
            export_steps_input: NumberInputState::new(draft.steps),
            left_split: Signal::new(0.18),
            right_split: Signal::new(0.75),
            slice_x: Signal::new(1.0),
            slice_y: Signal::new(1.0),
            slice_z: Signal::new(1.0),
            cut_housing_toggle: Signal::new(false),
            hide_h_toggle: Signal::new(false),
            mate_val: Signal::new(0.0),
            traj_frame_sig: Signal::new(0.0),
            num_outer_r: NumberInputState::new(hetero.outer_radius_angstrom as f32),
            num_bore_r: NumberInputState::new(hetero.bore_radius_angstrom as f32),
            num_length: NumberInputState::new(hetero.housing_length_angstrom as f32),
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
            toasts: ToastHost::new(),
        }
    }

    /// Bumps the reactive scene revision signal.
    pub fn bump_scene(&self) {
        self.scene_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps the lightweight status-bar HUD revision signal.
    pub fn bump_hud(&self) {
        self.hud_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Toggles dark/light appearance and updates `lumina-ui` preference overrides.
    pub fn toggle_theme(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let next = !self.dark_mode.get_untracked();
        self.dark_mode.set(next);
        lumina_ui::set_preference_overrides(PreferenceOverrides {
            color_scheme: Some(if next {
                ColorScheme::Dark
            } else {
                ColorScheme::Light
            }),
            ..Default::default()
        });
        state.borrow_mut().view.is_dark = next;
        self.bump_scene();
    }

    /// Synchronizes inspector numeric inputs with the active preset parameters.
    pub fn sync_inspector_from_params(&self, params: PresetParams) {
        match params {
            PresetParams::HeteroatomicBearing(p) => {
                self.num_outer_r.sync(p.outer_radius_angstrom as f32);
                self.num_bore_r.sync(p.bore_radius_angstrom as f32);
                self.num_length.sync(p.housing_length_angstrom as f32);
                self.o_stripes_toggle.set(p.oxygen_stripes);
                self.si_shell_toggle.set(p.silicon_shell);
            }
            PresetParams::SleeveBearing(p) => {
                self.num_outer_r.sync(p.outer_radius_angstrom as f32);
                self.num_bore_r.sync(p.bore_radius_angstrom as f32);
                self.num_length.sync(p.housing_length_angstrom as f32);
                self.num_cnt_n.sync(p.shaft_cnt_n as f32);
                self.recon_toggle.set(p.reconstruct_100_dimers);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::TelescopingStrut(p) => {
                self.num_outer_r.sync(p.outer_cnt_n as f32);
                self.num_bore_r.sync(p.inner_cnt_n as f32);
                self.num_length.sync(p.sleeve_length_angstrom as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::StewartArm(p) => {
                self.num_outer_r.sync(p.base_radius_angstrom as f32);
                self.num_bore_r.sync(p.platform_radius_angstrom as f32);
                self.num_length.sync(p.arm_height_angstrom as f32);
                self.num_pose_tx.sync(p.pose.tx_angstrom as f32);
                self.num_pose_ty.sync(p.pose.ty_angstrom as f32);
                self.num_pose_tz.sync(p.pose.tz_angstrom as f32);
                self.num_pose_rx.sync(p.pose.rx_deg as f32);
                self.num_pose_ry.sync(p.pose.ry_deg as f32);
                self.num_pose_rz.sync(p.pose.rz_deg as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk0Interlock(p) => {
                self.num_outer_r.sync(p.rod_width_angstrom as f32);
                self.num_length.sync(p.rod_length_angstrom as f32);
                self.num_bore_r.sync(p.initial_gap_angstrom as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk1Rotary(p) => {
                self.num_outer_r.sync(p.arm_length_angstrom as f32);
                self.num_bore_r.sync(p.bore_radius_angstrom as f32);
                self.num_cnt_n.sync(p.pivot_cnt_n as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::FlexureHinge(p) => {
                self.num_outer_r.sync(p.blade_length_angstrom as f32);
                self.num_bore_r.sync(p.blade_thickness_angstrom as f32);
                self.num_length.sync(p.depth_angstrom as f32);
                self.num_cnt_n.sync(p.tip_deflection_angstrom as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::InvoluteGear(p) => {
                self.num_outer_r.sync(p.pitch_radius_angstrom as f32);
                self.num_cnt_n.sync(p.tooth_count as f32);
                self.num_length.sync(p.face_width_angstrom as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::ConcaveChannel(p) => {
                self.num_outer_r.sync(p.span_angstrom as f32);
                self.num_length.sync(p.depth_angstrom as f32);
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
        if has_heteroatoms && pot_idx != 3 {
            pot_idx = 3;
            self.export_pot_select.selected_signal().set(Some(3));
        }
        let draft = ExportDraft {
            potential_idx: pot_idx,
            temperature_k: self.export_temp_input.get_untracked(),
            steps: self.export_steps_input.get_untracked(),
        };
        state.borrow_mut().export_snapshot = Some(draft);
        self.export_open.set(true);
    }

    /// Cancels the Export modal and reverts draft controls to the captured snapshot.
    pub fn cancel_export_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if let Some(snap) = state.borrow_mut().export_snapshot.take() {
            self.export_pot_select
                .selected_signal()
                .set(Some(snap.potential_idx));
            self.export_temp_input.set(snap.temperature_k);
            self.export_steps_input.set(snap.steps);
        }
        self.export_open.set(false);
    }

    /// Switches to a new preset and kicks off a cancel-safe background build.
    pub fn select_preset(&self, kind: PresetKind, state: &Rc<RefCell<WorkbenchState>>) {
        let new_params = PresetParams::default_for(kind);
        self.sync_inspector_from_params(new_params);
        {
            let mut st = state.borrow_mut();
            st.params = new_params;
            st.request_rebuild(true);
        }
        self.bump_scene();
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

    /// Applies the selected molecular representation style index.
    pub fn select_render_style(&self, idx: usize, state: &Rc<RefCell<WorkbenchState>>) {
        let mut st = state.borrow_mut();
        st.view.render_style = RenderStyle::from_index(idx);
        st.gpu_dirty = true;
        drop(st);
        self.bump_scene();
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
        eutactic_core::Passivant::BareActiveSite => 2,
    }
}

/// Converts a selector index back into a [`eutactic_core::Passivant`].
#[must_use]
pub const fn idx_to_passivant(idx: usize) -> eutactic_core::Passivant {
    match idx {
        1 => eutactic_core::Passivant::Fluorine,
        2 => eutactic_core::Passivant::BareActiveSite,
        _ => eutactic_core::Passivant::Hydrogen,
    }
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

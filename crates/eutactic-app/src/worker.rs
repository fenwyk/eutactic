//! Cancel-safe background worker for assembly builds, FIRE relaxation, thermal MD,
//! kinematic PMF sweeps, reactive mechanosynthesis, and Additive Nanofactory execution.
//!
//! Both native desktop (`std::thread::spawn`) and browser WebGPU (`wasm32` dedicated module
//! Web Worker in [`crate::wasm_worker`]) execute the exact same [`WorkerJob`] enum via
//! [`execute_worker_job`], preventing native-vs-WASM drift and keeping heavy computation off
//! the UI thread on both targets.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, FactoryTargetKind, FactoryTargetParams, PresetParams,
    ReactiveArmScale, ReactiveScenario, ReactiveSubboxParams, StewartWorkstationParams,
    attach_factory_downward_tooltip, build_factory_target, build_preset,
    build_reactive_subbox_full, build_recipe, build_stewart_workstation,
    compile_and_execute_factory,
};
use eutactic_core::{
    Assembly, AtomicCamPlan, BuildBudget, CamConfig, CarvedSubbox, ComplianceClass, DfmConfig,
    DfmReport, DrcConfig, DrcReport, MaterializeError, MechanosyntheticOp, SubboxConfig,
    SubboxShape, SweptDrcReport, SweptPoseSource, carve_reactive_subbox, run_atomic_dfm, run_drc,
    run_swept_drc, suggested_subbox_center,
};
use eutactic_phys::{
    BoundarySpringCalibration, EnergyBreakdown, FactoryExecutionConfig, FactoryExecutionReport,
    FireConfig, FlexureCalibrationSummary, FlexureProbeConfig, ForceFieldTopology, GpuFireSolver,
    LammpsPotential, LangevinConfig, LangevinResult, MachineSpec, MechanosynthConfig,
    MechanosynthStrokeReport, ModalElasticConfig, ModalPartBasis, MotifCache, MultibodySimulation,
    PartStiffnessReport, PmfCurve, ReactiveBackendKind, ReactiveDriveProtocol, ReactiveRunReport,
    RelaxationResult, StericCalibrationConfig, StiffnessProbeConfig, Trajectory,
    TwoScaleDeltaPotential, calibrate_machine_compliance, calibrate_steric_cell,
    calibrate_steric_cell_with_delta, compute_mate_pmf, compute_mate_pmf_with_delta,
    compute_part_stiffness_6x6, compute_part_stiffness_6x6_with_delta, enable_modal_elasticity,
    evaluate_forces, evaluate_forces_with_two_scale_delta, execute_mechanosynthetic_stroke,
    export_reactive_subbox_lammps_deck, relax_fire_cpu, relax_fire_cpu_recorded,
    relax_fire_cpu_recorded_with_delta, run_langevin_md_cpu, run_langevin_md_cpu_with_delta,
    run_neural_reactive_subbox, select_bundled_delta_for_assembly,
};
#[cfg(not(target_arch = "wasm32"))]
use eutactic_phys::{
    MlipClientConfig, MlipHttpClient, run_lammps_reactive_subbox, run_mlip_reactive_subbox,
};
use serde::{Deserialize, Serialize};
use web_time::Instant;

#[cfg(target_arch = "wasm32")]
use crate::wasm_worker::{WasmWorkerClient, WasmWorkerRequest};

/// Maximum atom count supported for in-app full-atomistic GPU/CPU MD runs (`MD` / `Atom MD`).
pub const MAX_GPU_MD_ATOMS: usize = 150_000;

thread_local! {
    static WORKER_AIREBO_PACK: RefCell<Option<Arc<TwoScaleDeltaPotential>>> = const { RefCell::new(None) };
    static WORKER_DFT_PACK: RefCell<Option<Arc<TwoScaleDeltaPotential>>> = const { RefCell::new(None) };
}

/// Compact serializable selector for the active [`TwoScaleDeltaPotential`], avoiding re-sending
/// bundled weight packs over Web Worker `postMessage` channels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeltaJobSpec {
    /// Classical UFF baseline only.
    None,
    /// Embedded `C/H` `AIREBO` two-scale Δ-NN pack.
    BundledAirebo,
    /// Embedded 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) `ORB-v3 + PBE-D3(BJ)` Δ-NN pack.
    BundledDftHetero,
    /// User-loaded custom Δ-NN pack serialized as JSON.
    CustomJson(String),
}

impl DeltaJobSpec {
    /// Encodes an optional active potential into a compact worker-transferable selector.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub fn from_delta(delta: Option<&TwoScaleDeltaPotential>) -> Self {
        let Some(d) = delta else {
            return Self::None;
        };
        if let Some(airebo) = cached_bundled_airebo()
            && airebo.metadata.name == d.metadata.name
            && airebo.supported_species_label() == d.supported_species_label()
        {
            return Self::BundledAirebo;
        }
        if let Some(dft) = cached_bundled_dft()
            && dft.metadata.name == d.metadata.name
            && dft.supported_species_label() == d.supported_species_label()
        {
            return Self::BundledDftHetero;
        }
        match serde_json::to_string(d) {
            Ok(json) => Self::CustomJson(json),
            Err(_) => Self::None,
        }
    }

    /// Resolves the selector inside the worker thread using cached embedded packs when applicable.
    #[must_use]
    pub fn resolve(&self) -> Option<Arc<TwoScaleDeltaPotential>> {
        match self {
            Self::None => None,
            Self::BundledAirebo => cached_bundled_airebo(),
            Self::BundledDftHetero => cached_bundled_dft(),
            Self::CustomJson(json) => TwoScaleDeltaPotential::from_json_str(json)
                .ok()
                .map(Arc::new),
        }
    }
}

fn cached_bundled_airebo() -> Option<Arc<TwoScaleDeltaPotential>> {
    WORKER_AIREBO_PACK.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = TwoScaleDeltaPotential::bundled_airebo_ch_v1()
                .ok()
                .map(Arc::new);
        }
        guard.clone()
    })
}

fn cached_bundled_dft() -> Option<Arc<TwoScaleDeltaPotential>> {
    WORKER_DFT_PACK.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
                .ok()
                .map(Arc::new);
        }
        guard.clone()
    })
}

/// On `wasm32`, encodes `delta` into a serializable [`DeltaJobSpec`] for Web Worker transfer;
/// on native, skips serialization because `native_delta: Option<Arc<TwoScaleDeltaPotential>>`
/// is moved directly across the thread boundary.
fn delta_spec_for_dispatch(delta: Option<&TwoScaleDeltaPotential>) -> DeltaJobSpec {
    #[cfg(target_arch = "wasm32")]
    {
        DeltaJobSpec::from_delta(delta)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = delta;
        DeltaJobSpec::None
    }
}

/// One evaluated point in a Parametric Design-Space Sweep (`Design Sweep` tab).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignSweepPoint {
    /// Swept parameter value.
    pub value: f64,
    /// Built atom count at this parameter value.
    pub atom_count: usize,
    /// Hard Atomic DRC error count (`0` = structurally valid).
    pub drc_errors: usize,
    /// Atomic DRC warning count.
    pub drc_warnings: usize,
    /// Minimum inter-part atomic clearance (`Å`), if multi-part.
    pub min_clearance_a: Option<f64>,
    /// UFF/Δ-NN potential energy normalized per atom (`eV/atom`).
    pub energy_per_atom_ev: f64,
}

/// Completed Parametric Design-Space Sweep & Auto-Optimization report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignSweepReport {
    /// Recipe `[params]` key swept.
    pub param_name: String,
    /// Plain-language display label.
    pub param_label: String,
    /// Unit string (e.g. `"Å"`).
    pub unit: String,
    /// Evaluated design points in ascending parameter order.
    pub points: Vec<DesignSweepPoint>,
    /// Index of the recommended optimal DRC-clean design point.
    pub best_idx: Option<usize>,
}

/// Unified serializable background CPU job executed identically on native worker threads and
/// the browser `wasm32` dedicated Web Worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerJob {
    /// Parametric built-in preset materialization + Atomic DRC + initial forces.
    Build {
        /// Preset parameters.
        params: PresetParams,
        /// Hard atom circuit-breaker budget.
        max_atoms: usize,
        /// Active Δ-NN selector (used on `wasm32` / serialized tests).
        delta: DeltaJobSpec,
    },
    /// Declarative `.eutactic.toml` / `.eutactic.json` compilation + DRC + initial forces.
    RecipeBuild {
        /// Parsed recipe AST.
        recipe: AssemblyRecipe,
        /// Hard atom circuit-breaker budget.
        max_atoms: usize,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// CPU FIRE relaxation (used for `< 1,500` atoms or when GPU compute is unavailable).
    RelaxCpu {
        /// Active assembly.
        assembly: Assembly,
        /// FIRE minimizer parameters.
        config: FireConfig,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// CPU 300 K BAOAB Langevin MD (used for `< 1,500` atoms or when GPU compute is unavailable).
    ThermalMdCpu {
        /// Active assembly.
        assembly: Assembly,
        /// Langevin MD parameters.
        config: LangevinConfig,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// General `6×6` Cartesian stiffness & 300 K thermal jitter probe.
    StiffnessProbe {
        /// Active assembly.
        assembly: Assembly,
        /// Part ID to probe.
        target_part: u16,
        /// Probe parameters.
        config: StiffnessProbeConfig,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// Kinematic PMF barrier sweep along a mate.
    Pmf {
        /// Active assembly.
        assembly: Assembly,
        /// Kinematic mate index.
        mate_index: usize,
        /// Sample count along the mate stroke.
        samples: usize,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// Per-joint PMF corrugation barrier measurement inside `Simulate`.
    JointPmf {
        /// Active assembly.
        assembly: Assembly,
        /// Joint index inside `MachineSpec::joints`.
        joint_idx: usize,
        /// Kinematic mate index.
        mate_index: usize,
        /// Sample count along the stroke.
        samples: usize,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// 5-axis mechanosynthetic Atomic DFM tooltip reachability audit.
    Dfm {
        /// Active assembly.
        assembly: Assembly,
        /// DFM tooltip & build-mode configuration.
        config: DfmConfig,
    },
    /// Reactive sub-box carve + M4 `6×6` boundary spring calibration.
    CarveSubbox {
        /// Optional built-in scenario override.
        scenario: Option<ReactiveScenario>,
        /// Source parent assembly when carving from the active scene.
        source_assembly: Assembly,
        /// Stewart arm stiffness scale.
        arm_scale: ReactiveArmScale,
    },
    /// Multiscale reactive coupling run (Offline Neural, LAMMPS AIREBO, MLIP HTTP, or Export Deck).
    ReactiveRun {
        /// Carved reactive sub-box.
        subbox: CarvedSubbox,
        /// Boundary spring calibration.
        calibration: BoundarySpringCalibration,
        /// Selected reactive backend.
        backend: ReactiveBackendKind,
        /// Localhost MLIP HTTP server endpoint URL.
        mlip_url: String,
    },
    /// M10 live reactive mechanosynthetic stroke (Offline Neural, LAMMPS, or MLIP HTTP).
    MechanosynthStroke {
        /// Parent assembly to carve and operate on.
        parent: Assembly,
        /// Transactional mechanosynthetic operation.
        op: MechanosyntheticOp,
        /// Execution backend and stiffness configuration.
        config: MechanosynthConfig,
    },
    /// M12 Atomic CAM compilation, live reactive motif-cache verification, and Stewart workstation build.
    FactoryBuild {
        /// Optional user active assembly (builds `preset_kind` when `None`).
        active_target: Option<Assembly>,
        /// Built-in showcase target preset.
        preset_kind: FactoryTargetKind,
        /// Stewart arm stiffness multiplier.
        stiffness_scale: f64,
        /// Reactive backend for novel motif verification.
        backend: ReactiveBackendKind,
        /// Localhost MLIP HTTP URL.
        mlip_url: String,
        /// Persistent motif cache carried across runs.
        cache: MotifCache,
    },
    /// `steric` PDK cell calibration sweep.
    StericCalibrate {
        /// Active assembly.
        assembly: Assembly,
        /// Kinematic mate index.
        mate_index: usize,
        /// Output filename slug.
        slug: String,
        /// Human-readable force-model label.
        model_label: String,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// Auto-calibrated `CompliantFlexure` stiffness/drag extraction.
    CalibrateCompliance {
        /// Active assembly.
        assembly: Assembly,
        /// Machine specification to calibrate.
        spec: MachineSpec,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
        /// Geometry revision cache key.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
    /// Craig–Bampton covalent modal-elasticity basis extraction.
    BuildModalModes {
        /// Active assembly.
        assembly: Assembly,
        /// Machine specification.
        spec: MachineSpec,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
        /// Geometry revision cache key.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
    /// Dynamic swept-envelope DRC along a kinematic mate.
    SweptDrcMate {
        /// Active assembly.
        assembly: Assembly,
        /// Kinematic mate index.
        mate_index: usize,
        /// Pose samples across the sweep.
        samples: usize,
    },
    /// Dynamic swept-envelope DRC over a coupled multibody rollout reconstructed from `spec`.
    SweptDrcMachine {
        /// Active assembly.
        assembly: Assembly,
        /// Multibody machine specification.
        spec: MachineSpec,
        /// Active global drive multiplier.
        drive_scale: f64,
        /// Total BAOAB steps to roll out.
        total_steps: usize,
        /// Number of pose samples across the rollout.
        samples: usize,
    },
    /// Dynamic swept-envelope DRC along an active trajectory.
    SweptDrcTrajectory {
        /// Active assembly.
        assembly: Assembly,
        /// Recorded trajectory.
        trajectory: Trajectory,
        /// Maximum sampled frames.
        max_samples: usize,
    },
    /// Off-thread Atomic DRC + force/strain evaluation at a scrubbed mate pose.
    PoseEval {
        /// Active assembly at the scrubbed pose.
        assembly: Assembly,
        /// Active Δ-NN selector.
        delta: DeltaJobSpec,
    },
    /// Parametric Design-Space Sweep across a recipe parameter range.
    DesignSweep {
        /// Active declarative recipe.
        recipe: AssemblyRecipe,
        /// Parameter key in `[params]`.
        param_name: String,
        /// Sweep minimum value.
        min_val: f64,
        /// Sweep maximum value.
        max_val: f64,
        /// Number of samples.
        samples: usize,
    },
}

/// Payload returned by a completed background job (shared identically across native and `wasm32`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerPayload {
    /// Parametric build + Atomic DRC + initial force/strain evaluation.
    Built {
        /// Built assembly + DRC + passivation stats.
        output: BuildOutput,
        /// Initial force & strain evaluation (skipped for >150k atom benchmark).
        initial_strain_ev: Vec<f32>,
        /// Initial force magnitudes (`eV/Å`).
        initial_force_mag: Vec<f32>,
        /// Initial energy breakdown.
        initial_energy: EnergyBreakdown,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed FIRE relaxation with updated coordinates, refreshed DRC, and playback trajectory.
    Relaxed {
        /// Relaxation convergence and strain/force telemetry.
        result: RelaxationResult,
        /// Refreshed Atomic DRC report on relaxed geometry.
        drc: DrcReport,
        /// Recorded FIRE minimization trajectory ready for playback & RMSD diffing.
        trajectory: Trajectory,
        /// Human-readable force model label used for this relaxation.
        model_label: String,
        /// Whether GPU compute acceleration ran this pass.
        used_gpu: bool,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed 300 K BAOAB Langevin thermal dynamics simulation.
    ThermalMd {
        /// Recorded thermal trajectory and thermodynamic telemetry.
        result: Box<LangevinResult>,
        /// Human-readable force model label used for this run.
        model_label: String,
        /// Whether GPU compute acceleration ran this pass.
        used_gpu: bool,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed general numerical `6×6` Cartesian stiffness/compliance and 300 K jitter probe.
    StiffnessMeasured {
        /// Empirical `6×6` stiffness tensor and 300 K thermal jitter report.
        report: Box<PartStiffnessReport>,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed kinematic PMF curve along a mate.
    Pmf {
        /// Swept PMF curve (if the assembly has a movable mate).
        curve: Option<PmfCurve>,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed Atomic DFM 5-axis tooltip accessibility report.
    Dfm(DfmReport),
    /// Completed dynamic swept-envelope collision & clearance audit report.
    SweptDrc(Box<SweptDrcReport>),
    /// Carved and spring-calibrated M5b reactive sub-box ready to inspect or run.
    ReactiveSubboxCarved {
        /// Carved sub-box with boundary roles and H caps.
        subbox: CarvedSubbox,
        /// Calibrated M4 `6×6` boundary spring parameters.
        calibration: Box<BoundarySpringCalibration>,
        /// Atomic DRC report for the carved sub-box.
        drc: DrcReport,
    },
    /// Completed live M5b reactive coupling trajectory (Offline Neural, LAMMPS AIREBO, or MLIP HTTP).
    ReactiveSubboxCompleted {
        /// Sub-box geometry and boundary roles.
        subbox: CarvedSubbox,
        /// Atomic DRC report for the sub-box.
        drc: DrcReport,
        /// Reactive trajectory, dynamic bond events, and tip forces.
        report: Box<ReactiveRunReport>,
    },
    /// Completed live M10 mechanosynthetic stroke ready for inspection or transactional commit.
    MechanosynthCompleted {
        /// Full stroke report including sub-box plan, trajectory, dynamic bond events, and outcome verdict.
        report: Box<MechanosynthStrokeReport>,
    },
    /// Completed live M12 Atomic CAM compilation + live reactive motif-cached nanofactory audit.
    FactoryBuildCompleted {
        /// Compiled layer-by-layer Atomic CAM plan.
        plan: Box<AtomicCamPlan>,
        /// Complete quantitative reliability, provenance, and 0-error DRC report.
        report: Box<FactoryExecutionReport>,
        /// Updated symmetry-hashed motif cache retaining all live-verified entries.
        cache: Box<MotifCache>,
        /// 17-part 6-DOF Stewart workstation + downward mechanosynthetic tooltip probe hosting the workpiece.
        workstation: Box<Assembly>,
        /// Part ID of the downward tooltip probe rigidly attached to the End-Effector Platform (`Part 1`).
        tooltip_part_id: u16,
        /// Rest-pose Z coordinate (`Å`) of the downward tooltip's active apex.
        tooltip_apex_z: f64,
    },
    /// Completed background `steric` PDK calibration ready to save to disk or browser download.
    StericCalibrated {
        /// Suggested output filename (`<slug>_calibrated.json`).
        filename: String,
        /// Pretty-printed drop-in `steric-sim` `CalibratedMaterial` JSON.
        json: String,
        /// Effective force-model label used during calibration.
        model_label: String,
        /// Fitted linear steric wall stiffness in `N/m`.
        stiffness_npm: f64,
        /// Fit `R^2` (anharmonic if available, otherwise linear).
        r_squared: f64,
    },
    /// Completed automatic per-joint PMF corrugation barrier measurement in `Simulate`.
    JointPmfMeasured {
        /// Index into `MultibodySimulation::spec.joints`.
        joint_idx: usize,
        /// Measured peak-to-peak PMF barrier in `meV`.
        barrier_mev: f64,
        /// Effective force-model label used during the sweep.
        model_label: String,
        /// Optional fallback notice when Δ-NN weights did not cover an element.
        force_model_notice: Option<String>,
    },
    /// Completed off-thread Atomic DRC + force/strain evaluation after kinematic mate scrubbing.
    PoseEvaluated {
        /// Updated Atomic DRC report at the scrubbed pose (if `<= 200_000` atoms).
        drc: Option<DrcReport>,
        /// Updated per-atom strain energy (`eV/atom`).
        strain_ev: Vec<f32>,
        /// Updated per-atom residual force magnitudes (`eV/Å`).
        force_mag: Vec<f32>,
        /// Updated total potential energy breakdown.
        energy: EnergyBreakdown,
        /// Plain-language fallback notice if the selected Δ-potential skipped unsupported elements.
        force_model_notice: Option<String>,
    },
    /// Completed off-thread self-contained Engineering Review Package export.
    EngineeringPackageExported {
        /// Destination output folder path.
        out_dir: std::path::PathBuf,
        /// Number of files written to disk.
        files_written: usize,
        /// Whether all quantitative DRC/DFM/swept gates passed.
        passed_all_gates: bool,
    },
    /// Completed off-thread Parametric Design-Space Sweep & Auto-Optimizer report.
    DesignSweepCompleted(DesignSweepReport),
    /// Completed off-thread `CompliantFlexure` atomistic compliance calibration.
    ComplianceCalibrated {
        /// Updated machine specification with calibrated `stiffness_si` & `cubic_stiffness_si`.
        spec: Box<MachineSpec>,
        /// Per-flexure calibration summaries.
        summaries: Vec<FlexureCalibrationSummary>,
        /// Geometry revision used to key the cache.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
    /// Completed off-thread Craig–Bampton covalent modal-elasticity extraction.
    ModalModesBuilt {
        /// Extracted covalent elastic bases per deformable part.
        bases: Vec<ModalPartBasis>,
        /// Geometry revision used to key the cache.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
}

/// Completed background job envelope.
#[derive(Debug)]
pub struct WorkerJobResult {
    /// Monotonic job ID used to drop stale superseded completions.
    pub job_id: u64,
    /// Elapsed wall-clock time in milliseconds.
    pub elapsed_ms: f64,
    /// Result payload or build error.
    pub outcome: Result<WorkerPayload, MaterializeError>,
}

fn is_cancelled(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

fn resolve_delta_for_elements<'a>(
    delta: Option<&'a TwoScaleDeltaPotential>,
    elements: &[eutactic_core::Element],
) -> (Option<&'a TwoScaleDeltaPotential>, String, Option<String>) {
    match delta {
        Some(d) => match d.check_elements_supported(elements) {
            Ok(()) => (Some(d), "Two-Scale Δ-NN".to_string(), None),
            Err(el) => (
                None,
                "UFF Baseline".to_string(),
                Some(unsupported_element_notice(d, el)),
            ),
        },
        None => (None, "UFF Baseline".to_string(), None),
    }
}

/// Single shared executor for all CPU [`WorkerJob`] variants, called identically by native
/// worker threads and the browser `wasm32` dedicated Web Worker.
pub fn execute_worker_job(
    job_id: u64,
    job: WorkerJob,
    native_delta: Option<Arc<TwoScaleDeltaPotential>>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<WorkerPayload, MaterializeError> {
    if is_cancelled(cancel.as_ref()) {
        return Err(MaterializeError::Cancelled);
    }

    match job {
        WorkerJob::Build {
            params,
            max_atoms,
            delta,
        } => {
            let budget = BuildBudget { max_atoms, cancel };
            let output = build_preset(&params, &budget)?;
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (strain, fmag, energy, notice) =
                evaluate_initial_assembly(&output.assembly, delta_arc.as_deref());
            Ok(WorkerPayload::Built {
                output,
                initial_strain_ev: strain,
                initial_force_mag: fmag,
                initial_energy: energy,
                force_model_notice: notice,
            })
        }
        WorkerJob::RecipeBuild {
            recipe,
            max_atoms,
            delta,
        } => {
            let budget = BuildBudget { max_atoms, cancel };
            let output = build_recipe(&recipe, &budget)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (strain, fmag, energy, notice) =
                evaluate_initial_assembly(&output.assembly, delta_arc.as_deref());
            Ok(WorkerPayload::Built {
                output,
                initial_strain_ev: strain,
                initial_force_mag: fmag,
                initial_energy: energy,
                force_model_notice: notice,
            })
        }
        WorkerJob::RelaxCpu {
            mut assembly,
            config,
            delta,
        } => {
            if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: MAX_GPU_MD_ATOMS,
                });
            }
            let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
            let posed = assembly.posed_positions();
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (active_delta, model_label, notice) =
                resolve_delta_for_elements(delta_arc.as_deref(), &elements);
            let (result, trajectory) = if let Some(d) = active_delta {
                relax_fire_cpu_recorded_with_delta(
                    &topo, &posed, &elements, &part_ids, d, &config, 24,
                )
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?
            } else {
                relax_fire_cpu_recorded(&topo, &posed, &config, 24)
            };
            for (atom, p) in assembly.atoms.iter_mut().zip(result.positions.iter()) {
                atom.pos = [p.x, p.y, p.z];
            }
            for mate in &mut assembly.mates {
                mate.set_scalar(0.0);
            }
            let drc = run_drc(&assembly, &DrcConfig::default());
            Ok(WorkerPayload::Relaxed {
                result,
                drc,
                trajectory,
                model_label,
                used_gpu: false,
                force_model_notice: notice,
            })
        }
        WorkerJob::ThermalMdCpu {
            assembly,
            config,
            delta,
        } => {
            if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: MAX_GPU_MD_ATOMS,
                });
            }
            let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
            let posed_raw = assembly.posed_positions();
            let posed = if !config.drives.is_empty() {
                relax_fire_cpu(
                    &topo,
                    &posed_raw,
                    &FireConfig {
                        max_steps: 30,
                        ..FireConfig::default()
                    },
                )
                .positions
            } else {
                posed_raw
            };
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (active_delta, model_label, notice) =
                resolve_delta_for_elements(delta_arc.as_deref(), &elements);
            let result = if let Some(d) = active_delta {
                run_langevin_md_cpu_with_delta(
                    &topo, &posed, None, &elements, &part_ids, d, &config,
                )
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?
            } else {
                run_langevin_md_cpu(&topo, &posed, None, &config)
            };
            Ok(WorkerPayload::ThermalMd {
                result: Box::new(result),
                model_label,
                used_gpu: false,
                force_model_notice: notice,
            })
        }
        WorkerJob::StiffnessProbe {
            assembly,
            target_part,
            config,
            delta,
        } => {
            if assembly.atoms.len() > 100_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 100_000,
                });
            }
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (active_delta, _, notice) =
                resolve_delta_for_elements(delta_arc.as_deref(), &elements);
            let report = if let Some(d) = active_delta {
                compute_part_stiffness_6x6_with_delta(&assembly, target_part, &config, d)
            } else {
                compute_part_stiffness_6x6(&assembly, target_part, &config)
            }
            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WorkerPayload::StiffnessMeasured {
                report: Box::new(report),
                force_model_notice: notice,
            })
        }
        WorkerJob::Pmf {
            assembly,
            mate_index,
            samples,
            delta,
        } => {
            if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: MAX_GPU_MD_ATOMS,
                });
            }
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (active_delta, _, notice) =
                resolve_delta_for_elements(delta_arc.as_deref(), &elements);
            let curve = if let Some(d) = active_delta {
                compute_mate_pmf_with_delta(&assembly, mate_index, samples, 0, d)
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?
            } else {
                compute_mate_pmf(&assembly, mate_index, samples, 0)
            };
            Ok(WorkerPayload::Pmf {
                curve,
                force_model_notice: notice,
            })
        }
        WorkerJob::JointPmf {
            assembly,
            joint_idx,
            mate_index,
            samples,
            delta,
        } => {
            if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: MAX_GPU_MD_ATOMS,
                });
            }
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (active_delta, _, notice) =
                resolve_delta_for_elements(delta_arc.as_deref(), &elements);
            let (curve, model_label) = if let Some(d) = active_delta {
                let c = compute_mate_pmf_with_delta(&assembly, mate_index, samples, 0, d)
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                (
                    c,
                    format!("Two-Scale Δ-NN ({})", d.supported_species_label()),
                )
            } else {
                (
                    compute_mate_pmf(&assembly, mate_index, samples, 0),
                    "UFF Baseline".to_string(),
                )
            };
            let Some(c) = curve else {
                return Err(MaterializeError::InvalidParameters(
                    "Selected joint does not map to a movable kinematic mate for PMF measurement."
                        .to_string(),
                ));
            };
            Ok(WorkerPayload::JointPmfMeasured {
                joint_idx,
                barrier_mev: (c.barrier_ev * 1_000.0).max(0.0),
                model_label,
                force_model_notice: notice,
            })
        }
        WorkerJob::Dfm { assembly, config } => {
            if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: MAX_GPU_MD_ATOMS,
                });
            }
            let report = run_atomic_dfm(&assembly, &config);
            Ok(WorkerPayload::Dfm(report))
        }
        WorkerJob::CarveSubbox {
            scenario,
            source_assembly,
            arm_scale,
        } => {
            let budget = BuildBudget {
                max_atoms: 500_000,
                cancel,
            };
            let (subbox, calibration, drc) = if let Some(scen) = scenario {
                let built = build_reactive_subbox_full(
                    ReactiveSubboxParams {
                        scenario: scen,
                        arm_scale,
                        ..ReactiveSubboxParams::default()
                    },
                    &budget,
                )?;
                (built.subbox, built.calibration, built.build.drc)
            } else {
                let center = suggested_subbox_center(&source_assembly);
                let carved = carve_reactive_subbox(
                    &source_assembly,
                    &SubboxConfig {
                        center,
                        shape: SubboxShape::Sphere {
                            radius_angstrom: 9.0,
                        },
                        ..SubboxConfig::default()
                    },
                );
                let mech = arm_scale.mechanics_report();
                let cal =
                    BoundarySpringCalibration::from_stiffness_6x6(&carved, mech.stiffness_6x6);
                let drc = run_drc(&carved.assembly, &DrcConfig::default());
                (carved, cal, drc)
            };
            Ok(WorkerPayload::ReactiveSubboxCarved {
                subbox,
                calibration: Box::new(calibration),
                drc,
            })
        }
        WorkerJob::ReactiveRun {
            subbox,
            calibration,
            backend,
            mlip_url,
        } => {
            let protocol = ReactiveDriveProtocol::default();
            let drc = run_drc(&subbox.assembly, &DrcConfig::default());
            match backend {
                ReactiveBackendKind::NeuralMechanosynth => {
                    let report = run_neural_reactive_subbox(&subbox, &calibration, &protocol, None)
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                    Ok(WorkerPayload::ReactiveSubboxCompleted {
                        subbox,
                        drc,
                        report: Box::new(report),
                    })
                }
                ReactiveBackendKind::LammpsAirebo => {
                    #[cfg(target_arch = "wasm32")]
                    {
                        let _ = (job_id, mlip_url);
                        return Err(MaterializeError::InvalidParameters(
                            "In the browser, select Offline Neural (C/H/Ge) or Export Deck (local LAMMPS requires desktop)."
                                .to_string(),
                        ));
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let work_dir = std::env::temp_dir().join(format!("eutactic_m5b_{job_id}"));
                        let report = run_lammps_reactive_subbox(
                            &subbox,
                            &calibration,
                            &protocol,
                            &work_dir,
                            None,
                            None,
                        )
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        Ok(WorkerPayload::ReactiveSubboxCompleted {
                            subbox,
                            drc,
                            report: Box::new(report),
                        })
                    }
                }
                ReactiveBackendKind::MlipHttp => {
                    #[cfg(target_arch = "wasm32")]
                    {
                        let _ = mlip_url;
                        return Err(MaterializeError::InvalidParameters(
                            "In the browser, select Offline Neural (C/H/Ge) or Export Deck (localhost MLIP sockets require desktop)."
                                .to_string(),
                        ));
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let client = MlipHttpClient::new(MlipClientConfig {
                            endpoint_url: mlip_url,
                            ..MlipClientConfig::default()
                        })
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        let report =
                            run_mlip_reactive_subbox(&subbox, &calibration, &protocol, &client)
                                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        Ok(WorkerPayload::ReactiveSubboxCompleted {
                            subbox,
                            drc,
                            report: Box::new(report),
                        })
                    }
                }
                ReactiveBackendKind::ExportOnly => {
                    let _deck = export_reactive_subbox_lammps_deck(
                        &subbox,
                        &calibration,
                        &protocol,
                        LammpsPotential::Airebo,
                        None,
                    )
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                    Ok(WorkerPayload::ReactiveSubboxCarved {
                        subbox,
                        calibration: Box::new(calibration),
                        drc,
                    })
                }
            }
        }
        WorkerJob::MechanosynthStroke { parent, op, config } => {
            #[cfg(target_arch = "wasm32")]
            if config.backend != ReactiveBackendKind::NeuralMechanosynth {
                return Err(MaterializeError::InvalidParameters(
                    "In the browser, select Offline Neural (C/H/Ge) for live mechanosynthesis (LAMMPS and localhost MLIP sockets require desktop)."
                        .to_string(),
                ));
            }
            let work_dir = std::env::temp_dir().join(format!("eutactic_m10_ui_{job_id}"));
            let report = execute_mechanosynthetic_stroke(&parent, op, &config, &work_dir)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WorkerPayload::MechanosynthCompleted {
                report: Box::new(report),
            })
        }
        WorkerJob::FactoryBuild {
            active_target,
            preset_kind,
            stiffness_scale,
            backend,
            mlip_url,
            mut cache,
        } => {
            #[cfg(target_arch = "wasm32")]
            if backend != ReactiveBackendKind::NeuralMechanosynth {
                return Err(MaterializeError::InvalidParameters(
                    "In the browser, select Offline Neural (C/H/Ge) for live motif verification (LAMMPS and localhost MLIP sockets require desktop)."
                        .to_string(),
                ));
            }
            let budget = BuildBudget {
                max_atoms: 120_000,
                cancel: cancel.clone(),
            };
            let target_assembly = if let Some(asm) = active_target {
                asm
            } else {
                build_factory_target(
                    FactoryTargetParams {
                        kind: preset_kind,
                        ..FactoryTargetParams::default()
                    },
                    &budget,
                )?
                .assembly
            };
            let cam_cfg = CamConfig {
                compliance: ComplianceClass::from_stiffness_scale(stiffness_scale),
                check_dfm_reach: false,
                ..CamConfig::default()
            };
            let exec_cfg = FactoryExecutionConfig {
                backend,
                mlip_url,
                stiffness_scale,
                use_heteroatomic_ge_tips: backend.supports_germanium_tips(),
                work_dir: std::env::temp_dir().join("eutactic_m12_app_factory"),
                ..FactoryExecutionConfig::default()
            };
            let (plan, report) =
                compile_and_execute_factory(&target_assembly, &cam_cfg, &exec_cfg, &mut cache)
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;

            if is_cancelled(cancel.as_ref()) {
                return Err(MaterializeError::Cancelled);
            }

            let mut ws_out =
                build_stewart_workstation(StewartWorkstationParams::default(), &budget)?;
            let (tooltip_part_id, tooltip_apex_z) =
                attach_factory_downward_tooltip(&mut ws_out.assembly, &budget)?;

            Ok(WorkerPayload::FactoryBuildCompleted {
                plan: Box::new(plan),
                report: Box::new(report),
                cache: Box::new(cache),
                workstation: Box::new(ws_out.assembly),
                tooltip_part_id,
                tooltip_apex_z,
            })
        }
        WorkerJob::StericCalibrate {
            assembly,
            mate_index,
            slug,
            model_label,
            delta,
        } => {
            let cfg = StericCalibrationConfig {
                name: format!("eutactic-{slug}-300k"),
                samples: 19,
                relax_steps: 12,
                ..StericCalibrationConfig::default()
            };
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let report = if let Some(ref d) = delta_arc {
                calibrate_steric_cell_with_delta(&assembly, mate_index, &cfg, d)
            } else {
                calibrate_steric_cell(&assembly, mate_index, &cfg)
            }
            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            let json = report
                .to_steric_json()
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            let r_squared = report
                .material
                .anharmonic_pmf_fit
                .map(|a| a.r_squared)
                .or_else(|| report.material.pmf_fit.map(|f| f.r_squared))
                .unwrap_or(0.0);
            Ok(WorkerPayload::StericCalibrated {
                filename: format!("{slug}_calibrated.json"),
                json,
                model_label,
                stiffness_npm: report.material.steric_stiffness_npm,
                r_squared,
            })
        }
        WorkerJob::CalibrateCompliance {
            assembly,
            mut spec,
            delta,
            geometry_rev,
            force_model_key,
        } => {
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let auto_delta = if delta_arc.is_none() {
                select_bundled_delta_for_assembly(&assembly)
            } else {
                None
            };
            let delta_ref = delta_arc.as_deref().or(auto_delta.as_ref());
            let cfg = FlexureProbeConfig::default();
            let summaries = calibrate_machine_compliance(&assembly, &mut spec, &cfg, delta_ref)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WorkerPayload::ComplianceCalibrated {
                spec: Box::new(spec),
                summaries,
                geometry_rev,
                force_model_key,
            })
        }
        WorkerJob::BuildModalModes {
            assembly,
            mut spec,
            delta,
            geometry_rev,
            force_model_key,
        } => {
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let auto_delta = if delta_arc.is_none() {
                select_bundled_delta_for_assembly(&assembly)
            } else {
                None
            };
            let delta_ref = delta_arc.as_deref().or(auto_delta.as_ref());
            let cfg = ModalElasticConfig::default();
            let bases = enable_modal_elasticity(&assembly, &mut spec, &[], &cfg, delta_ref)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WorkerPayload::ModalModesBuilt {
                bases,
                geometry_rev,
                force_model_key,
            })
        }
        WorkerJob::SweptDrcMate {
            assembly,
            mate_index,
            samples,
        } => {
            let report = run_swept_drc(
                &assembly,
                &SweptPoseSource::MateSweep {
                    mate_idx: mate_index,
                    samples,
                },
                &DrcConfig::default(),
            );
            Ok(WorkerPayload::SweptDrc(Box::new(report)))
        }
        WorkerJob::SweptDrcMachine {
            assembly,
            spec,
            drive_scale,
            total_steps,
            samples,
        } => {
            let mut sim = MultibodySimulation::new(&assembly, spec)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            sim.drive_scale = drive_scale;
            let report = sim
                .sample_swept_envelope(&assembly, total_steps, samples, &DrcConfig::default())
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WorkerPayload::SweptDrc(Box::new(report)))
        }
        WorkerJob::SweptDrcTrajectory {
            assembly,
            trajectory,
            max_samples,
        } => {
            let report = trajectory.run_swept_drc(&assembly, max_samples, &DrcConfig::default());
            Ok(WorkerPayload::SweptDrc(Box::new(report)))
        }
        WorkerJob::PoseEval { assembly, delta } => {
            let n = assembly.atoms.len();
            let drc = if n <= 200_000 {
                Some(run_drc(&assembly, &DrcConfig::default()))
            } else {
                None
            };
            if is_cancelled(cancel.as_ref()) {
                return Err(MaterializeError::Cancelled);
            }
            let delta_arc = native_delta.or_else(|| delta.resolve());
            let (strain_ev, force_mag, energy, force_model_notice) = if n <= 50_000 {
                evaluate_initial_assembly(&assembly, delta_arc.as_deref())
            } else {
                let notice = delta_arc.as_deref().and_then(|d| {
                    let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
                    d.check_elements_supported(&elements)
                        .err()
                        .map(|el| unsupported_element_notice(d, el))
                });
                (Vec::new(), Vec::new(), EnergyBreakdown::default(), notice)
            };
            if is_cancelled(cancel.as_ref()) {
                return Err(MaterializeError::Cancelled);
            }
            Ok(WorkerPayload::PoseEvaluated {
                drc,
                strain_ev,
                force_mag,
                energy,
                force_model_notice,
            })
        }
        WorkerJob::DesignSweep {
            recipe,
            param_name,
            min_val,
            max_val,
            samples,
        } => {
            let n = samples.clamp(3, 15);
            let lo = min_val.min(max_val);
            let hi = min_val.max(max_val);
            let (param_label, unit) = recipe.params.get(&param_name).map_or_else(
                || (param_name.clone(), String::new()),
                |p| {
                    (
                        p.label.clone().unwrap_or_else(|| param_name.clone()),
                        p.unit.clone().unwrap_or_default(),
                    )
                },
            );
            let budget = BuildBudget {
                cancel: cancel.clone(),
                ..BuildBudget::default()
            };
            let mut points = Vec::with_capacity(n);
            for i in 0..n {
                if is_cancelled(cancel.as_ref()) {
                    return Err(MaterializeError::Cancelled);
                }
                let t = if n <= 1 {
                    0.0
                } else {
                    (i as f64) / ((n - 1) as f64)
                };
                let val = lo + (hi - lo) * t;
                let mut trial = recipe.clone();
                if let Some(p) = trial.params.get_mut(&param_name) {
                    p.value = val;
                    if let Some(mn) = p.min
                        && val < mn
                    {
                        p.min = Some(val);
                    }
                    if let Some(mx) = p.max
                        && val > mx
                    {
                        p.max = Some(val);
                    }
                }
                let built = build_recipe(&trial, &budget)
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                let atom_count = built.assembly.atoms.len();
                let topo = ForceFieldTopology::from_assembly(&built.assembly, &[]);
                let posed = built.assembly.posed_positions();
                let eval = evaluate_forces(&topo, &posed);
                let energy_per_atom_ev = if atom_count > 0 {
                    eval.energy.total_ev / (atom_count as f64)
                } else {
                    0.0
                };
                points.push(DesignSweepPoint {
                    value: val,
                    atom_count,
                    drc_errors: built.drc.error_count,
                    drc_warnings: built.drc.warning_count,
                    min_clearance_a: built.drc.min_inter_part_clearance_angstrom,
                    energy_per_atom_ev,
                });
            }

            let best_idx = points
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.drc_errors
                        .cmp(&b.drc_errors)
                        .then_with(|| {
                            let ga = a.min_clearance_a.map_or(0.0, |g| (g - 3.45).abs());
                            let gb = b.min_clearance_a.map_or(0.0, |g| (g - 3.45).abs());
                            ga.total_cmp(&gb)
                        })
                        .then_with(|| a.energy_per_atom_ev.total_cmp(&b.energy_per_atom_ev))
                })
                .map(|(i, _)| i);

            Ok(WorkerPayload::DesignSweepCompleted(DesignSweepReport {
                param_name,
                param_label,
                unit,
                points,
                best_idx,
            }))
        }
    }
}

/// Non-blocking worker keeping heavy builds, FIRE relaxation, and PMF sweeps off the UI thread.
pub struct BuildWorker {
    next_job_id: u64,
    active_cancel: Option<Arc<AtomicBool>>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: std::sync::mpsc::Receiver<WorkerJobResult>,
    #[cfg(not(target_arch = "wasm32"))]
    tx: std::sync::mpsc::Sender<WorkerJobResult>,
    #[cfg(target_arch = "wasm32")]
    wasm_completed: std::rc::Rc<RefCell<std::collections::VecDeque<WorkerJobResult>>>,
    #[cfg(target_arch = "wasm32")]
    wasm_client: WasmWorkerClient,
    in_flight: Option<(u64, &'static str)>,
}

impl Default for BuildWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildWorker {
    /// Creates a new background worker.
    #[must_use]
    pub fn new() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let (tx, rx) = std::sync::mpsc::channel();
        #[cfg(target_arch = "wasm32")]
        let wasm_completed = std::rc::Rc::new(RefCell::new(std::collections::VecDeque::new()));
        #[cfg(target_arch = "wasm32")]
        let wasm_client = WasmWorkerClient::new(std::rc::Rc::clone(&wasm_completed));
        Self {
            next_job_id: 1,
            active_cancel: None,
            #[cfg(not(target_arch = "wasm32"))]
            rx,
            #[cfg(not(target_arch = "wasm32"))]
            tx,
            #[cfg(target_arch = "wasm32")]
            wasm_completed,
            #[cfg(target_arch = "wasm32")]
            wasm_client,
            in_flight: None,
        }
    }

    /// Returns the human-readable status label if a background job is running.
    #[must_use]
    pub const fn busy_label(&self) -> Option<&'static str> {
        match self.in_flight {
            Some((_, lbl)) => Some(lbl),
            None => None,
        }
    }

    /// Returns `true` while any background job is in flight.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }

    fn alloc_job(&mut self, label: &'static str) -> (u64, Arc<AtomicBool>) {
        if let Some(prev) = self.active_cancel.take() {
            prev.store(true, Ordering::Relaxed);
        }
        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1);
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        self.in_flight = Some((job_id, label));
        (job_id, cancel)
    }

    fn submit_job(
        &mut self,
        label: &'static str,
        job: WorkerJob,
        native_delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let (job_id, cancel) = self.alloc_job(label);
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (cancel, native_delta);
            self.wasm_client.submit(WasmWorkerRequest { job_id, job });
            job_id
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dispatch_native(job_id, move || {
                execute_worker_job(job_id, job, native_delta, Some(cancel))
            });
            job_id
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn dispatch_native<F>(&mut self, job_id: u64, task: F)
    where
        F: FnOnce() -> Result<WorkerPayload, MaterializeError> + Send + 'static,
    {
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            let outcome = task();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let _ = tx.send(WorkerJobResult {
                job_id,
                elapsed_ms,
                outcome,
            });
        });
    }

    /// Submits a cancel-safe parametric build + DRC + initial strain evaluation.
    pub fn submit_build(
        &mut self,
        params: PresetParams,
        max_atoms: usize,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Building…",
            WorkerJob::Build {
                params,
                max_atoms,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a cancel-safe declarative recipe build + DRC + initial strain evaluation.
    pub fn submit_recipe_build(
        &mut self,
        recipe: AssemblyRecipe,
        max_atoms: usize,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Building Recipe…",
            WorkerJob::RecipeBuild {
                recipe,
                max_atoms,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a FIRE energy minimization pass on `assembly` (using GPU when available for large assemblies).
    pub fn submit_relax(
        &mut self,
        mut assembly: Assembly,
        config: FireConfig,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
        gpu_solver: Option<Arc<GpuFireSolver>>,
    ) -> u64 {
        if let Some(gpu) = gpu_solver
            && assembly.atoms.len() >= 1_500
        {
            let (job_id, cancel) = self.alloc_job("Relaxing (FIRE)…");
            #[cfg(target_arch = "wasm32")]
            {
                let completed = std::rc::Rc::clone(&self.wasm_completed);
                wasm_bindgen_futures::spawn_local(async move {
                    let start = Instant::now();
                    let outcome = async {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(MaterializeError::Cancelled);
                        }
                        if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                            return Err(MaterializeError::AtomBudgetExceeded {
                                estimated: assembly.atoms.len(),
                                max_atoms: MAX_GPU_MD_ATOMS,
                            });
                        }
                        let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
                        let posed = assembly.posed_positions();
                        let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
                        let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
                        let (active_delta, model_label, notice) =
                            resolve_delta_for_elements(delta.as_deref(), &elements);
                        let (result, trajectory) = gpu
                            .relax_fire_gpu_recorded_async(
                                &topo,
                                &posed,
                                &elements,
                                &part_ids,
                                active_delta,
                                &config,
                                24,
                                Some(cancel.as_ref()),
                            )
                            .await
                            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        if cancel.load(Ordering::Relaxed) {
                            return Err(MaterializeError::Cancelled);
                        }
                        for (atom, p) in assembly.atoms.iter_mut().zip(result.positions.iter()) {
                            atom.pos = [p.x, p.y, p.z];
                        }
                        for mate in &mut assembly.mates {
                            mate.set_scalar(0.0);
                        }
                        let drc = run_drc(&assembly, &DrcConfig::default());
                        Ok(WorkerPayload::Relaxed {
                            result,
                            drc,
                            trajectory,
                            model_label,
                            used_gpu: true,
                            force_model_notice: notice,
                        })
                    }
                    .await;
                    completed.borrow_mut().push_back(WorkerJobResult {
                        job_id,
                        elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
                        outcome,
                    });
                });
                return job_id;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.dispatch_native(job_id, move || {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(MaterializeError::Cancelled);
                    }
                    if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                        return Err(MaterializeError::AtomBudgetExceeded {
                            estimated: assembly.atoms.len(),
                            max_atoms: MAX_GPU_MD_ATOMS,
                        });
                    }
                    let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
                    let posed = assembly.posed_positions();
                    let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
                    let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
                    let (active_delta, model_label, notice) =
                        resolve_delta_for_elements(delta.as_deref(), &elements);
                    let (result, trajectory) = gpu
                        .relax_fire_gpu_recorded(
                            &topo,
                            &posed,
                            &elements,
                            &part_ids,
                            active_delta,
                            &config,
                            24,
                        )
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                    for (atom, p) in assembly.atoms.iter_mut().zip(result.positions.iter()) {
                        atom.pos = [p.x, p.y, p.z];
                    }
                    for mate in &mut assembly.mates {
                        mate.set_scalar(0.0);
                    }
                    let drc = run_drc(&assembly, &DrcConfig::default());
                    Ok(WorkerPayload::Relaxed {
                        result,
                        drc,
                        trajectory,
                        model_label,
                        used_gpu: true,
                        force_model_notice: notice,
                    })
                });
                return job_id;
            }
        }

        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Relaxing (FIRE)…",
            WorkerJob::RelaxCpu {
                assembly,
                config,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a 300 K BAOAB Langevin thermal dynamics run on `assembly`.
    pub fn submit_thermal_md(
        &mut self,
        assembly: Assembly,
        config: LangevinConfig,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
        gpu_solver: Option<Arc<GpuFireSolver>>,
    ) -> u64 {
        let job_label = if config.drives.is_empty() {
            "Running 300 K MD…"
        } else {
            "Running Driven Full-Atom MD…"
        };
        if let Some(gpu) = gpu_solver
            && assembly.atoms.len() >= 1_500
        {
            let (job_id, cancel) = self.alloc_job(job_label);
            #[cfg(target_arch = "wasm32")]
            {
                let completed = std::rc::Rc::clone(&self.wasm_completed);
                wasm_bindgen_futures::spawn_local(async move {
                    let start = Instant::now();
                    let outcome = async {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(MaterializeError::Cancelled);
                        }
                        if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                            return Err(MaterializeError::AtomBudgetExceeded {
                                estimated: assembly.atoms.len(),
                                max_atoms: MAX_GPU_MD_ATOMS,
                            });
                        }
                        let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
                        let posed_raw = assembly.posed_positions();
                        let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
                        let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
                        let (active_delta, model_label, notice) =
                            resolve_delta_for_elements(delta.as_deref(), &elements);
                        let posed = if !config.drives.is_empty() {
                            let (pre_res, _) = gpu
                                .relax_fire_gpu_recorded_async(
                                    &topo,
                                    &posed_raw,
                                    &elements,
                                    &part_ids,
                                    None,
                                    &FireConfig {
                                        max_steps: 30,
                                        ..FireConfig::default()
                                    },
                                    2,
                                    Some(cancel.as_ref()),
                                )
                                .await
                                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                            pre_res.positions
                        } else {
                            posed_raw
                        };
                        if cancel.load(Ordering::Relaxed) {
                            return Err(MaterializeError::Cancelled);
                        }
                        let result = gpu
                            .run_langevin_md_gpu_async(
                                &topo,
                                &posed,
                                None,
                                &elements,
                                &part_ids,
                                active_delta,
                                &config,
                                Some(cancel.as_ref()),
                            )
                            .await
                            .map_err(|e| {
                                if cancel.load(Ordering::Relaxed) {
                                    MaterializeError::Cancelled
                                } else {
                                    MaterializeError::InvalidParameters(e.to_string())
                                }
                            })?;
                        Ok(WorkerPayload::ThermalMd {
                            result: Box::new(result),
                            model_label,
                            used_gpu: true,
                            force_model_notice: notice,
                        })
                    }
                    .await;
                    completed.borrow_mut().push_back(WorkerJobResult {
                        job_id,
                        elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
                        outcome,
                    });
                });
                return job_id;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.dispatch_native(job_id, move || {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(MaterializeError::Cancelled);
                    }
                    if assembly.atoms.len() > MAX_GPU_MD_ATOMS {
                        return Err(MaterializeError::AtomBudgetExceeded {
                            estimated: assembly.atoms.len(),
                            max_atoms: MAX_GPU_MD_ATOMS,
                        });
                    }
                    let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
                    let posed_raw = assembly.posed_positions();
                    let posed = if !config.drives.is_empty() {
                        relax_fire_cpu(
                            &topo,
                            &posed_raw,
                            &FireConfig {
                                max_steps: 30,
                                ..FireConfig::default()
                            },
                        )
                        .positions
                    } else {
                        posed_raw
                    };
                    let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
                    let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
                    let (active_delta, model_label, notice) =
                        resolve_delta_for_elements(delta.as_deref(), &elements);
                    let result = gpu
                        .run_langevin_md_gpu(
                            &topo,
                            &posed,
                            None,
                            &elements,
                            &part_ids,
                            active_delta,
                            &config,
                        )
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                    Ok(WorkerPayload::ThermalMd {
                        result: Box::new(result),
                        model_label,
                        used_gpu: true,
                        force_model_notice: notice,
                    })
                });
                return job_id;
            }
        }

        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            job_label,
            WorkerJob::ThermalMdCpu {
                assembly,
                config,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a general `6×6` Cartesian stiffness & 300 K thermal jitter probe on `target_part`.
    pub fn submit_stiffness_probe(
        &mut self,
        assembly: Assembly,
        target_part: u16,
        config: StiffnessProbeConfig,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Measuring 6×6 Stiffness…",
            WorkerJob::StiffnessProbe {
                assembly,
                target_part,
                config,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a kinematic PMF sweep along `mate_index`.
    pub fn submit_pmf(
        &mut self,
        assembly: Assembly,
        mate_index: usize,
        samples: usize,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Computing PMF…",
            WorkerJob::Pmf {
                assembly,
                mate_index,
                samples,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a background 5-axis mechanosynthetic Atomic DFM reachability audit.
    pub fn submit_dfm(&mut self, assembly: Assembly, config: DfmConfig) -> u64 {
        self.submit_job("Auditing DFM…", WorkerJob::Dfm { assembly, config }, None)
    }

    /// Submits a background M5b reactive sub-box carve + M4 `6×6` boundary spring calibration.
    pub fn submit_carve_subbox(
        &mut self,
        scenario: Option<ReactiveScenario>,
        source_assembly: Assembly,
        arm_scale: ReactiveArmScale,
    ) -> u64 {
        self.submit_job(
            "Carving Sub-Box…",
            WorkerJob::CarveSubbox {
                scenario,
                source_assembly,
                arm_scale,
            },
            None,
        )
    }

    /// Submits a live multiscale reactive coupling run (Offline Neural, LAMMPS AIREBO, or MLIP HTTP).
    pub fn submit_reactive_run(
        &mut self,
        subbox: CarvedSubbox,
        calibration: BoundarySpringCalibration,
        backend: ReactiveBackendKind,
        mlip_url: String,
    ) -> u64 {
        let lbl = match backend {
            ReactiveBackendKind::NeuralMechanosynth => "Running Offline Neural (C/H/Ge)…",
            ReactiveBackendKind::LammpsAirebo => "Running LAMMPS AIREBO…",
            ReactiveBackendKind::MlipHttp => "Querying MLIP Server…",
            ReactiveBackendKind::ExportOnly => "Preparing Deck…",
        };
        self.submit_job(
            lbl,
            WorkerJob::ReactiveRun {
                subbox,
                calibration,
                backend,
                mlip_url,
            },
            None,
        )
    }

    /// Submits a background M10 live reactive mechanosynthetic stroke (Offline Neural, LAMMPS, or MLIP HTTP).
    pub fn submit_mechanosynth_stroke(
        &mut self,
        parent: Assembly,
        op: MechanosyntheticOp,
        config: MechanosynthConfig,
    ) -> u64 {
        let label = match op {
            MechanosyntheticOp::AbstractHydrogen { .. } => "Running H-abstraction stroke…",
            MechanosyntheticOp::DepositDimer { .. } => "Running C2 dimer deposition…",
            MechanosyntheticOp::DonateHydrogen { .. } => "Running H-passivation stroke…",
            MechanosyntheticOp::RechargeTooltip { .. } => "Recharging tooltip…",
        };
        self.submit_job(
            label,
            WorkerJob::MechanosynthStroke { parent, op, config },
            None,
        )
    }

    /// Submits a background `steric` PDK cell calibration sweep so the UI thread never blocks.
    pub fn submit_steric_calibration(
        &mut self,
        assembly: Assembly,
        mate_index: usize,
        slug: String,
        model_label: String,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Calibrating steric PDK…",
            WorkerJob::StericCalibrate {
                assembly,
                mate_index,
                slug,
                model_label,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a background M12 Atomic CAM compilation + live reactive motif-cache verification
    /// (Offline Neural, `lmp_serial`, or localhost MLIP) + 6-DOF Stewart workstation assembly build.
    pub fn submit_factory_build(
        &mut self,
        active_target: Option<Assembly>,
        preset_kind: FactoryTargetKind,
        stiffness_scale: f64,
        backend: ReactiveBackendKind,
        mlip_url: String,
        cache: MotifCache,
    ) -> u64 {
        let label = match backend {
            ReactiveBackendKind::NeuralMechanosynth => "Verifying Factory (Offline Neural)…",
            ReactiveBackendKind::MlipHttp => "Verifying Factory (Live MLIP)…",
            _ => "Verifying Factory (Live LAMMPS)…",
        };
        self.submit_job(
            label,
            WorkerJob::FactoryBuild {
                active_target,
                preset_kind,
                stiffness_scale,
                backend,
                mlip_url,
                cache,
            },
            None,
        )
    }

    /// Submits a background PMF sweep on `mate_index` to measure and calibrate the corrugation
    /// barrier (`meV`) of `joint_idx` directly inside `Simulate`.
    pub fn submit_joint_pmf_measure(
        &mut self,
        assembly: Assembly,
        joint_idx: usize,
        mate_index: usize,
        samples: usize,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Measuring Joint PMF…",
            WorkerJob::JointPmf {
                assembly,
                joint_idx,
                mate_index,
                samples,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits a background 4-point symmetric FIRE compliance calibration for all
    /// `CompliantFlexure` joints in `spec`.
    pub fn submit_calibrate_machine_compliance(
        &mut self,
        assembly: Assembly,
        spec: MachineSpec,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
        geometry_rev: u64,
        force_model_key: String,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Calibrating Flexure Compliance…",
            WorkerJob::CalibrateCompliance {
                assembly,
                spec,
                delta: delta_spec,
                geometry_rev,
                force_model_key,
            },
            delta,
        )
    }

    /// Submits a background Craig–Bampton covalent modal-elasticity extraction for all movable
    /// non-frozen parts in `spec`.
    pub fn submit_build_modal_modes(
        &mut self,
        assembly: Assembly,
        spec: MachineSpec,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
        geometry_rev: u64,
        force_model_key: String,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Extracting Covalent Modal Modes…",
            WorkerJob::BuildModalModes {
                assembly,
                spec,
                delta: delta_spec,
                geometry_rev,
                force_model_key,
            },
            delta,
        )
    }

    /// Submits a background dynamic swept-envelope DRC check across a kinematic mate sweep.
    pub fn submit_swept_drc_mate(
        &mut self,
        assembly: Assembly,
        mate_idx: usize,
        samples: usize,
    ) -> u64 {
        self.submit_job(
            "Checking Motion Envelope…",
            WorkerJob::SweptDrcMate {
                assembly,
                mate_index: mate_idx,
                samples,
            },
            None,
        )
    }

    /// Submits a background dynamic swept-envelope DRC check over a coupled multibody rollout.
    pub fn submit_swept_drc_machine(
        &mut self,
        assembly: Assembly,
        sim: MultibodySimulation,
        total_steps: usize,
        samples: usize,
    ) -> u64 {
        #[cfg(target_arch = "wasm32")]
        {
            self.submit_job(
                "Checking Motion Envelope…",
                WorkerJob::SweptDrcMachine {
                    assembly,
                    spec: sim.spec,
                    drive_scale: sim.drive_scale,
                    total_steps,
                    samples,
                },
                None,
            )
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (job_id, cancel) = self.alloc_job("Checking Motion Envelope…");
            self.dispatch_native(job_id, move || {
                if cancel.load(Ordering::Relaxed) {
                    return Err(MaterializeError::Cancelled);
                }
                let report = sim
                    .sample_swept_envelope(&assembly, total_steps, samples, &DrcConfig::default())
                    .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                Ok(WorkerPayload::SweptDrc(Box::new(report)))
            });
            job_id
        }
    }

    /// Submits a background dynamic swept-envelope DRC check over an active trajectory.
    pub fn submit_swept_drc_trajectory(
        &mut self,
        assembly: Assembly,
        trajectory: Trajectory,
        max_samples: usize,
    ) -> u64 {
        self.submit_job(
            "Checking Motion Envelope…",
            WorkerJob::SweptDrcTrajectory {
                assembly,
                trajectory,
                max_samples,
            },
            None,
        )
    }

    /// Submits a cancel-safe off-thread Atomic DRC + force/strain evaluation at the current
    /// kinematic mate pose so scrubbing the Inspector mate slider never stalls the UI thread.
    pub fn submit_pose_eval(
        &mut self,
        assembly: Assembly,
        delta: Option<Arc<TwoScaleDeltaPotential>>,
    ) -> u64 {
        let delta_spec = delta_spec_for_dispatch(delta.as_deref());
        self.submit_job(
            "Evaluating Pose…",
            WorkerJob::PoseEval {
                assembly,
                delta: delta_spec,
            },
            delta,
        )
    }

    /// Submits an off-thread self-contained Engineering Review Package export so static/swept DRC,
    /// 5-axis DFM, multibody check, and streaming PDB/MMP/LAMMPS writes never block the UI thread.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_engineering_package(
        &mut self,
        assembly: Assembly,
        recipe: Option<AssemblyRecipe>,
        machine_spec: MachineSpec,
        png_renders: Vec<(&'static str, Vec<u8>)>,
        out_dir: std::path::PathBuf,
    ) -> u64 {
        let (job_id, _cancel) = self.alloc_job("Exporting Review Package…");
        self.dispatch_native(job_id, move || {
            let render_refs: Vec<(&str, &[u8])> = png_renders
                .iter()
                .map(|(name, bytes)| (*name, bytes.as_slice()))
                .collect();
            let cfg = eutactic_cad::EngineeringReportConfig::default();
            let summary = eutactic_cad::write_engineering_package(
                &assembly,
                recipe.as_ref(),
                Some(&machine_spec),
                &cfg,
                &render_refs,
                &out_dir,
            )
            .map_err(MaterializeError::InvalidParameters)?;
            Ok(WorkerPayload::EngineeringPackageExported {
                out_dir,
                files_written: summary.files_written,
                passed_all_gates: summary.report.passed_all_gates,
            })
        });
        job_id
    }

    /// Evaluates a Parametric Design-Space Sweep across `samples` evenly spaced values of
    /// `param_name` in `[min_val, max_val]`, recording Atomic DRC, min clearance, and energy/atom.
    pub fn submit_design_sweep(
        &mut self,
        recipe: AssemblyRecipe,
        param_name: String,
        min_val: f64,
        max_val: f64,
        samples: usize,
    ) -> u64 {
        self.submit_job(
            "Sweeping Design Space…",
            WorkerJob::DesignSweep {
                recipe,
                param_name,
                min_val,
                max_val,
                samples,
            },
            None,
        )
    }

    /// Polls for the latest completed job, discarding any superseded work.
    pub fn poll(&mut self) -> Option<WorkerJobResult> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut latest = None;
            while let Ok(res) = self.rx.try_recv() {
                if self.in_flight.is_some_and(|(id, _)| id == res.job_id) {
                    self.in_flight = None;
                    latest = Some(res);
                }
            }
            latest
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut latest = None;
            let mut q = self.wasm_completed.borrow_mut();
            while let Some(res) = q.pop_front() {
                if self.in_flight.is_some_and(|(id, _)| id == res.job_id) {
                    self.in_flight = None;
                    latest = Some(res);
                }
            }
            latest
        }
    }
}

pub(crate) fn unsupported_element_notice(
    delta: &TwoScaleDeltaPotential,
    el: eutactic_core::Element,
) -> String {
    format!(
        "Loaded Δ-NN weights support {} only; using UFF Baseline because this assembly contains {} ({}).",
        delta.supported_species_label(),
        el.display_name(),
        el.symbol()
    )
}

pub(crate) fn evaluate_initial_assembly(
    assembly: &Assembly,
    delta: Option<&TwoScaleDeltaPotential>,
) -> (Vec<f32>, Vec<f32>, EnergyBreakdown, Option<String>) {
    let n = assembly.atoms.len();
    if n > 100_000 {
        let notice = delta.and_then(|d| {
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            d.check_elements_supported(&elements)
                .err()
                .map(|el| unsupported_element_notice(d, el))
        });
        return (
            vec![0.0; n],
            vec![0.0; n],
            EnergyBreakdown::default(),
            notice,
        );
    }
    let topo = ForceFieldTopology::from_assembly(assembly, &[]);
    let posed = assembly.posed_positions();
    if let Some(d) = delta {
        let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
        match d.check_elements_supported(&elements) {
            Ok(()) => {
                let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
                if let Ok(eval) =
                    evaluate_forces_with_two_scale_delta(&topo, &posed, &elements, &part_ids, d)
                {
                    return (
                        eval.per_atom_strain_ev,
                        eval.per_atom_force_mag,
                        eval.energy,
                        None,
                    );
                }
            }
            Err(el) => {
                let eval = evaluate_forces(&topo, &posed);
                return (
                    eval.per_atom_strain_ev,
                    eval.per_atom_force_mag,
                    eval.energy,
                    Some(unsupported_element_notice(d, el)),
                );
            }
        }
    }
    let eval = evaluate_forces(&topo, &posed);
    (
        eval.per_atom_strain_ev,
        eval.per_atom_force_mag,
        eval.energy,
        None,
    )
}

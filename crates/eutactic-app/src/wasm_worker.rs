//! COOP/COEP-free dedicated module Web Worker protocol and browser bridge for `eutactic-app`.
//!
//! Keeps CPU-intensive crystal builds, passivation, Atomic DRC/DFM, PMF sweeps, `6×6` stiffness
//! probes, modal extraction, and `Design Sweep` off the browser UI thread on static hosts
//! (such as GitHub Pages) without requiring `SharedArrayBuffer` or custom HTTP headers.

use std::cell::RefCell;
use std::sync::Arc;

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, PresetParams, ReactiveArmScale, ReactiveScenario,
    ReactiveSubboxParams, build_preset, build_reactive_subbox_full, build_recipe,
};
use eutactic_core::{
    Assembly, BuildBudget, CarvedSubbox, DfmConfig, DfmReport, DrcConfig, DrcReport,
    MaterializeError, SubboxConfig, SubboxShape, SweptDrcReport, SweptPoseSource,
    carve_reactive_subbox, run_atomic_dfm, run_drc, run_swept_drc, suggested_subbox_center,
};
use eutactic_phys::{
    BoundarySpringCalibration, EnergyBreakdown, FireConfig, FlexureCalibrationSummary,
    FlexureProbeConfig, ForceFieldTopology, LangevinConfig, LangevinResult, MachineSpec,
    ModalElasticConfig, ModalPartBasis, PartStiffnessReport, PmfCurve, RelaxationResult,
    StericCalibrationConfig, StiffnessProbeConfig, Trajectory, TwoScaleDeltaPotential,
    calibrate_machine_compliance, calibrate_steric_cell, calibrate_steric_cell_with_delta,
    compute_mate_pmf, compute_mate_pmf_with_delta, compute_part_stiffness_6x6,
    compute_part_stiffness_6x6_with_delta, enable_modal_elasticity, evaluate_forces,
    relax_fire_cpu, relax_fire_cpu_recorded, relax_fire_cpu_recorded_with_delta,
    run_langevin_md_cpu, run_langevin_md_cpu_with_delta, select_bundled_delta_for_assembly,
};
use serde::{Deserialize, Serialize};
use web_time::Instant;

use crate::worker::{
    DesignSweepPoint, DesignSweepReport, WorkerJobResult, WorkerPayload, evaluate_initial_assembly,
    unsupported_element_notice,
};

thread_local! {
    static WORKER_AIREBO_PACK: RefCell<Option<Arc<TwoScaleDeltaPotential>>> = const { RefCell::new(None) };
    static WORKER_DFT_PACK: RefCell<Option<Arc<TwoScaleDeltaPotential>>> = const { RefCell::new(None) };
}

/// Compact serializable selector for the active [`TwoScaleDeltaPotential`], avoiding re-sending
/// bundled weight packs over `postMessage`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WasmDeltaSpec {
    /// Classical UFF baseline only.
    None,
    /// Embedded `C/H` `AIREBO` two-scale Δ-NN pack.
    BundledAirebo,
    /// Embedded 8-element `ORB-v3 + PBE-D3(BJ)` Δ-NN pack.
    BundledDftHetero,
    /// User-loaded custom Δ-NN pack serialized as JSON.
    CustomJson(String),
}

impl WasmDeltaSpec {
    /// Encodes an optional active potential into a compact worker-transferable selector.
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

/// Serializable background job sent from the browser UI thread to the dedicated Web Worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WasmWorkerJob {
    /// Parametric built-in preset materialization + Atomic DRC + initial forces.
    Build {
        /// Preset parameters.
        params: PresetParams,
        /// Hard atom circuit-breaker budget.
        max_atoms: usize,
        /// Active Δ-NN selector.
        delta: WasmDeltaSpec,
    },
    /// Declarative `.eutactic.toml` / `.eutactic.json` compilation + DRC + initial forces.
    RecipeBuild {
        /// Parsed recipe AST.
        recipe: AssemblyRecipe,
        /// Hard atom circuit-breaker budget.
        max_atoms: usize,
        /// Active Δ-NN selector.
        delta: WasmDeltaSpec,
    },
    /// CPU FIRE relaxation (used for `< 1,500` atoms or when WebGPU compute is unavailable).
    RelaxCpu {
        /// Active assembly.
        assembly: Assembly,
        /// FIRE minimizer parameters.
        config: FireConfig,
        /// Active Δ-NN selector.
        delta: WasmDeltaSpec,
    },
    /// CPU 300 K BAOAB Langevin MD (used for `< 1,500` atoms or when WebGPU compute is unavailable).
    ThermalMdCpu {
        /// Active assembly.
        assembly: Assembly,
        /// Langevin MD parameters.
        config: LangevinConfig,
        /// Active Δ-NN selector.
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
    },
    /// Auto-calibrated `CompliantFlexure` stiffness/drag extraction.
    CalibrateCompliance {
        /// Active assembly.
        assembly: Assembly,
        /// Machine specification to calibrate.
        spec: MachineSpec,
        /// Active Δ-NN selector.
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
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
        delta: WasmDeltaSpec,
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

/// Request envelope transmitted to the Web Worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmWorkerRequest {
    /// Monotonic job ID used to discard stale completions.
    pub job_id: u64,
    /// Concrete job payload.
    pub job: WasmWorkerJob,
}

/// Serializable completion payload returned from the Web Worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WasmWorkerPayload {
    /// Completed parametric or recipe build.
    Built {
        /// Built assembly + DRC + passivation stats.
        output: BuildOutput,
        /// Initial per-atom strain energy (`eV/atom`).
        initial_strain_ev: Vec<f32>,
        /// Initial per-atom force magnitudes (`eV/Å`).
        initial_force_mag: Vec<f32>,
        /// Initial energy breakdown.
        initial_energy: EnergyBreakdown,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed CPU FIRE relaxation.
    Relaxed {
        /// Relaxation result.
        result: RelaxationResult,
        /// Refreshed Atomic DRC report.
        drc: DrcReport,
        /// Recorded trajectory.
        trajectory: Trajectory,
        /// Human-readable force-model label.
        model_label: String,
        /// Whether GPU compute ran this pass.
        used_gpu: bool,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed CPU 300 K BAOAB Langevin MD.
    ThermalMd {
        /// Langevin result.
        result: Box<LangevinResult>,
        /// Human-readable force-model label.
        model_label: String,
        /// Whether GPU compute ran this pass.
        used_gpu: bool,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed `6×6` stiffness probe.
    StiffnessMeasured {
        /// Empirical stiffness & jitter report.
        report: Box<PartStiffnessReport>,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed kinematic PMF curve.
    Pmf {
        /// Swept PMF curve.
        curve: Option<PmfCurve>,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed Atomic DFM report.
    Dfm(DfmReport),
    /// Completed swept-envelope DRC report.
    SweptDrc(Box<SweptDrcReport>),
    /// Carved reactive sub-box + calibration.
    ReactiveSubboxCarved {
        /// Carved sub-box.
        subbox: CarvedSubbox,
        /// Boundary spring calibration.
        calibration: Box<BoundarySpringCalibration>,
        /// Sub-box DRC report.
        drc: DrcReport,
    },
    /// Completed `steric` PDK calibration.
    StericCalibrated {
        /// Suggested output filename.
        filename: String,
        /// Pretty-printed calibration JSON.
        json: String,
        /// Force-model label.
        model_label: String,
        /// Fitted linear stiffness (`N/m`).
        stiffness_npm: f64,
        /// Fit `R^2`.
        r_squared: f64,
    },
    /// Completed per-joint PMF measurement.
    JointPmfMeasured {
        /// Joint index.
        joint_idx: usize,
        /// Peak-to-peak barrier (`meV`).
        barrier_mev: f64,
        /// Force-model label.
        model_label: String,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed mate-pose DRC + strain evaluation.
    PoseEvaluated {
        /// Refreshed DRC report.
        drc: Option<DrcReport>,
        /// Per-atom strain (`eV/atom`).
        strain_ev: Vec<f32>,
        /// Per-atom force magnitude (`eV/Å`).
        force_mag: Vec<f32>,
        /// Energy breakdown.
        energy: EnergyBreakdown,
        /// Optional fallback notice.
        force_model_notice: Option<String>,
    },
    /// Completed Parametric Design-Space Sweep.
    DesignSweepCompleted(DesignSweepReport),
    /// Completed flexure compliance auto-calibration.
    ComplianceCalibrated {
        /// Updated machine spec.
        spec: Box<MachineSpec>,
        /// Per-flexure calibration summaries.
        summaries: Vec<FlexureCalibrationSummary>,
        /// Geometry revision cache key.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
    /// Completed modal-elastic basis extraction.
    ModalModesBuilt {
        /// Extracted modal bases.
        bases: Vec<ModalPartBasis>,
        /// Geometry revision cache key.
        geometry_rev: u64,
        /// Force-model cache key.
        force_model_key: String,
    },
}

impl From<WasmWorkerPayload> for WorkerPayload {
    fn from(payload: WasmWorkerPayload) -> Self {
        match payload {
            WasmWorkerPayload::Built {
                output,
                initial_strain_ev,
                initial_force_mag,
                initial_energy,
                force_model_notice,
            } => Self::Built {
                output,
                initial_strain_ev,
                initial_force_mag,
                initial_energy,
                force_model_notice,
            },
            WasmWorkerPayload::Relaxed {
                result,
                drc,
                trajectory,
                model_label,
                used_gpu,
                force_model_notice,
            } => Self::Relaxed {
                result,
                drc,
                trajectory,
                model_label,
                used_gpu,
                force_model_notice,
            },
            WasmWorkerPayload::ThermalMd {
                result,
                model_label,
                used_gpu,
                force_model_notice,
            } => Self::ThermalMd {
                result,
                model_label,
                used_gpu,
                force_model_notice,
            },
            WasmWorkerPayload::StiffnessMeasured {
                report,
                force_model_notice,
            } => Self::StiffnessMeasured {
                report,
                force_model_notice,
            },
            WasmWorkerPayload::Pmf {
                curve,
                force_model_notice,
            } => Self::Pmf {
                curve,
                force_model_notice,
            },
            WasmWorkerPayload::Dfm(report) => Self::Dfm(report),
            WasmWorkerPayload::SweptDrc(report) => Self::SweptDrc(report),
            WasmWorkerPayload::ReactiveSubboxCarved {
                subbox,
                calibration,
                drc,
            } => Self::ReactiveSubboxCarved {
                subbox,
                calibration,
                drc,
            },
            WasmWorkerPayload::StericCalibrated {
                filename,
                json,
                model_label,
                stiffness_npm,
                r_squared,
            } => Self::StericCalibrated {
                filename,
                json,
                model_label,
                stiffness_npm,
                r_squared,
            },
            WasmWorkerPayload::JointPmfMeasured {
                joint_idx,
                barrier_mev,
                model_label,
                force_model_notice,
            } => Self::JointPmfMeasured {
                joint_idx,
                barrier_mev,
                model_label,
                force_model_notice,
            },
            WasmWorkerPayload::PoseEvaluated {
                drc,
                strain_ev,
                force_mag,
                energy,
                force_model_notice,
            } => Self::PoseEvaluated {
                drc,
                strain_ev,
                force_mag,
                energy,
                force_model_notice,
            },
            WasmWorkerPayload::DesignSweepCompleted(rep) => Self::DesignSweepCompleted(rep),
            WasmWorkerPayload::ComplianceCalibrated {
                spec,
                summaries,
                geometry_rev,
                force_model_key,
            } => Self::ComplianceCalibrated {
                spec,
                summaries,
                geometry_rev,
                force_model_key,
            },
            WasmWorkerPayload::ModalModesBuilt {
                bases,
                geometry_rev,
                force_model_key,
            } => Self::ModalModesBuilt {
                bases,
                geometry_rev,
                force_model_key,
            },
        }
    }
}

/// Response envelope returned from the Web Worker back to the main browser thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmWorkerResponse {
    /// Matching request job ID.
    pub job_id: u64,
    /// Worker-side execution time in milliseconds.
    pub elapsed_ms: f64,
    /// Completed payload or plain-language error string.
    pub outcome: Result<WasmWorkerPayload, String>,
}

impl WasmWorkerResponse {
    /// Converts a deserialized worker response into the standard [`WorkerJobResult`].
    #[must_use]
    pub fn into_job_result(self) -> WorkerJobResult {
        WorkerJobResult {
            job_id: self.job_id,
            elapsed_ms: self.elapsed_ms,
            outcome: self
                .outcome
                .map(WorkerPayload::from)
                .map_err(MaterializeError::InvalidParameters),
        }
    }
}

/// Executes one [`WasmWorkerRequest`] deterministically inside the worker (or native unit tests).
#[must_use]
pub fn execute_wasm_worker_request(req: WasmWorkerRequest) -> WasmWorkerResponse {
    let start = Instant::now();
    let job_id = req.job_id;
    let outcome = execute_job(req.job).map_err(|e| e.to_string());
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    WasmWorkerResponse {
        job_id,
        elapsed_ms,
        outcome,
    }
}

fn execute_job(job: WasmWorkerJob) -> Result<WasmWorkerPayload, MaterializeError> {
    match job {
        WasmWorkerJob::Build {
            params,
            max_atoms,
            delta,
        } => {
            let budget = BuildBudget {
                max_atoms,
                cancel: None,
            };
            let output = build_preset(&params, &budget)?;
            let delta_arc = delta.resolve();
            let (strain, fmag, energy, notice) =
                evaluate_initial_assembly(&output.assembly, delta_arc.as_deref());
            Ok(WasmWorkerPayload::Built {
                output,
                initial_strain_ev: strain,
                initial_force_mag: fmag,
                initial_energy: energy,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::RecipeBuild {
            recipe,
            max_atoms,
            delta,
        } => {
            let budget = BuildBudget {
                max_atoms,
                cancel: None,
            };
            let output = build_recipe(&recipe, &budget)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            let delta_arc = delta.resolve();
            let (strain, fmag, energy, notice) =
                evaluate_initial_assembly(&output.assembly, delta_arc.as_deref());
            Ok(WasmWorkerPayload::Built {
                output,
                initial_strain_ev: strain,
                initial_force_mag: fmag,
                initial_energy: energy,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::RelaxCpu {
            mut assembly,
            config,
            delta,
        } => {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
            let posed = assembly.posed_positions();
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let part_ids: Vec<_> = assembly.atoms.iter().map(|a| a.part_id).collect();
            let delta_arc = delta.resolve();
            let (active_delta, model_label, notice) = match delta_arc.as_deref() {
                Some(d) => match d.check_elements_supported(&elements) {
                    Ok(()) => (Some(d), "Two-Scale Δ-NN".to_string(), None),
                    Err(el) => (
                        None,
                        "UFF Baseline".to_string(),
                        Some(unsupported_element_notice(d, el)),
                    ),
                },
                None => (None, "UFF Baseline".to_string(), None),
            };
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
            Ok(WasmWorkerPayload::Relaxed {
                result,
                drc,
                trajectory,
                model_label,
                used_gpu: false,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::ThermalMdCpu {
            assembly,
            config,
            delta,
        } => {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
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
            let delta_arc = delta.resolve();
            let (active_delta, model_label, notice) = match delta_arc.as_deref() {
                Some(d) => match d.check_elements_supported(&elements) {
                    Ok(()) => (Some(d), "Two-Scale Δ-NN".to_string(), None),
                    Err(el) => (
                        None,
                        "UFF Baseline".to_string(),
                        Some(unsupported_element_notice(d, el)),
                    ),
                },
                None => (None, "UFF Baseline".to_string(), None),
            };
            let result = if let Some(d) = active_delta {
                run_langevin_md_cpu_with_delta(
                    &topo, &posed, None, &elements, &part_ids, d, &config,
                )
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?
            } else {
                run_langevin_md_cpu(&topo, &posed, None, &config)
            };
            Ok(WasmWorkerPayload::ThermalMd {
                result: Box::new(result),
                model_label,
                used_gpu: false,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::StiffnessProbe {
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
            let delta_arc = delta.resolve();
            let (report, notice) = match delta_arc.as_deref() {
                Some(d) => match d.check_elements_supported(&elements) {
                    Ok(()) => {
                        let rep = compute_part_stiffness_6x6_with_delta(
                            &assembly,
                            target_part,
                            &config,
                            d,
                        )
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        (rep, None)
                    }
                    Err(el) => {
                        let rep = compute_part_stiffness_6x6(&assembly, target_part, &config)
                            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        (rep, Some(unsupported_element_notice(d, el)))
                    }
                },
                None => {
                    let rep = compute_part_stiffness_6x6(&assembly, target_part, &config)
                        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                    (rep, None)
                }
            };
            Ok(WasmWorkerPayload::StiffnessMeasured {
                report: Box::new(report),
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::Pmf {
            assembly,
            mate_index,
            samples,
            delta,
        } => {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let delta_arc = delta.resolve();
            let (curve, notice) = match delta_arc.as_deref() {
                Some(d) => match d.check_elements_supported(&elements) {
                    Ok(()) => {
                        let c = compute_mate_pmf_with_delta(&assembly, mate_index, samples, 0, d)
                            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        (c, None)
                    }
                    Err(el) => (
                        compute_mate_pmf(&assembly, mate_index, samples, 0),
                        Some(unsupported_element_notice(d, el)),
                    ),
                },
                None => (compute_mate_pmf(&assembly, mate_index, samples, 0), None),
            };
            Ok(WasmWorkerPayload::Pmf {
                curve,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::JointPmf {
            assembly,
            joint_idx,
            mate_index,
            samples,
            delta,
        } => {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let elements: Vec<_> = assembly.atoms.iter().map(|a| a.element).collect();
            let delta_arc = delta.resolve();
            let (curve, model_label, notice) = match delta_arc.as_deref() {
                Some(d) => match d.check_elements_supported(&elements) {
                    Ok(()) => {
                        let c = compute_mate_pmf_with_delta(&assembly, mate_index, samples, 0, d)
                            .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
                        (
                            c,
                            format!("Two-Scale Δ-NN ({})", d.supported_species_label()),
                            None,
                        )
                    }
                    Err(el) => (
                        compute_mate_pmf(&assembly, mate_index, samples, 0),
                        "UFF Baseline".to_string(),
                        Some(unsupported_element_notice(d, el)),
                    ),
                },
                None => (
                    compute_mate_pmf(&assembly, mate_index, samples, 0),
                    "UFF Baseline".to_string(),
                    None,
                ),
            };
            let Some(c) = curve else {
                return Err(MaterializeError::InvalidParameters(
                    "Selected joint does not map to a movable kinematic mate for PMF measurement."
                        .to_string(),
                ));
            };
            Ok(WasmWorkerPayload::JointPmfMeasured {
                joint_idx,
                barrier_mev: (c.barrier_ev * 1_000.0).max(0.0),
                model_label,
                force_model_notice: notice,
            })
        }
        WasmWorkerJob::Dfm { assembly, config } => {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let report = run_atomic_dfm(&assembly, &config);
            Ok(WasmWorkerPayload::Dfm(report))
        }
        WasmWorkerJob::CarveSubbox {
            scenario,
            source_assembly,
            arm_scale,
        } => {
            let budget = BuildBudget {
                max_atoms: 500_000,
                cancel: None,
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
            Ok(WasmWorkerPayload::ReactiveSubboxCarved {
                subbox,
                calibration: Box::new(calibration),
                drc,
            })
        }
        WasmWorkerJob::StericCalibrate {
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
            let delta_arc = delta.resolve();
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
            Ok(WasmWorkerPayload::StericCalibrated {
                filename: format!("{slug}_calibrated.json"),
                json,
                model_label,
                stiffness_npm: report.material.steric_stiffness_npm,
                r_squared,
            })
        }
        WasmWorkerJob::CalibrateCompliance {
            assembly,
            mut spec,
            delta,
            geometry_rev,
            force_model_key,
        } => {
            let delta_arc = delta.resolve();
            let auto_delta = if delta_arc.is_none() {
                select_bundled_delta_for_assembly(&assembly)
            } else {
                None
            };
            let delta_ref = delta_arc.as_deref().or(auto_delta.as_ref());
            let cfg = FlexureProbeConfig::default();
            let summaries = calibrate_machine_compliance(&assembly, &mut spec, &cfg, delta_ref)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WasmWorkerPayload::ComplianceCalibrated {
                spec: Box::new(spec),
                summaries,
                geometry_rev,
                force_model_key,
            })
        }
        WasmWorkerJob::BuildModalModes {
            assembly,
            mut spec,
            delta,
            geometry_rev,
            force_model_key,
        } => {
            let delta_arc = delta.resolve();
            let auto_delta = if delta_arc.is_none() {
                select_bundled_delta_for_assembly(&assembly)
            } else {
                None
            };
            let delta_ref = delta_arc.as_deref().or(auto_delta.as_ref());
            let cfg = ModalElasticConfig::default();
            let bases = enable_modal_elasticity(&assembly, &mut spec, &[], &cfg, delta_ref)
                .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
            Ok(WasmWorkerPayload::ModalModesBuilt {
                bases,
                geometry_rev,
                force_model_key,
            })
        }
        WasmWorkerJob::SweptDrcMate {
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
            Ok(WasmWorkerPayload::SweptDrc(Box::new(report)))
        }
        WasmWorkerJob::SweptDrcTrajectory {
            assembly,
            trajectory,
            max_samples,
        } => {
            let report = trajectory.run_swept_drc(&assembly, max_samples, &DrcConfig::default());
            Ok(WasmWorkerPayload::SweptDrc(Box::new(report)))
        }
        WasmWorkerJob::PoseEval { assembly, delta } => {
            let n = assembly.atoms.len();
            let drc = if n <= 200_000 {
                Some(run_drc(&assembly, &DrcConfig::default()))
            } else {
                None
            };
            let delta_arc = delta.resolve();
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
            Ok(WasmWorkerPayload::PoseEvaluated {
                drc,
                strain_ev,
                force_mag,
                energy,
                force_model_notice,
            })
        }
        WasmWorkerJob::DesignSweep {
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
            let budget = BuildBudget::default();
            let mut points = Vec::with_capacity(n);
            for i in 0..n {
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
            Ok(WasmWorkerPayload::DesignSweepCompleted(DesignSweepReport {
                param_name,
                param_label,
                unit,
                points,
                best_idx,
            }))
        }
    }
}

/// Returns `true` when executing inside a browser `DedicatedWorkerGlobalScope` rather than a tab.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub fn is_dedicated_worker() -> bool {
    use wasm_bindgen::JsCast;
    js_sys::global()
        .dyn_into::<web_sys::DedicatedWorkerGlobalScope>()
        .is_ok()
}

/// Installs the Web Worker message loop inside `DedicatedWorkerGlobalScope`.
#[cfg(target_arch = "wasm32")]
pub fn run_wasm_worker_entry() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Ok(scope) = js_sys::global().dyn_into::<web_sys::DedicatedWorkerGlobalScope>() else {
        return;
    };
    let scope_for_cb = scope.clone();
    let on_message =
        Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
            let data = ev.data();
            let bytes = if let Ok(arr) = data.clone().dyn_into::<js_sys::Uint8Array>() {
                arr.to_vec()
            } else if let Ok(buf) = data.dyn_into::<js_sys::ArrayBuffer>() {
                js_sys::Uint8Array::new(&buf).to_vec()
            } else {
                return;
            };
            let req: WasmWorkerRequest = match serde_json::from_slice(&bytes) {
                Ok(r) => r,
                Err(_) => return,
            };
            let resp = execute_wasm_worker_request(req);
            if let Ok(encoded) = serde_json::to_vec(&resp) {
                let out_arr = js_sys::Uint8Array::from(encoded.as_slice());
                let transfer = js_sys::Array::of1(&out_arr.buffer());
                let _ = scope_for_cb.post_message_with_transfer(&out_arr, &transfer);
            }
        });
    scope.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
    on_message.forget();
}

/// Main-thread handle to the dedicated module Web Worker on `wasm32` with graceful sync fallback.
#[cfg(target_arch = "wasm32")]
pub struct WasmWorkerClient {
    worker: Option<web_sys::Worker>,
    ready: std::rc::Rc<std::cell::Cell<bool>>,
    failed: std::rc::Rc<std::cell::Cell<bool>>,
    pending_send: std::rc::Rc<RefCell<Option<WasmWorkerRequest>>>,
    completed: std::rc::Rc<RefCell<std::collections::VecDeque<WorkerJobResult>>>,
}

#[cfg(target_arch = "wasm32")]
impl WasmWorkerClient {
    /// Spawns the dedicated `./worker.js` module Web Worker and attaches response handlers.
    #[must_use]
    pub fn new(
        completed: std::rc::Rc<RefCell<std::collections::VecDeque<WorkerJobResult>>>,
    ) -> Self {
        use std::cell::Cell;
        use std::rc::Rc;
        use wasm_bindgen::JsCast;
        use wasm_bindgen::closure::Closure;

        let ready = Rc::new(Cell::new(false));
        let failed = Rc::new(Cell::new(false));
        let pending_send: Rc<RefCell<Option<WasmWorkerRequest>>> = Rc::new(RefCell::new(None));

        let Some((module_url, wasm_url)) = discover_wasm_asset_urls() else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let Some(worker_url) = resolve_relative_url("./worker.js") else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let opts = web_sys::WorkerOptions::new();
        opts.set_type(web_sys::WorkerType::Module);
        let Ok(worker) = web_sys::Worker::new_with_options(&worker_url, &opts) else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let ready_cb = Rc::clone(&ready);
        let failed_cb = Rc::clone(&failed);
        let pending_cb = Rc::clone(&pending_send);
        let completed_cb = Rc::clone(&completed);
        let worker_cb = worker.clone();
        let on_message =
            Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
                let data = ev.data();
                if let Ok(arr) = data.clone().dyn_into::<js_sys::Uint8Array>() {
                    let bytes = arr.to_vec();
                    if let Ok(resp) = serde_json::from_slice::<WasmWorkerResponse>(&bytes) {
                        completed_cb.borrow_mut().push_back(resp.into_job_result());
                    }
                    return;
                }
                if js_sys::Reflect::get(
                    &data,
                    &wasm_bindgen::JsValue::from_str("__eutactic_worker_ready"),
                )
                .ok()
                .and_then(|v| v.as_bool())
                    == Some(true)
                {
                    ready_cb.set(true);
                    if let Some(win) = web_sys::window() {
                        let _ = js_sys::Reflect::set(
                            &win,
                            &wasm_bindgen::JsValue::from_str("__eutactic_worker_ready"),
                            &wasm_bindgen::JsValue::TRUE,
                        );
                    }
                    if let Some(req) = pending_cb.borrow_mut().take() {
                        if !post_request(&worker_cb, &req) {
                            failed_cb.set(true);
                            let resp = execute_wasm_worker_request(req);
                            completed_cb.borrow_mut().push_back(resp.into_job_result());
                        }
                    }
                    return;
                }
                if js_sys::Reflect::get(
                    &data,
                    &wasm_bindgen::JsValue::from_str("__eutactic_worker_error"),
                )
                .ok()
                .and_then(|v| v.as_string())
                .is_some()
                {
                    failed_cb.set(true);
                    if let Some(req) = pending_cb.borrow_mut().take() {
                        let resp = execute_wasm_worker_request(req);
                        completed_cb.borrow_mut().push_back(resp.into_job_result());
                    }
                }
            });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        on_message.forget();

        let failed_err = Rc::clone(&failed);
        let pending_err = Rc::clone(&pending_send);
        let completed_err = Rc::clone(&completed);
        let on_error = Closure::<dyn FnMut(web_sys::Event)>::new(move |_ev: web_sys::Event| {
            failed_err.set(true);
            if let Some(req) = pending_err.borrow_mut().take() {
                let resp = execute_wasm_worker_request(req);
                completed_err.borrow_mut().push_back(resp.into_job_result());
            }
        });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_error.forget();

        // Send initialization handshake carrying the Trunk-hashed JS glue & .wasm URLs.
        let init_obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &init_obj,
            &wasm_bindgen::JsValue::from_str("__eutactic_init_url"),
            &wasm_bindgen::JsValue::from_str(&module_url),
        );
        let _ = js_sys::Reflect::set(
            &init_obj,
            &wasm_bindgen::JsValue::from_str("__eutactic_wasm_url"),
            &wasm_bindgen::JsValue::from_str(&wasm_url),
        );
        if worker.post_message(&init_obj).is_err() {
            failed.set(true);
        }

        Self {
            worker: Some(worker),
            ready,
            failed,
            pending_send,
            completed,
        }
    }

    /// Sends `req` to the Web Worker (queuing during handshake, or falling back synchronously on failure).
    pub fn submit(&self, req: WasmWorkerRequest) {
        if self.failed.get() {
            let resp = execute_wasm_worker_request(req);
            self.completed
                .borrow_mut()
                .push_back(resp.into_job_result());
            return;
        }
        if !self.ready.get() {
            *self.pending_send.borrow_mut() = Some(req);
            return;
        }
        if let Some(ref worker) = self.worker {
            if !post_request(worker, &req) {
                self.failed.set(true);
                let resp = execute_wasm_worker_request(req);
                self.completed
                    .borrow_mut()
                    .push_back(resp.into_job_result());
            }
        } else {
            let resp = execute_wasm_worker_request(req);
            self.completed
                .borrow_mut()
                .push_back(resp.into_job_result());
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn post_request(worker: &web_sys::Worker, req: &WasmWorkerRequest) -> bool {
    let Ok(encoded) = serde_json::to_vec(req) else {
        return false;
    };
    let arr = js_sys::Uint8Array::from(encoded.as_slice());
    let transfer = js_sys::Array::of1(&arr.buffer());
    worker.post_message_with_transfer(&arr, &transfer).is_ok()
}

#[cfg(target_arch = "wasm32")]
fn resolve_relative_url(rel: &str) -> Option<String> {
    let base = web_sys::window()?.location().href().ok()?;
    let url = web_sys::Url::new_with_base(rel, &base).ok()?;
    Some(url.href())
}

#[cfg(target_arch = "wasm32")]
fn discover_wasm_asset_urls() -> Option<(String, String)> {
    use wasm_bindgen::JsCast;

    let doc = web_sys::window()?.document()?;
    let js_url = doc
        .query_selector(r#"link[rel="modulepreload"][href$=".js"]"#)
        .ok()
        .flatten()
        .and_then(|el| el.dyn_into::<web_sys::HtmlLinkElement>().ok())
        .map(|link| link.href())
        .filter(|h| !h.is_empty())?;
    let wasm_url = doc
        .query_selector(r#"link[rel="preload"][href$=".wasm"]"#)
        .ok()
        .flatten()
        .and_then(|el| el.dyn_into::<web_sys::HtmlLinkElement>().ok())
        .map(|link| link.href())
        .filter(|h| !h.is_empty())?;
    Some((js_url, wasm_url))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_cad::{PresetParams, RecipeTemplate, SleeveBearingParams};

    #[test]
    fn wasm_worker_protocol_roundtrips_build_and_design_sweep() {
        let req = WasmWorkerRequest {
            job_id: 7,
            job: WasmWorkerJob::Build {
                params: PresetParams::SleeveBearing(SleeveBearingParams::default()),
                max_atoms: 200_000,
                delta: WasmDeltaSpec::BundledAirebo,
            },
        };
        let encoded = serde_json::to_vec(&req).expect("serialize request");
        let decoded: WasmWorkerRequest = serde_json::from_slice(&encoded).expect("deserialize");
        let resp = execute_wasm_worker_request(decoded);
        assert_eq!(resp.job_id, 7);
        let resp_bytes = serde_json::to_vec(&resp).expect("serialize response");
        let resp_decoded: WasmWorkerResponse =
            serde_json::from_slice(&resp_bytes).expect("deserialize response");
        let job_res = resp_decoded.into_job_result();
        match job_res.outcome {
            Ok(WorkerPayload::Built { output, .. }) => {
                assert!(output.assembly.atoms.len() > 1_000);
                assert_eq!(output.drc.error_count, 0);
            }
            other => panic!("unexpected outcome: {other:?}"),
        }

        let recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(eutactic_cad::RecipeFormat::Toml),
        )
        .expect("parse starter recipe");
        let sweep_req = WasmWorkerRequest {
            job_id: 8,
            job: WasmWorkerJob::DesignSweep {
                recipe,
                param_name: "outer_radius".to_string(),
                min_val: 18.0,
                max_val: 22.0,
                samples: 3,
            },
        };
        let sweep_resp = execute_wasm_worker_request(sweep_req);
        assert_eq!(sweep_resp.job_id, 8);
        match sweep_resp.into_job_result().outcome {
            Ok(WorkerPayload::DesignSweepCompleted(rep)) => {
                assert_eq!(rep.points.len(), 3);
                assert!(rep.best_idx.is_some());
            }
            other => panic!("unexpected sweep outcome: {other:?}"),
        }
    }

    #[test]
    fn dropped_file_router_handles_structures_recipes_and_projects() {
        use crate::preferences::UserPreferences;
        use crate::state::{WorkbenchState, WorkbenchUi};
        use std::rc::Rc;

        let prefs = UserPreferences::default();
        let state = Rc::new(RefCell::new(WorkbenchState::new_with_preferences(
            prefs.clone(),
            false,
        )));
        let ui = WorkbenchUi::new_with_preferences(prefs);

        // 1. Dropped .mmp structure
        let mmp = "\
mmpformat 050920 required; 051103 preferred
mol (Adamantane) def
atom 1 (6) (892, 892, 892) def
atom 2 (6) (-892, -892, 892) def
atom 3 (6) (-892, 892, -892) def
atom 4 (6) (892, -892, -892) def
bond1 1 2
bond1 1 3
bond1 1 4
end
";
        ui.handle_dropped_file("adamantane.mmp", mmp.as_bytes(), &state);
        assert_eq!(state.borrow().assembly.atoms.len(), 4);
        assert!(state.borrow().last_import_summary.is_some());

        // 2. Dropped .eutactic.toml recipe
        let toml = RecipeTemplate::SleeveBearing.toml_source();
        ui.handle_dropped_file("bearing.eutactic.toml", toml.as_bytes(), &state);
        assert!(state.borrow().active_recipe.is_some());

        // 3. Dropped .eutactic project bundle
        let bundle = state
            .borrow()
            .export_project_bundle(crate::state::WorkbenchMode::Design);
        let bundle_json = bundle.to_json_string().expect("serialize bundle");
        ui.handle_dropped_file("saved.eutactic", bundle_json.as_bytes(), &state);
        assert!(state.borrow().active_recipe.is_some());

        // 4. Dropped PDB with spaces in filename, BOM, and Latin-1 REMARK byte while in Factory mode
        ui.set_workbench_mode(crate::state::WorkbenchMode::Factory, &state);
        let mut pdb_bytes = Vec::new();
        pdb_bytes.extend_from_slice("\u{feff}REMARK bearing clearance 3.4 ".as_bytes());
        pdb_bytes.push(0xC5); // Latin-1 'Å'
        pdb_bytes.extend_from_slice(
            b"\n\
ATOM      1  C1  BRG A   1       0.000   0.000   0.000  1.00  0.00           C\n\
ATOM      2  C2  BRG A   1       1.540   0.000   0.000  1.00  0.00           C\n\
CONECT    1    2\n\
END\n",
        );
        ui.handle_dropped_file("large bearing.pdb", &pdb_bytes, &state);
        assert_eq!(state.borrow().assembly.atoms.len(), 2);
        assert_eq!(
            state.borrow().last_import_filename.as_deref(),
            Some("large bearing.pdb")
        );
        assert_eq!(
            ui.workbench_mode.get_untracked(),
            crate::state::WorkbenchMode::Design
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            let tmp_dir =
                std::env::temp_dir().join(format!("eutactic_drop_test_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp_dir);
            std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

            // Native dropped .pdb with space in filename
            let pdb_path = tmp_dir.join("large bearing.pdb");
            std::fs::write(&pdb_path, &pdb_bytes).expect("write temp pdb");
            ui.handle_dropped_path(&pdb_path, &state);
            assert_eq!(state.borrow().assembly.atoms.len(), 2);
            assert_eq!(
                state.borrow().last_import_filename.as_deref(),
                Some("large bearing.pdb")
            );

            // Native dropped .eutactic.toml preserves active_recipe_path for live reload
            let recipe_path = tmp_dir.join("bearing.eutactic.toml");
            std::fs::write(&recipe_path, toml).expect("write temp recipe");
            ui.handle_dropped_path(&recipe_path, &state);
            assert_eq!(
                state.borrow().active_recipe_path.as_deref(),
                Some(recipe_path.as_path())
            );

            // Native dropped .eutactic preserves active_project_path for Cmd+S save
            let proj_path = tmp_dir.join("bearing.eutactic");
            std::fs::write(&proj_path, &bundle_json).expect("write temp project");
            ui.handle_dropped_path(&proj_path, &state);
            assert_eq!(
                state.borrow().active_project_path.as_deref(),
                Some(proj_path.as_path())
            );

            // Dropping a plain directory leaves the loaded assembly intact
            let atoms_before = state.borrow().assembly.atoms.len();
            ui.handle_dropped_path(&tmp_dir, &state);
            assert_eq!(state.borrow().assembly.atoms.len(), atoms_before);

            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }
}

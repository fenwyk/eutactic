//! Cancel-safe background worker for assembly builds, FIRE relaxation, and kinematic PMF sweeps.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eutactic_cad::{BuildOutput, PresetParams, build_preset};
use eutactic_core::{
    Assembly, BuildBudget, DfmConfig, DfmReport, DrcConfig, DrcReport, MaterializeError,
    run_atomic_dfm, run_drc,
};
use eutactic_phys::{
    FireConfig, ForceFieldTopology, PmfCurve, RelaxationResult, Trajectory, compute_mate_pmf,
    evaluate_forces, relax_fire_cpu_recorded,
};
use web_time::Instant;

/// Payload returned by a completed background job.
#[derive(Debug)]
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
        initial_energy: eutactic_phys::EnergyBreakdown,
    },
    /// Completed FIRE relaxation with updated coordinates, refreshed DRC, and playback trajectory.
    Relaxed {
        /// Relaxation convergence and strain/force telemetry.
        result: RelaxationResult,
        /// Refreshed Atomic DRC report on relaxed geometry.
        drc: DrcReport,
        /// Recorded FIRE minimization trajectory ready for playback & RMSD diffing.
        trajectory: Trajectory,
    },
    /// Completed kinematic PMF curve along a mate.
    Pmf(Option<PmfCurve>),
    /// Completed Atomic DFM 5-axis tooltip accessibility report.
    Dfm(DfmReport),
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

/// Non-blocking worker keeping heavy builds, FIRE relaxation, and PMF sweeps off the UI thread.
pub struct BuildWorker {
    next_job_id: u64,
    active_cancel: Option<Arc<AtomicBool>>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: std::sync::mpsc::Receiver<WorkerJobResult>,
    #[cfg(not(target_arch = "wasm32"))]
    tx: std::sync::mpsc::Sender<WorkerJobResult>,
    #[cfg(target_arch = "wasm32")]
    pending: Option<WorkerJobResult>,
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
        Self {
            next_job_id: 1,
            active_cancel: None,
            #[cfg(not(target_arch = "wasm32"))]
            rx,
            #[cfg(not(target_arch = "wasm32"))]
            tx,
            #[cfg(target_arch = "wasm32")]
            pending: None,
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

    /// Submits a cancel-safe parametric build + DRC + initial strain evaluation.
    pub fn submit_build(&mut self, params: PresetParams, max_atoms: usize) -> u64 {
        let (job_id, cancel) = self.alloc_job("Building…");
        let budget = BuildBudget {
            max_atoms,
            cancel: Some(cancel),
        };
        self.dispatch(job_id, move || {
            let output = build_preset(&params, &budget)?;
            let (strain, fmag, energy) = if output.assembly.atoms.len() <= 100_000 {
                let topo = ForceFieldTopology::from_assembly(&output.assembly, &[]);
                let eval = evaluate_forces(&topo, &output.assembly.posed_positions());
                (
                    eval.per_atom_strain_ev,
                    eval.per_atom_force_mag,
                    eval.energy,
                )
            } else {
                let n = output.assembly.atoms.len();
                (
                    vec![0.0; n],
                    vec![0.0; n],
                    eutactic_phys::EnergyBreakdown::default(),
                )
            };
            Ok(WorkerPayload::Built {
                output,
                initial_strain_ev: strain,
                initial_force_mag: fmag,
                initial_energy: energy,
            })
        });
        job_id
    }

    /// Submits a FIRE energy minimization pass on `assembly`.
    pub fn submit_relax(&mut self, mut assembly: Assembly, config: FireConfig) -> u64 {
        let (job_id, _cancel) = self.alloc_job("Relaxing (FIRE)…");
        self.dispatch(job_id, move || {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let topo = ForceFieldTopology::from_assembly(&assembly, &[]);
            let posed = assembly.posed_positions();
            let (result, trajectory) = relax_fire_cpu_recorded(&topo, &posed, &config, 24);
            for (atom, p) in assembly.atoms.iter_mut().zip(result.positions.iter()) {
                atom.pos = [p.x, p.y, p.z];
            }
            // Reset mates to zero since `result.positions` are already posed in world coordinates.
            for mate in &mut assembly.mates {
                mate.set_scalar(0.0);
            }
            let drc = run_drc(&assembly, &DrcConfig::default());
            Ok(WorkerPayload::Relaxed {
                result,
                drc,
                trajectory,
            })
        });
        job_id
    }

    /// Submits a kinematic PMF sweep along `mate_index`.
    pub fn submit_pmf(&mut self, assembly: Assembly, mate_index: usize, samples: usize) -> u64 {
        let (job_id, _cancel) = self.alloc_job("Computing PMF…");
        self.dispatch(job_id, move || {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let curve = compute_mate_pmf(&assembly, mate_index, samples, 0);
            Ok(WorkerPayload::Pmf(curve))
        });
        job_id
    }

    /// Submits a background 5-axis mechanosynthetic Atomic DFM reachability audit.
    pub fn submit_dfm(&mut self, assembly: Assembly, config: DfmConfig) -> u64 {
        let (job_id, _cancel) = self.alloc_job("Auditing DFM…");
        self.dispatch(job_id, move || {
            if assembly.atoms.len() > 150_000 {
                return Err(MaterializeError::AtomBudgetExceeded {
                    estimated: assembly.atoms.len(),
                    max_atoms: 150_000,
                });
            }
            let report = run_atomic_dfm(&assembly, &config);
            Ok(WorkerPayload::Dfm(report))
        });
        job_id
    }

    fn dispatch<F>(&mut self, job_id: u64, task: F)
    where
        F: FnOnce() -> Result<WorkerPayload, MaterializeError> + Send + 'static,
    {
        #[cfg(not(target_arch = "wasm32"))]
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

        #[cfg(target_arch = "wasm32")]
        {
            let start = Instant::now();
            let outcome = task();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            self.pending = Some(WorkerJobResult {
                job_id,
                elapsed_ms,
                outcome,
            });
        }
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
            let res = self.pending.take()?;
            if self.in_flight.is_some_and(|(id, _)| id == res.job_id) {
                self.in_flight = None;
                Some(res)
            } else {
                None
            }
        }
    }
}

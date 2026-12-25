//! Cancel-safe background assembly builder with a hard atom-budget circuit breaker.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eutactic_cad::{BuildOutput, PresetParams, build_preset};
use eutactic_core::{BuildBudget, MaterializeError};
use web_time::Instant;

/// Result delivered when a background build completes.
#[derive(Debug)]
pub struct WorkerBuildResult {
    /// Monotonic job ID used to discard stale completions.
    pub job_id: u64,
    /// Elapsed wall-clock time in milliseconds.
    pub elapsed_ms: f64,
    /// Build output or cancellation/budget error.
    pub outcome: Result<BuildOutput, MaterializeError>,
}

/// Non-blocking build worker that never stalls the UI thread on large crystal fills.
pub struct BuildWorker {
    next_job_id: u64,
    active_cancel: Option<Arc<AtomicBool>>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: std::sync::mpsc::Receiver<WorkerBuildResult>,
    #[cfg(not(target_arch = "wasm32"))]
    tx: std::sync::mpsc::Sender<WorkerBuildResult>,
    #[cfg(target_arch = "wasm32")]
    pending: Option<WorkerBuildResult>,
    in_flight: Option<u64>,
}

impl Default for BuildWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildWorker {
    /// Creates a new background build worker.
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

    /// Returns `true` while a background build job is currently running.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Cancels any previous build and starts a fresh build for `params` with `max_atoms`.
    pub fn submit(&mut self, params: PresetParams, max_atoms: usize) -> u64 {
        if let Some(prev) = self.active_cancel.take() {
            prev.store(true, Ordering::Relaxed);
        }
        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1);
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        self.in_flight = Some(job_id);

        let budget = BuildBudget {
            max_atoms,
            cancel: Some(cancel),
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let start = Instant::now();
                let outcome = build_preset(&params, &budget);
                let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
                let _ = tx.send(WorkerBuildResult {
                    job_id,
                    elapsed_ms,
                    outcome,
                });
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            let start = Instant::now();
            let outcome = build_preset(&params, &budget);
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            self.pending = Some(WorkerBuildResult {
                job_id,
                elapsed_ms,
                outcome,
            });
        }

        job_id
    }

    /// Polls for the latest completed build result, dropping any stale superseded jobs.
    pub fn poll(&mut self) -> Option<WorkerBuildResult> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut latest = None;
            while let Ok(res) = self.rx.try_recv() {
                if Some(res.job_id) == self.in_flight {
                    self.in_flight = None;
                    latest = Some(res);
                }
            }
            latest
        }
        #[cfg(target_arch = "wasm32")]
        {
            let res = self.pending.take()?;
            if Some(res.job_id) == self.in_flight {
                self.in_flight = None;
                Some(res)
            } else {
                None
            }
        }
    }
}

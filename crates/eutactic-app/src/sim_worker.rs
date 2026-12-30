//! Dedicated background simulation thread for interactive native desktop playback.
//!
//! Moves [`MultibodySimulation::step_n`] off the UI / render thread onto a persistent worker
//! thread communicating through a command channel and a single latest-frame snapshot slot
//! (`Arc<Mutex<Option<SimSnapshot>>>`). The render thread swaps out the newest snapshot in
//! microseconds, guaranteeing locked 60–120 fps viewport orbiting even on `100k+`-atom
//! `AtomicContact` assemblies, while synchronous callers (`step_machine_sim`, `workflow_e2e`,
//! headless capture, joint editors) reclaim full exclusive ownership on demand.
//!
//! On `wasm32`, [`MachineSimWorker`] compiles to a lightweight zero-thread stub so the browser
//! build continues using the budget-adaptive frame loop cleanly.

use eutactic_phys::{
    FluidSiteRender, JointDriveKind, MachineSpec, MultibodySimulation, MultibodyTelemetry,
    PartInertia,
};

/// Smoothed simulation throughput telemetry emitted by [`MachineSimWorker`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SimPerfStats {
    /// Exponentially smoothed wall-clock duration per physics step (`ms/step`).
    pub step_ms_ema: f64,
    /// Measured wall-clock throughput (`steps/s`) over the recent rolling window.
    pub steps_per_sec: f64,
}

/// Latest renderable frame snapshot published by the background simulation worker.
#[derive(Debug, Clone)]
pub struct SimSnapshot {
    /// Monotonic checkout generation so stale frames from a prior session are discarded.
    pub generation: u64,
    /// Latest column-major `4×4` GPU transforms for every assembly part.
    pub part_transforms: Vec<[[f32; 4]; 4]>,
    /// Latest world-space working-fluid molecule spheres.
    pub fluid_sites: Vec<FluidSiteRender>,
    /// Latest thermodynamic, First-Law, and per-joint telemetry.
    pub telemetry: MultibodyTelemetry,
    /// Latest smoothed throughput metrics (`ms/step` and `steps/s`).
    pub perf: SimPerfStats,
    /// Non-`None` if the integrator encountered a numerical error and paused automatically.
    pub error: Option<String>,
}

/// Cached UI-readable metadata for one primary joint while the live simulator is checked out
/// on the background worker thread.
#[derive(Debug, Clone)]
pub struct MachineJointUiMeta {
    /// Index in [`MachineSpec::joints`].
    pub spec_joint_idx: usize,
    /// Owning part ID, if any.
    pub part_id: Option<u16>,
    /// Whether any active drive currently targets this joint.
    pub is_driven: bool,
    /// Active drive mode, if driven.
    pub drive_kind: Option<JointDriveKind>,
    /// Harmonic oscillator frequency (`GHz`), if harmonic.
    pub harmonic_freq_ghz: Option<f64>,
    /// Active drive target magnitude and unit label, if driven.
    pub drive_target: Option<(f64, &'static str)>,
    /// Idealized PMF barrier amplitude (`meV`), if applicable.
    pub pmf_mev: Option<f64>,
    /// Active hard-stop bounds `(min_q, max_q)`, if present.
    pub hard_stop: Option<(f64, f64)>,
}

/// Lightweight UI snapshot of [`MultibodySimulation`] metadata kept on the main thread so the
/// inspector, drawer, and 3D drive overlays never block on the background simulation thread.
#[derive(Debug, Clone)]
pub struct MachineUiSnapshot {
    /// Cloned machine specification (joints, drives, mode, temperature).
    pub spec: MachineSpec,
    /// Active global drive effort/speed multiplier.
    pub drive_scale: f64,
    /// Per-part atomistic inertias (used by 3D torque/thrust overlays).
    pub part_inertias: Vec<PartInertia>,
    /// Per-joint UI metadata aligned with `spec.joints`.
    pub joint_meta: Vec<MachineJointUiMeta>,
}

impl MachineUiSnapshot {
    /// Captures a lightweight metadata snapshot from `sim`.
    #[must_use]
    pub fn from_sim(sim: &MultibodySimulation) -> Self {
        let mut joint_meta = Vec::with_capacity(sim.spec.joints.len());
        for (j_idx, j) in sim.spec.joints.iter().enumerate() {
            joint_meta.push(MachineJointUiMeta {
                spec_joint_idx: j_idx,
                part_id: j.part_id(),
                is_driven: sim.is_joint_driven(j_idx),
                drive_kind: sim.joint_drive_kind(j_idx),
                harmonic_freq_ghz: sim.joint_harmonic_freq_ghz(j_idx),
                drive_target: sim.joint_drive_target_si(j_idx),
                pmf_mev: sim.joint_pmf_amplitude_mev(j_idx),
                hard_stop: sim.joint_hard_stop_bounds(j_idx),
            });
        }
        Self {
            spec: sim.spec.clone(),
            drive_scale: sim.drive_scale,
            part_inertias: sim.part_inertias.clone(),
            joint_meta,
        }
    }

    /// Returns cached UI metadata for `spec_joint_idx`.
    #[must_use]
    pub fn joint(&self, spec_joint_idx: usize) -> Option<&MachineJointUiMeta> {
        self.joint_meta.get(spec_joint_idx)
    }
}

/// Formats `ms/step` and `steps/s` in plain engineering units for the `Machine Sim` telemetry card.
#[must_use]
pub fn format_throughput_line(step_ms_ema: f64, steps_per_sec: f64) -> Option<String> {
    if !step_ms_ema.is_finite() || step_ms_ema <= 0.0 {
        return None;
    }
    let sps = if steps_per_sec.is_finite() && steps_per_sec > 0.0 {
        steps_per_sec
    } else {
        1_000.0 / step_ms_ema
    };
    if step_ms_ema < 0.10 {
        Some(format!(
            "Throughput {:.0} µs/step · {:.0} steps/s",
            step_ms_ema * 1_000.0,
            sps
        ))
    } else {
        Some(format!(
            "Throughput {:.2} ms/step · {:.0} steps/s",
            step_ms_ema, sps
        ))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use eutactic_phys::MultibodySimulation;

    use super::{SimPerfStats, SimSnapshot};

    enum WorkerCmd {
        Start {
            sim: Box<MultibodySimulation>,
            generation: u64,
            substeps_per_frame: usize,
        },
        SetDriveScale(f64),
        SetTemperature(f64),
        SetSubstepsPerFrame(usize),
        Reclaim {
            reply: mpsc::SyncSender<Option<Box<MultibodySimulation>>>,
        },
        Shutdown,
    }

    /// Persistent background simulation worker using a loan/reclaim ownership model.
    #[derive(Debug)]
    pub struct MachineSimWorker {
        cmd_tx: Option<mpsc::Sender<WorkerCmd>>,
        latest: Arc<Mutex<Option<SimSnapshot>>>,
        handle: Option<JoinHandle<()>>,
        active: bool,
        generation: u64,
    }

    impl Default for MachineSimWorker {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MachineSimWorker {
        /// Creates a new idle worker without spawning an OS thread until live playback begins.
        #[must_use]
        pub fn new() -> Self {
            Self {
                cmd_tx: None,
                latest: Arc::new(Mutex::new(None)),
                handle: None,
                active: false,
                generation: 0,
            }
        }

        /// Returns `true` while a [`MultibodySimulation`] is checked out on the worker thread.
        #[must_use]
        pub const fn is_active(&self) -> bool {
            self.active
        }

        /// Spawns the worker thread lazily if not already running.
        fn ensure_spawned(&mut self) -> Option<&mpsc::Sender<WorkerCmd>> {
            if self.cmd_tx.is_none() {
                let (tx, rx) = mpsc::channel::<WorkerCmd>();
                let latest = Arc::clone(&self.latest);
                let spawned = thread::Builder::new()
                    .name("eutactic-sim-worker".to_string())
                    .spawn(move || worker_loop(rx, latest));
                if let Ok(handle) = spawned {
                    self.cmd_tx = Some(tx);
                    self.handle = Some(handle);
                }
            }
            self.cmd_tx.as_ref()
        }

        /// Moves `sim` onto the background worker thread and begins continuous stepping.
        ///
        /// If thread creation fails, returns `Err(Box::new(sim))` so the caller can fall back synchronously.
        pub fn start(
            &mut self,
            sim: MultibodySimulation,
            substeps_per_frame: usize,
        ) -> Result<(), Box<MultibodySimulation>> {
            self.generation = self.generation.wrapping_add(1).max(1);
            let gen_id = self.generation;
            if let Ok(mut slot) = self.latest.lock() {
                *slot = None;
            }
            let Some(tx) = self.ensure_spawned() else {
                return Err(Box::new(sim));
            };
            let boxed = Box::new(sim);
            match tx.send(WorkerCmd::Start {
                sim: boxed,
                generation: gen_id,
                substeps_per_frame: substeps_per_frame.clamp(1, 200),
            }) {
                Ok(()) => {
                    self.active = true;
                    Ok(())
                }
                Err(mpsc::SendError(WorkerCmd::Start { sim, .. })) => Err(sim),
                Err(_) => unreachable_fallback_err(),
            }
        }

        /// Updates `drive_scale` live on the worker without reclaiming ownership.
        pub fn set_drive_scale(&self, scale: f64) {
            if self.active
                && let Some(ref tx) = self.cmd_tx
            {
                let _ = tx.send(WorkerCmd::SetDriveScale(scale));
            }
        }

        /// Updates bath temperature (`K`) live on the worker without reclaiming ownership.
        pub fn set_temperature(&self, temp_k: f64) {
            if self.active
                && let Some(ref tx) = self.cmd_tx
            {
                let _ = tx.send(WorkerCmd::SetTemperature(temp_k));
            }
        }

        /// Updates the target steps-per-60Hz-frame pacing cap live on the worker.
        pub fn set_substeps_per_frame(&self, substeps: usize) {
            if self.active
                && let Some(ref tx) = self.cmd_tx
            {
                let _ = tx.send(WorkerCmd::SetSubstepsPerFrame(substeps.clamp(1, 200)));
            }
        }

        /// Non-blocking latest-frame snapshot swap for `on_pre_render` (`< 2 µs`).
        #[must_use]
        pub fn take_latest(&self) -> Option<SimSnapshot> {
            if !self.active {
                return None;
            }
            let mut slot = self.latest.try_lock().ok()?;
            let snap = slot.take()?;
            if snap.generation == self.generation {
                Some(snap)
            } else {
                None
            }
        }

        /// Reclaims exclusive ownership of the live [`MultibodySimulation`] from the worker.
        pub fn reclaim(&mut self) -> Option<MultibodySimulation> {
            if !self.active {
                return None;
            }
            self.active = false;
            if let Ok(mut slot) = self.latest.lock() {
                *slot = None;
            }
            let tx = self.cmd_tx.as_ref()?;
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if tx.send(WorkerCmd::Reclaim { reply: reply_tx }).is_err() {
                return None;
            }
            reply_rx.recv().ok().flatten().map(|b| *b)
        }
    }

    impl Drop for MachineSimWorker {
        fn drop(&mut self) {
            if let Some(tx) = self.cmd_tx.take() {
                let _ = tx.send(WorkerCmd::Shutdown);
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn unreachable_fallback_err() -> Result<(), Box<MultibodySimulation>> {
        // SendError on WorkerCmd::Start always carries Start back; this branch is unreachable
        // in practice without panicking.
        Ok(())
    }

    fn publish_snapshot(
        latest: &Arc<Mutex<Option<SimSnapshot>>>,
        sim: &MultibodySimulation,
        generation: u64,
        perf: SimPerfStats,
        error: Option<String>,
    ) {
        let snap = SimSnapshot {
            generation,
            part_transforms: sim.compute_part_transforms_f32(),
            fluid_sites: sim.fluid_site_spheres(),
            telemetry: sim.telemetry(),
            perf,
            error,
        };
        if let Ok(mut slot) = latest.lock() {
            *slot = Some(snap);
        }
    }

    fn worker_loop(rx: mpsc::Receiver<WorkerCmd>, latest: Arc<Mutex<Option<SimSnapshot>>>) {
        let mut active_sim: Option<Box<MultibodySimulation>> = None;
        let mut paused_on_err = false;
        let mut generation: u64 = 0;
        let mut substeps_per_frame: usize = 12;
        let mut step_ms_ema: f64 = 0.0;
        let mut steps_per_sec: f64 = 0.0;
        let mut rate_window_start = Instant::now();
        let mut rate_window_steps: usize = 0;
        let mut pace_epoch = Instant::now();
        let mut pace_steps: usize = 0;

        loop {
            // When idle or paused after an error, block with zero CPU until the next command.
            if active_sim.is_none() || paused_on_err {
                match rx.recv() {
                    Ok(cmd) => {
                        if !handle_cmd(
                            cmd,
                            &mut active_sim,
                            &mut paused_on_err,
                            &mut generation,
                            &mut substeps_per_frame,
                            &mut step_ms_ema,
                            &mut steps_per_sec,
                            &mut rate_window_start,
                            &mut rate_window_steps,
                            &mut pace_epoch,
                            &mut pace_steps,
                        ) {
                            break;
                        }
                    }
                    Err(_) => break,
                }
                continue;
            }

            // Drain any pending commands immediately for sub-millisecond control responsiveness.
            let mut should_exit = false;
            while let Ok(cmd) = rx.try_recv() {
                if !handle_cmd(
                    cmd,
                    &mut active_sim,
                    &mut paused_on_err,
                    &mut generation,
                    &mut substeps_per_frame,
                    &mut step_ms_ema,
                    &mut steps_per_sec,
                    &mut rate_window_start,
                    &mut rate_window_steps,
                    &mut pace_epoch,
                    &mut pace_steps,
                ) {
                    should_exit = true;
                    break;
                }
            }
            if should_exit {
                break;
            }
            if active_sim.is_none() || paused_on_err {
                continue;
            }

            // Target steady cadence (`substeps_per_frame * 60` steps/s max) so light presets do
            // not burn 100% CPU while heavy assemblies run at full unthrottled throughput.
            let target_sps = (substeps_per_frame.clamp(1, 200) as f64) * 60.0;
            let elapsed_pace = pace_epoch.elapsed().as_secs_f64();
            let expected_s = (pace_steps as f64) / target_sps;
            if expected_s > elapsed_pace + 0.001 {
                let wait_dur = Duration::from_secs_f64((expected_s - elapsed_pace).min(0.008));
                match rx.recv_timeout(wait_dur) {
                    Ok(cmd) => {
                        if !handle_cmd(
                            cmd,
                            &mut active_sim,
                            &mut paused_on_err,
                            &mut generation,
                            &mut substeps_per_frame,
                            &mut step_ms_ema,
                            &mut steps_per_sec,
                            &mut rate_window_start,
                            &mut rate_window_steps,
                            &mut pace_epoch,
                            &mut pace_steps,
                        ) {
                            break;
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            } else if elapsed_pace > 0.5 {
                // Reset pacing epoch periodically so slow machines never accumulate debt.
                pace_epoch = Instant::now();
                pace_steps = 0;
            }

            // Step in small adaptive bursts (`<= 4 ms` per burst) so `Reclaim` stays snappy.
            let take = if step_ms_ema <= 0.0 {
                1
            } else {
                let fit = (3.5 / step_ms_ema).floor().max(1.0) as usize;
                fit.min(3).min(substeps_per_frame.clamp(1, 200))
            };

            if let Some(ref mut sim) = active_sim {
                let t0 = Instant::now();
                match sim.step_n(take) {
                    Ok(()) => {
                        let per_step_ms = t0.elapsed().as_secs_f64() * 1_000.0 / (take as f64);
                        step_ms_ema = if step_ms_ema <= 0.0 {
                            per_step_ms
                        } else {
                            step_ms_ema * 0.75 + per_step_ms * 0.25
                        };
                        rate_window_steps += take;
                        pace_steps += take;
                        let win_s = rate_window_start.elapsed().as_secs_f64();
                        if win_s >= 0.20 {
                            let inst_sps = (rate_window_steps as f64) / win_s;
                            steps_per_sec = if steps_per_sec <= 0.0 {
                                inst_sps
                            } else {
                                steps_per_sec * 0.6 + inst_sps * 0.4
                            };
                            rate_window_start = Instant::now();
                            rate_window_steps = 0;
                        } else if steps_per_sec <= 0.0 && step_ms_ema > 0.0 {
                            steps_per_sec = (1_000.0 / step_ms_ema).min(target_sps);
                        }
                        publish_snapshot(
                            &latest,
                            sim,
                            generation,
                            SimPerfStats {
                                step_ms_ema,
                                steps_per_sec,
                            },
                            None,
                        );
                    }
                    Err(err) => {
                        paused_on_err = true;
                        publish_snapshot(
                            &latest,
                            sim,
                            generation,
                            SimPerfStats {
                                step_ms_ema,
                                steps_per_sec,
                            },
                            Some(err.to_string()),
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_cmd(
        cmd: WorkerCmd,
        active_sim: &mut Option<Box<MultibodySimulation>>,
        paused_on_err: &mut bool,
        generation: &mut u64,
        substeps_per_frame: &mut usize,
        step_ms_ema: &mut f64,
        steps_per_sec: &mut f64,
        rate_window_start: &mut Instant,
        rate_window_steps: &mut usize,
        pace_epoch: &mut Instant,
        pace_steps: &mut usize,
    ) -> bool {
        match cmd {
            WorkerCmd::Start {
                sim,
                generation: gen_id,
                substeps_per_frame: spf,
            } => {
                *active_sim = Some(sim);
                *paused_on_err = false;
                *generation = gen_id;
                *substeps_per_frame = spf.clamp(1, 200);
                *step_ms_ema = 0.0;
                *steps_per_sec = 0.0;
                *rate_window_start = Instant::now();
                *rate_window_steps = 0;
                *pace_epoch = Instant::now();
                *pace_steps = 0;
                true
            }
            WorkerCmd::SetDriveScale(scale) => {
                if let Some(ref mut sim) = *active_sim {
                    sim.drive_scale = scale;
                }
                true
            }
            WorkerCmd::SetTemperature(temp_k) => {
                if let Some(ref mut sim) = *active_sim {
                    sim.set_temperature_k(temp_k);
                }
                true
            }
            WorkerCmd::SetSubstepsPerFrame(spf) => {
                *substeps_per_frame = spf.clamp(1, 200);
                *pace_epoch = Instant::now();
                *pace_steps = 0;
                true
            }
            WorkerCmd::Reclaim { reply } => {
                let taken = active_sim.take();
                *paused_on_err = false;
                let _ = reply.send(taken);
                true
            }
            WorkerCmd::Shutdown => false,
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use eutactic_phys::MultibodySimulation;

    use super::SimSnapshot;

    /// Inert `wasm32` stub; browser builds use the budget-adaptive frame loop in `state.rs`.
    #[derive(Debug, Default)]
    pub struct MachineSimWorker;

    impl MachineSimWorker {
        /// Creates a no-op `wasm32` worker handle.
        #[must_use]
        pub const fn new() -> Self {
            Self
        }

        /// Always `false` on `wasm32`.
        #[must_use]
        pub const fn is_active(&self) -> bool {
            false
        }

        /// Returns `Err(Box::new(sim))` so `state.rs` executes its synchronous budget-adaptive loop.
        pub fn start(
            &mut self,
            sim: MultibodySimulation,
            _substeps_per_frame: usize,
        ) -> Result<(), Box<MultibodySimulation>> {
            Err(Box::new(sim))
        }

        /// No-op on `wasm32`.
        pub fn set_drive_scale(&self, _scale: f64) {}

        /// No-op on `wasm32`.
        pub fn set_temperature(&self, _temp_k: f64) {}

        /// No-op on `wasm32`.
        pub fn set_substeps_per_frame(&self, _substeps: usize) {}

        /// Always `None` on `wasm32`.
        #[must_use]
        pub const fn take_latest(&self) -> Option<SimSnapshot> {
            None
        }

        /// Always `None` on `wasm32`.
        pub fn reclaim(&mut self) -> Option<MultibodySimulation> {
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::MachineSimWorker;
#[cfg(target_arch = "wasm32")]
pub use wasm::MachineSimWorker;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::thread;
    use std::time::{Duration, Instant};

    use eutactic_cad::{PresetKind, PresetParams, build_preset};
    use eutactic_core::BuildBudget;
    use eutactic_phys::{MachineSpec, MultibodySimulation};

    use super::{MachineSimWorker, format_throughput_line};

    #[test]
    fn background_worker_steps_publishes_snapshots_and_reclaims_cleanly() {
        let asm = build_preset(
            &PresetParams::default_for(PresetKind::SleeveBearing),
            &BuildBudget::default(),
        )
        .expect("preset")
        .assembly;
        let spec = MachineSpec::from_assembly_mates(&asm);
        let sim = MultibodySimulation::new(&asm, spec).expect("sim");

        let mut worker = MachineSimWorker::new();
        assert!(!worker.is_active());
        worker.start(sim, 12).expect("worker start");
        assert!(worker.is_active());

        worker.set_drive_scale(1.5);
        worker.set_temperature(300.0);

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut latest = None;
        while Instant::now() < deadline {
            if let Some(snap) = worker.take_latest()
                && snap.telemetry.step_count >= 5
            {
                latest = Some(snap);
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        let snap = latest.expect("expected live background simulation snapshot");
        assert!(snap.error.is_none());
        assert!(snap.telemetry.step_count >= 5);
        assert!(snap.perf.step_ms_ema > 0.0);
        assert!(snap.perf.steps_per_sec > 0.0);
        assert!(!snap.part_transforms.is_empty());

        let reclaimed = worker.reclaim().expect("reclaim sim");
        assert!(!worker.is_active());
        assert!(reclaimed.telemetry().step_count >= snap.telemetry.step_count);
        assert!((reclaimed.drive_scale - 1.5).abs() < 1.0e-12);
    }

    #[test]
    fn throughput_formatter_uses_microseconds_below_100us_and_ms_above() {
        let fast = format_throughput_line(0.042, 720.0).expect("fast");
        assert_eq!(fast, "Throughput 42 µs/step · 720 steps/s");
        let med = format_throughput_line(0.42, 680.0).expect("med");
        assert_eq!(med, "Throughput 0.42 ms/step · 680 steps/s");
        assert!(format_throughput_line(0.0, 0.0).is_none());
    }
}

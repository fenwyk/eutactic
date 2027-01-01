//! GPU-accelerated FIRE relaxation and BAOAB Langevin MD entrypoints (sync and async).

use std::sync::atomic::{AtomicBool, Ordering};

use eutactic_core::Element;
use glam::DVec3;

use crate::delta_mlp::{DeltaPotentialError, TwoScaleDeltaPotential};
#[cfg(not(target_arch = "wasm32"))]
use crate::dynamics::run_langevin_md_generic;
use crate::dynamics::{LangevinConfig, LangevinResult, run_langevin_md_generic_async};
use crate::fire::{EnergyBreakdown, FireConfig, RelaxationResult};
use crate::fire_warmstart::{FirePreconditionerOperator, FireWarmStartModel};
use crate::forcefield::ForceFieldTopology;
use crate::trajectory::Trajectory;

use super::GpuFireSolver;
use super::session::{GpuEvalSession, map_read_buffer_async};

impl GpuFireSolver {
    /// Runs GPU-accelerated FIRE energy minimization with persistent GPU buffers and Verlet
    /// skin-margin cell-list caching (`skin = 0.6 Å`), supporting both pure UFF and fused
    /// UFF + [`TwoScaleDeltaPotential`], and records a playback [`Trajectory`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn relax_fire_gpu_recorded(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        config: &FireConfig,
        max_frames: usize,
    ) -> Result<(RelaxationResult, Trajectory), DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let cap = max_frames.clamp(2, 64);
        let stride = (config.max_steps / (cap - 1)).max(1);
        let source = match delta {
            Some(d) => format!("GPU FIRE Relaxation ({})", d.metadata.name),
            None => "GPU FIRE Relaxation (UFF)".to_string(),
        };
        let mut start_pos = initial_positions.to_vec();
        let mut warm_steps_used = 0usize;
        let mut true_initial_energy: Option<EnergyBreakdown> = None;
        if config.use_neural_warmstart && config.max_steps >= 4 && !start_pos.is_empty() {
            let model = FireWarmStartModel::default_active();
            let op = FirePreconditionerOperator::build(&model, topo, &start_pos, &[]);
            let mut p_dir = vec![DVec3::ZERO; start_pos.len()];
            let mut tmp_hx = vec![DVec3::ZERO; start_pos.len()];
            let mut cur_eval = session.evaluate(&start_pos);
            true_initial_energy = Some(cur_eval.energy);
            let step_cap = config.max_disp_angstrom.max(0.02);
            for _ in 0..model.warm_steps.min(config.max_steps / 2) {
                if cur_eval.energy.max_force_ev_a <= config.force_tol_ev_a {
                    break;
                }
                op.solve_damped_jacobi_into(&cur_eval.forces, 5, &mut p_dir, &mut tmp_hx);
                let max_p = p_dir.iter().map(|v| v.length()).fold(0.0_f64, f64::max);
                if max_p <= 1e-12 {
                    break;
                }
                let scale = if max_p > step_cap {
                    step_cap / max_p
                } else {
                    1.0
                };
                let cand: Vec<DVec3> = start_pos
                    .iter()
                    .zip(p_dir.iter())
                    .enumerate()
                    .map(|(i, (&p, &dp))| {
                        if topo.frozen.get(i).copied().unwrap_or(false) {
                            p
                        } else {
                            p + dp * scale
                        }
                    })
                    .collect();
                warm_steps_used += 1;
                let cand_eval = session.evaluate(&cand);
                if cand_eval.energy.total_ev.is_finite()
                    && cand_eval.energy.total_ev < cur_eval.energy.total_ev
                {
                    start_pos = cand;
                    cur_eval = cand_eval;
                } else {
                    let _ = session.evaluate(&start_pos);
                    break;
                }
            }
        }
        let rem_cfg = FireConfig {
            max_steps: config.max_steps.saturating_sub(warm_steps_used),
            ..*config
        };
        let (mut res, trajectory) =
            session.run_fire_gpu_resident(&start_pos, &rem_cfg, stride, &source);
        if let Some(init_e) = true_initial_energy {
            res.initial_energy = init_e;
        }
        res.steps_taken += warm_steps_used;
        Ok((res, trajectory))
    }

    /// Runs GPU-accelerated BAOAB Langevin (or NVE) molecular dynamics with persistent GPU
    /// buffers and Verlet skin-margin cell-list caching, supporting both UFF and fused
    /// UFF + [`TwoScaleDeltaPotential`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn run_langevin_md_gpu(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        initial_velocities: Option<&[DVec3]>,
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        cfg: &LangevinConfig,
    ) -> Result<LangevinResult, DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let source = match delta {
            Some(d) => format!("GPU 300 K Langevin MD ({})", d.metadata.name),
            None => "GPU 300 K Langevin MD (UFF)".to_string(),
        };
        run_langevin_md_generic(
            topo,
            initial_positions,
            initial_velocities,
            cfg,
            &source,
            |pos| Ok(session.evaluate(pos)),
        )
    }
    /// Async GPU-accelerated FIRE energy minimization with non-blocking WebGPU `map_async`
    /// readbacks (`wasm32` and native) and optional cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub async fn relax_fire_gpu_recorded_async(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        config: &FireConfig,
        max_frames: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(RelaxationResult, Trajectory), DeltaPotentialError> {
        let mut session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let cap = max_frames.clamp(2, 64);
        let stride = (config.max_steps / (cap - 1)).max(1);
        let source = match delta {
            Some(d) => format!("GPU FIRE Relaxation ({})", d.metadata.name),
            None => "GPU FIRE Relaxation (UFF)".to_string(),
        };
        let mut start_pos = initial_positions.to_vec();
        let mut warm_steps_used = 0usize;
        let mut true_initial_energy: Option<EnergyBreakdown> = None;
        if config.use_neural_warmstart && config.max_steps >= 4 && !start_pos.is_empty() {
            let model = FireWarmStartModel::default_active();
            let op = FirePreconditionerOperator::build(&model, topo, &start_pos, &[]);
            let mut p_dir = vec![DVec3::ZERO; start_pos.len()];
            let mut tmp_hx = vec![DVec3::ZERO; start_pos.len()];
            let byte_size0 = session.submit_eval_pass(&start_pos);
            let mapped0 = if byte_size0 > 0 {
                map_read_buffer_async(&self.device, &session.readback_buf, byte_size0).await
            } else {
                false
            };
            let mut cur_eval = session.finish_eval_readback(byte_size0, mapped0);
            true_initial_energy = Some(cur_eval.energy);
            let step_cap = config.max_disp_angstrom.max(0.02);
            for _ in 0..model.warm_steps.min(config.max_steps / 2) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    || cur_eval.energy.max_force_ev_a <= config.force_tol_ev_a
                {
                    break;
                }
                op.solve_damped_jacobi_into(&cur_eval.forces, 5, &mut p_dir, &mut tmp_hx);
                let max_p = p_dir.iter().map(|v| v.length()).fold(0.0_f64, f64::max);
                if max_p <= 1e-12 {
                    break;
                }
                let scale = if max_p > step_cap {
                    step_cap / max_p
                } else {
                    1.0
                };
                let cand: Vec<DVec3> = start_pos
                    .iter()
                    .zip(p_dir.iter())
                    .enumerate()
                    .map(|(i, (&p, &dp))| {
                        if topo.frozen.get(i).copied().unwrap_or(false) {
                            p
                        } else {
                            p + dp * scale
                        }
                    })
                    .collect();
                warm_steps_used += 1;
                let bsz = session.submit_eval_pass(&cand);
                let mapped = if bsz > 0 {
                    map_read_buffer_async(&self.device, &session.readback_buf, bsz).await
                } else {
                    false
                };
                let cand_eval = session.finish_eval_readback(bsz, mapped);
                if cand_eval.energy.total_ev.is_finite()
                    && cand_eval.energy.total_ev < cur_eval.energy.total_ev
                {
                    start_pos = cand;
                    cur_eval = cand_eval;
                } else {
                    let bsz_r = session.submit_eval_pass(&start_pos);
                    if bsz_r > 0 {
                        let mapped_r =
                            map_read_buffer_async(&self.device, &session.readback_buf, bsz_r).await;
                        let _ = session.finish_eval_readback(bsz_r, mapped_r);
                    }
                    break;
                }
            }
        }
        let rem_cfg = FireConfig {
            max_steps: config.max_steps.saturating_sub(warm_steps_used),
            ..*config
        };
        let (mut res, trajectory) = session
            .run_fire_gpu_resident_async(&start_pos, &rem_cfg, stride, &source, cancel)
            .await;
        if let Some(init_e) = true_initial_energy {
            res.initial_energy = init_e;
        }
        res.steps_taken += warm_steps_used;
        Ok((res, trajectory))
    }

    /// Async GPU-accelerated BAOAB Langevin (or NVE) molecular dynamics using non-blocking WebGPU
    /// `map_async` readbacks (`wasm32` and native) and optional cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_langevin_md_gpu_async(
        &self,
        topo: &ForceFieldTopology,
        initial_positions: &[DVec3],
        initial_velocities: Option<&[DVec3]>,
        elements: &[Element],
        part_ids: &[u16],
        delta: Option<&TwoScaleDeltaPotential>,
        cfg: &LangevinConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<LangevinResult, DeltaPotentialError> {
        let session =
            GpuEvalSession::new(self, topo, initial_positions, elements, part_ids, delta)?;
        let source = match delta {
            Some(d) => format!("GPU 300 K Langevin MD ({})", d.metadata.name),
            None => "GPU 300 K Langevin MD (UFF)".to_string(),
        };
        let session_cell = std::cell::RefCell::new(session);
        run_langevin_md_generic_async(
            topo,
            initial_positions,
            initial_velocities,
            cfg,
            &source,
            |pos| {
                let pos_owned = pos.to_vec();
                let session_ref = &session_cell;
                async move {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(DeltaPotentialError::InvalidModel("Cancelled".to_string()));
                    }
                    let byte_size = session_ref.borrow_mut().submit_eval_pass(&pos_owned);
                    let readback_buf = session_ref.borrow().readback_buf.clone();
                    let mapped_ok = if byte_size > 0 {
                        map_read_buffer_async(&self.device, &readback_buf, byte_size).await
                    } else {
                        false
                    };
                    let eval = session_ref
                        .borrow()
                        .finish_eval_readback(byte_size, mapped_ok);
                    Ok(eval)
                }
            },
        )
        .await
    }
}

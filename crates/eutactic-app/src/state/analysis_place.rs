//! Background physics/DRC/DFM job dispatchers, M10 mechanosynthesis placement, and frame pacing helpers.

use eutactic_core::{
    Assembly, AtomFlags, DfmBuildMode, DfmConfig, DrcConfig, Element, MechanosyntheticOp,
    SiteApproachCone, TooltipKind, evaluate_site_approach, find_diamond_100_epitaxial_pairs,
    resolve_dimer_partner, resolve_mechanosynthetic_target, run_drc,
};
use eutactic_phys::{
    BoundarySpringCalibration, FireConfig, LangevinConfig, MechanosynthConfig,
    StiffnessProbeConfig, md_drives_from_assembly_mates_with_options,
};
use glam::Vec3;
use web_time::{Duration, Instant};

use crate::renderer::ApproachConeOverlay;

use super::{WorkbenchMode, WorkbenchState};

impl WorkbenchState {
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
            || self.camera_rail_preview_playing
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
    #[cfg(not(target_arch = "wasm32"))]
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
}

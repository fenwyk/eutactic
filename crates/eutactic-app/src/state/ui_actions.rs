//! High-level [`WorkbenchUi`] command actions, dialog workflows, drag-and-drop, and preset/project switching.

use std::cell::RefCell;
use std::rc::Rc;

#[cfg(target_arch = "wasm32")]
use eutactic_cad::EngineeringReportConfig;
use eutactic_cad::{AssemblyRecipe, PresetKind, PresetParams, ProjectBundle, RecipeFormat};
use eutactic_phys::TwoScaleDeltaPotential;
use lumina_ui::widgets::NumberInputState;

use crate::preferences::{MateGizmoMode, SizePreset, WorkspaceProfile};
use crate::recipe_editor::RecipeCompileStatus;
use crate::renderer::{RenderStyle, ViewportLens};

use super::{
    ExportDraft, ForceModelKind, LengthUnit, WorkbenchMode, WorkbenchState, WorkbenchUi,
    format_count, passivant_to_idx,
};

impl WorkbenchUi {
    /// Bumps the reactive scene revision signal.
    pub fn bump_scene(&self) {
        self.scene_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps the lightweight live-telemetry HUD revision signal.
    pub fn bump_hud(&self) {
        self.hud_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps only the status-bar FPS label without rebuilding surrounding chrome or tooltips.
    pub fn bump_fps(&self) {
        self.fps_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Bumps only the status-bar viewport scale readout (`View … nm/Å`) without rebuilding sidebars.
    pub fn bump_view_span(&self) {
        self.view_span_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Sets dark/light appearance, updates `lumina-ui` theme context, and persists.
    pub fn set_dark_mode(&self, enabled: bool, state: &Rc<RefCell<WorkbenchState>>) {
        let next_prefs = {
            let mut st = state.borrow_mut();
            st.preferences.dark_mode = enabled;
            st.save_preferences_if_enabled();
            st.preferences.clone()
        };
        self.apply_theme_preferences(&next_prefs, state);
        self.bump_scene();
    }

    /// Toggles dark/light appearance and updates `lumina-ui` theme context.
    pub fn toggle_theme(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let supports_dark = state.borrow().preferences.theme.supports_dark_mode();
        if !supports_dark {
            let _ = self.toasts.info(
                "The active theme has a fixed appearance — switch to a light/dark theme in Preferences to toggle.",
            );
            return;
        }
        let next = !self.dark_mode.get_untracked();
        self.set_dark_mode(next, state);
    }

    /// Applies and persists a global UI magnification [`SizePreset`].
    pub fn set_ui_size(&self, size: SizePreset, state: &Rc<RefCell<WorkbenchState>>) {
        let next_prefs = {
            let mut st = state.borrow_mut();
            if st.preferences.ui_size == size {
                return;
            }
            st.preferences.ui_size = size;
            st.save_preferences_if_enabled();
            st.preferences.clone()
        };
        self.prefs_ui_size_select
            .selected_signal()
            .set(Some(size.index()));
        self.apply_theme_preferences(&next_prefs, state);
        self.bump_scene();
        let _ = self.toasts.info(format!(
            "UI size: {} ({}%)",
            size.display_name(),
            size.percent()
        ));
    }

    /// Steps UI magnification up one tier (saturates at [`SizePreset::ExtraLarge`]).
    pub fn increase_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        let next = current.next();
        if next != current {
            self.set_ui_size(next, state);
        }
    }

    /// Steps UI magnification down one tier (saturates at [`SizePreset::Compact`]).
    pub fn decrease_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        let prev = current.prev();
        if prev != current {
            self.set_ui_size(prev, state);
        }
    }

    /// Resets UI magnification to [`SizePreset::Compact`] (`100%`).
    pub fn reset_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let current = self.ui_size.get_untracked();
        if current != SizePreset::Compact {
            self.set_ui_size(SizePreset::Compact, state);
        }
    }

    /// Cycles UI magnification through all four presets (`Compact → Default → Large → Extra Large → Compact`).
    pub fn cycle_ui_size(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let next = self.ui_size.get_untracked().cycle();
        self.set_ui_size(next, state);
    }

    /// Sets the active length display unit (`nm` or `Å`) and persists the preference.
    pub fn set_length_unit(&self, unit: LengthUnit, state: &Rc<RefCell<WorkbenchState>>) {
        let prev_unit = self.length_unit.get_untracked();
        self.length_unit.set(unit);
        let (params, rec_opt) = {
            let mut st = state.borrow_mut();
            st.length_unit = unit;
            st.preferences.length_unit = unit;
            st.save_preferences_if_enabled();
            (st.params, st.active_recipe.clone())
        };
        self.sync_inspector_from_params(params);
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
        }
        self.sync_selected_part_inputs(&state.borrow());
        if prev_unit != unit {
            let rescale = |input: &NumberInputState| {
                let canonical_a = prev_unit.to_angstrom_f64(input.get_untracked());
                input.sync(unit.from_angstrom_f32(canonical_a));
            };
            rescale(&self.chem_zone_value);
            rescale(&self.chem_weld_fillet);
            rescale(&self.chem_link_gap);
            rescale(&self.mate_clearance_input);
            rescale(&self.cad_bool_param);
            let mate_kind = self
                .mate_kind_select
                .selected_signal()
                .get_untracked()
                .unwrap_or(0);
            if matches!(mate_kind, 1 | 2) {
                rescale(&self.mate_param_input);
            }
            *self.sweep_last_param.borrow_mut() = None;
            *self.sweep_last_param_y.borrow_mut() = None;
        }
        self.bump_scene();
    }

    /// Synchronizes inspector numeric inputs with the active preset parameters in the active display unit.
    pub fn sync_inspector_from_params(&self, params: PresetParams) {
        let u = self.length_unit.get_untracked();
        match params {
            PresetParams::HeteroatomicBearing(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.outer_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.housing_length_angstrom));
                self.o_stripes_toggle.set(p.oxygen_stripes);
                self.si_shell_toggle.set(p.silicon_shell);
            }
            PresetParams::SleeveBearing(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.outer_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.housing_length_angstrom));
                self.num_cnt_n.sync(p.shaft_cnt_n as f32);
                self.recon_toggle.set(p.reconstruct_100_dimers);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::TelescopingStrut(p) => {
                self.num_outer_r.sync(p.outer_cnt_n as f32);
                self.num_bore_r.sync(p.inner_cnt_n as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.sleeve_length_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::StewartArm(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.base_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.platform_radius_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.arm_height_angstrom));
                self.num_pose_tx
                    .sync(u.from_angstrom_f32(p.pose.tx_angstrom));
                self.num_pose_ty
                    .sync(u.from_angstrom_f32(p.pose.ty_angstrom));
                self.num_pose_tz
                    .sync(u.from_angstrom_f32(p.pose.tz_angstrom));
                self.num_pose_rx.sync(p.pose.rx_deg as f32);
                self.num_pose_ry.sync(p.pose.ry_deg as f32);
                self.num_pose_rz.sync(p.pose.rz_deg as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::ReactiveSubbox(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.patch_radius_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.approach_gap_angstrom));
            }
            PresetParams::Diamond100Seed(p) => {
                self.num_outer_r.sync(u.from_angstrom_f32(p.width_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.thickness_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::PlanetaryReducer(p) => {
                self.num_cnt_n.sync(p.sun_teeth as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::OrthogonalGears(p) => {
                self.num_cnt_n.sync(p.tooth_count as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.face_width_angstrom));
                self.num_bore_r.sync(p.bearing_cnt_n as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::StewartWorkstation(p) => {
                self.num_cnt_n.sync(p.carousel_pockets as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk0Interlock(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.rod_width_angstrom));
                self.num_length
                    .sync(u.from_angstrom_f32(p.rod_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.initial_gap_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::Pdk1Rotary(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.arm_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.bore_radius_angstrom));
                self.num_cnt_n.sync(p.pivot_cnt_n as f32);
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::FlexureHinge(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.blade_length_angstrom));
                self.num_bore_r
                    .sync(u.from_angstrom_f32(p.blade_thickness_angstrom));
                self.num_length.sync(u.from_angstrom_f32(p.depth_angstrom));
                self.num_cnt_n
                    .sync(u.from_angstrom_f32(p.tip_deflection_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::InvoluteGear(p) => {
                self.num_outer_r
                    .sync(u.from_angstrom_f32(p.pitch_radius_angstrom));
                self.num_cnt_n.sync(p.tooth_count as f32);
                self.num_length
                    .sync(u.from_angstrom_f32(p.face_width_angstrom));
                self.passivant_select
                    .selected_signal()
                    .set(Some(passivant_to_idx(p.passivant)));
            }
            PresetParams::ConcaveChannel(p) => {
                self.num_outer_r.sync(u.from_angstrom_f32(p.span_angstrom));
                self.num_length.sync(u.from_angstrom_f32(p.depth_angstrom));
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
        if self.prefs_open.get_untracked() {
            self.cancel_preferences_dialog(state);
        }
        self.shortcuts_open.set(false);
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
        if has_heteroatoms && !matches!(pot_idx, 3..=5) {
            pot_idx = 3;
            self.export_pot_select.selected_signal().set(Some(3));
        }
        let draft = ExportDraft {
            potential_idx: pot_idx,
            temperature_k: self.export_temp_input.get_untracked(),
            steps: self.export_steps_input.get_untracked(),
            include_part_groups: self.export_part_groups_toggle.get_untracked(),
            actuation_steps: self.export_actuation_input.get_untracked(),
            actuation_period_ps: self.export_actuation_period_input.get_untracked(),
            dump_dcd: self.export_dump_dcd_toggle.get_untracked(),
        };
        state.borrow_mut().export_snapshot = Some(draft);
        self.export_open.set(true);
    }

    /// Fits the 3D viewport camera to the active assembly bounds (honoring any authored recipe `[camera]` hero view).
    pub fn fit_camera(&self, state: &Rc<RefCell<WorkbenchState>>) {
        state.borrow_mut().fit_camera_with_recipe_hint();
        self.bump_view_span();
    }

    /// Reverts the last atomic or visual CAD edit and resynchronizes all UI inputs and the Live Recipe Editor.
    pub fn undo_and_sync(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let undone = state.borrow_mut().undo_direct_edit();
        if !undone {
            return false;
        }
        let rec_opt = state.borrow().active_recipe.clone();
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
            if let Ok(toml) = rec.to_toml_string() {
                self.sync_recipe_editor_text(&toml);
            }
        }
        self.sync_selected_part_inputs(&state.borrow());
        self.sync_chemistry_preview(state);
        let _ = self.toasts.info("Reverted last edit.");
        self.bump_scene();
        true
    }

    /// Re-applies the last undone atomic or visual CAD edit and resynchronizes all UI inputs and the Live Recipe Editor.
    pub fn redo_and_sync(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let redone = state.borrow_mut().redo_direct_edit();
        if !redone {
            return false;
        }
        let rec_opt = state.borrow().active_recipe.clone();
        if let Some(ref rec) = rec_opt {
            self.sync_recipe_param_inputs(rec);
            if let Ok(toml) = rec.to_toml_string() {
                self.sync_recipe_editor_text(&toml);
            }
        }
        self.sync_selected_part_inputs(&state.borrow());
        self.sync_chemistry_preview(state);
        let _ = self.toasts.info("Re-applied edit.");
        self.bump_scene();
        true
    }

    /// Toggles active playback (`Simulate`, `Factory`, or `Trajectory`) on `Space`.
    pub fn toggle_playback_space(&self, state: &Rc<RefCell<WorkbenchState>>) -> bool {
        let mode = self.workbench_mode.get_untracked();
        let mut st = state.borrow_mut();
        match mode {
            WorkbenchMode::Simulate => {
                if !st.has_machine_sim() {
                    st.init_machine_sim();
                }
                let has_dofs = st
                    .machine_telemetry
                    .as_ref()
                    .is_some_and(|t| !t.joints.is_empty());
                if !has_dofs {
                    return false;
                }
                st.machine_playing = !st.machine_playing;
                if !st.machine_playing {
                    st.reclaim_machine_sim();
                }
                drop(st);
                self.bump_scene();
                self.bump_hud();
                true
            }
            WorkbenchMode::Factory => {
                if st.factory_plan.is_none() || st.factory_report.is_none() {
                    return false;
                }
                if st.factory_step_idx >= st.factory_plan.as_ref().map_or(0, |p| p.steps.len()) {
                    st.reset_factory_to_seed();
                }
                st.factory_playing = !st.factory_playing;
                if !st.factory_playing {
                    st.refresh_factory_drc();
                }
                st.machine_playing = false;
                drop(st);
                self.bump_scene();
                self.bump_hud();
                true
            }
            WorkbenchMode::Design | WorkbenchMode::Place => {
                if st.machine_playing {
                    st.machine_playing = false;
                    st.reclaim_machine_sim();
                    drop(st);
                    self.bump_scene();
                    self.bump_hud();
                    return true;
                }
                if st.trajectory.as_ref().is_some_and(|t| t.frames.len() > 1) {
                    st.traj_playing = !st.traj_playing;
                    st.last_traj_tick = web_time::Instant::now();
                    drop(st);
                    self.bump_scene();
                    self.bump_hud();
                    return true;
                }
                false
            }
        }
    }

    /// Opens the embedded Live Recipe Editor bottom drawer tab.
    pub fn open_recipe_editor(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.workspace_profile.get_untracked().is_simple() {
            self.set_workspace_profile(WorkspaceProfile::Full, state);
        }
        let maybe_active = state.borrow().active_recipe.clone();
        if let Some(rec) = maybe_active
            && let Ok(toml_src) = rec.to_toml_string()
        {
            self.sync_recipe_editor_text(&toml_src);
        }
        if self.drawer_height.get_untracked() < 260.0 {
            self.drawer_height.set(280.0);
        }
        self.set_workbench_mode(WorkbenchMode::Design, state);
        self.drawer_tab.set(5);
        self.drawer_open.set(true);
    }

    /// Opens the Parametric Design Sweep & Bayesian Optimizer bottom drawer tab in `Design` mode.
    pub fn open_design_sweep(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if self.workspace_profile.get_untracked().is_simple() {
            self.set_workspace_profile(WorkspaceProfile::Full, state);
        }
        if self.drawer_height.get_untracked() < 260.0 {
            self.drawer_height.set(280.0);
        }
        self.set_workbench_mode(WorkbenchMode::Design, state);
        self.drawer_tab.set(6);
        self.drawer_open.set(true);
    }

    /// Opens Studio Still & Video Capture directly on the **Camera Rail** tab.
    pub fn open_camera_rail(&self, state: &Rc<RefCell<WorkbenchState>>) {
        self.open_studio_capture_dialog(state);
        self.studio_tab.set(1);
    }

    /// Exports a single part (by `part_id`) as a standalone `.mmp` or `.mol2` file via file dialog.
    pub fn export_part_via_dialog(
        &self,
        part_id: u16,
        as_mol2: bool,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let extracted = {
            let mut st = state.borrow_mut();
            st.selected_part = Some(part_id);
            st.extract_selected_part()
        };
        match extracted {
            Ok((part_asm, slug)) => {
                let n_atoms = part_asm.atoms.len();
                let ui = self.clone();
                if as_mol2 {
                    let fname = format!("{slug}.mol2");
                    crate::platform_io::save_mol2_file(part_asm, &fname, move |res| match res {
                        Ok(Some(dest)) => {
                            let _ = ui
                                .toasts
                                .success(format!("Exported part ({n_atoms} atoms) to {dest}."));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    });
                } else {
                    let fname = format!("{slug}.mmp");
                    crate::platform_io::save_mmp_file(part_asm, &fname, move |res| match res {
                        Ok(Some(dest)) => {
                            let _ = ui
                                .toasts
                                .success(format!("Exported part ({n_atoms} atoms) to {dest}."));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    });
                }
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
    }

    /// Switches the top-level studio workflow mode (`Design`, `Place`, `Simulate`, `Factory`)
    /// **non-destructively**, preserving the user's active assembly across all four modes.
    pub fn set_workbench_mode(&self, mode: WorkbenchMode, state: &Rc<RefCell<WorkbenchState>>) {
        if mode != WorkbenchMode::Design && self.workspace_profile.get_untracked().is_simple() {
            self.workspace_profile.set(WorkspaceProfile::Full);
            self.prefs_profile_select
                .selected_signal()
                .set(Some(WorkspaceProfile::Full.index()));
            let mut st = state.borrow_mut();
            st.preferences.workspace_profile = WorkspaceProfile::Full;
            st.save_preferences_if_enabled();
            drop(st);
            let _ = self
                .toasts
                .info("Switched to Full Engineering Mode so all studio controls stay accessible.");
        }
        let prev = self.workbench_mode.get_untracked();
        self.workbench_mode.set(mode);
        {
            let mut st = state.borrow_mut();
            st.active_mode = mode;
            st.gpu_dirty = true;
        }
        match mode {
            WorkbenchMode::Design => {
                if prev != WorkbenchMode::Design {
                    if self.drawer_tab.get_untracked() >= 6 {
                        self.drawer_tab.set(0);
                    }
                    state.borrow_mut().unmount_factory_scene_restore_design();
                    self.drawer_open.set(false);
                } else if self.drawer_tab.get_untracked() > 6 {
                    self.drawer_tab.set(0);
                }
            }
            WorkbenchMode::Place => {
                self.drawer_tab.set(6);
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.machine_playing = false;
                st.unmount_factory_scene_restore_design();
            }
            WorkbenchMode::Simulate => {
                self.drawer_tab.set(7);
                if self.drawer_height.get_untracked() < 308.0 {
                    self.drawer_height.set(308.0);
                }
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.unmount_factory_scene_restore_design();
                if !st.has_machine_sim() {
                    st.init_machine_sim();
                } else if let Some(ref sim) = st.machine_sim {
                    st.machine_part_transforms = sim.compute_part_transforms_f32();
                    st.machine_transforms_dirty = true;
                }
            }
            WorkbenchMode::Factory => {
                self.drawer_tab.set(8);
                if self.drawer_height.get_untracked() < 308.0 {
                    self.drawer_height.set(308.0);
                }
                self.drawer_open.set(true);
                let mut st = state.borrow_mut();
                st.machine_playing = false;
                st.refresh_factory_preflight();
            }
        }
        self.bump_scene();
    }

    /// Opens the live-grown Factory workpiece back in `Design` mode with the Atomic DRC tab active.
    pub fn open_grown_part_in_design(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state.borrow_mut().open_grown_part_in_design();
        match res {
            Ok(msg) => {
                self.preset_select.selected_signal().set(None);
                self.workbench_mode.set(WorkbenchMode::Design);
                state.borrow_mut().active_mode = WorkbenchMode::Design;
                self.drawer_tab.set(0);
                self.drawer_open.set(true);
                let _ = self.toasts.success(msg);
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Syncs the live `Simulate` joint/drive configuration cleanly back into the active `.eutactic.toml`
    /// recipe (or opens a formatted `[machine]` snippet in the Live Recipe Editor).
    pub fn sync_machine_to_recipe(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let res = state.borrow_mut().sync_machine_to_recipe();
        match res {
            Ok((toml_text, updated_recipe)) => {
                if updated_recipe {
                    self.sync_recipe_editor_text(&toml_text);
                    self.recipe_editor_status.set(RecipeCompileStatus::Success(
                        "Synced [machine] from Simulate".to_string(),
                    ));
                    let _ = self
                        .toasts
                        .success("Synced [machine] joints and drives into the active recipe.");
                } else {
                    self.sync_recipe_editor_text(&toml_text);
                    self.recipe_editor_status.set(RecipeCompileStatus::Success(
                        "Generated [machine] TOML snippet".to_string(),
                    ));
                    let _ = self.toasts.success(
                        "Generated [machine] TOML snippet in the Recipe Editor (copy into any .eutactic.toml).",
                    );
                }
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Replaces the Live Recipe Editor buffer contents and clears stale diagnostics.
    /// No-op when `text` is empty (e.g. direct-assembly edits on procedural presets).
    pub fn sync_recipe_editor_text(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.recipe_editor.set_text(text);
        self.recipe_editor.set_diagnostics(Vec::new());
    }

    /// Applies a loaded declarative recipe text and optional disk path into the active workbench.
    pub fn apply_opened_recipe(
        &self,
        path: Option<std::path::PathBuf>,
        text: &str,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        self.sync_recipe_editor_text(text);
        let res = state.borrow_mut().load_recipe_text(text, path, true);
        match res {
            Ok(rec) => {
                self.preset_select.selected_signal().set(None);
                self.sync_recipe_param_inputs(&rec);
                self.recipe_editor_status
                    .set(RecipeCompileStatus::Success(format!("Opened {}", rec.name)));
                #[cfg(not(target_arch = "wasm32"))]
                let msg = format!("Opened recipe '{}' (live reload enabled).", rec.name);
                #[cfg(target_arch = "wasm32")]
                let msg = format!("Opened recipe '{}'.", rec.name);
                let _ = self.toasts.success(msg);
            }
            Err(err) => {
                self.recipe_editor_status
                    .set(RecipeCompileStatus::Error(err.clone()));
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Opens a declarative recipe file via the native or browser file picker.
    pub fn open_recipe_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_recipe_file(move |result| match result {
            Ok((path, text)) => {
                #[cfg(not(target_arch = "wasm32"))]
                let path_opt = Some(path);
                #[cfg(target_arch = "wasm32")]
                let path_opt = {
                    let _ = path;
                    None
                };
                ui.apply_opened_recipe(path_opt, &text, &state);
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies an imported external atomic structure text into the active workbench.
    pub fn apply_imported_structure(
        &self,
        name: &str,
        text: &str,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let res = state.borrow_mut().import_structure_text(name, text);
        match res {
            Ok(sum) => {
                self.preset_select.selected_signal().set(None);
                if self.workbench_mode.get_untracked() != WorkbenchMode::Design {
                    self.workbench_mode.set(WorkbenchMode::Design);
                    state.borrow_mut().active_mode = WorkbenchMode::Design;
                    if self.drawer_tab.get_untracked() >= 6 {
                        self.drawer_tab.set(0);
                        self.drawer_open.set(false);
                    }
                }
                let _ = self.toasts.success(format!(
                    "Imported {} ({} atoms · {} bonds · {} part(s)).",
                    sum.format.display_name(),
                    format_count(sum.atom_count),
                    format_count(sum.bond_count),
                    sum.part_count,
                ));
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
        self.bump_scene();
    }

    /// Imports an external atomic structure file via the native or browser file picker.
    pub fn import_structure_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_structure_file(move |result| match result {
            Ok((name, text)) => ui.apply_imported_structure(&name, &text, &state),
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies a loaded trajectory byte buffer and opens the Trajectory drawer tab.
    pub fn apply_loaded_trajectory(
        &self,
        name: &str,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        match eutactic_phys::parse_trajectory_bytes_auto(name, bytes) {
            Ok(traj) => {
                let n_frames = traj.frames.len();
                let atom_mismatch = traj
                    .frames
                    .first()
                    .is_some_and(|f| f.positions.len() != state.borrow().assembly.atoms.len());
                if atom_mismatch {
                    let _ = self.toasts.error(format!(
                        "Trajectory '{name}' atom count does not match the active assembly."
                    ));
                } else {
                    {
                        let mut st = state.borrow_mut();
                        st.trajectory = Some(traj);
                        st.traj_playing = false;
                        st.ref_dynamic_bonds.clear();
                        st.apply_trajectory_frame(0);
                    }
                    self.traj_frame_sig.set(0.0);
                    self.drawer_tab.set(2);
                    self.drawer_open.set(true);
                    let _ = self
                        .toasts
                        .success(format!("Loaded trajectory '{name}' ({n_frames} frames)."));
                    self.bump_scene();
                }
            }
            Err(err) => {
                let _ = self.toasts.error(err.to_string());
            }
        }
    }

    /// Loads an external molecular trajectory (`.xyz`, `.dump`, `.dcd`, `.gro`) and opens the Trajectory tab.
    pub fn load_trajectory_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_trajectory_file(move |result| match result {
            Ok((name, bytes)) => ui.apply_loaded_trajectory(&name, &bytes, &state),
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Loads custom Δ-NN weight bytes (`.edelta` or JSON) and switches the active force model.
    pub fn apply_custom_delta_bytes(
        &self,
        name: String,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let res = state.borrow_mut().load_custom_delta_bytes(name, bytes);
        match res {
            Ok(summary) => {
                self.force_model_select
                    .selected_signal()
                    .set(Some(ForceModelKind::CustomDelta.index()));
                let _ = self
                    .toasts
                    .success(format!("Loaded Δ-NN weights: {summary}"));
                self.bump_scene();
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
    }

    /// Routes a native filesystem path dropped onto the desktop window into the matching workbench
    /// loader, preserving disk paths for `.eutactic` project saves and `.eutactic.toml` live reload.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn handle_dropped_path(&self, path: &std::path::Path, state: &Rc<RefCell<WorkbenchState>>) {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| path.display().to_string());
        let lower = name.trim().to_ascii_lowercase();
        if path.is_dir() {
            if lower.ends_with(".eutactic") {
                match ProjectBundle::read_path(path) {
                    Ok(bundle) => {
                        self.apply_opened_project(Some(path.to_path_buf()), bundle, state)
                    }
                    Err(err) => {
                        let _ = self.toasts.error(err.to_string());
                    }
                }
            } else {
                let _ = self
                    .toasts
                    .error(format!("Drop a supported file, not a folder ('{name}')."));
            }
            return;
        }
        match std::fs::read(path) {
            Ok(bytes) => {
                self.handle_dropped_file_with_path(&name, &bytes, Some(path.to_path_buf()), state);
            }
            Err(err) => {
                let _ = self.toasts.error(format!("Could not read '{name}': {err}"));
            }
        }
    }

    /// Routes a file dropped onto the viewport by extension into the matching workbench loader.
    #[cfg(any(target_arch = "wasm32", test))]
    pub fn handle_dropped_file(
        &self,
        name: &str,
        bytes: &[u8],
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        self.handle_dropped_file_with_path(name, bytes, None, state);
    }

    fn handle_dropped_file_with_path(
        &self,
        name: &str,
        bytes: &[u8],
        source_path: Option<std::path::PathBuf>,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let lower = name.trim().to_ascii_lowercase();
        if lower.ends_with(".edelta") {
            self.apply_custom_delta_bytes(name.to_string(), bytes, state);
            return;
        }
        if lower.ends_with(".dcd") || lower.ends_with(".lammpstrj") || lower.ends_with(".dump") {
            self.apply_loaded_trajectory(name, bytes, state);
            return;
        }
        let is_structure_ext = lower.ends_with(".xyz")
            || lower.ends_with(".extxyz")
            || lower.ends_with(".pdb")
            || lower.ends_with(".ent")
            || lower.ends_with(".mmp")
            || lower.ends_with(".data")
            || lower.ends_with(".lmpdata")
            || lower.ends_with(".cif")
            || lower.ends_with(".mcif")
            || lower.ends_with(".mmcif")
            || lower.ends_with(".gro")
            || lower.ends_with(".mol")
            || lower.ends_with(".sdf")
            || lower.ends_with(".mol2");
        let text_cow = match std::str::from_utf8(bytes) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) if is_structure_ext && !bytes.contains(&0) => String::from_utf8_lossy(bytes),
            Err(_) => {
                let _ = self.toasts.error(format!(
                    "Could not read '{name}' as UTF-8 text or supported binary trajectory/weight format."
                ));
                return;
            }
        };
        let text = text_cow.strip_prefix('\u{feff}').unwrap_or(&text_cow);
        if lower.ends_with(".eutactic") {
            match ProjectBundle::from_json_str(text) {
                Ok(bundle) => self.apply_opened_project(source_path, bundle, state),
                Err(err) => {
                    let _ = self.toasts.error(err.to_string());
                }
            }
            return;
        }
        if lower.ends_with(".toml") {
            self.apply_opened_recipe(source_path, text, state);
            return;
        }
        if lower.ends_with(".json") {
            if !lower.ends_with(".eutactic.json")
                && let Ok(bundle) = ProjectBundle::from_json_str(text)
            {
                self.apply_opened_project(source_path, bundle, state);
                return;
            }
            if AssemblyRecipe::parse_str(text, Some(RecipeFormat::Json)).is_ok() {
                self.apply_opened_recipe(source_path, text, state);
                return;
            }
            if TwoScaleDeltaPotential::from_json_str(text).is_ok() {
                self.apply_custom_delta_bytes(name.to_string(), bytes, state);
                return;
            }
            let _ = self.toasts.error(format!(
                "Could not recognize '{name}' as a Eutactic project, recipe, or Δ-NN weight pack."
            ));
            return;
        }
        if is_structure_ext {
            self.apply_imported_structure(name, text, state);
            return;
        }
        let _ = self.toasts.error(format!(
            "Unsupported file '{name}'. Drop a structure (.mmp, .pdb, .xyz, .mol2, .data), recipe (.eutactic.toml), project (.eutactic), trajectory (.dcd, .lammpstrj), or Δ-NN weights (.edelta)."
        ));
    }

    /// Toggles pinned mate axis gizmo visibility and emits a subtle toast.
    pub fn toggle_mate_gizmo_with_toast(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let mode = state.borrow_mut().toggle_mate_gizmo();
        let msg = match mode {
            MateGizmoMode::Always => "Mate axis gizmo pinned on.",
            MateGizmoMode::WhileScrubbing => "Mate axis gizmo set to show while scrubbing.",
            MateGizmoMode::Off => "Mate axis gizmo hidden.",
        };
        let _ = self.toasts.info(msg);
        self.bump_scene();
    }

    /// Cancels the Export modal and reverts draft controls to the captured snapshot.
    pub fn cancel_export_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        if let Some(snap) = state.borrow_mut().export_snapshot.take() {
            self.export_pot_select
                .selected_signal()
                .set(Some(snap.potential_idx));
            self.export_temp_input.set(snap.temperature_k);
            self.export_steps_input.set(snap.steps);
            self.export_part_groups_toggle.set(snap.include_part_groups);
            self.export_actuation_input.set(snap.actuation_steps);
            self.export_actuation_period_input
                .set(snap.actuation_period_ps);
            self.export_dump_dcd_toggle.set(snap.dump_dcd);
        }
        self.export_open.set(false);
    }

    /// Switches to a new preset, preserving `Simulate` mode when already simulating and syncing
    /// the workbench mode for dedicated workflow presets otherwise.
    pub fn select_preset(&self, kind: PresetKind, state: &Rc<RefCell<WorkbenchState>>) {
        let cur_mode = self.workbench_mode.get_untracked();
        let is_simple = self.workspace_profile.get_untracked().is_simple();
        self.select_preset_without_mode_override(kind, state);
        if is_simple {
            // Stay cleanly in Simple Design mode; never pop open engineering drawers that lack a mode switcher.
            self.workbench_mode.set(WorkbenchMode::Design);
            state.borrow_mut().active_mode = WorkbenchMode::Design;
            self.bump_scene();
            return;
        }
        if cur_mode == WorkbenchMode::Simulate {
            self.set_workbench_mode(WorkbenchMode::Simulate, state);
            return;
        }
        match kind {
            PresetKind::Diamond100Seed => {
                self.set_workbench_mode(WorkbenchMode::Place, state);
            }
            PresetKind::PlanetaryReducer
            | PresetKind::OrthogonalGears
            | PresetKind::StewartWorkstation => {
                self.set_workbench_mode(WorkbenchMode::Simulate, state);
            }
            _ => {
                if cur_mode != WorkbenchMode::Design {
                    self.set_workbench_mode(WorkbenchMode::Design, state);
                }
            }
        }
        self.bump_scene();
    }

    /// Switches to a new preset and kicks off a cancel-safe background build without changing `workbench_mode`.
    pub fn select_preset_without_mode_override(
        &self,
        kind: PresetKind,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let new_params = PresetParams::default_for(kind);
        self.sync_inspector_from_params(new_params);
        {
            let mut st = state.borrow_mut();
            st.active_recipe = None;
            st.active_recipe_path = None;
            st.recipe_error = None;
            st.last_recipe_fingerprint = None;
            st.last_import_summary = None;
            st.last_import_filename = None;
            st.is_standalone_assembly = false;
            st.factory_playing = false;
            st.factory_scene_mounted = false;
            st.params = new_params;
            st.request_rebuild(true);
        }
        self.bump_scene();
    }

    /// Synchronizes persistent `NumberInputState` slots for every `[params.*]` entry in `recipe`.
    pub fn sync_recipe_param_inputs(&self, recipe: &AssemblyRecipe) {
        let unit = self.length_unit.get_untracked();
        let to_sync: Vec<(NumberInputState, f32)> = {
            let mut map = self.recipe_param_inputs.borrow_mut();
            map.retain(|k, _| recipe.params.contains_key(k));
            let mut pending = Vec::new();
            for (k, p) in &recipe.params {
                let target = if p.unit.as_deref() == Some("Å") {
                    unit.from_angstrom_f32(p.value)
                } else {
                    p.value as f32
                };
                if let Some(existing) = map.get(k) {
                    if (existing.get_untracked() - target).abs() > 1e-5 {
                        pending.push((existing.clone(), target));
                    }
                } else {
                    map.insert(k.clone(), NumberInputState::new(target));
                }
            }
            pending
        };
        for (input, target) in to_sync {
            input.sync(target);
        }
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

    /// Applies the selected interatomic force model index and re-evaluates active energetics.
    pub fn select_force_model(&self, idx: usize, state: &Rc<RefCell<WorkbenchState>>) {
        let next = ForceModelKind::from_index(idx);
        let mut st = state.borrow_mut();
        st.force_model = next;
        st.recompute_active_forces();
        if st.machine_sim.is_some() {
            st.init_machine_sim();
        }
        let notice = st.force_model_notice.clone();
        let effective = st.effective_force_model_label();
        drop(st);
        if let Some(msg) = notice {
            let _ = self.toasts.info(msg);
        } else {
            let _ = self
                .toasts
                .success(format!("Active force model: {effective}"));
        }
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

    /// Saves the complete active session in place when a `.eutactic` project path is already active,
    /// or prompts via [`Self::save_project_as_via_dialog`] for a new project file.
    pub fn save_project_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let existing = state.borrow().active_project_path.clone();
            if let Some(path) = existing {
                let mode = self.workbench_mode.get_untracked();
                let bundle = state.borrow().export_project_bundle(mode);
                let res = if path.is_dir() {
                    bundle.write_dir(&path).map_err(|e| e.to_string())
                } else {
                    bundle
                        .to_json_string()
                        .map_err(|e| e.to_string())
                        .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()))
                };
                match res {
                    Ok(()) => {
                        let label = path
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .unwrap_or_else(|| path.display().to_string());
                        let _ = self.toasts.success(format!("Saved project '{label}'."));
                    }
                    Err(err) => {
                        let _ = self.toasts.error(err);
                    }
                }
                return;
            }
        }
        self.save_project_as_via_dialog(state);
    }

    /// Prompts for a destination path and saves the complete active session as a `.eutactic` project bundle.
    pub fn save_project_as_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let mode = self.workbench_mode.get_untracked();
        let (default_name, bundle) = {
            let st = state.borrow();
            let slug = st.active_export_slug();
            (format!("{slug}.eutactic"), st.export_project_bundle(mode))
        };
        let state = Rc::clone(state);
        let ui = self.clone();
        crate::platform_io::save_project_file(&default_name, bundle, move |res| match res {
            Ok(Some(path)) => {
                state.borrow_mut().active_project_path = Some(path.clone());
                let _ = ui
                    .toasts
                    .success(format!("Saved project bundle to {}", path.display()));
            }
            Ok(None) => {}
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Applies a loaded `.eutactic` project bundle into the active workbench.
    pub fn apply_opened_project(
        &self,
        path: Option<std::path::PathBuf>,
        bundle: ProjectBundle,
        state: &Rc<RefCell<WorkbenchState>>,
    ) {
        let name = bundle.name.clone();
        let res = state.borrow_mut().load_project_bundle(bundle);
        match res {
            Ok(restored_mode) => {
                state.borrow_mut().active_project_path = path;
                let (style_idx, lens_idx, recipe_opt, preset_idx, restored_params) = {
                    let st = state.borrow();
                    let p_idx = if st.active_recipe.is_none() && !st.is_imported_or_standalone() {
                        PresetKind::ALL.iter().position(|&k| k == st.params.kind())
                    } else {
                        None
                    };
                    (
                        st.view.render_style as usize,
                        st.view.lens as usize,
                        st.active_recipe.clone(),
                        p_idx,
                        st.params,
                    )
                };
                self.style_select.selected_signal().set(Some(style_idx));
                self.lens_select.selected_signal().set(Some(lens_idx));
                self.preset_select.selected_signal().set(preset_idx);
                self.sync_inspector_from_params(restored_params);
                if let Some(ref rec) = recipe_opt {
                    self.sync_recipe_param_inputs(rec);
                    if let Ok(toml) = rec.to_toml_string() {
                        self.sync_recipe_editor_text(&toml);
                    }
                }
                self.set_workbench_mode(restored_mode, state);
                let _ = self.toasts.success(format!("Opened project '{name}'."));
                self.bump_scene();
            }
            Err(err) => {
                let _ = self.toasts.error(err);
            }
        }
    }

    /// Opens a `.eutactic` project bundle and restores recipe, direct overrides, calipers, motif
    /// cache, camera pose, cutaways, diagnostic lens, physics overlays, and active workflow mode.
    pub fn open_project_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        let ui = self.clone();
        let state = Rc::clone(state);
        crate::platform_io::open_project_file(move |result| match result {
            Ok((path, bundle)) => {
                #[cfg(not(target_arch = "wasm32"))]
                let path_opt = Some(path);
                #[cfg(target_arch = "wasm32")]
                let path_opt = {
                    let _ = path;
                    None
                };
                ui.apply_opened_project(path_opt, bundle, &state);
            }
            Err(err) => {
                let _ = ui.toasts.error(err);
            }
        });
    }

    /// Exports a self-contained Engineering Review Package (`REPORT.md`, `report.json`, PDB, MMP,
    /// LAMMPS deck, recipe TOML, and GPU Perspective + Top-Down PNG renders).
    pub fn export_engineering_package_via_dialog(&self, state: &Rc<RefCell<WorkbenchState>>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let folder_name = format!("{}_review_package", state.borrow().active_export_slug());
            let state = Rc::clone(state);
            let ui = self.clone();
            crate::platform_io::pick_engineering_package_dir(folder_name, move |out_dir| {
                let Some(out_dir) = out_dir else {
                    return;
                };

                let (assembly, recipe_opt, machine_spec, png_buffers) = {
                    let mut st = state.borrow_mut();
                    let asm = st.assembly.clone();
                    let rec = st.active_recipe.clone();
                    let (spec, _) = st.resolved_machine_spec();
                    let settings = st.view;
                    let mut snaps: Vec<(&'static str, Vec<u8>)> = Vec::new();
                    if let Some(ref mut renderer) = st.renderer {
                        if let Ok(persp) = renderer.capture_view_png(settings, None) {
                            snaps.push(("perspective.png", persp));
                        }
                        let mut top_cam = renderer.camera;
                        top_cam.yaw = 0.0;
                        top_cam.pitch = 1.48;
                        if let Ok(top) = renderer.capture_view_png(settings, Some(top_cam)) {
                            snaps.push(("top_down.png", top));
                        }
                    }
                    (asm, rec, spec, snaps)
                };

                {
                    let mut st = state.borrow_mut();
                    st.export_snapshot = None;
                    st.worker.submit_engineering_package(
                        assembly,
                        recipe_opt,
                        machine_spec,
                        png_buffers,
                        out_dir,
                    );
                }
                ui.export_open.set(false);
                let _ = ui
                    .toasts
                    .info("Exporting Engineering Review Package in background…");
                ui.bump_scene();
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            let (slug, assembly, machine_spec) = {
                let st = state.borrow();
                let asm = st.assembly.clone();
                let (spec, _) = st.resolved_machine_spec();
                (st.active_export_slug(), asm, spec)
            };
            let report = eutactic_cad::generate_engineering_report(
                &assembly,
                Some(&machine_spec),
                &EngineeringReportConfig::default(),
            );
            let md = report.to_markdown();
            let json = match serde_json::to_string_pretty(&report) {
                Ok(j) => j,
                Err(e) => {
                    let _ = self.toasts.error(e.to_string());
                    return;
                }
            };
            match crate::platform_io::download_engineering_report_web(&slug, &md, &json) {
                Ok(names) => {
                    state.borrow_mut().export_snapshot = None;
                    self.export_open.set(false);
                    let _ = self
                        .toasts
                        .success(format!("Downloaded Engineering Report ({names})."));
                }
                Err(err) => {
                    let _ = self.toasts.error(err);
                }
            }
        }
    }
}

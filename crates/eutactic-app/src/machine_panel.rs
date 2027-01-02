//! M11 Interactive **Machine Sim** bottom drawer tab (`MultibodySimulation` + zero-copy GPU `Mat4` HUD).
//!
//! Drives coupled BAOAB multibody nanomechanical machines (`PlanetaryReducer`, `StewartWorkstation`,
//! declarative `[machine]` recipes, and any assembly with kinematic mates) live at display refresh
//! while reporting First-Law energy conservation, per-joint speeds/angles/gear ratios, and
//! 300 K thermal compliance jitter.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{PlanetaryReducerParams, PresetKind, PresetParams, StewartWorkstationParams};
use eutactic_core::KinematicMate;
use eutactic_phys::{GearMeshContactStatus, JointDriveKind};
use lumina::{AlignItems, Overflow, Role, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon, interactive_surface,
    scroll_view, select_with_state, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi, format_count};
use crate::worker::MAX_GPU_MD_ATOMS;

const TEMP_OPTIONS: &[&str] = &["300 K (BAOAB)", "0 K (NVE)"];
const DRIVE_OPTIONS: &[&str] = &[
    "Drive: Coast (0×)",
    "Drive: 0.5×",
    "Drive: 1.0× Nominal",
    "Drive: 2.0× High",
];

struct SelectedJointSetup {
    spec_joint_idx: usize,
    name: String,
    is_rotational: bool,
    is_driven: bool,
    drive_kind: Option<JointDriveKind>,
    harmonic_freq_ghz: Option<f64>,
    drive_target: Option<(f64, &'static str)>,
    pmf_mev: Option<f64>,
    hard_stop: Option<(f64, f64)>,
    has_mate: bool,
}

/// Builds the **Machine Sim** bottom drawer tab body (`drawer_tab == 7`).
pub fn build_machine_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    // Keep the top control bar subscribed strictly to `scene_rev` (never `hud_rev`) so 5 Hz
    // live telemetry refreshes never tear down button hover state or reset tooltip delay timers.
    let _scene_rev = ui.scene_rev.get();

    let (
        is_playing,
        atom_count,
        has_dofs,
        has_movable_mates,
        has_coupled_followers,
        physics_mode,
        is_free_6dof,
        is_modal,
        is_busy,
        is_planetary_full,
        is_workstation_full,
    ) = {
        let mut st = state.borrow_mut();
        if !st.has_machine_sim() {
            st.init_machine_sim();
        }
        let has_dofs = st
            .machine_telemetry
            .as_ref()
            .is_some_and(|t| !t.joints.is_empty());
        let has_movable_mates = st
            .assembly
            .mates
            .iter()
            .any(|m| !matches!(m, KinematicMate::Fixed { .. }));
        let has_coupled_followers = !st.assembly.mate_couplings.is_empty();
        let physics_mode = st
            .machine_telemetry
            .as_ref()
            .map_or(eutactic_phys::MachinePhysicsMode::AtomicContact, |t| {
                t.physics_mode
            });
        let is_free_6dof = st
            .machine_telemetry
            .as_ref()
            .is_some_and(|t| t.has_free_6dof);
        let is_modal = st
            .machine_telemetry
            .as_ref()
            .is_some_and(|t| t.has_modal_elasticity);
        let p_full = matches!(
            st.params,
            PresetParams::PlanetaryReducer(p) if p.full_scale_100k
        );
        let w_full = matches!(
            st.params,
            PresetParams::StewartWorkstation(p) if p.full_scale_20nm
        );
        (
            st.machine_playing,
            st.assembly.atoms.len(),
            has_dofs,
            has_movable_mates,
            has_coupled_followers,
            physics_mode,
            is_free_6dof,
            is_modal,
            st.worker.is_busy(),
            p_full,
            w_full,
        )
    };

    let controls = with_control_size(ControlSize::Small, || {
        let play_btn = button(if is_playing { "Pause" } else { "Run Machine" })
            .variant(if is_playing {
                ButtonVariant::Secondary
            } else {
                ButtonVariant::Primary
            })
            .icon(if is_playing {
                icons::PAUSE
            } else {
                icons::PLAY
            })
            .disabled(!has_dofs)
            .on_click(clone!([state, ui], move || {
                let mut st = state.borrow_mut();
                if !st.has_machine_sim() {
                    st.init_machine_sim();
                }
                st.machine_playing = !st.machine_playing;
                if !st.machine_playing {
                    st.reclaim_machine_sim();
                }
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .key("machine-play-btn")
            .no_shrink();

        let step_btn = button("Step +200")
            .variant(ButtonVariant::Ghost)
            .icon(icons::PLAY)
            .disabled(!has_dofs || is_playing)
            .on_click(clone!([state, ui], move || {
                state.borrow_mut().step_machine_sim(200);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let reset_btn = button("Reset")
            .variant(ButtonVariant::Ghost)
            .icon(icons::RESET)
            .disabled(!has_dofs)
            .on_click(clone!([state, ui], move || {
                state.borrow_mut().reset_machine_sim();
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let check_env_btn = Tooltip::new(
            "Sweep all machine degrees of freedom and check the dynamic motion envelope for atomic clashes",
        )
        .trigger(
            button("Envelope")
                .variant(ButtonVariant::Secondary)
                .icon(icons::SHIELD_CHECK)
                .disabled(!has_dofs || is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().request_swept_drc_machine();
                    ui.bump_scene();
                }))
                .build()
                .key("machine-check-envelope-btn")
                .no_shrink(),
        )
        .build();

        let temp_sel = select_with_state(TEMP_OPTIONS, &ui.machine_temp_select)
            .label("Simulation temperature")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let temp_k = if idx == 1 { 0.0 } else { 300.0 };
                state.borrow_mut().set_machine_temperature(temp_k);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let physics_btn = Tooltip::new(match physics_mode {
            eutactic_phys::MachinePhysicsMode::AtomicContact => {
                "Real-time pairwise inter-part van der Waals & Pauli contact forces (zero phantom coupling springs). Click to switch to Idealized Kinematic mode."
            }
            eutactic_phys::MachinePhysicsMode::IdealizedKinematic => {
                "Analytical kinematic couplings (idealized GearMesh / HardStop / PMF). Click to switch back to real-time Atomic Contact."
            }
        })
        .trigger(
            button(physics_mode.label())
                .variant(match physics_mode {
                    eutactic_phys::MachinePhysicsMode::AtomicContact => ButtonVariant::Secondary,
                    eutactic_phys::MachinePhysicsMode::IdealizedKinematic => ButtonVariant::Ghost,
                })
                .disabled(!has_dofs)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().toggle_machine_physics_mode();
                    ui.bump_scene();
                }))
                .build()
                .key("machine-physics-mode-btn")
                .no_shrink(),
        )
        .build();

        let free_6dof_btn = Tooltip::new(if is_free_6dof {
            "Unconstrained 6-DOF quaternion BAOAB active: parts are restrained purely by real atomic bearings & end-caps (showing radial runout, axial play & shaft tilt). Click to return to 1-DOF rails."
        } else {
            "Promote all rotary/linear parts to unconstrained 6-DOF rigid bodies held solely by real atomic bearings & thrust caps (exposing wobble, tilt, walk-off & jamming)."
        })
        .trigger(
            button("Free 6-DOF")
                .variant(if is_free_6dof {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Ghost
                })
                .disabled(!has_dofs)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().toggle_machine_free_6dof();
                    ui.bump_scene();
                }))
                .build()
                .key("machine-free-6dof-btn")
                .no_shrink(),
        )
        .build();

        let modal_btn = Tooltip::new(if is_modal {
            "Covalent modal elasticity active: slender gear teeth, spokes, and flexures bend elastically under real atomic contact loads (cached by geometry & force model). Click to switch back to rigid sub-parts."
        } else {
            "Enable Craig–Bampton FIRE-relaxed covalent modal elasticity on movable parts so teeth and cantilevered arms deform realistically under load."
        })
        .trigger(
            button("Modal")
                .variant(if is_modal {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Ghost
                })
                .disabled(!has_dofs || is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().toggle_machine_modal_elastic();
                    ui.bump_scene();
                }))
                .build()
                .key("machine-modal-elastic-btn")
                .no_shrink(),
        )
        .build();

        let drive_sel = select_with_state(DRIVE_OPTIONS, &ui.machine_drive_select)
            .label("Drive rate")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let scale = match idx {
                    0 => 0.0,
                    1 => 0.5,
                    3 => 2.0,
                    _ => 1.0,
                };
                state.borrow_mut().set_machine_drive_scale(scale);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let sync_recipe_btn = Tooltip::new(
            "Write the current simulation drive, temperature, and physics mode back to the recipe",
        )
        .trigger(
            button("Sync to Recipe")
                .variant(ButtonVariant::Ghost)
                .icon(icons::FILE_CODE)
                .disabled(!has_dofs || is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.sync_machine_to_recipe(&state);
                }))
                .build()
                .key("machine-sync-recipe-btn")
                .no_shrink(),
        )
        .build();

        let load_planetary = Tooltip::new("Load the interactive epicyclic planetary gear reducer")
            .trigger(
                button(if is_planetary_full {
                    "Planetary (111k)"
                } else {
                    "Planetary"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::MACHINE)
                .on_click(clone!([state, ui], move || {
                    if let Some(idx) = PresetKind::ALL
                        .iter()
                        .position(|&k| k == PresetKind::PlanetaryReducer)
                    {
                        ui.preset_select.selected_signal().set(Some(idx));
                    }
                    ui.select_preset_without_mode_override(PresetKind::PlanetaryReducer, &state);
                }))
                .build()
                .key("machine-load-planetary-btn")
                .no_shrink(),
            )
            .build();

        let toggle_100k = Tooltip::new("Load the full-scale 111k-atom planetary gear reducer")
            .trigger(
                button("111k")
                    .variant(if is_planetary_full {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        st.active_recipe = None;
                        st.active_recipe_path = None;
                        st.params =
                            PresetParams::PlanetaryReducer(PlanetaryReducerParams::full_scale());
                        st.request_rebuild(true);
                        let params = st.params;
                        drop(st);
                        ui.sync_inspector_from_params(params);
                        if let Some(idx) = PresetKind::ALL
                            .iter()
                            .position(|&k| k == PresetKind::PlanetaryReducer)
                        {
                            ui.preset_select.selected_signal().set(Some(idx));
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .key("machine-load-111k-btn")
                    .no_shrink(),
            )
            .build();

        let load_ortho = Tooltip::new(
            "Load the 90-degree orthogonal diamondoid gear pair for tooth-contact simulation and full-atom MD",
        )
        .trigger(
            button("90° Gears")
                .variant(ButtonVariant::Ghost)
                .on_click(clone!([state, ui], move || {
                    if let Some(idx) = PresetKind::ALL
                        .iter()
                        .position(|&k| k == PresetKind::OrthogonalGears)
                    {
                        ui.preset_select.selected_signal().set(Some(idx));
                    }
                    ui.select_preset_without_mode_override(PresetKind::OrthogonalGears, &state);
                }))
                .build()
                .key("machine-load-ortho-btn")
                .no_shrink(),
        )
        .build();

        let atom_md_over_budget = atom_count > MAX_GPU_MD_ATOMS;
        let atom_md_disabled = is_busy || atom_md_over_budget || !has_movable_mates;
        let atom_md_tooltip = if is_busy {
            "Wait for the active background physics job to finish\nbefore running Full-Atom MD."
                .to_string()
        } else if atom_md_over_budget {
            format!(
                "Full-Atom MD supports up to {} atoms (current: {})\nSwitch to a smaller preset or export to LAMMPS for batch MD.",
                format_count(MAX_GPU_MD_ATOMS),
                format_count(atom_count),
            )
        } else if !has_movable_mates {
            "Add a rotary or linear joint to run Driven Full-Atom MD\nUse toolbar MD (M) for an undriven 300 K thermal soak."
                .to_string()
        } else if has_coupled_followers {
            "Driven Full-Atom MD (3.2 ps GPU verification)\nDrives primary shafts while followers spin from atomic contact, then opens Trajectory."
                .to_string()
        } else {
            "Driven Full-Atom MD (3.2 ps GPU 300 K Langevin)\nDrives the inner hub while surfaces and bonds flex freely, then opens Trajectory."
                .to_string()
        };

        let driven_md_btn = Tooltip::new(atom_md_tooltip)
            .trigger(
                button("Atom MD")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::THERMOMETER)
                    .disabled(atom_md_disabled)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_driven_md();
                        ui.bump_scene();
                    }))
                    .build()
                    .key("machine-driven-md-btn")
                    .no_shrink(),
            )
            .build();

        let load_workstation =
            Tooltip::new("Load the 6-DOF Stewart hexapod mechanosynthetic workstation")
                .trigger(
                    button(if is_workstation_full {
                        "20 nm Stewart"
                    } else {
                        "Stewart"
                    })
                    .variant(ButtonVariant::Ghost)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        st.active_recipe = None;
                        st.active_recipe_path = None;
                        st.params =
                            PresetParams::StewartWorkstation(StewartWorkstationParams::default());
                        st.request_rebuild(true);
                        let params = st.params;
                        drop(st);
                        ui.sync_inspector_from_params(params);
                        if let Some(idx) = PresetKind::ALL
                            .iter()
                            .position(|&k| k == PresetKind::StewartWorkstation)
                        {
                            ui.preset_select.selected_signal().set(Some(idx));
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .key("machine-load-workstation-btn")
                    .no_shrink(),
                )
                .build();

        let row_primary = hstack([
            play_btn,
            step_btn,
            reset_btn,
            check_env_btn,
            physics_btn,
            free_6dof_btn,
            modal_btn,
            driven_md_btn,
            sync_recipe_btn,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let row_secondary = hstack([
            temp_sel,
            drive_sel,
            spacer().build(),
            label("Examples:").caption().tertiary().build().no_shrink(),
            load_ortho,
            load_planetary,
            toggle_100k,
            load_workstation,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        vstack([row_primary, row_secondary])
            .gap(Space::Xs)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .key("machine-controls-bar")
            .fill_width()
            .no_shrink()
    });

    let body = component(
        "machine-telemetry-body",
        clone!([state, ui], move || build_machine_telemetry_body(
            &state, &ui
        )),
    )
    .with_style(|s| {
        s.column()
            .flex_grow(1.0)
            .min_width(0.0)
            .min_height(0.0)
            .width_percent(100.0)
            .overflow(Overflow::Hidden)
    });

    vstack([controls, body])
        .gap(Space::None)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
}

fn build_machine_telemetry_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    // Subscribe to low-rate HUD tick (5 Hz during active playback) strictly inside the
    // telemetry cards so live numbers refresh without rebuilding `machine-controls-bar`.
    let _hud_rev = ui.hud_rev.get();
    let _scene_rev = ui.scene_rev.get();

    let (
        is_playing,
        atom_count,
        part_count,
        machine_name,
        telemetry,
        swept_drc,
        is_busy,
        unit,
        fps,
        selected_joint_idx,
        joint_driven_flags,
        selected_joint_setup,
        mesh_audits,
        step_ms_ema,
        steps_per_sec,
        drc_error_count,
    ) = {
        let mut st = state.borrow_mut();
        if !st.has_machine_sim() {
            st.init_machine_sim();
        }
        let name = st
            .machine_spec_and_drive_scale()
            .map_or_else(|| st.assembly.name.clone(), |(spec, _)| spec.name.clone());
        let tel_joints_len = st.machine_telemetry.as_ref().map_or(0, |t| t.joints.len());
        if tel_joints_len > 0 && st.machine_selected_joint_idx >= tel_joints_len {
            st.machine_selected_joint_idx = 0;
        }
        let sel_row_idx = st.machine_selected_joint_idx;
        let mut driven_flags = Vec::new();
        let mut sel_setup: Option<SelectedJointSetup> = None;
        if let Some(tel) = st.machine_telemetry.as_ref() {
            if let Some(sim) = st.machine_sim.as_ref() {
                for jt in &tel.joints {
                    driven_flags.push(sim.is_joint_driven(jt.joint_index));
                }
                if let Some(jt) = tel.joints.get(sel_row_idx) {
                    let spec_j_idx = jt.joint_index;
                    let part_id = sim.spec.joints.get(spec_j_idx).and_then(|j| j.part_id());
                    let has_mate = part_id.is_some_and(|pid| {
                        st.assembly
                            .mates
                            .iter()
                            .any(|m| m.part_id() == pid && m.scalar_range().is_some())
                    });
                    sel_setup = Some(SelectedJointSetup {
                        spec_joint_idx: spec_j_idx,
                        name: jt.name.clone(),
                        is_rotational: jt.is_rotational,
                        is_driven: sim.is_joint_driven(spec_j_idx),
                        drive_kind: sim.joint_drive_kind(spec_j_idx),
                        harmonic_freq_ghz: sim.joint_harmonic_freq_ghz(spec_j_idx),
                        drive_target: sim.joint_drive_target_si(spec_j_idx),
                        pmf_mev: sim.joint_pmf_amplitude_mev(spec_j_idx),
                        hard_stop: sim.joint_hard_stop_bounds(spec_j_idx),
                        has_mate,
                    });
                }
            } else if let Some(snap) = st.machine_ui_snapshot.as_ref() {
                for jt in &tel.joints {
                    driven_flags.push(snap.joint(jt.joint_index).is_some_and(|m| m.is_driven));
                }
                if let Some(jt) = tel.joints.get(sel_row_idx)
                    && let Some(meta) = snap.joint(jt.joint_index)
                {
                    let has_mate = meta.part_id.is_some_and(|pid| {
                        st.assembly
                            .mates
                            .iter()
                            .any(|m| m.part_id() == pid && m.scalar_range().is_some())
                    });
                    sel_setup = Some(SelectedJointSetup {
                        spec_joint_idx: meta.spec_joint_idx,
                        name: jt.name.clone(),
                        is_rotational: jt.is_rotational,
                        is_driven: meta.is_driven,
                        drive_kind: meta.drive_kind,
                        harmonic_freq_ghz: meta.harmonic_freq_ghz,
                        drive_target: meta.drive_target,
                        pmf_mev: meta.pmf_mev,
                        hard_stop: meta.hard_stop,
                        has_mate,
                    });
                }
            }
        }
        (
            st.machine_playing,
            st.assembly.atoms.len(),
            st.assembly.parts.len(),
            name,
            st.machine_telemetry.clone(),
            st.swept_drc.clone(),
            st.worker.is_busy(),
            st.length_unit,
            st.fps,
            sel_row_idx,
            driven_flags,
            sel_setup,
            st.machine_mesh_audits.clone(),
            st.machine_step_ms_ema,
            st.machine_steps_per_sec,
            st.drc.error_count,
        )
    };

    // Card 1: First-Law Conservation & Energetics
    let (law_badge_text, law_badge_var, time_line, energy_line, work_line) =
        if let Some(ref tel) = telemetry {
            let ok = tel.first_law_residual < 1.0e-3;
            (
                if ok {
                    format!("1st Law {:.1e}", tel.first_law_residual)
                } else {
                    format!("Drift {:.1e}", tel.first_law_residual)
                },
                if ok {
                    BadgeVariant::Success
                } else {
                    BadgeVariant::Error
                },
                format!(
                    "{:.2} ps · {} steps · {:.0} K bath",
                    tel.time_ps, tel.step_count, tel.temperature_k
                ),
                format!(
                    "Kinetic {:.3} eV · Potential {:.3} eV · Total {:.3} eV",
                    tel.kinetic_ev, tel.potential_ev, tel.total_mechanical_ev
                ),
                format!(
                    "Drive Work {:.3} eV · Bath Heat {:.3} eV · Mesh Damping {:.3} eV",
                    tel.drive_work_ev, tel.bath_heat_ev, tel.mesh_damping_heat_ev
                ),
            )
        } else {
            (
                "Ready".to_string(),
                BadgeVariant::Default,
                "0.00 ps · 0 steps · 300 K bath".to_string(),
                "Load a multi-part machine or recipe to start coupled BAOAB dynamics.".to_string(),
                String::new(),
            )
        };

    let throughput_line = crate::sim_worker::format_throughput_line(step_ms_ema, steps_per_sec);
    let mut law_children: Vec<View> = vec![
        hstack([
            label("First-Law & Energetics")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(law_badge_text)
                .variant(law_badge_var)
                .build()
                .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        label(time_line)
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
        label(energy_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        label(work_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
    ];
    if let Some(tp_line) = throughput_line {
        law_children.push(
            label(tp_line)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .key("machine-throughput-readout"),
        );
    }
    let law_card = vstack(law_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("machine-first-law-card")
        .with_style(move |s| {
            s.flex(1.1)
                .min_width(250.0)
                .overflow(Overflow::Hidden)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    // Card 2: Live Joint Speeds, Angles & Gear Ratio
    let mut joint_children: Vec<View> = Vec::new();
    let ratio_badge = telemetry.as_ref().and_then(|tel| {
        if tel.joints.len() >= 2
            && tel.joints[0].is_rotational
            && tel.joints[1].is_rotational
            && tel.joints[0].position_si.abs() > 0.02
            && tel.joints[1].position_si.abs() > 0.005
        {
            let ratio = tel.joints[0].position_si / tel.joints[1].position_si;
            Some(format!("{ratio:.2}:1"))
        } else {
            None
        }
    });
    joint_children.push(
        hstack([
            label("Joint Telemetry")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(ratio_badge.unwrap_or_else(|| {
                let n = telemetry.as_ref().map_or(0, |t| t.joints.len());
                if n == 1 {
                    "1 active DOF".to_string()
                } else {
                    format!("{n} active DOFs")
                }
            }))
            .variant(BadgeVariant::Info)
            .build()
            .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );
    if let Some(ref tel) = telemetry {
        if tel.joints.is_empty() {
            joint_children.push(
                label(if part_count >= 2 {
                    format!(
                        "'{machine_name}' has no movable mates yet. Auto-setup a coaxial bearing, or load an example machine:"
                    )
                } else {
                    format!(
                        "'{machine_name}' has no movable mates yet. Add a kinematic mate in Design, or load an example machine:"
                    )
                })
                .caption()
                .secondary()
                .build(),
            );
            if part_count >= 2 {
                let auto_row = with_control_size(ControlSize::Small, || {
                    let auto_btn = Tooltip::new(
                        "Freeze the outer housing part, add a coaxial revolute mate on the inner rotor, and start simulating immediately",
                    )
                    .trigger(
                        button("Auto-Setup Bearing")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::PLAY)
                            .on_click(clone!([state, ui], move || {
                                let res = state.borrow_mut().auto_setup_bearing_from_parts();
                                match res {
                                    Ok(msg) => {
                                        ui.sync_selected_part_inputs(&state.borrow());
                                        let _ = ui.toasts.success(msg);
                                    }
                                    Err(err) => {
                                        let _ = ui.toasts.error(err);
                                    }
                                }
                                ui.bump_scene();
                                ui.bump_hud();
                            }))
                            .build()
                            .key("machine-auto-setup-bearing-btn")
                            .no_shrink(),
                    )
                    .build();
                    hstack([auto_btn])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                });
                joint_children.push(auto_row);
            }
            let ex_row = with_control_size(ControlSize::Small, || {
                let p_btn = button("Load Planetary Reducer")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        if let Some(idx) = PresetKind::ALL
                            .iter()
                            .position(|&k| k == PresetKind::PlanetaryReducer)
                        {
                            ui.preset_select.selected_signal().set(Some(idx));
                        }
                        ui.select_preset_without_mode_override(
                            PresetKind::PlanetaryReducer,
                            &state,
                        );
                    }))
                    .build()
                    .no_shrink();
                let s_btn = button("Load Stewart Workstation")
                    .variant(ButtonVariant::Ghost)
                    .on_click(clone!([state, ui], move || {
                        if let Some(idx) = PresetKind::ALL
                            .iter()
                            .position(|&k| k == PresetKind::StewartWorkstation)
                        {
                            ui.preset_select.selected_signal().set(Some(idx));
                        }
                        ui.select_preset_without_mode_override(
                            PresetKind::StewartWorkstation,
                            &state,
                        );
                    }))
                    .build()
                    .no_shrink();
                hstack([p_btn, s_btn])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
            });
            joint_children.push(ex_row);
        } else {
            let mut joint_list_rows: Vec<View> = Vec::with_capacity(tel.joints.len());
            for (row_idx, j) in tel.joints.iter().enumerate() {
                let is_sel = row_idx == selected_joint_idx;
                let is_driven = joint_driven_flags.get(row_idx).copied().unwrap_or(false);
                let val_str = if j.is_free_6dof {
                    format!(
                        "{:>5.1}° · {:.1} GHz · r {:>3.0}pm · z {:>+4.0}pm · {:>3.1}°",
                        j.position_si.to_degrees(),
                        j.speed_ghz,
                        j.radial_runout_pm.unwrap_or(0.0),
                        j.axial_play_pm.unwrap_or(0.0),
                        j.shaft_tilt_deg.unwrap_or(0.0),
                    )
                } else if j.is_rotational {
                    format!(
                        "{:>6.1}° · {:>5.2} GHz",
                        j.position_si.to_degrees(),
                        j.speed_ghz
                    )
                } else {
                    format!(
                        "{:>6.3} nm · {:>5.1} m/s",
                        j.position_si * 1.0e9,
                        j.velocity_si
                    )
                };
                let mut row_items: Vec<View> = Vec::with_capacity(5);
                if is_sel {
                    row_items.push(
                        icon(icons::CHEVRON_RIGHT)
                            .size(crate::theme::scaled_px(12.0))
                            .color(tc.primary)
                            .build()
                            .no_shrink(),
                    );
                } else {
                    row_items.push(
                        View::new().with_style(|s| s.width(12.0).height(12.0).flex_shrink(0.0)),
                    );
                }
                row_items.push(label(j.name.clone()).caption().build());
                row_items.push(
                    badge(if is_driven { "Driven" } else { "Free" })
                        .variant(if is_driven {
                            BadgeVariant::Info
                        } else {
                            BadgeVariant::Default
                        })
                        .build()
                        .no_shrink(),
                );
                if j.is_stalled {
                    let seized = tel.initial_severe_overlap;
                    row_items.push(
                        badge(if seized { "Seized" } else { "Stalled" })
                            .variant(if seized {
                                BadgeVariant::Error
                            } else {
                                BadgeVariant::Warning
                            })
                            .build()
                            .key(format!("machine-joint-stalled-{row_idx}"))
                            .no_shrink(),
                    );
                }
                if let Some(ref src) = j.compliance_source {
                    row_items.push(
                        badge(src.badge_label())
                            .variant(if src.is_calibrated() {
                                BadgeVariant::Success
                            } else {
                                BadgeVariant::Warning
                            })
                            .build()
                            .no_shrink(),
                    );
                }
                row_items.push(spacer().build());
                row_items.push(
                    label(val_str)
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .no_shrink(),
                );
                let row_inner = hstack(row_items)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width();

                joint_list_rows.push(
                    interactive_surface(row_inner)
                        .key(format!("machine-joint-row-{row_idx}"))
                        .role(Role::Button)
                        .label(format!("Configure joint {}", j.name))
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().machine_selected_joint_idx = row_idx;
                            ui.bump_scene();
                        }))
                        .build(),
                );
            }
            if tel.joints.len() > 4 {
                let joints_scroller =
                    scroll_view(vstack(joint_list_rows).gap(Space::Xs).build().fill_width())
                        .controller(&ui.machine_joints_scroll)
                        .key_prefix("machine-joints-scroll")
                        .build()
                        .with_style(|s| s.width_percent(100.0).max_height(112.0));
                joint_children.push(joints_scroller);
            } else {
                joint_children.extend(joint_list_rows);
            }

            if let Some(ref setup) = selected_joint_setup {
                let spec_j_idx = setup.spec_joint_idx;
                let j_name = &setup.name;
                let is_rot = setup.is_rotational;
                let is_driven = setup.is_driven;
                let drive_kind = setup.drive_kind;
                let harmonic_freq_ghz = setup.harmonic_freq_ghz;
                let drive_target = setup.drive_target;
                let pmf_opt = setup.pmf_mev;
                let hard_stop = setup.hard_stop;
                let has_mate = setup.has_mate;
                let setup_strip = with_control_size(ControlSize::Small, || {
                    let mut items: Vec<View> = Vec::new();
                    let toggle_btn = Tooltip::new(if is_driven {
                        "Disable external motor drive on this joint so it coasts freely"
                    } else {
                        "Enable external motor drive on this joint"
                    })
                    .trigger(
                        button(if is_driven { "Drive: On" } else { "Drive: Off" })
                            .variant(if is_driven {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                if let Some(sim) = st.ensure_machine_sim_mut() {
                                    sim.set_joint_driven(spec_j_idx, !is_driven);
                                    st.machine_telemetry = Some(sim.telemetry());
                                    st.refresh_machine_ui_snapshot();
                                    st.gpu_dirty = true;
                                }
                                drop(st);
                                ui.bump_scene();
                            }))
                            .build()
                            .key("machine-joint-drive-toggle")
                            .no_shrink(),
                    )
                    .build();
                    items.push(toggle_btn);

                    if let Some((val, unit_str)) = drive_target {
                        let slow_btn = Tooltip::new("Halve target drive rate (0.5×)")
                            .trigger(
                                button("−")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.scale_joint_drive_target(spec_j_idx, 0.5);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                            st.gpu_dirty = true;
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .no_shrink(),
                            )
                            .build();
                        let fast_btn = Tooltip::new("Double target drive rate (2×)")
                            .trigger(
                                button("+")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.scale_joint_drive_target(spec_j_idx, 2.0);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                            st.gpu_dirty = true;
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .no_shrink(),
                            )
                            .build();
                        let target_txt = if is_rot && unit_str == "rad/s" {
                            let ghz = val / (std::f64::consts::TAU * 1.0e9);
                            format!("{ghz:.2} GHz")
                        } else {
                            format!("{val:.1e} {unit_str}")
                        };
                        items.push(slow_btn);
                        items.push(
                            label(target_txt)
                                .caption()
                                .secondary()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .no_shrink(),
                        );
                        items.push(fast_btn);
                    }

                    if let Some(pmf_mev) = pmf_opt {
                        let pmf_down =
                            Tooltip::new("Decrease bearing corrugation barrier by 2 meV")
                                .trigger(
                                    button("−")
                                        .variant(ButtonVariant::Secondary)
                                        .on_click(clone!([state, ui], move || {
                                            let mut st = state.borrow_mut();
                                            if let Some(sim) = st.ensure_machine_sim_mut() {
                                                sim.set_joint_pmf_amplitude(
                                                    spec_j_idx,
                                                    (pmf_mev - 2.0).max(0.0),
                                                );
                                                st.machine_telemetry = Some(sim.telemetry());
                                                st.refresh_machine_ui_snapshot();
                                            }
                                            drop(st);
                                            ui.bump_scene();
                                        }))
                                        .build()
                                        .no_shrink(),
                                )
                                .build();
                        let pmf_up = Tooltip::new("Increase bearing corrugation barrier by 2 meV")
                            .trigger(
                                button("+")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.set_joint_pmf_amplitude(spec_j_idx, pmf_mev + 2.0);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .no_shrink(),
                            )
                            .build();
                        items.push(
                            label(format!("PMF {pmf_mev:.1} meV"))
                                .caption()
                                .secondary()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .no_shrink(),
                        );
                        items.push(pmf_down);
                        items.push(pmf_up);
                    }

                    if has_mate {
                        let j_label = j_name.clone();
                        let meas_btn = button("Measure PMF")
                            .variant(ButtonVariant::Ghost)
                            .disabled(is_busy)
                            .on_click(clone!([state, ui], move || {
                                let res = state.borrow_mut().request_measure_joint_pmf(spec_j_idx);
                                if let Err(msg) = res {
                                    let _ = ui.toasts.error(format!("{j_label}: {msg}"));
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .key("machine-measure-pmf-btn")
                            .no_shrink();
                        items.push(meas_btn);
                    }

                    hstack(items)
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .key("machine-joint-setup-bar")
                        .fill_width()
                });
                joint_children.push(setup_strip);

                // Row 2: Drive waveform selector (Servo / Torque / Harmonic GHz) + Steric Hard Stop
                let waveform_strip = with_control_size(ControlSize::Small, || {
                    let mut w_items: Vec<View> = Vec::new();
                    let mode_lbl = match drive_kind {
                        Some(k) => format!("Mode: {}", k.label()),
                        None => "Mode: Off".to_string(),
                    };
                    let mode_btn = Tooltip::new(
                        "Cycle external drive waveform: Velocity Servo (constant speed) → Constant Torque → Harmonic Oscillator (reciprocating GHz stroke)",
                    )
                    .trigger(
                        button(mode_lbl)
                            .variant(if drive_kind.is_some() {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Ghost
                            })
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                if let Some(sim) = st.ensure_machine_sim_mut() {
                                    let _ = sim.cycle_joint_drive_kind(spec_j_idx);
                                    st.machine_telemetry = Some(sim.telemetry());
                                    st.refresh_machine_ui_snapshot();
                                    st.gpu_dirty = true;
                                }
                                drop(st);
                                ui.bump_scene();
                            }))
                            .build()
                            .key("machine-joint-drive-mode-btn")
                            .no_shrink(),
                    )
                    .build();
                    w_items.push(mode_btn);

                    if let Some(freq_ghz) = harmonic_freq_ghz {
                        let f_down = Tooltip::new("Decrease harmonic frequency by 2 GHz")
                            .trigger(
                                button("−")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            let next = (freq_ghz - 2.0).max(1.0);
                                            sim.set_joint_harmonic_freq_ghz(spec_j_idx, next);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("machine-joint-freq-down")
                                    .no_shrink(),
                            )
                            .build();
                        let f_up = Tooltip::new("Increase harmonic frequency by 2 GHz")
                            .trigger(
                                button("+")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.set_joint_harmonic_freq_ghz(
                                                spec_j_idx,
                                                freq_ghz + 2.0,
                                            );
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("machine-joint-freq-up")
                                    .no_shrink(),
                            )
                            .build();
                        w_items.push(f_down);
                        w_items.push(
                            label(format!("{freq_ghz:.1} GHz"))
                                .caption()
                                .secondary()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .no_shrink(),
                        );
                        w_items.push(f_up);
                    }

                    let stop_lbl = match hard_stop {
                        Some((lo, hi)) => {
                            let half = 0.5 * (hi - lo);
                            if is_rot {
                                format!("Stop ±{:.0}°", half.to_degrees())
                            } else {
                                format!("Stop ±{:.2} nm", half * 1.0e9)
                            }
                        }
                        None => "Hard Stop: Off".to_string(),
                    };
                    let stop_btn = Tooltip::new(
                        "Toggle a conservative steric travel stop bounding this joint's stroke (persisted via Sync to Recipe)",
                    )
                    .trigger(
                        button(stop_lbl)
                            .variant(if hard_stop.is_some() {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Ghost
                            })
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                if let Some(sim) = st.ensure_machine_sim_mut() {
                                    sim.toggle_joint_hard_stop(spec_j_idx);
                                    st.machine_telemetry = Some(sim.telemetry());
                                    st.refresh_machine_ui_snapshot();
                                }
                                drop(st);
                                ui.bump_scene();
                            }))
                            .build()
                            .key("machine-joint-hardstop-toggle")
                            .no_shrink(),
                    )
                    .build();
                    w_items.push(stop_btn);

                    if hard_stop.is_some() {
                        let s_tight = Tooltip::new("Tighten travel stop span (0.75×)")
                            .trigger(
                                button("−")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.scale_joint_hard_stop_span(spec_j_idx, 0.75);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("machine-joint-hardstop-tighten")
                                    .no_shrink(),
                            )
                            .build();
                        let s_wide = Tooltip::new("Widen travel stop span (1.35×)")
                            .trigger(
                                button("+")
                                    .variant(ButtonVariant::Secondary)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        if let Some(sim) = st.ensure_machine_sim_mut() {
                                            sim.scale_joint_hard_stop_span(spec_j_idx, 1.35);
                                            st.machine_telemetry = Some(sim.telemetry());
                                            st.refresh_machine_ui_snapshot();
                                        }
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("machine-joint-hardstop-widen")
                                    .no_shrink(),
                            )
                            .build();
                        w_items.push(s_tight);
                        w_items.push(s_wide);
                    }

                    hstack(w_items)
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .key("machine-joint-waveform-bar")
                        .fill_width()
                });
                joint_children.push(waveform_strip);
            }
        }
    }
    let joints_card = vstack(joint_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("machine-joints-card")
        .with_style(move |s| {
            s.flex(1.1)
                .min_width(240.0)
                .overflow(Overflow::Hidden)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    // Card 3: 300 K Thermal Jitter & Zero-Copy GPU Transform Fast Path
    let (jitter_line, stewart_line) = if let Some(ref tel) = telemetry {
        let j = format!(
            "Equipartition bearing jitter: {:.2} pm RMS ({:.0} K bath)",
            tel.rms_thermal_jitter_pm, tel.temperature_k
        );
        let s = match tel.stewart_tip_jitter_pm {
            Some(pm) => format!("Stewart 6-DOF tool-tip jitter: {pm:.2} pm (< 50 pm gate)"),
            None => format!(
                "GPU real-time pose stream: {part_count} parts · {atom_count} atoms @ {fps:.0} fps"
            ),
        };
        (j, s)
    } else {
        (
            "Thermal jitter pending".to_string(),
            format!("GPU pose stream: {part_count} parts"),
        )
    };

    let mut gpu_card_children: Vec<View> = vec![
        hstack([
            label("Thermal Jitter & Envelope")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(if let Some(ref env) = swept_drc {
                if env.is_clean() {
                    format!(
                        "Envelope {}",
                        env.worst_clearance_angstrom
                            .map_or_else(|| "Clean".to_string(), |g| unit.format_angstrom(g))
                    )
                } else {
                    format!("{} Clash(es)", env.error_count)
                }
            } else if is_playing {
                "Running".to_string()
            } else {
                "Idle".to_string()
            })
            .variant(if let Some(ref env) = swept_drc {
                if env.is_clean() {
                    BadgeVariant::Success
                } else {
                    BadgeVariant::Error
                }
            } else if is_playing {
                BadgeVariant::Success
            } else {
                BadgeVariant::Default
            })
            .build()
            .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        label(machine_name).caption().build(),
        label(jitter_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        label(stewart_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
    ];

    if let Some(ref tel) = telemetry {
        if tel.has_modal_elasticity {
            gpu_card_children.push(
                label(format!(
                    "Modal flexure: peak {:.1} pm ({:.2} Å) · strain {:.2} meV",
                    tel.peak_modal_deflection_pm,
                    tel.peak_modal_deflection_pm * 0.01,
                    tel.modal_strain_ev * 1000.0
                ))
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build(),
            );
        }
        if tel.calibrated_flexure_count > 0 || tel.unverified_flexure_count > 0 {
            let mut comp_row: Vec<View> = Vec::new();
            if tel.unverified_flexure_count > 0 {
                comp_row.push(
                    badge(format!(
                        "{} Hand-Typed Flexure(s)",
                        tel.unverified_flexure_count
                    ))
                    .variant(BadgeVariant::Warning)
                    .build()
                    .no_shrink(),
                );
            } else {
                comp_row.push(
                    badge(format!(
                        "Compliance Calibrated ({})",
                        tel.calibrated_flexure_count
                    ))
                    .variant(BadgeVariant::Success)
                    .build()
                    .no_shrink(),
                );
            }
            comp_row.push(
                with_control_size(ControlSize::Small, || {
                    button("Calibrate")
                        .variant(ButtonVariant::Ghost)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().request_calibrate_machine_compliance();
                            ui.bump_scene();
                        }))
                        .build()
                })
                .key("machine-calibrate-compliance-btn")
                .no_shrink(),
            );
            gpu_card_children.push(
                hstack(comp_row)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .key("machine-compliance-row")
                    .fill_width(),
            );
        }
        if tel.fluid_molecule_count > 0 {
            gpu_card_children.push(
                label(format!(
                    "Working fluid: {} mol · {:.1} MPa · {:.0} mol/ns ({} ejected)",
                    tel.fluid_molecule_count,
                    tel.fluid_pressure_mpa,
                    tel.fluid_throughput_mol_per_ns,
                    tel.fluid_ejected_count,
                ))
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build(),
            );
        }
        match tel.physics_mode {
            eutactic_phys::MachinePhysicsMode::AtomicContact => {
                let tier = tel.fidelity_tier_label();
                let in_contact = tel.active_contact_pairs > 0;
                let (pill_txt, pill_var) = if in_contact {
                    ("Contact", BadgeVariant::Success)
                } else {
                    ("Clear", BadgeVariant::Default)
                };
                let gap_s = tel
                    .min_contact_dist_a
                    .map_or_else(|| "—".to_string(), |d| unit.format_angstrom(d));
                let detail = format!(
                    "{tier} · {:>4} pairs · {gap_s} · {:.2} nN",
                    tel.active_contact_pairs, tel.peak_contact_force_nn
                );
                gpu_card_children.push(
                    hstack([
                        badge(pill_txt)
                            .variant(pill_var)
                            .build()
                            .key("machine-atomic-contact-badge")
                            .with_style(|s| s.min_width(64.0).flex_shrink(0.0)),
                        label(detail)
                            .caption()
                            .secondary()
                            .monospace()
                            .tabular_nums()
                            .build()
                            .with_style(|s| s.flex(1.0).min_width(0.0)),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .key("machine-atomic-contact-row")
                    .fill_width(),
                );
            }
            eutactic_phys::MachinePhysicsMode::IdealizedKinematic => {
                gpu_card_children.push(
                    badge("Idealized Kinematic (Analytical)")
                        .variant(BadgeVariant::Warning)
                        .build()
                        .key("machine-idealized-mode-badge")
                        .no_shrink(),
                );
            }
        }
    }

    if let Some(first_mesh) = mesh_audits.first() {
        let is_atomic = telemetry
            .as_ref()
            .is_some_and(|t| t.physics_mode == eutactic_phys::MachinePhysicsMode::AtomicContact);
        let mut row_items: Vec<View> = Vec::new();
        match first_mesh.status {
            GearMeshContactStatus::Calibrated => {
                if !is_atomic {
                    let half_bl_deg = 0.5 * first_mesh.configured_backlash_rad.to_degrees();
                    row_items.push(
                        badge(format!(
                            "Tooth Contact ±{half_bl_deg:.1}° ({})",
                            unit.format_angstrom(first_mesh.contact_dist_a)
                        ))
                        .variant(BadgeVariant::Success)
                        .build()
                        .no_shrink(),
                    );
                }
            }
            GearMeshContactStatus::PhantomGap {
                premature_deg,
                gap_a,
            } => {
                if !is_atomic {
                    row_items.push(
                        badge(format!(
                            "Phantom Gap {premature_deg:.1}° early ({})",
                            unit.format_angstrom(gap_a)
                        ))
                        .variant(BadgeVariant::Warning)
                        .build()
                        .no_shrink(),
                    );
                    row_items.push(
                        with_control_size(ControlSize::Small, || {
                            button("Auto-Fit Contact")
                                .variant(ButtonVariant::Secondary)
                                .on_click(clone!([state, ui], move || {
                                    state.borrow_mut().calibrate_machine_gear_meshes();
                                    ui.bump_scene();
                                }))
                                .build()
                        })
                        .key("machine-calibrate-contact-btn")
                        .no_shrink(),
                    );
                }
            }
            GearMeshContactStatus::OverlapAtZero { min_dist_a } => {
                row_items.push(
                    badge(format!(
                        "Preloaded Contact ({})",
                        unit.format_angstrom(min_dist_a)
                    ))
                    .variant(BadgeVariant::Default)
                    .build()
                    .no_shrink(),
                );
            }
            GearMeshContactStatus::NoPhysicalContact { min_dist_a } => {
                row_items.push(
                    badge(format!(
                        "No Tooth Contact (min {})",
                        unit.format_angstrom(min_dist_a)
                    ))
                    .variant(BadgeVariant::Error)
                    .build()
                    .no_shrink(),
                );
            }
        }
        if !row_items.is_empty() {
            gpu_card_children.push(
                hstack(row_items)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .key("machine-mesh-contact-row")
                    .fill_width(),
            );
        }
    }

    if let Some(ref env) = swept_drc {
        for (p_idx, pair) in env.part_pair_clearances.iter().take(2).enumerate() {
            let pair_clone = pair.clone();
            let gap_txt = unit.format_angstrom(pair.min_clearance_angstrom);
            let pair_row = hstack([
                label(format!("{} ↔ {}", pair.part_a_name, pair.part_b_name))
                    .caption()
                    .build(),
                spacer().build(),
                label(format!("{gap_txt} · {}", pair.worst_pose_label))
                    .caption()
                    .secondary()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width();
            gpu_card_children.push(
                interactive_surface(pair_row)
                    .key(format!("machine-swept-pair-{p_idx}"))
                    .role(Role::Button)
                    .label(format!(
                        "Jump to closest clearance {gap_txt} between {} and {}",
                        pair.part_a_name, pair.part_b_name
                    ))
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().jump_to_swept_pair(&pair_clone);
                        ui.bump_scene();
                    }))
                    .build(),
            );
        }
    }

    let gpu_card = vstack(gpu_card_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("machine-gpu-card")
        .with_style(move |s| {
            s.flex(1.0)
                .min_width(240.0)
                .overflow(Overflow::Hidden)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    let summary_row = hstack([law_card, joints_card, gpu_card])
        .gap(Space::Sm)
        .align(AlignItems::Stretch)
        .padding_edges(Space::Xs, Space::Md, Space::Sm, Space::Md)
        .build()
        .key("machine-summary-row")
        .with_style(|s| s.flex_grow(1.0).min_width(0.0))
        .fill_width();

    let mut body_children: Vec<View> = Vec::with_capacity(2);
    if let Some(ref tel) = telemetry
        && tel.initial_severe_overlap
        && tel.physics_mode == eutactic_phys::MachinePhysicsMode::AtomicContact
    {
        let gap_txt = tel
            .initial_min_contact_dist_a
            .map_or_else(|| "< 0.16 nm".to_string(), |d| unit.format_angstrom(d));
        let clash_clause = if drc_error_count > 0 {
            format!(", {drc_error_count} DRC clashes")
        } else {
            String::new()
        };
        let warn_tint = lumina_ui::theme::tinted_surface(tc.warning, tc.surface, 0.14, 0.0);
        let warn_border = tc.warning.with_alpha(0.45);
        let banner_inner = with_control_size(ControlSize::Small, || {
            let inspect_btn = button("Inspect Clashes")
                .variant(ButtonVariant::Secondary)
                .icon(icons::ALERT_OCTAGON)
                .on_click(clone!([state, ui], move || {
                    {
                        let mut st = state.borrow_mut();
                        st.machine_playing = false;
                        st.reclaim_machine_sim();
                        st.view.overlay_bearing_clearance = true;
                        st.gpu_dirty = true;
                    }
                    ui.set_workbench_mode(crate::state::WorkbenchMode::Design, &state);
                    ui.drawer_tab.set(0);
                    ui.drawer_open.set(true);
                    ui.bump_scene();
                }))
                .build()
                .key("machine-seized-inspect-btn")
                .no_shrink();
            let glow_btn = button("Show Overlap")
                .variant(ButtonVariant::Ghost)
                .icon(icons::CLEARANCE_GLOW)
                .on_click(clone!([state, ui], move || {
                    {
                        let mut st = state.borrow_mut();
                        st.view.overlay_bearing_clearance = true;
                        st.gpu_dirty = true;
                    }
                    ui.bump_scene();
                }))
                .build()
                .key("machine-seized-glow-btn")
                .no_shrink();
            hstack([
                icon(icons::ALERT_TRIANGLE)
                    .size(crate::theme::scaled_px(14.0))
                    .color(tc.warning)
                    .build()
                    .no_shrink(),
                badge("Seized · Interpenetrating")
                    .variant(BadgeVariant::Error)
                    .build()
                    .no_shrink(),
                label(format!(
                    "Parts overlap deeply ({gap_txt}{clash_clause}) — in reality these surfaces would weld or jam, so the drive stalls against the Pauli wall."
                ))
                .caption()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                glow_btn,
                inspect_btn,
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Sm, Space::Xs, Space::Sm)
            .build()
            .key("machine-seized-banner")
            .fill_width()
            .with_style(move |s| {
                s.background(warn_tint.background)
                    .border(1.0, warn_border)
                    .corner_radius(lumina::Radius::Sm)
            })
        });
        body_children.push(
            View::new()
                .with_style(|s| {
                    s.width_percent(100.0)
                        .padding_edges(Space::Xs, Space::Md, Space::Px(0.0), Space::Md)
                        .flex_shrink(0.0)
                })
                .child(banner_inner),
        );
    }
    body_children.push(summary_row);

    let scroll_content = vstack(body_children)
        .gap(Space::Px(0.0))
        .build()
        .fill_width();

    let scroller = scroll_view(scroll_content)
        .controller(&ui.machine_scroll)
        .key_prefix("machine-scroll")
        .fill()
        .build();

    View::new()
        .with_style(|s| {
            s.column()
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
        .child(scroller)
}

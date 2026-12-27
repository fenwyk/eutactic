//! M11 Interactive **Machine Sim** bottom drawer tab (`MultibodySimulation` + zero-copy GPU `Mat4` HUD).
//!
//! Drives coupled BAOAB multibody nanomechanical machines (`PlanetaryReducer`, `StewartWorkstation`,
//! declarative `[machine]` recipes, and any assembly with kinematic mates) live at display refresh
//! while reporting First-Law energy conservation, per-joint speeds/angles/gear ratios, and
//! 300 K thermal compliance jitter.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{PlanetaryReducerParams, PresetKind, PresetParams, StewartWorkstationParams};
use lumina::{AlignItems, Overflow, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, interactive_surface, scroll_view,
    select_with_state, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

const TEMP_OPTIONS: &[&str] = &["300 K (BAOAB)", "0 K (NVE)"];
const DRIVE_OPTIONS: &[&str] = &[
    "Drive: Coast (0×)",
    "Drive: 0.5×",
    "Drive: 1.0× Nominal",
    "Drive: 2.0× High",
];

/// Builds the **Machine Sim** bottom drawer tab body (`drawer_tab == 7`).
pub fn build_machine_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    // Subscribe to low-rate HUD tick (5 Hz) so live telemetry refreshes without per-frame UI churn.
    let _hud_rev = ui.hud_rev.get();
    let _scene_rev = ui.scene_rev.get();

    let (
        is_playing,
        atom_count,
        part_count,
        machine_name,
        has_dofs,
        telemetry,
        swept_drc,
        is_busy,
        unit,
        is_planetary_full,
        is_workstation_full,
        fps,
    ) = {
        let mut st = state.borrow_mut();
        if st.machine_sim.is_none() {
            st.init_machine_sim();
        }
        let name = st
            .machine_sim
            .as_ref()
            .map_or_else(|| st.assembly.name.clone(), |s| s.spec.name.clone());
        let has_dofs = st
            .machine_telemetry
            .as_ref()
            .is_some_and(|t| !t.joints.is_empty());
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
            st.assembly.parts.len(),
            name,
            has_dofs,
            st.machine_telemetry.clone(),
            st.swept_drc.clone(),
            st.worker.is_busy(),
            st.length_unit,
            p_full,
            w_full,
            st.fps,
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
                if st.machine_sim.is_none() {
                    st.init_machine_sim();
                }
                st.machine_playing = !st.machine_playing;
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

        let check_env_btn = button("Check Motion Envelope")
            .variant(ButtonVariant::Secondary)
            .icon(icons::SHIELD_CHECK)
            .disabled(!has_dofs || is_busy)
            .on_click(clone!([state, ui], move || {
                state.borrow_mut().request_swept_drc_machine();
                ui.bump_scene();
            }))
            .build()
            .key("machine-check-envelope-btn")
            .no_shrink();

        let temp_sel = select_with_state(TEMP_OPTIONS, &ui.machine_temp_select)
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let temp_k = if idx == 1 { 0.0 } else { 300.0 };
                state.borrow_mut().set_machine_temperature(temp_k);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let drive_sel = select_with_state(DRIVE_OPTIONS, &ui.machine_drive_select)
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

        let load_planetary = button(if is_planetary_full {
            "Planetary (111k)"
        } else {
            "Planetary Reducer"
        })
        .variant(ButtonVariant::Secondary)
        .icon(icons::MACHINE)
        .on_click(clone!([state, ui], move || {
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::PlanetaryReducer)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.select_preset(PresetKind::PlanetaryReducer, &state);
        }))
        .build()
        .no_shrink();

        let toggle_100k = button("111k Full Scale")
            .variant(if is_planetary_full {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Ghost
            })
            .on_click(clone!([state, ui], move || {
                let mut st = state.borrow_mut();
                st.active_recipe = None;
                st.active_recipe_path = None;
                st.params = PresetParams::PlanetaryReducer(PlanetaryReducerParams::full_scale());
                st.request_rebuild(true);
                drop(st);
                if let Some(idx) = PresetKind::ALL
                    .iter()
                    .position(|&k| k == PresetKind::PlanetaryReducer)
                {
                    ui.preset_select.selected_signal().set(Some(idx));
                }
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let load_workstation = button(if is_workstation_full {
            "20 nm Workstation"
        } else {
            "Stewart Workstation"
        })
        .variant(ButtonVariant::Ghost)
        .on_click(clone!([state, ui], move || {
            let mut st = state.borrow_mut();
            st.active_recipe = None;
            st.active_recipe_path = None;
            st.params = PresetParams::StewartWorkstation(StewartWorkstationParams::default());
            st.request_rebuild(true);
            drop(st);
            if let Some(idx) = PresetKind::ALL
                .iter()
                .position(|&k| k == PresetKind::StewartWorkstation)
            {
                ui.preset_select.selected_signal().set(Some(idx));
            }
            ui.bump_scene();
        }))
        .build()
        .no_shrink();

        hstack([
            play_btn,
            step_btn,
            reset_btn,
            check_env_btn,
            temp_sel,
            drive_sel,
            spacer().build(),
            load_planetary,
            toggle_100k,
            load_workstation,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
        .build()
        .key("machine-controls-bar")
        .no_shrink()
    });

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

    let law_card = vstack([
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
    ])
    .gap(Space::Xs)
    .padding(Space::Sm)
    .build()
    .key("machine-first-law-card")
    .with_style(move |s| {
        s.flex_grow(1.1)
            .min_width(250.0)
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
                format!("{n} active DOFs")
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
                label("Current assembly has no movable mates. Click Planetary Reducer or Stewart Workstation.")
                    .caption()
                    .secondary()
                    .build(),
            );
        } else {
            for j in tel.joints.iter().take(4) {
                let val_str = if j.is_rotational {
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
                joint_children.push(
                    hstack([
                        label(&j.name).caption().build(),
                        spacer().build(),
                        label(val_str)
                            .caption()
                            .secondary()
                            .monospace()
                            .tabular_nums()
                            .build()
                            .no_shrink(),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );
            }
        }
    }
    let joints_card = vstack(joint_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("machine-joints-card")
        .with_style(move |s| {
            s.flex_grow(1.1)
                .min_width(240.0)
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
                "Zero-copy GPU Mat4 buffer: {part_count} parts · {atom_count} atoms @ {fps:.0} fps"
            ),
        };
        (j, s)
    } else {
        (
            "Thermal jitter pending".to_string(),
            format!("Zero-copy GPU Mat4: {part_count} parts"),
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
                "Live GPU Mat4".to_string()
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
            s.flex_grow(1.0)
                .min_width(230.0)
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

    let scroller = scroll_view(summary_row)
        .controller(&ui.machine_scroll)
        .key_prefix("machine-scroll")
        .fill()
        .build();

    let body = View::new()
        .with_style(|s| {
            s.column()
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
        .child(scroller);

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

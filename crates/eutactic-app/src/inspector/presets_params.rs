//! Built-in parametric preset controls for the right-hand Inspector pane.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    PresetParams, ReactiveArmScale, StewartPlatformParams,
    generate_stewart_pick_and_place_trajectory,
};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{ButtonVariant, button, toggle};

use crate::icons;
use crate::state::{LengthUnit, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};

use super::{
    dimer_toggle_row, kv_row, param_length_row, param_number_row, passivant_row, section_heading,
};

pub(super) fn build_preset_params_sections(
    params: PresetParams,
    unit: LengthUnit,
    is_busy: bool,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    let sweep_btn = Tooltip::new(
        "Open Design Sweep & Bayesian Optimizer in the bottom drawer to sweep parameters across DRC, clearance, and energy",
    )
    .trigger(
        button("Design Sweep")
            .variant(ButtonVariant::Ghost)
            .icon(icons::GAUGE)
            .on_click(clone!([state, ui], move || {
                ui.open_design_sweep(&state);
            }))
            .build()
            .key("inspector-preset-design-sweep-btn")
            .no_shrink(),
    )
    .build();
    sections.push(
        hstack([section_heading("PARAMETERS"), spacer().build(), sweep_btn])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );
    match params {
        PresetParams::HeteroatomicBearing(_) => {
            sections.push(param_length_row(
                "Outer radius",
                "hetero-outer-r",
                &ui.num_outer_r,
                19.0,
                28.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                        p.outer_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Bore radius",
                "hetero-bore-r",
                &ui.num_bore_r,
                12.5,
                17.5,
                0.3,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                        p.bore_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Housing length",
                "hetero-len",
                &ui.num_length,
                24.0,
                48.0,
                2.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                        p.housing_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(
                hstack([
                    label("Oxygen exterior stripes")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.o_stripes_toggle, "")
                        .a11y_label("Oxygen exterior stripes")
                        .on_change(clone!([state, ui], move |enabled| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                                p.oxygen_stripes = enabled;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                hstack([
                    label("Silicon tension bands")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.si_shell_toggle, "")
                        .a11y_label("Silicon tension bands")
                        .on_change(clone!([state, ui], move |enabled| {
                            let mut st = state.borrow_mut();
                            if let PresetParams::HeteroatomicBearing(ref mut p) = st.params {
                                p.silicon_shell = enabled;
                                st.request_rebuild(false);
                            }
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }
        PresetParams::SleeveBearing(_) => {
            sections.push(param_length_row(
                "Outer radius",
                "outer-r",
                &ui.num_outer_r,
                14.0,
                32.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::SleeveBearing(ref mut p) = st.params {
                        p.outer_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Bore radius",
                "bore-r",
                &ui.num_bore_r,
                9.0,
                22.0,
                0.2,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::SleeveBearing(ref mut p) = st.params {
                        p.bore_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Housing length",
                "length",
                &ui.num_length,
                14.0,
                60.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::SleeveBearing(ref mut p) = st.params {
                        p.housing_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Shaft CNT (n, n)",
                "cnt-n",
                &ui.num_cnt_n,
                6.0,
                16.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::SleeveBearing(ref mut p) = st.params {
                        p.shaft_cnt_n = v.round().clamp(6.0, 16.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(dimer_toggle_row(state, ui));
        }
        PresetParams::TelescopingStrut(_) => {
            sections.push(param_number_row(
                "Outer CNT (n, n)",
                "strut-outer-n",
                &ui.num_outer_r,
                8.0,
                18.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                        p.outer_cnt_n = v.round().clamp(8.0, 18.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Inner CNT (n, n)",
                "strut-inner-n",
                &ui.num_bore_r,
                4.0,
                14.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                        p.inner_cnt_n = v.round().clamp(4.0, 14.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Sleeve length",
                "strut-len",
                &ui.num_length,
                16.0,
                72.0,
                2.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::TelescopingStrut(ref mut p) = st.params {
                        p.sleeve_length_angstrom = val_a;
                        p.piston_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
        }
        PresetParams::StewartArm(sp) => {
            sections.push(param_length_row(
                "Base radius",
                "arm-base-r",
                &ui.num_outer_r,
                44.0,
                115.0,
                2.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.base_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Platform radius",
                "arm-plat-r",
                &ui.num_bore_r,
                28.0,
                82.0,
                2.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.platform_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Arm height",
                "arm-height",
                &ui.num_length,
                54.0,
                165.0,
                2.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.arm_height_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(
                hstack([button("Animate Pick-and-Place")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::PLAY)
                    .on_click(clone!([state, ui], move || {
                        let p = match state.borrow().params {
                            PresetParams::StewartArm(p) => p,
                            _ => return,
                        };
                        match generate_stewart_pick_and_place_trajectory(p, 4) {
                            Ok((traj, _)) => {
                                {
                                    let mut st = state.borrow_mut();
                                    st.trajectory = Some(traj);
                                    st.traj_frame = 0;
                                    st.traj_playing = true;
                                    st.last_traj_tick = web_time::Instant::now();
                                    st.apply_trajectory_frame(0);
                                }
                                ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                ui.drawer_tab.set(2);
                                ui.drawer_open.set(true);
                                ui.bump_scene();
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err.to_string());
                            }
                        }
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0))])
                .build()
                .fill_width(),
            );
            let is_20nm = sp.base_radius_angstrom >= 95.0;
            sections.push(
                button(if is_20nm {
                    "Interactive Scale (~16k atoms)"
                } else {
                    "Full 20 nm Scale (~160k atoms)"
                })
                .variant(ButtonVariant::Ghost)
                .on_click(clone!([state, ui], move || {
                    let next = if is_20nm {
                        StewartPlatformParams::default()
                    } else {
                        StewartPlatformParams::full_scale_20nm()
                    };
                    ui.sync_inspector_from_params(PresetParams::StewartArm(next));
                    {
                        let mut st = state.borrow_mut();
                        st.params = PresetParams::StewartArm(next);
                        st.request_rebuild(true);
                    }
                    ui.bump_scene();
                }))
                .build()
                .fill_width(),
            );

            // 6-DOF End-Effector Pose Controls
            sections.push(divider().build());
            sections.push(section_heading("6-DOF END-EFFECTOR POSE"));
            sections.push(param_length_row(
                "Tip X offset",
                "pose-tx",
                &ui.num_pose_tx,
                -16.0,
                16.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.tx_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Tip Y offset",
                "pose-ty",
                &ui.num_pose_ty,
                -16.0,
                16.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.ty_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Tip Z offset",
                "pose-tz",
                &ui.num_pose_tz,
                -12.0,
                12.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.tz_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Roll X (°)",
                "pose-rx",
                &ui.num_pose_rx,
                -10.0,
                10.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.rx_deg = f64::from(v);
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Pitch Y (°)",
                "pose-ry",
                &ui.num_pose_ry,
                -10.0,
                10.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.ry_deg = f64::from(v);
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Yaw Z (°)",
                "pose-rz",
                &ui.num_pose_rz,
                -15.0,
                15.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartArm(ref mut p) = st.params {
                        p.pose.rz_deg = f64::from(v);
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));

            // 300 K Arm Mechanics & Thermal Jitter Readout
            let mech = sp.mechanics_report(300.0);
            sections.push(divider().build());
            sections.push(section_heading("ARM MECHANICS (300 K)"));
            sections.push(kv_row(
                "Tip stiffness (X/Y/Z)",
                format!(
                    "{:.0} / {:.0} / {:.0} N/m",
                    mech.tip_stiffness_xyz_npm[0],
                    mech.tip_stiffness_xyz_npm[1],
                    mech.tip_stiffness_xyz_npm[2]
                ),
            ));
            sections.push(kv_row(
                "3D thermal jitter",
                format!(
                    "{:.4} nm ({:.1} pm)",
                    mech.tip_jitter_3d_nm,
                    mech.tip_jitter_3d_nm * 1_000.0
                ),
            ));
            sections.push(kv_row(
                "Angular jitter",
                format!("{:.3}° RMS", mech.tip_angular_jitter_deg),
            ));
            sections.push(kv_row(
                "Stiffness ratio",
                format!("{:.2}×", mech.translational_condition),
            ));
            sections.push(
                button("Carve Tool-Tip Sub-Box")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::REACTIVE)
                    .on_click(clone!([state, ui], move || {
                        let is_full = sp.base_radius_angstrom >= 95.0;
                        let arm_scale = if is_full {
                            ReactiveArmScale::Full20nm
                        } else {
                            ReactiveArmScale::Interactive12nm
                        };
                        ui.reactive_scenario_select.selected_signal().set(Some(2));
                        ui.reactive_arm_select
                            .selected_signal()
                            .set(Some(usize::from(is_full)));
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        ui.drawer_tab.set(4);
                        ui.drawer_open.set(true);
                        {
                            let mut st = state.borrow_mut();
                            st.reactive_scenario =
                                Some(eutactic_cad::ReactiveScenario::CarvedStewartTip);
                            st.reactive_arm_scale = arm_scale;
                            st.request_carve_subbox();
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
        }
        PresetParams::ReactiveSubbox(rp) => {
            sections.push(param_length_row(
                "Patch radius",
                "subbox-patch-r",
                &ui.num_outer_r,
                6.5,
                12.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::ReactiveSubbox(ref mut p) = st.params {
                        p.patch_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Approach gap",
                "subbox-gap",
                &ui.num_bore_r,
                2.0,
                4.5,
                0.1,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::ReactiveSubbox(ref mut p) = st.params {
                        p.approach_gap_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(kv_row("Scenario", rp.scenario.display_name().to_string()));
            sections.push(kv_row(
                "Arm coupling",
                rp.arm_scale.display_name().to_string(),
            ));
            sections.push(
                button("Open Reactive Sub-Box Drawer")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::REACTIVE)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        ui.drawer_tab.set(4);
                        ui.drawer_open.set(true);
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
        }
        PresetParams::Diamond100Seed(_) => {
            sections.push(param_length_row(
                "Seed width",
                "seed-width",
                &ui.num_outer_r,
                10.0,
                36.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Diamond100Seed(ref mut p) = st.params {
                        p.width_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Slab thickness",
                "seed-thickness",
                &ui.num_length,
                5.0,
                18.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Diamond100Seed(ref mut p) = st.params {
                        p.thickness_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(
                button("Open Build / Place Drawer")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::ATOM_PLACE)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Place, &state);
                    }))
                    .build()
                    .fill_width(),
            );
        }
        PresetParams::PlanetaryReducer(p) => {
            let is_full = p.full_scale_100k;
            sections.push(param_number_row(
                "Sun / Planet teeth",
                "planetary-teeth",
                &ui.num_cnt_n,
                8.0,
                16.0,
                2.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::PlanetaryReducer(ref mut pr) = st.params {
                        pr.sun_teeth = (v.round() as u32).clamp(8, 16);
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(
                button(if is_full {
                    "Switch to Interactive (~19k)"
                } else {
                    "Full Scale (111k+ Atoms)"
                })
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    if let PresetParams::PlanetaryReducer(ref mut pr) = st.params {
                        pr.full_scale_100k = !pr.full_scale_100k;
                        st.request_rebuild(true);
                    }
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .fill_width(),
            );
            sections.push(
                button("Open Machine Co-Simulator")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::MACHINE)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                        {
                            let mut st = state.borrow_mut();
                            if !st.has_machine_sim() {
                                st.init_machine_sim();
                            }
                            st.machine_playing = true;
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
        }
        PresetParams::StewartWorkstation(p) => {
            let is_full = p.full_scale_20nm;
            sections.push(param_number_row(
                "Carousel pockets",
                "workstation-pockets",
                &ui.num_cnt_n,
                4.0,
                8.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartWorkstation(ref mut ws) = st.params {
                        ws.carousel_pockets = (v.round() as u32).clamp(4, 8);
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(
                button(if is_full {
                    "Switch to Interactive (~28k)"
                } else {
                    "Full 20 nm Scale (177k Atoms)"
                })
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    if let PresetParams::StewartWorkstation(ref mut ws) = st.params {
                        ws.full_scale_20nm = !ws.full_scale_20nm;
                        st.request_rebuild(true);
                    }
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .fill_width(),
            );
            sections.push(
                button("Open Machine Co-Simulator")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::MACHINE)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                        {
                            let mut st = state.borrow_mut();
                            if !st.has_machine_sim() {
                                st.init_machine_sim();
                            }
                            st.machine_playing = true;
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
        }
        PresetParams::Pdk0Interlock(_) => {
            sections.push(param_length_row(
                "Rod width",
                "pdk0-width",
                &ui.num_outer_r,
                7.0,
                14.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                        p.rod_width_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Rod length",
                "pdk0-length",
                &ui.num_length,
                24.0,
                48.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                        p.rod_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Resting gap",
                "pdk0-gap",
                &ui.num_bore_r,
                2.8,
                4.8,
                0.1,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk0Interlock(ref mut p) = st.params {
                        p.initial_gap_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
        }
        PresetParams::Pdk1Rotary(_) => {
            sections.push(param_length_row(
                "Balance arm",
                "pdk1-arm",
                &ui.num_outer_r,
                15.0,
                26.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                        p.arm_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Pivot bore",
                "pdk1-bore",
                &ui.num_bore_r,
                7.8,
                12.0,
                0.2,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                        p.bore_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Pivot CNT (n, n)",
                "pdk1-cnt",
                &ui.num_cnt_n,
                5.0,
                8.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::Pdk1Rotary(ref mut p) = st.params {
                        p.pivot_cnt_n = v.round().clamp(5.0, 8.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
        }
        PresetParams::FlexureHinge(_) => {
            sections.push(param_length_row(
                "Blade length",
                "flex-len",
                &ui.num_outer_r,
                10.0,
                24.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::FlexureHinge(ref mut p) = st.params {
                        p.blade_length_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Blade thickness",
                "flex-thick",
                &ui.num_bore_r,
                4.0,
                8.5,
                0.2,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::FlexureHinge(ref mut p) = st.params {
                        p.blade_thickness_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Hinge depth",
                "flex-depth",
                &ui.num_length,
                8.0,
                18.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::FlexureHinge(ref mut p) = st.params {
                        p.depth_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Tip bend",
                "flex-bend",
                &ui.num_cnt_n,
                -2.5,
                2.5,
                0.2,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::FlexureHinge(ref mut p) = st.params {
                        p.tip_deflection_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
        }
        PresetParams::InvoluteGear(_) => {
            sections.push(param_length_row(
                "Pitch radius",
                "gear-pitch",
                &ui.num_outer_r,
                11.0,
                20.0,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::InvoluteGear(ref mut p) = st.params {
                        p.pitch_radius_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "Tooth count",
                "gear-teeth",
                &ui.num_cnt_n,
                6.0,
                12.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::InvoluteGear(ref mut p) = st.params {
                        p.tooth_count = v.round().clamp(6.0, 12.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Face width",
                "gear-width",
                &ui.num_length,
                7.2,
                14.4,
                0.5,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::InvoluteGear(ref mut p) = st.params {
                        p.face_width_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
        }
        PresetParams::OrthogonalGears(_) => {
            sections.push(param_number_row(
                "Tooth count",
                "ortho-teeth",
                &ui.num_cnt_n,
                6.0,
                10.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                        p.tooth_count = v.round().clamp(6.0, 10.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Face width",
                "ortho-width",
                &ui.num_length,
                6.4,
                10.0,
                0.4,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                        p.face_width_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_number_row(
                "CNT bearing index (n,n)",
                "ortho-cnt",
                &ui.num_bore_r,
                10.0,
                16.0,
                1.0,
                clone!([state, ui], move |v| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::OrthogonalGears(ref mut p) = st.params {
                        p.bearing_cnt_n = v.round().clamp(10.0, 16.0) as u32;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(
                button("Open Machine Co-Simulator")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::MACHINE)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
                        {
                            let mut st = state.borrow_mut();
                            if !st.has_machine_sim() {
                                st.init_machine_sim();
                            }
                            st.machine_playing = true;
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
            let atom_count = state.borrow().assembly.atoms.len();
            let over_budget = atom_count > crate::worker::MAX_GPU_MD_ATOMS;
            let md_tip = if is_busy {
                "Wait for the active background physics job to finish\nbefore running Full-Atom MD."
                    .to_string()
            } else if over_budget {
                format!(
                    "Full-Atom MD supports up to {} atoms (current: {})\nExport to LAMMPS for batch MD.",
                    format_count(crate::worker::MAX_GPU_MD_ATOMS),
                    format_count(atom_count),
                )
            } else {
                "Driven Full-Atom MD (3.2 ps GPU verification)\nDrives primary gear shafts while the follower spins from atomic contact, then opens Trajectory."
                            .to_string()
            };
            sections.push(
                Tooltip::new(md_tip)
                    .trigger(
                        button("Run Driven Full-Atom MD")
                            .variant(ButtonVariant::Secondary)
                            .icon(icons::THERMOMETER)
                            .disabled(is_busy || over_budget)
                            .on_click(clone!([state, ui], move || {
                                state.borrow_mut().request_driven_md();
                                ui.bump_scene();
                            }))
                            .build()
                            .key("inspector-driven-md-btn")
                            .fill_width(),
                    )
                    .build(),
            );
        }
        PresetParams::ConcaveChannel(_) => {
            sections.push(param_length_row(
                "Channel span",
                "chan-span",
                &ui.num_outer_r,
                10.0,
                32.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::ConcaveChannel(ref mut p) = st.params {
                        p.span_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(param_length_row(
                "Channel depth",
                "chan-depth",
                &ui.num_length,
                7.0,
                28.0,
                1.0,
                unit,
                clone!([state, ui], move |val_a| {
                    let mut st = state.borrow_mut();
                    if let PresetParams::ConcaveChannel(ref mut p) = st.params {
                        p.depth_angstrom = val_a;
                        st.request_rebuild(false);
                    }
                    drop(st);
                    ui.bump_scene();
                }),
            ));
            sections.push(passivant_row(state, ui));
            sections.push(dimer_toggle_row(state, ui));
        }
        PresetParams::MillionAtomBenchmark => {
            sections.push(
                    label("Bulk cubic-diamond stress scene (>1,000,000 atoms) for viewport frame-rate verification.")
                        .caption()
                        .secondary()
                        .build(),
                );
        }
    }

    sections
}

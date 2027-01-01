//! M5b Multiscale Reactive Sub-Box Coupling bottom drawer tab (`LAMMPS AIREBO` + pluggable
//! localhost MLIP HTTP/JSON adapter + M4 `6×6` stiffness-tensor boundary spring calibration).

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{ReactiveArmScale, ReactiveScenario};
use eutactic_phys::{
    LammpsPotential, ReactiveBackendKind, ReactiveDriveProtocol, export_reactive_subbox_lammps_deck,
};
use lumina::{AlignItems, JustifyContent, Overflow, Space, View, clone};
use lumina_ui::layout::{columns, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, scroll_view, select_with_state,
    text_input, with_control_size,
};

use crate::icons;
use crate::platform_io;
use crate::renderer::{RenderStyle, ViewportLens};
use crate::state::{WorkbenchState, WorkbenchUi};

const SCENARIO_OPTIONS: &[&str] = &[
    ReactiveScenario::C2Deposition.display_name(),
    ReactiveScenario::HAbstraction.display_name(),
    ReactiveScenario::CarvedStewartTip.display_name(),
    "Carve Active Assembly",
];

const ARM_SCALE_OPTIONS: &[&str] = &[
    ReactiveArmScale::Interactive12nm.display_name(),
    ReactiveArmScale::Full20nm.display_name(),
];

const BACKEND_OPTIONS: &[&str] = &[
    ReactiveBackendKind::NeuralMechanosynth.display_name(),
    ReactiveBackendKind::LammpsAirebo.display_name(),
    ReactiveBackendKind::MlipHttp.display_name(),
    ReactiveBackendKind::ExportOnly.display_name(),
];

fn idx_to_scenario(idx: usize) -> Option<ReactiveScenario> {
    match idx {
        0 => Some(ReactiveScenario::C2Deposition),
        1 => Some(ReactiveScenario::HAbstraction),
        2 => Some(ReactiveScenario::CarvedStewartTip),
        _ => None,
    }
}

/// Builds the **Reactive Sub-Box** tab body inside the bottom analysis drawer.
pub fn build_reactive_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (subbox_opt, cal_opt, report_opt, backend, busy_label, is_coupling_lens, unit) = {
        let st = state.borrow();
        (
            st.active_subbox.clone(),
            st.subbox_calibration.clone(),
            st.reactive_report.clone(),
            st.reactive_backend,
            st.worker.busy_label(),
            st.view.lens == ViewportLens::SubboxCoupling,
            st.length_unit,
        )
    };
    let is_busy = busy_label.is_some();

    let controls = with_control_size(ControlSize::Small, || {
        let scen_picker = select_with_state(SCENARIO_OPTIONS, &ui.reactive_scenario_select)
            .label("Reactive scenario")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let mut st = state.borrow_mut();
                st.reactive_scenario = idx_to_scenario(idx);
                drop(st);
                ui.bump_scene();
            }))
            .build();

        let arm_picker = select_with_state(ARM_SCALE_OPTIONS, &ui.reactive_arm_select)
            .label("Manipulator arm stiffness")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let mut st = state.borrow_mut();
                st.reactive_arm_scale = ReactiveArmScale::from_index(idx);
                if let Some(ref sb) = st.active_subbox {
                    let mech = st.reactive_arm_scale.mechanics_report();
                    st.subbox_calibration = Some(
                        eutactic_phys::BoundarySpringCalibration::from_stiffness_6x6(
                            sb,
                            mech.stiffness_6x6,
                        ),
                    );
                }
                drop(st);
                ui.bump_scene();
            }))
            .build();

        let backend_picker = select_with_state(BACKEND_OPTIONS, &ui.reactive_backend_select)
            .label("Reactive force backend")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let mut st = state.borrow_mut();
                st.reactive_backend = ReactiveBackendKind::from_index(idx);
                drop(st);
                ui.bump_scene();
            }))
            .build();

        let has_subbox = subbox_opt.is_some();
        let carve_btn = Tooltip::new(if has_subbox {
            "Re-carve the local reactive sub-box around the active site"
        } else {
            "Carve a calibrated local reactive sub-box around the active site (required before running)"
        })
        .trigger(
            button(if has_subbox {
                "Re-Carve Sub-Box"
            } else {
                "Carve Sub-Box"
            })
            .variant(if has_subbox {
                ButtonVariant::Ghost
            } else {
                ButtonVariant::Primary
            })
            .icon(icons::SLICE)
            .disabled(is_busy)
            .on_click(clone!([state, ui], move || {
                state.borrow_mut().request_carve_subbox();
                ui.bump_scene();
            }))
            .build(),
        )
        .build();

        let run_label = if is_busy {
            busy_label.unwrap_or("Running…")
        } else if backend == ReactiveBackendKind::ExportOnly {
            "Export Deck…"
        } else {
            "Run Reactive Coupling"
        };

        let run_btn = Tooltip::new(if !has_subbox {
            "Carve a sub-box first before running reactive coupling or exporting a deck"
        } else if backend == ReactiveBackendKind::ExportOnly {
            "Export calibrated reactive sub-box LAMMPS deck"
        } else {
            "Run multiscale reactive coupling on the carved sub-box"
        })
        .trigger(
            button(run_label)
                .variant(if has_subbox {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .icon(if backend == ReactiveBackendKind::ExportOnly {
                    icons::EXPORT
                } else {
                    icons::REACTIVE
                })
                .disabled(is_busy || !has_subbox)
                .on_click(clone!([state, ui], move || {
                    let (sb_opt, cal_opt, cur_backend) = {
                        let st = state.borrow();
                        (
                            st.active_subbox.clone(),
                            st.subbox_calibration.clone(),
                            st.reactive_backend,
                        )
                    };
                    let Some(sb) = sb_opt else {
                        return;
                    };
                    if cur_backend == ReactiveBackendKind::ExportOnly {
                        let cal = cal_opt.unwrap_or_else(|| {
                            let mech = state.borrow().reactive_arm_scale.mechanics_report();
                            eutactic_phys::BoundarySpringCalibration::from_stiffness_6x6(
                                &sb,
                                mech.stiffness_6x6,
                            )
                        });
                        match export_reactive_subbox_lammps_deck(
                            &sb,
                            &cal,
                            &ReactiveDriveProtocol::default(),
                            LammpsPotential::Airebo,
                            None,
                        ) {
                            Ok(deck) => {
                                let ui = ui.clone();
                                platform_io::save_reactive_lammps_deck(
                                    deck,
                                    move |res| match res {
                                        Ok(Some(dest)) => {
                                            let _ = ui.toasts.success(format!(
                                            "Exported calibrated reactive sub-box deck to {dest}."
                                        ));
                                        }
                                        Ok(None) => {}
                                        Err(err) => {
                                            let _ = ui.toasts.error(err);
                                        }
                                    },
                                );
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err.to_string());
                            }
                        }
                        return;
                    }
                    state.borrow_mut().request_reactive_run();
                    ui.bump_scene();
                }))
                .build(),
        )
        .build();

        let lens_btn = Tooltip::new(if is_coupling_lens {
            "Return to Element (CPK) viewport coloring"
        } else {
            "Highlight quantum/reactive sub-box coupling zones in the 3D viewport"
        })
        .trigger(
            button(if is_coupling_lens {
                "Coupling Lens Active"
            } else {
                "Coupling Lens"
            })
            .variant(ButtonVariant::Ghost)
            .active(is_coupling_lens)
            .on_click(clone!([state, ui], move || {
                let target_idx = if is_coupling_lens {
                    ViewportLens::ElementCpk as usize
                } else {
                    ViewportLens::SubboxCoupling as usize
                };
                ui.lens_select.selected_signal().set(Some(target_idx));
                ui.select_lens(target_idx, &state);
            }))
            .build(),
        )
        .build();

        let bar = hstack([
            scen_picker.no_shrink(),
            arm_picker.no_shrink(),
            backend_picker.no_shrink(),
            carve_btn.no_shrink(),
            run_btn.no_shrink(),
            lens_btn.no_shrink(),
            spacer().build(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
        .build()
        .fill_width()
        .no_shrink();

        let mut control_rows: Vec<View> = vec![bar];
        if backend == ReactiveBackendKind::NeuralMechanosynth {
            control_rows.push(
                hstack([
                    label("Offline ZBL+ACE reactive neural specialist (C, H, Ge · 171 KB · works in browser/offline). Switch backend to LAMMPS or MLIP Server to opt out.")
                        .caption()
                        .secondary()
                        .wrap()
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                ])
                .padding_edges(Space::Px(0.0), Space::Md, Space::Xs, Space::Md)
                .build()
                .fill_width()
                .no_shrink(),
            );
        }
        if backend == ReactiveBackendKind::MlipHttp {
            let url_box = text_input(&ui.mlip_url_state)
                .label("MLIP endpoint URL")
                .placeholder("http://127.0.0.1:8765/evaluate")
                .on_change(clone!([state], move |val| {
                    state.borrow_mut().mlip_endpoint_url = val.to_string();
                }))
                .build()
                .with_style(|s| s.width(260.0).flex_shrink(0.0));
            control_rows.push(
                hstack([
                    label("MLIP endpoint")
                        .caption()
                        .secondary()
                        .build()
                        .no_shrink(),
                    url_box,
                    spacer().build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Px(0.0), Space::Md, Space::Xs, Space::Md)
                .build()
                .fill_width()
                .no_shrink(),
            );
        }

        vstack(control_rows)
            .gap(Space::Px(0.0))
            .align(AlignItems::Stretch)
            .build()
            .fill_width()
            .no_shrink()
    });

    let body = if let (Some(sb), Some(cal)) = (subbox_opt, cal_opt) {
        let comp_card = vstack([
            label("ACTIVE SUB-BOX BOUNDARY")
                .caption()
                .secondary()
                .build(),
            label(format!(
                "{} atoms ({} active · {} spring-coupled · {} fixed · {} H-caps)",
                sb.assembly.atoms.len(),
                sb.active_count,
                sb.spring_coupled_count,
                sb.boundary_fixed_count,
                sb.cap_hydrogen_count
            ))
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
            label(format!(
                "Severed covalent bonds capped: {} · Anchor ref ({}, {}, {})",
                sb.severed_bonds_capped,
                unit.format_angstrom(cal.anchor_reference_angstrom.x),
                unit.format_angstrom(cal.anchor_reference_angstrom.y),
                unit.format_angstrom(cal.anchor_reference_angstrom.z)
            ))
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex(1.0)
                .min_width(0.0)
                .background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(lumina::Radius::Sm)
        });

        let spring_card = vstack([
            label("HEXAPOD 6×6 STIFFNESS-TENSOR SPRINGS")
                .caption()
                .secondary()
                .build(),
            label(format!(
                "Target K (X/Y/Z): {:.1} / {:.1} / {:.1} N/m",
                cal.target_k_xyz_npm[0], cal.target_k_xyz_npm[1], cal.target_k_xyz_npm[2]
            ))
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
            label(format!(
                "Per-atom ({} shank atoms): {:.4} / {:.4} / {:.4} eV/Å²",
                cal.coupled_atom_count,
                cal.per_atom_k_xyz_ev_a2[0],
                cal.per_atom_k_xyz_ev_a2[1],
                cal.per_atom_k_xyz_ev_a2[2]
            ))
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        ])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .with_style(move |s| {
            s.flex(1.0)
                .min_width(0.0)
                .background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(lumina::Radius::Sm)
        });

        let run_card = if let Some(rep) = report_opt {
            let n_formed = rep.bonds_formed_final.len();
            let n_broken = rep.bonds_broken_final.len();
            let bond_badge = badge(format!(
                "+{n_formed} formed · -{n_broken} broken ({} -> {})",
                rep.initial_bond_count, rep.final_bond_count
            ))
            .variant(if n_formed > 0 || n_broken > 0 {
                BadgeVariant::Success
            } else {
                BadgeVariant::Default
            })
            .build();

            let play_btn = with_control_size(ControlSize::Small, || {
                button("Play Trajectory")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::PLAY)
                    .on_click(clone!([state, ui], move || {
                        ui.style_select.selected_signal().set(Some(1));
                        ui.drawer_tab.set(2);
                        {
                            let mut st = state.borrow_mut();
                            st.view.render_style = RenderStyle::BallAndStick;
                            st.dynamic_bonds_enabled = true;
                            st.traj_frame = 0;
                            st.traj_playing = true;
                            st.last_traj_tick = web_time::Instant::now();
                            st.apply_trajectory_frame(0);
                        }
                        ui.bump_scene();
                    }))
                    .build()
            });

            let energy_txt = match (rep.initial_energy_ev, rep.final_energy_ev) {
                (Some(e0), Some(e1)) => format!(
                    "Peak F {:.2} nN · ΔE = {:.2} eV · {} frames",
                    rep.peak_tip_force_nn,
                    e1 - e0,
                    rep.trajectory.frames.len()
                ),
                _ => format!(
                    "Peak F {:.2} nN · {} frames",
                    rep.peak_tip_force_nn,
                    rep.trajectory.frames.len()
                ),
            };

            let mut run_items = vec![
                hstack([
                    label(format!("REACTIVE RUN ({})", rep.model_name))
                        .caption()
                        .secondary()
                        .build(),
                    spacer().build(),
                    play_btn,
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
                bond_badge,
                label(energy_txt)
                    .caption()
                    .secondary()
                    .monospace()
                    .tabular_nums()
                    .build(),
            ];
            if let Some(warn) = rep.ood_report.as_ref().and_then(|o| o.warning.as_deref()) {
                run_items.push(
                    hstack([
                        badge("Outside Trained Manifold")
                            .variant(BadgeVariant::Warning)
                            .build()
                            .no_shrink(),
                        label(warn).caption().build(),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );
            }
            vstack(run_items)
                .gap(Space::Xs)
                .padding(Space::Sm)
                .build()
                .with_style(move |s| {
                    s.flex(1.0)
                        .min_width(0.0)
                        .background(tc.surface_elevated)
                        .border(1.0, tc.border)
                        .corner_radius(lumina::Radius::Sm)
                })
        } else {
            vstack([
                label("REACTIVE SOLVER READY")
                    .caption()
                    .secondary()
                    .build(),
                label("Click Run Reactive Coupling to drive the 3-stage approach, dwell, and retract sweep.")
                    .caption()
                    .build(),
                label("Dynamic per-frame covalent bonds will highlight newly formed bonds in emerald.")
                    .caption()
                    .secondary()
                    .build(),
            ])
            .gap(Space::Xs)
            .padding(Space::Sm)
            .build()
            .with_style(move |s| {
                s.flex(1.0)
                    .min_width(0.0)
                    .background(tc.surface_elevated)
                    .border(1.0, tc.border)
                    .corner_radius(lumina::Radius::Sm)
            })
        };

        let summary_row = columns([comp_card, spring_card, run_card])
            .gap(Space::Sm)
            .build()
            .key("reactive-summary-row")
            .with_style(|s| {
                s.flex_grow(1.0).min_width(0.0).padding_edges(
                    Space::Xs,
                    Space::Md,
                    Space::Sm,
                    Space::Md,
                )
            })
            .fill_width();

        let scroller = scroll_view(summary_row)
            .controller(&ui.reactive_scroll)
            .key_prefix("reactive-scroll")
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
    } else {
        View::new()
            .key("reactive-empty-hint")
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .padding(Space::Md)
            })
            .child(
                label(
                    "Click Carve Sub-Box to build a calibrated ~300–1,500 atom tool-tip + workpiece sub-box coupled to the hexapod arm's 6×6 stiffness tensor, then run live in local LAMMPS AIREBO or a localhost MLIP server.",
                )
                .caption()
                .secondary()
                .build(),
            )
    };

    vstack([controls, body])
        .gap(Space::Px(0.0))
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
}

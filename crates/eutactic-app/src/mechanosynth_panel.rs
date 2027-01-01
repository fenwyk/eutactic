//! M10 Interactive Build / Place (Mechanosynthesis) bottom drawer tab:
//! click a surface site, preview its 5-axis approach cone and arm thermal jitter, run a live
//! reactive stroke (LAMMPS REBO-2 or localhost MLIP), inspect emerald formed / amber transition
//! bonds, and transactionally commit the grown atoms into the live 3D assembly.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::PresetKind;
use eutactic_core::{DfmSiteStatus, MechanosyntheticVerdict, TooltipKind};
use eutactic_phys::ReactiveBackendKind;
use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::layout::{columns, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, scroll_view, select_with_state,
    text_input, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

const OP_OPTIONS: &[&str] = &[
    "Hydrogen Abstraction",
    "C2 Dimer Deposition",
    "Hydrogen Passivation",
];

const STIFFNESS_OPTIONS: &[&str] = &[
    "12 nm Hexapod (1.0×)",
    "20 nm Hexapod (0.35×)",
    "Degraded Arm (0.002×)",
];

const BACKEND_OPTIONS: &[&str] = &[
    ReactiveBackendKind::NeuralMechanosynth.display_name(),
    "LAMMPS REBO-2 (Local)",
    "Localhost MLIP Server",
];

/// Builds the **Build / Place** mechanosynthesis tab body inside the bottom analysis drawer.
pub fn build_mechanosynth_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (
        active_asm_name,
        rack,
        active_tooltip,
        busy_label,
        target_res,
        approach_cone,
        sigmas_pm,
        stiffness_scale,
        report_opt,
        preview_active,
        traj_playing,
        history,
        selected_atom,
        backend,
    ) = {
        let st = state.borrow();
        let cfg = st.mechanosynth_config();
        (
            st.mechanosynth_parent_assembly().name.clone(),
            st.tooltip_rack.clone(),
            st.mechanosynth_active_tooltip(),
            st.worker.busy_label(),
            st.resolve_selected_mechanosynth_op(),
            st.preview_selected_approach_cone(),
            cfg.thermal_sigma_xyz_pm(),
            cfg.stiffness_scale,
            st.mechanosynth_report.clone(),
            st.mechanosynth_preview_parent.is_some(),
            st.traj_playing,
            st.mechanosynth_history.clone(),
            st.view.selected_atom,
            st.mechanosynth_backend,
        )
    };
    let is_busy = busy_label.is_some();
    let active_spent = !rack.is_loaded(active_tooltip);
    let can_commit = report_opt
        .as_ref()
        .is_some_and(|r| r.outcome.verdict.is_success());

    let controls = with_control_size(ControlSize::Small, || {
        let op_picker = select_with_state(OP_OPTIONS, &ui.mechanosynth_op_select)
            .label("Mechanosynthesis operation")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                state.borrow_mut().mechanosynth_op_idx = idx;
                ui.bump_scene();
            }))
            .build();

        let stiff_picker = select_with_state(STIFFNESS_OPTIONS, &ui.mechanosynth_stiffness_select)
            .label("Manipulator stiffness")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                state.borrow_mut().mechanosynth_stiffness_idx = idx;
                ui.bump_scene();
            }))
            .build();

        let backend_picker = select_with_state(BACKEND_OPTIONS, &ui.mechanosynth_backend_select)
            .label("Reactive force backend")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                state.borrow_mut().mechanosynth_backend = ReactiveBackendKind::from_live_index(idx);
                ui.bump_scene();
            }))
            .build();

        let auto_pick_btn = Tooltip::new(
            "Automatically pick the clearest surface atom for the selected tooltip operation",
        )
        .trigger(
            button("Auto-Pick Best Site")
                .variant(if target_res.is_err() && !active_spent && !preview_active {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Ghost
                })
                .icon(icons::CROSSHAIR)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let res = state.borrow_mut().auto_pick_next_mechanosynth_site();
                    match res {
                        Ok((op_idx, atom_idx)) => {
                            ui.mechanosynth_op_select
                                .selected_signal()
                                .set(Some(op_idx));
                            let _ = ui.toasts.info(format!(
                                "Selected {} target at atom #{} (3D approach cone active).",
                                OP_OPTIONS.get(op_idx).copied().unwrap_or("surface"),
                                atom_idx + 1,
                            ));
                        }
                        Err(msg) => {
                            let _ = ui.toasts.error(msg);
                        }
                    }
                    ui.bump_scene();
                }))
                .build()
                .key("mechanosynth-auto-pick-btn"),
        )
        .build();

        let run_label = if is_busy {
            busy_label.unwrap_or("Running…")
        } else {
            "Run Live Stroke"
        };
        let run_tip = if active_spent {
            "Recharge the active tooltip at the feedstock station before running another stroke"
        } else if target_res.is_err() {
            "Click a surface atom in the 3D viewport (or press Auto-Pick Best Site) first"
        } else {
            "Execute a live reactive tooltip stroke on the selected surface site"
        };
        let run_btn = Tooltip::new(run_tip)
            .trigger(
                button(run_label)
                    .variant(if active_spent || preview_active || target_res.is_err() {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Primary
                    })
                    .icon(icons::ATOM_PLACE)
                    .disabled(is_busy || active_spent || target_res.is_err())
                    .on_click(clone!([state, ui], move || {
                        let res = state.borrow_mut().request_mechanosynth_stroke();
                        if let Err(msg) = res {
                            let _ = ui.toasts.error(msg);
                        }
                        ui.bump_scene();
                    }))
                    .build(),
            )
            .build();

        let mut items: Vec<View> = vec![
            op_picker.no_shrink(),
            stiff_picker.no_shrink(),
            backend_picker.no_shrink(),
            auto_pick_btn.no_shrink(),
            run_btn.no_shrink(),
        ];

        if active_spent {
            let recharge_btn = button("Recharge Tooltip")
                .variant(ButtonVariant::Primary)
                .icon(icons::RECHARGE)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let name = state.borrow_mut().recharge_active_tooltip();
                    let _ = ui
                        .toasts
                        .success(format!("{name} recharged at feedstock station."));
                    ui.bump_scene();
                }))
                .build();
            items.push(recharge_btn.no_shrink());
        }

        if preview_active {
            let commit_btn = button("Commit to Assembly")
                .variant(ButtonVariant::Primary)
                .icon(icons::CHECK_CIRCLE)
                .disabled(is_busy || !can_commit)
                .on_click(clone!([state, ui], move || {
                    let res = state.borrow_mut().commit_mechanosynth_stroke();
                    match res {
                        Ok(desc) => {
                            let _ = ui.toasts.success(desc);
                        }
                        Err(msg) => {
                            let _ = ui.toasts.error(msg);
                        }
                    }
                    ui.bump_scene();
                }))
                .build();
            let play_btn = button(if traj_playing { "Pause" } else { "Replay" })
                .variant(ButtonVariant::Ghost)
                .icon(if traj_playing {
                    icons::PAUSE
                } else {
                    icons::PLAY
                })
                .on_click(clone!([state, ui], move || {
                    let mut st = state.borrow_mut();
                    st.traj_playing = !st.traj_playing;
                    if st.traj_playing
                        && let Some(ref traj) = st.trajectory
                        && st.traj_frame + 1 >= traj.frames.len()
                    {
                        st.traj_frame = 0;
                        st.apply_trajectory_frame(0);
                    }
                    drop(st);
                    ui.bump_scene();
                }))
                .build();
            let discard_btn = button("Discard")
                .variant(ButtonVariant::Ghost)
                .icon(icons::CLOSE)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().discard_mechanosynth_preview();
                    let _ = ui
                        .toasts
                        .info("Discarded stroke preview; restored parent assembly.");
                    ui.bump_scene();
                }))
                .build();
            items.push(commit_btn.no_shrink());
            items.push(play_btn.no_shrink());
            items.push(discard_btn.no_shrink());
        } else {
            items.push(spacer().build());
            let load_seed_btn = button("Load Seed Example")
                .variant(ButtonVariant::Ghost)
                .icon(icons::EMBLEM)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let idx = PresetKind::ALL
                        .iter()
                        .position(|&k| k == PresetKind::Diamond100Seed)
                        .unwrap_or(0);
                    ui.preset_select.selected_signal().set(Some(idx));
                    ui.select_preset_without_mode_override(PresetKind::Diamond100Seed, &state);
                }))
                .build()
                .key("mechanosynth-load-seed-btn");
            items.push(load_seed_btn.no_shrink());
        }

        let mut control_rows: Vec<View> = vec![
            hstack(items)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
                .build()
                .key("mechanosynth-controls-bar")
                .no_shrink(),
        ];
        if backend == ReactiveBackendKind::NeuralMechanosynth {
            control_rows.push(
                hstack([
                    label("Offline ZBL+ACE reactive neural specialist (C, H, Ge · 171 KB · Hybrid-DFT wB97M-D3 teacher · live DCB6Ge & GeH3 tips). Exact bond-graph & DRC checks still gate every commit; switch to LAMMPS or MLIP Server to opt out.")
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
                .key("mechanosynth-mlip-url-input")
                .with_style(|s| s.width(260.0));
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

    // Card 1: Target site validation + 5-axis approach cone + arm thermal jitter
    let (site_badge_text, site_badge_var, site_detail) = match &target_res {
        Ok(op) => (
            "Site Ready".to_string(),
            BadgeVariant::Success,
            format!(
                "{} targeting atom #{}",
                op.display_name(),
                selected_atom.unwrap_or(0) + 1
            ),
        ),
        Err(msg) => (
            "Select Site".to_string(),
            BadgeVariant::Warning,
            msg.clone(),
        ),
    };
    let (cone_text, cone_var) = match &approach_cone {
        Some(cone) => {
            let pct = cone.accessibility_fraction * 100.0;
            let var = match cone.status {
                DfmSiteStatus::Clear => BadgeVariant::Success,
                DfmSiteStatus::Tight => BadgeVariant::Warning,
                DfmSiteStatus::Blocked => BadgeVariant::Error,
                DfmSiteStatus::Interior => BadgeVariant::Default,
            };
            (
                format!(
                    "5-Axis Cone: {} ({pct:.0}% clear)",
                    cone.status.display_name()
                ),
                var,
            )
        }
        None => (
            "5-Axis Cone: No site selected".to_string(),
            BadgeVariant::Default,
        ),
    };
    let site_card = vstack([
        hstack([
            label(format!("Target Site · {active_asm_name}"))
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(site_badge_text)
                .variant(site_badge_var)
                .build()
                .no_shrink(),
        ])
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        label(site_detail).caption().build(),
        hstack([badge(cone_text).variant(cone_var).build().no_shrink()])
            .align(AlignItems::Center)
            .build(),
        label(format!(
            "300 K Jitter ({stiffness_scale:.3}×): {:.1} / {:.1} / {:.1} pm",
            sigmas_pm[0], sigmas_pm[1], sigmas_pm[2]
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
    .key("mechanosynth-site-card")
    .with_style(move |s| {
        s.flex_grow(1.0)
            .min_width(220.0)
            .background(tc.surface_elevated)
            .corner_radius(lumina::Radius::Sm)
            .border(1.0, tc.border)
    });

    // Card 2: Tooltip rack state & counters
    let rack_rows: Vec<View> = TooltipKind::ALL
        .iter()
        .map(|&kind| {
            let loaded = rack.is_loaded(kind);
            hstack([
                label(kind.display_name()).caption().build(),
                spacer().build(),
                badge(if loaded { "Loaded" } else { "Spent" })
                    .variant(if loaded {
                        BadgeVariant::Success
                    } else {
                        BadgeVariant::Warning
                    })
                    .build()
                    .no_shrink(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width()
        })
        .collect();
    let mut rack_children = vec![
        hstack([
            label("Tooltip Rack")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            label(format!(
                "{} committed · {} recharges",
                rack.strokes_committed, rack.recharges_completed
            ))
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
    ];
    rack_children.extend(rack_rows);
    let rack_card = vstack(rack_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("mechanosynth-rack-card")
        .with_style(move |s| {
            s.flex_grow(1.0)
                .min_width(250.0)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    // Card 3: Latest reactive stroke verdict, bond telemetry & history
    let outcome_children: Vec<View> = if let Some(ref rep) = report_opt {
        let v_var = match rep.outcome.verdict {
            MechanosyntheticVerdict::TransferSucceeded => BadgeVariant::Success,
            MechanosyntheticVerdict::TransferFailed => BadgeVariant::Warning,
            MechanosyntheticVerdict::SideReaction | MechanosyntheticVerdict::TipDamaged => {
                BadgeVariant::Error
            }
        };
        let mut items = vec![
            hstack([
                label("Reactive Stroke Verdict").caption().secondary().build(),
                spacer().build(),
                badge(rep.outcome.verdict.display_name())
                    .variant(v_var)
                    .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            label(&rep.outcome.explanation).caption().build(),
            label(format!(
                "Peak Tip Force {:.2} nN · +{} formed / -{} broken · {} frames (emerald = formed, amber = stretched)",
                rep.reactive.peak_tip_force_nn,
                rep.reactive.bonds_formed_final.len(),
                rep.reactive.bonds_broken_final.len(),
                rep.reactive.trajectory.frames.len()
            ))
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        ];
        if let Some(warn) = rep
            .reactive
            .ood_report
            .as_ref()
            .and_then(|o| o.warning.as_deref())
        {
            items.push(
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
        items
    } else if let Some(last) = history.last() {
        vec![
            hstack([
                label("Commit Log").caption().secondary().build(),
                spacer().build(),
                badge(format!("{} committed", history.len()))
                    .variant(BadgeVariant::Success)
                    .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            label(last).caption().build(),
            label(
                match ui.actions.shortcut_display(crate::keybindings::EDIT_UNDO) {
                    Some(sc) => {
                        format!("Press {sc} at any time to undo the last committed stroke.")
                    }
                    None => {
                        "Use Edit → Undo at any time to undo the last committed stroke.".to_owned()
                    }
                },
            )
            .caption()
            .secondary()
            .build(),
        ]
    } else {
        vec![
            label("Live Covalent Placement").caption().secondary().build(),
            label(
                "Click a surface atom (or Auto-Pick Site) and run a live reactive stroke. Newly formed bonds highlight in emerald and transition states in amber before you commit.",
            )
            .caption()
            .secondary()
            .build(),
        ]
    };

    let outcome_card = vstack(outcome_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("mechanosynth-outcome-card")
        .with_style(move |s| {
            s.flex_grow(1.2)
                .min_width(240.0)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    let summary_row = columns([site_card, rack_card, outcome_card])
        .gap(Space::Sm)
        .build()
        .key("mechanosynth-summary-row")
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
        .controller(&ui.mechanosynth_scroll)
        .key_prefix("mechanosynth-scroll")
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

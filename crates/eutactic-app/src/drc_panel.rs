//! Collapsible bottom analysis drawer hosting **Atomic DRC** and **Kinematic PMF** tabs.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::DrcSeverity;
use lumina::{AlignItems, EventResult, Key, KeyEvent, Overflow, Role, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon_button, interactive_surface,
    scroll_view, with_control_size,
};

use crate::dfm_panel::build_dfm_tab_body;
use crate::factory_panel::build_factory_tab_body;
use crate::icons;
use crate::machine_panel::build_machine_tab_body;
use crate::mechanosynth_panel::build_mechanosynth_tab_body;
use crate::pmf_panel::build_pmf_tab_body;
use crate::reactive_panel::build_reactive_tab_body;
use crate::recipe_editor::build_recipe_editor_tab_body;
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi, format_count};
use crate::sweep_panel::build_design_sweep_tab_body;
use crate::traj_panel::build_trajectory_tab_body;

/// Builds the collapsible bottom dock (`Design`: 7-tab diagnostic/authoring strip; `Place` / `Simulate` / `Factory`: dedicated studio workflow dock).
pub fn build_drc_drawer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let mode = ui.workbench_mode.get();
    let active_tab = ui.drawer_tab.get();

    let (errors, warnings, build_ms, pass_stats, findings, swept_drc, can_check_env, is_busy, unit) = {
        let st = state.borrow();
        let can_env = st.clamped_mate_index().is_some()
            || st.trajectory.as_ref().is_some_and(|t| t.frames.len() >= 2);
        (
            st.drc.error_count,
            st.drc.warning_count,
            st.last_build_ms,
            st.passivation,
            st.drc.findings.clone(),
            st.swept_drc.clone(),
            can_env,
            st.worker.is_busy(),
            st.length_unit,
        )
    };

    let header = with_control_size(ControlSize::Small, || {
        let mut tab_items: Vec<View> = match mode {
            WorkbenchMode::Design => {
                let drc_tab = button("Atomic DRC")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::DRAWER)
                    .active(active_tab == 0)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(0)))
                    .build()
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 0);

                let pmf_tab = button("PMF")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::ACTIVITY)
                    .active(active_tab == 1)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(1)))
                    .build()
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 1);

                let traj_tab = button("Trajectory")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FILM)
                    .active(active_tab == 2)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(2)))
                    .build()
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 2);

                let dfm_tab = button("Atomic DFM")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::CROSSHAIR)
                    .active(active_tab == 3)
                    .on_click(clone!([state, ui], move || {
                        ui.drawer_tab.set(3);
                        let mut st = state.borrow_mut();
                        if st.dfm.is_none() && !st.worker.is_busy() {
                            st.request_dfm();
                        }
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 3);

                let reactive_tab = button("Reactive")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::REACTIVE)
                    .active(active_tab == 4)
                    .on_click(clone!([ui], move || {
                        ui.drawer_tab.set(4);
                        ui.bump_scene();
                    }))
                    .build()
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 4);

                let recipe_tab = button("Recipe Editor")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FILE_CODE)
                    .active(active_tab == 5)
                    .on_click(clone!([ui], move || {
                        if ui.drawer_height.get_untracked() < 260.0 {
                            ui.drawer_height.set(280.0);
                        }
                        ui.drawer_tab.set(5);
                    }))
                    .build()
                    .key("drawer-tab-recipe-editor")
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 5);

                let sweep_tab = button("Design Sweep")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::GAUGE)
                    .active(active_tab == 6)
                    .on_click(clone!([ui], move || {
                        if ui.drawer_height.get_untracked() < 260.0 {
                            ui.drawer_height.set(280.0);
                        }
                        ui.drawer_tab.set(6);
                    }))
                    .build()
                    .key("drawer-tab-design-sweep")
                    .role(Role::Tab)
                    .a11y_selected(active_tab == 6);

                let tab_strip = hstack([
                    drc_tab.no_shrink(),
                    pmf_tab.no_shrink(),
                    traj_tab.no_shrink(),
                    dfm_tab.no_shrink(),
                    reactive_tab.no_shrink(),
                    recipe_tab.no_shrink(),
                    sweep_tab.no_shrink(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .role(Role::TabList)
                .label("Analysis drawer tabs")
                .on_key_down(clone!([state, ui], move |ev: &KeyEvent| {
                    let Some(key) = ev.key() else {
                        return EventResult::Propagate;
                    };
                    let cur = ui.drawer_tab.get_untracked().min(6);
                    let next = match key {
                        Key::Right => (cur + 1) % 7,
                        Key::Left => (cur + 6) % 7,
                        Key::Home => 0,
                        Key::End => 6,
                        _ => return EventResult::Propagate,
                    };
                    if matches!(next, 5 | 6) && ui.drawer_height.get_untracked() < 260.0 {
                        ui.drawer_height.set(280.0);
                    }
                    ui.drawer_tab.set(next);
                    if next == 3 {
                        let mut st = state.borrow_mut();
                        if st.dfm.is_none() && !st.worker.is_busy() {
                            st.request_dfm();
                        }
                        drop(st);
                        ui.bump_scene();
                    }
                    EventResult::Consume
                }))
                .no_shrink();

                vec![tab_strip]
            }
            WorkbenchMode::Place => {
                let drc_jump =
                    Tooltip::new("Return to Design mode and open the Atomic DRC diagnostics tab")
                        .trigger(
                            button("Atomic DRC")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::DRAWER)
                                .on_click(clone!([state, ui], move || {
                                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                    ui.drawer_tab.set(0);
                                    ui.drawer_open.set(true);
                                }))
                                .build()
                                .no_shrink(),
                        )
                        .build()
                        .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::ATOM_PLACE)
                        .size(crate::theme::scaled_px(15.0))
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Build / Place")
                        .subheading()
                        .build()
                        .role(Role::Heading { level: 2 })
                        .label("Build / Place")
                        .no_shrink(),
                    label("Live Reactive Mechanosynthesis")
                        .caption()
                        .secondary()
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .key("drawer-tab-build-place")
                .no_shrink();
                vec![header_title, drc_jump]
            }
            WorkbenchMode::Simulate => {
                let drc_jump =
                    Tooltip::new("Return to Design mode and open the Atomic DRC diagnostics tab")
                        .trigger(
                            button("Atomic DRC")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::DRAWER)
                                .on_click(clone!([state, ui], move || {
                                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                    ui.drawer_tab.set(0);
                                    ui.drawer_open.set(true);
                                }))
                                .build()
                                .no_shrink(),
                        )
                        .build()
                        .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::MACHINE)
                        .size(crate::theme::scaled_px(15.0))
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Machine Sim")
                        .subheading()
                        .build()
                        .role(Role::Heading { level: 2 })
                        .label("Machine Sim")
                        .no_shrink(),
                    label("Coupled BAOAB Multibody Co-Simulator")
                        .caption()
                        .secondary()
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .key("drawer-tab-machine-sim")
                .no_shrink();
                vec![header_title, drc_jump]
            }
            WorkbenchMode::Factory => {
                let drc_jump =
                    Tooltip::new("Return to Design mode and open the Atomic DRC diagnostics tab")
                        .trigger(
                            button("Atomic DRC")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::DRAWER)
                                .on_click(clone!([state, ui], move || {
                                    ui.set_workbench_mode(WorkbenchMode::Design, &state);
                                    ui.drawer_tab.set(0);
                                    ui.drawer_open.set(true);
                                }))
                                .build()
                                .no_shrink(),
                        )
                        .build()
                        .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::FACTORY)
                        .size(crate::theme::scaled_px(15.0))
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Additive Nanofactory")
                        .subheading()
                        .build()
                        .role(Role::Heading { level: 2 })
                        .label("Additive Nanofactory")
                        .no_shrink(),
                    label("Atomic CAM & Live-Verified Motif Cache")
                        .caption()
                        .secondary()
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .key("drawer-tab-factory")
                .no_shrink();
                vec![header_title, drc_jump]
            }
        };

        let meta = format!("{:.0} ms", build_ms);

        tab_items.push(spacer().build());
        tab_items.push(
            label(&meta)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .no_shrink(),
        );
        tab_items.push(
            icon_button(icons::CLOSE, "Close bottom dock")
                .on_click(clone!([ui], move || ui.drawer_open.set(false)))
                .build()
                .no_shrink(),
        );

        hstack(tab_items)
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .no_shrink()
    });

    let body_view = if mode == WorkbenchMode::Place {
        build_mechanosynth_tab_body(state, ui)
    } else if mode == WorkbenchMode::Simulate {
        build_machine_tab_body(state, ui)
    } else if mode == WorkbenchMode::Factory {
        build_factory_tab_body(state, ui)
    } else if active_tab == 1 {
        build_pmf_tab_body(state, ui)
    } else if active_tab == 2 {
        build_trajectory_tab_body(state, ui)
    } else if active_tab == 3 {
        build_dfm_tab_body(state, ui)
    } else if active_tab == 4 {
        build_reactive_tab_body(state, ui)
    } else if active_tab == 5 {
        component(
            "eutactic-recipe-editor-body",
            clone!([state, ui], move || build_recipe_editor_tab_body(
                &state, &ui
            )),
        )
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
    } else if active_tab == 6 {
        build_design_sweep_tab_body(state, ui)
    } else {
        let mut rows: Vec<View> = Vec::new();
        if let Some(ref env) = swept_drc {
            let env_ok = env.is_clean();
            let gap_txt = env
                .worst_clearance_angstrom
                .map_or_else(|| "n/a".to_string(), |g| unit.format_angstrom(g));
            let env_banner = hstack([
                lumina_ui::widgets::icon(if env_ok {
                    icons::SHIELD_CHECK
                } else {
                    icons::ALERT_OCTAGON
                })
                .size(crate::theme::scaled_px(15.0))
                .color(if env_ok { tc.success } else { tc.error })
                .build()
                .no_shrink(),
                badge(if env_ok {
                    "Motion Envelope Clean".to_string()
                } else {
                    format!("{} Dynamic Clash(es)", env.error_count)
                })
                .variant(if env_ok {
                    BadgeVariant::Success
                } else {
                    BadgeVariant::Error
                })
                .build()
                .no_shrink(),
                label(format!(
                    "{} · min clearance {gap_txt}{}",
                    env.source_label,
                    env.worst_pose_label
                        .as_deref()
                        .map(|p| format!(" at {p}"))
                        .unwrap_or_default()
                ))
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .key("drc-swept-banner")
            .fill_width()
            .with_style(move |s| s.background(tc.surface_elevated));
            rows.push(env_banner);

            for (f_idx, sf) in env.findings.iter().take(6).enumerate() {
                let sev_color = match sf.severity {
                    DrcSeverity::Error => tc.error,
                    DrcSeverity::Warning => tc.warning,
                    DrcSeverity::Advisory => tc.text_secondary,
                };
                let sev_icon = match sf.severity {
                    DrcSeverity::Error => icons::ALERT_OCTAGON,
                    DrcSeverity::Warning => icons::ALERT_TRIANGLE,
                    DrcSeverity::Advisory => icons::CHECK_CIRCLE,
                };
                let finding_clone = sf.clone();
                let spoken = format!("Dynamic {}: {}", sf.severity.display_name(), sf.summary);
                let row_inner = hstack([
                    lumina_ui::widgets::icon(sev_icon)
                        .size(crate::theme::scaled_px(15.0))
                        .color(sev_color)
                        .build()
                        .no_shrink(),
                    label("Motion Envelope")
                        .caption()
                        .build()
                        .with_style(|s| s.width(148.0).flex_shrink(0.0)),
                    label(&sf.summary)
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    label(&sf.pose_label)
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(180.0).flex_shrink(0.0)),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
                .build()
                .fill_width();

                rows.push(
                    interactive_surface(row_inner)
                        .key(format!("swept-drc-row-{f_idx}"))
                        .role(Role::Button)
                        .label(spoken)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().jump_to_swept_finding(&finding_clone);
                            ui.bump_scene();
                        }))
                        .build(),
                );
            }
        }

        let show_all_warnings = ui.drc_show_all_warnings.get();
        if findings.is_empty() && swept_drc.as_ref().is_none_or(|e| e.findings.is_empty()) {
            rows.push(
                hstack([
                    lumina_ui::widgets::icon(icons::CHECK_CIRCLE)
                        .size(crate::theme::scaled_px(16.0))
                        .color(tc.success)
                        .build(),
                    label("All Atomic DRC checks passed with zero violations.")
                        .body()
                        .secondary()
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding(Space::Md)
                .build(),
            );
        } else {
            let mut sorted_findings = findings;
            sorted_findings.sort_by_key(|f| match f.severity {
                DrcSeverity::Error => 0u8,
                DrcSeverity::Warning => 1u8,
                DrcSeverity::Advisory => 2u8,
            });

            let mut error_findings: Vec<eutactic_core::DrcFinding> = Vec::new();
            let mut non_error_buckets: Vec<(
                DrcSeverity,
                eutactic_core::DrcRule,
                Vec<eutactic_core::DrcFinding>,
            )> = Vec::new();
            for finding in sorted_findings {
                if finding.severity == DrcSeverity::Error {
                    error_findings.push(finding);
                } else if let Some((_, _, bucket)) = non_error_buckets
                    .iter_mut()
                    .find(|(sev, rule, _)| *sev == finding.severity && *rule == finding.rule)
                {
                    bucket.push(finding);
                } else {
                    non_error_buckets.push((finding.severity, finding.rule, vec![finding]));
                }
            }

            let has_grouped_bucket = non_error_buckets.iter().any(|(_, _, b)| b.len() >= 4);
            let total_non_errors: usize = non_error_buckets.iter().map(|(_, _, b)| b.len()).sum();
            if show_all_warnings && has_grouped_bucket {
                let collapse_bar = with_control_size(ControlSize::Small, || {
                    hstack([
                        label(if total_non_errors > 200 {
                            format!(
                                "Showing first 200 of {} warnings & advisories",
                                format_count(total_non_errors)
                            )
                        } else {
                            format!(
                                "Showing all {} warnings & advisories",
                                format_count(total_non_errors)
                            )
                        })
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        button("Group repeated")
                            .variant(ButtonVariant::Ghost)
                            .on_click(clone!([ui], move || {
                                ui.drc_show_all_warnings.set(false);
                            }))
                            .build()
                            .key("drc-collapse-warnings-btn")
                            .no_shrink(),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
                    .build()
                    .fill_width()
                    .with_style(move |s| s.background(tc.surface_elevated))
                });
                rows.push(collapse_bar);
            }

            let mut row_idx = 0usize;
            let mut push_drc_row = |finding: &eutactic_core::DrcFinding,
                                    group_count: Option<usize>| {
                let sev_color = match finding.severity {
                    DrcSeverity::Error => tc.error,
                    DrcSeverity::Warning => tc.warning,
                    DrcSeverity::Advisory => tc.text_secondary,
                };
                let sev_icon = match finding.severity {
                    DrcSeverity::Error => icons::ALERT_OCTAGON,
                    DrcSeverity::Warning => icons::ALERT_TRIANGLE,
                    DrcSeverity::Advisory => icons::CHECK_CIRCLE,
                };
                let focus_pos = finding.focus_pos;
                let primary_atom = finding.primary_atom;
                let rule = finding.rule;
                let (fix_label, fix_tip) = match rule {
                    eutactic_core::DrcRule::DanglingValence
                    | eutactic_core::DrcRule::ColdWeldHazard => (
                        "Passivate",
                        "Cap dangling surface bonds on this part with Hydrogen to prevent cold-welding",
                    ),
                    eutactic_core::DrcRule::BondLengthStrain
                    | eutactic_core::DrcRule::BondAngleStrain
                    | eutactic_core::DrcRule::SmallRingStrain
                    | eutactic_core::DrcRule::IntraPartStericClash => (
                        "Relax",
                        "Run GPU FIRE energy minimization to settle strained bonds into equilibrium",
                    ),
                    eutactic_core::DrcRule::InterPartHardClash
                    | eutactic_core::DrcRule::InterPartHighDrag
                    | eutactic_core::DrcRule::SlidingClearanceLoose => (
                        "Move Clear",
                        "Select this part with the 3D Move gizmo so you can drag it into the 0.32–0.38 nm sliding band",
                    ),
                    eutactic_core::DrcRule::OverCoordinated => (
                        "Inspect",
                        "Focus the camera directly on this over-coordinated atom",
                    ),
                };
                let summary_text = if let Some(n) = group_count {
                    format!("{} findings · first: {}", format_count(n), finding.summary)
                } else {
                    finding.summary.clone()
                };
                let spoken = format!(
                    "{}: {}. {}",
                    finding.severity.display_name(),
                    summary_text,
                    finding.remediation
                );

                let fix_btn = with_control_size(ControlSize::Small, || {
                    Tooltip::new(fix_tip)
                        .trigger(
                            button(fix_label)
                                .variant(ButtonVariant::Secondary)
                                .on_click(clone!([state, ui], move || {
                                    let res =
                                        state.borrow_mut().auto_fix_drc_finding(rule, primary_atom);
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
                                }))
                                .build()
                                .key(format!("drc-fix-btn-{row_idx}"))
                                .with_style(|s| s.min_width(78.0)),
                        )
                        .build()
                        .no_shrink()
                });

                let mut inner_cells: Vec<View> = vec![
                    lumina_ui::widgets::icon(sev_icon)
                        .size(crate::theme::scaled_px(15.0))
                        .color(sev_color)
                        .build()
                        .no_shrink(),
                    label(finding.rule.display_title())
                        .caption()
                        .build()
                        .with_style(|s| s.width(142.0).flex_shrink(0.0)),
                ];
                if let Some(n) = group_count {
                    inner_cells.push(
                        badge(format!("×{}", format_count(n)))
                            .variant(if finding.severity == DrcSeverity::Warning {
                                BadgeVariant::Warning
                            } else {
                                BadgeVariant::Default
                            })
                            .build()
                            .no_shrink(),
                    );
                }
                inner_cells.push(
                    label(&summary_text)
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                );
                inner_cells.push(
                    label(&finding.remediation)
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(220.0).flex_shrink(0.0)),
                );

                let row_inner = hstack(inner_cells)
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
                    .build()
                    .fill_width();

                let clickable_row = interactive_surface(row_inner)
                    .key(format!("drc-row-{row_idx}"))
                    .role(Role::Button)
                    .label(spoken)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        st.select_atom_for_caliper(Some(primary_atom), false);
                        if let Some(r) = st.renderer.as_mut() {
                            r.camera.focus_point(focus_pos, 18.0);
                        }
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0));

                let mut outer_items = vec![clickable_row];
                if group_count.is_some() {
                    let expand_btn = with_control_size(ControlSize::Small, || {
                        button("Show all")
                            .variant(ButtonVariant::Ghost)
                            .on_click(clone!([ui], move || {
                                ui.drc_show_all_warnings.set(true);
                            }))
                            .build()
                            .key(format!("drc-expand-group-{row_idx}"))
                            .no_shrink()
                    });
                    outer_items.push(expand_btn);
                }
                outer_items.push(fix_btn);

                rows.push(
                    hstack(outer_items)
                        .gap(Space::Sm)
                        .align(AlignItems::Center)
                        .padding_edges(Space::Px(0.0), Space::Md, Space::Px(0.0), Space::Px(0.0))
                        .build()
                        .fill_width(),
                );
                row_idx += 1;
            };

            for finding in &error_findings {
                push_drc_row(finding, None);
            }

            let mut expanded_non_error_count = 0usize;
            for (_, _, bucket) in &non_error_buckets {
                if !show_all_warnings && bucket.len() >= 4 {
                    if let Some(first) = bucket.first() {
                        push_drc_row(first, Some(bucket.len()));
                    }
                } else {
                    for finding in bucket {
                        if show_all_warnings && expanded_non_error_count >= 200 {
                            break;
                        }
                        push_drc_row(finding, None);
                        expanded_non_error_count += 1;
                    }
                }
            }
        }

        let drc_summary_bar = with_control_size(ControlSize::Small, || {
            let err_badge = badge(format!("{errors} Errors"))
                .variant(if errors > 0 {
                    BadgeVariant::Error
                } else {
                    BadgeVariant::Success
                })
                .build()
                .no_shrink();
            let warn_badge = badge(format!("{warnings} Warnings"))
                .variant(if warnings > 0 {
                    BadgeVariant::Warning
                } else {
                    BadgeVariant::Default
                })
                .build()
                .no_shrink();
            let mut summary_items = vec![err_badge, warn_badge];
            if can_check_env {
                let env_btn = button("Check Motion Envelope")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::SHIELD_CHECK)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_swept_drc_design();
                        ui.bump_scene();
                    }))
                    .build()
                    .key("drc-check-envelope-btn")
                    .no_shrink();
                summary_items.push(env_btn);
            }
            summary_items.push(spacer().build());
            summary_items.push(
                label(format!(
                    "{} H · {} bridges",
                    pass_stats.passivants_added, pass_stats.concave_bridges_inserted
                ))
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .no_shrink(),
            );
            hstack(summary_items)
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
                .build()
                .key("drc-summary-bar")
                .no_shrink()
        });

        let list_view = scroll_view(vstack(rows).gap(Space::Xs).build().fill_width())
            .controller(&ui.drc_scroll)
            .key_prefix("drc-scroll")
            .fill()
            .build();
        let list_host = View::new()
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
            .child(list_view);
        vstack([drc_summary_bar, divider().build(), list_host])
            .gap(Space::Px(0.0))
            .build()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
    };

    let body_view = if mode == WorkbenchMode::Design {
        let tab_panel_name = match active_tab {
            1 => "PMF Curve",
            2 => "Trajectory",
            3 => "DFM",
            4 => "Reactive Lab",
            5 => "Recipe Editor",
            6 => "Design Sweep",
            _ => "Atomic DRC",
        };
        body_view.role(Role::TabPanel).label(tab_panel_name)
    } else {
        body_view
    };

    vstack([header, divider().build(), body_view])
        .gap(Space::Px(0.0))
        .build()
        .with_style(move |s| {
            s.background(tc.surface)
                .width_percent(100.0)
                .height_percent(100.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
}

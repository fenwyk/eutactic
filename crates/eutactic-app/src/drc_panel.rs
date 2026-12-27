//! Collapsible bottom analysis drawer hosting **Atomic DRC** and **Kinematic PMF** tabs.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::DrcSeverity;
use lumina::{AlignItems, Overflow, Role, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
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
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi};
use crate::traj_panel::build_trajectory_tab_body;

/// Builds the collapsible bottom dock (`Design`: 6-tab diagnostic/authoring strip; `Place` / `Simulate` / `Factory`: dedicated studio workflow dock).
pub fn build_drc_drawer(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let mode = ui.workbench_mode.get();
    let active_tab = ui.drawer_tab.get();

    let (errors, warnings, build_ms, pass_stats, findings) = {
        let st = state.borrow();
        (
            st.drc.error_count,
            st.drc.warning_count,
            st.last_build_ms,
            st.passivation,
            st.drc.findings.clone(),
        )
    };

    let header = with_control_size(ControlSize::Small, || {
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

        let mut tab_items: Vec<View> = match mode {
            WorkbenchMode::Design => {
                let drc_tab = button("Atomic DRC")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::DRAWER)
                    .active(active_tab == 0)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(0)))
                    .build();

                let pmf_tab = button("PMF")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::ACTIVITY)
                    .active(active_tab == 1)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(1)))
                    .build();

                let traj_tab = button("Trajectory")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FILM)
                    .active(active_tab == 2)
                    .on_click(clone!([ui], move || ui.drawer_tab.set(2)))
                    .build();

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
                    .build();

                let reactive_tab = button("Reactive")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::REACTIVE)
                    .active(active_tab == 4)
                    .on_click(clone!([ui], move || {
                        ui.drawer_tab.set(4);
                        ui.bump_scene();
                    }))
                    .build();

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
                    .key("drawer-tab-recipe-editor");

                let mut items = vec![
                    drc_tab.no_shrink(),
                    pmf_tab.no_shrink(),
                    traj_tab.no_shrink(),
                    dfm_tab.no_shrink(),
                    reactive_tab.no_shrink(),
                    recipe_tab.no_shrink(),
                ];
                if active_tab == 0 {
                    items.push(err_badge);
                    items.push(warn_badge);
                }
                items
            }
            WorkbenchMode::Place => {
                let drc_jump = button("Atomic DRC")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::DRAWER)
                    .on_click(clone!([ui], move || {
                        ui.workbench_mode.set(WorkbenchMode::Design);
                        ui.drawer_tab.set(0);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::ATOM_PLACE)
                        .size(15.0)
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Build / Place").subheading().build().no_shrink(),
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
                let drc_jump = button("Atomic DRC")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::DRAWER)
                    .on_click(clone!([ui], move || {
                        ui.workbench_mode.set(WorkbenchMode::Design);
                        ui.drawer_tab.set(0);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::MACHINE)
                        .size(15.0)
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Machine Sim").subheading().build().no_shrink(),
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
                let drc_jump = button("Atomic DRC")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::DRAWER)
                    .on_click(clone!([ui], move || {
                        ui.workbench_mode.set(WorkbenchMode::Design);
                        ui.drawer_tab.set(0);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();
                let header_title = hstack([
                    lumina_ui::widgets::icon(icons::FACTORY)
                        .size(15.0)
                        .color(tc.primary)
                        .build()
                        .no_shrink(),
                    label("Additive Nanofactory")
                        .subheading()
                        .build()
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

        let meta = if mode == WorkbenchMode::Design && active_tab == 0 {
            format!(
                "{:.0} ms · {} H · {} bridges",
                build_ms, pass_stats.passivants_added, pass_stats.concave_bridges_inserted
            )
        } else {
            format!("{:.0} ms", build_ms)
        };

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
    } else {
        let rows: Vec<View> = if findings.is_empty() {
            vec![
                hstack([
                    lumina_ui::widgets::icon(icons::CHECK_CIRCLE)
                        .size(16.0)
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
            ]
        } else {
            findings
                .into_iter()
                .enumerate()
                .map(|(row_idx, finding)| {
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
                    let spoken = format!(
                        "{}: {}. {}",
                        finding.severity.display_name(),
                        finding.summary,
                        finding.remediation
                    );

                    let row_inner = hstack([
                        lumina_ui::widgets::icon(sev_icon)
                            .size(15.0)
                            .color(sev_color)
                            .build()
                            .no_shrink(),
                        label(finding.rule.display_title())
                            .caption()
                            .build()
                            .with_style(|s| s.width(148.0).flex_shrink(0.0)),
                        label(&finding.summary)
                            .caption()
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        label(&finding.remediation)
                            .caption()
                            .secondary()
                            .build()
                            .with_style(|s| s.width(280.0).flex_shrink(0.0)),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
                    .build()
                    .fill_width();

                    interactive_surface(row_inner)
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
                })
                .collect()
        };

        let list_view = scroll_view(vstack(rows).gap(Space::Px(1.0)).build().fill_width())
            .controller(&ui.drc_scroll)
            .key_prefix("drc-scroll")
            .fill()
            .build();
        View::new()
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
            .child(list_view)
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

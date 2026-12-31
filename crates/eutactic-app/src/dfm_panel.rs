//! Atomic DFM (5-axis mechanosynthetic tooltip reachability & steric occlusion) drawer tab.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::{DfmBuildMode, DfmSiteStatus, TooltipKind};
use lumina::{AlignItems, Overflow, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, interactive_surface, scroll_view,
    segmented_control_controlled, select_with_state, with_control_size,
};

use crate::icons;
use crate::renderer::ViewportLens;
use crate::state::{WorkbenchState, WorkbenchUi};

const TOOLTIP_OPTIONS: &[&str] = &[
    TooltipKind::Dcb6Ge.display_name(),
    TooltipKind::HAbstraction.display_name(),
    TooltipKind::HDonation.display_name(),
];

/// Builds the **Atomic DFM** tab body inside the bottom analysis drawer.
pub fn build_dfm_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (report, busy_label, is_dfm_lens, mode_idx) = {
        let st = state.borrow();
        (
            st.dfm.clone(),
            st.worker.busy_label(),
            st.view.lens == ViewportLens::AtomicDfm,
            match st.dfm_config.mode {
                DfmBuildMode::FinalState => 0,
                DfmBuildMode::LayerByLayerZ => 1,
            },
        )
    };
    let is_busy = busy_label.is_some();
    let filter_idx = ui.dfm_filter.get().min(2);

    let controls = with_control_size(ControlSize::Small, || {
        let tooltip_picker = Tooltip::new(
            "Mechanosynthetic tooltip geometry used to test 5-axis approach clearance",
        )
        .trigger(
            select_with_state(TOOLTIP_OPTIONS, &ui.dfm_tooltip_select)
                .in_toolbar()
                .on_change(clone!([state, ui], move |idx, _| {
                    let mut st = state.borrow_mut();
                    st.dfm_config.tooltip = TooltipKind::from_index(idx);
                    st.request_dfm();
                    drop(st);
                    ui.bump_scene();
                }))
                .build(),
        )
        .build()
        .no_shrink();

        let mode_picker = Tooltip::new(
            "Final State checks post-assembly clearance; Layer +Z simulates progressive bottom-up synthesis.",
        )
        .trigger(
            segmented_control_controlled(
                &["Final State", "Layer +Z"],
                Some(mode_idx),
                clone!([state, ui], move |idx| {
                    ui.dfm_mode_select.selected_signal().set(Some(idx));
                    let mut st = state.borrow_mut();
                    st.dfm_config.mode = DfmBuildMode::from_index(idx);
                    st.request_dfm();
                    drop(st);
                    ui.bump_scene();
                }),
            )
            .key("dfm-build-mode-segmented")
            .label("DFM build mode")
            .build()
            .with_style(|s| s.align_self(AlignItems::Center)),
        )
        .build()
        .with_style(|s| s.align_self(AlignItems::Center))
        .no_shrink();

        let run_btn = Tooltip::new(
            "Run 5-axis tooltip collision and reachability audit across all surface sites",
        )
        .trigger(
            button(if is_busy {
                busy_label.unwrap_or("Auditing…")
            } else {
                "Run DFM Audit"
            })
            .variant(ButtonVariant::Primary)
            .icon(icons::CROSSHAIR)
            .disabled(is_busy)
            .on_click(clone!([state, ui], move || {
                state.borrow_mut().request_dfm();
                ui.bump_scene();
            }))
            .build(),
        )
        .build()
        .no_shrink();

        let lens_btn = Tooltip::new(if is_dfm_lens {
            "Return to Element (CPK) viewport coloring"
        } else {
            "Color surface atoms in 3D by 5-axis tooltip reachability (green = clear, amber = tight, red = blocked)"
        })
        .trigger(
            button(if is_dfm_lens {
                "DFM Lens Active"
            } else {
                "Show in 3D Lens"
            })
            .variant(ButtonVariant::Ghost)
            .active(is_dfm_lens)
            .on_click(clone!([state, ui], move || {
                let target_idx = if is_dfm_lens {
                    ViewportLens::ElementCpk as usize
                } else {
                    ViewportLens::AtomicDfm as usize
                };
                ui.lens_select.selected_signal().set(Some(target_idx));
                ui.select_lens(target_idx, &state);
            }))
            .build(),
        )
        .build()
        .no_shrink();

        let mut items: Vec<View> = vec![tooltip_picker, mode_picker, run_btn, lens_btn];

        if let Some(ref rep) = report {
            let filter_seg = segmented_control_controlled(
                &[
                    format!("All ({})", rep.blocked_count + rep.tight_count),
                    format!("Blocked ({})", rep.blocked_count),
                    format!("Tight ({})", rep.tight_count),
                ],
                Some(filter_idx),
                clone!([ui], move |idx| {
                    ui.dfm_filter.set(idx);
                }),
            )
            .key("dfm-filter-segmented")
            .label("Filter DFM findings")
            .build()
            .with_style(|s| s.align_self(AlignItems::Center))
            .no_shrink();
            items.push(filter_seg);
            items.push(spacer().build());
            let reach_variant = if rep.blocked_count == 0 {
                BadgeVariant::Success
            } else if rep.manufacturability_pct >= 80.0 {
                BadgeVariant::Warning
            } else {
                BadgeVariant::Error
            };
            items.push(
                badge(format!("{:.1}% Reachable", rep.manufacturability_pct))
                    .variant(reach_variant)
                    .build()
                    .no_shrink(),
            );
        } else {
            items.push(spacer().build());
        }

        hstack(items)
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .no_shrink()
    });

    let list_view = if let Some(rep) = report {
        let rows: Vec<View> = if rep.findings.is_empty() {
            vec![
                hstack([
                    lumina_ui::widgets::icon(icons::CHECK_CIRCLE)
                        .size(16.0)
                        .color(tc.success)
                        .build(),
                    label(format!(
                        "All {} exposed surface sites have wide collision-free 5-axis access for {}.",
                        rep.surface_atom_count,
                        rep.tooltip.display_name()
                    ))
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
            let filtered: Vec<_> = rep
                .findings
                .into_iter()
                .filter(|f| match filter_idx {
                    1 => f.status == DfmSiteStatus::Blocked,
                    2 => f.status == DfmSiteStatus::Tight,
                    _ => true,
                })
                .collect();
            if filtered.is_empty() {
                vec![
                    label("No sites match the selected DFM filter.")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.padding(Space::Md)),
                ]
            } else {
                filtered
                    .into_iter()
                    .enumerate()
                    .map(|(row_idx, finding)| {
                        let is_blocked = finding.status == DfmSiteStatus::Blocked;
                        let sev_color = if is_blocked { tc.error } else { tc.warning };
                        let sev_icon = if is_blocked {
                            icons::ALERT_OCTAGON
                        } else {
                            icons::ALERT_TRIANGLE
                        };
                        let focus_pos = finding.focus_pos;
                        let atom_idx = finding.atom_index;
                        let spoken = format!(
                            "{}: {}. {}",
                            finding.status.display_name(),
                            finding.summary,
                            finding.remediation
                        );

                        let row_inner = hstack([
                            lumina_ui::widgets::icon(sev_icon)
                                .size(15.0)
                                .color(sev_color)
                                .build()
                                .no_shrink(),
                            label(finding.status.display_name())
                                .caption()
                                .build()
                                .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                            label(&finding.summary)
                                .caption()
                                .wrap()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            Tooltip::new(&finding.remediation)
                                .trigger(
                                    label(&finding.remediation)
                                        .caption()
                                        .secondary()
                                        .wrap()
                                        .build()
                                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                                )
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0).max_width(320.0)),
                        ])
                        .gap(Space::Sm)
                        .align(AlignItems::Center)
                        .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
                        .build()
                        .fill_width();

                        interactive_surface(row_inner)
                            .key(format!("dfm-row-{row_idx}"))
                            .role(Role::Button)
                            .label(spoken)
                            .on_click(clone!([state, ui], move || {
                                let mut st = state.borrow_mut();
                                st.select_atom_for_caliper(Some(atom_idx), false);
                                if let Some(r) = st.renderer.as_mut() {
                                    r.camera.focus_point(focus_pos, 18.0);
                                }
                                drop(st);
                                ui.bump_scene();
                            }))
                            .build()
                    })
                    .collect()
            }
        };
        scroll_view(vstack(rows).gap(Space::Px(1.0)).build().fill_width())
            .controller(&ui.dfm_scroll)
            .key_prefix("dfm-scroll")
            .fill()
            .build()
    } else {
        View::new()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .align(AlignItems::Center)
                    .justify(lumina::JustifyContent::Center)
                    .padding(Space::Md)
            })
            .child(
                label("Click Run DFM Audit to check 5-axis mechanosynthetic tooltip accessibility across all exposed surface sites.")
                    .body()
                    .secondary()
                    .build(),
            )
    };

    let list_wrap = View::new()
        .with_style(|s| {
            s.column()
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .child(list_view);

    vstack([controls, list_wrap])
        .gap(Space::Px(0.0))
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
}

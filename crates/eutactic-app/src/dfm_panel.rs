//! Atomic DFM (5-axis mechanosynthetic tooltip reachability, steric occlusion, and advisory
//! neural chemical yield & side-reaction risk) drawer tab.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::{
    ChemicalRiskLevel, ChemicalYieldMode, ComplianceClass, DfmBuildMode, DfmSiteStatus,
    TooltipKind, YIELD_PREDICTOR_UI_EXPLANATION,
};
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

const COMPLIANCE_OPTIONS: &[&str] = &[
    ComplianceClass::StiffHexapod12nm.display_name(),
    ComplianceClass::FullScale20nm.display_name(),
    ComplianceClass::DegradedArm.display_name(),
];

fn compliance_from_index(idx: usize) -> ComplianceClass {
    match idx {
        1 => ComplianceClass::FullScale20nm,
        2 => ComplianceClass::DegradedArm,
        _ => ComplianceClass::StiffHexapod12nm,
    }
}

/// Builds the **Atomic DFM** tab body inside the bottom analysis drawer.
pub fn build_dfm_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (report, busy_label, is_dfm_lens, mode_idx, yield_enabled, chem_heatmap) = {
        let st = state.borrow();
        (
            st.dfm.clone(),
            st.worker.busy_label(),
            st.view.lens == ViewportLens::AtomicDfm,
            match st.dfm_config.mode {
                DfmBuildMode::FinalState => 0,
                DfmBuildMode::LayerByLayerZ => 1,
            },
            st.dfm_config.yield_mode.is_enabled(),
            st.view.dfm_chemical_heatmap,
        )
    };
    let is_busy = busy_label.is_some();
    let has_chem = report.as_ref().is_some_and(|r| r.chemical_risk.is_some());
    let max_filter = if has_chem { 3 } else { 2 };
    let filter_idx = ui.dfm_filter.get().min(max_filter);

    let controls = with_control_size(ControlSize::Small, || {
        let tooltip_picker = Tooltip::new(
            "Mechanosynthetic tooltip geometry used to test 5-axis approach clearance",
        )
        .trigger(
            select_with_state(TOOLTIP_OPTIONS, &ui.dfm_tooltip_select)
                .label("Mechanosynthetic tooltip")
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
            .build(),
        )
        .build()
        .no_shrink();

        let compliance_picker = Tooltip::new(
            "Manipulator arm stiffness class used for advisory chemical yield and thermal-jitter risk estimation.",
        )
        .trigger(
            select_with_state(COMPLIANCE_OPTIONS, &ui.dfm_compliance_select)
                .label("Manipulator compliance")
                .in_toolbar()
                .on_change(clone!([state, ui], move |idx, _| {
                    let mut st = state.borrow_mut();
                    st.dfm_config.compliance = compliance_from_index(idx);
                    st.request_dfm();
                    drop(st);
                    ui.bump_scene();
                }))
                .build(),
        )
        .build()
        .no_shrink();

        let yield_toggle_btn = Tooltip::new(YIELD_PREDICTOR_UI_EXPLANATION)
            .trigger(
                button(if yield_enabled {
                    "Yield Risk: Neural"
                } else {
                    "Yield Risk: Off"
                })
                .variant(ButtonVariant::Ghost)
                .active(yield_enabled)
                .on_click(clone!([state, ui], move || {
                    let next = if yield_enabled {
                        ChemicalYieldMode::Off
                    } else {
                        ChemicalYieldMode::Neural
                    };
                    state.borrow_mut().set_chemical_yield_mode(next);
                    ui.prefs_yield_mode_select
                        .selected_signal()
                        .set(Some(next.index()));
                    ui.bump_scene();
                }))
                .build()
                .key("dfm-yield-mode-toggle"),
            )
            .build()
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
            "Color surface atoms in 3D by 5-axis tooltip reachability or advisory chemical yield risk"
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

        let mut row1_items: Vec<View> = vec![
            tooltip_picker,
            mode_picker,
            compliance_picker,
            yield_toggle_btn,
            run_btn,
            lens_btn,
        ];

        if has_chem && is_dfm_lens {
            let color_mode_seg = segmented_control_controlled(
                &["Chem Risk", "Geometry"],
                Some(if chem_heatmap { 0 } else { 1 }),
                clone!([state, ui], move |idx| {
                    let mut st = state.borrow_mut();
                    st.view.dfm_chemical_heatmap = idx == 0;
                    st.gpu_dirty = true;
                    drop(st);
                    ui.bump_scene();
                }),
            )
            .key("dfm-heatmap-mode-segmented")
            .label("DFM 3D lens coloring mode")
            .build()
            .no_shrink();
            row1_items.push(color_mode_seg);
        }

        row1_items.push(spacer().build());

        if let Some(ref rep) = report {
            let reach_variant = if rep.blocked_count == 0 {
                BadgeVariant::Success
            } else if rep.manufacturability_pct >= 80.0 {
                BadgeVariant::Warning
            } else {
                BadgeVariant::Error
            };
            row1_items.push(
                badge(format!("{:.1}% Reachable", rep.manufacturability_pct))
                    .variant(reach_variant)
                    .build()
                    .no_shrink(),
            );
            if let Some(ref chem) = rep.chemical_risk {
                let yield_pct = chem.mean_p_success * 100.0;
                let chem_var = if chem.high_risk_count == 0 && chem.elevated_risk_count == 0 {
                    BadgeVariant::Success
                } else if yield_pct >= 75.0 {
                    BadgeVariant::Warning
                } else {
                    BadgeVariant::Error
                };
                row1_items.push(
                    Tooltip::new(YIELD_PREDICTOR_UI_EXPLANATION)
                        .trigger(
                            badge(format!("{yield_pct:.1}% Est. Yield (Advisory)"))
                                .variant(chem_var)
                                .build(),
                        )
                        .build()
                        .no_shrink(),
                );
                if let Some(ref warn) = chem.ood_warning {
                    row1_items.push(
                        Tooltip::new(warn.as_str())
                            .trigger(
                                badge("Outside Trained Manifold")
                                    .variant(BadgeVariant::Warning)
                                    .build(),
                            )
                            .build()
                            .no_shrink(),
                    );
                }
            }
        }

        let row1 = hstack(row1_items)
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .fill_width()
            .no_shrink();

        if let Some(ref rep) = report {
            let filter_labels: Vec<String> = if rep.chemical_risk.is_some() {
                vec![
                    format!("All ({})", rep.blocked_count + rep.tight_count),
                    format!("Blocked ({})", rep.blocked_count),
                    format!("Tight ({})", rep.tight_count),
                    format!("Chem Risk ({})", rep.chemical_findings.len()),
                ]
            } else {
                vec![
                    format!("All ({})", rep.blocked_count + rep.tight_count),
                    format!("Blocked ({})", rep.blocked_count),
                    format!("Tight ({})", rep.tight_count),
                ]
            };
            let filter_seg = segmented_control_controlled(
                &filter_labels,
                Some(filter_idx),
                clone!([ui], move |idx| {
                    ui.dfm_filter.set(idx);
                }),
            )
            .key("dfm-filter-segmented")
            .label("Filter DFM findings")
            .build()
            .no_shrink();

            let mut row2_items: Vec<View> = vec![filter_seg];
            if let Some(ref chem) = rep.chemical_risk {
                let caption_text = if let Some(ref warn) = chem.ood_warning {
                    format!(
                        "{warn} ({} OOD sites) · min {:.0}% yield · mean barrier {:.2} eV",
                        chem.ood_site_count,
                        chem.min_p_success * 100.0,
                        chem.mean_barrier_ev,
                    )
                } else {
                    format!(
                        "Advisory yield: min {:.0}% · max side-rxn {:.0}% · mean barrier {:.2} eV · max tip force {:.1} nN (geometry gates DFM; live physics verifies Factory)",
                        chem.min_p_success * 100.0,
                        chem.max_p_side_reaction * 100.0,
                        chem.mean_barrier_ev,
                        chem.max_peak_force_nn,
                    )
                };
                row2_items.push(
                    label(caption_text)
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                );
            } else {
                row2_items.push(
                    label("Advisory neural yield predictor is off — showing exact 5-axis geometric reachability only.")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                );
            }
            let row2 = hstack(row2_items)
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Px(0.0), Space::Md, Space::Xs, Space::Md)
                .build()
                .fill_width()
                .no_shrink();

            vstack([row1, row2])
                .gap(Space::Px(2.0))
                .build()
                .fill_width()
                .no_shrink()
        } else {
            row1
        }
    });

    let list_view = if let Some(rep) = report {
        let rows: Vec<View> = if filter_idx == 3 && rep.chemical_risk.is_some() {
            if rep.chemical_findings.is_empty() {
                vec![
                    hstack([
                        lumina_ui::widgets::icon(icons::CHECK_CIRCLE)
                            .size(crate::theme::scaled_px(16.0))
                            .color(tc.success)
                            .build(),
                        label(format!(
                            "All {} scored surface sites are Low or Moderate advisory chemical risk for {}.",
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
                rep.chemical_findings
                    .into_iter()
                    .enumerate()
                    .map(|(row_idx, finding)| {
                        let risk_level = finding
                            .chemical_prediction
                            .as_ref()
                            .map_or(ChemicalRiskLevel::Elevated, |p| p.risk_level);
                        let is_severe = matches!(
                            risk_level,
                            ChemicalRiskLevel::High | ChemicalRiskLevel::Blocked
                        );
                        let sev_color = if is_severe { tc.error } else { tc.warning };
                        let sev_icon = if is_severe {
                            icons::ALERT_OCTAGON
                        } else {
                            icons::ALERT_TRIANGLE
                        };
                        let focus_pos = finding.focus_pos;
                        let atom_idx = finding.atom_index;
                        let spoken = format!(
                            "{}: {}. {}",
                            risk_level.display_name(),
                            finding.summary,
                            finding.remediation
                        );

                        let row_inner = hstack([
                            lumina_ui::widgets::icon(sev_icon)
                                .size(crate::theme::scaled_px(15.0))
                                .color(sev_color)
                                .build()
                                .no_shrink(),
                            label(risk_level.display_name())
                                .caption()
                                .build()
                                .with_style(|s| s.width(92.0).flex_shrink(0.0)),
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
                            .key(format!("dfm-chem-row-{row_idx}"))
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
        } else if rep.findings.is_empty() {
            vec![
                hstack([
                    lumina_ui::widgets::icon(icons::CHECK_CIRCLE)
                        .size(crate::theme::scaled_px(16.0))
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
                        let summary_line = if let Some(ref pred) = finding.chemical_prediction {
                            format!(
                                "{} · Est. {:.0}% yield / {:.0}% side-rxn",
                                finding.summary,
                                f64::from(pred.p_success) * 100.0,
                                f64::from(pred.p_side_reaction) * 100.0,
                            )
                        } else {
                            finding.summary.clone()
                        };
                        let spoken = format!(
                            "{}: {}. {}",
                            finding.status.display_name(),
                            summary_line,
                            finding.remediation
                        );

                        let row_inner = hstack([
                            lumina_ui::widgets::icon(sev_icon)
                                .size(crate::theme::scaled_px(15.0))
                                .color(sev_color)
                                .build()
                                .no_shrink(),
                            label(finding.status.display_name())
                                .caption()
                                .build()
                                .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                            label(summary_line)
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
                label("Click Run DFM Audit to check 5-axis mechanosynthetic tooltip accessibility and advisory chemical yield risk across all exposed surface sites.")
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

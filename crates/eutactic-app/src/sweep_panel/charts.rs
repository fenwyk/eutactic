//! 2D GP trade-space heatmap, 1D clearance/strain chart, and exact evaluation results table
//! for the **Design Sweep** drawer tab.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    DesignAxis, DesignPrediction, DesignSweepReport, DesignSweepSurrogate, SampleProvenance,
    TradeSpaceGrid2D,
};
use lumina::{AlignItems, Color, Radius, Role, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, interactive_surface, scroll_view,
    with_control_size,
};

use crate::state::{LengthUnit, WorkbenchState, WorkbenchUi, format_count};

use super::{apply_sweep_coords, format_axis_val, format_coords_short};

/// Interactive 2D Trade-Space GP Surrogate Heatmap (`12 × 12` cells, `< 1 ms` evaluation).
///
/// Clicking any cell evaluates that exact coordinate off-thread (`ManualPoint`) and refits the
/// GP surrogate online.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_trade_space_heatmap_2d(
    rep: &DesignSweepReport,
    sur: &DesignSweepSurrogate,
    grid: &TradeSpaceGrid2D,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    bg: Color,
    border: Color,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let unit = state.borrow().length_unit;
    let ax_x = &rep.axes[grid.axis_x];
    let ax_y = &rep.axes[grid.axis_y];

    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    for c in &grid.cells {
        let s = c.objective_score.mean;
        if s.is_finite() {
            min_s = min_s.min(s);
            max_s = max_s.max(s);
        }
    }
    let span_s = (max_s - min_s).max(1.0e-6);

    let mut grid_rows: Vec<View> = Vec::with_capacity(grid.ny);
    // Render Y from top (`ny - 1`) to bottom (`0`) like a standard Cartesian plot.
    for iy in (0..grid.ny).rev() {
        let mut row_cells: Vec<View> = Vec::with_capacity(grid.nx);
        for ix in 0..grid.nx {
            let idx = iy * grid.nx + ix;
            let pred = &grid.cells[idx];
            let norm_score = ((pred.objective_score.mean - min_s) / span_s).clamp(0.0, 1.0) as f32;
            let base_col = if pred.p_drc_clean < 0.45 {
                tc.error.with_alpha(0.72)
            } else if norm_score < 0.35 {
                tc.success.lerp(tc.primary, norm_score / 0.35)
            } else {
                tc.primary.lerp(tc.warning, (norm_score - 0.35) / 0.65)
            };
            let is_max_ei = grid.max_ei_cell == Some(idx);
            let is_best_pred = grid.best_predicted_cell == Some(idx);
            let cell_border = if is_max_ei {
                tc.warning
            } else if is_best_pred {
                tc.text
            } else {
                Color::TRANSPARENT
            };
            let border_w = if is_max_ei || is_best_pred { 1.5 } else { 0.0 };

            let coords_click = pred.coords.clone();
            let tip = format_cell_tooltip(ax_x, ax_y, pred, unit, is_max_ei, is_best_pred);
            let tile = View::new().with_style(move |s| {
                s.width_percent(100.0)
                    .height(10.0)
                    .background(base_col)
                    .border(border_w, cell_border)
            });

            row_cells.push(
                Tooltip::new(tip.clone())
                    .trigger(
                        interactive_surface(tile)
                            .key(format!("sweep-hm-{ix}-{iy}"))
                            .role(Role::Button)
                            .label(tip)
                            .on_click(clone!([state, ui, coords_click], move || {
                                state.borrow_mut().request_design_sweep_append_point(
                                    coords_click.clone(),
                                    SampleProvenance::ManualPoint,
                                );
                                ui.bump_scene();
                            }))
                            .build()
                            .fill_width(),
                    )
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0)),
            );
        }
        grid_rows.push(
            hstack(row_cells)
                .gap(Space::Px(1.0))
                .align(AlignItems::Stretch)
                .build()
                .fill_width(),
        );
    }

    let loo_badge = format_surrogate_quality_caption(sur);
    let header = hstack([
        label(format!(
            "2D GP TRADE SPACE · {} × {}",
            ax_x.label, ax_y.label
        ))
        .caption()
        .tertiary()
        .build()
        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        label(loo_badge)
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build()
            .no_shrink(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();

    let x_lo = format_axis_val(ax_x, ax_x.min, unit);
    let x_hi = format_axis_val(ax_x, ax_x.max, unit);
    let footer = hstack([
        label(format!("X: {x_lo} → {x_hi}"))
            .caption()
            .monospace()
            .tabular_nums()
            .secondary()
            .build(),
        spacer().build(),
        label("Click any cell to run exact eval")
            .caption()
            .tertiary()
            .build(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width();

    vstack([
        header,
        vstack(grid_rows)
            .gap(Space::Px(1.0))
            .align(AlignItems::Stretch)
            .build()
            .key("design-sweep-heatmap-2d")
            .fill_width(),
        footer,
    ])
    .gap(Space::Px(4.0))
    .align(AlignItems::Stretch)
    .padding(Space::Sm)
    .build()
    .key("design-sweep-chart")
    .with_style(move |s| {
        s.width(360.0)
            .background(bg)
            .border(1.0, border)
            .corner_radius(Radius::Sm)
            .flex_shrink(0.0)
    })
}

fn format_cell_tooltip(
    ax_x: &DesignAxis,
    ax_y: &DesignAxis,
    pred: &DesignPrediction,
    unit: LengthUnit,
    is_max_ei: bool,
    is_best_pred: bool,
) -> String {
    let x_s = format_axis_val(ax_x, pred.coords[0], unit);
    let y_s = format_axis_val(ax_y, pred.coords[1], unit);
    let gap_s = pred.min_clearance_a.map_or_else(String::new, |g| {
        format!(
            " · est. gap {} ± {}",
            unit.format_angstrom(g.mean),
            unit.format_angstrom(g.std_dev)
        )
    });
    let tag = if is_max_ei {
        " [Top Bayes EI]"
    } else if is_best_pred {
        " [Best GP Pred]"
    } else {
        ""
    };
    format!(
        "{} = {x_s}, {} = {y_s}{gap_s} · est. strain {:.2} eV · {:.0}% DRC-clean{tag} · click to evaluate",
        ax_x.label,
        ax_y.label,
        pred.peak_strain_ev.mean,
        pred.p_drc_clean * 100.0
    )
}

fn format_surrogate_quality_caption(sur: &DesignSweepSurrogate) -> String {
    let loo_txt = sur
        .clearance_loo()
        .or_else(|| sur.score_loo())
        .map_or_else(String::new, |l| {
            format!("R²={:.2} · ", l.r2.clamp(-1.0, 1.0))
        });
    format!("{loo_txt}{:.1} ms", sur.fit_time_ms)
}

/// Interactive native column chart plotting exact evaluated points (with GP quality & next EI
/// readout when the surrogate is active).
pub(super) fn build_sweep_bar_chart(
    rep: &DesignSweepReport,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    bg: Color,
    border: Color,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let unit = state.borrow().length_unit;
    let ax0 = rep.axes.first();
    let has_gap = rep.points.iter().any(|p| p.min_clearance_a.is_some());
    let max_val = if has_gap {
        rep.points
            .iter()
            .filter_map(|p| p.min_clearance_a)
            .fold(4.2_f64, f64::max)
    } else {
        rep.points
            .iter()
            .map(|p| p.peak_strain_ev.max(0.05))
            .fold(0.5_f64, f64::max)
    };

    // Display bars sorted by primary axis value so Bayesian points slot naturally along the axis.
    let mut order: Vec<usize> = (0..rep.points.len()).collect();
    order.sort_by(|&a, &b| {
        let va = rep.points[a].coords.first().copied().unwrap_or(0.0);
        let vb = rep.points[b].coords.first().copied().unwrap_or(0.0);
        va.total_cmp(&vb)
    });

    let mut cols: Vec<View> = Vec::with_capacity(order.len());
    for idx in order {
        let pt = &rep.points[idx];
        let metric = if has_gap {
            pt.min_clearance_a.unwrap_or(3.4)
        } else {
            pt.peak_strain_ev.max(0.05)
        };
        let frac = (metric / max_val).clamp(0.12, 1.0) as f32;
        let bar_h = (frac * 82.0).max(8.0);
        let is_best = rep.best_idx == Some(idx);
        let fill = if pt.drc_errors > 0 {
            tc.error
        } else if is_best {
            tc.success
        } else if pt.provenance == SampleProvenance::BayesianExpectedImprovement {
            tc.primary
        } else if has_gap && metric < 3.15 {
            tc.warning
        } else {
            tc.primary.with_alpha(0.75)
        };
        let bar_border = if is_best {
            tc.warning
        } else {
            Color::TRANSPARENT
        };
        let axes_clone = rep.axes.clone();
        let coords_clone = pt.coords.clone();
        let v0 = pt.coords.first().copied().unwrap_or(0.0);
        let tick_text = if ax0.is_some_and(|a| a.unit == "Å") {
            format!("{:.2}", v0 * unit.factor_from_angstrom())
        } else {
            format!("{v0:.1}")
        };
        let coord_disp = format_coords_short(&rep.axes, &pt.coords, unit);
        let bar_tip = format!(
            "{} [{}]: {}, {} DRC {}",
            coord_disp,
            pt.provenance.short_label(),
            if has_gap {
                format!("min gap {}", unit.format_angstrom(metric))
            } else {
                format!("peak strain {metric:.3} eV")
            },
            pt.drc_errors,
            if pt.drc_errors == 1 {
                "error"
            } else {
                "errors"
            }
        );
        let col_view = vstack([
            spacer().build(),
            View::new().with_style(move |s| {
                s.width_percent(100.0)
                    .height(bar_h)
                    .background(fill)
                    .border(if is_best { 1.5 } else { 0.0 }, bar_border)
                    .corner_radius(Radius::Sm)
            }),
            label(tick_text)
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build()
                .with_style(|s| s.height(15.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .with_style(|s| s.height(108.0).width_percent(100.0));

        cols.push(
            Tooltip::new(bar_tip.clone())
                .trigger(
                    interactive_surface(col_view)
                        .key(format!("sweep-bar-{idx}"))
                        .role(Role::Button)
                        .label(bar_tip)
                        .on_click(clone!([state, ui, axes_clone, coords_clone], move || {
                            apply_sweep_coords(&axes_clone, &coords_clone, &state, &ui);
                        }))
                        .build()
                        .fill_width(),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        );
    }

    let title_str = if has_gap {
        format!(
            "CLEARANCE TRADE SPACE · {} ({})",
            rep.primary_param_label(),
            unit.suffix()
        )
    } else {
        format!("PEAK STRAIN TRADE SPACE · {}", rep.primary_param_label())
    };

    let quality_str = rep
        .surrogate
        .as_ref()
        .map(format_surrogate_quality_caption)
        .unwrap_or_else(|| "Uniform Grid".to_string());

    let mut chart_items: Vec<View> = vec![
        hstack([
            label(title_str)
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            label(quality_str)
                .caption()
                .monospace()
                .tabular_nums()
                .secondary()
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack(cols)
            .gap(Space::Xs)
            .align(AlignItems::End)
            .build()
            .fill_width(),
    ];

    if let Some(sug) = rep.suggestions.first() {
        let sug_disp = format_coords_short(&rep.axes, &sug.coords, unit);
        chart_items.push(
            label(format!("Next Bayes EI: {sug_disp} · {}", sug.reason))
                .caption()
                .secondary()
                .build(),
        );
    }

    vstack(chart_items)
        .gap(Space::Px(4.0))
        .align(AlignItems::Stretch)
        .padding(Space::Sm)
        .build()
        .key("design-sweep-chart")
        .with_style(move |s| {
            s.width(360.0)
                .background(bg)
                .border(1.0, border)
                .corner_radius(Radius::Sm)
                .flex_shrink(0.0)
        })
}

pub(super) fn build_sweep_results_table(
    rep: &DesignSweepReport,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    is_busy: bool,
    unit: LengthUnit,
    tc: &lumina_ui::theme::ThemeColors,
) -> View {
    let show_pmf = rep.include_pmf || rep.points.iter().any(|p| p.pmf_barrier_mev.is_some());
    let show_jitter =
        rep.include_thermal_jitter || rep.points.iter().any(|p| p.thermal_jitter_pm.is_some());
    let param_header = rep
        .axes
        .iter()
        .map(|a| a.label.as_str())
        .collect::<Vec<_>>()
        .join(" / ");

    let mut header_cols: Vec<View> = vec![
        label(param_header)
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.width(116.0).flex_shrink(0.0)),
        label("SRC")
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.width(56.0).flex_shrink(0.0)),
        label("ATOMS")
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.width(56.0).flex_shrink(0.0)),
        label("MIN GAP")
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.width(74.0).flex_shrink(0.0)),
    ];
    if show_pmf {
        header_cols.push(
            label("PMF")
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.width(64.0).flex_shrink(0.0)),
        );
    }
    if show_jitter {
        header_cols.push(
            label("JITTER")
                .caption()
                .tertiary()
                .build()
                .with_style(|s| s.width(60.0).flex_shrink(0.0)),
        );
    }
    header_cols.push(
        label("STRAIN")
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(54.0)),
    );
    header_cols.push(
        label("DRC")
            .caption()
            .tertiary()
            .build()
            .with_style(|s| s.width(64.0).flex_shrink(0.0)),
    );
    header_cols.push(
        label("")
            .caption()
            .build()
            .with_style(|s| s.width(60.0).flex_shrink(0.0)),
    );

    let mut table_rows: Vec<View> = Vec::with_capacity(rep.points.len() + 2);
    table_rows.push(
        hstack(header_cols)
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );
    table_rows.push(divider().build());

    for (idx, pt) in rep.points.iter().enumerate() {
        let is_best = rep.best_idx == Some(idx);
        let axes_clone = rep.axes.clone();
        let coords_clone = pt.coords.clone();
        let val_disp = format_coords_short(&rep.axes, &pt.coords, unit);
        let gap_str = pt
            .min_clearance_a
            .map_or_else(|| "—".to_string(), |g| unit.format_angstrom(g));
        let drc_badge = if pt.drc_errors == 0 {
            badge("Clean").variant(BadgeVariant::Success).build()
        } else {
            badge(format!("{} Err", pt.drc_errors))
                .variant(BadgeVariant::Error)
                .build()
        };
        let row_bg = if is_best {
            tc.primary.with_alpha(0.12)
        } else {
            Color::TRANSPARENT
        };

        table_rows.push(with_control_size(ControlSize::Small, || {
            let mut row_cols: Vec<View> = vec![
                label(val_disp)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .with_style(|s| s.width(116.0).flex_shrink(0.0)),
                label(pt.provenance.short_label())
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(56.0).flex_shrink(0.0)),
                label(format_count(pt.atom_count))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .with_style(|s| s.width(56.0).flex_shrink(0.0)),
                label(gap_str)
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .build()
                    .with_style(|s| s.width(74.0).flex_shrink(0.0)),
            ];
            if show_pmf {
                let pmf_s = pt
                    .pmf_barrier_mev
                    .map_or_else(|| "—".to_string(), |b| format!("{b:.1} meV"));
                row_cols.push(
                    label(pmf_s)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(64.0).flex_shrink(0.0)),
                );
            }
            if show_jitter {
                let jit_s = pt
                    .thermal_jitter_pm
                    .map_or_else(|| "—".to_string(), |j| format!("{j:.1} pm"));
                row_cols.push(
                    label(jit_s)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build()
                        .with_style(|s| s.width(60.0).flex_shrink(0.0)),
                );
            }
            row_cols.push(
                label(format!("{:.2} eV", pt.peak_strain_ev))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(54.0)),
            );
            row_cols.push(
                View::new()
                    .with_style(|s| s.width(64.0).flex_shrink(0.0))
                    .child(drc_badge),
            );
            row_cols.push(
                button(if is_best { "Best" } else { "Apply" })
                    .variant(if is_best {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, axes_clone, coords_clone], move || {
                        apply_sweep_coords(&axes_clone, &coords_clone, &state, &ui);
                    }))
                    .build()
                    .key(format!("sweep-apply-row-{idx}"))
                    .with_style(|s| s.width(58.0).flex_shrink(0.0)),
            );

            hstack(row_cols)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .padding_edges(Space::Px(2.0), Space::Xs, Space::Px(2.0), Space::Xs)
                .build()
                .fill_width()
                .with_style(move |s| s.background(row_bg).corner_radius(Radius::Sm))
        }));
    }

    scroll_view(
        vstack(table_rows)
            .gap(Space::Px(2.0))
            .align(AlignItems::Stretch)
            .build()
            .fill_width(),
    )
    .controller(&ui.sweep_scroll)
    .key_prefix("sweep-scroll")
    .fill()
    .build()
}

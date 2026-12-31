//! Interactive **Parametric Design-Space Sweep & Auto-Optimizer** tab (`Design` drawer tab `6`).
//!
//! Sweeps any `[params]` entry in the active editable recipe off-thread, evaluates Atomic DRC,
//! min inter-part clearance, and potential energy per atom at every sample, plots the trade-space
//! clearance curve with the emerald `0.32–0.38 nm` sliding band, and applies any point—or the
//! recommended optimal DRC-clean point—in one click.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, Color, Overflow, Radius, Role, Space, View, clone};
use lumina_ui::layout::{columns, divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, interactive_surface, number_input,
    scroll_view, select_with_state, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi, format_count};
use crate::worker::DesignSweepReport;

/// Builds the **Design Sweep** drawer tab body.
pub fn build_design_sweep_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let (param_entries, sweep_report, is_busy, unit, has_recipe) = {
        let st = state.borrow();
        let params: Vec<(String, String, bool, f64, f64, f64)> = st
            .active_recipe
            .as_ref()
            .map(|r| {
                r.params
                    .iter()
                    .map(|(k, p)| {
                        let lbl = p.label.clone().unwrap_or_else(|| k.clone());
                        let is_len_a = p.unit.as_deref() == Some("Å");
                        let lo = p.min.unwrap_or((p.value * 0.75).max(1.0));
                        let hi = p.max.unwrap_or(p.value * 1.25);
                        (k.clone(), lbl, is_len_a, p.value, lo, hi)
                    })
                    .collect()
            })
            .unwrap_or_default();
        (
            params,
            st.design_sweep.clone(),
            st.worker.is_busy(),
            st.length_unit,
            st.active_recipe.is_some(),
        )
    };

    if !has_recipe || param_entries.is_empty() {
        return with_control_size(ControlSize::Small, || {
            let msg = if !has_recipe {
                "Fork the active preset as a Recipe (or use File → New Machine…) to sweep parametric dimensions and auto-optimize clearances."
            } else {
                "This recipe has no sweepable parameters yet. Use Link Gap in Surface Chemistry, Weld & Scale to create shared parameters ready for sweeping."
            };
            let action_btn = if !has_recipe {
                button("Fork as Recipe")
                    .variant(ButtonVariant::Primary)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        if let Ok((name, toml)) =
                            state.borrow_mut().fork_preset_as_editable_recipe()
                        {
                            ui.preset_select.selected_signal().set(None);
                            ui.sync_recipe_editor_text(&toml);
                            if let Some(ref rec) = state.borrow().active_recipe {
                                ui.sync_recipe_param_inputs(rec);
                            }
                            ui.sync_selected_part_inputs(&state.borrow());
                            let _ = ui
                                .toasts
                                .success(format!("Forked '{name}' for Design Sweep"));
                            ui.bump_scene();
                        }
                    }))
                    .build()
                    .no_shrink()
            } else {
                button("Open Surface Chemistry")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        ui.sec_chemistry_open.set(true);
                        ui.sync_chemistry_preview(&state);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink()
            };
            hstack([
                label(msg)
                    .body()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                action_btn,
            ])
            .gap(Space::Md)
            .align(AlignItems::Center)
            .padding(Space::Md)
            .build()
            .key("design-sweep-empty")
            .fill_width()
        });
    }

    let param_labels: Vec<&str> = param_entries.iter().map(|(_, l, ..)| l.as_str()).collect();
    let cur_sel = ui
        .sweep_param_select
        .selected_signal()
        .get()
        .unwrap_or(0)
        .min(param_entries.len().saturating_sub(1));
    if ui.sweep_param_select.selected_signal().get_untracked() != Some(cur_sel) {
        ui.sweep_param_select.selected_signal().set(Some(cur_sel));
    }

    // Seed min/max inputs once when switching parameter or display unit.
    let active_key = param_entries[cur_sel].0.clone();
    let active_is_len_a = param_entries[cur_sel].2;
    {
        let mut last = ui.sweep_last_param.borrow_mut();
        if last.as_deref() != Some(active_key.as_str()) {
            let (_, _, is_len_a, cur_v, lo, hi) = &param_entries[cur_sel];
            let span_lo = (cur_v * 0.85).max(*lo);
            let span_hi = (cur_v * 1.15).min(*hi).max(span_lo + 1.0);
            if *is_len_a {
                ui.sweep_min_input.sync(unit.from_angstrom_f32(span_lo));
                ui.sweep_max_input.sync(unit.from_angstrom_f32(span_hi));
            } else {
                ui.sweep_min_input.sync(span_lo as f32);
                ui.sweep_max_input.sync(span_hi as f32);
            }
            *last = Some(active_key.clone());
        }
    }

    let entries_for_run = param_entries.clone();
    let (range_lo, range_hi, range_step) = if active_is_len_a {
        (
            unit.from_angstrom_f32(0.5).max(0.05),
            unit.from_angstrom_f32(200.0),
            unit.from_angstrom_f32(0.5).max(0.05),
        )
    } else {
        (0.5_f32, 200.0_f32, 0.5_f32)
    };
    let min_lbl = if active_is_len_a {
        format!("Min ({})", unit.suffix())
    } else {
        "Min".to_string()
    };
    let max_lbl = if active_is_len_a {
        format!("Max ({})", unit.suffix())
    } else {
        "Max".to_string()
    };
    let controls = with_control_size(ControlSize::Small, || {
        let mut items: Vec<View> = vec![
            label("Param").caption().secondary().build().no_shrink(),
            select_with_state(&param_labels, &ui.sweep_param_select)
                .build()
                .key("sweep-param-select")
                .with_style(|s| s.width(172.0).flex_shrink(0.0)),
            label(min_lbl).caption().secondary().build().no_shrink(),
            number_input(&ui.sweep_min_input)
                .key("sweep-min-input")
                .range(range_lo, range_hi)
                .step(range_step)
                .build()
                .with_style(|s| s.width(72.0).flex_shrink(0.0)),
            label(max_lbl).caption().secondary().build().no_shrink(),
            number_input(&ui.sweep_max_input)
                .key("sweep-max-input")
                .range(range_lo, range_hi)
                .step(range_step)
                .build()
                .with_style(|s| s.width(72.0).flex_shrink(0.0)),
            label("Steps").caption().secondary().build().no_shrink(),
            number_input(&ui.sweep_steps_input)
                .key("sweep-steps-input")
                .range(3.0, 11.0)
                .step(1.0)
                .build()
                .with_style(|s| s.width(56.0).flex_shrink(0.0)),
            Tooltip::new(
                "Evaluate Atomic DRC, min inter-part clearance, and potential energy across this parameter range",
            )
            .trigger(
                button("Run Sweep")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::ACTIVITY)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, entries_for_run], move || {
                        let idx = ui
                            .sweep_param_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0)
                            .min(entries_for_run.len().saturating_sub(1));
                        let key = entries_for_run[idx].0.clone();
                        let is_len_a = entries_for_run[idx].2;
                        let u = ui.length_unit.get_untracked();
                        let lo = if is_len_a {
                            u.to_angstrom_f64(ui.sweep_min_input.get_untracked())
                        } else {
                            f64::from(ui.sweep_min_input.get_untracked())
                        };
                        let hi = if is_len_a {
                            u.to_angstrom_f64(ui.sweep_max_input.get_untracked())
                        } else {
                            f64::from(ui.sweep_max_input.get_untracked())
                        };
                        let steps = ui
                            .sweep_steps_input
                            .get_untracked()
                            .round()
                            .clamp(3.0, 11.0) as usize;
                        state.borrow_mut().request_design_sweep(key, lo, hi, steps);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("sweep-run-btn"),
            )
            .build()
            .no_shrink(),
        ];

        if let Some(ref rep) = sweep_report
            && let Some(best_i) = rep.best_idx
            && let Some(best_pt) = rep.points.get(best_i)
        {
            let p_key = rep.param_name.clone();
            let best_val = best_pt.value;
            let best_disp = if rep.unit == "Å" {
                unit.format_angstrom(best_val)
            } else {
                format!("{best_val:.2}")
            };
            items.push(spacer().build());
            items.push(
                Tooltip::new(
                    "Snap the active recipe to the highest-scoring DRC-clean design point",
                )
                .trigger(
                    button(format!("Apply Optimal ({best_disp})"))
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CHECK_CIRCLE)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, p_key], move || {
                            apply_sweep_param(&p_key, best_val, &state, &ui);
                        }))
                        .build()
                        .key("sweep-apply-best-btn"),
                )
                .build()
                .no_shrink(),
            );
        }

        hstack(items)
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
            .build()
            .fill_width()
    });

    let body = if let Some(rep) = sweep_report {
        let chart = build_sweep_bar_chart(&rep, state, ui, tc.surface_elevated, tc.border);

        let mut table_rows: Vec<View> = Vec::with_capacity(rep.points.len() + 2);
        table_rows.push(
            hstack([
                label(rep.param_label.as_str())
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(86.0).flex_shrink(0.0)),
                label("ATOMS")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(68.0).flex_shrink(0.0)),
                label("MIN GAP")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(84.0).flex_shrink(0.0)),
                label("DRC")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(74.0).flex_shrink(0.0)),
                label("E/ATOM")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label("")
                    .caption()
                    .build()
                    .with_style(|s| s.width(68.0).flex_shrink(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        table_rows.push(divider().build());

        for (idx, pt) in rep.points.iter().enumerate() {
            let is_best = rep.best_idx == Some(idx);
            let p_key = rep.param_name.clone();
            let val = pt.value;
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
            let val_disp = if rep.unit == "Å" {
                unit.format_angstrom(val)
            } else {
                format!("{val:.2} {}", rep.unit)
            };
            table_rows.push(with_control_size(ControlSize::Small, || {
                hstack([
                    label(val_disp)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(86.0).flex_shrink(0.0)),
                    label(format_count(pt.atom_count))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(68.0).flex_shrink(0.0)),
                    label(gap_str)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(84.0).flex_shrink(0.0)),
                    View::new()
                        .with_style(|s| s.width(74.0).flex_shrink(0.0))
                        .child(drc_badge),
                    label(format!("{:.3} eV", pt.energy_per_atom_ev))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button(if is_best { "Best" } else { "Apply" })
                        .variant(if is_best {
                            ButtonVariant::Secondary
                        } else {
                            ButtonVariant::Ghost
                        })
                        .disabled(is_busy)
                        .on_click(clone!([state, ui, p_key], move || {
                            apply_sweep_param(&p_key, val, &state, &ui);
                        }))
                        .build()
                        .key(format!("sweep-apply-row-{idx}"))
                        .with_style(|s| s.width(64.0).flex_shrink(0.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .padding_edges(Space::Px(2.0), Space::Xs, Space::Px(2.0), Space::Xs)
                .build()
                .fill_width()
                .with_style(move |s| s.background(row_bg).corner_radius(Radius::Sm))
            }));
        }

        let table_scroll = scroll_view(
            vstack(table_rows)
                .gap(Space::Px(2.0))
                .align(AlignItems::Stretch)
                .build()
                .fill_width(),
        )
        .controller(&ui.sweep_scroll)
        .key_prefix("sweep-scroll")
        .fill()
        .build();

        columns([
            chart,
            View::new()
                .with_style(|s| {
                    s.column()
                        .flex_grow(1.0)
                        .min_width(0.0)
                        .min_height(0.0)
                        .overflow(Overflow::Hidden)
                })
                .child(table_scroll),
        ])
        .gap(Space::Md)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0).min_height(0.0).padding_edges(
                Space::Xs,
                Space::Md,
                Space::Sm,
                Space::Md,
            )
        })
        .fill_width()
    } else {
        label("Choose any recipe parameter above and click Run Sweep to map Atomic DRC, inter-part clearance, and energy/atom across the design space.")
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.padding(Space::Md))
    };

    vstack([controls, divider().build(), body])
        .gap(Space::Px(0.0))
        .align(AlignItems::Stretch)
        .build()
        .key("design-sweep-tab-body")
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
}

fn apply_sweep_param(
    param_name: &str,
    val: f64,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let toml_opt = {
        let mut st = state.borrow_mut();
        st.playbook_optimized = true;
        if let Some(ref mut rec) = st.active_recipe
            && rec.params.contains_key(param_name)
        {
            st.push_undo_snapshot();
        }
        if let Some(ref mut rec) = st.active_recipe
            && let Some(slot) = rec.params.get_mut(param_name)
        {
            slot.value = val;
            if let Some(mn) = slot.min
                && val < mn
            {
                slot.min = Some(val);
            }
            if let Some(mx) = slot.max
                && val > mx
            {
                slot.max = Some(val);
            }
            st.request_rebuild_preserving_undo(false);
        }
        st.active_recipe
            .as_ref()
            .and_then(|r| r.to_toml_string().ok())
    };
    if let Some(toml) = toml_opt {
        ui.sync_recipe_editor_text(&toml);
    }
    if let Some(ref rec) = state.borrow().active_recipe {
        ui.sync_recipe_param_inputs(rec);
    }
    ui.sync_selected_part_inputs(&state.borrow());
    let param_label = state
        .borrow()
        .active_recipe
        .as_ref()
        .and_then(|r| r.params.get(param_name))
        .and_then(|s| s.label.clone())
        .unwrap_or_else(|| param_name.to_string());
    let _ = ui
        .toasts
        .success(format!("Applied {param_label} = {val:.2}"));
    ui.bump_scene();
}

/// Interactive native column chart plotting Min Inter-Part Clearance (`Å`) per swept parameter
/// point (emerald = `0`-error DRC clean, crimson = clash, bright gold ring = optimal point).
fn build_sweep_bar_chart(
    rep: &DesignSweepReport,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    bg: Color,
    border: Color,
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let unit = state.borrow().length_unit;
    let max_gap = rep
        .points
        .iter()
        .filter_map(|p| p.min_clearance_a)
        .fold(4.2_f64, f64::max);
    let mut cols: Vec<View> = Vec::with_capacity(rep.points.len());
    for (idx, pt) in rep.points.iter().enumerate() {
        let gap = pt.min_clearance_a.unwrap_or(3.4);
        let frac = (gap / max_gap).clamp(0.12, 1.0) as f32;
        let bar_h = (frac * 86.0).max(8.0);
        let is_best = rep.best_idx == Some(idx);
        let fill = if pt.drc_errors > 0 {
            tc.error
        } else if is_best {
            tc.success
        } else if gap < 3.15 {
            tc.warning
        } else {
            tc.primary
        };
        let bar_border = if is_best {
            tc.warning
        } else {
            Color::TRANSPARENT
        };
        let p_key = rep.param_name.clone();
        let val = pt.value;
        let tick_text = if rep.unit == "Å" {
            format!("{:.2}", val * unit.factor_from_angstrom())
        } else {
            format!("{val:.1}")
        };
        let val_disp = if rep.unit == "Å" {
            unit.format_angstrom(val)
        } else {
            format!("{val:.2}{}", rep.unit)
        };
        let bar_tip = format!(
            "{} = {}: min gap {}, {} DRC {}",
            rep.param_label,
            val_disp,
            unit.format_angstrom(gap),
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
        .with_style(|s| s.height(114.0).width_percent(100.0));

        cols.push(
            Tooltip::new(bar_tip.clone())
                .trigger(
                    interactive_surface(col_view)
                        .key(format!("sweep-bar-{idx}"))
                        .role(Role::Button)
                        .label(bar_tip)
                        .on_click(clone!([state, ui, p_key], move || {
                            apply_sweep_param(&p_key, val, &state, &ui);
                        }))
                        .build()
                        .fill_width(),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        );
    }

    vstack([
        label(format!(
            "CLEARANCE TRADE SPACE · {} ({})",
            rep.param_label,
            unit.suffix()
        ))
        .caption()
        .tertiary()
        .build(),
        hstack(cols)
            .gap(Space::Xs)
            .align(AlignItems::End)
            .build()
            .fill_width(),
    ])
    .gap(Space::Px(4.0))
    .align(AlignItems::Stretch)
    .padding(Space::Sm)
    .build()
    .key("design-sweep-chart")
    .with_style(move |s| {
        s.width(340.0)
            .height(144.0)
            .background(bg)
            .border(1.0, border)
            .corner_radius(Radius::Sm)
            .flex_shrink(0.0)
    })
}

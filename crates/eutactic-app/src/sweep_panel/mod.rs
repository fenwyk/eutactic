//! Interactive **Parametric Design-Space Sweep, On-the-Fly GP Surrogate & Bayesian Optimizer**
//! tab (`Design` drawer tab `6`).
//!
//! Supports 1D and 2D sweeps over `[params.*]` in the active editable recipe off-thread,
//! evaluating Atomic DRC, minimum inter-part clearance, peak strain, optional rigid kinematic
//! PMF barriers, and optional 300 K thermal jitter. When the runtime pure-Rust Gaussian Process
//! surrogate (`0 KB` bundled weights, `< 5 ms` fit) is enabled, renders an interactive 2D
//! trade-space heatmap or 1D clearance chart with Constrained Expected Improvement suggestions,
//! `+1 Bayes Step (EI)` incremental refinement, and LOO-CV quality diagnostics.

mod charts;

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    DesignAxis, DesignObjective, DesignSweepConfig, DesignSweepMode, SampleProvenance,
    SurrogateKernel,
};
use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::layout::{columns, divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, number_input, select_with_state, toggle, with_control_size,
};

use crate::icons;
use crate::state::{LengthUnit, WorkbenchState, WorkbenchUi};

/// Parameter descriptor extracted from `active_recipe.params`.
type ParamEntry = (String, String, bool, f64, f64, f64);

/// Builds the **Design Sweep** drawer tab body.
pub fn build_design_sweep_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let (
        param_entries,
        sweep_report,
        is_busy,
        unit,
        has_recipe,
        has_mates,
        is_multipart,
        cur_coords_map,
    ) = {
        let st = state.borrow();
        let params: Vec<ParamEntry> = st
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
        let cur_map: Vec<(String, f64)> = st
            .active_recipe
            .as_ref()
            .map(|r| r.params.iter().map(|(k, p)| (k.clone(), p.value)).collect())
            .unwrap_or_default();
        (
            params,
            st.design_sweep.clone(),
            st.worker.is_busy(),
            st.length_unit,
            st.active_recipe.is_some(),
            !st.assembly.mates.is_empty(),
            st.assembly.parts.len() >= 2,
            cur_map,
        )
    };

    if !has_recipe || param_entries.is_empty() {
        return build_empty_sweep_state(state, ui, has_recipe, is_busy);
    }

    let param_labels: Vec<&str> = param_entries.iter().map(|(_, l, ..)| l.as_str()).collect();
    let cur_sel_x = ui
        .sweep_param_select
        .selected_signal()
        .get()
        .unwrap_or(0)
        .min(param_entries.len().saturating_sub(1));
    if ui.sweep_param_select.selected_signal().get_untracked() != Some(cur_sel_x) {
        ui.sweep_param_select.selected_signal().set(Some(cur_sel_x));
    }

    // Secondary axis selector: index 0 = "None (1D)", index 1.. = remaining parameters.
    let y_candidates: Vec<ParamEntry> = param_entries
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != cur_sel_x)
        .map(|(_, e)| e.clone())
        .collect();
    let mut y_labels: Vec<String> = Vec::with_capacity(y_candidates.len() + 1);
    y_labels.push("None (1D)".to_string());
    for (_, lbl, ..) in &y_candidates {
        y_labels.push(lbl.clone());
    }
    let y_label_refs: Vec<&str> = y_labels.iter().map(String::as_str).collect();
    let cur_sel_y = ui
        .sweep_param_y_select
        .selected_signal()
        .get()
        .unwrap_or(0)
        .min(y_candidates.len());
    if ui.sweep_param_y_select.selected_signal().get_untracked() != Some(cur_sel_y) {
        ui.sweep_param_y_select
            .selected_signal()
            .set(Some(cur_sel_y));
    }

    // Seed X and Y min/max inputs once when switching parameter or display unit.
    seed_bounds_input(
        &param_entries[cur_sel_x],
        &ui.sweep_last_param,
        &ui.sweep_min_input,
        &ui.sweep_max_input,
        unit,
    );
    let active_y_entry = cur_sel_y
        .checked_sub(1)
        .and_then(|i| y_candidates.get(i))
        .cloned();
    if let Some(ref y_entry) = active_y_entry {
        seed_bounds_input(
            y_entry,
            &ui.sweep_last_param_y,
            &ui.sweep_min_y_input,
            &ui.sweep_max_y_input,
            unit,
        );
    }

    let surrogate_on = ui.sweep_surrogate_toggle.get();
    let active_x_is_len = param_entries[cur_sel_x].2;
    let (range_lo_x, range_hi_x, range_step_x) = axis_input_range(active_x_is_len, unit);

    let entries_for_run = param_entries.clone();
    let y_cands_for_run = y_candidates.clone();

    let controls = with_control_size(ControlSize::Small, || {
        // Row 1: Parameter X (+ optional Parameter Y for 2D trade space) & Run button.
        let mut row1: Vec<View> = vec![
            label("Axis X").caption().secondary().build().no_shrink(),
            select_with_state(&param_labels, &ui.sweep_param_select)
                .label("Sweep axis X parameter")
                .build()
                .key("sweep-param-select")
                .with_style(|s| s.width(148.0).flex_shrink(0.0)),
            number_input(&ui.sweep_min_input)
                .key("sweep-min-input")
                .label("Axis X minimum")
                .range(range_lo_x, range_hi_x)
                .step(range_step_x)
                .build()
                .with_style(|s| s.width(64.0).flex_shrink(0.0)),
            label("–").caption().tertiary().build().no_shrink(),
            number_input(&ui.sweep_max_input)
                .key("sweep-max-input")
                .label("Axis X maximum")
                .range(range_lo_x, range_hi_x)
                .step(range_step_x)
                .build()
                .with_style(|s| s.width(64.0).flex_shrink(0.0)),
        ];

        if !y_candidates.is_empty() {
            row1.push(label("Axis Y").caption().secondary().build().no_shrink());
            row1.push(
                select_with_state(&y_label_refs, &ui.sweep_param_y_select)
                    .label("Sweep axis Y parameter")
                    .build()
                    .key("sweep-param-y-select")
                    .with_style(|s| s.width(132.0).flex_shrink(0.0)),
            );
            if let Some(ref y_entry) = active_y_entry {
                let (lo_y, hi_y, step_y) = axis_input_range(y_entry.2, unit);
                row1.push(
                    number_input(&ui.sweep_min_y_input)
                        .key("sweep-min-y-input")
                        .label("Axis Y minimum")
                        .range(lo_y, hi_y)
                        .step(step_y)
                        .build()
                        .with_style(|s| s.width(64.0).flex_shrink(0.0)),
                );
                row1.push(label("–").caption().tertiary().build().no_shrink());
                row1.push(
                    number_input(&ui.sweep_max_y_input)
                        .key("sweep-max-y-input")
                        .label("Axis Y maximum")
                        .range(lo_y, hi_y)
                        .step(step_y)
                        .build()
                        .with_style(|s| s.width(64.0).flex_shrink(0.0)),
                );
            }
        }

        row1.push(spacer().build());

        let run_label = if surrogate_on {
            "Run GP Optimize"
        } else {
            "Run Grid Sweep"
        };
        row1.push(
            Tooltip::new(if surrogate_on {
                "Evaluate initial space-filling designs, fit an online pure-Rust Gaussian Process (< 5 ms), and run Constrained Expected Improvement optimization"
            } else {
                "Evaluate Atomic DRC, min inter-part clearance, peak strain, and energy across a uniform deterministic grid"
            })
            .trigger(
                button(run_label)
                    .variant(ButtonVariant::Primary)
                    .icon(icons::ACTIVITY)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui, entries_for_run, y_cands_for_run], move || {
                        launch_design_sweep(&state, &ui, &entries_for_run, &y_cands_for_run);
                    }))
                    .build()
                    .key("sweep-run-btn"),
            )
            .build()
            .no_shrink(),
        );

        // Row 2: Objective, Init/BO budget, PMF/Jitter probes, GP opt-out toggle, +1 Bayes Step, Apply Optimal.
        let mut row2: Vec<View> = vec![
            label("Objective").caption().secondary().build().no_shrink(),
            select_with_state(DesignObjective::LABELS, &ui.sweep_objective_select)
                .label("Sweep objective")
                .build()
                .key("sweep-objective-select")
                .with_style(|s| s.width(164.0).flex_shrink(0.0)),
            label(if surrogate_on { "Init" } else { "Samples" })
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            number_input(&ui.sweep_steps_input)
                .key("sweep-steps-input")
                .label("Initial sweep samples")
                .range(3.0, 15.0)
                .step(1.0)
                .build()
                .with_style(|s| s.width(50.0).flex_shrink(0.0)),
        ];

        if surrogate_on {
            row2.push(label("EI Steps").caption().secondary().build().no_shrink());
            row2.push(
                number_input(&ui.sweep_bo_steps_input)
                    .key("sweep-bo-steps-input")
                    .label("Bayesian optimization steps")
                    .range(0.0, 12.0)
                    .step(1.0)
                    .build()
                    .with_style(|s| s.width(50.0).flex_shrink(0.0)),
            );
        }

        if has_mates {
            row2.push(
                Tooltip::new(
                    "Include fast rigid kinematic PMF barrier (meV) at every exact sample",
                )
                .trigger(
                    toggle(&ui.sweep_include_pmf_toggle, "PMF")
                        .build()
                        .key("sweep-pmf-toggle"),
                )
                .build()
                .no_shrink(),
            );
        }
        if is_multipart {
            row2.push(
                Tooltip::new("Include fast rigid 300 K 6×6 stiffness & thermal jitter (pm) at every exact sample")
                    .trigger(
                        toggle(&ui.sweep_include_jitter_toggle, "300 K Jitter")
                            .build()
                            .key("sweep-jitter-toggle"),
                    )
                    .build()
                    .no_shrink(),
            );
        }

        row2.push(
            Tooltip::new(eutactic_cad::DESIGN_SWEEP_SURROGATE_UI_EXPLANATION)
                .trigger(
                    toggle(&ui.sweep_surrogate_toggle, "GP Surrogate")
                        .on_change(clone!([state, ui], move |enabled| {
                            let mut st = state.borrow_mut();
                            st.use_design_sweep_surrogate = enabled;
                            st.preferences.use_design_sweep_surrogate = enabled;
                            st.save_preferences_if_enabled();
                            drop(st);
                            ui.prefs_design_surrogate_toggle.set(enabled);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("sweep-surrogate-toggle"),
                )
                .build()
                .no_shrink(),
        );

        row2.push(spacer().build());

        if let Some(ref rep) = sweep_report {
            if surrogate_on && let Some(top_sug) = rep.suggestions.first() {
                let next_coords = top_sug.coords.clone();
                let next_tip = format!(
                    "Evaluate the top Constrained Expected Improvement suggestion off-thread and refit the GP online ({})",
                    top_sug.reason
                );
                row2.push(
                    Tooltip::new(next_tip)
                        .trigger(
                            button("+1 Bayes Step")
                                .variant(ButtonVariant::Secondary)
                                .icon(icons::PLUS)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui, next_coords], move || {
                                    state.borrow_mut().request_design_sweep_append_point(
                                        next_coords.clone(),
                                        SampleProvenance::BayesianExpectedImprovement,
                                    );
                                    ui.bump_scene();
                                }))
                                .build()
                                .key("sweep-bayes-step-btn"),
                        )
                        .build()
                        .no_shrink(),
                );
            }

            if let Some(best_pt) = rep.best_point() {
                let axes_clone = rep.axes.clone();
                let best_coords = best_pt.coords.clone();
                let best_disp = format_coords_short(&rep.axes, &best_pt.coords, unit);
                row2.push(
                    Tooltip::new("Snap the active recipe to the highest-scoring exact DRC-clean design point")
                        .trigger(
                            button(format!("Apply Optimal ({best_disp})"))
                                .variant(ButtonVariant::Secondary)
                                .icon(icons::CHECK_CIRCLE)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui, axes_clone, best_coords], move || {
                                    apply_sweep_coords(&axes_clone, &best_coords, &state, &ui);
                                }))
                                .build()
                                .key("sweep-apply-best-btn"),
                        )
                        .build()
                        .no_shrink(),
                );
            }
        }

        vstack([
            hstack(row1)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            hstack(row2)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Stretch)
        .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
        .build()
        .fill_width()
    });

    let body = if let Some(rep) = sweep_report {
        let fixed_coords: Vec<f64> = rep
            .axes
            .iter()
            .map(|ax| {
                cur_coords_map
                    .iter()
                    .find(|(k, _)| k == &ax.name)
                    .map_or(0.5 * (ax.min + ax.max), |(_, v)| *v)
            })
            .collect();

        let visual_pane = if rep.axes.len() >= 2
            && surrogate_on
            && let Some(ref sur) = rep.surrogate
            && let Some(grid) = sur.evaluate_grid_2d(0, 1, &fixed_coords, 12, 12)
        {
            charts::build_trade_space_heatmap_2d(
                &rep,
                sur,
                &grid,
                state,
                ui,
                tc.surface_elevated,
                tc.border,
            )
        } else {
            charts::build_sweep_bar_chart(&rep, state, ui, tc.surface_elevated, tc.border)
        };

        let table_pane = charts::build_sweep_results_table(&rep, state, ui, is_busy, unit, &tc);

        columns([
            visual_pane,
            View::new()
                .with_style(|s| {
                    s.column()
                        .flex_grow(1.0)
                        .min_width(0.0)
                        .min_height(0.0)
                        .overflow(Overflow::Hidden)
                })
                .child(table_pane),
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
        vstack([
            label("Select 1 or 2 recipe parameters above and click Run GP Optimize to fit an online Gaussian Process surrogate from exact evaluations and suggest Expected-Improvement designs.")
                .caption()
                .secondary()
                .wrap()
                .build(),
            label(eutactic_cad::DESIGN_SWEEP_SURROGATE_UI_EXPLANATION)
                .caption()
                .tertiary()
                .wrap()
                .build(),
        ])
        .gap(Space::Xs)
        .padding(Space::Md)
        .build()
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

fn build_empty_sweep_state(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    has_recipe: bool,
    is_busy: bool,
) -> View {
    with_control_size(ControlSize::Small, || {
        let msg = if !has_recipe {
            "Fork the current assembly as an editable Recipe (or use File → New Machine…) to sweep 1D/2D parametric dimensions with the on-the-fly GP surrogate & Bayesian optimizer."
        } else {
            "This recipe has no sweepable parameters yet. Add a second part, use Link Gap in Surface Chemistry, or define parameters in the Recipe Editor."
        };
        let action_btn = if !has_recipe {
            button("Fork as Recipe")
                .variant(ButtonVariant::Primary)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let fork_res = state.borrow_mut().fork_preset_as_editable_recipe();
                    match fork_res {
                        Ok((name, toml)) => {
                            ui.preset_select.selected_signal().set(None);
                            ui.sync_recipe_editor_text(&toml);
                            {
                                let st = state.borrow();
                                if let Some(ref rec) = st.active_recipe {
                                    ui.sync_recipe_param_inputs(rec);
                                }
                                ui.sync_selected_part_inputs(&st);
                            }
                            let _ = ui
                                .toasts
                                .success(format!("Forked '{name}' for Design Sweep"));
                            ui.bump_scene();
                        }
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    }
                }))
                .build()
                .key("sweep-fork-recipe-btn")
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
    })
}

fn launch_design_sweep(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    entries: &[ParamEntry],
    y_candidates: &[ParamEntry],
) {
    let idx_x = ui
        .sweep_param_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0)
        .min(entries.len().saturating_sub(1));
    let u = ui.length_unit.get_untracked();
    let rec_opt = state.borrow().active_recipe.clone();
    let Some(rec) = rec_opt else {
        return;
    };

    let (ref key_x, _, is_len_x, ..) = entries[idx_x];
    let lo_x = read_axis_bound(&ui.sweep_min_input, is_len_x, u);
    let hi_x = read_axis_bound(&ui.sweep_max_input, is_len_x, u);
    let Ok(axis_x) = DesignAxis::from_recipe(&rec, key_x, lo_x, hi_x) else {
        let _ = ui
            .toasts
            .error("Axis X bounds must be distinct finite numbers.");
        return;
    };
    let mut axes = vec![axis_x];

    let idx_y = ui
        .sweep_param_y_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0);
    if let Some(y_entry) = idx_y.checked_sub(1).and_then(|i| y_candidates.get(i)) {
        let lo_y = read_axis_bound(&ui.sweep_min_y_input, y_entry.2, u);
        let hi_y = read_axis_bound(&ui.sweep_max_y_input, y_entry.2, u);
        match DesignAxis::from_recipe(&rec, &y_entry.0, lo_y, hi_y) {
            Ok(axis_y) => axes.push(axis_y),
            Err(_) => {
                let _ = ui
                    .toasts
                    .error("Axis Y bounds must be distinct finite numbers.");
                return;
            }
        }
    }

    let surrogate_on = ui.sweep_surrogate_toggle.get_untracked();
    let obj_idx = ui
        .sweep_objective_select
        .selected_signal()
        .get_untracked()
        .unwrap_or(0);
    let init_samples = ui
        .sweep_steps_input
        .get_untracked()
        .round()
        .clamp(3.0, 15.0) as usize;
    let bo_steps = if surrogate_on {
        ui.sweep_bo_steps_input
            .get_untracked()
            .round()
            .clamp(0.0, 12.0) as usize
    } else {
        0
    };

    let cfg = DesignSweepConfig {
        mode: if surrogate_on {
            DesignSweepMode::SurrogateBayesOpt
        } else {
            DesignSweepMode::UniformGridOnly
        },
        objective: DesignObjective::from_index(obj_idx),
        kernel: SurrogateKernel::Matern52,
        init_samples,
        bo_steps,
        include_pmf: ui.sweep_include_pmf_toggle.get_untracked(),
        pmf_samples: 9,
        include_thermal_jitter: ui.sweep_include_jitter_toggle.get_untracked(),
        max_atoms: 400_000,
    };

    state.borrow_mut().request_design_sweep(axes, cfg);
    ui.bump_scene();
}

fn seed_bounds_input(
    entry: &ParamEntry,
    last_slot: &Rc<RefCell<Option<String>>>,
    min_input: &lumina_ui::widgets::NumberInputState,
    max_input: &lumina_ui::widgets::NumberInputState,
    unit: LengthUnit,
) {
    let mut last = last_slot.borrow_mut();
    if last.as_deref() != Some(entry.0.as_str()) {
        let (_, _, is_len_a, cur_v, lo, hi) = entry;
        let span_lo = (cur_v * 0.88).max(*lo);
        let span_hi = (cur_v * 1.12).min(*hi).max(span_lo + 0.5);
        if *is_len_a {
            min_input.sync(unit.from_angstrom_f32(span_lo));
            max_input.sync(unit.from_angstrom_f32(span_hi));
        } else {
            min_input.sync(span_lo as f32);
            max_input.sync(span_hi as f32);
        }
        *last = Some(entry.0.clone());
    }
}

fn axis_input_range(is_len_a: bool, unit: LengthUnit) -> (f32, f32, f32) {
    if is_len_a {
        (
            unit.from_angstrom_f32(0.5).max(0.05),
            unit.from_angstrom_f32(250.0),
            unit.from_angstrom_f32(0.5).max(0.05),
        )
    } else {
        (-500.0_f32, 500.0_f32, 0.5_f32)
    }
}

fn read_axis_bound(
    input: &lumina_ui::widgets::NumberInputState,
    is_len_a: bool,
    unit: LengthUnit,
) -> f64 {
    if is_len_a {
        unit.to_angstrom_f64(input.get_untracked())
    } else {
        f64::from(input.get_untracked())
    }
}

pub(super) fn apply_sweep_coords(
    axes: &[DesignAxis],
    coords: &[f64],
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let toml_opt = {
        let mut st = state.borrow_mut();
        st.playbook_optimized = true;
        if st.active_recipe.is_some() {
            st.push_undo_snapshot();
        }
        if let Some(ref mut rec) = st.active_recipe {
            for (ax, &val) in axes.iter().zip(coords.iter()) {
                if let Some(slot) = rec.params.get_mut(&ax.name) {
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
                }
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
    let summary = {
        let st = state.borrow();
        if let Some(ref rec) = st.active_recipe {
            ui.sync_recipe_param_inputs(rec);
        }
        ui.sync_selected_part_inputs(&st);
        format_coords_short(axes, coords, st.length_unit)
    };
    let _ = ui.toasts.success(format!("Applied {summary}"));
    ui.bump_scene();
}

pub(super) fn format_axis_val(ax: &DesignAxis, val: f64, unit: LengthUnit) -> String {
    if ax.unit == "Å" {
        unit.format_angstrom(val)
    } else if ax.unit.is_empty() {
        format!("{val:.2}")
    } else {
        format!("{val:.2}{}", ax.unit)
    }
}

pub(super) fn format_coords_short(axes: &[DesignAxis], coords: &[f64], unit: LengthUnit) -> String {
    axes.iter()
        .zip(coords.iter())
        .map(|(ax, &v)| format_axis_val(ax, v, unit))
        .collect::<Vec<_>>()
        .join(", ")
}

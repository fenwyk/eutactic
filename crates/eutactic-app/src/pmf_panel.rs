//! Interactive Kinematic Potential of Mean Force (PMF) energy-barrier chart tab.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, JustifyContent, Overflow, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::{ThemeContext, tinted_surface};
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, interactive_surface, select_with_state, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Builds the **Kinematic PMF** tab body inside the bottom analysis drawer.
pub fn build_pmf_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (has_mate, mate_names, mate_name, active_coord, pmf, is_busy, model_label, unit) = {
        let st = state.borrow();
        let names: Vec<String> = st
            .assembly
            .mates
            .iter()
            .map(|m| m.name().to_string())
            .collect();
        let mate = st
            .clamped_mate_index()
            .and_then(|idx| st.assembly.mates.get(idx));
        let has = mate.and_then(|m| m.scalar_range()).is_some();
        let name = mate.map_or_else(String::new, |m| m.name().to_string());
        let coord = mate.and_then(|m| m.scalar_range()).map(|(v, _, _, _)| v);
        (
            has,
            names,
            name,
            coord,
            st.pmf_curve.clone(),
            st.worker.is_busy(),
            st.effective_force_model_label(),
            st.length_unit,
        )
    };

    if !has_mate {
        return View::new()
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .gap(Space::Sm)
                    .padding(Space::Md)
            })
            .children(vec![
                label("This assembly has no movable kinematic mate to sweep.")
                    .body()
                    .secondary()
                    .build(),
                with_control_size(ControlSize::Small, || {
                    button("Open Click-to-Mate in Inspector")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::CROSSHAIR)
                        .on_click(clone!([ui], move || {
                            ui.sec_mate_open.set(true);
                            ui.bump_scene();
                        }))
                        .build()
                }),
            ]);
    }

    let format_coord = |val: f64, unit_lbl: &str| -> String {
        if unit_lbl == "Å" {
            unit.format_angstrom(val)
        } else {
            format!("{val:.1}{unit_lbl}")
        }
    };

    let action_bar = with_control_size(ControlSize::Small, || {
        let summary_txt = match &pmf {
            Some(c) => {
                let kt = c.barrier_ev / 0.025_852;
                let barrier_str = if c.barrier_ev < 0.1 {
                    format!("{:.2} meV ({:.2} kT @ 300 K)", c.barrier_ev * 1_000.0, kt)
                } else {
                    format!("{:.3} eV ({:.1} kT @ 300 K)", c.barrier_ev, kt)
                };
                format!(
                    "[{}] {} · Barrier {} · Min {} · Max {}",
                    model_label,
                    c.mate_name,
                    barrier_str,
                    format_coord(c.min_coordinate, &c.unit_label),
                    format_coord(c.max_coordinate, &c.unit_label),
                )
            }
            None => format!(
                "[{}] Sweep {} across its full range to measure the steric sliding energy barrier.",
                model_label, mate_name
            ),
        };

        let mut items: Vec<View> = Vec::new();
        if mate_names.len() > 1 {
            let name_refs: Vec<&str> = mate_names.iter().map(String::as_str).collect();
            items.push(
                select_with_state(&name_refs, &ui.mate_select)
                    .label("PMF mate")
                    .in_toolbar()
                    .on_change(clone!([state, ui], move |idx, _| {
                        let mut st = state.borrow_mut();
                        st.active_mate_idx = idx;
                        st.view.active_mate_idx = idx;
                        st.pmf_curve = None;
                        st.pulse_mate_gizmo();
                        st.gpu_dirty = true;
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("pmf-mate-select")
                    .no_shrink(),
            );
        }
        items.push(
            Tooltip::new(if is_busy {
                "Waiting for the active background calculation to finish"
            } else {
                "Sweep the active kinematic mate across 19 poses to measure its sliding energy barrier"
            })
            .trigger(
                button(if is_busy {
                    "Computing…"
                } else {
                    "Compute PMF Sweep"
                })
                .variant(ButtonVariant::Primary)
                .icon(icons::ACTIVITY)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().request_pmf_sweep(19);
                    ui.bump_scene();
                }))
                .build(),
            )
            .build()
            .no_shrink(),
        );
        items.push(
            label(summary_txt)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        );
        items.push(spacer().build());

        hstack(items)
            .gap(Space::Md)
            .align(AlignItems::Center)
            .padding_edges(Space::Sm, Space::Md, Space::Xs, Space::Md)
            .build()
            .no_shrink()
    });

    let chart = match pmf {
        Some(curve) if !curve.samples.is_empty() => {
            let max_delta = curve.barrier_ev.max(1e-6);
            let bar_tint = tinted_surface(tc.primary, tc.surface, 0.30, 0.0);
            let mut cols: Vec<View> = Vec::with_capacity(curve.samples.len());
            for (idx, sample) in curve.samples.iter().enumerate() {
                let frac = (sample.delta_ev / max_delta).clamp(0.04, 1.0) as f32;
                let bar_h = (frac * 72.0).max(4.0);
                let is_near_active = active_coord.is_some_and(|c| {
                    (c - sample.coordinate).abs()
                        < 0.5
                            * ((curve.samples.last().map_or(1.0, |s| s.coordinate)
                                - curve.samples.first().map_or(0.0, |s| s.coordinate))
                            .abs()
                                / curve.samples.len().max(1) as f64)
                                .max(1.0)
                });
                let fill = if is_near_active {
                    tc.primary
                } else {
                    bar_tint.background
                };
                let coord = sample.coordinate;
                let spoken = format!(
                    "Pose {}: relative energy {:.2} meV",
                    format_coord(coord, &curve.unit_label),
                    sample.delta_ev * 1_000.0
                );

                let bar = View::new().with_style(move |s| {
                    s.width_percent(100.0)
                        .height(bar_h)
                        .background(fill)
                        .corner_radius(lumina::Radius::Sm)
                });
                let tick_lbl =
                    if idx == 0 || idx == curve.samples.len() - 1 || idx == curve.samples.len() / 2
                    {
                        format_coord(coord, &curve.unit_label)
                    } else {
                        String::new()
                    };

                let col_inner = vstack([
                    spacer().build(),
                    bar,
                    label(tick_lbl)
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.height(16.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.height(98.0).width_percent(100.0));

                cols.push(
                    Tooltip::new(spoken.clone())
                        .trigger(
                            interactive_surface(col_inner)
                                .key(format!("pmf-col-{idx}"))
                                .role(Role::Button)
                                .label(spoken)
                                .on_click(clone!([state, ui], move || {
                                    ui.mate_val.set(coord as f32);
                                    let mut st = state.borrow_mut();
                                    if let Some(m_idx) = st.clamped_mate_index() {
                                        st.jump_mate_scalar(m_idx, coord);
                                    }
                                    drop(st);
                                    ui.bump_scene();
                                }))
                                .build()
                                .fill_width(),
                        )
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                );
            }

            hstack(cols)
                .gap(Space::Xs)
                .align(AlignItems::End)
                .padding_edges(Space::Xs, Space::Md, Space::Sm, Space::Md)
                .build()
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(0.0)
                        .min_height(0.0)
                        .width_percent(100.0)
                        .overflow(Overflow::Hidden)
                })
        }
        _ => View::new()
            .key("pmf-empty-hint")
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .padding(Space::Md)
            })
            .child(
                label(
                    "Click “Compute PMF Sweep” to evaluate the sliding energy corrugation profile.",
                )
                .caption()
                .secondary()
                .build(),
            ),
    };

    vstack([action_bar, chart])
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

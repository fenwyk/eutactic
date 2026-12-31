//! Relaxed-Structure Round-Trip Verification modal (`File → Compare Relaxed Structure…`, `⇧⌘L`).
//!
//! Displays overall & per-part RMSD drift, covalent bond formation/cleavage, and before→after
//! Atomic DRC & minimum clearance deltas for structures returned from LAMMPS or SAMSON, with
//! one-click **Inspect Worst Atom** and **Apply Relaxed Coordinates** actions.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::RoundTripVerdict;
use lumina::{AlignItems, Radius, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, dialog_shell, scroll_view,
    with_control_size,
};

use crate::icons;
use crate::renderer::ViewportLens;
use crate::state::{WorkbenchState, WorkbenchUi, format_count};

/// Builds the Relaxed-Structure Verification modal when `ui.roundtrip_open` is `true`.
pub fn build_roundtrip_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.roundtrip_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.roundtrip_open)
        .key("roundtrip-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(clone!([ui], move || {
            ui.roundtrip_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_roundtrip_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for Relaxed-Structure Verification (exposed for headless tests).
pub fn build_roundtrip_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let (report_opt, unit) = {
        let st = state.borrow();
        (st.roundtrip_report.clone(), st.length_unit)
    };

    let Some(rep) = report_opt else {
        let empty_body = with_control_size(ControlSize::Small, || {
            vstack([
                label("Load a relaxed LAMMPS or SAMSON structure (.mol2, .pdb, .xyz, .data, .lammpstrj) to verify atomic drift, bond survival, and clearance deltas against your CAD assembly.")
                    .body()
                    .secondary()
                    .wrap()
                    .build(),
                hstack([
                    button("Load Relaxed Structure…")
                        .variant(ButtonVariant::Primary)
                        .icon(icons::FOLDER_OPEN)
                        .on_click(clone!([state, ui], move || {
                            ui.compare_relaxed_structure_via_dialog(&state);
                        }))
                        .build()
                        .key("roundtrip-load-relaxed-btn"),
                    spacer().build(),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            ])
            .gap(Space::Md)
            .build()
            .fill_width()
        });
        return dialog_shell("Relaxed-Structure Verification", empty_body)
            .size(560.0, 240.0)
            .body_padding(Space::Md)
            .confirm_label("Done")
            .on_confirm(clone!([ui], move || {
                ui.roundtrip_open.set(false);
            }))
            .build();
    };

    let verdict_variant = match rep.verdict {
        RoundTripVerdict::Intact => BadgeVariant::Success,
        RoundTripVerdict::DriftWarning => BadgeVariant::Warning,
        RoundTripVerdict::StructuralFailure => BadgeVariant::Error,
    };

    let worst_idx = rep.max_disp_atom_idx;
    let body = with_control_size(ControlSize::Small, || {
        let status_row = hstack([
            label(format!(
                "Source: {} ({} atoms)",
                rep.source_filename,
                format_count(rep.atom_count)
            ))
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            badge(rep.verdict.display_name())
                .variant(verdict_variant)
                .build()
                .key("roundtrip-verdict-badge")
                .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let clr_before = rep
            .cad_min_clearance_a
            .map_or_else(|| "—".to_string(), |v| unit.format_angstrom(v));
        let clr_after = rep
            .relaxed_min_clearance_a
            .map_or_else(|| "—".to_string(), |v| unit.format_angstrom(v));

        let kpi_row_1 = hstack([
            metric_tile(
                "Overall RMSD",
                unit.format_angstrom(rep.overall_rmsd_a),
                "Root-Mean-Square Deviation: average atomic displacement from ideal CAD geometry after LAMMPS/SAMSON relaxation.",
                tc.surface_elevated,
                tc.border,
            ),
            metric_tile(
                "p95 Drift",
                unit.format_angstrom(rep.p95_disp_a),
                "95th-percentile atomic displacement: shows bulk structural distortion without being skewed by a few corner atoms.",
                tc.surface_elevated,
                tc.border,
            ),
            metric_tile(
                format!("Max Drift (#{})", worst_idx + 1),
                unit.format_angstrom(rep.max_disp_a),
                "Largest single-atom displacement in the assembly. Click 'Inspect Worst Atom' below to focus the 3D camera on it.",
                tc.surface_elevated,
                tc.border,
            ),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Stretch)
        .build()
        .fill_width();

        let kpi_row_2 = hstack([
            metric_tile(
                "Bond Graph Diff",
                format!(
                    "+{} formed / -{} broken",
                    rep.bonds_formed, rep.bonds_broken
                ),
                "Covalent bonds created (+) or broken (-) during relaxation. Non-zero values warn of unintended cold-welding or bond fracture.",
                tc.surface_elevated,
                tc.border,
            ),
            metric_tile(
                "Atomic DRC Errors",
                format!("{} → {}", rep.cad_drc_errors, rep.relaxed_drc_errors),
                "Hard design-rule violations (steric clashes, dangling bonds, over-coordination) before vs. after relaxation.",
                tc.surface_elevated,
                tc.border,
            ),
            metric_tile(
                "Min Inter-Part Gap",
                format!("{clr_before} → {clr_after}"),
                format!(
                    "Closest surface-to-surface gap between separate moving parts before vs. after relaxation (ideal sliding band: {}–{}).",
                    unit.format_angstrom(3.2),
                    unit.format_angstrom(3.8),
                ),
                tc.surface_elevated,
                tc.border,
            ),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Stretch)
        .build()
        .fill_width();

        let mut part_rows: Vec<View> = Vec::with_capacity(rep.parts.len() + 2);
        part_rows.push(
            hstack([
                label("PART")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label("RMSD")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                label("MAX")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                label("COM SHIFT")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.width(82.0).flex_shrink(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        part_rows.push(divider().build());
        for p in &rep.parts {
            part_rows.push(
                hstack([
                    label(format!("{} ({})", p.name, format_count(p.atom_count)))
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    label(unit.format_angstrom(p.rmsd_a))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                    label(unit.format_angstrom(p.max_disp_a))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(76.0).flex_shrink(0.0)),
                    label(unit.format_angstrom(p.com_shift_a))
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(82.0).flex_shrink(0.0)),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }

        let content = vstack([
            status_row,
            kpi_row_1,
            kpi_row_2,
            label("PER-PART STRUCTURAL DRIFT")
                .caption()
                .secondary()
                .build(),
            vstack(part_rows).gap(Space::Xs).build().fill_width(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width()
        .with_style(|s| s.padding_right(Space::Md))
        .key("roundtrip-report-body");

        scroll_view(content)
            .controller(&ui.roundtrip_scroll)
            .key_prefix("roundtrip-scroll")
            .fill()
            .build()
    });

    let inspect_btn = Tooltip::new(
        "Close this dialog, select the highest-drift atom, and focus the 3D camera directly on it.",
    )
    .trigger(
        button(format!("Inspect Worst Atom (#{})", worst_idx + 1))
            .variant(ButtonVariant::Ghost)
            .icon(icons::CROSSHAIR)
            .on_click(clone!([state, ui], move || {
                {
                    let mut st = state.borrow_mut();
                    st.select_atom_for_caliper(Some(worst_idx), false);
                    st.focus_atom(worst_idx);
                }
                ui.roundtrip_open.set(false);
                ui.bump_scene();
            }))
            .build()
            .key("roundtrip-inspect-worst-btn"),
    )
    .build();

    let drift_lens_btn = Tooltip::new(format!(
        "Color every atom in the 3D viewport by its displacement from ideal CAD (cool slate {} → amber {} → crimson ≥ {}).",
        unit.format_angstrom(0.0),
        unit.format_angstrom(0.2),
        unit.format_angstrom(0.5),
    ))
    .trigger(
        button("3D Drift Map")
            .variant(ButtonVariant::Secondary)
            .icon(icons::ACTIVITY)
            .on_click(clone!([state, ui], move || {
                {
                    let mut st = state.borrow_mut();
                    st.view.lens = ViewportLens::RelaxedDrift;
                    st.gpu_dirty = true;
                }
                ui.lens_select
                    .selected_signal()
                    .set(Some(ViewportLens::RelaxedDrift as usize));
                ui.roundtrip_open.set(false);
                let _ = ui
                    .toasts
                    .info("Switched 3D viewport to Relaxed Drift heatmap");
                ui.bump_scene();
            }))
            .build()
            .key("roundtrip-drift-lens-btn"),
    )
    .build();

    let (dlg_w, dlg_h) = crate::theme::clamped_dialog_size(640.0, 490.0, 820.0, 680.0);
    dialog_shell("Relaxed-Structure Verification", body)
        .subtitle(
            "Quantitative LAMMPS / SAMSON round-trip check against ideal CAD geometry and Atomic DRC.",
        )
        .size(dlg_w, dlg_h)
        .body_padding(Space::Md)
        .footer_leading(
            hstack([inspect_btn, drift_lens_btn, spacer().build()])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build(),
        )
        .cancel_label("Close")
        .confirm_label("Apply Relaxed Coordinates")
        .on_cancel(clone!([ui], move || {
            ui.roundtrip_open.set(false);
        }))
        .on_confirm(clone!([state, ui], move || {
            let applied = state.borrow_mut().apply_roundtrip_relaxed_coordinates();
            match applied {
                Ok(msg) => {
                    ui.roundtrip_open.set(false);
                    let _ = ui.toasts.success(msg);
                }
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
            ui.bump_scene();
        }))
        .build()
}

fn metric_tile(
    title: impl Into<String>,
    val: impl Into<String>,
    tip: impl Into<String>,
    bg: lumina::Color,
    border: lumina::Color,
) -> View {
    Tooltip::new(tip.into())
        .trigger(
            vstack([
                label(title.into()).caption().secondary().build(),
                label(val.into()).body().monospace().tabular_nums().build(),
            ])
            .gap(Space::Px(2.0))
            .build()
            .fill_width()
            .with_style(move |s| {
                s.background(bg)
                    .border(1.0, border)
                    .corner_radius(Radius::Sm)
                    .padding_edges(Space::Sm, Space::Sm, Space::Sm, Space::Sm)
            }),
        )
        .build()
        .with_style(|s| s.flex(1.0).min_width(0.0))
}

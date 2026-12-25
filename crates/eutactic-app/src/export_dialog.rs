//! Export to LAMMPS modal built with `lumina-ui`'s `dialog_shell` and cancel-safe snapshots.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::{LammpsPotential, export_extxyz, export_lammps_deck};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, dialog_shell, number_input, select_with_state,
    with_control_size,
};

use crate::platform_io;
use crate::state::{ExportDraft, WorkbenchState, WorkbenchUi, format_count};

const POTENTIAL_OPTIONS: &[&str] = &[
    LammpsPotential::Airebo.display_name(),
    LammpsPotential::AireboMorse.display_name(),
    LammpsPotential::Tersoff.display_name(),
];

/// Builds the Export to LAMMPS modal overlay when `ui.export_open` is `true`.
pub fn build_export_modal(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> Option<View> {
    if !ui.export_open.get() {
        return None;
    }

    let shell = build_export_shell(state, ui);
    let shell_cell = Rc::new(RefCell::new(Some(shell)));
    let modal = Modal::new(&ui.export_open)
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_export_dialog(&state);
        }))
        .content(move || shell_cell.borrow_mut().take().unwrap_or_default())
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` view for the Export modal (exposed directly for headless layout tests).
pub fn build_export_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (asm_name, atom_count, drc_errors) = {
        let st = state.borrow();
        (
            st.assembly.name.clone(),
            st.assembly.atoms.len(),
            st.drc.error_count,
        )
    };

    let body = with_control_size(ControlSize::Small, || {
        let mut rows: Vec<View> = Vec::new();
        rows.push(
            label(format!(
                "Export {} ({} atoms) as a runnable LAMMPS deck (data file + minimization, NVT, and NVE script).",
                asm_name,
                format_count(atom_count)
            ))
            .body()
            .secondary()
            .build(),
        );

        if drc_errors > 0 {
            rows.push(
                lumina_ui::widgets::alert(format!(
                    "This assembly currently has {drc_errors} Atomic DRC errors. Resolve clashes or dangling valences before trusting MD results."
                ))
                .variant(lumina_ui::widgets::AlertVariant::Warning)
                .build(),
            );
        }

        rows.push(
            vstack([
                label("Interatomic potential").caption().secondary().build(),
                select_with_state(POTENTIAL_OPTIONS, &ui.export_pot_select)
                    .build()
                    .fill_width(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                label("Equilibration temperature (K)")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.export_temp_input)
                    .key("export-temp")
                    .range(1.0, 3_000.0)
                    .step(10.0)
                    .build()
                    .with_style(|s| s.width(108.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        rows.push(
            hstack([
                label("NVT & NVE verification steps")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.export_steps_input)
                    .key("export-steps")
                    .range(0.0, 500_000.0)
                    .step(500.0)
                    .build()
                    .with_style(|s| s.width(108.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        vstack(rows).gap(Space::Md).build().fill_width()
    });

    let xyz_button = button("Export Extended XYZ…")
        .variant(ButtonVariant::Ghost)
        .on_click(clone!([state, ui], move || {
            let (content, default_name) = {
                let st = state.borrow();
                let slug = st.params.kind().cli_slug();
                (
                    export_extxyz(&st.assembly, Some(&st.drc)),
                    format!("{slug}.xyz"),
                )
            };
            match platform_io::save_extxyz_file(&default_name, &content) {
                Ok(Some(dest)) => {
                    let _ = ui
                        .toasts
                        .success(format!("Exported Extended XYZ to {dest}"));
                    ui.export_open.set(false);
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
        }))
        .build();

    dialog_shell("Export to LAMMPS", body)
        .subtitle("Generates coordinate data and simulation script at the active kinematic pose")
        .size(520.0, 380.0)
        .footer_leading(xyz_button)
        .cancel_label("Cancel")
        .confirm_label("Export Deck…")
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_export_dialog(&state);
        }))
        .on_confirm(clone!([state, ui], move || {
            let draft = ExportDraft {
                potential_idx: ui
                    .export_pot_select
                    .selected_signal()
                    .get_untracked()
                    .unwrap_or(0),
                temperature_k: ui.export_temp_input.get_untracked(),
                steps: ui.export_steps_input.get_untracked(),
            };
            let opts = draft.to_options();
            let result = {
                let st = state.borrow();
                export_lammps_deck(&st.assembly, &opts)
            };
            match result {
                Ok(deck) => match platform_io::save_lammps_deck(&deck) {
                    Ok(Some(dest)) => {
                        state.borrow_mut().export_snapshot = None;
                        ui.export_open.set(false);
                        let _ = ui.toasts.success(format!("Exported LAMMPS deck to {dest}"));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                },
                Err(err) => {
                    let _ = ui.toasts.error(err.to_string());
                }
            }
        }))
        .build()
}

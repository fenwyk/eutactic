//! Export to LAMMPS modal built with `lumina-ui`'s `dialog_shell` and cancel-safe snapshots.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::{
    LammpsPotential, StericCalibrationConfig, calibrate_steric_cell,
    calibrate_steric_cell_with_delta, export_extxyz,
};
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
    LammpsPotential::BondedMolecular.display_name(),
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

        let gromacs_btn = button("GROMACS (.gro + .top)…")
            .variant(ButtonVariant::Secondary)
            .on_click(clone!([state, ui], move || {
                let res = {
                    let st = state.borrow();
                    platform_io::save_gromacs_streaming(&st.assembly)
                };
                match res {
                    Ok(Some((dest, rep))) => {
                        state.borrow_mut().export_snapshot = None;
                        ui.export_open.set(false);
                        let _ = ui.toasts.success(format!(
                            "Exported GROMACS ({} atoms · {} bonds · {} angles · {} dihedrals) to {dest}",
                            format_count(rep.atoms),
                            format_count(rep.bonds),
                            format_count(rep.angles),
                            format_count(rep.dihedrals),
                        ));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
            }))
            .build()
            .with_style(|s| s.flex_grow(1.0))
            .key("export-gromacs-btn");

        let psf_btn = button("OpenMM / NAMD (.psf + .pdb)…")
            .variant(ButtonVariant::Secondary)
            .on_click(clone!([state, ui], move || {
                let res = {
                    let st = state.borrow();
                    platform_io::save_psf_pdb_streaming(&st.assembly)
                };
                match res {
                    Ok(Some((dest, rep))) => {
                        state.borrow_mut().export_snapshot = None;
                        ui.export_open.set(false);
                        let _ = ui.toasts.success(format!(
                            "Exported X-PLOR PSF ({} atoms · {} bonds · {} angles · {} dihedrals) to {dest}",
                            format_count(rep.atoms),
                            format_count(rep.bonds),
                            format_count(rep.angles),
                            format_count(rep.dihedrals),
                        ));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
            }))
            .build()
            .with_style(|s| s.flex_grow(1.0))
            .key("export-psf-btn");

        rows.push(
            vstack([
                label("Streaming MD Topologies (Bonds · Angles · Dihedrals)")
                    .caption()
                    .secondary()
                    .build(),
                hstack([gromacs_btn, psf_btn])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width(),
        );

        vstack(rows).gap(Space::Md).build().fill_width()
    });

    let has_mate = state
        .borrow()
        .assembly
        .mates
        .first()
        .and_then(|m| m.scalar_range())
        .is_some();

    let xyz_button = button("Extended XYZ…")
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

    let steric_button = button("steric PDK JSON…")
        .variant(ButtonVariant::Ghost)
        .disabled(!has_mate)
        .on_click(clone!([state, ui], move || {
            let (asm, slug, active_delta, model_lbl) = {
                let st = state.borrow();
                let (d, _) = st.active_delta_for_assembly(&st.assembly);
                (
                    st.assembly.clone(),
                    st.params.kind().cli_slug(),
                    d,
                    st.effective_force_model_label(),
                )
            };
            let cfg = StericCalibrationConfig {
                name: format!("eutactic-{slug}-300k"),
                samples: 19,
                relax_steps: 12,
                ..StericCalibrationConfig::default()
            };
            let cal_res = if let Some(ref delta) = active_delta {
                calibrate_steric_cell_with_delta(&asm, 0, &cfg, delta)
            } else {
                calibrate_steric_cell(&asm, 0, &cfg)
            };
            match cal_res.and_then(|r| {
                let json = r.to_steric_json()?;
                Ok((r, json))
            }) {
                Ok((report, json)) => {
                    let fname = format!("{slug}_calibrated.json");
                    match platform_io::save_json_file(&fname, &json) {
                        Ok(Some(dest)) => {
                            let _ = ui.toasts.success(format!(
                                "Exported steric PDK [{model_lbl}] ({:.1} N/m, R² = {:.3}) to {dest}",
                                report.material.steric_stiffness_npm,
                                report.material.pmf_fit.map_or(0.0, |f| f.r_squared)
                            ));
                            ui.export_open.set(false);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    }
                }
                Err(err) => {
                    let _ = ui.toasts.error(err.to_string());
                }
            }
        }))
        .build();

    let leading_actions = hstack([xyz_button, steric_button])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build();

    dialog_shell("Export Assembly", body)
        .subtitle(
            "Streams LAMMPS, GROMACS, and OpenMM/NAMD topologies, Extended XYZ, or steric PDK JSON",
        )
        .size(580.0, 450.0)
        .footer_leading(leading_actions)
        .cancel_label("Cancel")
        .confirm_label("Export LAMMPS…")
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
                platform_io::save_lammps_deck_streaming(&st.assembly, &opts)
            };
            match result {
                Ok(Some((dest, rep))) => {
                    state.borrow_mut().export_snapshot = None;
                    ui.export_open.set(false);
                    let detail = if rep.bonds > 0 {
                        format!(
                            " ({} atoms · {} bonds · {} angles · {} dihedrals)",
                            format_count(rep.atoms),
                            format_count(rep.bonds),
                            format_count(rep.angles),
                            format_count(rep.dihedrals),
                        )
                    } else {
                        format!(" ({} atoms)", format_count(rep.atoms))
                    };
                    let _ = ui
                        .toasts
                        .success(format!("Exported LAMMPS deck{detail} to {dest}"));
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
        }))
        .build()
}

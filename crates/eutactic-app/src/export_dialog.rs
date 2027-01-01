//! Export to LAMMPS / SAMSON / MD Topologies modal built with `lumina-ui`'s `dialog_shell`.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::{LammpsPotential, export_extxyz};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{hstack, label, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, dialog_shell, number_input, scroll_view,
    segmented_control_controlled, select_with_state, toggle, with_control_size,
};

use crate::platform_io;
use crate::state::{ExportDraft, WorkbenchState, WorkbenchUi, format_count};

const POTENTIAL_OPTIONS: &[&str] = &[
    LammpsPotential::Airebo.display_name(),
    LammpsPotential::AireboMorse.display_name(),
    LammpsPotential::Tersoff.display_name(),
    LammpsPotential::BondedMolecular.display_name(),
    LammpsPotential::Reaxff.display_name(),
    LammpsPotential::MlipMace.display_name(),
];

/// Builds the Export modal overlay when `ui.export_open` is `true`.
pub fn build_export_modal(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> Option<View> {
    if !ui.export_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.export_open)
        .key("export-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_export_dialog(&state);
        }))
        .content(clone!([state, ui], move || build_export_shell(&state, &ui)))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` view for the Export modal (exposed directly for headless layout tests).
pub fn build_export_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let (asm_name, atom_count, drc_errors, part_count, mate_count) = {
        let st = state.borrow();
        (
            st.assembly.name.clone(),
            st.assembly.atoms.len(),
            st.drc.error_count,
            st.assembly.parts.len(),
            st.assembly.mates.len(),
        )
    };

    let active_tab = ui.export_tab.get().min(3);
    let include_groups = ui.export_part_groups_toggle.get();
    let actuation_enabled = include_groups && mate_count > 0;
    let has_mate = state.borrow().clamped_mate_index().is_some();

    let body = with_control_size(ControlSize::Small, || {
        let mut rows: Vec<View> = Vec::new();
        rows.push(
            label(format!(
                "Export {} ({} atoms · {} part{} · {} mate{}) to simulation solvers, review bundles, or atomic CAD tools.",
                asm_name,
                format_count(atom_count),
                part_count,
                if part_count == 1 { "" } else { "s" },
                mate_count,
                if mate_count == 1 { "" } else { "s" },
            ))
            .body()
            .secondary()
            .wrap()
            .build(),
        );

        if drc_errors > 0 {
            rows.push(
                lumina_ui::widgets::alert(format!(
                    "This assembly currently has {drc_errors} Atomic DRC {}. Resolve clashes or dangling valences before trusting MD results.",
                    if drc_errors == 1 { "error" } else { "errors" }
                ))
                .variant(lumina_ui::widgets::AlertVariant::Warning)
                .build(),
            );
        }

        let tab_switcher = segmented_control_controlled(
            &["LAMMPS", "SAMSON & Review", "MD Topologies", "Atomic CAD"],
            Some(active_tab),
            clone!([ui], move |idx| {
                ui.export_tab.set(idx);
            }),
        )
        .full_width(true)
        .key("export-target-tabs")
        .label("Export format category")
        .build()
        .fill_width();
        rows.push(tab_switcher);

        match active_tab {
            0 => {
                rows.push(
                    vstack([
                        Tooltip::new(
                            "Force field for LAMMPS: AIREBO/AIREBO-M (C/H hydrocarbons), Tersoff (C/Si/Ge), Bonded Molecular (12-element fixed bonds), ReaxFF (reactive chemistry), MLIP / MACE-MP (DFT-class neural potential).",
                        )
                        .trigger(
                            label("LAMMPS interatomic potential")
                                .caption()
                                .secondary()
                                .build(),
                        )
                        .build(),
                        select_with_state(POTENTIAL_OPTIONS, &ui.export_pot_select)
                            .label("LAMMPS interatomic potential")
                            .build()
                            .fill_width(),
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );

                rows.push(
                    hstack([
                        Tooltip::new(
                            "Target thermal bath temperature in Kelvin (300 K = room temperature) for NVT thermostat equilibration.",
                        )
                        .trigger(
                            label("Equilibration temperature (K)")
                                .caption()
                                .secondary()
                                .build(),
                        )
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.export_temp_input)
                            .key("export-temp")
                            .label("Equilibration temperature (K)")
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
                        Tooltip::new(
                            "Simulation timesteps for constant-temperature (NVT) warm-up followed by constant-energy (NVE) stability check.",
                        )
                        .trigger(
                            label("NVT & NVE verification steps")
                                .caption()
                                .secondary()
                                .build(),
                        )
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.export_steps_input)
                            .key("export-steps")
                            .label("NVT and NVE verification steps")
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

                rows.push(
                    hstack([
                        Tooltip::new(
                            "Emit named LAMMPS groups per part, center-of-mass/force telemetry, and fix move rotation/linear drive blocks for every authored mate.",
                        )
                        .trigger(
                            label("Emit per-part groups, telemetry & mate drives")
                                .caption()
                                .secondary()
                                .build(),
                        )
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        toggle(&ui.export_part_groups_toggle, "")
                            .a11y_label("Emit per-part groups, telemetry and mate drives")
                            .build()
                            .key("export-part-groups-toggle"),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );

                let actuation_tip = if !include_groups {
                    "Enable per-part groups & mate drives above to configure driven actuation steps."
                } else if mate_count == 0 {
                    "Add a kinematic mate in Design to enable driven mate actuation in LAMMPS."
                } else {
                    "Run active driven motion (fix move rotate/linear) for this many steps in LAMMPS; 0 writes a ready-to-uncomment drive template."
                };
                rows.push(
                    hstack([
                        Tooltip::new(actuation_tip)
                            .trigger(
                                label("Driven mate actuation steps (0 = template)")
                                    .caption()
                                    .secondary()
                                    .build(),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.export_actuation_input)
                            .key("export-actuation-steps")
                            .label("Driven mate actuation steps")
                            .disabled(!actuation_enabled)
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

                let period_tip = if !actuation_enabled {
                    actuation_tip
                } else {
                    "Rotation period in picoseconds per full revolution for driven revolute/helical mates (1000 ps = 1 GHz)."
                };
                rows.push(
                    hstack([
                        Tooltip::new(period_tip)
                            .trigger(
                                label("Rotation period (ps/rev · 1000 = 1 GHz)")
                                    .caption()
                                    .secondary()
                                    .build(),
                            )
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        number_input(&ui.export_actuation_period_input)
                            .key("export-actuation-period")
                            .label("Rotation period (ps/rev)")
                            .disabled(!actuation_enabled)
                            .range(10.0, 10_000.0)
                            .step(50.0)
                            .precision(0)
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
                        Tooltip::new(
                            "Also emit a binary CHARMM/NAMD trajectory.dcd dump alongside dump.lammpstrj (requires LAMMPS EXTRA-DUMP).",
                        )
                        .trigger(
                            label("Also write binary trajectory (.dcd)")
                                .caption()
                                .secondary()
                                .build(),
                        )
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        toggle(&ui.export_dump_dcd_toggle, "")
                            .a11y_label("Also write binary trajectory (.dcd)")
                            .build()
                            .key("export-dump-dcd-toggle"),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );
            }
            1 => {
                let samson_btn = Tooltip::new(
                    "Export TRIPOS .mol2 (atom types, explicit bond orders, named part substructures), .pdb, and a SAMSON Python script that locks frozen anchor atoms.",
                )
                .trigger(
                    button("Export SAMSON Bundle…")
                        .variant(ButtonVariant::Primary)
                        .on_click(clone!([state, ui], move || {
                            let (assembly, slug) = {
                                let st = state.borrow();
                                (st.assembly.clone(), st.active_export_slug())
                            };
                            let state = Rc::clone(&state);
                            let ui = ui.clone();
                            platform_io::save_samson_bundle_streaming(assembly, slug, move |res| {
                                match res {
                                    Ok(Some((dest, rep))) => {
                                        state.borrow_mut().export_snapshot = None;
                                        ui.export_open.set(false);
                                        let _ = ui.toasts.success(format!(
                                            "Exported SAMSON bundle ({} atoms · {} bonds · {} parts · {} frozen) to {dest}",
                                            format_count(rep.atoms),
                                            format_count(rep.bonds),
                                            rep.parts,
                                            format_count(rep.frozen_atoms),
                                        ));
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        let _ = ui.toasts.error(err);
                                    }
                                }
                            });
                        }))
                        .build()
                        .fill_width()
                        .key("export-samson-btn"),
                )
                .build()
                .fill_width();

                let review_pkg_btn = button("Export Engineering Review Package…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        ui.export_engineering_package_via_dialog(&state);
                    }))
                    .build()
                    .fill_width()
                    .key("export-review-package-btn");

                rows.push(
                    vstack([
                        label("SAMSON Handoff Bundle")
                            .body()
                            .build(),
                        label("Includes bond-preserving .mol2 with typed atoms, .pdb, and a SAMSON Python setup script that locks frozen anchors.")
                            .caption()
                            .secondary()
                            .wrap()
                            .build(),
                        samson_btn,
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );

                rows.push(
                    vstack([
                        label("One-Click Engineering Review Package")
                            .body()
                            .build(),
                        label("Bundles the HTML/Markdown verification report, Atomic DRC findings, simulation topologies, and GPU studio renders into one folder.")
                            .caption()
                            .secondary()
                            .wrap()
                            .build(),
                        review_pkg_btn,
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );
            }
            2 => {
                let gromacs_btn = button("Export GROMACS Topology…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let assembly = state.borrow().assembly.clone();
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::save_gromacs_streaming(assembly, move |res| match res {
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
                        });
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                    .key("export-gromacs-btn");

                let psf_btn = button("Export OpenMM / NAMD…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let assembly = state.borrow().assembly.clone();
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::save_psf_pdb_streaming(assembly, move |res| match res {
                            Ok(Some((dest, rep))) => {
                                state.borrow_mut().export_snapshot = None;
                                ui.export_open.set(false);
                                let _ = ui.toasts.success(format!(
                                    "Exported PSF + PDB ({} atoms · {} bonds · {} angles · {} dihedrals) to {dest}",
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
                        });
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                    .key("export-psf-btn");

                let steric_button = Tooltip::new(if has_mate {
                    "Run steric potential-energy calibration along the active kinematic mate and export JSON"
                } else {
                    "Add a kinematic mate in Design to export a calibrated steric calibration file"
                })
                .trigger(
                    button("Steric Calibration JSON…")
                        .variant(ButtonVariant::Secondary)
                        .disabled(!has_mate)
                        .on_click(clone!([state, ui], move || {
                            {
                                let mut st = state.borrow_mut();
                                let mate_idx = st.clamped_mate_index().unwrap_or(0);
                                let (d, _) = st.active_delta_for_assembly(&st.assembly);
                                let asm = st.assembly.clone();
                                let slug = st.active_export_slug();
                                let model_lbl = st.effective_force_model_label();
                                st.export_snapshot = None;
                                st.worker
                                    .submit_steric_calibration(asm, mate_idx, slug, model_lbl, d);
                            }
                            ui.export_open.set(false);
                            let _ = ui
                                .toasts
                                .info("Running steric calibration in background…");
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width()
                        .key("export-steric-btn"),
                )
                .build()
                .fill_width();

                rows.push(
                    vstack([
                        label("Streaming Molecular Dynamics Topologies")
                            .body()
                            .build(),
                        label("Streams explicit covalent bonds, angles, and dihedrals directly to disk for million-atom assemblies.")
                            .caption()
                            .secondary()
                            .wrap()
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

                rows.push(
                    vstack([
                        label("Kinematic Steric Calibration")
                            .body()
                            .build(),
                        label("Exports a calibrated energy-vs-pose table along the active mate for external reduced-order models.")
                            .caption()
                            .secondary()
                            .wrap()
                            .build(),
                        steric_button,
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );
            }
            _ => {
                let mmp_btn = button("NanoEngineer-1 (.mmp)…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let (assembly, default_name) = {
                            let st = state.borrow();
                            (
                                st.assembly.clone(),
                                format!("{}.mmp", st.active_export_slug()),
                            )
                        };
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::save_mmp_file(assembly, &default_name, move |res| match res {
                            Ok(Some(dest)) => {
                                state.borrow_mut().export_snapshot = None;
                                ui.export_open.set(false);
                                let _ = ui
                                    .toasts
                                    .success(format!("Exported NanoEngineer-1 MMP to {dest}"));
                            }
                            Ok(None) => {}
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        });
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                    .key("export-mmp-btn");

                let pdb_btn = button("PDB Structure (.pdb)…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let (assembly, default_name) = {
                            let st = state.borrow();
                            (
                                st.assembly.clone(),
                                format!("{}.pdb", st.active_export_slug()),
                            )
                        };
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::save_pdb_file(assembly, &default_name, move |res| match res {
                            Ok(Some(dest)) => {
                                state.borrow_mut().export_snapshot = None;
                                ui.export_open.set(false);
                                let _ = ui
                                    .toasts
                                    .success(format!("Exported bond-preserving PDB to {dest}"));
                            }
                            Ok(None) => {}
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        });
                    }))
                    .build()
                    .with_style(|s| s.flex_grow(1.0))
                    .key("export-pdb-btn");

                let xyz_button =
                    button("Extended XYZ (.xyz)…")
                        .variant(ButtonVariant::Secondary)
                        .on_click(clone!([state, ui], move || {
                            let (content, default_name) = {
                                let st = state.borrow();
                                let slug = st.active_export_slug();
                                (
                                    export_extxyz(&st.assembly, Some(&st.drc)),
                                    format!("{slug}.xyz"),
                                )
                            };
                            let state_cb = Rc::clone(&state);
                            let ui = ui.clone();
                            platform_io::save_extxyz_file(&default_name, content, move |res| {
                                match res {
                                    Ok(Some(dest)) => {
                                        state_cb.borrow_mut().export_snapshot = None;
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
                            });
                        }))
                        .build()
                        .fill_width()
                        .key("export-xyz-btn");

                rows.push(
                    vstack([
                        label("Atomic CAD & Coordinate Interchange")
                            .body()
                            .build(),
                        label("Bond-preserving structure files for NanoEngineer-1, PyMOL, ChimeraX, ASE, and external MLIP scripts.")
                            .caption()
                            .secondary()
                            .wrap()
                            .build(),
                        hstack([mmp_btn, pdb_btn])
                            .gap(Space::Sm)
                            .align(AlignItems::Center)
                            .build()
                            .fill_width(),
                        xyz_button,
                    ])
                    .gap(Space::Xs)
                    .build()
                    .fill_width(),
                );
            }
        }

        let content = vstack(rows)
            .gap(Space::Sm)
            .build()
            .fill_width()
            .with_style(|s| s.padding_right(Space::Md));

        scroll_view(content)
            .controller(&ui.export_scroll)
            .key_prefix("export-scroll")
            .fill()
            .build()
    });

    let (dlg_w, dlg_h) = crate::theme::clamped_dialog_size(640.0, 500.0, 820.0, 680.0);
    let mut shell = dialog_shell("Export Assembly", body)
        .subtitle("Stream LAMMPS decks, SAMSON bundles, MD topologies, or atomic CAD files")
        .size(dlg_w, dlg_h)
        .body_padding(Space::Md)
        .cancel_label(if active_tab == 0 { "Cancel" } else { "Close" })
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_export_dialog(&state);
        }));

    if active_tab == 0 {
        shell =
            shell
                .confirm_label("Export LAMMPS…")
                .on_confirm(clone!([state, ui], move || {
                    let draft = ExportDraft {
                        potential_idx: ui
                            .export_pot_select
                            .selected_signal()
                            .get_untracked()
                            .unwrap_or(0),
                        temperature_k: ui.export_temp_input.get_untracked(),
                        steps: ui.export_steps_input.get_untracked(),
                        include_part_groups: ui.export_part_groups_toggle.get_untracked(),
                        actuation_steps: ui.export_actuation_input.get_untracked(),
                        actuation_period_ps: ui.export_actuation_period_input.get_untracked(),
                        dump_dcd: ui.export_dump_dcd_toggle.get_untracked(),
                    };
                    let opts = draft.to_options();
                    let assembly = state.borrow().assembly.clone();
                    let state = Rc::clone(&state);
                    let ui = ui.clone();
                    platform_io::save_lammps_deck_streaming(assembly, opts, move |result| {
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
                    });
                }));
    }

    shell.build()
}

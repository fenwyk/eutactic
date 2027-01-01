//! Reactive sub-box, mechanosynthesis stroke/dimer growth, Atomic CAM, and Factory execution subcommands.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use eutactic_cad::{
    BuildOutput, FactoryTargetKind, FactoryTargetParams, PresetKind, PresetParams, ProjectBundle,
    ReactiveArmScale, ReactiveScenario, ReactiveSubboxParams, build_factory_target, build_preset,
    build_reactive_subbox_full,
};
use eutactic_core::{
    AtomicCamPlan, BuildBudget, CamConfig, ChemicalYieldMode, ChemicalYieldPredictor,
    ComplianceClass, DrcConfig, MechanosyntheticOp, SubboxConfig, SubboxShape, TooltipRack,
    carve_reactive_subbox, compile_atomic_cam_with_predictor, find_diamond_100_epitaxial_pairs,
    resolve_dimer_partner, run_drc, suggested_subbox_center,
};
use eutactic_phys::{
    BoundarySpringCalibration, FactoryExecutionConfig, LammpsPotential, MechanosynthConfig,
    MlipClientConfig, MlipHttpClient, MotifCache, ReactiveBackendKind, ReactiveDriveProtocol,
    execute_cam_plan_with_cache, execute_mechanosynthetic_stroke, export_extxyz,
    export_reactive_subbox_lammps_deck, run_lammps_reactive_subbox, run_mlip_reactive_subbox,
    run_neural_reactive_subbox, write_reactive_lammps_deck,
};

use crate::args::{CliArgs, CliAssemblySource};

pub(crate) fn run_reactive_subbox_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let arm_scale_raw = match cli.value("--arm-scale") {
        Ok(v) => v.unwrap_or("interactive"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let arm_scale = match arm_scale_raw {
        "full-20nm" | "20nm" => ReactiveArmScale::Full20nm,
        _ => ReactiveArmScale::Interactive12nm,
    };
    let backend = match cli.value("--backend") {
        Ok(v) => v.unwrap_or("export"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_dir = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./reactive_subbox")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let steps = match cli.usize_or("--steps", 1_000) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let pot_dir = match cli.value("--potential-dir") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let radius = match cli.f64_or("--radius", 9.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let scen_slug = match cli.value("--scenario") {
        Ok(v) => v.unwrap_or("h-abstraction"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let no_reactive_nn = cli.bool_flag("--no-reactive-nn");
    let weights_opt = match cli.value("--reactive-weights") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mlip_url = match cli.value("--mlip-url") {
        Ok(v) => v.unwrap_or("http://127.0.0.1:8765/evaluate").to_string(),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }

    // Either carve from an arbitrary --recipe / --preset / --input assembly or build a calibrated scenario.
    let (subbox, calibration) = if source.has_explicit_source() {
        let built = match source.build() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        let center = suggested_subbox_center(&built.assembly);
        let carved = carve_reactive_subbox(
            &built.assembly,
            &SubboxConfig {
                center,
                shape: SubboxShape::Sphere {
                    radius_angstrom: radius,
                },
                ..SubboxConfig::default()
            },
        );
        let mech = arm_scale.mechanics_report();
        let cal = BoundarySpringCalibration::from_stiffness_6x6(&carved, mech.stiffness_6x6);
        (carved, cal)
    } else {
        let Some(scenario) = ReactiveScenario::from_cli_slug(scen_slug) else {
            eprintln!(
                "Unknown scenario '{scen_slug}'. Use h-abstraction, c2-deposition, or carved-stewart."
            );
            return ExitCode::from(2);
        };
        let built = match build_reactive_subbox_full(
            ReactiveSubboxParams {
                scenario,
                arm_scale,
                ..ReactiveSubboxParams::default()
            },
            &BuildBudget::default(),
        ) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        (built.subbox, built.calibration)
    };

    let protocol = ReactiveDriveProtocol {
        approach_steps: steps,
        dwell_steps: (steps / 2).max(100),
        retract_steps: steps,
        dump_every: (steps / 10).clamp(20, 100),
        ..ReactiveDriveProtocol::default()
    };

    match backend {
        "export" => {
            let deck = match export_reactive_subbox_lammps_deck(
                &subbox,
                &calibration,
                &protocol,
                LammpsPotential::Airebo,
                pot_dir,
            ) {
                Ok(d) => d,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            if let Err(err) = write_reactive_lammps_deck(&deck, &out_dir) {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
            let _ = std::fs::write(
                out_dir.join("subbox.xyz"),
                export_extxyz(&subbox.assembly, None),
            );
            if as_json {
                println!("{}", deck.coupling_json);
            } else {
                println!(
                    "Sub-Box:      {} ({} atoms: {} active · {} spring-coupled · {} fixed · {} H-caps)",
                    subbox.assembly.name,
                    subbox.assembly.atoms.len(),
                    subbox.active_count,
                    subbox.spring_coupled_count,
                    subbox.boundary_fixed_count,
                    subbox.cap_hydrogen_count
                );
                println!(
                    "Arm Springs:  K_xyz = {:.1} / {:.1} / {:.1} N/m ({:.4} / {:.4} / {:.4} eV/Å² per atom)",
                    calibration.target_k_xyz_npm[0],
                    calibration.target_k_xyz_npm[1],
                    calibration.target_k_xyz_npm[2],
                    calibration.per_atom_k_xyz_ev_a2[0],
                    calibration.per_atom_k_xyz_ev_a2[1],
                    calibration.per_atom_k_xyz_ev_a2[2],
                );
                println!("Written:      {}", out_dir.display());
            }
            ExitCode::SUCCESS
        }
        "neural" | "offline-neural" => {
            if no_reactive_nn {
                eprintln!(
                    "--no-reactive-nn conflicts with --backend neural; choose --backend lammps, mlip, or export."
                );
                return ExitCode::from(2);
            }
            let weights_path = weights_opt
                .filter(|v| !v.eq_ignore_ascii_case("bundled"))
                .map(PathBuf::from);
            let report = match run_neural_reactive_subbox(
                &subbox,
                &calibration,
                &protocol,
                weights_path.as_deref(),
            ) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            print_reactive_run_report(&subbox, &report, as_json);
            ExitCode::SUCCESS
        }
        "lammps" => {
            let report = match run_lammps_reactive_subbox(
                &subbox,
                &calibration,
                &protocol,
                &out_dir,
                None,
                pot_dir,
            ) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            print_reactive_run_report(&subbox, &report, as_json);
            ExitCode::SUCCESS
        }
        "mlip" => {
            let client = match MlipHttpClient::new(MlipClientConfig {
                endpoint_url: mlip_url,
                ..MlipClientConfig::default()
            }) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            let report = match run_mlip_reactive_subbox(&subbox, &calibration, &protocol, &client) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            print_reactive_run_report(&subbox, &report, as_json);
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown backend '{other}'. Use export, neural, lammps, or mlip.");
            ExitCode::from(2)
        }
    }
}

fn print_reactive_run_report(
    subbox: &eutactic_core::CarvedSubbox,
    report: &eutactic_phys::ReactiveRunReport,
    as_json: bool,
) {
    if as_json {
        let payload = serde_json::json!({
            "assembly_name": subbox.assembly.name,
            "atoms": subbox.assembly.atoms.len(),
            "backend": report.backend_name,
            "model": report.model_name,
            "frames": report.trajectory.frames.len(),
            "initial_bonds": report.initial_bond_count,
            "final_bonds": report.final_bond_count,
            "bonds_formed": report.bonds_formed_final,
            "bonds_broken": report.bonds_broken_final,
            "peak_bond_changes": report.peak_bond_changes,
            "peak_tip_force_nn": report.peak_tip_force_nn,
            "initial_energy_ev": report.initial_energy_ev,
            "final_energy_ev": report.final_energy_ev,
            "calibration": report.calibration,
            "ood_report": report.ood_report,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Sub-Box:      {} ({} atoms)",
            subbox.assembly.name,
            subbox.assembly.atoms.len()
        );
        println!(
            "Backend:      {} ({})",
            report.backend_name, report.model_name
        );
        println!(
            "Frames:       {} · Final RMSD {:.4} Å",
            report.trajectory.frames.len(),
            report
                .trajectory
                .frames
                .last()
                .map_or(0.0, |f| f.rmsd_angstrom)
        );
        println!(
            "Bond Events:  {} -> {} bonds (+{} formed · -{} broken · peak {} changes)",
            report.initial_bond_count,
            report.final_bond_count,
            report.bonds_formed_final.len(),
            report.bonds_broken_final.len(),
            report.peak_bond_changes
        );
        println!("Peak Tip F:   {:.3} nN", report.peak_tip_force_nn);
        if let (Some(e0), Some(e1)) = (report.initial_energy_ev, report.final_energy_ev) {
            println!(
                "Energy:       {:.3} eV -> {:.3} eV (Δ = {:.3} eV)",
                e0,
                e1,
                e1 - e0
            );
        }
        if let Some(ref ood) = report.ood_report
            && let Some(ref warn) = ood.warning
        {
            println!(
                "Trust Warning: {warn} (peak OOD={:.2}× · {} OOD frames)",
                ood.max_ood_score, ood.ood_frame_count
            );
        }
    }
}

pub(crate) fn run_mechanosynth_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let no_reactive_nn = cli.bool_flag("--no-reactive-nn");
    let default_backend_slug = if no_reactive_nn {
        "lammps"
    } else if ReactiveBackendKind::default_for_build() == ReactiveBackendKind::NeuralMechanosynth {
        "neural"
    } else {
        "lammps"
    };
    let backend_raw = match cli.value("--backend") {
        Ok(v) => v.unwrap_or(default_backend_slug),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let backend = match backend_raw {
        "neural" | "offline-neural" => {
            if no_reactive_nn {
                eprintln!(
                    "--no-reactive-nn conflicts with --backend neural; use --backend lammps or --backend mlip."
                );
                return ExitCode::from(2);
            }
            ReactiveBackendKind::NeuralMechanosynth
        }
        "lammps" => ReactiveBackendKind::LammpsAirebo,
        "mlip" => ReactiveBackendKind::MlipHttp,
        other => {
            eprintln!("Unknown backend '{other}'. Use neural, lammps, or mlip.");
            return ExitCode::from(2);
        }
    };
    let stiffness_scale = match cli.f64_or("--stiffness-scale", 1.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mlip_url = match cli.value("--mlip-url") {
        Ok(v) => v.unwrap_or("http://127.0.0.1:8765/evaluate").to_string(),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let potential_dir = match cli.value("--potential-dir") {
        Ok(v) => v.map(str::to_string),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let reactive_weights_path = match cli.value("--reactive-weights") {
        Ok(v) => v
            .filter(|val| !val.eq_ignore_ascii_case("bundled"))
            .map(PathBuf::from),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let work_dir = match cli.value("--work-dir") {
        Ok(v) => v
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("eutactic_mechanosynth_cli")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_xyz = match cli.value("--out") {
        Ok(v) => v.map(PathBuf::from),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let sequence_opt = match cli.value("--sequence") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let op_slug = match cli.value("--op") {
        Ok(v) => v.unwrap_or("abstract-h"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let site_opt = match cli.optional_usize("--site") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let site_b_opt = match cli.optional_usize("--site-b") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    let explicit_ge = cli.bool_flag("--ge-tips");
    let no_ge = cli.bool_flag("--no-ge-tips");
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }

    let mut built = if source.has_explicit_source() {
        match source.build() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    } else {
        match build_preset(
            &PresetParams::default_for(PresetKind::Diamond100Seed),
            &BuildBudget::default(),
        ) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    };

    if explicit_ge && !backend.supports_germanium_tips() {
        eprintln!(
            "--ge-tips requires --backend neural or --backend mlip (LAMMPS CH.airebo only supports C and H)."
        );
        return ExitCode::from(2);
    }
    let use_heteroatomic_ge_tips = if no_ge {
        false
    } else if explicit_ge {
        true
    } else {
        backend == ReactiveBackendKind::NeuralMechanosynth
    };

    let cfg = MechanosynthConfig {
        stiffness_scale,
        backend,
        mlip_endpoint_url: mlip_url,
        potential_dir,
        reactive_weights_path,
        use_heteroatomic_ge_tips,
        ..MechanosynthConfig::default()
    };

    if let Some(seq) = sequence_opt {
        if seq != "grow-dimer" {
            eprintln!("Unknown sequence '{seq}'. Supported sequences: grow-dimer.");
            return ExitCode::from(2);
        }
        return run_mechanosynth_grow_dimer_sequence(
            &mut built.assembly,
            &cfg,
            &work_dir,
            out_xyz.as_deref(),
            as_json,
        );
    }

    let op = match op_slug {
        "abstract-h" => {
            let target = site_opt.or_else(|| {
                find_diamond_100_epitaxial_pairs(&built.assembly)
                    .into_iter()
                    .find_map(|p| p.hydrogen_a.or(p.hydrogen_b))
            });
            let Some(target_atom) = target else {
                eprintln!("No passivated surface hydrogen found; specify --site <atom_idx>.");
                return ExitCode::from(1);
            };
            MechanosyntheticOp::AbstractHydrogen { target_atom }
        }
        "deposit-c2" => {
            let Some(site_a) = site_opt.or_else(|| {
                built.assembly.atoms.iter().position(|a| {
                    a.element == eutactic_core::Element::C
                        && a.flags.contains(eutactic_core::AtomFlags::ACTIVE_SITE)
                })
            }) else {
                eprintln!("No exposed surface radical carbon found; specify --site <idx>.");
                return ExitCode::from(1);
            };
            let Some(site_b) =
                site_b_opt.or_else(|| resolve_dimer_partner(&built.assembly, site_a))
            else {
                eprintln!(
                    "Could not resolve a bare partner radical for site #{site_a}; specify --site-b <idx>."
                );
                return ExitCode::from(1);
            };
            MechanosyntheticOp::DepositDimer { site_a, site_b }
        }
        "donate-h" => {
            let Some(target_atom) = site_opt.or_else(|| {
                built.assembly.atoms.iter().position(|a| {
                    a.element == eutactic_core::Element::C
                        && (a.flags.contains(eutactic_core::AtomFlags::ACTIVE_SITE)
                            || a.bond_count() < a.target_valence())
                })
            }) else {
                eprintln!("No open surface radical carbon found; specify --site <atom_idx>.");
                return ExitCode::from(1);
            };
            MechanosyntheticOp::DonateHydrogen { target_atom }
        }
        other => {
            eprintln!("Unknown operation '{other}'. Use abstract-h, deposit-c2, or donate-h.");
            return ExitCode::from(2);
        }
    };

    let report = match execute_mechanosynthetic_stroke(&built.assembly, op, &cfg, &work_dir) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Mechanosynthesis stroke failed: {err}");
            return ExitCode::from(1);
        }
    };

    let mut rack = TooltipRack::new_loaded();
    let commit = if report.outcome.verdict.is_success() {
        match report.commit_to_assembly(&mut built.assembly, &mut rack) {
            Ok(c) => Some(c),
            Err(err) => {
                eprintln!("Commit failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    if let Some(ref path) = out_xyz
        && let Err(err) = std::fs::write(path, export_extxyz(&built.assembly, None))
    {
        eprintln!("Failed to write '{}': {err}", path.display());
        return ExitCode::from(1);
    }

    if as_json {
        let payload = serde_json::json!({
            "operation": report.op.display_name(),
            "verdict": report.outcome.verdict.display_name(),
            "succeeded": report.outcome.verdict.is_success(),
            "explanation": report.outcome.explanation,
            "thermal_sigma_xyz_pm": report.plan.thermal_sigma_xyz_pm,
            "peak_tip_force_nn": report.reactive.peak_tip_force_nn,
            "bonds_formed": report.reactive.bonds_formed_final.len(),
            "bonds_broken": report.reactive.bonds_broken_final.len(),
            "atoms_after": built.assembly.atoms.len(),
            "post_commit_drc_errors": commit.as_ref().map(|c| c.post_commit_drc.error_count),
            "ood_report": report.reactive.ood_report,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!("Operation:    {}", report.op.display_name());
        println!(
            "Verdict:      {} — {}",
            report.outcome.verdict.display_name(),
            report.outcome.explanation
        );
        println!(
            "Arm Jitter:   {:.1} / {:.1} / {:.1} pm (scale {:.4}×) · Peak Tip Force {:.2} nN",
            report.plan.thermal_sigma_xyz_pm[0],
            report.plan.thermal_sigma_xyz_pm[1],
            report.plan.thermal_sigma_xyz_pm[2],
            cfg.stiffness_scale,
            report.reactive.peak_tip_force_nn
        );
        if let Some(ref c) = commit {
            println!("Commit:       {}", c.description);
        }
        if let Some(ref ood) = report.reactive.ood_report
            && let Some(ref warn) = ood.warning
        {
            println!(
                "Trust Warning: {warn} (peak OOD={:.2}× · {} OOD frames)",
                ood.max_ood_score, ood.ood_frame_count
            );
        }
    }

    if report.outcome.verdict.is_success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_mechanosynth_grow_dimer_sequence(
    assembly: &mut eutactic_core::Assembly,
    cfg: &MechanosynthConfig,
    work_dir: &std::path::Path,
    out_xyz: Option<&std::path::Path>,
    as_json: bool,
) -> ExitCode {
    let pairs = find_diamond_100_epitaxial_pairs(assembly);
    let Some(target_pair) = pairs
        .into_iter()
        .find(|p| p.hydrogen_a.is_some() && p.hydrogen_b.is_some())
    else {
        eprintln!(
            "No fully H-passivated diamond (100) 2×1 epitaxial dimer-row pair found on '{}'.",
            assembly.name
        );
        return ExitCode::from(1);
    };

    let c_a_sid = assembly.atoms[target_pair.carbon_a].stable_id;
    let c_b_sid = assembly.atoms[target_pair.carbon_b].stable_id;
    let mut rack = TooltipRack::new_loaded();
    let mut step_logs: Vec<serde_json::Value> = Vec::new();
    let mut all_ok = true;

    let run_and_commit = |asm: &mut eutactic_core::Assembly,
                          rack: &mut TooltipRack,
                          step_name: &str,
                          op: MechanosyntheticOp,
                          step_logs: &mut Vec<serde_json::Value>|
     -> Result<bool, String> {
        let rep = execute_mechanosynthetic_stroke(asm, op, cfg, &work_dir.join(step_name))
            .map_err(|e| format!("{step_name}: {e}"))?;
        let ok = rep.outcome.verdict.is_success();
        let commit_desc = if ok {
            let c = rep
                .commit_to_assembly(asm, rack)
                .map_err(|e| format!("{step_name} commit: {e}"))?;
            rack.recharge(op.tooltip_kind());
            Some(c.description)
        } else {
            None
        };
        if !as_json {
            println!(
                "  [{:<14}] {:<20} -> {} ({:.2} nN){}",
                step_name,
                op.display_name(),
                rep.outcome.verdict.display_name(),
                rep.reactive.peak_tip_force_nn,
                commit_desc
                    .as_deref()
                    .map(|d| format!(" · {d}"))
                    .unwrap_or_default()
            );
            if let Some(ref ood) = rep.reactive.ood_report
                && let Some(ref warn) = ood.warning
            {
                println!(
                    "    Trust Warning: {warn} (peak OOD={:.2}× · {} OOD frames)",
                    ood.max_ood_score, ood.ood_frame_count
                );
            }
        }
        step_logs.push(serde_json::json!({
            "step": step_name,
            "operation": op.display_name(),
            "verdict": rep.outcome.verdict.display_name(),
            "succeeded": ok,
            "explanation": rep.outcome.explanation,
            "peak_tip_force_nn": rep.reactive.peak_tip_force_nn,
            "commit": commit_desc,
            "ood_report": rep.reactive.ood_report,
        }));
        Ok(ok)
    };

    let initial_atoms = assembly.atoms.len();
    if !as_json {
        println!(
            "Mechanosynthesis sequence 'grow-dimer' on '{}' ({initial_atoms} atoms, arm stiffness {:.4}×):",
            assembly.name, cfg.stiffness_scale
        );
    }

    // 1. Abstract H from site A
    if let Some(h_a) = target_pair.hydrogen_a {
        match run_and_commit(
            assembly,
            &mut rack,
            "step1_h_abs_a",
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &mut step_logs,
        ) {
            Ok(true) => {}
            Ok(false) => all_ok = false,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    }

    // 2. Abstract H from site B
    if all_ok {
        let Some(c_b_idx) = assembly.atoms.iter().position(|a| a.stable_id == c_b_sid) else {
            eprintln!("Lost site B reference after step 1.");
            return ExitCode::from(1);
        };
        match run_and_commit(
            assembly,
            &mut rack,
            "step2_h_abs_b",
            MechanosyntheticOp::AbstractHydrogen {
                target_atom: c_b_idx,
            },
            &mut step_logs,
        ) {
            Ok(true) => {}
            Ok(false) => all_ok = false,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    }

    // 3. Deposit C2 dimer across (A, B)
    let mut deposited_sids: Vec<u32> = Vec::new();
    if all_ok {
        let Some(c_a_idx) = assembly.atoms.iter().position(|a| a.stable_id == c_a_sid) else {
            eprintln!("Lost site A reference after step 2.");
            return ExitCode::from(1);
        };
        let Some(c_b_idx) = assembly.atoms.iter().position(|a| a.stable_id == c_b_sid) else {
            eprintln!("Lost site B reference after step 2.");
            return ExitCode::from(1);
        };
        let pre_len = assembly.atoms.len();
        match run_and_commit(
            assembly,
            &mut rack,
            "step3_c2_deposit",
            MechanosyntheticOp::DepositDimer {
                site_a: c_a_idx,
                site_b: c_b_idx,
            },
            &mut step_logs,
        ) {
            Ok(true) => {
                for a in assembly.atoms.iter().skip(pre_len) {
                    deposited_sids.push(a.stable_id);
                }
            }
            Ok(false) => all_ok = false,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    }

    // 4 & 5. Passivate both newly deposited dimer carbons with H-Donation
    if all_ok {
        for (k, sid) in deposited_sids.iter().copied().enumerate() {
            let Some(t_idx) = assembly.atoms.iter().position(|a| a.stable_id == sid) else {
                eprintln!("Lost deposited dimer carbon reference.");
                return ExitCode::from(1);
            };
            match run_and_commit(
                assembly,
                &mut rack,
                &format!("step4_h_donate_{k}"),
                MechanosyntheticOp::DonateHydrogen { target_atom: t_idx },
                &mut step_logs,
            ) {
                Ok(true) => {}
                Ok(false) => {
                    all_ok = false;
                    break;
                }
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            }
        }
    }

    let final_drc = run_drc(assembly, &DrcConfig::default());
    if let Some(path) = out_xyz
        && let Err(err) = std::fs::write(path, export_extxyz(assembly, None))
    {
        eprintln!("Failed to write '{}': {err}", path.display());
        return ExitCode::from(1);
    }

    if as_json {
        let payload = serde_json::json!({
            "sequence": "grow-dimer",
            "succeeded": all_ok && final_drc.error_count == 0,
            "initial_atoms": initial_atoms,
            "final_atoms": assembly.atoms.len(),
            "strokes_committed": rack.strokes_committed,
            "recharges_completed": rack.recharges_completed,
            "final_drc_errors": final_drc.error_count,
            "steps": step_logs,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Result:       {} ({} -> {} atoms, {} strokes, {} DRC error(s))",
            if all_ok && final_drc.error_count == 0 {
                "CLEAN EPITAXIAL GROWTH"
            } else {
                "STOPPED / FAILED"
            },
            initial_atoms,
            assembly.atoms.len(),
            rack.strokes_committed,
            final_drc.error_count
        );
    }

    if all_ok && final_drc.error_count == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn build_cam_target_from_source(
    source: &CliAssemblySource,
    target_opt: Option<&str>,
) -> Result<BuildOutput, String> {
    if source.has_explicit_source() {
        return source.build();
    }
    let slug = target_opt.unwrap_or("diamond-rod");
    let Some(kind) = FactoryTargetKind::from_cli_slug(slug) else {
        return Err(format!(
            "Unknown factory target '{slug}'. Use diamond-rod or stepped-anvil."
        ));
    };
    let budget = BuildBudget::default();
    build_factory_target(
        FactoryTargetParams {
            kind,
            ..FactoryTargetParams::default()
        },
        &budget,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn run_cam_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let target_opt = match cli.value("--target") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let compliance_raw = match cli.value("--compliance") {
        Ok(v) => v.unwrap_or("12nm"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let compliance = match compliance_raw {
        "12nm" | "stiff" => ComplianceClass::StiffHexapod12nm,
        "20nm" | "full" => ComplianceClass::FullScale20nm,
        "degraded" | "soft" => ComplianceClass::DegradedArm,
        other => {
            eprintln!("Unknown compliance class '{other}'. Use 12nm, 20nm, or degraded.");
            return ExitCode::from(2);
        }
    };
    let check_dfm_reach = cli.bool_flag("--check-dfm");
    let no_yield_rank = cli.bool_flag("--no-yield-rank");
    let yield_risk_slug = match cli.value("--yield-risk") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let yield_weights_opt = match cli.value("--yield-weights") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let yield_mode = if let Some(slug) = yield_risk_slug {
        let Some(m) = ChemicalYieldMode::from_cli_slug(slug) else {
            eprintln!("Unknown --yield-risk '{slug}'. Use neural or off.");
            return ExitCode::from(2);
        };
        m
    } else if no_yield_rank {
        ChemicalYieldMode::Off
    } else if yield_weights_opt.is_some() {
        ChemicalYieldMode::Neural
    } else {
        ChemicalYieldMode::default_for_build()
    };
    let out_opt = match cli.value("--out") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }

    let custom_predictor = if yield_mode.is_enabled() {
        if let Some(p) = yield_weights_opt {
            match ChemicalYieldPredictor::from_file(Path::new(p)) {
                Ok(m) => Some(m),
                Err(err) => {
                    eprintln!("Failed to load --yield-weights '{p}': {err}");
                    return ExitCode::from(1);
                }
            }
        } else {
            ChemicalYieldPredictor::bundled().ok().cloned()
        }
    } else {
        None
    };

    let built = match build_cam_target_from_source(&source, target_opt) {
        Ok(b) => b,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(1);
        }
    };
    let cam_cfg = CamConfig {
        compliance,
        check_dfm_reach,
        yield_mode,
        rank_by_yield_risk: yield_mode.is_enabled() && !no_yield_rank,
        ..CamConfig::default()
    };

    let t0 = std::time::Instant::now();
    let plan = match compile_atomic_cam_with_predictor(
        &built.assembly,
        &cam_cfg,
        custom_predictor.as_ref(),
    ) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Atomic CAM compilation failed: {err}");
            return ExitCode::from(1);
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let seed_drc = run_drc(&plan.seed_assembly, &DrcConfig::default());

    if let Some(out_path) = out_opt {
        let path = PathBuf::from(out_path);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            eprintln!("Failed to create directory {}: {e}", parent.display());
            return ExitCode::from(1);
        }
        match serde_json::to_string_pretty(&plan) {
            Ok(json) => {
                if let Err(e) = std::fs::write(&path, json) {
                    eprintln!("Failed to write {}: {e}", path.display());
                    return ExitCode::from(1);
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize CAM plan: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let recharge_steps = plan
        .steps
        .iter()
        .filter(|s| matches!(s.op, eutactic_core::CamStepOp::RechargeTooltip { .. }))
        .count();
    let reaction_steps = plan.steps.len().saturating_sub(recharge_steps);
    let estimated_time_ns: f64 = plan.steps.iter().map(|s| s.estimated_time_ns).sum();

    if as_json {
        let payload = serde_json::json!({
            "part_name": plan.part_name,
            "seed_atoms": plan.seed_atom_count,
            "target_atoms": plan.target_atom_count,
            "seed_drc_errors": seed_drc.error_count,
            "target_drc_errors": built.drc.error_count,
            "additive_layers": plan.additive_layer_count,
            "total_steps": plan.steps.len(),
            "reaction_steps": reaction_steps,
            "recharge_steps": recharge_steps,
            "unique_motifs": plan.unique_motif_count,
            "dfm_blocked_steps": plan.dfm_blocked_steps,
            "yield_ranking_applied": plan.yield_ranking_applied,
            "advisory_expected_yield": plan.advisory_expected_yield,
            "advisory_raster_baseline_yield": plan.advisory_raster_baseline_yield,
            "advisory_high_risk_steps": plan.advisory_high_risk_steps,
            "advisory_ood_steps": plan.advisory_ood_steps,
            "advisory_max_ood_score": plan.advisory_max_ood_score,
            "advisory_ood_warning": plan.advisory_ood_warning,
            "estimated_time_ns": estimated_time_ns,
            "compile_ms": elapsed_ms,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Atomic CAM:   {} ({} seed → {} target atoms · {} layers)",
            plan.part_name, plan.seed_atom_count, plan.target_atom_count, plan.additive_layer_count
        );
        println!(
            "Schedule:     {} total steps ({} reactions · {} carousel recharges · {} unique 2-hop motifs · {:.1} ns)",
            plan.steps.len(),
            reaction_steps,
            recharge_steps,
            plan.unique_motif_count,
            estimated_time_ns
        );
        if let Some(adv_y) = plan.advisory_expected_yield {
            let baseline_note = plan
                .advisory_raster_baseline_yield
                .map(|b| format!(" vs raster {:.2}%", b * 100.0))
                .unwrap_or_default();
            println!(
                "Yield Risk:   {:.2}% advisory est. yield{} · {} high-risk steps · order={}",
                adv_y * 100.0,
                baseline_note,
                plan.advisory_high_risk_steps,
                if plan.yield_ranking_applied {
                    "risk-ranked"
                } else {
                    "raster"
                }
            );
        }
        if let Some(ref warn) = plan.advisory_ood_warning {
            println!(
                "Trust Warning: {warn} ({} OOD steps · max OOD={:.2}×)",
                plan.advisory_ood_steps, plan.advisory_max_ood_score
            );
        }
        println!(
            "Validation:   seed DRC = {} errors · target DRC = {} errors · DFM blocked = {} · compiled in {:.1} ms",
            seed_drc.error_count, built.drc.error_count, plan.dfm_blocked_steps, elapsed_ms
        );
        if let Some(out_path) = out_opt {
            println!("Saved Plan:   {out_path}");
        }
    }

    if seed_drc.error_count == 0 && built.drc.error_count == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

pub(crate) fn run_factory_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let plan_opt = match cli.value("--plan") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let target_opt = match cli.value("--target") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let no_reactive_nn = cli.bool_flag("--no-reactive-nn");
    let default_backend_slug = if no_reactive_nn {
        "lammps"
    } else if ReactiveBackendKind::default_for_build() == ReactiveBackendKind::NeuralMechanosynth {
        "neural"
    } else {
        "lammps"
    };
    let backend_raw = match cli.value("--backend") {
        Ok(v) => v.unwrap_or(default_backend_slug),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let backend = match backend_raw {
        "neural" | "offline-neural" => {
            if no_reactive_nn {
                eprintln!(
                    "--no-reactive-nn conflicts with --backend neural; use --backend lammps or --backend mlip."
                );
                return ExitCode::from(2);
            }
            ReactiveBackendKind::NeuralMechanosynth
        }
        "lammps" | "airebo" => ReactiveBackendKind::LammpsAirebo,
        "mlip" => ReactiveBackendKind::MlipHttp,
        other => {
            eprintln!("Unknown reactive backend '{other}'. Use neural, lammps, or mlip.");
            return ExitCode::from(2);
        }
    };
    let stiffness_scale = match cli.f64_or("--stiffness-scale", 1.0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let temperature_k = match cli.f64_or("--temp", 300.0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let cache_in_opt = match cli.value("--cache-in") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let explicit_ge = cli.bool_flag("--ge-tips");
    let no_ge = cli.bool_flag("--no-ge-tips");
    let reactive_weights_path = match cli.value("--reactive-weights") {
        Ok(v) => v
            .filter(|val| !val.eq_ignore_ascii_case("bundled"))
            .map(PathBuf::from),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let mlip_url = match cli.value("--mlip-url") {
        Ok(v) => v.unwrap_or("http://127.0.0.1:8765/evaluate").to_string(),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let potential_dir = match cli.value("--potential-dir") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let work_dir = match cli.value("--work-dir") {
        Ok(v) => v
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("eutactic_m12_cli_factory")),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let enable_kmc_defects = cli.bool_flag("--kmc-defects");
    let no_yield_rank = cli.bool_flag("--no-yield-rank");
    let yield_weights_opt = match cli.value("--yield-weights") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let out_xyz_opt = match cli.value("--out") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let report_opt = match cli.value("--report") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let cache_out_opt = match cli.value("--cache-out") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = cli.finish() {
        eprintln!("{e}");
        return ExitCode::from(2);
    }

    let plan: AtomicCamPlan = if let Some(plan_path) = plan_opt {
        let text = match std::fs::read_to_string(plan_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Failed to read CAM plan '{plan_path}': {e}");
                return ExitCode::from(1);
            }
        };
        match serde_json::from_str(&text) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Invalid .eutactic-build.json plan '{plan_path}': {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        let built = match build_cam_target_from_source(&source, target_opt) {
            Ok(b) => b,
            Err(msg) => {
                eprintln!("{msg}");
                return ExitCode::from(1);
            }
        };
        let yield_mode = if no_yield_rank {
            ChemicalYieldMode::Off
        } else if yield_weights_opt.is_some() {
            ChemicalYieldMode::Neural
        } else {
            ChemicalYieldMode::default_for_build()
        };
        let custom_predictor = if yield_mode.is_enabled() {
            if let Some(p) = yield_weights_opt {
                match ChemicalYieldPredictor::from_file(Path::new(p)) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        eprintln!("Failed to load --yield-weights '{p}': {err}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                ChemicalYieldPredictor::bundled().ok().cloned()
            }
        } else {
            None
        };
        let cam_cfg = CamConfig {
            compliance: ComplianceClass::from_stiffness_scale(stiffness_scale),
            check_dfm_reach: false,
            yield_mode,
            rank_by_yield_risk: yield_mode.is_enabled() && !no_yield_rank,
            ..CamConfig::default()
        };
        match compile_atomic_cam_with_predictor(
            &built.assembly,
            &cam_cfg,
            custom_predictor.as_ref(),
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Atomic CAM compilation failed: {e}");
                return ExitCode::from(1);
            }
        }
    };

    let mut cache = if let Some(cache_in) = cache_in_opt {
        match std::fs::read_to_string(cache_in)
            .map_err(|e| e.to_string())
            .and_then(|s| MotifCache::from_json_str(&s).map_err(|e| e.to_string()))
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Failed to load motif cache '{cache_in}': {e}");
                return ExitCode::from(1);
            }
        }
    } else if let Some(ref project_path) = source.project_path {
        match ProjectBundle::read_path(&PathBuf::from(project_path)) {
            Ok(bundle) => bundle.motif_cache,
            Err(e) => {
                eprintln!("Failed to load motif cache from project '{project_path}': {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        MotifCache::new()
    };

    if explicit_ge && !backend.supports_germanium_tips() {
        eprintln!(
            "--ge-tips requires --backend neural or --backend mlip (LAMMPS CH.airebo only supports C and H)."
        );
        return ExitCode::from(2);
    }
    let use_heteroatomic_ge_tips = if no_ge {
        false
    } else if explicit_ge {
        true
    } else {
        backend == ReactiveBackendKind::NeuralMechanosynth
    };

    let exec_cfg = FactoryExecutionConfig {
        backend,
        mlip_url,
        potential_dir,
        reactive_weights_path,
        work_dir,
        temperature_k,
        stiffness_scale,
        use_heteroatomic_ge_tips,
        enable_kmc_defects,
        ..FactoryExecutionConfig::default()
    };

    let report = match execute_cam_plan_with_cache(&plan, &mut cache, &exec_cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Additive factory execution failed: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(out_xyz) = out_xyz_opt
        && let Some(ref grown) = report.grown_assembly
    {
        let drc = run_drc(grown, &DrcConfig::default());
        let xyz = export_extxyz(grown, Some(&drc));
        if let Err(e) = std::fs::write(out_xyz, xyz) {
            eprintln!("Failed to write grown structure '{out_xyz}': {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(rep_path) = report_opt {
        match serde_json::to_string_pretty(&report) {
            Ok(text) => {
                if let Err(e) = std::fs::write(rep_path, text) {
                    eprintln!("Failed to write reliability report '{rep_path}': {e}");
                    return ExitCode::from(1);
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize reliability report: {e}");
                return ExitCode::from(1);
            }
        }
    }
    if let Some(cache_out) = cache_out_opt {
        match cache.to_json_string() {
            Ok(text) => {
                if let Err(e) = std::fs::write(cache_out, text) {
                    eprintln!("Failed to write motif cache '{cache_out}': {e}");
                    return ExitCode::from(1);
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize motif cache: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let passed = report.final_drc_errors == 0 && report.defect_count == 0;
    if as_json {
        if let Ok(text) = serde_json::to_string_pretty(&report) {
            println!("{text}");
        }
    } else {
        println!(
            "Factory Part: {} ({} seed → {} grown atoms · {} layers)",
            report.part_name, report.seed_atoms, report.final_atoms, report.layers_completed
        );
        println!(
            "Provenance:   {} Live Reactive · {} Cached Verified Motif ({:.1}% hit rate) · {} Carousel Recharges",
            report.live_reactive_steps,
            report.cached_motif_steps,
            report.cache_hit_rate * 100.0,
            report.recharge_steps
        );
        println!(
            "Reliability:  max p_err = {:.3e} · expected yield = {:.6}% · defects = {}",
            report.worst_step_error_prob,
            report.expected_yield_fraction * 100.0,
            report.defect_count
        );
        println!(
            "Telemetry:    ΔE = {:.2} eV · sim time = {:.1} ns · wall = {:.0} ms · final DRC = {} errors, {} warnings",
            report.total_energy_ev,
            report.simulated_time_ns,
            report.wall_ms,
            report.final_drc_errors,
            report.final_drc_warnings
        );
        if let Some(ref ood) = report.ood_report
            && let Some(ref warn) = ood.warning
        {
            println!(
                "Trust Warning: {warn} (peak OOD={:.2}× · {} OOD frames)",
                ood.max_ood_score, ood.ood_frame_count
            );
        }
    }

    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

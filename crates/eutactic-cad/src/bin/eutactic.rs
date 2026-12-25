//! Silent headless CLI for `eutactic` (build, Atomic DRC, LAMMPS & Extended XYZ export).

use std::path::PathBuf;
use std::process::ExitCode;

use eutactic_cad::{PresetKind, PresetParams, build_preset};
use eutactic_core::BuildBudget;
use eutactic_phys::{
    FireConfig, ForceFieldTopology, LammpsExportOptions, LammpsPotential, compute_mate_pmf,
    export_extxyz, export_lammps_deck, relax_fire_cpu, write_lammps_deck,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    match cmd {
        "list-presets" => {
            for kind in PresetKind::ALL {
                println!("{:<18} {}", kind.cli_slug(), kind.display_name());
            }
            ExitCode::SUCCESS
        }
        "build" | "drc" => run_build_or_drc(&args[1..]),
        "relax" => run_relax(&args[1..]),
        "pmf" => run_pmf(&args[1..]),
        "export-lammps" => run_export_lammps(&args[1..]),
        "export-xyz" => run_export_xyz(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown command '{other}'. Run `eutactic --help` for usage.");
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!("eutactic — headless atomic CAD & Atomic DRC CLI");
    println!();
    println!("Commands:");
    println!("  list-presets");
    println!("  build         --preset <slug> [--json]");
    println!("  drc           --preset <slug> [--json]");
    println!("  relax         --preset <slug> [--steps <n>] [--json]");
    println!("  pmf           --preset <slug> [--samples <n>] [--relax-steps <n>] [--json]");
    println!(
        "  export-lammps --preset <slug> --out <dir> [--potential airebo|airebo-m|tersoff] [--potential-dir <dir>] [--steps <n>]"
    );
    println!("  export-xyz    --preset <slug> --out <file.xyz>");
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair.first().map(String::as_str) == Some(name))
        .and_then(|pair| pair.get(1).map(String::as_str))
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_preset(args: &[String]) -> Result<PresetParams, String> {
    let slug = flag_value(args, "--preset").unwrap_or("sleeve-bearing");
    let kind = PresetKind::from_cli_slug(slug)
        .ok_or_else(|| format!("Unknown preset '{slug}'. Run `eutactic list-presets`."))?;
    Ok(PresetParams::default_for(kind))
}

fn run_build_or_drc(args: &[String]) -> ExitCode {
    let params = match parse_preset(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let out = match build_preset(&params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };

    if has_flag(args, "--json") {
        let summary = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "parts": out.assembly.parts.len(),
            "errors": out.drc.error_count,
            "warnings": out.drc.warning_count,
            "advisories": out.drc.advisory_count,
            "min_inter_part_clearance_angstrom": out.drc.min_inter_part_clearance_angstrom,
            "findings": out.drc.findings,
        });
        if let Ok(text) = serde_json::to_string_pretty(&summary) {
            println!("{text}");
        }
    } else {
        println!("Assembly:  {}", out.assembly.name);
        println!(
            "Atoms:     {} across {} parts",
            out.assembly.atoms.len(),
            out.assembly.parts.len()
        );
        if let Some(gap) = out.drc.min_inter_part_clearance_angstrom {
            println!("Clearance: {:.3} nm ({:.3} Å)", gap * 0.1, gap);
        }
        println!(
            "DRC:       {} errors, {} warnings, {} advisories",
            out.drc.error_count, out.drc.warning_count, out.drc.advisory_count
        );
        for f in out.drc.findings.iter().take(12) {
            println!("  [{}] {}", f.severity.display_name(), f.summary);
        }
    }

    if out.drc.is_clean() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_export_lammps(args: &[String]) -> ExitCode {
    let params = match parse_preset(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./lammps_deck"));
    let potential = match flag_value(args, "--potential").unwrap_or("airebo") {
        "airebo-m" => LammpsPotential::AireboMorse,
        "tersoff" => LammpsPotential::Tersoff,
        _ => LammpsPotential::Airebo,
    };
    let steps = flag_value(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2_000);

    let out = match build_preset(&params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };

    let opts = LammpsExportOptions {
        potential,
        nvt_steps: steps,
        nve_steps: steps,
        potential_dir: flag_value(args, "--potential-dir").map(str::to_string),
        ..LammpsExportOptions::default()
    };

    match export_lammps_deck(&out.assembly, &opts)
        .and_then(|deck| write_lammps_deck(&deck, &out_dir))
    {
        Ok(()) => {
            println!(
                "Exported {} ({} atoms) to {}",
                out.assembly.name,
                out.assembly.atoms.len(),
                out_dir.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

fn run_export_xyz(args: &[String]) -> ExitCode {
    let params = match parse_preset(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or("./assembly.xyz"));
    let out = match build_preset(&params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let content = export_extxyz(&out.assembly, Some(&out.drc));
    match std::fs::write(&out_path, content) {
        Ok(()) => {
            println!(
                "Exported {} ({} atoms) to {}",
                out.assembly.name,
                out.assembly.atoms.len(),
                out_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("Failed to write {}: {err}", out_path.display());
            ExitCode::from(1)
        }
    }
}

fn run_relax(args: &[String]) -> ExitCode {
    let params = match parse_preset(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let steps = flag_value(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(180);
    let out = match build_preset(&params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
    let res = relax_fire_cpu(
        &topo,
        &out.assembly.posed_positions(),
        &FireConfig {
            max_steps: steps,
            ..FireConfig::default()
        },
    );
    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "steps_taken": res.steps_taken,
            "converged": res.converged,
            "initial_energy": res.initial_energy,
            "final_energy": res.final_energy,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!("Assembly:     {}", out.assembly.name);
        println!(
            "Steps:        {} (converged={})",
            res.steps_taken, res.converged
        );
        println!(
            "Energy:       {:.3} eV -> {:.3} eV (Δ = {:.3} eV)",
            res.initial_energy.total_ev,
            res.final_energy.total_ev,
            res.final_energy.total_ev - res.initial_energy.total_ev
        );
        println!(
            "Max |F|:      {:.4} eV/Å -> {:.4} eV/Å",
            res.initial_energy.max_force_ev_a, res.final_energy.max_force_ev_a
        );
    }
    ExitCode::SUCCESS
}

fn run_pmf(args: &[String]) -> ExitCode {
    let params = match parse_preset(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let samples = flag_value(args, "--samples")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(19);
    let relax_steps = flag_value(args, "--relax-steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let out = match build_preset(&params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let Some(curve) = compute_mate_pmf(&out.assembly, 0, samples, relax_steps) else {
        eprintln!(
            "Preset '{}' has no movable kinematic mate.",
            out.assembly.name
        );
        return ExitCode::from(1);
    };
    if has_flag(args, "--json") {
        if let Ok(text) = serde_json::to_string_pretty(&curve) {
            println!("{text}");
        }
    } else {
        println!("Mate:         {}", curve.mate_name);
        println!(
            "Barrier:      {:.4} eV ({:.1} meV · {:.2} kT @ 300 K)",
            curve.barrier_ev,
            curve.barrier_ev * 1_000.0,
            curve.barrier_ev / 0.025_852
        );
        println!(
            "Min / Max:    {:.1}{} / {:.1}{}",
            curve.min_coordinate, curve.unit_label, curve.max_coordinate, curve.unit_label
        );
    }
    ExitCode::SUCCESS
}

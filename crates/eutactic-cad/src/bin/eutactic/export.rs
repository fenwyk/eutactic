//! Molecular dynamics & structure export subcommands (LAMMPS, GROMACS, PSF/PDB, XYZ, MMP, SAMSON, compare-relaxed).

use std::path::PathBuf;
use std::process::ExitCode;

use eutactic_phys::{
    LammpsExportOptions, LammpsPotential, RoundTripVerdict, compare_relaxed_structure,
    export_extxyz, write_gromacs_streaming, write_lammps_deck_streaming, write_mmp_file,
    write_pdb_file, write_psf_pdb_streaming, write_samson_bundle,
};

use crate::args::{CliArgs, CliAssemblySource};

pub(crate) fn run_export_lammps(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_dir = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./lammps_deck")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let potential_raw = match cli.value("--potential") {
        Ok(v) => v.unwrap_or("airebo"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let potential = match potential_raw {
        "airebo-m" => LammpsPotential::AireboMorse,
        "tersoff" => LammpsPotential::Tersoff,
        "bonded" | "molecular" => LammpsPotential::BondedMolecular,
        "reaxff" | "reax" => LammpsPotential::Reaxff,
        "mace" | "mlip" => LammpsPotential::MlipMace,
        _ => LammpsPotential::Airebo,
    };
    let steps = match cli.usize_or("--steps", 2_000) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let actuation_steps = match cli.usize_or("--actuation-steps", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let actuation_period_ps = match cli.f64_or("--actuation-period", 50.0) {
        Ok(v) => v,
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
    let include_part_groups = !cli.bool_flag("--no-part-groups");
    let dump_dcd = cli.bool_flag("--dcd");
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

    let out = match source.build() {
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
        potential_dir,
        include_part_groups,
        actuation_steps,
        actuation_period_ps,
        dump_dcd,
        ..LammpsExportOptions::default()
    };

    match write_lammps_deck_streaming(&out.assembly, &opts, &out_dir) {
        Ok(rep) => {
            if as_json {
                if let Ok(text) = serde_json::to_string_pretty(&rep) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Exported {} ({} atoms · {} bonds · {} angles · {} dihedrals · {:.2} MiB) to {}",
                    out.assembly.name,
                    rep.atoms,
                    rep.bonds,
                    rep.angles,
                    rep.dihedrals,
                    rep.data_bytes as f64 / (1024.0 * 1024.0),
                    out_dir.display()
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_export_gromacs(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_dir = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./gromacs_topology")),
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
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_gromacs_streaming(&out.assembly, &out_dir) {
        Ok(rep) => {
            if as_json {
                if let Ok(text) = serde_json::to_string_pretty(&rep) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Exported {} [{}] ({} atoms · {} bonds · {} angles · {} dihedrals · {:.2} MiB) to {}",
                    out.assembly.name,
                    rep.format,
                    rep.atoms,
                    rep.bonds,
                    rep.angles,
                    rep.dihedrals,
                    rep.total_bytes as f64 / (1024.0 * 1024.0),
                    out_dir.display()
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_export_psf(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_dir = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./psf_topology")),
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
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_psf_pdb_streaming(&out.assembly, &out_dir) {
        Ok(rep) => {
            if as_json {
                if let Ok(text) = serde_json::to_string_pretty(&rep) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Exported {} [{}] ({} atoms · {} bonds · {} angles · {} dihedrals · {:.2} MiB) to {}",
                    out.assembly.name,
                    rep.format,
                    rep.atoms,
                    rep.bonds,
                    rep.angles,
                    rep.dihedrals,
                    rep.total_bytes as f64 / (1024.0 * 1024.0),
                    out_dir.display()
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_export_xyz(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_path = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./assembly.xyz")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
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
    let out = match source.build() {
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

pub(crate) fn run_export_mmp(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_path = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./assembly.mmp")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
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
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_mmp_file(&out.assembly, &out_path) {
        Ok(bytes) => {
            println!(
                "Exported {} [NanoEngineer-1 MMP] ({} atoms · {:.2} KiB) to {}",
                out.assembly.name,
                out.assembly.atoms.len(),
                bytes as f64 / 1024.0,
                out_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_export_pdb(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_path = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./assembly.pdb")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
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
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_pdb_file(&out.assembly, &out_path) {
        Ok(bytes) => {
            println!(
                "Exported {} [PDB + CONECT Hybrid-36] ({} atoms · {:.2} KiB) to {}",
                out.assembly.name,
                out.assembly.atoms.len(),
                bytes as f64 / 1024.0,
                out_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_export_samson(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_dir = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./samson_bundle")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let slug_opt = match cli.value("--slug") {
        Ok(v) => v.map(str::to_string),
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
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let slug = slug_opt.unwrap_or_else(|| {
        let s: String = out
            .assembly
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        s.trim_matches('_').to_string()
    });
    match write_samson_bundle(&out.assembly, &slug, &out_dir) {
        Ok(rep) => {
            if as_json {
                if let Ok(text) = serde_json::to_string_pretty(&rep) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Exported SAMSON bundle ({} atoms · {} bonds · {} parts · {} frozen anchors · {:.2} KiB .mol2) to {}",
                    rep.atoms,
                    rep.bonds,
                    rep.parts,
                    rep.frozen_atoms,
                    rep.mol2_bytes as f64 / 1024.0,
                    out_dir.display()
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

pub(crate) fn run_compare_relaxed(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let rel_path_str = match cli.value("--relaxed") {
        Ok(Some(v)) => v,
        Ok(None) => {
            eprintln!("Missing required flag: --relaxed <file>");
            return ExitCode::from(2);
        }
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
    let rel_path = PathBuf::from(rel_path_str);
    let rel_text = match std::fs::read_to_string(&rel_path) {
        Ok(t) => t,
        Err(err) => {
            eprintln!(
                "Failed to read relaxed file '{}': {err}",
                rel_path.display()
            );
            return ExitCode::from(1);
        }
    };
    let filename = rel_path.file_name().map_or_else(
        || rel_path_str.to_string(),
        |s| s.to_string_lossy().to_string(),
    );
    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match compare_relaxed_structure(&out.assembly, &rel_text, &filename) {
        Ok(rep) => {
            if as_json {
                if let Ok(text) = serde_json::to_string_pretty(&rep) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Relaxed Round-Trip Verification: {} ({})",
                    rep.verdict.display_name(),
                    rep.source_filename
                );
                println!(
                    "  RMSD: {:.4} Å | p95: {:.4} Å | Max: {:.4} Å (atom #{})",
                    rep.overall_rmsd_a,
                    rep.p95_disp_a,
                    rep.max_disp_a,
                    rep.max_disp_atom_idx + 1
                );
                println!(
                    "  Bond Diff: +{} formed / -{} broken | DRC Errors: {} -> {}",
                    rep.bonds_formed, rep.bonds_broken, rep.cad_drc_errors, rep.relaxed_drc_errors
                );
                for p in &rep.parts {
                    println!(
                        "  Part {}: {} ({} atoms) — RMSD {:.4} Å, Max {:.4} Å, COM shift {:.4} Å",
                        p.part_id, p.name, p.atom_count, p.rmsd_a, p.max_disp_a, p.com_shift_a
                    );
                }
            }
            if rep.verdict == RoundTripVerdict::StructuralFailure {
                ExitCode::from(2)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

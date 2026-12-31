//! Silent headless CLI for `eutactic` (build, Atomic DRC, LAMMPS & Extended XYZ export).

use std::path::PathBuf;
use std::process::ExitCode;

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, EngineeringReportConfig, FactoryTargetKind, FactoryTargetParams,
    PlanetaryReducerParams, PresetKind, PresetParams, ProjectBundle, ReactiveArmScale,
    ReactiveScenario, ReactiveSubboxParams, RecipeTemplate, StewartPlatformParams,
    StewartWorkstationParams, audit_all_builtin_presets, build_factory_target, build_preset,
    build_reactive_subbox_full, build_recipe, build_stewart_platform,
    compile_recipe_machine_for_assembly, default_machine_spec_for_preset,
    generate_stewart_pick_and_place_trajectory, write_engineering_package,
};
use eutactic_core::{
    AtomFlags, AtomicCamPlan, BuildBudget, CamConfig, ComplianceClass, DfmBuildMode, DfmConfig,
    DrcConfig, ImportOptions, KinematicMate, MechanosyntheticOp, PassivationStats, SubboxConfig,
    SubboxShape, TooltipKind, TooltipRack, carve_reactive_subbox, compile_atomic_cam,
    find_diamond_100_epitaxial_pairs, import_structure_str, resolve_dimer_partner, run_atomic_dfm,
    run_drc, suggested_subbox_center,
};
use eutactic_phys::{
    BoundarySpringCalibration, FactoryExecutionConfig, FireConfig, FireWarmStartModel,
    ForceFieldTopology, LammpsExportOptions, LammpsPotential, LangevinConfig, MachineSpec, MdDrive,
    MdDriveKind, MechanosynthConfig, MlipClientConfig, MlipHttpClient, MotifCache,
    MultibodySimulation, ReactiveBackendKind, ReactiveDriveProtocol, RoundTripVerdict,
    StericCalibrationConfig, StiffnessProbeConfig, TwoScaleDeltaPotential, calibrate_steric_cell,
    calibrate_steric_cell_with_delta, compare_relaxed_structure, compute_mate_pmf,
    compute_mate_pmf_with_delta, compute_part_stiffness_6x6, compute_part_stiffness_6x6_with_delta,
    execute_cam_plan_with_cache, execute_mechanosynthetic_stroke, export_extxyz,
    export_reactive_subbox_lammps_deck, md_drives_from_assembly_mates_with_options,
    measure_part_com_drift_a, measure_part_rotation_deg, parse_trajectory_bytes_auto,
    relax_fire_cpu, relax_fire_cpu_with_delta, relax_fire_cpu_with_delta_and_warmstart,
    relax_fire_cpu_with_warmstart, run_lammps_reactive_subbox, run_langevin_md_cpu,
    run_langevin_md_cpu_with_delta, run_mlip_reactive_subbox, run_neural_reactive_subbox,
    write_gromacs_streaming, write_lammps_deck_streaming, write_mmp_file, write_pdb_file,
    write_psf_pdb_streaming, write_reactive_lammps_deck, write_samson_bundle,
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
        "import-info" => run_import_info(&args[1..]),
        "init-recipe" => run_init_recipe(&args[1..]),
        "validate-recipe" => run_validate_recipe(&args[1..]),
        "dfm" => run_dfm_cli(&args[1..]),
        "relax" => run_relax(&args[1..]),
        "md" => run_md(&args[1..]),
        "stiffness" => run_stiffness(&args[1..]),
        "pmf" => run_pmf(&args[1..]),
        "calibrate-steric" => run_calibrate_steric(&args[1..]),
        "inspect-trajectory" => run_inspect_trajectory(&args[1..]),
        "stewart-report" => run_stewart_report(&args[1..]),
        "reactive-subbox" => run_reactive_subbox_cli(&args[1..]),
        "mechanosynth" => run_mechanosynth_cli(&args[1..]),
        "machine" => run_machine_cli(&args[1..]),
        "cam" => run_cam_cli(&args[1..]),
        "factory" => run_factory_cli(&args[1..]),
        "report" => run_report_cli(&args[1..]),
        "audit-presets" => run_audit_presets_cli(&args[1..]),
        "project" => run_project_cli(&args[1..]),
        "export-lammps" => run_export_lammps(&args[1..]),
        "export-samson" => run_export_samson(&args[1..]),
        "compare-relaxed" => run_compare_relaxed(&args[1..]),
        "export-gromacs" => run_export_gromacs(&args[1..]),
        "export-psf" => run_export_psf(&args[1..]),
        "export-xyz" => run_export_xyz(&args[1..]),
        "export-mmp" => run_export_mmp(&args[1..]),
        "export-pdb" => run_export_pdb(&args[1..]),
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
    println!(
        "  init-recipe        [--template bearing|flexure|workpiece] --out <file.eutactic.toml> [--format toml|json]"
    );
    println!("  validate-recipe    --recipe <file.toml|json> [--set key=val ...] [--json]");
    println!("  import-info        --input <file.xyz|pdb|mmp|data|cif|gro|sdf|mol2> [--json]");
    println!(
        "  build              (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--json]"
    );
    println!(
        "  drc                (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--json]"
    );
    println!(
        "  dfm                (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--tooltip dcb6ge|h-abstraction|h-donation] [--mode final|layer-z] [--json]"
    );
    println!(
        "  relax              (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--steps <n>] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--warmstart <bundled|off|weights.efire>] [--no-warmstart] [--out <relaxed.xyz>] [--json]"
    );
    println!(
        "  md                 (--preset <slug> | --recipe <file> | --project <path> | --input <file>) [--set key=val ...] [--temp <K>] [--steps <n>] [--dt <fs>] [--damp <fs>] [--drive-mates] [--omega <rad/ps> | --period-ps <ps>] [--hub-fraction <0.15..0.70>] [--torque <eV>] [--max-frames <n>] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--out <traj.xyz>] [--json]"
    );
    println!(
        "  stiffness          (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--part <id>] [--relax-steps <n>] [--temp <K>] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--json]"
    );
    println!(
        "  pmf                (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--mate <idx>] [--samples <n>] [--relax-steps <n>] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--json]"
    );
    println!(
        "  calibrate-steric   (--cell <slug> | --recipe <file>) [--set key=val ...] [--mate <idx>] --out <calibrated.json> [--samples <n>] [--relax-steps <n>] [--measure-drag] [--drag-steps <n>] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--csv <pmf.csv>]"
    );
    println!("  inspect-trajectory --input <dump.lammpstrj|traj.dcd|traj.gro|traj.xyz> [--json]");
    println!("  stewart-report     [--full-20nm] [--json]");
    println!(
        "  reactive-subbox    [--scenario h-abstraction|c2-deposition|carved-stewart] [--preset <slug> | --recipe <file> | --input <file>] [--set key=val ...] [--radius <Å>] [--arm-scale interactive|full-20nm] [--backend export|neural|lammps|mlip] [--reactive-weights <path.ereact>] [--no-reactive-nn] [--potential-dir <dir>] [--mlip-url <url>] [--out <dir>] [--steps <n>] [--json]"
    );
    println!(
        "  mechanosynth       [--preset diamond-100-seed | --recipe <file> | --input <file>] [--set key=val ...] (--op abstract-h|deposit-c2|donate-h [--site <idx>] [--site-b <idx>] | --sequence grow-dimer) [--backend neural|lammps|mlip] [--no-reactive-nn] [--reactive-weights <path.ereact>] [--ge-tips | --no-ge-tips] [--stiffness-scale <f>] [--mlip-url <url>] [--potential-dir <dir>] [--work-dir <dir>] [--out <grown.xyz>] [--json]"
    );
    println!(
        "  machine            [--preset planetary-reducer|stewart-workstation|<slug> | --recipe <file> | --project <path> | --input <file> [--revolute-part <id>]] [--full-scale] [--set key=val ...] [--steps <n>] [--dt-fs <fs>] [--temp <K>] [--drive-scale <f>] [--charges <neural|gasteiger|off|weights.epolr>] [--no-polar-charges] [--check-envelope] [--envelope-samples <n>] [--json]"
    );
    println!(
        "  cam                [--target diamond-rod|stepped-anvil | --preset <slug> | --recipe <file> | --input <file>] [--set key=val ...] [--compliance 12nm|20nm|degraded] [--check-dfm] [--out <plan.eutactic-build.json>] [--json]"
    );
    println!(
        "  factory            [--plan <plan.eutactic-build.json> | --target diamond-rod|stepped-anvil | --preset <slug> | --recipe <file>] [--backend neural|lammps|mlip] [--no-reactive-nn] [--reactive-weights <path.ereact>] [--ge-tips | --no-ge-tips] [--stiffness-scale <f>] [--temp <K>] [--potential-dir <dir>] [--mlip-url <url>] [--work-dir <dir>] [--cache-in <cache.json>] [--cache-out <cache.json>] [--out <grown.xyz>] [--report <reliability.json>] [--kmc-defects] [--json]"
    );
    println!(
        "  report             (--preset <slug> | --recipe <file> | --project <path> | --input <file>) --out <dir> [--set key=val ...] [--skip-dfm] [--swept-samples <n>] [--json]"
    );
    println!("  audit-presets      [--include-million] [--json]");
    println!("  project            (info | pack | unpack) --in <path> [--out <path>] [--json]");
    println!(
        "  export-lammps      (--preset <slug> | --recipe <file> | --project <path> | --input <file>) [--set key=val ...] --out <dir> [--potential airebo|airebo-m|tersoff|bonded|reaxff|mace] [--potential-dir <dir>] [--steps <n>] [--actuation-steps <n>] [--actuation-period <ps>] [--dcd] [--no-part-groups] [--skip-drc] [--max-atoms <n>] [--json]"
    );
    println!(
        "  export-samson      (--preset <slug> | --recipe <file> | --project <path> | --input <file>) [--set key=val ...] --out <dir> [--slug <name>] [--json]"
    );
    println!(
        "  compare-relaxed    (--preset <slug> | --recipe <file> | --project <path> | --input <file>) --relaxed <file> [--set key=val ...] [--json]"
    );
    println!(
        "  export-gromacs     (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] --out <dir> [--skip-drc] [--max-atoms <n>] [--json]"
    );
    println!(
        "  export-psf         (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] --out <dir> [--skip-drc] [--max-atoms <n>] [--json]"
    );
    println!(
        "  export-xyz         (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] --out <file.xyz>"
    );
    println!(
        "  export-mmp         (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] --out <file.mmp>"
    );
    println!(
        "  export-pdb         (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] --out <file.pdb>"
    );
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair.first().map(String::as_str) == Some(name))
        .and_then(|pair| pair.get(1).map(String::as_str))
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_usize_flag(args: &[String], name: &str, default: usize) -> Result<usize, String> {
    let Some(idx) = args.iter().position(|a| a == name) else {
        return Ok(default);
    };
    let Some(raw) = args.get(idx + 1) else {
        return Err(format!("Missing integer value after {name}."));
    };
    raw.parse::<usize>()
        .map_err(|_| format!("Invalid integer '{raw}' for {name}."))
}

fn parse_f64_flag(args: &[String], name: &str, default: f64) -> Result<f64, String> {
    let Some(idx) = args.iter().position(|a| a == name) else {
        return Ok(default);
    };
    let Some(raw) = args.get(idx + 1) else {
        return Err(format!("Missing numeric value after {name}."));
    };
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("Invalid numeric value '{raw}' for {name}."))
}

fn parse_preset(args: &[String]) -> Result<PresetParams, String> {
    let slug = flag_value(args, "--preset").unwrap_or("sleeve-bearing");
    let kind = PresetKind::from_cli_slug(slug)
        .ok_or_else(|| format!("Unknown preset '{slug}'. Run `eutactic list-presets`."))?;
    Ok(PresetParams::default_for(kind))
}

fn parse_set_overrides(args: &[String]) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--set" {
            let Some(kv) = args.get(i + 1) else {
                return Err("Missing KEY=VALUE after --set.".to_string());
            };
            let Some((k, v_str)) = kv.split_once('=') else {
                return Err(format!("Invalid --set '{kv}'. Expected KEY=VALUE."));
            };
            let v: f64 = v_str
                .parse()
                .map_err(|_| format!("Invalid numeric value '{v_str}' for --set {k}."))?;
            out.push((k.trim().to_string(), v));
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

fn build_from_cli_source(args: &[String]) -> Result<BuildOutput, String> {
    let max_atoms = parse_usize_flag(args, "--max-atoms", BuildBudget::default().max_atoms)?;
    let budget = BuildBudget {
        max_atoms,
        ..BuildBudget::default()
    };
    if let Some(project_path) = flag_value(args, "--project") {
        let bundle =
            ProjectBundle::read_path(&PathBuf::from(project_path)).map_err(|e| e.to_string())?;
        let overrides = parse_set_overrides(args)?;
        let (built, _, _) = bundle
            .compile_assembly(&overrides, &budget)
            .map_err(|e| e.to_string())?;
        return Ok(built);
    }
    if let Some(input_path) = flag_value(args, "--input") {
        let path = PathBuf::from(input_path);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        let filename = path.file_name().map(|f| f.to_string_lossy().to_string());
        let stem = path
            .file_stem()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| "Imported Structure".to_string());
        let (assembly, _summary) =
            import_structure_str(&stem, filename.as_deref(), &text, &ImportOptions::default())
                .map_err(|e| e.to_string())?;
        let drc = if has_flag(args, "--skip-drc") {
            eutactic_core::DrcReport {
                findings: Vec::new(),
                error_count: 0,
                warning_count: 0,
                advisory_count: 0,
                min_inter_part_clearance_angstrom: None,
                per_atom_clearance_angstrom: Vec::new(),
            }
        } else {
            run_drc(&assembly, &DrcConfig::default())
        };
        return Ok(BuildOutput {
            assembly,
            drc,
            passivation: PassivationStats::default(),
        });
    }
    if let Some(recipe_path) = flag_value(args, "--recipe") {
        let mut recipe =
            AssemblyRecipe::from_file(&PathBuf::from(recipe_path)).map_err(|e| e.to_string())?;
        let overrides = parse_set_overrides(args)?;
        recipe
            .apply_param_overrides(&overrides)
            .map_err(|e| e.to_string())?;
        return build_recipe(&recipe, &budget).map_err(|e| e.to_string());
    }
    let params = parse_preset(args)?;
    build_preset(&params, &budget).map_err(|e| e.to_string())
}

fn run_import_info(args: &[String]) -> ExitCode {
    let Some(input_path) = flag_value(args, "--input") else {
        eprintln!("Missing --input <file.xyz|pdb|mmp|data|cif|gro|sdf|mol2>.");
        return ExitCode::from(2);
    };
    let path = PathBuf::from(input_path);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("Failed to read '{}': {err}", path.display());
            return ExitCode::from(1);
        }
    };
    let filename = path.file_name().map(|f| f.to_string_lossy().to_string());
    let stem = path
        .file_stem()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "Imported Structure".to_string());
    let (asm, summary) =
        match import_structure_str(&stem, filename.as_deref(), &text, &ImportOptions::default()) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
    let drc = run_drc(&asm, &DrcConfig::default());
    let bounds = asm.posed_bounds();

    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "name": asm.name,
            "format": summary.format.display_name(),
            "atoms": summary.atom_count,
            "bonds": summary.bond_count,
            "parts": summary.part_count,
            "bonds_inferred": summary.bonds_inferred,
            "skipped_bondpoints": summary.skipped_bondpoints,
            "drc_errors": drc.error_count,
            "drc_warnings": drc.warning_count,
            "bounds_angstrom": bounds.map(|b| {
                serde_json::json!({
                    "min": [b.min.x, b.min.y, b.min.z],
                    "max": [b.max.x, b.max.y, b.max.z],
                })
            }),
        });
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            println!("{json}");
        }
    } else {
        println!("Assembly:  {}", asm.name);
        println!("Format:    {}", summary.format.display_name());
        println!(
            "Structure: {} atoms · {} bonds ({}) · {} part(s)",
            summary.atom_count,
            summary.bond_count,
            if summary.bonds_inferred {
                "inferred"
            } else {
                "explicit"
            },
            summary.part_count
        );
        if summary.skipped_bondpoints > 0 {
            println!(
                "Skipped:   {} open bondpoints (Z=0)",
                summary.skipped_bondpoints
            );
        }
        if let Some(b) = bounds {
            let ext = b.max - b.min;
            println!("Span:      {:.2} × {:.2} × {:.2} Å", ext.x, ext.y, ext.z);
        }
        println!(
            "DRC:       {} errors, {} warnings, {} advisories",
            drc.error_count, drc.warning_count, drc.advisory_count
        );
    }
    ExitCode::SUCCESS
}

fn run_init_recipe(args: &[String]) -> ExitCode {
    let tmpl_slug = flag_value(args, "--template").unwrap_or("bearing");
    let Some(tmpl) = RecipeTemplate::from_cli_slug(tmpl_slug) else {
        eprintln!("Unknown template '{tmpl_slug}'. Use bearing, flexure, or workpiece.");
        return ExitCode::from(2);
    };
    let fmt = flag_value(args, "--format").unwrap_or("toml");
    let default_name = if fmt.eq_ignore_ascii_case("json") {
        format!("./{}.eutactic.json", tmpl.cli_slug())
    } else {
        format!("./{}.eutactic.toml", tmpl.cli_slug())
    };
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or(&default_name));

    let content = if fmt.eq_ignore_ascii_case("json")
        || out_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        match AssemblyRecipe::parse_str(tmpl.toml_source(), None).and_then(|r| r.to_json_string()) {
            Ok(j) => j,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    } else {
        tmpl.toml_source().to_string()
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = std::fs::create_dir_all(parent)
    {
        eprintln!("Failed to create directory {}: {err}", parent.display());
        return ExitCode::from(1);
    }
    if let Err(err) = std::fs::write(&out_path, content) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::from(1);
    }
    println!(
        "Created {} starter recipe at {}",
        tmpl.display_name(),
        out_path.display()
    );
    ExitCode::SUCCESS
}

fn run_validate_recipe(args: &[String]) -> ExitCode {
    if flag_value(args, "--recipe").is_none() {
        eprintln!("Missing --recipe <path>.");
        return ExitCode::from(2);
    }
    run_build_or_drc(args)
}

fn run_build_or_drc(args: &[String]) -> ExitCode {
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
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

fn run_dfm_cli(args: &[String]) -> ExitCode {
    let tooltip_slug = flag_value(args, "--tooltip").unwrap_or("dcb6ge");
    let Some(tooltip) = TooltipKind::from_cli_slug(tooltip_slug) else {
        eprintln!("Unknown tooltip '{tooltip_slug}'. Use dcb6ge, h-abstraction, or h-donation.");
        return ExitCode::from(2);
    };
    let mode_slug = flag_value(args, "--mode").unwrap_or("final");
    let Some(mode) = DfmBuildMode::from_cli_slug(mode_slug) else {
        eprintln!("Unknown mode '{mode_slug}'. Use final or layer-z.");
        return ExitCode::from(2);
    };

    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let cfg = DfmConfig {
        tooltip,
        mode,
        ..DfmConfig::default()
    };
    let report = run_atomic_dfm(&out.assembly, &cfg);

    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "tooltip": report.tooltip.display_name(),
            "mode": report.mode.display_name(),
            "surface_atoms": report.surface_atom_count,
            "clear": report.clear_count,
            "tight": report.tight_count,
            "blocked": report.blocked_count,
            "manufacturability_pct": report.manufacturability_pct,
            "clear_pct": report.clear_pct,
            "findings": report.findings,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!("Assembly:  {}", out.assembly.name);
        println!("Tooltip:   {}", report.tooltip.display_name());
        println!("Mode:      {}", report.mode.display_name());
        println!(
            "Reachable: {:.1}% ({} clear · {} tight · {} blocked of {} surface sites)",
            report.manufacturability_pct,
            report.clear_count,
            report.tight_count,
            report.blocked_count,
            report.surface_atom_count
        );
        for f in report.findings.iter().take(8) {
            println!("  [{}] {}", f.status.display_name(), f.summary);
        }
    }

    if report.is_manufacturable() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_export_lammps(args: &[String]) -> ExitCode {
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./lammps_deck"));
    let potential = match flag_value(args, "--potential").unwrap_or("airebo") {
        "airebo-m" => LammpsPotential::AireboMorse,
        "tersoff" => LammpsPotential::Tersoff,
        "bonded" | "molecular" => LammpsPotential::BondedMolecular,
        "reaxff" | "reax" => LammpsPotential::Reaxff,
        "mace" | "mlip" => LammpsPotential::MlipMace,
        _ => LammpsPotential::Airebo,
    };
    let steps = flag_value(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2_000);
    let actuation_steps = flag_value(args, "--actuation-steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let actuation_period_ps = match parse_f64_flag(args, "--actuation-period", 50.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let include_part_groups = !has_flag(args, "--no-part-groups");
    let dump_dcd = has_flag(args, "--dcd");

    let out = match build_from_cli_source(args) {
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
        include_part_groups,
        actuation_steps,
        actuation_period_ps,
        dump_dcd,
        ..LammpsExportOptions::default()
    };

    match write_lammps_deck_streaming(&out.assembly, &opts, &out_dir) {
        Ok(rep) => {
            if has_flag(args, "--json") {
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

fn run_export_gromacs(args: &[String]) -> ExitCode {
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./gromacs_topology"));
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_gromacs_streaming(&out.assembly, &out_dir) {
        Ok(rep) => {
            if has_flag(args, "--json") {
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

fn run_export_psf(args: &[String]) -> ExitCode {
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./psf_topology"));
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match write_psf_pdb_streaming(&out.assembly, &out_dir) {
        Ok(rep) => {
            if has_flag(args, "--json") {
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

fn run_export_xyz(args: &[String]) -> ExitCode {
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or("./assembly.xyz"));
    let out = match build_from_cli_source(args) {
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

fn run_export_mmp(args: &[String]) -> ExitCode {
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or("./assembly.mmp"));
    let out = match build_from_cli_source(args) {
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

fn run_export_pdb(args: &[String]) -> ExitCode {
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or("./assembly.pdb"));
    let out = match build_from_cli_source(args) {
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

fn run_export_samson(args: &[String]) -> ExitCode {
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./samson_bundle"));
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let slug = flag_value(args, "--slug")
        .map(str::to_string)
        .unwrap_or_else(|| {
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
            if has_flag(args, "--json") {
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

fn run_compare_relaxed(args: &[String]) -> ExitCode {
    let Some(rel_path_str) = flag_value(args, "--relaxed") else {
        eprintln!("Missing required flag: --relaxed <file>");
        return ExitCode::from(2);
    };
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
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    match compare_relaxed_structure(&out.assembly, &rel_text, &filename) {
        Ok(rep) => {
            if has_flag(args, "--json") {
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

fn load_cli_delta_potential(spec: &str) -> Result<TwoScaleDeltaPotential, String> {
    if spec.eq_ignore_ascii_case("bundled") || spec.eq_ignore_ascii_case("bundled-airebo") {
        TwoScaleDeltaPotential::bundled_airebo_ch_v1()
            .map_err(|err| format!("Failed to load bundled AIREBO delta potential: {err}"))
    } else if spec.eq_ignore_ascii_case("bundled-dft") || spec.eq_ignore_ascii_case("dft") {
        TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2()
            .map_err(|err| format!("Failed to load bundled DFT 9-element delta potential: {err}"))
    } else {
        TwoScaleDeltaPotential::from_file(spec)
            .map_err(|err| format!("Failed to load delta potential '{spec}': {err}"))
    }
}

fn run_relax(args: &[String]) -> ExitCode {
    let steps = match parse_usize_flag(args, "--steps", 180) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
    let warmstart_spec = if has_flag(args, "--no-warmstart") {
        "off"
    } else {
        flag_value(args, "--warmstart").unwrap_or("bundled")
    };
    let (use_warmstart, custom_warmstart, warmstart_label): (
        bool,
        Option<FireWarmStartModel>,
        String,
    ) = if warmstart_spec.eq_ignore_ascii_case("off")
        || warmstart_spec.eq_ignore_ascii_case("none")
        || warmstart_spec.eq_ignore_ascii_case("false")
    {
        (false, None, "Off (Standard FIRE)".to_owned())
    } else if warmstart_spec.eq_ignore_ascii_case("bundled")
        || warmstart_spec.eq_ignore_ascii_case("on")
    {
        let m = FireWarmStartModel::default_active();
        let lbl = format!("{} ({} params)", m.metadata.name, m.parameter_count());
        (true, None, lbl)
    } else {
        match FireWarmStartModel::from_file(warmstart_spec) {
            Ok(m) => {
                let lbl = format!("{} ({} params)", m.metadata.name, m.parameter_count());
                (true, Some(m), lbl)
            }
            Err(err) => {
                eprintln!("Failed to load FIRE warm-start model '{warmstart_spec}': {err}");
                return ExitCode::from(1);
            }
        }
    };
    let fire_cfg = FireConfig {
        max_steps: steps,
        use_neural_warmstart: use_warmstart,
        ..FireConfig::default()
    };
    let res = if let Some(pot_spec) = flag_value(args, "--delta-potential") {
        let delta = match load_cli_delta_potential(pot_spec) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        let elements: Vec<_> = out.assembly.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<_> = out.assembly.atoms.iter().map(|a| a.part_id).collect();
        let r = if let Some(ref wm) = custom_warmstart {
            relax_fire_cpu_with_delta_and_warmstart(
                &topo,
                &out.assembly.posed_positions(),
                &elements,
                &part_ids,
                &delta,
                &fire_cfg,
                wm,
            )
        } else {
            relax_fire_cpu_with_delta(
                &topo,
                &out.assembly.posed_positions(),
                &elements,
                &part_ids,
                &delta,
                &fire_cfg,
            )
        };
        match r {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Delta relaxation failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else if let Some(ref wm) = custom_warmstart {
        relax_fire_cpu_with_warmstart(&topo, &out.assembly.posed_positions(), &fire_cfg, wm)
    } else {
        relax_fire_cpu(&topo, &out.assembly.posed_positions(), &fire_cfg)
    };
    if let Some(out_xyz) = flag_value(args, "--out") {
        let mut relaxed = out.assembly.clone();
        relaxed.mates.clear();
        for (atom, &p) in relaxed.atoms.iter_mut().zip(res.positions.iter()) {
            atom.pos = [p.x, p.y, p.z];
        }
        let content = export_extxyz(&relaxed, None);
        if let Err(err) = std::fs::write(out_xyz, content) {
            eprintln!("Failed to write relaxed XYZ '{out_xyz}': {err}");
            return ExitCode::from(1);
        }
    }
    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "warmstart": warmstart_label,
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
        println!("Warm-start:   {warmstart_label}");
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
    let samples = match parse_usize_flag(args, "--samples", 19) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let relax_steps = match parse_usize_flag(args, "--relax-steps", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mate_idx = match parse_usize_flag(args, "--mate", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let curve_opt = if let Some(pot_spec) = flag_value(args, "--delta-potential") {
        let delta = match load_cli_delta_potential(pot_spec) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        match compute_mate_pmf_with_delta(&out.assembly, mate_idx, samples, relax_steps, &delta) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Delta PMF sweep failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        compute_mate_pmf(&out.assembly, mate_idx, samples, relax_steps)
    };
    let Some(curve) = curve_opt else {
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

fn run_calibrate_steric(args: &[String]) -> ExitCode {
    let samples = match parse_usize_flag(args, "--samples", 25) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let relax_steps = match parse_usize_flag(args, "--relax-steps", 20) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mate_idx = match parse_usize_flag(args, "--mate", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let drag_default = if has_flag(args, "--measure-drag") {
        300
    } else {
        0
    };
    let empirical_drag_steps = match parse_usize_flag(args, "--drag-steps", drag_default) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_path = PathBuf::from(flag_value(args, "--out").unwrap_or("./calibrated.json"));
    let csv_path = flag_value(args, "--csv").map(PathBuf::from);

    let (out, cal_slug) = if flag_value(args, "--recipe").is_some() {
        let built = match build_from_cli_source(args) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        (built, "recipe".to_string())
    } else {
        let slug = flag_value(args, "--cell")
            .or_else(|| flag_value(args, "--preset"))
            .unwrap_or("pdk0-interlock");
        let Some(kind) = PresetKind::from_cli_slug(slug) else {
            eprintln!("Unknown cell '{slug}'. Run `eutactic list-presets`.");
            return ExitCode::from(2);
        };
        let built = match build_preset(&PresetParams::default_for(kind), &BuildBudget::default()) {
            Ok(o) => o,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        (built, kind.cli_slug().to_string())
    };

    let cfg = StericCalibrationConfig {
        name: format!("eutactic-{cal_slug}-300k"),
        samples,
        relax_steps,
        empirical_drag_steps,
        ..StericCalibrationConfig::default()
    };

    let report = if let Some(pot_spec) = flag_value(args, "--delta-potential") {
        let delta = match load_cli_delta_potential(pot_spec) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        match calibrate_steric_cell_with_delta(&out.assembly, mate_idx, &cfg, &delta) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Delta calibration failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        match calibrate_steric_cell(&out.assembly, mate_idx, &cfg) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Calibration failed: {err}");
                return ExitCode::from(1);
            }
        }
    };

    let json = match report.to_steric_json() {
        Ok(j) => j,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    if let Err(err) = std::fs::write(&out_path, &json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::from(1);
    }
    if let Some(cp) = &csv_path
        && let Err(err) = std::fs::write(cp, report.to_pmf_csv())
    {
        eprintln!("Failed to write {}: {err}", cp.display());
        return ExitCode::from(1);
    }

    println!(
        "Cell:         {} ({} atoms)",
        out.assembly.name, report.atom_count
    );
    println!(
        "Stiffness:    {:.2} N/m (onset {:.3} stroke, R² = {:.4})",
        report.material.steric_stiffness_npm,
        report.material.steric_onset_stroke,
        report.material.pmf_fit.map_or(0.0, |f| f.r_squared)
    );
    println!(
        "Peak force:   {:.3} nN · Moving mass {:.3e} kg",
        report.peak_force_n * 1.0e9,
        report.moving_part_mass_kg
    );
    println!("Written:      {}", out_path.display());
    ExitCode::SUCCESS
}

fn run_md(args: &[String]) -> ExitCode {
    let temp_k = match parse_f64_flag(args, "--temp", 300.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let steps = match parse_usize_flag(args, "--steps", 300) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let dt_fs = match parse_f64_flag(args, "--dt", 0.5) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let damp_fs = match parse_f64_flag(args, "--damp", 100.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let drive_mates = has_flag(args, "--drive-mates");
    let period_ps = match flag_value(args, "--period-ps") {
        Some(raw) => match raw.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Some(v),
            _ => {
                eprintln!("Invalid --period-ps '{raw}' (expected positive number).");
                return ExitCode::from(2);
            }
        },
        None => None,
    };
    let omega_rad_ps = match period_ps {
        Some(p) => std::f64::consts::TAU / p,
        None => match parse_f64_flag(args, "--omega", std::f64::consts::TAU / 48.0) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        },
    };
    let hub_fraction = match flag_value(args, "--hub-fraction") {
        Some(raw) => match raw.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 && v <= 1.0 => Some(v),
            _ => {
                eprintln!("Invalid --hub-fraction '{raw}' (expected value in (0, 1]).");
                return ExitCode::from(2);
            }
        },
        None => None,
    };
    let torque_ev = flag_value(args, "--torque").and_then(|s| s.parse::<f64>().ok());
    let max_frames = flag_value(args, "--max-frames")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(48);

    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
    let drives: Vec<MdDrive> = if let Some(tq) = torque_ev {
        md_drives_from_assembly_mates_with_options(&out.assembly, omega_rad_ps, 0.5, hub_fraction)
            .into_iter()
            .map(|mut d| {
                if let MdDriveKind::KinematicRotate {
                    axis_origin_a,
                    axis_dir,
                    ..
                } = d.kind
                {
                    d.kind = MdDriveKind::ApplyTorque {
                        axis_origin_a,
                        axis_dir,
                        torque_ev: tq,
                    };
                }
                d
            })
            .collect()
    } else if drive_mates {
        md_drives_from_assembly_mates_with_options(&out.assembly, omega_rad_ps, 0.5, hub_fraction)
    } else {
        Vec::new()
    };
    let md_cfg = LangevinConfig {
        temp_k,
        dt_fs,
        damp_fs,
        steps,
        max_frames,
        drives,
        ..LangevinConfig::default()
    };
    let posed_raw = out.assembly.posed_positions();
    let start_pos = if !md_cfg.drives.is_empty() {
        relax_fire_cpu(
            &topo,
            &posed_raw,
            &FireConfig {
                max_steps: 30,
                ..FireConfig::default()
            },
        )
        .positions
    } else {
        posed_raw
    };
    let res = if let Some(pot_spec) = flag_value(args, "--delta-potential") {
        let delta = match load_cli_delta_potential(pot_spec) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        let elements: Vec<_> = out.assembly.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<_> = out.assembly.atoms.iter().map(|a| a.part_id).collect();
        match run_langevin_md_cpu_with_delta(
            &topo, &start_pos, None, &elements, &part_ids, &delta, &md_cfg,
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Delta MD failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        run_langevin_md_cpu(&topo, &start_pos, None, &md_cfg)
    };

    if let Some(out_traj) = flag_value(args, "--out") {
        use std::fmt::Write as _;
        let mut buf = String::new();
        for frame in &res.trajectory.frames {
            let n = out.assembly.atoms.len().min(frame.positions.len());
            let _ = writeln!(buf, "{n}");
            let _ = writeln!(
                buf,
                "Properties=species:S:1:pos:R:3 Time={:.4} Step={}",
                frame.step as f64 * dt_fs,
                frame.step
            );
            for (atom, &p) in out.assembly.atoms.iter().zip(frame.positions.iter()) {
                let _ = writeln!(
                    buf,
                    "{} {:.6} {:.6} {:.6}",
                    atom.element.symbol(),
                    p.x,
                    p.y,
                    p.z
                );
            }
        }
        if let Err(err) = std::fs::write(out_traj, buf) {
            eprintln!("Failed to write MD trajectory '{out_traj}': {err}");
            return ExitCode::from(1);
        }
    }

    let mut mate_rotations: Vec<(String, u16, f64, f64)> = Vec::new();
    for mate in &out.assembly.mates {
        if let eutactic_core::KinematicMate::Revolute {
            name,
            part_id,
            axis_origin,
            axis_dir,
            ..
        } = mate
        {
            let deg = measure_part_rotation_deg(
                &res.trajectory.frames,
                &topo.part_ids,
                *part_id,
                axis_origin.to_array(),
                axis_dir.to_array(),
            );
            let drift = measure_part_com_drift_a(&res.trajectory.frames, &topo.part_ids, *part_id);
            mate_rotations.push((name.clone(), *part_id, deg, drift));
        }
    }

    if has_flag(args, "--json") {
        let rot_json: Vec<_> = mate_rotations
            .iter()
            .map(|(name, pid, deg, drift)| {
                serde_json::json!({
                    "mate": name,
                    "part_id": pid,
                    "rotation_deg": deg,
                    "com_drift_angstrom": drift,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "steps": res.steps_taken,
            "dt_fs": md_cfg.dt_fs,
            "target_temp_k": md_cfg.temp_k,
            "mean_temp_k": res.mean_temperature_k,
            "mean_potential_ev": res.mean_potential_ev,
            "mean_kinetic_ev": res.mean_kinetic_ev,
            "energy_drift_pct": res.energy_drift_pct,
            "max_atom_jitter_angstrom": res.max_atom_jitter_angstrom,
            "mean_atom_jitter_angstrom": res.mean_atom_jitter_angstrom,
            "active_drives": md_cfg.drives.len(),
            "mate_rotations": rot_json,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Assembly:     {} ({} atoms)",
            out.assembly.name,
            out.assembly.atoms.len()
        );
        println!(
            "Ensemble:     {} ({} steps × {:.2} fs = {:.1} fs)",
            if damp_fs > 0.0 {
                format!("BAOAB Langevin {:.0} K (τ={:.0} fs)", temp_k, damp_fs)
            } else {
                "NVE Velocity-Verlet".to_string()
            },
            res.steps_taken,
            dt_fs,
            (res.steps_taken as f64) * dt_fs
        );
        println!(
            "Mean Temp:    {:.1} K · Mean PE {:.2} eV · Mean KE {:.2} eV",
            res.mean_temperature_k, res.mean_potential_ev, res.mean_kinetic_ev
        );
        println!(
            "RMS Jitter:   max {:.3} Å ({:.1} pm) · mean {:.3} Å ({:.1} pm)",
            res.max_atom_jitter_angstrom,
            res.max_atom_jitter_angstrom * 100.0,
            res.mean_atom_jitter_angstrom,
            res.mean_atom_jitter_angstrom * 100.0
        );
        if !md_cfg.drives.is_empty() {
            for (name, pid, deg, drift) in &mate_rotations {
                println!("Rotation:     Part {pid} ({name}) = {deg:+.2}° · COM drift {drift:.2} Å");
            }
        }
    }
    ExitCode::SUCCESS
}

fn run_stiffness(args: &[String]) -> ExitCode {
    let relax_steps = flag_value(args, "--relax-steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(25);
    let temp_k = flag_value(args, "--temp")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(300.0);

    let out = match build_from_cli_source(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let target_part = flag_value(args, "--part")
        .and_then(|s| s.parse::<u16>().ok())
        .or_else(|| out.assembly.mates.first().map(|m| m.part_id()))
        .or_else(|| out.assembly.parts.last().map(|p| p.id))
        .unwrap_or(0);

    let cfg = StiffnessProbeConfig {
        relax_steps,
        temp_k,
        ..StiffnessProbeConfig::default()
    };
    let rep = if let Some(pot_spec) = flag_value(args, "--delta-potential") {
        let delta = match load_cli_delta_potential(pot_spec) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        match compute_part_stiffness_6x6_with_delta(&out.assembly, target_part, &cfg, &delta) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Delta stiffness probe failed: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        match compute_part_stiffness_6x6(&out.assembly, target_part, &cfg) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Stiffness probe failed: {err}");
                return ExitCode::from(1);
            }
        }
    };

    if has_flag(args, "--json") {
        if let Ok(text) = serde_json::to_string_pretty(&rep) {
            println!("{text}");
        }
    } else {
        println!(
            "Part:         #{} '{}' ({} · {} constrained DOFs)",
            rep.part_id, rep.part_name, rep.model_label, rep.constrained_dof_count
        );
        println!(
            "K_xyz:        {:.2} / {:.2} / {:.2} N/m (asym {:.2e})",
            rep.translational_stiffness_npm[0],
            rep.translational_stiffness_npm[1],
            rep.translational_stiffness_npm[2],
            rep.asymmetry_ratio
        );
        println!(
            "K_rot:        {:.2} / {:.2} / {:.2} nN·nm/rad",
            rep.rotational_stiffness_nm_per_rad[0] * 1.0e18,
            rep.rotational_stiffness_nm_per_rad[1] * 1.0e18,
            rep.rotational_stiffness_nm_per_rad[2] * 1.0e18
        );
        println!(
            "{:.0} K Jitter: 3D {:.2} pm ({:.4} nm) · XYZ {:.1} / {:.1} / {:.1} pm",
            rep.temp_k,
            rep.rms_jitter_3d_nm * 1_000.0,
            rep.rms_jitter_3d_nm,
            rep.rms_jitter_xyz_nm[0] * 1_000.0,
            rep.rms_jitter_xyz_nm[1] * 1_000.0,
            rep.rms_jitter_xyz_nm[2] * 1_000.0
        );
    }
    ExitCode::SUCCESS
}

fn run_inspect_trajectory(args: &[String]) -> ExitCode {
    let Some(path) = flag_value(args, "--input") else {
        eprintln!("Missing --input <path>.");
        return ExitCode::from(2);
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("Failed to read {path}: {err}");
            return ExitCode::from(1);
        }
    };
    let traj = match parse_trajectory_bytes_auto(path, &bytes) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let summary = traj.summary();
    if has_flag(args, "--json") {
        if let Ok(s) = serde_json::to_string_pretty(&summary) {
            println!("{s}");
        }
    } else {
        println!("Source:       {}", summary.source);
        println!(
            "Frames:       {} ({} atoms/frame)",
            summary.frame_count, summary.atom_count
        );
        println!(
            "Final RMSD:   {:.4} Å ({:.4} nm)",
            summary.final_rmsd_angstrom,
            summary.final_rmsd_angstrom * 0.1
        );
        println!(
            "RMS Jitter:   max {:.4} Å ({:.4} nm) · mean {:.4} Å",
            summary.max_atom_jitter_angstrom,
            summary.max_atom_jitter_angstrom * 0.1,
            summary.mean_atom_jitter_angstrom
        );
    }
    ExitCode::SUCCESS
}

fn run_stewart_report(args: &[String]) -> ExitCode {
    let params = if has_flag(args, "--full-20nm") {
        StewartPlatformParams::full_scale_20nm()
    } else {
        StewartPlatformParams::default()
    };
    let out = match build_stewart_platform(params, &BuildBudget::default()) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let mech = params.mechanics_report(300.0);
    let sweep_max_jitter = if has_flag(args, "--full-20nm") {
        mech.tip_jitter_3d_nm
    } else {
        generate_stewart_pick_and_place_trajectory(params, 4)
            .map(|(_, reps)| {
                reps.iter()
                    .map(|r| r.tip_jitter_3d_nm)
                    .fold(0.0_f64, f64::max)
            })
            .unwrap_or(mech.tip_jitter_3d_nm)
    };

    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "name": out.assembly.name,
            "atoms": out.assembly.atoms.len(),
            "drc_errors": out.drc.error_count,
            "min_clearance_nm": out.drc.min_inter_part_clearance_angstrom.map(|g| g * 0.1),
            "mechanics_300k": mech,
            "sweep_max_jitter_3d_nm": sweep_max_jitter,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Assembly:     {} ({} atoms)",
            out.assembly.name,
            out.assembly.atoms.len()
        );
        println!(
            "Envelope:     Ø {:.1} nm × {:.1} nm tall",
            params.base_radius_angstrom * 0.22,
            (params.arm_height_angstrom + 20.0) * 0.1
        );
        println!(
            "DRC:          {} errors · min clearance {:.3} nm",
            out.drc.error_count,
            out.drc.min_inter_part_clearance_angstrom.unwrap_or(0.0) * 0.1
        );
        println!(
            "Tip K (XYZ):  {:.1} / {:.1} / {:.1} N/m (cond {:.2})",
            mech.tip_stiffness_xyz_npm[0],
            mech.tip_stiffness_xyz_npm[1],
            mech.tip_stiffness_xyz_npm[2],
            mech.translational_condition
        );
        println!(
            "300 K Jitter: {:.4} nm ({:.2} pm) 3D RMS · {:.3}° angular · sweep peak {:.4} nm",
            mech.tip_jitter_3d_nm,
            mech.tip_jitter_3d_nm * 1_000.0,
            mech.tip_angular_jitter_deg,
            sweep_max_jitter
        );
    }
    ExitCode::SUCCESS
}

fn run_reactive_subbox_cli(args: &[String]) -> ExitCode {
    let arm_scale = match flag_value(args, "--arm-scale").unwrap_or("interactive") {
        "full-20nm" | "20nm" => ReactiveArmScale::Full20nm,
        _ => ReactiveArmScale::Interactive12nm,
    };
    let backend = flag_value(args, "--backend").unwrap_or("export");
    let out_dir = PathBuf::from(flag_value(args, "--out").unwrap_or("./reactive_subbox"));
    let steps = flag_value(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1_000);
    let pot_dir = flag_value(args, "--potential-dir");

    // Either carve from an arbitrary --recipe / --preset / --input assembly or build a calibrated scenario.
    let (subbox, calibration) = if flag_value(args, "--recipe").is_some()
        || flag_value(args, "--preset").is_some()
        || flag_value(args, "--input").is_some()
    {
        let built = match build_from_cli_source(args) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        let radius = match parse_f64_flag(args, "--radius", 9.0) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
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
        let scen_slug = flag_value(args, "--scenario").unwrap_or("h-abstraction");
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
            if has_flag(args, "--json") {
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
            if has_flag(args, "--no-reactive-nn") {
                eprintln!(
                    "--no-reactive-nn conflicts with --backend neural; choose --backend lammps, mlip, or export."
                );
                return ExitCode::from(2);
            }
            let weights_path = flag_value(args, "--reactive-weights")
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
            print_reactive_run_report(&subbox, &report, has_flag(args, "--json"));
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
            print_reactive_run_report(&subbox, &report, has_flag(args, "--json"));
            ExitCode::SUCCESS
        }
        "mlip" => {
            let url = flag_value(args, "--mlip-url")
                .unwrap_or("http://127.0.0.1:8765/evaluate")
                .to_string();
            let client = match MlipHttpClient::new(MlipClientConfig {
                endpoint_url: url,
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
            print_reactive_run_report(&subbox, &report, has_flag(args, "--json"));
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
    }
}

fn run_mechanosynth_cli(args: &[String]) -> ExitCode {
    let mut built = if flag_value(args, "--recipe").is_some()
        || flag_value(args, "--input").is_some()
        || flag_value(args, "--preset").is_some()
    {
        match build_from_cli_source(args) {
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

    let no_reactive_nn = has_flag(args, "--no-reactive-nn");
    let default_backend_slug = if no_reactive_nn {
        "lammps"
    } else if ReactiveBackendKind::default_for_build() == ReactiveBackendKind::NeuralMechanosynth {
        "neural"
    } else {
        "lammps"
    };
    let backend = match flag_value(args, "--backend").unwrap_or(default_backend_slug) {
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
    let stiffness_scale = match parse_f64_flag(args, "--stiffness-scale", 1.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mlip_url = flag_value(args, "--mlip-url")
        .unwrap_or("http://127.0.0.1:8765/evaluate")
        .to_string();
    let potential_dir = flag_value(args, "--potential-dir").map(str::to_string);
    let reactive_weights_path = flag_value(args, "--reactive-weights")
        .filter(|v| !v.eq_ignore_ascii_case("bundled"))
        .map(PathBuf::from);
    let work_dir = flag_value(args, "--work-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("eutactic_mechanosynth_cli"));
    let out_xyz = flag_value(args, "--out").map(PathBuf::from);
    let as_json = has_flag(args, "--json");
    let explicit_ge = has_flag(args, "--ge-tips");
    let no_ge = has_flag(args, "--no-ge-tips");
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

    if let Some(seq) = flag_value(args, "--sequence") {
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

    let op_slug = flag_value(args, "--op").unwrap_or("abstract-h");
    let site_opt = match parse_optional_usize_flag(args, "--site") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let site_b_opt = match parse_optional_usize_flag(args, "--site-b") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };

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
    }

    if report.outcome.verdict.is_success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn parse_optional_usize_flag(args: &[String], name: &str) -> Result<Option<usize>, String> {
    let Some(idx) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let Some(raw) = args.get(idx + 1) else {
        return Err(format!("Missing integer value after {name}."));
    };
    raw.parse::<usize>()
        .map(Some)
        .map_err(|_| format!("Invalid integer '{raw}' for {name}."))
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
        }
        step_logs.push(serde_json::json!({
            "step": step_name,
            "operation": op.display_name(),
            "verdict": rep.outcome.verdict.display_name(),
            "succeeded": ok,
            "explanation": rep.outcome.explanation,
            "peak_tip_force_nn": rep.reactive.peak_tip_force_nn,
            "commit": commit_desc,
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

fn run_machine_cli(args: &[String]) -> ExitCode {
    let mut preset_slug = String::from("planetary-reducer");
    let mut recipe_path: Option<PathBuf> = None;
    let mut project_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut revolute_part: Option<u16> = None;
    let mut overrides: Vec<(String, f64)> = Vec::new();
    let mut full_scale = false;
    let mut steps: usize = 2_000;
    let mut dt_fs_override: Option<f64> = None;
    let mut temp_override: Option<f64> = None;
    let mut physics_override: Option<eutactic_phys::MachinePhysicsMode> = None;
    let mut free_6dof = false;
    let mut calibrate_compliance = false;
    let mut modal_elastic = false;
    let mut drive_scale: f64 = 1.0;
    let mut check_envelope = false;
    let mut envelope_samples: usize = 16;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset_slug = args[i + 1].clone();
                i += 2;
            }
            "--recipe" if i + 1 < args.len() => {
                recipe_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--project" if i + 1 < args.len() => {
                project_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                input_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--revolute-part" if i + 1 < args.len() => {
                match args[i + 1].parse::<u16>() {
                    Ok(v) => revolute_part = Some(v),
                    Err(_) => {
                        eprintln!("Invalid --revolute-part '{}'", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--set" if i + 1 < args.len() => {
                if let Some((k, v)) = args[i + 1].split_once('=')
                    && let Ok(val) = v.trim().parse::<f64>()
                {
                    overrides.push((k.trim().to_string(), val));
                } else {
                    eprintln!("Invalid --set '{}'; expected key=value.", args[i + 1]);
                    return ExitCode::from(2);
                }
                i += 2;
            }
            "--full-scale" => {
                full_scale = true;
                i += 1;
            }
            "--steps" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => steps = v,
                    _ => {
                        eprintln!("Invalid --steps '{}'", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--dt-fs" if i + 1 < args.len() => {
                match args[i + 1].parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => dt_fs_override = Some(v),
                    _ => {
                        eprintln!("Invalid --dt-fs '{}'", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                match args[i + 1].parse::<f64>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => temp_override = Some(v),
                    _ => {
                        eprintln!("Invalid --temp '{}'", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--drive-scale" if i + 1 < args.len() => {
                match args[i + 1].parse::<f64>() {
                    Ok(v) if v.is_finite() => drive_scale = v,
                    _ => {
                        eprintln!("Invalid --drive-scale '{}'", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--physics" if i + 1 < args.len() => {
                match args[i + 1].to_ascii_lowercase().as_str() {
                    "atomic" | "atomic_contact" => {
                        physics_override = Some(eutactic_phys::MachinePhysicsMode::AtomicContact);
                    }
                    "idealized" | "kinematic" | "idealized_kinematic" => {
                        physics_override =
                            Some(eutactic_phys::MachinePhysicsMode::IdealizedKinematic);
                    }
                    other => {
                        eprintln!("Invalid --physics '{other}'; expected 'atomic' or 'idealized'.");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--free-6dof" => {
                free_6dof = true;
                i += 1;
            }
            "--calibrate-compliance" => {
                calibrate_compliance = true;
                i += 1;
            }
            "--modal-elastic" => {
                modal_elastic = true;
                i += 1;
            }
            "--check-envelope" => {
                check_envelope = true;
                i += 1;
            }
            "--envelope-samples" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v >= 2 => envelope_samples = v,
                    _ => {
                        eprintln!("Invalid --envelope-samples '{}' (need >= 2)", args[i + 1]);
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown option '{other}' for `eutactic machine`.");
                return ExitCode::from(2);
            }
        }
    }

    let budget = BuildBudget {
        max_atoms: if full_scale { 500_000 } else { 250_000 },
        ..BuildBudget::default()
    };

    let (built, mut spec) = if let Some(ref ipath) = input_path {
        let text = match std::fs::read_to_string(ipath) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Failed to read '{}': {e}", ipath.display());
                return ExitCode::from(1);
            }
        };
        let stem = ipath
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Imported Structure".to_string());
        let fname = ipath.file_name().map(|s| s.to_string_lossy().to_string());
        let (mut asm, _) =
            match import_structure_str(&stem, fname.as_deref(), &text, &ImportOptions::default()) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("Failed to import '{}': {e}", ipath.display());
                    return ExitCode::from(1);
                }
            };
        if let Some(pid) = revolute_part {
            if !asm.parts.iter().any(|p| p.id == pid) {
                eprintln!(
                    "Part ID {pid} not found in '{}' ({} parts available).",
                    ipath.display(),
                    asm.parts.len()
                );
                return ExitCode::from(2);
            }
            let mut sum = glam::DVec3::ZERO;
            let mut count = 0usize;
            for p in &mut asm.parts {
                p.frozen = p.id != pid;
            }
            for a in &mut asm.atoms {
                if a.part_id == pid {
                    a.flags = a.flags.without(AtomFlags::FROZEN);
                    sum += a.position();
                    count += 1;
                } else {
                    a.flags = a.flags.with(AtomFlags::FROZEN);
                }
            }
            let origin = if count > 0 {
                sum / (count as f64)
            } else {
                glam::DVec3::ZERO
            };
            let pname = asm.part_name(pid).to_string();
            asm.mates.push(KinematicMate::Revolute {
                name: format!("{pname} Bearing Axis"),
                part_id: pid,
                axis_origin: origin,
                axis_dir: glam::DVec3::Z,
                angle_deg: 0.0,
                min_deg: -180.0,
                max_deg: 180.0,
            });
        }
        let drc = run_drc(&asm, &DrcConfig::default());
        let spec = MachineSpec::from_assembly_mates(&asm);
        (
            BuildOutput {
                assembly: asm,
                drc,
                passivation: PassivationStats::default(),
            },
            spec,
        )
    } else if let Some(ref ppath) = project_path {
        let bundle = match ProjectBundle::read_path(ppath) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        match bundle.compile_assembly(&overrides, &budget) {
            Ok((b, _, s)) => (b, s),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    } else if let Some(ref rpath) = recipe_path {
        let mut recipe = match AssemblyRecipe::from_file(rpath) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        if let Err(e) = recipe.apply_param_overrides(&overrides) {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
        let built = match build_recipe(&recipe, &budget) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        let spec = match compile_recipe_machine_for_assembly(&recipe, &built.assembly) {
            Ok(Some(s)) => s,
            Ok(None) => MachineSpec::from_assembly_mates(&built.assembly),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        (built, spec)
    } else {
        let Some(kind) = PresetKind::from_cli_slug(&preset_slug) else {
            eprintln!("Unknown preset '{preset_slug}'. Run `eutactic list-presets`.");
            return ExitCode::from(2);
        };
        let params = match (kind, full_scale) {
            (PresetKind::PlanetaryReducer, true) => {
                PresetParams::PlanetaryReducer(PlanetaryReducerParams::full_scale())
            }
            (PresetKind::StewartWorkstation, true) => {
                PresetParams::StewartWorkstation(StewartWorkstationParams::full_scale())
            }
            (PresetKind::StewartArm, true) => {
                PresetParams::StewartArm(StewartPlatformParams::full_scale_20nm())
            }
            _ => PresetParams::default_for(kind),
        };
        let built = match build_preset(&params, &budget) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        let spec = default_machine_spec_for_preset(&params, &built.assembly);
        (built, spec)
    };

    if let Some(dt) = dt_fs_override {
        spec.dt_fs = dt;
    }
    if let Some(t) = temp_override {
        spec.temperature_k = t;
    }
    if let Some(mode) = physics_override {
        spec.physics_mode = mode;
    }
    if free_6dof {
        spec = spec.promote_to_free_6dof();
    }
    if calibrate_compliance {
        let delta = eutactic_phys::select_bundled_delta_for_assembly(&built.assembly);
        let cfg = eutactic_phys::FlexureProbeConfig::default();
        if let Err(e) = eutactic_phys::calibrate_machine_compliance(
            &built.assembly,
            &mut spec,
            &cfg,
            delta.as_ref(),
        ) {
            eprintln!("Compliance calibration failed: {e}");
            return ExitCode::from(1);
        }
    }
    if modal_elastic {
        let delta = eutactic_phys::select_bundled_delta_for_assembly(&built.assembly);
        let cfg = eutactic_phys::ModalElasticConfig::default();
        if let Err(e) = eutactic_phys::enable_modal_elasticity(
            &built.assembly,
            &mut spec,
            &[],
            &cfg,
            delta.as_ref(),
        ) {
            eprintln!("Modal elasticity extraction failed: {e}");
            return ExitCode::from(1);
        }
    }

    let (charge_mode, custom_polar_model) = if has_flag(args, "--no-polar-charges") {
        (eutactic_phys::PartialChargeMode::Gasteiger, None)
    } else if let Some(val) = flag_value(args, "--charges") {
        if let Some(m) = eutactic_phys::PartialChargeMode::from_cli_str(val) {
            (m, None)
        } else {
            match eutactic_phys::PolarChargeModel::from_file(std::path::Path::new(val)) {
                Ok(model) => (eutactic_phys::PartialChargeMode::Neural, Some(model)),
                Err(e) => {
                    eprintln!("Failed to load polar charge weights '{val}': {e}");
                    return ExitCode::from(1);
                }
            }
        }
    } else {
        (eutactic_phys::PartialChargeMode::default(), None)
    };

    let mut sim = match MultibodySimulation::new_with_options(
        &built.assembly,
        spec,
        eutactic_phys::AtomicContactPotentialKind::AutoDelta,
        None,
        charge_mode,
        custom_polar_model.as_ref(),
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
    };
    sim.drive_scale = drive_scale;

    let mesh_audits = sim.audit_gear_meshes(&built.assembly);
    let swept_drc = if check_envelope {
        match sim.sample_swept_envelope(
            &built.assembly,
            steps,
            envelope_samples,
            &DrcConfig::default(),
        ) {
            Ok(rep) => Some(rep),
            Err(e) => {
                eprintln!("Swept-envelope DRC failed: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    let t0 = std::time::Instant::now();
    if let Err(e) = sim.step_n(steps) {
        eprintln!("{e}");
        return ExitCode::from(1);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let tel = sim.telemetry();
    let envelope_ok = swept_drc.as_ref().is_none_or(|r| r.is_clean());
    let passed = tel.first_law_residual < 1.0e-3 && built.drc.error_count == 0 && envelope_ok;

    if as_json {
        let payload = serde_json::json!({
            "machine": sim.spec.name,
            "atoms": built.assembly.atoms.len(),
            "parts": built.assembly.parts.len(),
            "drc_errors": built.drc.error_count,
            "wall_ms": elapsed_ms,
            "passed": passed,
            "telemetry": tel,
            "swept_drc": swept_drc,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            println!("{text}");
        }
    } else {
        println!(
            "Machine:      {} ({} atoms · {} parts · {} DRC errors)",
            sim.spec.name,
            built.assembly.atoms.len(),
            built.assembly.parts.len(),
            built.drc.error_count
        );
        match tel.physics_mode {
            eutactic_phys::MachinePhysicsMode::AtomicContact => {
                let min_s = tel
                    .min_contact_dist_a
                    .map_or_else(|| "none".to_string(), |d| format!("{d:.2} Å"));
                println!(
                    "Physics Mode: {} ({} active pairs · min {} · peak {:.2} nN)",
                    tel.fidelity_tier_label(),
                    tel.active_contact_pairs,
                    min_s,
                    tel.peak_contact_force_nn
                );
            }
            eutactic_phys::MachinePhysicsMode::IdealizedKinematic => {
                println!(
                    "Physics Mode: {} (analytical GearMesh / HardStop / PMF couplings)",
                    tel.fidelity_tier_label()
                );
            }
        }
        for ma in &mesh_audits {
            match ma.status {
                eutactic_phys::GearMeshContactStatus::Calibrated => println!(
                    "Mesh Contact: {} -> CALIBRATED (backlash ±{:.2}° · vdW contact {:.2} Å)",
                    ma.name,
                    0.5 * ma.configured_backlash_rad.to_degrees(),
                    ma.contact_dist_a
                ),
                eutactic_phys::GearMeshContactStatus::PhantomGap {
                    premature_deg,
                    gap_a,
                } => println!(
                    "Mesh Contact: {} -> WARNING: phantom torque {:.1}° before contact (gap {:.2} Å; auto-fit ±{:.2}°)",
                    ma.name,
                    premature_deg,
                    gap_a,
                    0.5 * ma.calibrated_backlash_rad.to_degrees()
                ),
                eutactic_phys::GearMeshContactStatus::OverlapAtZero { min_dist_a } => println!(
                    "Mesh Contact: {} -> OVERLAP at rest ({:.2} Å)",
                    ma.name, min_dist_a
                ),
                eutactic_phys::GearMeshContactStatus::NoPhysicalContact { min_dist_a } => println!(
                    "Mesh Contact: {} -> WARNING: no physical tooth contact (min {:.2} Å)",
                    ma.name, min_dist_a
                ),
            }
        }
        println!(
            "Simulated:    {:.2} ps ({} steps @ {:.1} fs) in {:.2} ms",
            tel.time_ps, tel.step_count, sim.spec.dt_fs, elapsed_ms
        );
        println!(
            "Energetics:   K = {:.3} eV · U = {:.3} eV · W_drive = {:.3} eV · Q_bath = {:.3} eV",
            tel.kinetic_ev, tel.potential_ev, tel.drive_work_ev, tel.bath_heat_ev
        );
        println!(
            "First Law:    residual = {:.3e} ({}) · 300 K jitter = {:.2} pm",
            tel.first_law_residual,
            if tel.first_law_residual < 1.0e-3 {
                "CONSERVED"
            } else {
                "EXCEEDED 1e-3"
            },
            tel.rms_thermal_jitter_pm
        );
        if let Some(stew_pm) = tel.stewart_tip_jitter_pm {
            println!("Stewart Tip:  3D thermal jitter = {stew_pm:.2} pm");
        }
        if tel.has_modal_elasticity {
            println!(
                "Modal Elastic: peak deflection = {:.1} pm ({:.3} Å) · strain = {:.2} meV",
                tel.peak_modal_deflection_pm,
                tel.peak_modal_deflection_pm * 0.01,
                tel.modal_strain_ev * 1000.0
            );
        }
        if tel.calibrated_flexure_count > 0 || tel.unverified_flexure_count > 0 {
            println!(
                "Compliance:   {} calibrated (Δ-NN/UFF) · {} hand-typed (unverified)",
                tel.calibrated_flexure_count, tel.unverified_flexure_count
            );
        }
        if tel.fluid_molecule_count > 0 {
            println!(
                "Fluid Gas:    {} molecules · P = {:.1} MPa · throughput = {:.1} mol/ns ({} ejected)",
                tel.fluid_molecule_count,
                tel.fluid_pressure_mpa,
                tel.fluid_throughput_mol_per_ns,
                tel.fluid_ejected_count
            );
            if sim.spec.fluid_zones.len() > 1 {
                let positions = sim.fluid_molecule_positions();
                let mut parts = Vec::new();
                for z in &sim.spec.fluid_zones {
                    let Some(port) = z.port_plane else { continue };
                    let n = glam::DVec3::from_array(port.normal).normalize_or(glam::DVec3::Z);
                    let orig = glam::DVec3::from_array(port.origin_a);
                    let total = positions.iter().filter(|(s, _)| *s == z.species).count();
                    let passed = positions
                        .iter()
                        .filter(|(s, p)| {
                            *s == z.species && (glam::DVec3::from_array(*p) - orig).dot(n) > 0.0
                        })
                        .count();
                    parts.push(format!(
                        "{}: {passed}/{total} permeated",
                        z.species.formula()
                    ));
                }
                if !parts.is_empty() {
                    println!("Selectivity:  {}", parts.join(" · "));
                }
            }
        }
        for j in &tel.joints {
            if j.is_free_6dof {
                println!(
                    "  [J{}] {:<26} {:>7.2} deg · {:>6.2} GHz · runout {:>5.1} pm · axial {:>+6.1} pm · tilt {:>4.2}°",
                    j.joint_index,
                    j.name,
                    j.position_si.to_degrees(),
                    j.speed_ghz,
                    j.radial_runout_pm.unwrap_or(0.0),
                    j.axial_play_pm.unwrap_or(0.0),
                    j.shaft_tilt_deg.unwrap_or(0.0),
                );
            } else if j.is_rotational {
                println!(
                    "  [J{}] {:<26} {:>7.2} deg · {:>6.2} GHz · jitter {:.2} pm",
                    j.joint_index,
                    j.name,
                    j.position_si.to_degrees(),
                    j.speed_ghz,
                    j.equilibrium_jitter_pm
                );
            } else {
                println!(
                    "  [J{}] {:<26} {:>7.3} nm · {:>6.2} m/s · jitter {:.2} pm",
                    j.joint_index,
                    j.name,
                    j.position_si * 1.0e9,
                    j.velocity_si,
                    j.equilibrium_jitter_pm
                );
            }
        }
        if let Some(ref env) = swept_drc {
            println!(
                "Swept DRC:    {} ({} poses · {} errors · {} warnings · min clearance {})",
                if env.is_clean() {
                    "CLEAN"
                } else {
                    "CLASH DETECTED"
                },
                env.sample_count,
                env.error_count,
                env.warning_count,
                env.worst_clearance_angstrom.map_or_else(
                    || "n/a".to_string(),
                    |g| format!("{:.3} nm ({:.2} Å)", g * 0.1, g)
                )
            );
            for pair in env.part_pair_clearances.iter().take(6) {
                println!(
                    "  [Pair] {} <-> {}: min {:.3} nm ({:.2} Å) at {} ({} clash / {} tight frames)",
                    pair.part_a_name,
                    pair.part_b_name,
                    pair.min_clearance_angstrom * 0.1,
                    pair.min_clearance_angstrom,
                    pair.worst_pose_label,
                    pair.clash_frames,
                    pair.tight_frames
                );
            }
        }
    }

    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn build_cam_target_from_args(args: &[String]) -> Result<BuildOutput, String> {
    if flag_value(args, "--project").is_some()
        || flag_value(args, "--input").is_some()
        || flag_value(args, "--recipe").is_some()
        || flag_value(args, "--preset").is_some()
    {
        return build_from_cli_source(args);
    }
    let slug = flag_value(args, "--target").unwrap_or("diamond-rod");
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

fn run_cam_cli(args: &[String]) -> ExitCode {
    let built = match build_cam_target_from_args(args) {
        Ok(b) => b,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(1);
        }
    };
    let compliance = match flag_value(args, "--compliance").unwrap_or("12nm") {
        "12nm" | "stiff" => ComplianceClass::StiffHexapod12nm,
        "20nm" | "full" => ComplianceClass::FullScale20nm,
        "degraded" | "soft" => ComplianceClass::DegradedArm,
        other => {
            eprintln!("Unknown compliance class '{other}'. Use 12nm, 20nm, or degraded.");
            return ExitCode::from(2);
        }
    };
    let cam_cfg = CamConfig {
        compliance,
        check_dfm_reach: has_flag(args, "--check-dfm"),
        ..CamConfig::default()
    };

    let t0 = std::time::Instant::now();
    let plan = match compile_atomic_cam(&built.assembly, &cam_cfg) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Atomic CAM compilation failed: {err}");
            return ExitCode::from(1);
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let seed_drc = run_drc(&plan.seed_assembly, &DrcConfig::default());

    if let Some(out_path) = flag_value(args, "--out") {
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

    if has_flag(args, "--json") {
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
        println!(
            "Validation:   seed DRC = {} errors · target DRC = {} errors · DFM blocked = {} · compiled in {:.1} ms",
            seed_drc.error_count, built.drc.error_count, plan.dfm_blocked_steps, elapsed_ms
        );
        if let Some(out_path) = flag_value(args, "--out") {
            println!("Saved Plan:   {out_path}");
        }
    }

    if seed_drc.error_count == 0 && built.drc.error_count == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_factory_cli(args: &[String]) -> ExitCode {
    let plan: AtomicCamPlan = if let Some(plan_path) = flag_value(args, "--plan") {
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
        let built = match build_cam_target_from_args(args) {
            Ok(b) => b,
            Err(msg) => {
                eprintln!("{msg}");
                return ExitCode::from(1);
            }
        };
        let cam_cfg = CamConfig {
            check_dfm_reach: false,
            ..CamConfig::default()
        };
        match compile_atomic_cam(&built.assembly, &cam_cfg) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Atomic CAM compilation failed: {e}");
                return ExitCode::from(1);
            }
        }
    };

    let no_reactive_nn = has_flag(args, "--no-reactive-nn");
    let default_backend_slug = if no_reactive_nn {
        "lammps"
    } else if ReactiveBackendKind::default_for_build() == ReactiveBackendKind::NeuralMechanosynth {
        "neural"
    } else {
        "lammps"
    };
    let backend = match flag_value(args, "--backend").unwrap_or(default_backend_slug) {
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
    let stiffness_scale = match parse_f64_flag(args, "--stiffness-scale", 1.0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let temperature_k = match parse_f64_flag(args, "--temp", 300.0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };

    let mut cache = if let Some(cache_in) = flag_value(args, "--cache-in") {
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
    } else if let Some(project_path) = flag_value(args, "--project") {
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

    let explicit_ge = has_flag(args, "--ge-tips");
    let no_ge = has_flag(args, "--no-ge-tips");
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
    let reactive_weights_path = flag_value(args, "--reactive-weights")
        .filter(|v| !v.eq_ignore_ascii_case("bundled"))
        .map(PathBuf::from);

    let exec_cfg = FactoryExecutionConfig {
        backend,
        mlip_url: flag_value(args, "--mlip-url")
            .unwrap_or("http://127.0.0.1:8765/evaluate")
            .to_string(),
        potential_dir: flag_value(args, "--potential-dir").map(PathBuf::from),
        reactive_weights_path,
        work_dir: flag_value(args, "--work-dir")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("eutactic_m12_cli_factory")),
        temperature_k,
        stiffness_scale,
        use_heteroatomic_ge_tips,
        enable_kmc_defects: has_flag(args, "--kmc-defects"),
        ..FactoryExecutionConfig::default()
    };

    let report = match execute_cam_plan_with_cache(&plan, &mut cache, &exec_cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Additive factory execution failed: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(out_xyz) = flag_value(args, "--out")
        && let Some(ref grown) = report.grown_assembly
    {
        let drc = run_drc(grown, &DrcConfig::default());
        let xyz = export_extxyz(grown, Some(&drc));
        if let Err(e) = std::fs::write(out_xyz, xyz) {
            eprintln!("Failed to write grown structure '{out_xyz}': {e}");
            return ExitCode::from(1);
        }
    }
    if let Some(rep_path) = flag_value(args, "--report") {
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
    if let Some(cache_out) = flag_value(args, "--cache-out") {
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
    if has_flag(args, "--json") {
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
    }

    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_report_cli(args: &[String]) -> ExitCode {
    let Some(out_dir_str) = flag_value(args, "--out") else {
        eprintln!("Missing --out <dir> for engineering review package.");
        return ExitCode::from(2);
    };
    let swept_samples = match parse_usize_flag(args, "--swept-samples", 13) {
        Ok(v) => v.max(3),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let include_dfm = !has_flag(args, "--skip-dfm");

    let max_atoms = match parse_usize_flag(args, "--max-atoms", BuildBudget::default().max_atoms) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let budget = BuildBudget {
        max_atoms,
        ..BuildBudget::default()
    };

    let (built, recipe_opt, machine_spec) =
        if let Some(project_path) = flag_value(args, "--project") {
            let bundle = match ProjectBundle::read_path(&PathBuf::from(project_path)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let overrides = match parse_set_overrides(args) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            match bundle.compile_assembly(&overrides, &budget) {
                Ok((b, r, s)) => (b, r, Some(s)),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            }
        } else if let Some(recipe_path) = flag_value(args, "--recipe") {
            let mut recipe = match AssemblyRecipe::from_file(&PathBuf::from(recipe_path)) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let overrides = match parse_set_overrides(args) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            if let Err(e) = recipe.apply_param_overrides(&overrides) {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
            let built = match build_recipe(&recipe, &budget) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let spec = compile_recipe_machine_for_assembly(&recipe, &built.assembly)
                .ok()
                .flatten()
                .unwrap_or_else(|| MachineSpec::from_assembly_mates(&built.assembly));
            (built, Some(recipe), Some(spec))
        } else if flag_value(args, "--input").is_some() {
            let built = match build_from_cli_source(args) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let spec = MachineSpec::from_assembly_mates(&built.assembly);
            (built, None, Some(spec))
        } else {
            let params = match parse_preset(args) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let built = match build_preset(&params, &budget) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let spec = default_machine_spec_for_preset(&params, &built.assembly);
            let recipe = eutactic_cad::preset_to_editable_recipe(&params);
            (built, Some(recipe), Some(spec))
        };

    let cfg = EngineeringReportConfig {
        include_swept_drc: true,
        swept_samples,
        include_dfm,
        include_machine_check: true,
        ..EngineeringReportConfig::default()
    };

    let out_dir = PathBuf::from(out_dir_str);
    let summary = match write_engineering_package(
        &built.assembly,
        recipe_opt.as_ref(),
        machine_spec.as_ref(),
        &cfg,
        &[],
        &out_dir,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed to write engineering review package: {e}");
            return ExitCode::from(1);
        }
    };

    if has_flag(args, "--json") {
        if let Ok(text) = serde_json::to_string_pretty(&summary.report) {
            println!("{text}");
        }
    } else {
        let rep = &summary.report;
        println!(
            "Engineering Review Package: {} ({} files -> {})",
            rep.assembly_name,
            summary.files_written,
            out_dir.display()
        );
        println!(
            "  Structure:   {} atoms · {} parts · {} mates · {:.2} kDa",
            rep.atom_count, rep.part_count, rep.mate_count, rep.molecular_mass_kda
        );
        println!(
            "  Static DRC:  {} errors, {} warnings (min clearance: {})",
            rep.static_drc.error_count,
            rep.static_drc.warning_count,
            rep.static_drc
                .min_inter_part_clearance_angstrom
                .map_or_else(|| "n/a".to_string(), |c| format!("{:.3} nm", c * 0.1))
        );
        if let Some(ref sw) = rep.swept_drc {
            println!(
                "  Swept DRC:   {} errors, {} warnings ({} poses · worst clearance: {})",
                sw.error_count,
                sw.warning_count,
                sw.sample_count,
                sw.worst_clearance_angstrom
                    .map_or_else(|| "n/a".to_string(), |c| format!("{:.3} nm", c * 0.1))
            );
        }
        println!(
            "  Gate Status: {}",
            if rep.passed_all_gates { "PASS" } else { "FAIL" }
        );
    }

    if summary.report.passed_all_gates {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_audit_presets_cli(args: &[String]) -> ExitCode {
    let include_million = has_flag(args, "--include-million");
    let entries = audit_all_builtin_presets(include_million);
    let all_passed = entries.iter().all(|e| e.passed);

    if has_flag(args, "--json") {
        if let Ok(text) = serde_json::to_string_pretty(&entries) {
            println!("{text}");
        }
    } else {
        println!(
            "{:<22} {:>8} {:>5} {:>6} {:>6} {:>9} {:>5} {:>5} {:>6}",
            "PRESET", "ATOMS", "PARTS", "STATIC", "SWEPT", "MIN_CLR", "FORK", "MODES", "STATUS"
        );
        for e in &entries {
            let clr = e
                .worst_clearance_angstrom
                .map_or_else(|| "—".to_string(), |c| format!("{:.3}nm", c * 0.1));
            println!(
                "{:<22} {:>8} {:>5} {:>6} {:>6} {:>9} {:>5} {:>5} {:>6}",
                e.slug,
                e.atom_count,
                e.part_count,
                e.static_drc_errors,
                e.swept_drc_errors,
                clr,
                if e.forks_cleanly { "ok" } else { "FAIL" },
                e.compatible_modes,
                if e.passed { "PASS" } else { "FAIL" }
            );
        }
        let passed_n = entries.iter().filter(|e| e.passed).count();
        println!(
            "\nAudit summary: {passed_n}/{} presets passed.",
            entries.len()
        );
    }

    if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_project_cli(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: eutactic project (info | pack | unpack) --in <path> [--out <path>] [--json]"
        );
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    let Some(in_path) = flag_value(rest, "--in") else {
        eprintln!("Missing --in <path> for `eutactic project {sub}`.");
        return ExitCode::from(2);
    };
    let bundle = match ProjectBundle::read_path(&PathBuf::from(in_path)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read project '{in_path}': {e}");
            return ExitCode::from(1);
        }
    };

    match sub {
        "info" => {
            if has_flag(rest, "--json") {
                let summary = serde_json::json!({
                    "schema_version": bundle.schema_version,
                    "name": bundle.name,
                    "has_recipe": bundle.recipe_toml.is_some(),
                    "has_preset": bundle.preset_params.is_some(),
                    "has_assembly_override": bundle.edits.assembly_override.is_some(),
                    "caliper_atoms": bundle.edits.caliper_atoms.len(),
                    "cached_motifs": bundle.motif_cache.len(),
                    "camera_bookmarks": bundle.view.bookmarks.len(),
                    "workbench_mode": bundle.view.workbench_mode,
                });
                if let Ok(text) = serde_json::to_string_pretty(&summary) {
                    println!("{text}");
                }
            } else {
                println!(
                    "Project:    {} (schema v{})",
                    bundle.name, bundle.schema_version
                );
                println!(
                    "Sources:    recipe={} · preset={} · direct_override={}",
                    bundle.recipe_toml.is_some(),
                    bundle.preset_params.is_some(),
                    bundle.edits.assembly_override.is_some()
                );
                println!(
                    "Session:    mode={} · {} caliper atom(s) · {} camera bookmark(s) · {} verified motif(s)",
                    bundle.view.workbench_mode,
                    bundle.edits.caliper_atoms.len(),
                    bundle.view.bookmarks.len(),
                    bundle.motif_cache.len()
                );
            }
            ExitCode::SUCCESS
        }
        "pack" => {
            let Some(out_path) = flag_value(rest, "--out") else {
                eprintln!("Missing --out <file.eutactic> for `eutactic project pack`.");
                return ExitCode::from(2);
            };
            match bundle
                .to_json_string()
                .map_err(|e| e.to_string())
                .and_then(|json| std::fs::write(out_path, json).map_err(|e| e.to_string()))
            {
                Ok(()) => {
                    println!("Packed project '{}' -> {out_path}", bundle.name);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Failed to pack project: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "unpack" => {
            let Some(out_dir) = flag_value(rest, "--out") else {
                eprintln!("Missing --out <dir.eutactic> for `eutactic project unpack`.");
                return ExitCode::from(2);
            };
            match bundle.write_dir(&PathBuf::from(out_dir)) {
                Ok(()) => {
                    println!("Unpacked project '{}' -> {out_dir}/", bundle.name);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Failed to unpack project: {e}");
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("Unknown project subcommand '{other}'. Use info, pack, or unpack.");
            ExitCode::from(2)
        }
    }
}

//! Silent headless CLI for `eutactic` (build, Atomic DRC, simulation, export, and Factory).

mod args;
mod build;
mod export;
mod factory;
mod sim;
mod sweep;

use std::process::ExitCode;

use eutactic_cad::PresetKind;

use build::{
    run_audit_presets_cli, run_build_or_drc, run_dfm_cli, run_import_info, run_init_recipe,
    run_project_cli, run_report_cli, run_select_cli, run_validate_recipe,
};
use export::{
    run_compare_relaxed, run_export_gromacs, run_export_lammps, run_export_mmp, run_export_pdb,
    run_export_psf, run_export_samson, run_export_xyz,
};
use factory::{run_cam_cli, run_factory_cli, run_mechanosynth_cli, run_reactive_subbox_cli};
use sim::{
    run_calibrate_steric, run_inspect_trajectory, run_machine_cli, run_md, run_pmf, run_relax,
    run_stewart_report, run_stiffness,
};
use sweep::run_sweep_cli;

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
        "select" => run_select_cli(&args[1..]),
        "import-info" => run_import_info(&args[1..]),
        "init-recipe" => run_init_recipe(&args[1..]),
        "validate-recipe" => run_validate_recipe(&args[1..]),
        "dfm" => run_dfm_cli(&args[1..]),
        "relax" => run_relax(&args[1..]),
        "md" => run_md(&args[1..]),
        "stiffness" => run_stiffness(&args[1..]),
        "pmf" => run_pmf(&args[1..]),
        "sweep" => run_sweep_cli(&args[1..]),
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
        "  select             (--preset <slug> | --recipe <file> | --project <path> | --input <file>) --query \"<expr>\" [--set key=val ...] [--indices] [--json]"
    );
    println!(
        "  dfm                (--preset <slug> | --recipe <file> | --input <file>) [--set key=val ...] [--tooltip dcb6ge|h-abstraction|h-donation] [--mode final|layer-z] [--compliance 12nm|20nm|degraded] [--yield-risk neural|off] [--no-yield-risk] [--yield-weights <path.eyield>] [--json]"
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
        "  sweep              (--recipe <file> | --preset <slug>) [--param key=min:max ...] [--set key=val ...] [--objective balanced|clearance|pmf|strain|jitter|energy] [--target-clearance <Å>] [--mode bayes|grid] [--no-surrogate] [--kernel matern52|rbf] [--init-samples <n>] [--bo-steps <n>] [--pmf] [--jitter] [--delta-potential <weights.edelta|json|bundled|bundled-dft>] [--out-recipe <file.eutactic.toml>] [--json]"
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
        "  cam                [--target diamond-rod|stepped-anvil | --preset <slug> | --recipe <file> | --input <file>] [--set key=val ...] [--compliance 12nm|20nm|degraded] [--check-dfm] [--yield-risk neural|off] [--no-yield-rank] [--yield-weights <path.eyield>] [--out <plan.eutactic-build.json>] [--json]"
    );
    println!(
        "  factory            [--plan <plan.eutactic-build.json> | --target diamond-rod|stepped-anvil | --preset <slug> | --recipe <file>] [--backend neural|lammps|mlip] [--no-reactive-nn] [--reactive-weights <path.ereact>] [--no-yield-rank] [--yield-weights <path.eyield>] [--ge-tips | --no-ge-tips] [--stiffness-scale <f>] [--temp <K>] [--potential-dir <dir>] [--mlip-url <url>] [--work-dir <dir>] [--cache-in <cache.json>] [--cache-out <cache.json>] [--out <grown.xyz>] [--report <reliability.json>] [--kmc-defects] [--json]"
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

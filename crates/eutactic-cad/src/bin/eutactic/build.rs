//! Build, recipe validation, Atomic DRC/DFM, engineering report, preset audit, and project bundle subcommands.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use eutactic_cad::{
    AssemblyRecipe, EngineeringReportConfig, PresetKind, PresetParams, ProjectBundle,
    RecipeTemplate, audit_all_builtin_presets, build_preset, build_recipe,
    compile_recipe_machine_for_assembly, default_machine_spec_for_preset,
    write_engineering_package,
};
use eutactic_core::{
    BuildBudget, ChemicalYieldMode, ChemicalYieldPredictor, ComplianceClass, DfmBuildMode,
    DfmConfig, DrcConfig, ImportOptions, NamedSelectionSet, SelectionContext, SelectionExpr,
    StructureFormat, TooltipKind, evaluate_selection, import_cif_motif, import_structure_str,
    run_atomic_dfm_with_predictor, run_drc, summarize_selection,
};
use eutactic_phys::{
    ForceFieldTopology, MachineSpec, PartialChargeMode, compute_partial_charges, evaluate_forces,
};

use crate::args::{CliArgs, CliAssemblySource};

pub(crate) fn run_import_info(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let input_path = match cli.value("--input") {
        Ok(Some(p)) => p,
        Ok(None) => {
            eprintln!("Missing --input <file.xyz|pdb|mmp|data|cif|gro|sdf|mol2>.");
            return ExitCode::from(2);
        }
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }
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
    let cif_info = if summary.format == StructureFormat::Cif {
        import_cif_motif(&stem, &text).ok()
    } else {
        None
    };

    if as_json {
        let mut payload = serde_json::json!({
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
        if let Some(ref ci) = cif_info
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                "unit_cell".to_string(),
                serde_json::json!({
                    "a": ci.motif.cell.a,
                    "b": ci.motif.cell.b,
                    "c": ci.motif.cell.c,
                    "alpha_deg": ci.motif.cell.alpha_deg,
                    "beta_deg": ci.motif.cell.beta_deg,
                    "gamma_deg": ci.motif.cell.gamma_deg,
                    "volume_a3": ci.motif.cell.volume(),
                    "space_group": ci.space_group,
                    "asymmetric_sites": ci.asymmetric_sites,
                    "symops": ci.symop_count,
                    "expanded_sites": ci.motif.sites.len(),
                    "formula": ci.motif.formula(),
                    "density_atoms_per_nm3": ci.motif.atom_density_per_nm3(),
                }),
            );
        }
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
        if let Some(ref ci) = cif_info {
            let c = ci.motif.cell;
            println!(
                "Unit Cell: a={:.3} b={:.3} c={:.3} Å · α={:.1}° β={:.1}° γ={:.1}° ({:.1} Å³)",
                c.a,
                c.b,
                c.c,
                c.alpha_deg,
                c.beta_deg,
                c.gamma_deg,
                c.volume()
            );
            println!(
                "Motif:     {} · {} asym -> {} cell sites ({} symops{}) · {:.1} atoms/nm³",
                ci.motif.formula(),
                ci.asymmetric_sites,
                ci.motif.sites.len(),
                ci.symop_count,
                ci.space_group
                    .as_deref()
                    .map(|sg| format!(", {sg}"))
                    .unwrap_or_default(),
                ci.motif.atom_density_per_nm3()
            );
        }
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

pub(crate) fn run_init_recipe(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let tmpl_slug = match cli.value("--template") {
        Ok(v) => v.unwrap_or("bearing"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let Some(tmpl) = RecipeTemplate::from_cli_slug(tmpl_slug) else {
        eprintln!("Unknown template '{tmpl_slug}'. Use bearing, flexure, or workpiece.");
        return ExitCode::from(2);
    };
    let fmt = match cli.value("--format") {
        Ok(v) => v.unwrap_or("toml"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let default_name = if fmt.eq_ignore_ascii_case("json") {
        format!("./{}.eutactic.json", tmpl.cli_slug())
    } else {
        format!("./{}.eutactic.toml", tmpl.cli_slug())
    };
    let out_opt = match cli.value("--out") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }
    let out_path = PathBuf::from(out_opt.unwrap_or(&default_name));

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

pub(crate) fn run_validate_recipe(args: &[String]) -> ExitCode {
    let mut probe = CliArgs::new(args);
    match probe.value("--recipe") {
        Ok(Some(_)) => {}
        Ok(None) => {
            eprintln!("Missing --recipe <path>.");
            return ExitCode::from(2);
        }
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    }
    run_build_or_drc(args)
}

pub(crate) fn run_build_or_drc(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }
    let out = match source.build() {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(1);
        }
    };

    if as_json {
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

pub(crate) fn run_dfm_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let tooltip_slug = match cli.value("--tooltip") {
        Ok(v) => v.unwrap_or("dcb6ge"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let Some(tooltip) = TooltipKind::from_cli_slug(tooltip_slug) else {
        eprintln!("Unknown tooltip '{tooltip_slug}'. Use dcb6ge, h-abstraction, or h-donation.");
        return ExitCode::from(2);
    };
    let mode_slug = match cli.value("--mode") {
        Ok(v) => v.unwrap_or("final"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let Some(mode) = DfmBuildMode::from_cli_slug(mode_slug) else {
        eprintln!("Unknown mode '{mode_slug}'. Use final or layer-z.");
        return ExitCode::from(2);
    };
    let compliance_slug = match cli.value("--compliance") {
        Ok(v) => v.unwrap_or("12nm"),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let compliance = match compliance_slug {
        "12nm" | "stiff" => ComplianceClass::StiffHexapod12nm,
        "20nm" | "full" => ComplianceClass::FullScale20nm,
        "degraded" | "soft" => ComplianceClass::DegradedArm,
        other => {
            eprintln!("Unknown compliance '{other}'. Use 12nm, 20nm, or degraded.");
            return ExitCode::from(2);
        }
    };
    let no_yield_risk = cli.bool_flag("--no-yield-risk");
    let yield_weights_opt = match cli.value("--yield-weights") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let yield_risk_slug = match cli.value("--yield-risk") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let yield_mode = if no_yield_risk {
        ChemicalYieldMode::Off
    } else if let Some(slug) = yield_risk_slug {
        let Some(m) = ChemicalYieldMode::from_cli_slug(slug) else {
            eprintln!("Unknown --yield-risk '{slug}'. Use neural or off.");
            return ExitCode::from(2);
        };
        m
    } else if yield_weights_opt.is_some() {
        ChemicalYieldMode::Neural
    } else {
        ChemicalYieldMode::default_for_build()
    };
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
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

    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let cfg = DfmConfig {
        tooltip,
        mode,
        compliance,
        yield_mode,
        ..DfmConfig::default()
    };
    let report = run_atomic_dfm_with_predictor(&out.assembly, &cfg, custom_predictor.as_ref());

    if as_json {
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
            "chemical_risk": report.chemical_risk,
            "chemical_findings": report.chemical_findings,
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
        if let Some(ref chem) = report.chemical_risk {
            println!(
                "Yield Risk (Advisory · {} · {}): mean P(ok)={:.1}% · min={:.1}% · max P(side)={:.1}% · mean ΔE‡={:.2} eV · max F={:.1} nN ({} low · {} mod · {} elev · {} high/blk)",
                chem.compliance.display_name(),
                chem.model_version,
                chem.mean_p_success * 100.0,
                chem.min_p_success * 100.0,
                chem.max_p_side_reaction * 100.0,
                chem.mean_barrier_ev,
                chem.max_peak_force_nn,
                chem.low_risk_count,
                chem.moderate_risk_count,
                chem.elevated_risk_count,
                chem.high_risk_count,
            );
            if let Some(ref warn) = chem.ood_warning {
                println!(
                    "Trust Warning: {warn} ({} OOD sites · max OOD={:.2}×)",
                    chem.ood_site_count, chem.max_ood_score
                );
            }
        }
        for f in report.findings.iter().take(8) {
            println!("  [{}] {}", f.status.display_name(), f.summary);
        }
        if report.findings.is_empty() && !report.chemical_findings.is_empty() {
            for f in report.chemical_findings.iter().take(6) {
                let tag = f
                    .chemical_prediction
                    .as_ref()
                    .map_or("Advisory", |p| p.risk_level.display_name());
                println!("  [{tag}] {}", f.summary);
            }
        }
    }

    if report.is_manufacturable() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

pub(crate) fn run_report_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let out_dir_str = match cli.value("--out") {
        Ok(Some(v)) => v,
        Ok(None) => {
            eprintln!("Missing --out <dir> for engineering review package.");
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let swept_samples = match cli.usize_or("--swept-samples", 13) {
        Ok(v) => v.max(3),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let include_dfm = !cli.bool_flag("--skip-dfm");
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

    let budget = BuildBudget {
        max_atoms: source.max_atoms,
        ..BuildBudget::default()
    };

    let (built, recipe_opt, machine_spec) = if let Some(ref project_path) = source.project_path {
        let bundle = match ProjectBundle::read_path(&PathBuf::from(project_path)) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        match bundle.compile_assembly(&source.overrides, &budget) {
            Ok((b, r, s)) => (b, r, Some(s)),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    } else if let Some(ref recipe_path) = source.recipe_path {
        let mut recipe = match AssemblyRecipe::from_file(&PathBuf::from(recipe_path)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        if let Err(e) = recipe.apply_param_overrides(&source.overrides) {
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
    } else if source.input_path.is_some() {
        let built = match source.build() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        };
        let spec = MachineSpec::from_assembly_mates(&built.assembly);
        (built, None, Some(spec))
    } else {
        let slug = source.preset_slug.as_deref().unwrap_or("sleeve-bearing");
        let Some(kind) = PresetKind::from_cli_slug(slug) else {
            eprintln!("Unknown preset '{slug}'. Run `eutactic list-presets`.");
            return ExitCode::from(2);
        };
        let params = PresetParams::default_for(kind);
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

    if as_json {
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

pub(crate) fn run_audit_presets_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let include_million = cli.bool_flag("--include-million");
    let as_json = cli.bool_flag("--json");
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }
    let entries = audit_all_builtin_presets(include_million);
    let all_passed = entries.iter().all(|e| e.passed);

    if as_json {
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

pub(crate) fn run_project_cli(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: eutactic project (info | pack | unpack) --in <path> [--out <path>] [--json]"
        );
        return ExitCode::from(2);
    };
    let mut cli = CliArgs::new(&args[1..]);
    let in_path = match cli.value("--in") {
        Ok(Some(p)) => p,
        Ok(None) => {
            eprintln!("Missing --in <path> for `eutactic project {sub}`.");
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    let out_opt = match cli.value("--out") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = cli.finish() {
        eprintln!("{e}");
        return ExitCode::from(2);
    }
    let bundle = match ProjectBundle::read_path(&PathBuf::from(in_path)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read project '{in_path}': {e}");
            return ExitCode::from(1);
        }
    };

    match sub {
        "info" => {
            if as_json {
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
            let Some(out_path) = out_opt else {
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
            let Some(out_dir) = out_opt else {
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

pub(crate) fn run_select_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let source = match CliAssemblySource::parse(&mut cli) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let query = match cli.value("--query") {
        Ok(Some(q)) => q.to_string(),
        Ok(None) => {
            eprintln!(
                "Missing --query \"<expr>\" (for example: --query \"element:F and within 4A of part:rotor\")."
            );
            return ExitCode::from(2);
        }
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let show_indices = cli.bool_flag("--indices");
    let as_json = cli.bool_flag("--json");
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }

    let expr = match SelectionExpr::parse(&query) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Selection query error: {err}");
            return ExitCode::from(2);
        }
    };

    let named_sets: Vec<NamedSelectionSet> = source
        .project_path
        .as_ref()
        .and_then(|p| ProjectBundle::read_path(&PathBuf::from(p)).ok())
        .map(|b| b.edits.named_selections)
        .unwrap_or_default();

    let built = match source.build() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };

    let posed = built.assembly.posed_positions();
    let (strain_ev, force_mag) = if expr.needs_strain_or_force() {
        let topo = ForceFieldTopology::from_assembly(&built.assembly, &[]);
        let eval = evaluate_forces(&topo, &posed);
        (eval.per_atom_strain_ev, eval.per_atom_force_mag)
    } else {
        (Vec::new(), Vec::new())
    };
    let charges_e: Vec<f32> = if expr.needs_partial_charges() {
        compute_partial_charges(&built.assembly, PartialChargeMode::default(), None)
            .into_iter()
            .map(|q| q as f32)
            .collect()
    } else {
        Vec::new()
    };

    let mut ctx = SelectionContext::new(&built.assembly, Some(&built.drc));
    ctx.posed_positions = Some(&posed);
    ctx.per_atom_strain_ev = &strain_ev;
    ctx.per_atom_force_ev_a = &force_mag;
    ctx.per_atom_charge_e = &charges_e;
    ctx.named_sets = &named_sets;

    let matched = match evaluate_selection(&expr, &ctx) {
        Ok(ids) => ids,
        Err(err) => {
            eprintln!("Selection evaluation error: {err}");
            return ExitCode::from(1);
        }
    };
    let summary = summarize_selection(&built.assembly, &matched, Some(&posed));

    if as_json {
        let mut payload = serde_json::json!({
            "assembly": built.assembly.name,
            "query": query,
            "matched_atoms": summary.matched_atoms,
            "total_atoms": summary.total_atoms,
            "element_counts": summary.element_counts,
            "part_counts": summary.part_counts,
            "center_angstrom": summary.center_angstrom,
            "radius_angstrom": summary.radius_angstrom,
        });
        if show_indices && let Some(obj) = payload.as_object_mut() {
            let one_based: Vec<usize> = matched.iter().map(|&i| i + 1).collect();
            obj.insert(
                "atom_indices_1based".to_string(),
                serde_json::json!(one_based),
            );
        }
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            println!("{json}");
        }
    } else {
        let pct = if summary.total_atoms > 0 {
            100.0 * (summary.matched_atoms as f64) / (summary.total_atoms as f64)
        } else {
            0.0
        };
        println!("Assembly:  {}", built.assembly.name);
        println!("Query:     {query}");
        println!(
            "Matched:   {} / {} atoms ({pct:.1}%)",
            summary.matched_atoms, summary.total_atoms
        );
        if !summary.element_counts.is_empty() {
            let elems: Vec<String> = summary
                .element_counts
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect();
            println!("Elements:  {}", elems.join("  "));
        }
        if !summary.part_counts.is_empty() {
            let parts: Vec<String> = summary
                .part_counts
                .iter()
                .map(|(k, v)| format!("{k} ({v})"))
                .collect();
            println!("Parts:     {}", parts.join(" · "));
        }
        if let Some([cx, cy, cz]) = summary.center_angstrom {
            println!(
                "Bounds:    center ({cx:.2}, {cy:.2}, {cz:.2}) Å · radius {:.2} Å",
                summary.radius_angstrom
            );
        }
        if show_indices && !matched.is_empty() {
            let list: Vec<String> = matched.iter().map(|&i| (i + 1).to_string()).collect();
            println!("Atoms:     {}", list.join(", "));
        }
    }
    ExitCode::SUCCESS
}

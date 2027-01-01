//! Headless `eutactic sweep` CLI subcommand: on-the-fly multi-parameter GP Surrogate &
//! Constrained Expected Improvement Bayesian Optimizer (with explicit `--no-surrogate` /
//! `--mode grid` opt-out).

use std::path::PathBuf;
use std::process::ExitCode;

use eutactic_cad::{
    AssemblyRecipe, DesignAxis, DesignObjective, DesignSweepConfig, DesignSweepMode, PresetKind,
    PresetParams, RecipeFormat, SurrogateKernel, preset_to_editable_recipe,
    run_design_sweep_session,
};

use crate::args::{CliArgs, load_cli_delta_potential, parse_set_overrides};

/// Runs `eutactic sweep`.
pub(crate) fn run_sweep_cli(args: &[String]) -> ExitCode {
    match run_sweep_inner(args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_sweep_inner(args: &[String]) -> Result<ExitCode, String> {
    let mut cli = CliArgs::new(args);
    let recipe_path = cli.value("--recipe")?.map(str::to_owned);
    let preset_slug = cli.value("--preset")?.map(str::to_owned);
    let param_specs = cli.values("--param")?;
    let overrides = parse_set_overrides(&mut cli)?;
    let objective_raw = cli.value("--objective")?.map(str::to_owned);
    let target_clearance = cli.optional_f64("--target-clearance")?;
    let mode_raw = cli.value("--mode")?.map(str::to_owned);
    let no_surrogate = cli.bool_flag("--no-surrogate");
    let kernel_raw = cli.value("--kernel")?.map(str::to_owned);
    let init_samples = cli.usize_or("--init-samples", 6)?;
    let bo_steps = cli.usize_or("--bo-steps", 4)?;
    let include_pmf = cli.bool_flag("--pmf");
    let pmf_samples = cli.usize_or("--pmf-samples", 9)?;
    let include_thermal_jitter = cli.bool_flag("--jitter");
    let max_atoms = cli.usize_or("--max-atoms", 400_000)?;
    let delta_spec = cli.value("--delta-potential")?.map(str::to_owned);
    let out_recipe = cli.value("--out-recipe")?.map(str::to_owned);
    let as_json = cli.bool_flag("--json");
    cli.finish()?;

    // Load recipe from `--recipe` or fork a built-in `--preset` (default: `sleeve-bearing`).
    let mut recipe = if let Some(ref path) = recipe_path {
        AssemblyRecipe::from_file(&PathBuf::from(path)).map_err(|e| e.to_string())?
    } else {
        let slug = preset_slug.as_deref().unwrap_or("sleeve-bearing");
        let kind = PresetKind::from_cli_slug(slug)
            .ok_or_else(|| format!("Unknown preset '{slug}'. Run `eutactic list-presets`."))?;
        let params = PresetParams::default_for(kind);
        preset_to_editable_recipe(&params)
    };

    recipe
        .apply_param_overrides(&overrides)
        .map_err(|e| e.to_string())?;

    if recipe.params.is_empty() {
        return Err(format!(
            "Recipe '{}' declares no tunable `[params.*]` entries to sweep.",
            recipe.name
        ));
    }

    let axes = resolve_sweep_axes(&recipe, &param_specs)?;

    let mode = if no_surrogate {
        DesignSweepMode::UniformGridOnly
    } else if let Some(ref m) = mode_raw {
        match m.trim().to_ascii_lowercase().as_str() {
            "bayes" | "surrogate" | "gp" | "bo" => DesignSweepMode::SurrogateBayesOpt,
            "grid" | "uniform" | "off" => DesignSweepMode::UniformGridOnly,
            other => {
                return Err(format!(
                    "Unknown --mode '{other}'. Expected 'bayes' or 'grid'."
                ));
            }
        }
    } else {
        DesignSweepMode::SurrogateBayesOpt
    };

    let objective = if let Some(ref obj_s) = objective_raw {
        DesignObjective::parse_cli(obj_s, target_clearance).ok_or_else(|| {
            format!(
                "Unknown --objective '{obj_s}'. Expected balanced|clearance|pmf|strain|jitter|energy."
            )
        })?
    } else if let Some(target_a) = target_clearance {
        DesignObjective::TargetClearance {
            target_a: target_a.clamp(1.5, 10.0),
        }
    } else {
        DesignObjective::BalancedNanomechanics
    };

    let kernel = match kernel_raw
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("matern52" | "matern-52" | "matern") => SurrogateKernel::Matern52,
        Some("rbf" | "se" | "squared-exponential") => SurrogateKernel::Rbf,
        Some(other) => {
            return Err(format!(
                "Unknown --kernel '{other}'. Expected 'matern52' or 'rbf'."
            ));
        }
    };

    let delta = match delta_spec.as_deref() {
        Some(spec) => Some(load_cli_delta_potential(spec)?),
        None => None,
    };

    let cfg = DesignSweepConfig {
        mode,
        objective,
        kernel,
        init_samples,
        bo_steps,
        include_pmf,
        pmf_samples,
        include_thermal_jitter,
        max_atoms,
    };

    let report = run_design_sweep_session(&recipe, axes, &cfg, delta.as_ref(), None)
        .map_err(|e| e.to_string())?;

    if let Some(ref out_path) = out_recipe {
        let best = report.best_point().ok_or_else(|| {
            "No evaluated design point available to export to --out-recipe.".to_string()
        })?;
        let mut winning = recipe.clone();
        for (ax, &val) in report.axes.iter().zip(best.coords.iter()) {
            if let Some(slot) = winning.params.get_mut(&ax.name) {
                slot.value = val;
                if let Some(mn) = slot.min
                    && val < mn
                {
                    slot.min = Some(val);
                }
                if let Some(mx) = slot.max
                    && val > mx
                {
                    slot.max = Some(val);
                }
            }
        }
        let path = PathBuf::from(out_path);
        let text = match RecipeFormat::from_path(&path) {
            RecipeFormat::Json => winning.to_json_string().map_err(|e| e.to_string())?,
            RecipeFormat::Toml => winning.to_toml_string().map_err(|e| e.to_string())?,
        };
        std::fs::write(&path, text)
            .map_err(|e| format!("Failed to write optimized recipe '{}': {e}", path.display()))?;
    }

    if as_json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize sweep report JSON: {e}"))?;
        println!("{json}");
    } else {
        print_human_sweep_report(&report, out_recipe.as_deref());
    }

    let has_clean = report.best_point().is_some_and(|p| p.drc_errors == 0);
    Ok(if has_clean {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn resolve_sweep_axes(
    recipe: &AssemblyRecipe,
    param_specs: &[&str],
) -> Result<Vec<DesignAxis>, String> {
    if param_specs.is_empty() {
        // Default to the first parameter in the recipe using its declared bounds.
        let (key, p) = recipe
            .params
            .iter()
            .next()
            .ok_or_else(|| "Recipe contains no sweepable parameters.".to_string())?;
        let lo = p.min.unwrap_or((p.value * 0.85).max(0.5));
        let hi = p.max.unwrap_or((p.value * 1.15).max(lo + 1.0));
        return Ok(vec![
            DesignAxis::from_recipe(recipe, key, lo, hi).map_err(|e| e.to_string())?,
        ]);
    }

    if param_specs.len() > 4 {
        return Err("At most 4 simultaneous --param axes are supported per sweep.".to_string());
    }

    let mut axes = Vec::with_capacity(param_specs.len());
    for &spec in param_specs {
        let (key, lo, hi) = parse_param_spec(recipe, spec)?;
        if axes.iter().any(|a: &DesignAxis| a.name == key) {
            return Err(format!("Duplicate --param axis '{key}'."));
        }
        axes.push(DesignAxis::from_recipe(recipe, &key, lo, hi).map_err(|e| e.to_string())?);
    }
    Ok(axes)
}

pub(crate) fn parse_param_spec(
    recipe: &AssemblyRecipe,
    spec: &str,
) -> Result<(String, f64, f64), String> {
    if let Some((raw_key, bounds)) = spec.split_once('=') {
        let key = raw_key.trim();
        if !recipe.params.contains_key(key) {
            return Err(format!(
                "Unknown recipe parameter '{key}'. Available: {}.",
                recipe.params.keys().cloned().collect::<Vec<_>>().join(", ")
            ));
        }
        let Some((lo_s, hi_s)) = bounds.split_once(':') else {
            return Err(format!(
                "Invalid --param '{spec}'. Expected KEY=MIN:MAX (or bare KEY)."
            ));
        };
        let lo: f64 = lo_s
            .trim()
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("Invalid lower bound '{lo_s}' in --param '{spec}'."))?;
        let hi: f64 = hi_s
            .trim()
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("Invalid upper bound '{hi_s}' in --param '{spec}'."))?;
        Ok((key.to_string(), lo, hi))
    } else {
        let key = spec.trim();
        let Some(p) = recipe.params.get(key) else {
            return Err(format!(
                "Unknown recipe parameter '{key}'. Available: {}.",
                recipe.params.keys().cloned().collect::<Vec<_>>().join(", ")
            ));
        };
        let lo = p.min.unwrap_or((p.value * 0.85).max(0.5));
        let hi = p.max.unwrap_or((p.value * 1.15).max(lo + 1.0));
        Ok((key.to_string(), lo, hi))
    }
}

fn print_human_sweep_report(report: &eutactic_cad::DesignSweepReport, out_recipe: Option<&str>) {
    println!("Design Sweep: {}", report.recipe_name);
    println!(
        "  Mode: {} | Objective: {} | Evaluations: {} ({} DRC-clean)",
        report.mode.display_name(),
        report.objective.display_name(),
        report.points.len(),
        report.clean_count()
    );
    for ax in &report.axes {
        println!(
            "  Axis: {} ({}) in [{:.3}, {:.3}] {}",
            ax.label, ax.name, ax.min, ax.max, ax.unit
        );
    }

    println!();
    println!(
        "  {:>3} {:<8} {:<24} {:>7} {:>8} {:>9} {:>9} {:>9} {:>6}",
        "#", "Source", "Params", "Atoms", "Gap(Å)", "PMF(meV)", "Strain", "Jit(pm)", "DRC"
    );
    for (idx, pt) in report.points.iter().enumerate() {
        let mark = if report.best_idx == Some(idx) {
            "*"
        } else {
            " "
        };
        let coords_str = pt
            .coords
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(", ");
        let gap = pt
            .min_clearance_a
            .map_or_else(|| "—".to_string(), |g| format!("{g:.3}"));
        let pmf = pt
            .pmf_barrier_mev
            .map_or_else(|| "—".to_string(), |b| format!("{b:.2}"));
        let jit = pt
            .thermal_jitter_pm
            .map_or_else(|| "—".to_string(), |j| format!("{j:.1}"));
        println!(
            " {mark}{:>2} {:<8} {:<24} {:>7} {:>8} {:>9} {:>9.3} {:>9} {:>6}",
            idx + 1,
            pt.provenance.short_label(),
            coords_str,
            pt.atom_count,
            gap,
            pmf,
            pt.peak_strain_ev,
            jit,
            if pt.drc_errors == 0 {
                "CLEAN".to_string()
            } else {
                format!("{} ERR", pt.drc_errors)
            }
        );
    }

    if let Some(best) = report.best_point() {
        let best_kv = report
            .axes
            .iter()
            .zip(best.coords.iter())
            .map(|(ax, &v)| format!("{}={v:.3}{}", ax.name, ax.unit))
            .collect::<Vec<_>>()
            .join(", ");
        println!();
        println!(
            "Best exact point: {best_kv} (DRC errors={}, score={:.4})",
            best.drc_errors, best.objective_score
        );
    }

    if let Some(ref sur) = report.surrogate {
        println!();
        println!(
            "Online GP Surrogate ({}, 0 KB bundled, fitted in {:.2} ms):",
            sur.kernel.display_name(),
            sur.fit_time_ms
        );
        if let Some(loo) = sur.score_loo() {
            println!(
                "  Objective LOO-CV: R² = {:.3}, RMSE = {:.4}, 95% coverage = {:.0}%",
                loo.r2,
                loo.rmse,
                loo.coverage_95 * 100.0
            );
        }
        if let Some(loo) = sur.clearance_loo() {
            println!(
                "  Clearance LOO-CV: R² = {:.3}, RMSE = {:.4} Å, 95% coverage = {:.0}%",
                loo.r2,
                loo.rmse,
                loo.coverage_95 * 100.0
            );
        }
        if !report.suggestions.is_empty() {
            println!("  Next Expected-Improvement suggestions:");
            for (i, sug) in report.suggestions.iter().enumerate() {
                let kv = report
                    .axes
                    .iter()
                    .zip(sug.coords.iter())
                    .map(|(ax, &v)| format!("{}={v:.3}", ax.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "    {}. {kv} (EI={:.4}, {})",
                    i + 1,
                    sug.constrained_ei,
                    sug.reason
                );
            }
        }
    }

    if let Some(path) = out_recipe {
        println!("Wrote optimal exact recipe to {path}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_cad::RecipeTemplate;

    #[test]
    fn parses_param_specs_with_explicit_and_default_bounds() {
        let recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(RecipeFormat::Toml),
        )
        .expect("parse sleeve bearing");

        let (k1, lo1, hi1) = parse_param_spec(&recipe, "bore_radius=11.0:13.5").expect("explicit");
        assert_eq!(k1, "bore_radius");
        assert!((lo1 - 11.0).abs() < 1.0e-12);
        assert!((hi1 - 13.5).abs() < 1.0e-12);

        let (k2, lo2, hi2) = parse_param_spec(&recipe, "outer_radius").expect("default bounds");
        assert_eq!(k2, "outer_radius");
        assert!((lo2 - 16.0).abs() < 1.0e-12);
        assert!((hi2 - 30.0).abs() < 1.0e-12);

        assert!(parse_param_spec(&recipe, "nonexistent=1:2").is_err());
        assert!(parse_param_spec(&recipe, "bore_radius=11.0").is_err());
    }
}

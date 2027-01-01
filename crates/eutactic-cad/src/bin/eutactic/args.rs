//! Strict zero-dependency token-consuming CLI flag parser and shared assembly loaders.

use std::path::PathBuf;

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, PresetKind, PresetParams, ProjectBundle, build_preset,
    build_recipe,
};
use eutactic_core::{
    BuildBudget, DrcConfig, ImportOptions, PassivationStats, import_structure_str, run_drc,
};
use eutactic_phys::TwoScaleDeltaPotential;

/// Strict token-consuming CLI argument parser.
///
/// Tracks every consumed token so unrecognized flags, stray positional arguments, missing
/// option values, and flag-prefixed values (`--out --json`) are caught cleanly instead of
/// silently ignored.
#[derive(Debug, Clone)]
pub(crate) struct CliArgs<'a> {
    raw: &'a [String],
    consumed: Vec<bool>,
}

impl<'a> CliArgs<'a> {
    /// Wraps a raw subcommand argument slice (everything after the subcommand name).
    #[must_use]
    pub(crate) fn new(raw: &'a [String]) -> Self {
        Self {
            raw,
            consumed: vec![false; raw.len()],
        }
    }

    /// Returns `true` if `token` looks like another CLI flag rather than an option value
    /// (while still permitting negative numbers such as `-0.5` or `-12`).
    fn looks_like_flag(token: &str) -> bool {
        token == "-h" || token.starts_with("--")
    }

    /// Consumes a single-value option (`--flag value` or `--flag=value`).
    ///
    /// Returns `Err` if the option is missing its value, its value starts with `--`, or the
    /// option is supplied more than once.
    pub(crate) fn value(&mut self, name: &str) -> Result<Option<&'a str>, String> {
        let eq_prefix = format!("{name}=");
        let mut found: Option<&'a str> = None;
        let mut i = 0usize;
        while i < self.raw.len() {
            if self.consumed[i] {
                i += 1;
                continue;
            }
            let tok = self.raw[i].as_str();
            if tok == name {
                if found.is_some() {
                    return Err(format!("Duplicate option {name}."));
                }
                let next_idx = i + 1;
                let Some(val) = self.raw.get(next_idx) else {
                    return Err(format!("Missing value after {name}."));
                };
                if self.consumed[next_idx] || Self::looks_like_flag(val) {
                    return Err(format!("Missing value after {name} (found '{val}')."));
                }
                self.consumed[i] = true;
                self.consumed[next_idx] = true;
                found = Some(val.as_str());
                i += 2;
            } else if let Some(val) = tok.strip_prefix(&eq_prefix) {
                if found.is_some() {
                    return Err(format!("Duplicate option {name}."));
                }
                if val.is_empty() {
                    return Err(format!("Missing value after {name}=."));
                }
                self.consumed[i] = true;
                found = Some(val);
                i += 1;
            } else {
                i += 1;
            }
        }
        Ok(found)
    }

    /// Consumes all occurrences of a repeatable value option (`--set k=v` or `--set=k=v`).
    pub(crate) fn values(&mut self, name: &str) -> Result<Vec<&'a str>, String> {
        let eq_prefix = format!("{name}=");
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.raw.len() {
            if self.consumed[i] {
                i += 1;
                continue;
            }
            let tok = self.raw[i].as_str();
            if tok == name {
                let next_idx = i + 1;
                let Some(val) = self.raw.get(next_idx) else {
                    return Err(format!("Missing value after {name}."));
                };
                if self.consumed[next_idx] || Self::looks_like_flag(val) {
                    return Err(format!("Missing value after {name} (found '{val}')."));
                }
                self.consumed[i] = true;
                self.consumed[next_idx] = true;
                out.push(val.as_str());
                i += 2;
            } else if let Some(val) = tok.strip_prefix(&eq_prefix) {
                if val.is_empty() {
                    return Err(format!("Missing value after {name}=."));
                }
                self.consumed[i] = true;
                out.push(val);
                i += 1;
            } else {
                i += 1;
            }
        }
        Ok(out)
    }

    /// Consumes a boolean switch (`--json`, `--skip-drc`, etc.), returning `true` if present.
    pub(crate) fn bool_flag(&mut self, name: &str) -> bool {
        let mut present = false;
        for (i, tok) in self.raw.iter().enumerate() {
            if !self.consumed[i] && tok == name {
                self.consumed[i] = true;
                present = true;
            }
        }
        present
    }

    /// Parses an integer option (`usize`), returning `default` when absent.
    pub(crate) fn usize_or(&mut self, name: &str, default: usize) -> Result<usize, String> {
        match self.value(name)? {
            Some(raw) => raw
                .parse::<usize>()
                .map_err(|_| format!("Invalid integer '{raw}' for {name}.")),
            None => Ok(default),
        }
    }

    /// Parses an optional integer option (`usize`).
    pub(crate) fn optional_usize(&mut self, name: &str) -> Result<Option<usize>, String> {
        match self.value(name)? {
            Some(raw) => raw
                .parse::<usize>()
                .map(Some)
                .map_err(|_| format!("Invalid integer '{raw}' for {name}.")),
            None => Ok(None),
        }
    }

    /// Parses an optional `u16` option.
    pub(crate) fn optional_u16(&mut self, name: &str) -> Result<Option<u16>, String> {
        match self.value(name)? {
            Some(raw) => raw
                .parse::<u16>()
                .map(Some)
                .map_err(|_| format!("Invalid integer '{raw}' for {name}.")),
            None => Ok(None),
        }
    }

    /// Parses a finite floating-point option (`f64`), returning `default` when absent.
    pub(crate) fn f64_or(&mut self, name: &str, default: f64) -> Result<f64, String> {
        match self.value(name)? {
            Some(raw) => raw
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("Invalid numeric value '{raw}' for {name}.")),
            None => Ok(default),
        }
    }

    /// Parses an optional finite floating-point option (`f64`).
    pub(crate) fn optional_f64(&mut self, name: &str) -> Result<Option<f64>, String> {
        match self.value(name)? {
            Some(raw) => raw
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .map(Some)
                .ok_or_else(|| format!("Invalid numeric value '{raw}' for {name}.")),
            None => Ok(None),
        }
    }

    /// Verifies that every argument token was consumed, rejecting unknown flags or stray values.
    pub(crate) fn finish(&self) -> Result<(), String> {
        for (i, tok) in self.raw.iter().enumerate() {
            if !self.consumed[i] {
                if tok.starts_with('-') {
                    return Err(format!(
                        "Unknown flag '{tok}'. Run `eutactic --help` for usage."
                    ));
                }
                return Err(format!(
                    "Unexpected argument '{tok}'. Run `eutactic --help` for usage."
                ));
            }
        }
        Ok(())
    }
}

/// Parses repeatable `--set KEY=VALUE` parameter overrides.
pub(crate) fn parse_set_overrides(cli: &mut CliArgs<'_>) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::new();
    for kv in cli.values("--set")? {
        let Some((k, v_str)) = kv.split_once('=') else {
            return Err(format!("Invalid --set '{kv}'. Expected KEY=VALUE."));
        };
        let v: f64 = v_str
            .trim()
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| format!("Invalid numeric value '{v_str}' for --set {k}."))?;
        out.push((k.trim().to_string(), v));
    }
    Ok(out)
}

/// Parsed assembly source flags (`--project`, `--input`, `--recipe`, `--preset`, `--set`,
/// `--max-atoms`, `--skip-drc`). Consuming all source flags upfront allows `cli.finish()`
/// to validate unknown flags cleanly before running heavy builds.
pub(crate) struct CliAssemblySource {
    pub(crate) max_atoms: usize,
    pub(crate) project_path: Option<String>,
    pub(crate) input_path: Option<String>,
    pub(crate) recipe_path: Option<String>,
    pub(crate) preset_slug: Option<String>,
    pub(crate) overrides: Vec<(String, f64)>,
    pub(crate) skip_drc: bool,
}

impl CliAssemblySource {
    /// Parses all standard assembly source flags from `cli`.
    pub(crate) fn parse(cli: &mut CliArgs<'_>) -> Result<Self, String> {
        let max_atoms = cli.usize_or("--max-atoms", BuildBudget::default().max_atoms)?;
        let project_path = cli.value("--project")?.map(str::to_owned);
        let input_path = cli.value("--input")?.map(str::to_owned);
        let recipe_path = cli.value("--recipe")?.map(str::to_owned);
        let preset_slug = cli.value("--preset")?.map(str::to_owned);
        let overrides = parse_set_overrides(cli)?;
        let skip_drc = cli.bool_flag("--skip-drc");
        Ok(Self {
            max_atoms,
            project_path,
            input_path,
            recipe_path,
            preset_slug,
            overrides,
            skip_drc,
        })
    }

    /// Returns `true` if any explicit assembly source flag (`--project`, `--input`, `--recipe`, or `--preset`) was provided.
    #[must_use]
    pub(crate) fn has_explicit_source(&self) -> bool {
        self.project_path.is_some()
            || self.input_path.is_some()
            || self.recipe_path.is_some()
            || self.preset_slug.is_some()
    }

    /// Materializes the requested assembly according to priority:
    /// `--project` > `--input` > `--recipe` > `--preset` (default `sleeve-bearing`).
    pub(crate) fn build(&self) -> Result<BuildOutput, String> {
        let budget = BuildBudget {
            max_atoms: self.max_atoms,
            ..BuildBudget::default()
        };
        if let Some(ref project_path) = self.project_path {
            let bundle = ProjectBundle::read_path(&PathBuf::from(project_path))
                .map_err(|e| e.to_string())?;
            let (built, _, _) = bundle
                .compile_assembly(&self.overrides, &budget)
                .map_err(|e| e.to_string())?;
            return Ok(built);
        }
        if let Some(ref input_path) = self.input_path {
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
            let drc = if self.skip_drc {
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
        if let Some(ref recipe_path) = self.recipe_path {
            let mut recipe = AssemblyRecipe::from_file(&PathBuf::from(recipe_path))
                .map_err(|e| e.to_string())?;
            recipe
                .apply_param_overrides(&self.overrides)
                .map_err(|e| e.to_string())?;
            return build_recipe(&recipe, &budget).map_err(|e| e.to_string());
        }
        let slug = self.preset_slug.as_deref().unwrap_or("sleeve-bearing");
        let kind = PresetKind::from_cli_slug(slug)
            .ok_or_else(|| format!("Unknown preset '{slug}'. Run `eutactic list-presets`."))?;
        let params = PresetParams::default_for(kind);
        build_preset(&params, &budget).map_err(|e| e.to_string())
    }
}

/// Loads a [`TwoScaleDeltaPotential`] from a CLI `--delta-potential` specifier
/// (`bundled`, `bundled-dft`, or a `.edelta` / `.json` filesystem path).
pub(crate) fn load_cli_delta_potential(spec: &str) -> Result<TwoScaleDeltaPotential, String> {
    if spec.eq_ignore_ascii_case("bundled") || spec.eq_ignore_ascii_case("airebo") {
        return TwoScaleDeltaPotential::bundled_airebo_ch_v1().map_err(|e| e.to_string());
    }
    if spec.eq_ignore_ascii_case("bundled-dft") || spec.eq_ignore_ascii_case("dft") {
        return TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2().map_err(|e| e.to_string());
    }
    let bytes =
        std::fs::read(spec).map_err(|e| format!("Failed to read delta potential '{spec}': {e}"))?;
    TwoScaleDeltaPotential::from_bytes(&bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|t| (*t).to_string()).collect()
    }

    #[test]
    fn parses_space_and_equals_flags_and_negative_numbers() {
        let raw = s(&[
            "--preset",
            "sleeve-bearing",
            "--out=out.xyz",
            "--torque",
            "-0.5",
            "--steps=250",
            "--json",
        ]);
        let mut cli = CliArgs::new(&raw);
        assert_eq!(cli.value("--preset").unwrap(), Some("sleeve-bearing"));
        assert_eq!(cli.value("--out").unwrap(), Some("out.xyz"));
        assert_eq!(cli.f64_or("--torque", 0.0).unwrap(), -0.5);
        assert_eq!(cli.usize_or("--steps", 10).unwrap(), 250);
        assert!(cli.bool_flag("--json"));
        assert!(cli.finish().is_ok());
    }

    #[test]
    fn rejects_flag_prefixed_value_and_missing_trailing_value() {
        let raw = s(&["--out", "--json"]);
        let mut cli = CliArgs::new(&raw);
        let err = cli.value("--out").unwrap_err();
        assert!(err.contains("Missing value after --out"), "err={err}");

        let raw2 = s(&["--steps"]);
        let mut cli2 = CliArgs::new(&raw2);
        let err2 = cli2.usize_or("--steps", 10).unwrap_err();
        assert!(err2.contains("Missing value after --steps"), "err2={err2}");
    }

    #[test]
    fn rejects_unknown_flags_stray_positionals_and_duplicates() {
        let raw = s(&["--preset", "sleeve-bearing", "--bogus-flag"]);
        let mut cli = CliArgs::new(&raw);
        assert_eq!(cli.value("--preset").unwrap(), Some("sleeve-bearing"));
        let err = cli.finish().unwrap_err();
        assert!(err.contains("Unknown flag '--bogus-flag'"), "err={err}");

        let raw_pos = s(&["--json", "stray.xyz"]);
        let mut cli_pos = CliArgs::new(&raw_pos);
        assert!(cli_pos.bool_flag("--json"));
        let err_pos = cli_pos.finish().unwrap_err();
        assert!(
            err_pos.contains("Unexpected argument 'stray.xyz'"),
            "err={err_pos}"
        );

        let raw_dup = s(&["--out", "a.xyz", "--out", "b.xyz"]);
        let mut cli_dup = CliArgs::new(&raw_dup);
        let err_dup = cli_dup.value("--out").unwrap_err();
        assert!(err_dup.contains("Duplicate option --out"), "err={err_dup}");
    }

    #[test]
    fn parses_repeatable_set_overrides_and_rejects_malformed() {
        let raw = s(&["--set", "r=4.2", "--set=gap=3.4", "--set", "offset=-1.5"]);
        let mut cli = CliArgs::new(&raw);
        let parsed = parse_set_overrides(&mut cli).unwrap();
        assert_eq!(
            parsed,
            vec![
                ("r".to_string(), 4.2),
                ("gap".to_string(), 3.4),
                ("offset".to_string(), -1.5),
            ]
        );
        assert!(cli.finish().is_ok());

        let bad = s(&["--set", "missing_equals"]);
        let mut cli_bad = CliArgs::new(&bad);
        assert!(parse_set_overrides(&mut cli_bad).is_err());
    }
}

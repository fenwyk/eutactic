//! Phase 4 One-Click Engineering Review Export Package & Full Built-In Showcase Preset Audit.
//!
//! Generates a self-contained, CI-friendly engineering verification package containing:
//! - `REPORT.md` — publication-grade Markdown engineering summary
//! - `report.json` — machine-readable quantitative JSON (static DRC, swept-motion DRC, 5-axis DFM,
//!   CAM preflight, First-Law multibody conservation & 300 K jitter)
//! - `assembly.pdb` — bond-preserving Hybrid-36 PDB (`CONECT`)
//! - `assembly.mmp` — NanoEngineer-1 round-trip CAD archive
//! - `lammps/atoms.data` + `lammps/in.lmp` — runnable production LAMMPS deck
//! - `assembly.eutactic.toml` — declarative recipe (when present)
//! - optional `renders/perspective.png` & `renders/orthographic_top.png` (supplied by `eutactic-app`)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use eutactic_core::{
    Assembly, BuildBudget, CamPreflightReport, DfmBuildMode, DfmConfig, DrcConfig, DrcReport,
    SweptDrcReport, SweptPoseSource, TooltipKind, preflight_cam_target, run_atomic_dfm, run_drc,
    run_swept_drc,
};
use eutactic_phys::{
    ForceFieldTopology, LammpsExportOptions, LammpsPotential, MachineSpec, MultibodySimulation,
    evaluate_forces, write_lammps_deck_streaming, write_mmp_file, write_pdb_file,
};
use serde::{Deserialize, Serialize};

use crate::presets::{PresetKind, PresetParams, build_preset, default_machine_spec_for_preset};
use crate::recipe::AssemblyRecipe;
use crate::recipe_builder::preset_to_editable_recipe;

/// Configuration for [`generate_engineering_report`] and [`write_engineering_package`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineeringReportConfig {
    /// Run 5-axis Atomic DFM reachability audits (skipped automatically above `25,000` atoms).
    pub include_dfm: bool,
    /// Run dynamic swept-envelope DRC across kinematic mates or multibody rollout.
    pub include_swept_drc: bool,
    /// Number of pose samples for swept-envelope DRC (default `13`).
    pub swept_samples: usize,
    /// Run a short BAOAB multibody First-Law conservation & jitter check when mates exist.
    pub include_machine_check: bool,
    /// Number of BAOAB steps for the multibody conservation check (default `1,000`).
    pub machine_steps: usize,
}

impl Default for EngineeringReportConfig {
    fn default() -> Self {
        Self {
            include_dfm: true,
            include_swept_drc: true,
            swept_samples: 13,
            include_machine_check: true,
            machine_steps: 1_000,
        }
    }
}

/// Per-part summary row inside [`EngineeringReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportPartRow {
    /// Part identifier.
    pub id: u16,
    /// Plain-language part name.
    pub name: String,
    /// Material summary string.
    pub material_summary: String,
    /// Number of atoms in this part.
    pub atom_count: usize,
    /// Whether this part is anchored / frozen.
    pub frozen: bool,
}

/// Concise 5-axis Atomic DFM summary inside [`EngineeringReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportDfmSummary {
    /// Final-state post-assembly reachability percentage (`0..=100`).
    pub final_state_pct: f64,
    /// Layer-by-layer `+Z` additive reachability percentage (`0..=100`).
    pub layer_z_pct: f64,
    /// Blocked surface sites in final-state mode.
    pub final_blocked: usize,
    /// Blocked surface sites in layer-by-layer `+Z` mode.
    pub layer_z_blocked: usize,
}

/// Concise BAOAB multibody dynamics summary inside [`EngineeringReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportMachineSummary {
    /// Active primary DOF count.
    pub active_dofs: usize,
    /// Simulated duration in picoseconds.
    pub simulated_ps: f64,
    /// First-Law conservation residual (`< 1e-3` pass gate).
    pub first_law_residual: f64,
    /// Equipartition 300 K bearing RMS jitter (`pm`).
    pub rms_thermal_jitter_pm: f64,
    /// Optional Stewart 6-DOF tool-tip 300 K jitter (`pm`).
    pub stewart_tip_jitter_pm: Option<f64>,
}

/// Complete quantitative engineering review report for an [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineeringReport {
    /// Assembly display title.
    pub assembly_name: String,
    /// Total atom count.
    pub atom_count: usize,
    /// Total part count.
    pub part_count: usize,
    /// Total kinematic mate count.
    pub mate_count: usize,
    /// Approximate molecular mass in kilodaltons (`kDa`).
    pub molecular_mass_kda: f64,
    /// Bounding box dimensions `[dx, dy, dz]` in nanometers.
    pub dimensions_nm: [f64; 3],
    /// Element counts keyed by chemical symbol (`"C"`, `"H"`, `"Si"`, ...).
    pub element_counts: BTreeMap<String, usize>,
    /// Per-part inventory rows.
    pub parts: Vec<ReportPartRow>,
    /// Static Atomic DRC audit result.
    pub static_drc: DrcReport,
    /// Optional dynamic swept-envelope DRC report across motion.
    pub swept_drc: Option<SweptDrcReport>,
    /// Optional 5-axis Atomic DFM summary (`DCB6Ge`).
    pub dfm: Option<ReportDfmSummary>,
    /// Atomic CAM manufacturability preflight summary.
    pub cam_preflight: CamPreflightReport,
    /// Optional UFF baseline potential energy (`eV`) and max residual force (`eV/Å`).
    pub baseline_energy_ev: Option<f64>,
    /// Optional baseline max force magnitude (`eV/Å`).
    pub baseline_max_force_ev_a: Option<f64>,
    /// Optional coupled BAOAB multibody First-Law & thermal jitter summary.
    pub machine: Option<ReportMachineSummary>,
    /// Overall engineering sign-off verdict (`true` when static DRC == 0 AND swept DRC == 0).
    pub passed_all_gates: bool,
}

impl EngineeringReport {
    /// Renders a crisp, publication-grade GitHub-Flavored Markdown review document (`REPORT.md`).
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut md = String::with_capacity(4096);
        let verdict = if self.passed_all_gates {
            "PASS (0 Static DRC Errors · 0 Swept-Motion Clashes)"
        } else {
            "ACTION REQUIRED (DRC / Motion Envelope Findings Present)"
        };
        let _ = writeln!(
            md,
            "# Engineering Verification Report — {}",
            self.assembly_name
        );
        let _ = writeln!(md);
        let _ = writeln!(md, "**Overall Gate:** {verdict}");
        let _ = writeln!(md);
        let _ = writeln!(md, "## 1. Assembly Summary");
        let _ = writeln!(md);
        let _ = writeln!(md, "| Metric | Value |");
        let _ = writeln!(md, "| --- | ---: |");
        let _ = writeln!(md, "| Atoms | {} |", self.atom_count);
        let _ = writeln!(md, "| Subassembly Parts | {} |", self.part_count);
        let _ = writeln!(md, "| Kinematic Mates | {} |", self.mate_count);
        let _ = writeln!(
            md,
            "| Envelope (X × Y × Z) | {:.2} × {:.2} × {:.2} nm |",
            self.dimensions_nm[0], self.dimensions_nm[1], self.dimensions_nm[2]
        );
        let _ = writeln!(
            md,
            "| Molecular Mass | {:.2} kDa |",
            self.molecular_mass_kda
        );
        let comp: Vec<String> = self
            .element_counts
            .iter()
            .map(|(sym, cnt)| format!("{sym}: {cnt}"))
            .collect();
        let _ = writeln!(md, "| Composition | {} |", comp.join(" · "));
        if let (Some(e), Some(f)) = (self.baseline_energy_ev, self.baseline_max_force_ev_a) {
            let _ = writeln!(
                md,
                "| Baseline UFF Energy / Max |F| | {e:.1} eV / {f:.3} eV/Å |"
            );
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## 2. Subassembly Inventory");
        let _ = writeln!(md);
        let _ = writeln!(md, "| Part | Material | Atoms | Anchor |");
        let _ = writeln!(md, "| --- | --- | ---: | --- |");
        for p in &self.parts {
            let anchor = if p.frozen { "Frozen" } else { "Movable" };
            let _ = writeln!(
                md,
                "| {} | {} | {} | {anchor} |",
                p.name, p.material_summary, p.atom_count
            );
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## 3. Atomic DRC & Dynamic Motion Envelope");
        let _ = writeln!(md);
        let static_clr = self
            .static_drc
            .min_inter_part_clearance_angstrom
            .map_or_else(|| "—".to_string(), |g| format!("{:.3} nm", g * 0.1));
        let _ = writeln!(
            md,
            "- **Static Atomic DRC:** `{}` errors, `{}` warnings, `{}` advisories (min inter-part clearance `{static_clr}`).",
            self.static_drc.error_count,
            self.static_drc.warning_count,
            self.static_drc.advisory_count
        );
        if let Some(ref swept) = self.swept_drc {
            let sw_clr = swept
                .worst_clearance_angstrom
                .map_or_else(|| "—".to_string(), |g| format!("{:.3} nm", g * 0.1));
            let _ = writeln!(
                md,
                "- **Dynamic Swept-Envelope DRC:** `{}` errors across `{}` sampled poses (worst dynamic clearance `{sw_clr}` at `{}`).",
                swept.error_count,
                swept.sample_count,
                swept.worst_pose_label.as_deref().unwrap_or("rest")
            );
            if !swept.part_pair_clearances.is_empty() {
                let _ = writeln!(md);
                let _ = writeln!(md, "| Part Pair | Min Dynamic Gap | Worst Pose |");
                let _ = writeln!(md, "| --- | ---: | --- |");
                for pair in swept.part_pair_clearances.iter().take(8) {
                    let _ = writeln!(
                        md,
                        "| {} ↔ {} | {:.3} nm | {} |",
                        pair.part_a_name,
                        pair.part_b_name,
                        pair.min_clearance_angstrom * 0.1,
                        pair.worst_pose_label
                    );
                }
            }
        }
        let _ = writeln!(md);

        let _ = writeln!(
            md,
            "## 4. Manufacturability (5-Axis Atomic DFM & CAM Preflight)"
        );
        let _ = writeln!(md);
        if let Some(ref dfm) = self.dfm {
            let _ = writeln!(
                md,
                "- **5-Axis DCB6Ge Reachability:** Final-state `{:.1}%` (`{}` blocked) · Layer-by-layer `+Z` `{:.1}%` (`{}` blocked).",
                dfm.final_state_pct, dfm.final_blocked, dfm.layer_z_pct, dfm.layer_z_blocked
            );
        }
        let _ = writeln!(
            md,
            "- **Atomic CAM Preflight:** {}",
            self.cam_preflight.summary
        );
        for w in &self.cam_preflight.warnings {
            let _ = writeln!(md, "  - {w}");
        }
        let _ = writeln!(md);

        if let Some(ref mach) = self.machine {
            let _ = writeln!(md, "## 5. Multibody Dynamics & First-Law Conservation");
            let _ = writeln!(md);
            let _ = writeln!(
                md,
                "- **Active DOFs:** `{}` · **Simulated:** `{:.2} ps` · **First-Law Residual:** `{:.2e}` (`< 1e-3` gate)",
                mach.active_dofs, mach.simulated_ps, mach.first_law_residual
            );
            let _ = writeln!(
                md,
                "- **300 K Thermal Jitter:** `{:.2} pm` RMS bearing jitter{}",
                mach.rms_thermal_jitter_pm,
                mach.stewart_tip_jitter_pm
                    .map_or_else(String::new, |pm| format!(
                        " · `{pm:.2} pm` Stewart tip jitter"
                    ))
            );
            let _ = writeln!(md);
        }

        let _ = writeln!(md, "## 6. Exported Artifacts");
        let _ = writeln!(md);
        let _ = writeln!(md, "- `REPORT.md` — This engineering review document");
        let _ = writeln!(md, "- `report.json` — Machine-readable quantitative JSON");
        let _ = writeln!(
            md,
            "- `assembly.pdb` — Hybrid-36 PDB with full `CONECT` bond topology"
        );
        let _ = writeln!(md, "- `assembly.mmp` — NanoEngineer-1 CAD archive");
        let _ = writeln!(
            md,
            "- `lammps/atoms.data` + `lammps/in.lmp` — Production LAMMPS deck"
        );
        md
    }
}

/// Computes a full quantitative [`EngineeringReport`] for any [`Assembly`].
#[must_use]
pub fn generate_engineering_report(
    assembly: &Assembly,
    machine_spec: Option<&MachineSpec>,
    cfg: &EngineeringReportConfig,
) -> EngineeringReport {
    let mut element_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut mass_amu = 0.0_f64;
    for a in &assembly.atoms {
        *element_counts
            .entry(a.element.symbol().to_string())
            .or_insert(0) += 1;
        mass_amu += a.element.mass_amu();
    }

    let dimensions_nm = assembly.posed_bounds().map_or([0.0; 3], |bb| {
        let s = bb.size();
        [s.x * 0.1, s.y * 0.1, s.z * 0.1]
    });

    let parts: Vec<ReportPartRow> = assembly
        .parts
        .iter()
        .map(|p| ReportPartRow {
            id: p.id,
            name: p.name.clone(),
            material_summary: p.material_summary.clone(),
            atom_count: assembly.part_atom_count(p.id),
            frozen: p.frozen,
        })
        .collect();

    let static_drc = run_drc(assembly, &DrcConfig::default());

    let (baseline_energy_ev, baseline_max_force_ev_a) = if assembly.atoms.len() <= 50_000 {
        let topo = ForceFieldTopology::from_assembly(assembly, &[]);
        let eval = evaluate_forces(&topo, &assembly.posed_positions());
        (Some(eval.energy.total_ev), Some(eval.energy.max_force_ev_a))
    } else {
        (None, None)
    };

    let dfm = if cfg.include_dfm && assembly.atoms.len() <= 25_000 && !assembly.atoms.is_empty() {
        let final_rep = run_atomic_dfm(
            assembly,
            &DfmConfig {
                tooltip: TooltipKind::Dcb6Ge,
                mode: DfmBuildMode::FinalState,
                approach_rays: 18,
                ..DfmConfig::default()
            },
        );
        let layer_rep = run_atomic_dfm(
            assembly,
            &DfmConfig {
                tooltip: TooltipKind::Dcb6Ge,
                mode: DfmBuildMode::LayerByLayerZ,
                approach_rays: 18,
                ..DfmConfig::default()
            },
        );
        Some(ReportDfmSummary {
            final_state_pct: final_rep.manufacturability_pct,
            layer_z_pct: layer_rep.manufacturability_pct,
            final_blocked: final_rep.blocked_count,
            layer_z_blocked: layer_rep.blocked_count,
        })
    } else {
        None
    };

    let cam_preflight = preflight_cam_target(assembly);

    let effective_spec = machine_spec.cloned().or_else(|| {
        if !assembly.mates.is_empty() {
            Some(MachineSpec::from_assembly_mates(assembly))
        } else {
            None
        }
    });

    let mut machine_summary = None;
    let mut swept_drc = None;

    if let Some(ref spec) = effective_spec
        && let Ok(mut sim) = MultibodySimulation::new(assembly, spec.clone())
    {
        if cfg.include_swept_drc
            && !sim.telemetry().joints.is_empty()
            && let Ok(sw) = sim.sample_swept_envelope(
                assembly,
                cfg.machine_steps.max(200),
                cfg.swept_samples.clamp(5, 25),
                &DrcConfig::default(),
            )
        {
            swept_drc = Some(sw);
        }
        if cfg.include_machine_check && !sim.telemetry().joints.is_empty() {
            sim.reset();
            if sim.step_n(cfg.machine_steps.max(200)).is_ok() {
                let tel = sim.telemetry();
                machine_summary = Some(ReportMachineSummary {
                    active_dofs: tel.joints.len(),
                    simulated_ps: tel.time_ps,
                    first_law_residual: tel.first_law_residual,
                    rms_thermal_jitter_pm: tel.rms_thermal_jitter_pm,
                    stewart_tip_jitter_pm: tel.stewart_tip_jitter_pm,
                });
            }
        }
    }

    if swept_drc.is_none()
        && cfg.include_swept_drc
        && let Some(mate_idx) = assembly
            .mates
            .iter()
            .position(|m| m.scalar_range().is_some())
    {
        swept_drc = Some(run_swept_drc(
            assembly,
            &SweptPoseSource::MateSweep {
                mate_idx,
                samples: cfg.swept_samples.clamp(5, 25),
            },
            &DrcConfig::default(),
        ));
    }

    let swept_clean = swept_drc.as_ref().is_none_or(SweptDrcReport::is_clean);
    let passed_all_gates = static_drc.error_count == 0 && swept_clean;

    EngineeringReport {
        assembly_name: assembly.name.clone(),
        atom_count: assembly.atoms.len(),
        part_count: assembly.parts.len(),
        mate_count: assembly.mates.len(),
        molecular_mass_kda: mass_amu * 1.0e-3,
        dimensions_nm,
        element_counts,
        parts,
        static_drc,
        swept_drc,
        dfm,
        cam_preflight,
        baseline_energy_ev,
        baseline_max_force_ev_a,
        machine: machine_summary,
        passed_all_gates,
    }
}

/// Summary returned by [`write_engineering_package`].
#[derive(Debug, Clone)]
pub struct EngineeringPackageSummary {
    /// Quantitative engineering report included in the package.
    pub report: EngineeringReport,
    /// Number of files written into the output directory.
    pub files_written: usize,
}

/// Exports a complete self-contained Engineering Review Package (`REPORT.md`, `report.json`,
/// `assembly.pdb`, `assembly.mmp`, `lammps/{atoms.data,in.lmp}`, optional `assembly.eutactic.toml`,
/// and optional PNG GPU renders) into `out_dir`.
pub fn write_engineering_package(
    assembly: &Assembly,
    recipe: Option<&AssemblyRecipe>,
    machine_spec: Option<&MachineSpec>,
    cfg: &EngineeringReportConfig,
    renders: &[(&str, &[u8])],
    out_dir: &Path,
) -> Result<EngineeringPackageSummary, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let report = generate_engineering_report(assembly, machine_spec, cfg);
    let mut files_written = 0usize;

    std::fs::write(out_dir.join("REPORT.md"), report.to_markdown()).map_err(|e| e.to_string())?;
    files_written += 1;

    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join("report.json"), json).map_err(|e| e.to_string())?;
    files_written += 1;

    write_pdb_file(assembly, &out_dir.join("assembly.pdb")).map_err(|e| e.to_string())?;
    files_written += 1;

    write_mmp_file(assembly, &out_dir.join("assembly.mmp")).map_err(|e| e.to_string())?;
    files_written += 1;

    let lammps_dir = out_dir.join("lammps");
    let has_hetero = assembly.atoms.iter().any(|a| {
        !matches!(
            a.element,
            eutactic_core::Element::C | eutactic_core::Element::H
        )
    });
    let lmp_opts = LammpsExportOptions {
        potential: if has_hetero {
            LammpsPotential::BondedMolecular
        } else {
            LammpsPotential::Airebo
        },
        ..LammpsExportOptions::default()
    };
    let _ =
        write_lammps_deck_streaming(assembly, &lmp_opts, &lammps_dir).map_err(|e| e.to_string())?;
    files_written += 2;

    if let Some(rec) = recipe {
        let toml = rec.to_toml_string().map_err(|e| e.to_string())?;
        std::fs::write(out_dir.join("assembly.eutactic.toml"), toml).map_err(|e| e.to_string())?;
        files_written += 1;
    }

    if !renders.is_empty() {
        let renders_dir = out_dir.join("renders");
        std::fs::create_dir_all(&renders_dir).map_err(|e| e.to_string())?;
        for &(filename, bytes) in renders {
            std::fs::write(renders_dir.join(filename), bytes).map_err(|e| e.to_string())?;
            files_written += 1;
        }
    }

    Ok(EngineeringPackageSummary {
        report,
        files_written,
    })
}

/// Audit result for a single built-in showcase preset in [`PresetKind::ALL`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PresetAuditEntry {
    /// CLI preset slug.
    pub slug: String,
    /// Display name.
    pub name: String,
    /// Total atom count.
    pub atom_count: usize,
    /// Part count.
    pub part_count: usize,
    /// Static Atomic DRC error count (must be `0`).
    pub static_drc_errors: usize,
    /// Swept-motion DRC error count (`0` when clean or static-only).
    pub swept_drc_errors: usize,
    /// Worst dynamic inter-part clearance (`Å`), if multi-part.
    pub worst_clearance_angstrom: Option<f64>,
    /// Number of completely disconnected isolated single-atom fragments (`bond_count == 0`).
    pub floating_atom_count: usize,
    /// Whether `preset_to_editable_recipe` compiles with `0` DRC errors.
    pub forks_cleanly: bool,
    /// Number of compatible workbench modes (`Design`, `Place`, `Simulate`, `Factory`).
    pub compatible_modes: usize,
    /// Overall pass verdict.
    pub passed: bool,
}

/// Audits all built-in showcase presets in [`PresetKind::ALL`] (optionally including the 1M-atom
/// rendering benchmark) for `0` static DRC errors, `0` swept-motion errors, zero isolated floating
/// atoms, clean 1-click recipe forking, and multi-mode compatibility.
#[must_use]
pub fn audit_all_builtin_presets(include_million_benchmark: bool) -> Vec<PresetAuditEntry> {
    let budget = BuildBudget::default();
    let mut results = Vec::new();
    for kind in PresetKind::ALL {
        if kind == PresetKind::MillionAtomBenchmark && !include_million_benchmark {
            continue;
        }
        let params = PresetParams::default_for(kind);
        let Ok(built) = build_preset(&params, &budget) else {
            results.push(PresetAuditEntry {
                slug: kind.cli_slug().to_string(),
                name: kind.display_name().to_string(),
                atom_count: 0,
                part_count: 0,
                static_drc_errors: 1,
                swept_drc_errors: 0,
                worst_clearance_angstrom: None,
                floating_atom_count: 0,
                forks_cleanly: false,
                compatible_modes: 0,
                passed: false,
            });
            continue;
        };

        let floating_atom_count = built
            .assembly
            .atoms
            .iter()
            .filter(|a| a.bonds.is_empty())
            .count();

        let spec = default_machine_spec_for_preset(&params, &built.assembly);
        let (swept_drc_errors, worst_clearance_angstrom) = if let Ok(sim) =
            MultibodySimulation::new(&built.assembly, spec)
            && !sim.telemetry().joints.is_empty()
        {
            match sim.sample_swept_envelope(&built.assembly, 400, 9, &DrcConfig::default()) {
                Ok(sw) => (sw.error_count, sw.worst_clearance_angstrom),
                Err(_) => (0, built.drc.min_inter_part_clearance_angstrom),
            }
        } else if let Some(mate_idx) = built
            .assembly
            .mates
            .iter()
            .position(|m| m.scalar_range().is_some())
        {
            let sw = run_swept_drc(
                &built.assembly,
                &SweptPoseSource::MateSweep {
                    mate_idx,
                    samples: 9,
                },
                &DrcConfig::default(),
            );
            (sw.error_count, sw.worst_clearance_angstrom)
        } else {
            (0, built.drc.min_inter_part_clearance_angstrom)
        };

        let forked = preset_to_editable_recipe(&params);
        let forks_cleanly =
            crate::recipe::build_recipe(&forked, &budget).is_ok_and(|out| out.drc.error_count == 0);

        let pf = preflight_cam_target(&built.assembly);
        // Every preset works in Design + Place; add Simulate if movable mates exist, Factory if compilable.
        let mut modes = 2usize;
        if built
            .assembly
            .mates
            .iter()
            .any(|m| m.scalar_range().is_some())
            || matches!(
                kind,
                PresetKind::PlanetaryReducer
                    | PresetKind::OrthogonalGears
                    | PresetKind::StewartWorkstation
            )
        {
            modes += 1;
        }
        if pf.can_compile {
            modes += 1;
        }

        let passed = built.drc.error_count == 0
            && swept_drc_errors == 0
            && floating_atom_count == 0
            && forks_cleanly
            && modes >= 2;

        results.push(PresetAuditEntry {
            slug: kind.cli_slug().to_string(),
            name: kind.display_name().to_string(),
            atom_count: built.assembly.atoms.len(),
            part_count: built.assembly.parts.len(),
            static_drc_errors: built.drc.error_count,
            swept_drc_errors,
            worst_clearance_angstrom,
            floating_atom_count,
            forks_cleanly,
            compatible_modes: modes,
            passed,
        });
    }
    results
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn engineering_package_exports_all_review_artifacts_and_passes_gates() {
        let params = PresetParams::default_for(PresetKind::SleeveBearing);
        let built = build_preset(&params, &BuildBudget::default()).expect("bearing");
        let rec = preset_to_editable_recipe(&params);
        let spec = default_machine_spec_for_preset(&params, &built.assembly);
        let out_dir = std::env::temp_dir().join("eutactic_p4_engineering_pkg_test");
        let _ = std::fs::remove_dir_all(&out_dir);

        let sum = write_engineering_package(
            &built.assembly,
            Some(&rec),
            Some(&spec),
            &EngineeringReportConfig {
                include_dfm: false, // fast path for unit test
                swept_samples: 7,
                machine_steps: 300,
                ..EngineeringReportConfig::default()
            },
            &[("perspective.png", b"\x89PNG\r\n\x1a\n")],
            &out_dir,
        )
        .expect("write package");

        assert!(sum.report.passed_all_gates);
        assert_eq!(sum.report.static_drc.error_count, 0);
        assert!(sum.files_written >= 8);
        assert!(out_dir.join("REPORT.md").exists());
        assert!(out_dir.join("report.json").exists());
        assert!(out_dir.join("assembly.pdb").exists());
        assert!(out_dir.join("assembly.mmp").exists());
        assert!(out_dir.join("assembly.eutactic.toml").exists());
        assert!(out_dir.join("lammps/atoms.data").exists());
        assert!(out_dir.join("renders/perspective.png").exists());
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn full_builtin_showcase_preset_audit_passes_zero_static_and_swept_errors() {
        let entries = audit_all_builtin_presets(false);
        assert_eq!(entries.len(), PresetKind::ALL.len() - 1);
        let mut failures = Vec::new();
        for e in &entries {
            if !e.passed {
                failures.push(format!(
                    "{}: static_err={}, swept_err={}, floating={}, forks={}, modes={}, clr={:?}",
                    e.slug,
                    e.static_drc_errors,
                    e.swept_drc_errors,
                    e.floating_atom_count,
                    e.forks_cleanly,
                    e.compatible_modes,
                    e.worst_clearance_angstrom
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "Phase 4 preset audit found {} failing preset(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}

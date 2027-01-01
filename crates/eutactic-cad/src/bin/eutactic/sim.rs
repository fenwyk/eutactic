//! Physics simulation, relaxation, PMF, steric calibration, stiffness, trajectory, and multibody machine subcommands.

use std::path::PathBuf;
use std::process::ExitCode;

use eutactic_cad::{
    AssemblyRecipe, BuildOutput, PlanetaryReducerParams, PresetKind, PresetParams, ProjectBundle,
    StewartPlatformParams, StewartWorkstationParams, build_preset, build_recipe,
    build_stewart_platform, compile_recipe_machine_for_assembly, default_machine_spec_for_preset,
    generate_stewart_pick_and_place_trajectory,
};
use eutactic_core::{
    AtomFlags, BuildBudget, DrcConfig, ImportOptions, KinematicMate, PassivationStats,
    import_structure_str, run_drc,
};
use eutactic_phys::{
    FireConfig, FireWarmStartModel, ForceFieldTopology, LangevinConfig, MachineSpec, MdDrive,
    MdDriveKind, MultibodySimulation, StericCalibrationConfig, StiffnessProbeConfig,
    calibrate_steric_cell, calibrate_steric_cell_with_delta, compute_mate_pmf,
    compute_mate_pmf_with_delta, compute_part_stiffness_6x6, compute_part_stiffness_6x6_with_delta,
    export_extxyz, md_drives_from_assembly_mates_with_options, measure_part_com_drift_a,
    measure_part_rotation_deg, parse_trajectory_bytes_auto, relax_fire_cpu,
    relax_fire_cpu_with_delta, relax_fire_cpu_with_delta_and_warmstart,
    relax_fire_cpu_with_warmstart, run_langevin_md_cpu, run_langevin_md_cpu_with_delta,
};

use crate::args::{CliArgs, CliAssemblySource, load_cli_delta_potential, parse_set_overrides};

pub(crate) fn run_relax(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let steps = match cli.usize_or("--steps", 180) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let no_warmstart = cli.bool_flag("--no-warmstart");
    let warmstart_opt = match cli.value("--warmstart") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let delta_spec = match cli.value("--delta-potential") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_xyz = match cli.value("--out") {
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

    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
    let warmstart_spec = if no_warmstart {
        "off"
    } else {
        warmstart_opt.unwrap_or("bundled")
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
    let res = if let Some(pot_spec) = delta_spec {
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
    if let Some(out_xyz) = out_xyz {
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
    if as_json {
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

pub(crate) fn run_pmf(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let samples = match cli.usize_or("--samples", 19) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let relax_steps = match cli.usize_or("--relax-steps", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mate_idx = match cli.usize_or("--mate", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let delta_spec = match cli.value("--delta-potential") {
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

    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let curve_opt = if let Some(pot_spec) = delta_spec {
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
    if as_json {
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

pub(crate) fn run_calibrate_steric(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let samples = match cli.usize_or("--samples", 25) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let relax_steps = match cli.usize_or("--relax-steps", 20) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mate_idx = match cli.usize_or("--mate", 0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let drag_default = if cli.bool_flag("--measure-drag") {
        300
    } else {
        0
    };
    let empirical_drag_steps = match cli.usize_or("--drag-steps", drag_default) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_path = match cli.value("--out") {
        Ok(v) => PathBuf::from(v.unwrap_or("./calibrated.json")),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let csv_path = match cli.value("--csv") {
        Ok(v) => v.map(PathBuf::from),
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let cell_opt = match cli.value("--cell") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let delta_spec = match cli.value("--delta-potential") {
        Ok(v) => v,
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

    let (out, cal_slug) = if source.recipe_path.is_some() {
        let built = match source.build() {
            Ok(o) => o,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        (built, "recipe".to_string())
    } else {
        let slug = cell_opt
            .or(source.preset_slug.as_deref())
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

    let report = if let Some(pot_spec) = delta_spec {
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

pub(crate) fn run_md(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let temp_k = match cli.f64_or("--temp", 300.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let steps = match cli.usize_or("--steps", 300) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let dt_fs = match cli.f64_or("--dt", 0.5) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let damp_fs = match cli.f64_or("--damp", 100.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let drive_mates = cli.bool_flag("--drive-mates");
    let period_ps = match cli.optional_f64("--period-ps") {
        Ok(Some(v)) if v > 0.0 => Some(v),
        Ok(Some(v)) => {
            eprintln!("Invalid --period-ps '{v}' (expected positive number).");
            return ExitCode::from(2);
        }
        Ok(None) => None,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let omega_opt = match cli.optional_f64("--omega") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let omega_rad_ps = match period_ps {
        Some(p) => std::f64::consts::TAU / p,
        None => omega_opt.unwrap_or(std::f64::consts::TAU / 48.0),
    };
    let hub_fraction = match cli.optional_f64("--hub-fraction") {
        Ok(Some(v)) if v > 0.0 && v <= 1.0 => Some(v),
        Ok(Some(v)) => {
            eprintln!("Invalid --hub-fraction '{v}' (expected value in (0, 1]).");
            return ExitCode::from(2);
        }
        Ok(None) => None,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let torque_ev = match cli.optional_f64("--torque") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let max_frames = match cli.usize_or("--max-frames", 48) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let delta_spec = match cli.value("--delta-potential") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let out_traj_opt = match cli.value("--out") {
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

    let out = match source.build() {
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
    let res = if let Some(pot_spec) = delta_spec {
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

    if let Some(out_traj) = out_traj_opt {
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

    if as_json {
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

pub(crate) fn run_stiffness(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let relax_steps = match cli.usize_or("--relax-steps", 25) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let temp_k = match cli.f64_or("--temp", 300.0) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let part_opt = match cli.optional_u16("--part") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let delta_spec = match cli.value("--delta-potential") {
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

    let out = match source.build() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
    };
    let target_part = part_opt
        .or_else(|| out.assembly.mates.first().map(|m| m.part_id()))
        .or_else(|| out.assembly.parts.last().map(|p| p.id))
        .unwrap_or(0);

    let cfg = StiffnessProbeConfig {
        relax_steps,
        temp_k,
        ..StiffnessProbeConfig::default()
    };
    let rep = if let Some(pot_spec) = delta_spec {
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

    if as_json {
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

pub(crate) fn run_inspect_trajectory(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let path = match cli.value("--input") {
        Ok(Some(p)) => p,
        Ok(None) => {
            eprintln!("Missing --input <path>.");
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
    if as_json {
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

pub(crate) fn run_stewart_report(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let full_20nm = cli.bool_flag("--full-20nm");
    let as_json = cli.bool_flag("--json");
    if let Err(err) = cli.finish() {
        eprintln!("{err}");
        return ExitCode::from(2);
    }
    let params = if full_20nm {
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
    let sweep_max_jitter = if full_20nm {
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

    if as_json {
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

pub(crate) fn run_machine_cli(args: &[String]) -> ExitCode {
    let mut cli = CliArgs::new(args);
    let preset_slug = match cli.value("--preset") {
        Ok(v) => v.unwrap_or("planetary-reducer").to_string(),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let recipe_path = match cli.value("--recipe") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let project_path = match cli.value("--project") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let input_path = match cli.value("--input") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let revolute_part = match cli.optional_u16("--revolute-part") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let overrides = match parse_set_overrides(&mut cli) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let full_scale = cli.bool_flag("--full-scale");
    let steps = match cli.usize_or("--steps", 2_000) {
        Ok(v) if v > 0 => v,
        Ok(v) => {
            eprintln!("Invalid --steps '{v}' (must be > 0).");
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let dt_fs_override = match cli.optional_f64("--dt-fs") {
        Ok(Some(v)) if v > 0.0 => Some(v),
        Ok(Some(v)) => {
            eprintln!("Invalid --dt-fs '{v}' (must be > 0).");
            return ExitCode::from(2);
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let temp_override = match cli.optional_f64("--temp") {
        Ok(Some(v)) if v >= 0.0 => Some(v),
        Ok(Some(v)) => {
            eprintln!("Invalid --temp '{v}' (must be >= 0).");
            return ExitCode::from(2);
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let drive_scale = match cli.f64_or("--drive-scale", 1.0) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let physics_override = match cli.value("--physics") {
        Ok(Some(raw)) => match raw.to_ascii_lowercase().as_str() {
            "atomic" | "atomic_contact" => Some(eutactic_phys::MachinePhysicsMode::AtomicContact),
            "idealized" | "kinematic" | "idealized_kinematic" => {
                Some(eutactic_phys::MachinePhysicsMode::IdealizedKinematic)
            }
            other => {
                eprintln!("Invalid --physics '{other}'; expected 'atomic' or 'idealized'.");
                return ExitCode::from(2);
            }
        },
        Ok(None) => None,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let free_6dof = cli.bool_flag("--free-6dof");
    let calibrate_compliance = cli.bool_flag("--calibrate-compliance");
    let modal_elastic = cli.bool_flag("--modal-elastic");
    let check_envelope = cli.bool_flag("--check-envelope");
    let envelope_samples = match cli.usize_or("--envelope-samples", 16) {
        Ok(v) if v >= 2 => v,
        Ok(v) => {
            eprintln!("Invalid --envelope-samples '{v}' (need >= 2).");
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let no_polar_charges = cli.bool_flag("--no-polar-charges");
    let charges_opt = match cli.value("--charges") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let as_json = cli.bool_flag("--json");
    if let Err(e) = cli.finish() {
        eprintln!("{e}");
        return ExitCode::from(2);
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

    let (charge_mode, custom_polar_model) = if no_polar_charges {
        (eutactic_phys::PartialChargeMode::Gasteiger, None)
    } else if let Some(val) = charges_opt {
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

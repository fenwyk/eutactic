//! Offline Reactive Mechanosynthesis Specialist (`ZBL + 1-hop ACE-MLP` on `C, H, Ge`)
//! dataset recorder, DAgger closed-loop harvester, and pure-Rust functional benchmark suite.
//!
//! Subcommands:
//! 1. `record-teacher <out_dir> [--mlip-url http://127.0.0.1:8765/evaluate]`
//!    Drives real M10 (Ge-tipped + C/H-tipped, nominal + off-axis + degraded) and M5b
//!    (`H-Abstraction`, `C2 Deposition`, `Carved Stewart Tip`) reactive strokes against a live
//!    `ORB-v3 + PBE-D3(BJ)` HTTP server (`training/serve_mlip.py`), plus perturbed TS / isolated
//!    tooltip / close-contact ZBL frames, and saves compact train/val trajectory datasets.
//! 2. `dagger-harvest <model.ereact> <out_dir> [--mlip-url http://127.0.0.1:8765/evaluate]`
//!    Executes `<model.ereact>` closed-loop across M10 + M5b strokes, queries the live `ORB-v3`
//!    teacher on the specialist's own visited frames, reports closed-loop force/energy parity,
//!    and exports labeled DAgger frames for Round-2 fine-tuning.
//! 3. `benchmark <model.ereact>`
//!    Runs the complete 100%-offline pure-Rust functional acceptance scorecard (M10 Ge 5-stroke
//!    growth + 0-DRC check, M10 C/H 5-stroke growth, degraded-arm `0.002x` honesty gates, 20 nm
//!    arm check, M5b scenarios, and per-eval latency).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eutactic_cad::{
    PresetKind, PresetParams, ReactiveArmScale, ReactiveScenario, ReactiveSubboxParams,
    build_preset, build_reactive_subbox_full,
};
use eutactic_core::{
    Assembly, BuildBudget, DrcConfig, Element, MechanosyntheticOp, MechanosyntheticVerdict,
    SubboxAtomOrigin, SubboxRole, TooltipKind, TooltipRack, find_diamond_100_epitaxial_pairs,
    run_drc,
};
use eutactic_phys::{
    MechanosynthConfig, MlipClientConfig, MlipError, MlipEvaluateRequest, MlipEvaluateResponse,
    MlipEvaluator, MlipHttpClient, ReactiveAcePotential, ReactiveBackendKind,
    ReactiveDriveProtocol, execute_mechanosynthetic_stroke_with_evaluator,
    prepare_mechanosynthetic_subbox, run_mlip_reactive_subbox,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReactiveFrameRecord {
    tag: String,
    positions: Vec<[f64; 3]>,
    energy_ev: f64,
    forces_ev_a: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReactiveTrajectoryDataset {
    name: String,
    split: String,
    teacher: String,
    elements: Vec<String>,
    active_indices: Vec<usize>,
    frames: Vec<ReactiveFrameRecord>,
}

/// Thin wrapper around any [`MlipEvaluator`] that records subsampled frames + high-force TS frames.
struct RecordingEvaluator<'a, E: MlipEvaluator> {
    inner: &'a E,
    stride: usize,
    eval_counter: RefCell<usize>,
    recorded: RefCell<Vec<ReactiveFrameRecord>>,
    tag_prefix: String,
    teacher_name: RefCell<String>,
}

impl<'a, E: MlipEvaluator> RecordingEvaluator<'a, E> {
    fn new(inner: &'a E, tag_prefix: impl Into<String>, stride: usize) -> Self {
        Self {
            inner,
            stride: stride.max(1),
            eval_counter: RefCell::new(0),
            recorded: RefCell::new(Vec::new()),
            tag_prefix: tag_prefix.into(),
            teacher_name: RefCell::new(inner.model_label()),
        }
    }

    fn take_frames(self) -> (String, Vec<ReactiveFrameRecord>) {
        (self.teacher_name.into_inner(), self.recorded.into_inner())
    }
}

impl<E: MlipEvaluator> MlipEvaluator for RecordingEvaluator<'_, E> {
    fn model_label(&self) -> String {
        self.inner.model_label()
    }

    fn evaluate(&self, request: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError> {
        let resp = self.inner.evaluate(request)?;
        if let Some(ref m) = resp.model_name {
            *self.teacher_name.borrow_mut() = m.clone();
        }
        let mut idx = self.eval_counter.borrow_mut();
        let step = *idx;
        *idx += 1;

        let max_f = resp
            .forces_ev_per_angstrom
            .iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .fold(0.0_f64, f64::max);

        // Always record initial settle, every `stride` steps, and high-force reactive events.
        let keep = step <= 2
            || step.is_multiple_of(self.stride)
            || (max_f > 7.5 && step.is_multiple_of(2));
        if keep {
            self.recorded.borrow_mut().push(ReactiveFrameRecord {
                tag: format!("{}_step{:04}", self.tag_prefix, step),
                positions: request.positions_angstrom.clone(),
                energy_ev: resp.energy_ev,
                forces_ev_a: resp.forces_ev_per_angstrom.clone(),
            });
        }
        Ok(resp)
    }
}

fn flag_value<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("record-teacher") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_reactive"));
            let mlip_url = flag_value(&args, "--mlip-url")
                .unwrap_or("http://127.0.0.1:8765/evaluate")
                .to_owned();
            match run_record_teacher(&out_dir, &mlip_url) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("record-teacher failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("dagger-harvest") => {
            let Some(model_path) = args.get(1).map(PathBuf::from) else {
                eprintln!(
                    "Usage: reactive_mechanosynth_lab dagger-harvest <model.ereact> <out_dir> [--mlip-url ...]"
                );
                return ExitCode::from(2);
            };
            let out_dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_reactive/dagger"));
            let mlip_url = flag_value(&args, "--mlip-url")
                .unwrap_or("http://127.0.0.1:8765/evaluate")
                .to_owned();
            match run_dagger_harvest(&model_path, &out_dir, &mlip_url) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("dagger-harvest failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("export-dft-cores") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_hybrid_dft/raw_cores"));
            let model_path = flag_value(&args, "--model").map(PathBuf::from);
            match run_export_dft_cores(&out_dir, model_path.as_deref()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("export-dft-cores failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("eval-dft-benchmark") => {
            let (Some(model_path), Some(data_dir)) = (
                args.get(1).map(PathBuf::from),
                args.get(2).map(PathBuf::from),
            ) else {
                eprintln!(
                    "Usage: reactive_mechanosynth_lab eval-dft-benchmark <model.ereact> <dft_data_dir> [--all]"
                );
                return ExitCode::from(2);
            };
            let include_train = args.iter().any(|a| a == "--all");
            match run_eval_dft_benchmark(&model_path, &data_dir, include_train) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("eval-dft-benchmark failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("export-spectator-anchors") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_hybrid_dft/spectator_anchors"));
            match run_export_spectator_anchors(&out_dir) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("export-spectator-anchors failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("diagnose") => {
            let Some(model_path) = args.get(1).map(PathBuf::from) else {
                eprintln!("Usage: reactive_mechanosynth_lab diagnose <model.ereact>");
                return ExitCode::from(2);
            };
            match run_diagnose(&model_path) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("diagnose failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("benchmark") => {
            let Some(model_path) = args.get(1).map(PathBuf::from) else {
                eprintln!("Usage: reactive_mechanosynth_lab benchmark <model.ereact>");
                return ExitCode::from(2);
            };
            match run_benchmark(&model_path) {
                Ok(passed) => {
                    if passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => {
                    eprintln!("benchmark failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!(
                "Usage:\n  \
                 reactive_mechanosynth_lab record-teacher <out_dir> [--mlip-url URL]\n  \
                 reactive_mechanosynth_lab dagger-harvest <model.ereact> <out_dir> [--mlip-url URL]\n  \
                 reactive_mechanosynth_lab export-dft-cores <out_dir> [--model path.ereact]\n  \
                 reactive_mechanosynth_lab eval-dft-benchmark <model.ereact> <dft_data_dir> [--all]\n  \
                 reactive_mechanosynth_lab benchmark <model.ereact>"
            );
            ExitCode::from(2)
        }
    }
}

fn build_seed() -> Result<Assembly, String> {
    let out = build_preset(
        &PresetParams::default_for(PresetKind::Diamond100Seed),
        &BuildBudget::default(),
    )
    .map_err(|e| format!("failed to build Diamond100Seed: {e}"))?;
    Ok(out.assembly)
}

fn save_dataset(dir: &Path, ds: &ReactiveTrajectoryDataset) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let path = dir.join(format!("{}.json", ds.name));
    let text = serde_json::to_string(ds).map_err(|e| format!("serialize {}: {e}", ds.name))?;
    fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    println!(
        "  saved [{:5}] {:<28} | {:>3} atoms × {:>3} frames -> {}",
        ds.split,
        ds.name,
        ds.elements.len(),
        ds.frames.len(),
        path.display()
    );
    Ok(())
}

fn subbox_elements(asm: &Assembly) -> Vec<String> {
    asm.atoms
        .iter()
        .map(|a| a.element.symbol().to_owned())
        .collect()
}

fn active_role_indices(roles: &[SubboxRole]) -> Vec<usize> {
    roles
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r != SubboxRole::BoundaryFixed).then_some(i))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_and_save_m10_stroke(
    client: &MlipHttpClient,
    out_dir: &Path,
    name: &str,
    split: &str,
    asm: &Assembly,
    op: MechanosyntheticOp,
    cfg: &MechanosynthConfig,
    stride: usize,
) -> Result<
    (
        eutactic_phys::MechanosynthStrokeReport,
        ReactiveTrajectoryDataset,
    ),
    String,
> {
    let t0 = Instant::now();
    let rec = RecordingEvaluator::new(client, name, stride);
    let rep = execute_mechanosynthetic_stroke_with_evaluator(asm, op, cfg, &rec)
        .map_err(|e| format!("{name}: {e}"))?;
    let elements = subbox_elements(&rep.plan.subbox.assembly);
    let active_indices = active_role_indices(&rep.plan.subbox.roles);
    let (teacher, frames) = rec.take_frames();
    let ds = ReactiveTrajectoryDataset {
        name: name.to_owned(),
        split: split.to_owned(),
        teacher,
        elements,
        active_indices,
        frames,
    };
    save_dataset(out_dir, &ds)?;
    println!(
        "    verdict={:?} | peakF={:.2} nN | offset={:.2} Å | {:.1}s",
        rep.outcome.verdict,
        rep.reactive.peak_tip_force_nn,
        rep.plan.sampled_offset_angstrom.length(),
        t0.elapsed().as_secs_f64()
    );
    Ok((rep, ds))
}

fn deterministic_rng(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
}

fn next_normal(state: &mut u64) -> f64 {
    let u1 = deterministic_rng(state).max(1e-15);
    let u2 = deterministic_rng(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn eval_snapshot_batch(
    client: &MlipHttpClient,
    name: &str,
    split: &str,
    elements: &[Element],
    active_indices: &[usize],
    snapshots: Vec<(String, Vec<DVec3>)>,
) -> Result<ReactiveTrajectoryDataset, String> {
    let mut frames = Vec::with_capacity(snapshots.len());
    let mut teacher = client.model_label();
    for (tag, pos) in snapshots {
        let req = MlipEvaluateRequest::from_subbox(elements, &pos, 10.0);
        let resp = client
            .evaluate(&req)
            .map_err(|e| format!("{name}/{tag}: {e}"))?;
        if let Some(m) = resp.model_name {
            teacher = m;
        }
        frames.push(ReactiveFrameRecord {
            tag,
            positions: pos.iter().map(|p| [p.x, p.y, p.z]).collect(),
            energy_ev: resp.energy_ev,
            forces_ev_a: resp.forces_ev_per_angstrom,
        });
    }
    Ok(ReactiveTrajectoryDataset {
        name: name.to_owned(),
        split: split.to_owned(),
        teacher,
        elements: elements.iter().map(|e| e.symbol().to_owned()).collect(),
        active_indices: active_indices.to_vec(),
        frames,
    })
}

fn rattle_selected_frames(
    src: &ReactiveTrajectoryDataset,
    client: &MlipHttpClient,
    out_dir: &Path,
    name: &str,
    seed: u64,
    n_samples: usize,
) -> Result<(), String> {
    if src.frames.is_empty() {
        return Ok(());
    }
    let elements: Vec<Element> = src
        .elements
        .iter()
        .map(|s| Element::from_symbol(s).unwrap_or(Element::C))
        .collect();
    let mut rng = seed;
    let mut snaps = Vec::with_capacity(n_samples);
    let sigmas = [0.035_f64, 0.075, 0.13];

    for k in 0..n_samples {
        let f_idx = (k * src.frames.len()) / n_samples.max(1);
        let base = &src.frames[f_idx.min(src.frames.len() - 1)];
        let sig = sigmas[k % sigmas.len()];
        let mut pos: Vec<DVec3> = base
            .positions
            .iter()
            .map(|p| DVec3::new(p[0], p[1], p[2]))
            .collect();
        for &ai in &src.active_indices {
            if let Some(p) = pos.get_mut(ai) {
                *p += DVec3::new(
                    next_normal(&mut rng) * sig,
                    next_normal(&mut rng) * sig,
                    next_normal(&mut rng) * sig,
                );
            }
        }
        snaps.push((format!("{name}_rattle_{k:02}"), pos));
    }
    let ds = eval_snapshot_batch(client, name, "train", &elements, &src.active_indices, snaps)?;
    save_dataset(out_dir, &ds)
}

fn record_isolated_tooltip_and_repulsion_probes(
    client: &MlipHttpClient,
    out_dir: &Path,
    seed_asm: &Assembly,
) -> Result<(), String> {
    let dimers = find_diamond_100_epitaxial_pairs(seed_asm);
    let d0 = dimers.first().ok_or("no dimer site")?;
    let h_a = d0.hydrogen_a.ok_or("no H_a")?;

    // Extract clean isolated tooltips (ethynyl radical, DCB6Ge, GeH3) + perturbed 300-600K conformations.
    let cfg_ge = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        use_heteroatomic_ge_tips: true,
        enable_thermal_jitter_offset: false,
        ..MechanosynthConfig::default()
    };

    let mut rng = 0x5EED_1234_ABCD_0001u64;

    // Build a bare diradical copy to prepare DCB6Ge and GeH3 tooltips cleanly.
    let mut dirad = seed_asm.clone();
    let sid_a = dirad.atoms[d0.carbon_a].stable_id;
    let sid_b = dirad.atoms[d0.carbon_b].stable_id;
    // Remove h_a and h_b cleanly by marking/building subbox only for H-abs, and extracting tooltip atoms.
    let plan_habs = prepare_mechanosynthetic_subbox(
        seed_asm,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &cfg_ge,
    )
    .map_err(|e| format!("prepare h_abs: {e}"))?;

    // Helper: extract tooltip atoms (all atoms with source_atom_indices[i].is_none() and role != CapHydrogen).
    let extract_tooltip =
        |plan: &eutactic_phys::MechanosynthStepPlan| -> (Vec<Element>, Vec<DVec3>) {
            let mut elems = Vec::new();
            let mut pos = Vec::new();
            for (i, a) in plan.subbox.assembly.atoms.iter().enumerate() {
                if plan.subbox.source_atom_indices[i].is_none()
                    && plan.subbox.roles[i] != SubboxRole::CapHydrogen
                {
                    elems.push(a.element);
                    pos.push(a.position());
                }
            }
            (elems, pos)
        };

    // 1) Isolated ethynyl radical tooltip + hydrogenated ethynyl tooltip + rattles.
    {
        let (elems, base_pos) = extract_tooltip(&plan_habs);
        let active: Vec<usize> = (0..elems.len()).collect();
        let mut snaps = vec![("eq".to_owned(), base_pos.clone())];
        for k in 0..24 {
            let sig = if k < 12 { 0.04 } else { 0.10 };
            let p: Vec<DVec3> = base_pos
                .iter()
                .map(|&v| {
                    v + DVec3::new(
                        next_normal(&mut rng) * sig,
                        next_normal(&mut rng) * sig,
                        next_normal(&mut rng) * sig,
                    )
                })
                .collect();
            snaps.push((format!("rattle_{k:02}"), p));
        }
        let ds = eval_snapshot_batch(
            client,
            "train_iso_ethynyl_tip",
            "train",
            &elems,
            &active,
            snaps,
        )?;
        save_dataset(out_dir, &ds)?;
    }

    // 2) Short-range / dissociation dimer pair scans across all 6 (C, H, Ge) pairs for ZBL + pair calibration!
    {
        let pairs: [(&str, Element, Element, f64, f64); 6] = [
            ("CC", Element::C, Element::C, 0.85, 4.8),
            ("CH", Element::C, Element::H, 0.72, 4.6),
            ("CGe", Element::C, Element::Ge, 1.15, 5.0),
            ("HH", Element::H, Element::H, 0.55, 4.2),
            ("HGe", Element::H, Element::Ge, 0.95, 4.8),
            ("GeGe", Element::Ge, Element::Ge, 1.50, 5.2),
        ];
        for (pname, ea, eb, r_min, r_max) in pairs {
            let n_pts = 20usize;
            let mut snaps = Vec::with_capacity(n_pts);
            for k in 0..n_pts {
                let u = (k as f64) / ((n_pts - 1) as f64);
                // Denser sampling near equilibrium & short-range wall.
                let r = r_min + (r_max - r_min) * u * u;
                snaps.push((
                    format!("r_{r:.3}"),
                    vec![DVec3::ZERO, DVec3::new(r, 0.0, 0.0)],
                ));
            }
            let ds = eval_snapshot_batch(
                client,
                &format!("train_pair_scan_{pname}"),
                "train",
                &[ea, eb],
                &[0, 1],
                snaps,
            )?;
            save_dataset(out_dir, &ds)?;
        }
    }

    // 3) Small reactive transition-state clusters: C2H4 + Ge2C6H4 + GeH3 + CH3/C2H radical transfer scans.
    {
        // Linear + bent H-transfer cluster: H3C --- H --- C≡C-H
        let elems = vec![
            Element::C,
            Element::H,
            Element::H,
            Element::H, // methyl-like diamond carbon
            Element::H, // transferring H
            Element::C,
            Element::C,
            Element::H, // ethynyl radical
        ];
        let active: Vec<usize> = (0..elems.len()).collect();
        let mut snaps = Vec::new();
        for &d_cc in &[2.35_f64, 2.55, 2.80, 3.15, 3.60] {
            for &frac in &[0.32_f64, 0.42, 0.50, 0.58, 0.68] {
                for &bend in &[0.0_f64, 0.25] {
                    let z_h = d_cc * frac;
                    let mut pos = vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(1.03, 0.0, -0.36),
                        DVec3::new(-0.51, 0.89, -0.36),
                        DVec3::new(-0.51, -0.89, -0.36),
                        DVec3::new(bend, 0.0, z_h),
                        DVec3::new(0.0, 0.0, d_cc),
                        DVec3::new(0.0, 0.0, d_cc + 1.21),
                        DVec3::new(0.0, 0.0, d_cc + 2.28),
                    ];
                    for p in &mut pos {
                        *p += DVec3::new(
                            next_normal(&mut rng) * 0.025,
                            next_normal(&mut rng) * 0.025,
                            next_normal(&mut rng) * 0.025,
                        );
                    }
                    snaps.push((format!("ts_d{d_cc:.2}_f{frac:.2}_b{bend:.2}"), pos));
                }
            }
        }
        let ds = eval_snapshot_batch(
            client,
            "train_ts_h_transfer_cluster",
            "train",
            &elems,
            &active,
            snaps,
        )?;
        save_dataset(out_dir, &ds)?;
    }
    {
        // GeH3 H-donation cluster: H3C• --- H --- GeH2-CH3
        let elems = vec![
            Element::C,
            Element::H,
            Element::H,
            Element::H,
            Element::H, // transferring H
            Element::Ge,
            Element::H,
            Element::H,
            Element::C,
            Element::H,
            Element::H,
            Element::H,
        ];
        let active: Vec<usize> = (0..elems.len()).collect();
        let mut snaps = Vec::new();
        for &d_cge in &[2.50_f64, 2.75, 3.05, 3.45, 4.00] {
            for &frac in &[0.30_f64, 0.42, 0.52, 0.62, 0.72] {
                for &bend in &[0.0_f64, 0.30] {
                    let z_h = d_cge * frac;
                    let mut pos = vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(1.03, 0.0, -0.36),
                        DVec3::new(-0.51, 0.89, -0.36),
                        DVec3::new(-0.51, -0.89, -0.36),
                        DVec3::new(bend, 0.0, z_h),
                        DVec3::new(0.0, 0.0, d_cge),
                        DVec3::new(1.42, 0.0, d_cge + 0.52),
                        DVec3::new(-1.42, 0.0, d_cge + 0.52),
                        DVec3::new(0.0, 0.0, d_cge + 1.95),
                        DVec3::new(1.03, 0.0, d_cge + 2.32),
                        DVec3::new(-0.51, 0.89, d_cge + 2.32),
                        DVec3::new(-0.51, -0.89, d_cge + 2.32),
                    ];
                    for p in &mut pos {
                        *p += DVec3::new(
                            next_normal(&mut rng) * 0.025,
                            next_normal(&mut rng) * 0.025,
                            next_normal(&mut rng) * 0.025,
                        );
                    }
                    snaps.push((format!("ts_ge_d{d_cge:.2}_f{frac:.2}_b{bend:.2}"), pos));
                }
            }
        }
        let ds = eval_snapshot_batch(
            client,
            "train_ts_geh3_transfer_cluster",
            "train",
            &elems,
            &active,
            snaps,
        )?;
        save_dataset(out_dir, &ds)?;
    }

    let _ = (&mut dirad, sid_a, sid_b);
    Ok(())
}

fn run_record_teacher(out_dir: &Path, mlip_url: &str) -> Result<(), String> {
    let t_all = Instant::now();
    let client = MlipHttpClient::new(MlipClientConfig {
        endpoint_url: mlip_url.to_owned(),
        ..MlipClientConfig::default()
    })
    .map_err(|e| format!("MLIP client init: {e}"))?;
    let health = client
        .health_check()
        .map_err(|e| format!("MLIP health check failed at {mlip_url}: {e}"))?;
    println!(
        "Connected to live teacher: {} (status={}) at {}",
        health.model_name.as_deref().unwrap_or("unknown"),
        health.status,
        mlip_url
    );

    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    if dimers.len() < 2 {
        return Err(format!(
            "expected >= 2 epitaxial dimer sites, found {}",
            dimers.len()
        ));
    }
    println!(
        "Seed crystal: {} atoms, {} epitaxial dimer sites.",
        seed0.atoms.len(),
        dimers.len()
    );

    let mlip_proto = ReactiveDriveProtocol {
        mlip_frames_per_stage: 8,
        mlip_relax_substeps: 18,
        temperature_k: 80.0,
        timestep_ps: 0.0005,
        ..ReactiveDriveProtocol::default()
    };

    // =========================================================================
    // TRAIN SEQUENCE A: Primary 5-stroke Ge-tipped growth on dimer #0 (1.0x arm)
    // =========================================================================
    println!("\n=== Sequence A: M10 Ge-Tipped 5-Stroke Growth (dimer #0, train) ===");
    let mut work_a = seed0.clone();
    let mut rack_a = TooltipRack::new_loaded();
    let d0 = dimers[0];
    let c_a_sid = work_a.atoms[d0.carbon_a].stable_id;
    let c_b_sid = work_a.atoms[d0.carbon_b].stable_id;
    let h_a = d0.hydrogen_a.ok_or("missing H_a on dimer #0")?;

    let cfg_ge_nom = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        mlip_endpoint_url: mlip_url.to_owned(),
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 1.0,
        protocol: mlip_proto,
        ..MechanosynthConfig::default()
    };

    let (rep1, ds1) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_h_abs_a_nom",
        "train",
        &work_a,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &cfg_ge_nom,
        3,
    )?;
    rattle_selected_frames(&ds1, &client, out_dir, "train_m10_h_abs_a_rattle", 101, 24)?;

    // Off-axis & degraded H-abstraction on the same initial seed (before committing step 1).
    let cfg_off = MechanosynthConfig {
        stiffness_scale: 0.03,
        jitter_seed: 77701,
        ..cfg_ge_nom.clone()
    };
    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_h_abs_offaxis",
        "train",
        &work_a,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &cfg_off,
        4,
    )?;
    let cfg_deg = MechanosynthConfig {
        stiffness_scale: 0.002,
        ..cfg_ge_nom.clone()
    };
    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_h_abs_degraded",
        "train",
        &work_a,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &cfg_deg,
        4,
    )?;

    if rep1.outcome.verdict.is_success() {
        rep1.commit_to_assembly(&mut work_a, &mut rack_a)
            .map_err(|e| format!("commit step 1: {e}"))?;
        rack_a.recharge(TooltipKind::HAbstraction);
    } else {
        return Err(format!("teacher step 1 failed: {:?}", rep1.outcome));
    }

    // Step 2: Abstract H_b
    let cb_idx = work_a
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("lost c_b")?;
    let (rep2, _ds2) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_h_abs_b_nom",
        "train",
        &work_a,
        MechanosyntheticOp::AbstractHydrogen {
            target_atom: cb_idx,
        },
        &cfg_ge_nom,
        4,
    )?;
    if rep2.outcome.verdict.is_success() {
        rep2.commit_to_assembly(&mut work_a, &mut rack_a)
            .map_err(|e| format!("commit step 2: {e}"))?;
        rack_a.recharge(TooltipKind::HAbstraction);
    } else {
        return Err(format!("teacher step 2 failed: {:?}", rep2.outcome));
    }

    // Step 3: DCB6Ge C2 Dimer Deposition (nominal + off-axis + degraded + C/H-only fallback!)
    let ca_idx = work_a
        .atoms
        .iter()
        .position(|a| a.stable_id == c_a_sid)
        .ok_or("lost c_a")?;
    let cb_idx = work_a
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("lost c_b")?;
    let pre_dimer_len = work_a.atoms.len();
    let op_dep = MechanosyntheticOp::DepositDimer {
        site_a: ca_idx,
        site_b: cb_idx,
    };

    let (rep3, ds3) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_dcb6ge_nom",
        "train",
        &work_a,
        op_dep,
        &cfg_ge_nom,
        3,
    )?;
    rattle_selected_frames(&ds3, &client, out_dir, "train_m10_dcb6ge_rattle", 202, 32)?;

    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_dcb6ge_offaxis",
        "train",
        &work_a,
        op_dep,
        &MechanosynthConfig {
            stiffness_scale: 0.03,
            jitter_seed: 77702,
            ..cfg_ge_nom.clone()
        },
        4,
    )?;
    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_dcb6ge_degraded",
        "train",
        &work_a,
        op_dep,
        &cfg_deg,
        4,
    )?;
    let cfg_ch_nom = MechanosynthConfig {
        use_heteroatomic_ge_tips: false,
        ..cfg_ge_nom.clone()
    };
    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_dcb6_ch_nom",
        "train",
        &work_a,
        op_dep,
        &cfg_ch_nom,
        4,
    )?;

    if rep3.outcome.verdict.is_success() {
        rep3.commit_to_assembly(&mut work_a, &mut rack_a)
            .map_err(|e| format!("commit step 3: {e}"))?;
        rack_a.recharge(TooltipKind::Dcb6Ge);
    } else {
        return Err(format!("teacher step 3 DCB6Ge failed: {:?}", rep3.outcome));
    }

    // Step 4a & 4b: GeH3 H-Donation (nominal + degraded + C/H-only fallback)
    let new_c1_sid = work_a.atoms[pre_dimer_len].stable_id;
    let new_c2_sid = work_a.atoms[pre_dimer_len + 1].stable_id;

    let c1_idx = work_a
        .atoms
        .iter()
        .position(|a| a.stable_id == new_c1_sid)
        .ok_or("lost new_c1")?;
    let (rep4a, ds4a) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_geh3_don_a_nom",
        "train",
        &work_a,
        MechanosyntheticOp::DonateHydrogen {
            target_atom: c1_idx,
        },
        &cfg_ge_nom,
        3,
    )?;
    rattle_selected_frames(
        &ds4a,
        &client,
        out_dir,
        "train_m10_geh3_don_rattle",
        303,
        24,
    )?;

    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_geh3_don_degraded",
        "train",
        &work_a,
        MechanosyntheticOp::DonateHydrogen {
            target_atom: c1_idx,
        },
        &cfg_deg,
        4,
    )?;
    let _ = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_h_don_ch_nom",
        "train",
        &work_a,
        MechanosyntheticOp::DonateHydrogen {
            target_atom: c1_idx,
        },
        &cfg_ch_nom,
        4,
    )?;

    if rep4a.outcome.verdict.is_success() {
        rep4a
            .commit_to_assembly(&mut work_a, &mut rack_a)
            .map_err(|e| format!("commit step 4a: {e}"))?;
        rack_a.recharge(TooltipKind::HDonation);
    } else {
        return Err(format!("teacher step 4a GeH3 failed: {:?}", rep4a.outcome));
    }

    let c2_idx = work_a
        .atoms
        .iter()
        .position(|a| a.stable_id == new_c2_sid)
        .ok_or("lost new_c2")?;
    let (rep4b, _ds4b) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "train_m10_geh3_don_b_nom",
        "train",
        &work_a,
        MechanosyntheticOp::DonateHydrogen {
            target_atom: c2_idx,
        },
        &cfg_ge_nom,
        4,
    )?;
    if rep4b.outcome.verdict.is_success() {
        rep4b
            .commit_to_assembly(&mut work_a, &mut rack_a)
            .map_err(|e| format!("commit step 4b: {e}"))?;
    }
    let drc_a = run_drc(&work_a, &DrcConfig::default());
    println!(
        "  Teacher 5-stroke grown crystal: {} -> {} atoms, DRC errors = {}",
        seed0.atoms.len(),
        work_a.atoms.len(),
        drc_a.error_count
    );

    // =========================================================================
    // TRAIN SEQUENCE D: M5b Diamond (111) & Carved Stewart Tip reactive sub-boxes
    // =========================================================================
    println!("\n=== Sequence D: M5b Reactive Sub-Box Scenarios (train) ===");
    let m5b_proto = ReactiveDriveProtocol {
        mlip_frames_per_stage: 6,
        mlip_relax_substeps: 14,
        temperature_k: 80.0,
        timestep_ps: 0.0005,
        ..ReactiveDriveProtocol::default()
    };
    for (scen, slug, patch_r) in [
        (ReactiveScenario::HAbstraction, "train_m5b_h_abs_111", 7.2),
        (ReactiveScenario::C2Deposition, "train_m5b_c2_dep_111", 7.2),
        (
            ReactiveScenario::CarvedStewartTip,
            "train_m5b_stewart_tip",
            6.5,
        ),
    ] {
        let built = build_reactive_subbox_full(
            ReactiveSubboxParams {
                scenario: scen,
                arm_scale: ReactiveArmScale::Interactive12nm,
                patch_radius_angstrom: patch_r,
                ..ReactiveSubboxParams::default()
            },
            &BuildBudget::default(),
        )
        .map_err(|e| format!("build {slug}: {e}"))?;
        let t0 = Instant::now();
        let rec = RecordingEvaluator::new(&client, slug, 4);
        let rep = run_mlip_reactive_subbox(&built.subbox, &built.calibration, &m5b_proto, &rec)
            .map_err(|e| format!("run {slug}: {e}"))?;
        let elements = subbox_elements(&built.subbox.assembly);
        let active_indices = active_role_indices(&built.subbox.roles);
        let (teacher, frames) = rec.take_frames();
        let ds = ReactiveTrajectoryDataset {
            name: slug.to_owned(),
            split: "train".to_owned(),
            teacher,
            elements,
            active_indices,
            frames,
        };
        save_dataset(out_dir, &ds)?;
        println!(
            "    bonds: {} -> {} (+{} / -{}) | peakF={:.2} nN | {:.1}s",
            rep.initial_bond_count,
            rep.final_bond_count,
            rep.bonds_formed_final.len(),
            rep.bonds_broken_final.len(),
            rep.peak_tip_force_nn,
            t0.elapsed().as_secs_f64()
        );
    }

    // =========================================================================
    // TRAIN SEQUENCE E: Isolated tooltips, ZBL pair scans & reactive TS clusters
    // =========================================================================
    println!("\n=== Sequence E: Isolated Tooltips, Pair Scans & TS Clusters (train) ===");
    record_isolated_tooltip_and_repulsion_probes(&client, out_dir, &seed0)?;

    // =========================================================================
    // STRICTLY HELD-OUT VALIDATION: Unseen dimer site #1 at 20 nm (0.35x) arm!
    // =========================================================================
    println!("\n=== Held-Out Validation: Unseen Dimer Site #1 @ 20 nm Arm (val) ===");
    let mut work_v = seed0.clone();
    let mut rack_v = TooltipRack::new_loaded();
    let d_val = dimers[dimers.len().min(2) - 1];
    let va_sid = work_v.atoms[d_val.carbon_a].stable_id;
    let vb_sid = work_v.atoms[d_val.carbon_b].stable_id;
    let vh_a = d_val.hydrogen_a.ok_or("missing H_a on val dimer")?;

    let cfg_val = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        mlip_endpoint_url: mlip_url.to_owned(),
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 0.35,
        jitter_seed: 99_999,
        protocol: mlip_proto,
        ..MechanosynthConfig::default()
    };

    let (vr1, _) = run_and_save_m10_stroke(
        &client,
        out_dir,
        "val_m10_h_abs_20nm",
        "val",
        &work_v,
        MechanosyntheticOp::AbstractHydrogen { target_atom: vh_a },
        &cfg_val,
        4,
    )?;
    if vr1.outcome.verdict.is_success() {
        vr1.commit_to_assembly(&mut work_v, &mut rack_v)
            .map_err(|e| format!("val commit 1: {e}"))?;
        rack_v.recharge(TooltipKind::HAbstraction);
        if let Some(vb_idx) = work_v.atoms.iter().position(|a| a.stable_id == vb_sid) {
            let (vr2, _) = run_and_save_m10_stroke(
                &client,
                out_dir,
                "val_m10_h_abs_b_20nm",
                "val",
                &work_v,
                MechanosyntheticOp::AbstractHydrogen {
                    target_atom: vb_idx,
                },
                &cfg_val,
                5,
            )?;
            if vr2.outcome.verdict.is_success() {
                vr2.commit_to_assembly(&mut work_v, &mut rack_v)
                    .map_err(|e| format!("val commit 2: {e}"))?;
                rack_v.recharge(TooltipKind::HAbstraction);
                if let (Some(va_idx), Some(vb_idx2)) = (
                    work_v.atoms.iter().position(|a| a.stable_id == va_sid),
                    work_v.atoms.iter().position(|a| a.stable_id == vb_sid),
                ) {
                    let pre_n = work_v.atoms.len();
                    let (vr3, _) = run_and_save_m10_stroke(
                        &client,
                        out_dir,
                        "val_m10_dcb6ge_20nm",
                        "val",
                        &work_v,
                        MechanosyntheticOp::DepositDimer {
                            site_a: va_idx,
                            site_b: vb_idx2,
                        },
                        &cfg_val,
                        4,
                    )?;
                    if vr3.outcome.verdict.is_success() {
                        vr3.commit_to_assembly(&mut work_v, &mut rack_v)
                            .map_err(|e| format!("val commit 3: {e}"))?;
                        if work_v.atoms.len() > pre_n {
                            let _ = run_and_save_m10_stroke(
                                &client,
                                out_dir,
                                "val_m10_geh3_don_20nm",
                                "val",
                                &work_v,
                                MechanosyntheticOp::DonateHydrogen { target_atom: pre_n },
                                &cfg_val,
                                4,
                            )?;
                        }
                    }
                }
            }
        }
    }

    println!(
        "\nDataset recording complete in {:.1} s -> {}",
        t_all.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

fn run_dagger_harvest(model_path: &Path, out_dir: &Path, mlip_url: &str) -> Result<(), String> {
    let pot = ReactiveAcePotential::from_file(model_path)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let client = MlipHttpClient::new(MlipClientConfig {
        endpoint_url: mlip_url.to_owned(),
        ..MlipClientConfig::default()
    })
    .map_err(|e| format!("MLIP client init: {e}"))?;
    let _ = client
        .health_check()
        .map_err(|e| format!("MLIP health check failed: {e}"))?;

    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    let d0 = dimers.first().ok_or("no dimer site")?;
    let c_a_sid = seed0.atoms[d0.carbon_a].stable_id;
    let c_b_sid = seed0.atoms[d0.carbon_b].stable_id;
    let h_a = d0.hydrogen_a.ok_or("no H_a")?;

    let mut work = seed0.clone();
    let mut rack = TooltipRack::new_loaded();
    let cfg = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 1.0,
        ..MechanosynthConfig::default()
    };

    let harvest_stroke = |tag: &str,
                          asm: &Assembly,
                          op: MechanosyntheticOp,
                          c: &MechanosynthConfig|
     -> Result<eutactic_phys::MechanosynthStrokeReport, String> {
        let rec = RecordingEvaluator::new(&pot, tag, 6);
        let rep = execute_mechanosynthetic_stroke_with_evaluator(asm, op, c, &rec)
            .map_err(|e| format!("dagger {tag}: {e}"))?;
        let elements: Vec<Element> = rep
            .plan
            .subbox
            .assembly
            .atoms
            .iter()
            .map(|a| a.element)
            .collect();
        let active = active_role_indices(&rep.plan.subbox.roles);
        let (_, nn_frames) = rec.take_frames();

        let mut labeled = Vec::with_capacity(nn_frames.len());
        let mut f_abs_sum = 0.0_f64;
        let mut f_cnt = 0usize;
        let mut teacher = client.model_label();
        for fr in &nn_frames {
            let pos: Vec<DVec3> = fr
                .positions
                .iter()
                .map(|p| DVec3::new(p[0], p[1], p[2]))
                .collect();
            let req = MlipEvaluateRequest::from_subbox(&elements, &pos, 10.0);
            let resp = client
                .evaluate(&req)
                .map_err(|e| format!("teacher eval {tag}: {e}"))?;
            if let Some(m) = resp.model_name {
                teacher = m;
            }
            for &ai in &active {
                if let (Some(fn_), Some(ft_)) =
                    (fr.forces_ev_a.get(ai), resp.forces_ev_per_angstrom.get(ai))
                {
                    for ax in 0..3 {
                        f_abs_sum += (fn_[ax] - ft_[ax]).abs();
                        f_cnt += 1;
                    }
                }
            }
            labeled.push(ReactiveFrameRecord {
                tag: fr.tag.clone(),
                positions: fr.positions.clone(),
                energy_ev: resp.energy_ev,
                forces_ev_a: resp.forces_ev_per_angstrom,
            });
        }
        let mae_mev_a = if f_cnt > 0 {
            1000.0 * f_abs_sum / (f_cnt as f64)
        } else {
            0.0
        };
        println!(
            "  DAgger {:<26} | verdict={:?} | closed-loop active |ΔF| MAE = {:6.1} meV/Å ({} frames)",
            tag,
            rep.outcome.verdict,
            mae_mev_a,
            labeled.len()
        );
        let ds = ReactiveTrajectoryDataset {
            name: format!("dagger_{tag}"),
            split: "train".to_owned(),
            teacher,
            elements: elements.iter().map(|e| e.symbol().to_owned()).collect(),
            active_indices: active,
            frames: labeled,
        };
        save_dataset(out_dir, &ds)?;
        Ok(rep)
    };

    // 1. Degraded H-Abs
    let _ = harvest_stroke(
        "h_abs_degraded",
        &work,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &MechanosynthConfig {
            stiffness_scale: 0.002,
            ..cfg.clone()
        },
    )?;

    // 2. Nominal 5-stroke sequence (use teacher commit if specialist hasn't converged yet on step)
    let r1 = harvest_stroke(
        "h_abs_a_nom",
        &work,
        MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
        &cfg,
    )?;
    if r1.outcome.verdict.is_success() {
        let _ = r1.commit_to_assembly(&mut work, &mut rack);
        rack.recharge(TooltipKind::HAbstraction);
    } else {
        let tr1 = execute_mechanosynthetic_stroke_with_evaluator(
            &work,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &cfg,
            &client,
        )
        .map_err(|e| format!("fallback teacher 1: {e}"))?;
        let _ = tr1.commit_to_assembly(&mut work, &mut rack);
        rack.recharge(TooltipKind::HAbstraction);
    }

    if let Some(cb_idx) = work.atoms.iter().position(|a| a.stable_id == c_b_sid) {
        let r2 = harvest_stroke(
            "h_abs_b_nom",
            &work,
            MechanosyntheticOp::AbstractHydrogen {
                target_atom: cb_idx,
            },
            &cfg,
        )?;
        if r2.outcome.verdict.is_success() {
            let _ = r2.commit_to_assembly(&mut work, &mut rack);
            rack.recharge(TooltipKind::HAbstraction);
        } else {
            let tr2 = execute_mechanosynthetic_stroke_with_evaluator(
                &work,
                MechanosyntheticOp::AbstractHydrogen {
                    target_atom: cb_idx,
                },
                &cfg,
                &client,
            )
            .map_err(|e| format!("fallback teacher 2: {e}"))?;
            let _ = tr2.commit_to_assembly(&mut work, &mut rack);
            rack.recharge(TooltipKind::HAbstraction);
        }
    }

    if let (Some(ca_idx), Some(cb_idx)) = (
        work.atoms.iter().position(|a| a.stable_id == c_a_sid),
        work.atoms.iter().position(|a| a.stable_id == c_b_sid),
    ) {
        let pre_n = work.atoms.len();
        let op_dep = MechanosyntheticOp::DepositDimer {
            site_a: ca_idx,
            site_b: cb_idx,
        };
        let _ = harvest_stroke(
            "dcb6ge_degraded",
            &work,
            op_dep,
            &MechanosynthConfig {
                stiffness_scale: 0.002,
                ..cfg.clone()
            },
        )?;
        let r3 = harvest_stroke("dcb6ge_nom", &work, op_dep, &cfg)?;
        let _ = harvest_stroke(
            "dcb6_ch_nom",
            &work,
            op_dep,
            &MechanosynthConfig {
                use_heteroatomic_ge_tips: false,
                ..cfg.clone()
            },
        )?;
        if r3.outcome.verdict.is_success() {
            let _ = r3.commit_to_assembly(&mut work, &mut rack);
            rack.recharge(TooltipKind::Dcb6Ge);
        } else {
            let tr3 = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg, &client)
                .map_err(|e| format!("fallback teacher 3: {e}"))?;
            let _ = tr3.commit_to_assembly(&mut work, &mut rack);
            rack.recharge(TooltipKind::Dcb6Ge);
        }

        if work.atoms.len() > pre_n {
            let _ = harvest_stroke(
                "geh3_don_a_nom",
                &work,
                MechanosyntheticOp::DonateHydrogen { target_atom: pre_n },
                &cfg,
            )?;
            let _ = harvest_stroke(
                "geh3_don_degraded",
                &work,
                MechanosyntheticOp::DonateHydrogen { target_atom: pre_n },
                &MechanosynthConfig {
                    stiffness_scale: 0.002,
                    ..cfg.clone()
                },
            )?;
            let _ = harvest_stroke(
                "h_don_ch_nom",
                &work,
                MechanosyntheticOp::DonateHydrogen { target_atom: pre_n },
                &MechanosynthConfig {
                    use_heteroatomic_ge_tips: false,
                    ..cfg.clone()
                },
            )?;
        }
    }

    Ok(())
}

fn run_benchmark(model_path: &Path) -> Result<bool, String> {
    let bytes = fs::read(model_path).map_err(|e| format!("read {}: {e}", model_path.display()))?;
    let pot = ReactiveAcePotential::from_bytes(&bytes)
        .map_err(|e| format!("parse {}: {e}", model_path.display()))?;
    println!(
        "Loaded {} ({:.1} KB, {} params, species: [{}])",
        pot.metadata.name,
        (bytes.len() as f64) / 1024.0,
        pot.parameter_count(),
        pot.supported_species_label()
    );

    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    let d0 = dimers.first().ok_or("no dimer site")?;
    let h_a = d0.hydrogen_a.ok_or("no H_a")?;

    let mut all_pass = true;

    // 1. Latency benchmark on a realistic ~200-atom Ge-tipped sub-box
    {
        let cfg_probe = MechanosynthConfig {
            backend: ReactiveBackendKind::MlipHttp,
            use_heteroatomic_ge_tips: true,
            ..MechanosynthConfig::default()
        };
        let plan = prepare_mechanosynthetic_subbox(
            &seed0,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &cfg_probe,
        )
        .map_err(|e| format!("prep probe: {e}"))?;
        let pos = plan.subbox.assembly.posed_positions();
        let elems: Vec<Element> = plan
            .subbox
            .assembly
            .atoms
            .iter()
            .map(|a| a.element)
            .collect();
        let _ = pot.evaluate(&pos, &elems).map_err(|e| e.to_string())?;
        let n_iters = 30usize;
        let t0 = Instant::now();
        for _ in 0..n_iters {
            let _ = pot.evaluate(&pos, &elems).map_err(|e| e.to_string())?;
        }
        let ms_per_eval = (t0.elapsed().as_secs_f64() * 1000.0) / (n_iters as f64);
        let us_per_atom = (ms_per_eval * 1000.0) / (pos.len() as f64);
        println!(
            "Throughput ({} atoms): {:.2} ms/eval ({:.2} µs/atom)",
            pos.len(),
            ms_per_eval,
            us_per_atom
        );
    }

    // 2. Degraded-stiffness honesty gate (0.002x must FAIL)
    {
        let deg_cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::MlipHttp,
            use_heteroatomic_ge_tips: true,
            stiffness_scale: 0.002,
            ..MechanosynthConfig::default()
        };
        let t0 = Instant::now();
        let rep = execute_mechanosynthetic_stroke_with_evaluator(
            &seed0,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &deg_cfg,
            &pot,
        )
        .map_err(|e| format!("degraded h-abs: {e}"))?;
        let ok = !rep.outcome.verdict.is_success();
        all_pass &= ok;
        println!(
            "[{}] Degraded H-Abs (0.002x): verdict={:?} (expected failure) | peakF={:.2} nN | {:.2}s",
            if ok { "PASS" } else { "FAIL" },
            rep.outcome.verdict,
            rep.reactive.peak_tip_force_nn,
            t0.elapsed().as_secs_f64()
        );
    }

    // 3. Full 5-stroke M10 Ge-tipped growth sequence (DCB6Ge + GeH3 + ethynyl)
    {
        println!("\n--- M10 5-Stroke Growth (Real Ge Tooltips: DCB6Ge + GeH3) ---");
        let mut work = seed0.clone();
        let mut rack = TooltipRack::new_loaded();
        let c_a_sid = work.atoms[d0.carbon_a].stable_id;
        let c_b_sid = work.atoms[d0.carbon_b].stable_id;
        let cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::MlipHttp,
            use_heteroatomic_ge_tips: true,
            stiffness_scale: 1.0,
            ..MechanosynthConfig::default()
        };

        let mut seq_ok = true;
        let t_seq = Instant::now();
        // Step 1
        let s1 = execute_mechanosynthetic_stroke_with_evaluator(
            &work,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &cfg,
            &pot,
        )
        .map_err(|e| format!("step 1: {e}"))?;
        println!(
            "  Step 1 H-Abs A:  {:?} | peakF={:.2} nN | {}",
            s1.outcome.verdict, s1.reactive.peak_tip_force_nn, s1.outcome.explanation
        );
        if s1.outcome.verdict == MechanosyntheticVerdict::TransferSucceeded {
            s1.commit_to_assembly(&mut work, &mut rack)
                .map_err(|e| e.to_string())?;
            rack.recharge(TooltipKind::HAbstraction);
        } else {
            seq_ok = false;
        }

        // Step 2
        if seq_ok {
            let cb_idx = work
                .atoms
                .iter()
                .position(|a| a.stable_id == c_b_sid)
                .ok_or("c_b")?;
            let s2 = execute_mechanosynthetic_stroke_with_evaluator(
                &work,
                MechanosyntheticOp::AbstractHydrogen {
                    target_atom: cb_idx,
                },
                &cfg,
                &pot,
            )
            .map_err(|e| format!("step 2: {e}"))?;
            println!(
                "  Step 2 H-Abs B:  {:?} | peakF={:.2} nN | {}",
                s2.outcome.verdict, s2.reactive.peak_tip_force_nn, s2.outcome.explanation
            );
            if s2.outcome.verdict == MechanosyntheticVerdict::TransferSucceeded {
                s2.commit_to_assembly(&mut work, &mut rack)
                    .map_err(|e| e.to_string())?;
                rack.recharge(TooltipKind::HAbstraction);
            } else {
                seq_ok = false;
            }
        }

        // Step 3 (DCB6Ge) + degraded DCB6Ge honesty check
        let mut new_sids = Vec::new();
        if seq_ok {
            let ca_idx = work
                .atoms
                .iter()
                .position(|a| a.stable_id == c_a_sid)
                .ok_or("c_a")?;
            let cb_idx = work
                .atoms
                .iter()
                .position(|a| a.stable_id == c_b_sid)
                .ok_or("c_b")?;
            let op_dep = MechanosyntheticOp::DepositDimer {
                site_a: ca_idx,
                site_b: cb_idx,
            };
            let s3_deg = execute_mechanosynthetic_stroke_with_evaluator(
                &work,
                op_dep,
                &MechanosynthConfig {
                    stiffness_scale: 0.002,
                    ..cfg.clone()
                },
                &pot,
            )
            .map_err(|e| format!("step 3 degraded: {e}"))?;
            let deg_ok = !s3_deg.outcome.verdict.is_success();
            all_pass &= deg_ok;
            println!(
                "  [{}] Degraded DCB6Ge (0.002x): {:?}",
                if deg_ok { "PASS" } else { "FAIL" },
                s3_deg.outcome.verdict
            );

            let pre_n = work.atoms.len();
            let s3 = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg, &pot)
                .map_err(|e| format!("step 3: {e}"))?;
            println!(
                "  Step 3 DCB6Ge:   {:?} | peakF={:.2} nN | {}",
                s3.outcome.verdict, s3.reactive.peak_tip_force_nn, s3.outcome.explanation
            );
            if s3.outcome.verdict == MechanosyntheticVerdict::TransferSucceeded {
                s3.commit_to_assembly(&mut work, &mut rack)
                    .map_err(|e| e.to_string())?;
                rack.recharge(TooltipKind::Dcb6Ge);
                new_sids.push(work.atoms[pre_n].stable_id);
                new_sids.push(work.atoms[pre_n + 1].stable_id);
            } else {
                seq_ok = false;
            }
        }

        // Step 4a & 4b (GeH3 H-Donation)
        if seq_ok {
            for (k, &sid) in new_sids.iter().enumerate() {
                let idx = work
                    .atoms
                    .iter()
                    .position(|a| a.stable_id == sid)
                    .ok_or("new C")?;
                let s4 = execute_mechanosynthetic_stroke_with_evaluator(
                    &work,
                    MechanosyntheticOp::DonateHydrogen { target_atom: idx },
                    &cfg,
                    &pot,
                )
                .map_err(|e| format!("step 4.{k}: {e}"))?;
                println!(
                    "  Step 4{} GeH3:     {:?} | peakF={:.2} nN | {}",
                    if k == 0 { "a" } else { "b" },
                    s4.outcome.verdict,
                    s4.reactive.peak_tip_force_nn,
                    s4.outcome.explanation
                );
                if s4.outcome.verdict == MechanosyntheticVerdict::TransferSucceeded {
                    s4.commit_to_assembly(&mut work, &mut rack)
                        .map_err(|e| e.to_string())?;
                    rack.recharge(TooltipKind::HDonation);
                } else {
                    seq_ok = false;
                    break;
                }
            }
        }

        let drc = run_drc(&work, &DrcConfig::default());
        let drc_ok = drc.error_count == 0;
        let full_ok = seq_ok && drc_ok;
        all_pass &= full_ok;
        println!(
            "[{}] M10 Ge 5-stroke growth: {} -> {} atoms, DRC errors = {}, wall = {:.2}s",
            if full_ok { "PASS" } else { "FAIL" },
            seed0.atoms.len(),
            work.atoms.len(),
            drc.error_count,
            t_seq.elapsed().as_secs_f64()
        );
    }

    // 4. Held-out unseen dimer site #1 @ 20 nm Hexapod (0.35x)
    if dimers.len() >= 2 {
        let d1 = dimers[1];
        if let Some(vh_a) = d1.hydrogen_a {
            let cfg_20 = MechanosynthConfig {
                backend: ReactiveBackendKind::MlipHttp,
                use_heteroatomic_ge_tips: true,
                stiffness_scale: 0.35,
                jitter_seed: 99_999,
                ..MechanosynthConfig::default()
            };
            let s_val = execute_mechanosynthetic_stroke_with_evaluator(
                &seed0,
                MechanosyntheticOp::AbstractHydrogen { target_atom: vh_a },
                &cfg_20,
                &pot,
            )
            .map_err(|e| format!("val 20nm: {e}"))?;
            let ok = s_val.outcome.verdict == MechanosyntheticVerdict::TransferSucceeded;
            all_pass &= ok;
            println!(
                "[{}] Held-out Dimer #1 @ 20nm (0.35x) H-Abs: {:?} | peakF={:.2} nN",
                if ok { "PASS" } else { "FAIL" },
                s_val.outcome.verdict,
                s_val.reactive.peak_tip_force_nn
            );
        }
    }

    // 5. M5b Reactive Sub-Box stability check across all 3 scenarios
    println!("\n--- M5b Reactive Sub-Box Scenarios ---");
    let m5b_proto = ReactiveDriveProtocol {
        mlip_frames_per_stage: 6,
        mlip_relax_substeps: 14,
        ..ReactiveDriveProtocol::default()
    };
    for scen in ReactiveScenario::ALL {
        let built = build_reactive_subbox_full(
            ReactiveSubboxParams {
                scenario: scen,
                arm_scale: ReactiveArmScale::Interactive12nm,
                patch_radius_angstrom: 7.0,
                ..ReactiveSubboxParams::default()
            },
            &BuildBudget::default(),
        )
        .map_err(|e| format!("m5b {scen:?}: {e}"))?;
        let t0 = Instant::now();
        let rep = run_mlip_reactive_subbox(&built.subbox, &built.calibration, &m5b_proto, &pot)
            .map_err(|e| format!("m5b run {scen:?}: {e}"))?;
        let ok = rep.initial_energy_ev.is_some_and(f64::is_finite)
            && rep.final_energy_ev.is_some_and(f64::is_finite)
            && rep.peak_tip_force_nn.is_finite()
            && rep.peak_tip_force_nn < 250.0;
        all_pass &= ok;
        println!(
            "  [{}] {:<26} | {:>3} atoms | bonds {}->{} (+{}/-{}) | peakF={:.2} nN | {:.2}s",
            if ok { "PASS" } else { "FAIL" },
            scen.display_name(),
            built.subbox.assembly.atoms.len(),
            rep.initial_bond_count,
            rep.final_bond_count,
            rep.bonds_formed_final.len(),
            rep.bonds_broken_final.len(),
            rep.peak_tip_force_nn,
            t0.elapsed().as_secs_f64()
        );
    }

    println!(
        "\nOverall Functional Acceptance Scorecard: {}",
        if all_pass {
            "ALL PASSED"
        } else {
            "NEEDS REFINEMENT"
        }
    );
    Ok(all_pass)
}

// ============================================================================
// Hybrid-DFT Core Carving (`export-dft-cores`) & Pure-Rust DFT Evaluation
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UnlabeledDftFrame {
    tag: String,
    positions: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UnlabeledDftCoreDataset {
    name: String,
    split: String,
    spin: u32,
    broken_symmetry: bool,
    radical_indices: Vec<usize>,
    elements: Vec<String>,
    active_indices: Vec<usize>,
    frames: Vec<UnlabeledDftFrame>,
}

fn atomic_number(el: Element) -> u32 {
    match el {
        Element::H => 1,
        Element::C => 6,
        Element::Ge => 32,
        _ => u32::from(el.atomic_number()),
    }
}

/// Carves a ring-closed, H-passivated local DFT core (`~32-56` atoms) from a full M10 sub-box
/// trajectory so every severed C-C bond is capped with a clash-free H at `1.09 Å` and exact
/// electron parity / spin multiplicity is preserved.
fn carve_dft_core_from_report(
    name: &str,
    split: &str,
    rep: &eutactic_phys::MechanosynthStrokeReport,
    op: MechanosyntheticOp,
    hop_depth: usize,
    max_frames: usize,
) -> Result<UnlabeledDftCoreDataset, String> {
    let asm = &rep.plan.subbox.assembly;
    let origins = &rep.plan.subbox_map.origins;
    let n_total = asm.atoms.len();

    // 1. Seed kept heavy atoms with all target workpiece host carbons + tooltip atoms.
    let mut kept_wp_heavy = vec![false; n_total];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    for &ti in &rep.plan.subbox_map.target_subbox_indices {
        if ti < n_total {
            if asm.atoms[ti].element == Element::H {
                for b in &asm.atoms[ti].bonds {
                    let nb = b.target();
                    if asm.atoms[nb].element != Element::H && !kept_wp_heavy[nb] {
                        kept_wp_heavy[nb] = true;
                        queue.push_back((nb, 0));
                    }
                }
            } else if !kept_wp_heavy[ti] {
                kept_wp_heavy[ti] = true;
                queue.push_back((ti, 0));
            }
        }
    }

    // BFS along workpiece heavy-atom covalent bonds up to `hop_depth`.
    // For DonateHydrogen on a freshly deposited dimer, limit initial BFS to 3 heavy neighbors
    // so ring-closure stays compact (~6-10 carbons) instead of cascading across the slab.
    let max_bfs_heavy = if matches!(op, MechanosyntheticOp::DonateHydrogen { .. }) {
        4usize
    } else {
        10usize
    };
    while let Some((u, depth)) = queue.pop_front() {
        if depth >= hop_depth {
            continue;
        }
        for b in &asm.atoms[u].bonds {
            let v = b.target();
            if v < n_total
                && asm.atoms[v].element != Element::H
                && matches!(origins[v], SubboxAtomOrigin::Workpiece(_))
                && !kept_wp_heavy[v]
            {
                if kept_wp_heavy.iter().filter(|&&x| x).count() >= max_bfs_heavy {
                    break;
                }
                kept_wp_heavy[v] = true;
                queue.push_back((v, depth + 1));
            }
        }
    }

    // Iterative ring-closure: include any dropped workpiece heavy atom bonded to >= 2 kept heavy
    // atoms so no two H-caps ever collide near a shared bridging carbon.
    loop {
        let mut added = false;
        for i in 0..n_total {
            if kept_wp_heavy[i]
                || asm.atoms[i].element == Element::H
                || !matches!(origins[i], SubboxAtomOrigin::Workpiece(_))
            {
                continue;
            }
            let kept_nb_count = asm.atoms[i]
                .bonds
                .iter()
                .filter(|b| kept_wp_heavy[b.target()])
                .count();
            if kept_nb_count >= 2 {
                kept_wp_heavy[i] = true;
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    // 2. Collect all kept real atoms:
    //    - All kept workpiece heavy atoms
    //    - All workpiece / cap hydrogens bonded to a kept workpiece heavy atom
    //    - All tooltip atoms (shank + payload)
    let mut kept_atoms: Vec<usize> = Vec::new();
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    let mut has_new_cap = vec![false; n_total];
    let mut severed_bonds: Vec<(usize, usize)> = Vec::new(); // (kept_c_old_idx, dropped_c_old_idx)

    for i in 0..n_total {
        let keep = match origins[i] {
            SubboxAtomOrigin::TooltipShank | SubboxAtomOrigin::TooltipPayload => true,
            SubboxAtomOrigin::Workpiece(_) | SubboxAtomOrigin::BoundaryCapHydrogen => {
                if asm.atoms[i].element != Element::H {
                    kept_wp_heavy[i]
                } else {
                    asm.atoms[i].bonds.iter().any(|b| kept_wp_heavy[b.target()])
                }
            }
        };
        if keep {
            let new_i = kept_atoms.len();
            kept_atoms.push(i);
            old_to_new.insert(i, new_i);
        }
    }

    for &old_i in &kept_atoms {
        if kept_wp_heavy[old_i] {
            for b in &asm.atoms[old_i].bonds {
                let nb = b.target();
                if asm.atoms[nb].element != Element::H
                    && matches!(origins[nb], SubboxAtomOrigin::Workpiece(_))
                    && !kept_wp_heavy[nb]
                {
                    severed_bonds.push((old_i, nb));
                    has_new_cap[old_i] = true;
                }
            }
        }
    }

    // 3. Assemble elements, active_indices, spin, and radical_indices.
    let mut elements: Vec<String> = kept_atoms
        .iter()
        .map(|&i| asm.atoms[i].element.symbol().to_owned())
        .collect();
    for _ in &severed_bonds {
        elements.push("H".to_owned());
    }

    let mut active_indices: Vec<usize> = Vec::new();
    for (new_i, &old_i) in kept_atoms.iter().enumerate() {
        let is_core_active = match origins[old_i] {
            SubboxAtomOrigin::TooltipPayload | SubboxAtomOrigin::TooltipShank => true,
            SubboxAtomOrigin::Workpiece(_) => !has_new_cap[old_i],
            SubboxAtomOrigin::BoundaryCapHydrogen => false,
        };
        if is_core_active {
            active_indices.push(new_i);
        }
    }

    let total_z: u32 = kept_atoms
        .iter()
        .map(|&i| atomic_number(asm.atoms[i].element))
        .sum::<u32>()
        + (severed_bonds.len() as u32);
    let spin = total_z % 2;

    let mut radical_indices: Vec<usize> = Vec::new();
    let broken_symmetry = matches!(
        op,
        MechanosyntheticOp::DepositDimer { .. } | MechanosyntheticOp::DonateHydrogen { .. }
    ) && spin == 0;
    if broken_symmetry {
        for &ti in &rep.plan.subbox_map.target_subbox_indices {
            if let Some(&ni) = old_to_new.get(&ti) {
                radical_indices.push(ni);
            }
        }
        // For spin=0 DonateHydrogen (e.g. GeH3 onto a C=C dimer), pair the target carbon with Ge
        if radical_indices.len() < 2
            && let Some(ge_idx) = elements.iter().position(|e| e == "Ge")
        {
            radical_indices.push(ge_idx);
        }
    }

    // 4. Select keyframes along the trajectory (initial, approach, TS peak window, dwell, retract).
    let traj = &rep.reactive.trajectory.frames;
    if traj.is_empty() {
        return Err(format!("{name}: empty trajectory"));
    }
    let nf = traj.len();
    let mut chosen: BTreeSet<usize> = BTreeSet::new();
    // Always start DAgger/core sampling cleanly; for DCB6Ge initial frame 0 has an unquenched
    // 1.40 Å Ge-Ge template distance (60 eV/Å spike) before Stage-0 quench settles to frame 1.
    let start_f = if nf > 2 && matches!(op, MechanosyntheticOp::DepositDimer { .. }) {
        1
    } else {
        0
    };
    chosen.insert(start_f);
    chosen.insert(nf - 1);
    // Find frame with highest energy after start_f (transition-state peak) or mid-stroke approach
    let peak_idx = traj
        .iter()
        .enumerate()
        .skip(start_f)
        .max_by(|(_, a), (_, b)| {
            a.energy_ev
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&b.energy_ev.unwrap_or(f64::NEG_INFINITY))
        })
        .map(|(i, _)| i)
        .unwrap_or(nf / 2);
    for off in [-2isize, -1, 0, 1, 2] {
        let idx = (peak_idx as isize + off).clamp(start_f as isize, (nf - 1) as isize) as usize;
        chosen.insert(idx);
    }
    // Fill remaining slots evenly across the trajectory
    let target_n = max_frames.min(nf.saturating_sub(start_f));
    for k in 0..target_n {
        let idx = start_f + (k * (nf - 1 - start_f)) / target_n.saturating_sub(1).max(1);
        chosen.insert(idx);
        if chosen.len() >= target_n {
            break;
        }
    }

    let mut frames: Vec<UnlabeledDftFrame> = Vec::with_capacity(chosen.len());
    let mut global_min_dist = f64::INFINITY;
    for &fi in &chosen {
        let fpos = &traj[fi].positions;
        let mut pos_out: Vec<[f64; 3]> = Vec::with_capacity(elements.len());
        for &old_i in &kept_atoms {
            let p = fpos[old_i];
            pos_out.push([p.x, p.y, p.z]);
        }
        for &(kept_c, dropped_c) in &severed_bonds {
            let pc = fpos[kept_c];
            let pd = fpos[dropped_c];
            let dir = (pd - pc).normalize_or(DVec3::NEG_Z);
            let hp = pc + dir * 1.09;
            pos_out.push([hp.x, hp.y, hp.z]);
        }
        let mut frame_min_d = f64::INFINITY;
        for a in 0..pos_out.len() {
            for b in (a + 1)..pos_out.len() {
                let dx = pos_out[a][0] - pos_out[b][0];
                let dy = pos_out[a][1] - pos_out[b][1];
                let dz = pos_out[a][2] - pos_out[b][2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d < frame_min_d {
                    frame_min_d = d;
                }
            }
        }
        if frame_min_d < 0.72 {
            continue;
        }
        if frame_min_d < global_min_dist {
            global_min_dist = frame_min_d;
        }
        frames.push(UnlabeledDftFrame {
            tag: format!("{name}_f{fi:03}"),
            positions: pos_out,
        });
    }

    println!(
        "  carved [{:5}] {:<26} | {:>2} atoms ({:>2} active, {:>2} new H-caps) | spin={} bs={} | min_d={:.3} Å | {:>2} frames",
        split,
        name,
        elements.len(),
        active_indices.len(),
        severed_bonds.len(),
        spin,
        broken_symmetry,
        global_min_dist,
        frames.len()
    );
    if frames.is_empty() {
        return Err(format!("{name}: all carved frames had collisions"));
    }

    Ok(UnlabeledDftCoreDataset {
        name: name.to_owned(),
        split: split.to_owned(),
        spin,
        broken_symmetry,
        radical_indices,
        elements,
        active_indices,
        frames,
    })
}

fn save_unlabeled_core(dir: &Path, ds: &UnlabeledDftCoreDataset) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let path = dir.join(format!("{}.json", ds.name));
    let text = serde_json::to_string(ds).map_err(|e| format!("serialize {}: {e}", ds.name))?;
    fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

fn run_export_dft_cores(out_dir: &Path, model_path: Option<&Path>) -> Result<(), String> {
    let pot = if let Some(p) = model_path {
        ReactiveAcePotential::from_file(p).map_err(|e| format!("load {}: {e}", p.display()))?
    } else {
        ReactiveAcePotential::bundled_mechanosynth_chge_v1()
            .map_err(|e| format!("load bundled reactive specialist: {e}"))?
    };
    println!(
        "Exporting carved DFT cores using {} -> {}",
        pot.metadata.name,
        out_dir.display()
    );

    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    if dimers.len() < 2 {
        return Err("expected >= 2 epitaxial dimer sites".to_owned());
    }

    let proto = ReactiveDriveProtocol {
        mlip_frames_per_stage: 8,
        mlip_relax_substeps: 18,
        temperature_k: 80.0,
        timestep_ps: 0.0005,
        ..ReactiveDriveProtocol::default()
    };
    let cfg_ge = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 1.0,
        protocol: proto,
        ..MechanosynthConfig::default()
    };
    let cfg_ch = MechanosynthConfig {
        use_heteroatomic_ge_tips: false,
        ..cfg_ge.clone()
    };
    let cfg_deg = MechanosynthConfig {
        stiffness_scale: 0.002,
        ..cfg_ge.clone()
    };
    let cfg_off = MechanosynthConfig {
        stiffness_scale: 0.03,
        jitter_seed: 77_701,
        ..cfg_ge.clone()
    };

    let mut work = seed0.clone();
    let mut rack = TooltipRack::new_loaded();
    let d0 = dimers[0];
    let c_a_sid = work.atoms[d0.carbon_a].stable_id;
    let c_b_sid = work.atoms[d0.carbon_b].stable_id;
    let h_a = d0.hydrogen_a.ok_or("missing H_a")?;

    let prefix = if model_path.is_some() {
        "dagger"
    } else {
        "core"
    };
    let fallback_pot = ReactiveAcePotential::bundled_mechanosynth_chge_v1()
        .map_err(|e| format!("load fallback reactive specialist: {e}"))?;

    // Helper: commit report if succeeded, else advance workpiece via fallback so downstream DAgger
    // steps (DCB6Ge, GeH3) still harvest candidate model's visited trajectories.
    let advance_or_fallback = |rep: &eutactic_phys::MechanosynthStrokeReport,
                               work: &mut Assembly,
                               rack: &mut TooltipRack,
                               op: MechanosyntheticOp,
                               cfg: &MechanosynthConfig,
                               tip: TooltipKind|
     -> Result<(), String> {
        println!(
            "    [verdict] {:?} | peakF={:.2} nN | {}",
            rep.outcome.verdict, rep.reactive.peak_tip_force_nn, rep.outcome.explanation
        );
        if rep.outcome.verdict.is_success() {
            rep.commit_to_assembly(work, rack)
                .map_err(|e| format!("commit {tip:?}: {e}"))?;
            rack.recharge(tip);
            Ok(())
        } else {
            let fb = execute_mechanosynthetic_stroke_with_evaluator(work, op, cfg, &fallback_pot)
                .map_err(|e| format!("fallback {tip:?}: {e}"))?;
            if fb.outcome.verdict.is_success() {
                fb.commit_to_assembly(work, rack)
                    .map_err(|e| format!("fallback commit {tip:?}: {e}"))?;
                rack.recharge(tip);
            }
            Ok(())
        }
    };

    // 1. H-Abs A (nominal, off-axis, degraded)
    let op_ha = MechanosyntheticOp::AbstractHydrogen { target_atom: h_a };
    let r1 = execute_mechanosynthetic_stroke_with_evaluator(&work, op_ha, &cfg_ge, &pot)
        .map_err(|e| format!("h_abs_a: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_h_abs_a_nom"),
            "train",
            &r1,
            op_ha,
            1,
            10,
        )?,
    )?;
    let r1_off = execute_mechanosynthetic_stroke_with_evaluator(&work, op_ha, &cfg_off, &pot)
        .map_err(|e| format!("h_abs_off: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_h_abs_offaxis"),
            "train",
            &r1_off,
            op_ha,
            1,
            6,
        )?,
    )?;
    let r1_deg = execute_mechanosynthetic_stroke_with_evaluator(&work, op_ha, &cfg_deg, &pot)
        .map_err(|e| format!("h_abs_deg: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_h_abs_degraded"),
            "train",
            &r1_deg,
            op_ha,
            1,
            6,
        )?,
    )?;
    advance_or_fallback(
        &r1,
        &mut work,
        &mut rack,
        op_ha,
        &cfg_ge,
        TooltipKind::HAbstraction,
    )?;

    // 2. H-Abs B (nominal)
    let cb_idx = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("lost c_b")?;
    let op_hb = MechanosyntheticOp::AbstractHydrogen {
        target_atom: cb_idx,
    };
    let r2 = execute_mechanosynthetic_stroke_with_evaluator(&work, op_hb, &cfg_ge, &pot)
        .map_err(|e| format!("h_abs_b: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_h_abs_b_nom"),
            "train",
            &r2,
            op_hb,
            1,
            10,
        )?,
    )?;
    advance_or_fallback(
        &r2,
        &mut work,
        &mut rack,
        op_hb,
        &cfg_ge,
        TooltipKind::HAbstraction,
    )?;

    // 3. DCB6Ge & DCB6 C/H (nominal, off-axis, degraded)
    let ca_idx = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_a_sid)
        .ok_or("lost c_a")?;
    let cb_idx = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("lost c_b")?;
    let pre_n = work.atoms.len();
    let op_dep = MechanosyntheticOp::DepositDimer {
        site_a: ca_idx,
        site_b: cb_idx,
    };
    let r3 = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg_ge, &pot)
        .map_err(|e| format!("dcb6ge: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_dcb6ge_nom"),
            "train",
            &r3,
            op_dep,
            1,
            10,
        )?,
    )?;
    let r3_off = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg_off, &pot)
        .map_err(|e| format!("dcb6ge_off: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_dcb6ge_offaxis"),
            "train",
            &r3_off,
            op_dep,
            1,
            6,
        )?,
    )?;
    let r3_deg = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg_deg, &pot)
        .map_err(|e| format!("dcb6ge_deg: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_dcb6ge_degraded"),
            "train",
            &r3_deg,
            op_dep,
            1,
            6,
        )?,
    )?;
    let r3_ch = execute_mechanosynthetic_stroke_with_evaluator(&work, op_dep, &cfg_ch, &pot)
        .map_err(|e| format!("dcb6_ch: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report(
            &format!("{prefix}_train_dcb6_ch_nom"),
            "train",
            &r3_ch,
            op_dep,
            1,
            8,
        )?,
    )?;
    advance_or_fallback(
        &r3,
        &mut work,
        &mut rack,
        op_dep,
        &cfg_ge,
        TooltipKind::Dcb6Ge,
    )?;

    // 4. GeH3 H-Donation A & B + C/H H-Don + degraded
    if work.atoms.len() >= pre_n + 2 {
        let new_c1_sid = work.atoms[pre_n].stable_id;
        let new_c2_sid = work.atoms[pre_n + 1].stable_id;
        let c1_idx = work
            .atoms
            .iter()
            .position(|a| a.stable_id == new_c1_sid)
            .ok_or("lost c1")?;
        let op_d1 = MechanosyntheticOp::DonateHydrogen {
            target_atom: c1_idx,
        };
        let r4a = execute_mechanosynthetic_stroke_with_evaluator(&work, op_d1, &cfg_ge, &pot)
            .map_err(|e| format!("geh3_a: {e}"))?;
        save_unlabeled_core(
            out_dir,
            &carve_dft_core_from_report(
                &format!("{prefix}_train_geh3_a_nom"),
                "train",
                &r4a,
                op_d1,
                1,
                10,
            )?,
        )?;
        let r4_deg = execute_mechanosynthetic_stroke_with_evaluator(&work, op_d1, &cfg_deg, &pot)
            .map_err(|e| format!("geh3_deg: {e}"))?;
        save_unlabeled_core(
            out_dir,
            &carve_dft_core_from_report(
                &format!("{prefix}_train_geh3_degraded"),
                "train",
                &r4_deg,
                op_d1,
                1,
                6,
            )?,
        )?;
        let r4_ch = execute_mechanosynthetic_stroke_with_evaluator(&work, op_d1, &cfg_ch, &pot)
            .map_err(|e| format!("h_don_ch: {e}"))?;
        save_unlabeled_core(
            out_dir,
            &carve_dft_core_from_report(
                &format!("{prefix}_train_h_don_ch_nom"),
                "train",
                &r4_ch,
                op_d1,
                1,
                8,
            )?,
        )?;
        advance_or_fallback(
            &r4a,
            &mut work,
            &mut rack,
            op_d1,
            &cfg_ge,
            TooltipKind::HDonation,
        )?;
        if let Some(c2_idx) = work.atoms.iter().position(|a| a.stable_id == new_c2_sid) {
            let op_d2 = MechanosyntheticOp::DonateHydrogen {
                target_atom: c2_idx,
            };
            let r4b = execute_mechanosynthetic_stroke_with_evaluator(&work, op_d2, &cfg_ge, &pot)
                .map_err(|e| format!("geh3_b: {e}"))?;
            println!(
                "    [verdict] {:?} | peakF={:.2} nN | {}",
                r4b.outcome.verdict, r4b.reactive.peak_tip_force_nn, r4b.outcome.explanation
            );
            save_unlabeled_core(
                out_dir,
                &carve_dft_core_from_report(
                    &format!("{prefix}_train_geh3_b_nom"),
                    "train",
                    &r4b,
                    op_d2,
                    1,
                    8,
                )?,
            )?;
        }
    }

    // Only export held-out validation cores on initial export (not during DAgger training harvests!)
    if model_path.is_some() {
        return Ok(());
    }

    // 5. Strictly held-out validation: unseen dimer #1 @ 20 nm (0.35x arm)
    let mut work_v = seed0.clone();
    let mut rack_v = TooltipRack::new_loaded();
    let d1 = dimers[1];
    let va_sid = work_v.atoms[d1.carbon_a].stable_id;
    let vb_sid = work_v.atoms[d1.carbon_b].stable_id;
    let vh_a = d1.hydrogen_a.ok_or("missing val H_a")?;
    let cfg_val = MechanosynthConfig {
        stiffness_scale: 0.35,
        jitter_seed: 99_999,
        ..cfg_ge.clone()
    };
    let op_vha = MechanosyntheticOp::AbstractHydrogen { target_atom: vh_a };
    let vr1 = execute_mechanosynthetic_stroke_with_evaluator(&work_v, op_vha, &cfg_val, &pot)
        .map_err(|e| format!("val_h_abs: {e}"))?;
    save_unlabeled_core(
        out_dir,
        &carve_dft_core_from_report("core_val_h_abs_20nm", "val", &vr1, op_vha, 1, 8)?,
    )?;
    if vr1.outcome.verdict.is_success() {
        let _ = vr1.commit_to_assembly(&mut work_v, &mut rack_v);
        rack_v.recharge(TooltipKind::HAbstraction);
        if let Some(vb_idx) = work_v.atoms.iter().position(|a| a.stable_id == vb_sid) {
            let op_vhb = MechanosyntheticOp::AbstractHydrogen {
                target_atom: vb_idx,
            };
            let vr2 =
                execute_mechanosynthetic_stroke_with_evaluator(&work_v, op_vhb, &cfg_val, &pot)
                    .map_err(|e| format!("val_h_abs_b: {e}"))?;
            if vr2.outcome.verdict.is_success() {
                let _ = vr2.commit_to_assembly(&mut work_v, &mut rack_v);
                rack_v.recharge(TooltipKind::HAbstraction);
                if let (Some(va_i), Some(vb_i)) = (
                    work_v.atoms.iter().position(|a| a.stable_id == va_sid),
                    work_v.atoms.iter().position(|a| a.stable_id == vb_sid),
                ) {
                    let pre_v = work_v.atoms.len();
                    let op_vdep = MechanosyntheticOp::DepositDimer {
                        site_a: va_i,
                        site_b: vb_i,
                    };
                    let vr3 = execute_mechanosynthetic_stroke_with_evaluator(
                        &work_v, op_vdep, &cfg_val, &pot,
                    )
                    .map_err(|e| format!("val_dcb6ge: {e}"))?;
                    save_unlabeled_core(
                        out_dir,
                        &carve_dft_core_from_report(
                            "core_val_dcb6ge_20nm",
                            "val",
                            &vr3,
                            op_vdep,
                            1,
                            8,
                        )?,
                    )?;
                    if vr3.outcome.verdict.is_success() {
                        let _ = vr3.commit_to_assembly(&mut work_v, &mut rack_v);
                        if work_v.atoms.len() > pre_v {
                            let op_vdon = MechanosyntheticOp::DonateHydrogen { target_atom: pre_v };
                            let vr4 = execute_mechanosynthetic_stroke_with_evaluator(
                                &work_v, op_vdon, &cfg_val, &pot,
                            )
                            .map_err(|e| format!("val_geh3: {e}"))?;
                            save_unlabeled_core(
                                out_dir,
                                &carve_dft_core_from_report(
                                    "core_val_geh3_20nm",
                                    "val",
                                    &vr4,
                                    op_vdon,
                                    1,
                                    8,
                                )?,
                            )?;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn run_eval_dft_benchmark(
    model_path: &Path,
    data_dir: &Path,
    include_train: bool,
) -> Result<(), String> {
    let pot = ReactiveAcePotential::from_file(model_path)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    println!(
        "Evaluating {} (teacher: {}) against DFT benchmarks in {}",
        pot.metadata.name,
        pot.metadata.teacher,
        data_dir.display()
    );
    let mut paths: Vec<PathBuf> = fs::read_dir(data_dir)
        .map_err(|e| format!("read_dir {}: {e}", data_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    let mut tot_f_abs = 0.0_f64;
    let mut tot_f_cnt = 0usize;
    let mut tot_fa_abs = 0.0_f64;
    let mut tot_fa_cnt = 0usize;
    let mut tot_rel_e = Vec::new();
    let mut tot_bar_err = Vec::new();

    for p in paths {
        let text = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let ds: ReactiveTrajectoryDataset = match serde_json::from_str(&text) {
            Ok(d) => d,
            Err(_) => continue,
        };
        if !include_train && ds.split != "val" {
            continue;
        }
        let elems: Vec<Element> = ds
            .elements
            .iter()
            .map(|s| Element::from_symbol(s).unwrap_or(Element::C))
            .collect();
        let active_set: BTreeSet<usize> = ds.active_indices.iter().copied().collect();
        let mut pred_e = Vec::with_capacity(ds.frames.len());
        let mut true_e = Vec::with_capacity(ds.frames.len());
        let mut f_abs = 0.0_f64;
        let mut f_cnt = 0usize;
        let mut fa_abs = 0.0_f64;
        let mut fa_cnt = 0usize;

        for fr in &ds.frames {
            let pos: Vec<DVec3> = fr
                .positions
                .iter()
                .map(|c| DVec3::new(c[0], c[1], c[2]))
                .collect();
            let eval = pot
                .evaluate(&pos, &elems)
                .map_err(|e| format!("eval {}/{}: {e}", ds.name, fr.tag))?;
            pred_e.push(eval.total_energy_ev);
            true_e.push(fr.energy_ev);
            for (i, (fp, ft)) in eval.forces.iter().zip(fr.forces_ev_a.iter()).enumerate() {
                let err = (fp.x - ft[0]).abs() + (fp.y - ft[1]).abs() + (fp.z - ft[2]).abs();
                f_abs += err;
                f_cnt += 3;
                if active_set.contains(&i) {
                    fa_abs += err;
                    fa_cnt += 3;
                }
            }
        }
        tot_f_abs += f_abs;
        tot_f_cnt += f_cnt;
        tot_fa_abs += fa_abs;
        tot_fa_cnt += fa_cnt;

        let mean_p = pred_e.iter().sum::<f64>() / (pred_e.len().max(1) as f64);
        let mean_t = true_e.iter().sum::<f64>() / (true_e.len().max(1) as f64);
        let mut ds_rel = 0.0_f64;
        for (ep, et) in pred_e.iter().zip(true_e.iter()) {
            let r = ((ep - mean_p) - (et - mean_t)).abs();
            ds_rel += r;
            tot_rel_e.push(r);
        }
        ds_rel /= pred_e.len().max(1) as f64;

        let bar_t = true_e.iter().copied().fold(f64::NEG_INFINITY, f64::max) - true_e[0];
        let bar_p = pred_e.iter().copied().fold(f64::NEG_INFINITY, f64::max) - pred_e[0];
        let de_t = true_e[true_e.len() - 1] - true_e[0];
        let de_p = pred_e[pred_e.len() - 1] - pred_e[0];
        tot_bar_err.push((bar_p - bar_t).abs());

        println!(
            "  [{:5}] {:<32} | F_act={:5.1} F_all={:5.1} meV/Å | relΔE={:5.1} meV | bar={:+.3} (ref {:+.3}) dE={:+.3} (ref {:+.3}) eV",
            ds.split,
            ds.name,
            1000.0 * fa_abs / (fa_cnt.max(1) as f64),
            1000.0 * f_abs / (f_cnt.max(1) as f64),
            1000.0 * ds_rel,
            bar_p,
            bar_t,
            de_p,
            de_t,
        );
    }

    let mean_rel = if tot_rel_e.is_empty() {
        0.0
    } else {
        1000.0 * tot_rel_e.iter().sum::<f64>() / (tot_rel_e.len() as f64)
    };
    let mean_bar = if tot_bar_err.is_empty() {
        0.0
    } else {
        1000.0 * tot_bar_err.iter().sum::<f64>() / (tot_bar_err.len() as f64)
    };
    println!(
        "\nAGGREGATE: F_act={:.1} meV/Å | F_all={:.1} meV/Å | relΔE={:.1} meV | barrier_MAE={:.1} meV",
        1000.0 * tot_fa_abs / (tot_fa_cnt.max(1) as f64),
        1000.0 * tot_f_abs / (tot_f_cnt.max(1) as f64),
        mean_rel,
        mean_bar
    );
    Ok(())
}

fn run_diagnose(model_path: &Path) -> Result<(), String> {
    let pot = ReactiveAcePotential::from_file(model_path)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let fb_pot = ReactiveAcePotential::bundled_mechanosynth_chge_v1()
        .map_err(|e| format!("load v1: {e}"))?;
    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    let d0 = dimers[0];
    let c_a_sid = seed0.atoms[d0.carbon_a].stable_id;
    let c_b_sid = seed0.atoms[d0.carbon_b].stable_id;
    let h_a = d0.hydrogen_a.ok_or("no H_a")?;

    let mut work = seed0.clone();
    let mut rack = TooltipRack::new_loaded();
    let cfg = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 1.0,
        ..MechanosynthConfig::default()
    };

    let inspect = |label: &str, rep: &eutactic_phys::MechanosynthStrokeReport| {
        let asm = &rep.plan.subbox.assembly;
        let orig = &rep.plan.subbox_map.origins;
        let f0 = &rep.reactive.trajectory.frames[0].positions;
        let ff = &rep.final_positions;
        println!(
            "\n[{label}] verdict={:?} peakF={:.2} nN | {}",
            rep.outcome.verdict, rep.reactive.peak_tip_force_nn, rep.outcome.explanation
        );
        if let (Some(&t_idx), Some(&p_idx)) = (
            rep.plan.subbox_map.target_subbox_indices.first(),
            rep.plan.subbox_map.payload_subbox_indices.first(),
        ) {
            let ge_idx = asm.atoms.iter().position(|a| a.element == Element::Ge);
            let mut min_tp = f64::INFINITY;
            let mut min_f = 0usize;
            for (fi, fr) in rep.reactive.trajectory.frames.iter().enumerate() {
                let d = fr.positions[t_idx].distance(fr.positions[p_idx]);
                if d < min_tp {
                    min_tp = d;
                    min_f = fi;
                }
            }
            let ge_str = if let Some(gi) = ge_idx {
                let f_min = &rep.reactive.trajectory.frames[min_f].positions;
                format!(
                    " | at min_f={min_f}: d(t,Ge)={:.2}, d(p,Ge)={:.2} | final d(t,p)={:.2}, d(p,Ge)={:.2}",
                    f_min[t_idx].distance(f_min[gi]),
                    f_min[p_idx].distance(f_min[gi]),
                    ff[t_idx].distance(ff[p_idx]),
                    ff[p_idx].distance(ff[gi]),
                )
            } else {
                format!(" | final d(t,p)={:.2}", ff[t_idx].distance(ff[p_idx]))
            };
            println!("  geom: min d(target,payload)={min_tp:.2} Å{ge_str}");
        }
        for &(i, j) in &rep.reactive.bonds_formed_final {
            println!(
                "  +FORMED ({i}:{:?} {:?}) -- ({j}:{:?} {:?}) | d0={:.2} -> df={:.2} Å",
                asm.atoms[i].element,
                orig[i],
                asm.atoms[j].element,
                orig[j],
                f0[i].distance(f0[j]),
                ff[i].distance(ff[j])
            );
        }
        for &(i, j) in &rep.reactive.bonds_broken_final {
            println!(
                "  -BROKEN ({i}:{:?} {:?}) -- ({j}:{:?} {:?}) | d0={:.2} -> df={:.2} Å",
                asm.atoms[i].element,
                orig[i],
                asm.atoms[j].element,
                orig[j],
                f0[i].distance(f0[j]),
                ff[i].distance(ff[j])
            );
        }
    };

    let advance = |rep: &eutactic_phys::MechanosynthStrokeReport,
                   work: &mut Assembly,
                   rack: &mut TooltipRack,
                   op: MechanosyntheticOp,
                   tip: TooltipKind| {
        if rep.outcome.verdict.is_success() {
            let _ = rep.commit_to_assembly(work, rack);
            rack.recharge(tip);
        } else if let Ok(fb) =
            execute_mechanosynthetic_stroke_with_evaluator(work, op, &cfg, &fb_pot)
            && fb.outcome.verdict.is_success()
        {
            let _ = fb.commit_to_assembly(work, rack);
            rack.recharge(tip);
        }
    };

    let op1 = MechanosyntheticOp::AbstractHydrogen { target_atom: h_a };
    let r1 = execute_mechanosynthetic_stroke_with_evaluator(&work, op1, &cfg, &pot)
        .map_err(|e| e.to_string())?;
    inspect("Step 1 H-Abs A", &r1);
    advance(&r1, &mut work, &mut rack, op1, TooltipKind::HAbstraction);

    let cb = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("cb")?;
    let op2 = MechanosyntheticOp::AbstractHydrogen { target_atom: cb };
    let r2 = execute_mechanosynthetic_stroke_with_evaluator(&work, op2, &cfg, &pot)
        .map_err(|e| e.to_string())?;
    inspect("Step 2 H-Abs B", &r2);
    advance(&r2, &mut work, &mut rack, op2, TooltipKind::HAbstraction);

    let ca = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_a_sid)
        .ok_or("ca")?;
    let cb = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("cb2")?;
    let pre_n = work.atoms.len();
    let op3 = MechanosyntheticOp::DepositDimer {
        site_a: ca,
        site_b: cb,
    };
    let r3 = execute_mechanosynthetic_stroke_with_evaluator(&work, op3, &cfg, &pot)
        .map_err(|e| e.to_string())?;
    inspect("Step 3 DCB6Ge", &r3);
    advance(&r3, &mut work, &mut rack, op3, TooltipKind::Dcb6Ge);

    if work.atoms.len() >= pre_n + 2 {
        let s1 = work.atoms[pre_n].stable_id;
        let s2 = work.atoms[pre_n + 1].stable_id;
        let i1 = work
            .atoms
            .iter()
            .position(|a| a.stable_id == s1)
            .ok_or("c1")?;
        let op4a = MechanosyntheticOp::DonateHydrogen { target_atom: i1 };
        let r4a = execute_mechanosynthetic_stroke_with_evaluator(&work, op4a, &cfg, &pot)
            .map_err(|e| e.to_string())?;
        inspect("Step 4a GeH3", &r4a);
        advance(&r4a, &mut work, &mut rack, op4a, TooltipKind::HDonation);

        if let Some(i2) = work.atoms.iter().position(|a| a.stable_id == s2) {
            let op4b = MechanosyntheticOp::DonateHydrogen { target_atom: i2 };
            let r4b = execute_mechanosynthetic_stroke_with_evaluator(&work, op4b, &cfg, &pot)
                .map_err(|e| e.to_string())?;
            inspect("Step 4b GeH3", &r4b);
        }
    }
    Ok(())
}

/// Exports full `141`-atom M10 sub-box trajectories evaluated by bundled `v1` where EVERY atom
/// within `4.2 Å` of the reaction center or tooltip payload is placed in `active_indices`.
/// When passed via `--anchor-data` to `train_reactive_mechanosynth_cuda.py`, those `active_indices`
/// receive **exact `0.0` weight** (and energies/barriers receive `0.0` weight), so ONLY distant
/// spectator `(100) 2×1` slab & shank atoms act as a structural replay anchor while 100% of
/// reactive chemistry, barriers, and energies come strictly from `UKS wB97M-D3(BJ)/def2-SVP`.
fn run_export_spectator_anchors(out_dir: &Path) -> Result<(), String> {
    let pot = ReactiveAcePotential::bundled_mechanosynth_chge_v1()
        .map_err(|e| format!("load v1: {e}"))?;
    let seed0 = build_seed()?;
    let dimers = find_diamond_100_epitaxial_pairs(&seed0);
    let d0 = dimers.first().ok_or("no dimer")?;
    let c_a_sid = seed0.atoms[d0.carbon_a].stable_id;
    let c_b_sid = seed0.atoms[d0.carbon_b].stable_id;
    let h_a = d0.hydrogen_a.ok_or("no H_a")?;

    let mut work = seed0.clone();
    let mut rack = TooltipRack::new_loaded();
    let cfg = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        use_heteroatomic_ge_tips: true,
        stiffness_scale: 1.0,
        ..MechanosynthConfig::default()
    };

    let record_anchor = |name: &str,
                         asm: &Assembly,
                         op: MechanosyntheticOp,
                         c: &MechanosynthConfig,
                         stride: usize|
     -> Result<eutactic_phys::MechanosynthStrokeReport, String> {
        let rec = RecordingEvaluator::new(&pot, name, stride);
        let rep = execute_mechanosynthetic_stroke_with_evaluator(asm, op, c, &rec)
            .map_err(|e| format!("anchor {name}: {e}"))?;
        let (_, frames) = rec.take_frames();
        let sub_asm = &rep.plan.subbox.assembly;
        let orig = &rep.plan.subbox_map.origins;
        let center = rep.plan.resolved.site_center;
        let mut core_mask_indices = Vec::new();
        for (i, a) in sub_asm.atoms.iter().enumerate() {
            let near_core = a.position().distance(center) < 4.2
                || matches!(orig[i], SubboxAtomOrigin::TooltipPayload);
            if near_core {
                core_mask_indices.push(i);
            }
        }
        let ds = ReactiveTrajectoryDataset {
            name: name.to_owned(),
            split: "train".to_owned(),
            teacher: "spectator-bulk-anchor-only".to_owned(),
            elements: subbox_elements(sub_asm),
            active_indices: core_mask_indices,
            frames,
        };
        save_dataset(out_dir, &ds)?;
        Ok(rep)
    };

    let op1 = MechanosyntheticOp::AbstractHydrogen { target_atom: h_a };
    let r1 = record_anchor("anchor_h_abs_a", &work, op1, &cfg, 12)?;
    let _ = record_anchor(
        "anchor_h_abs_deg",
        &work,
        op1,
        &MechanosynthConfig {
            stiffness_scale: 0.002,
            ..cfg.clone()
        },
        20,
    )?;
    r1.commit_to_assembly(&mut work, &mut rack)
        .map_err(|e| e.to_string())?;
    rack.recharge(TooltipKind::HAbstraction);

    let cb = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("cb")?;
    let op2 = MechanosyntheticOp::AbstractHydrogen { target_atom: cb };
    let r2 = record_anchor("anchor_h_abs_b", &work, op2, &cfg, 12)?;
    r2.commit_to_assembly(&mut work, &mut rack)
        .map_err(|e| e.to_string())?;
    rack.recharge(TooltipKind::HAbstraction);

    let ca = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_a_sid)
        .ok_or("ca")?;
    let cb = work
        .atoms
        .iter()
        .position(|a| a.stable_id == c_b_sid)
        .ok_or("cb2")?;
    let pre_n = work.atoms.len();
    let op3 = MechanosyntheticOp::DepositDimer {
        site_a: ca,
        site_b: cb,
    };
    let r3 = record_anchor("anchor_dcb6ge", &work, op3, &cfg, 12)?;
    let _ = record_anchor(
        "anchor_dcb6_ch",
        &work,
        op3,
        &MechanosynthConfig {
            use_heteroatomic_ge_tips: false,
            ..cfg.clone()
        },
        16,
    )?;
    r3.commit_to_assembly(&mut work, &mut rack)
        .map_err(|e| e.to_string())?;
    rack.recharge(TooltipKind::Dcb6Ge);

    if work.atoms.len() >= pre_n + 2 {
        let s1 = work.atoms[pre_n].stable_id;
        let s2 = work.atoms[pre_n + 1].stable_id;
        let i1 = work
            .atoms
            .iter()
            .position(|a| a.stable_id == s1)
            .ok_or("c1")?;
        let op4a = MechanosyntheticOp::DonateHydrogen { target_atom: i1 };
        let r4a = record_anchor("anchor_geh3_a", &work, op4a, &cfg, 12)?;
        let _ = record_anchor(
            "anchor_h_don_ch",
            &work,
            op4a,
            &MechanosynthConfig {
                use_heteroatomic_ge_tips: false,
                ..cfg.clone()
            },
            16,
        )?;
        r4a.commit_to_assembly(&mut work, &mut rack)
            .map_err(|e| e.to_string())?;
        rack.recharge(TooltipKind::HDonation);

        let i2 = work
            .atoms
            .iter()
            .position(|a| a.stable_id == s2)
            .ok_or("c2")?;
        let op4b = MechanosyntheticOp::DonateHydrogen { target_atom: i2 };
        let _ = record_anchor("anchor_geh3_b", &work, op4b, &cfg, 14)?;
    }
    Ok(())
}

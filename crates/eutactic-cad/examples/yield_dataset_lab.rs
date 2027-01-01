//! Chemical Yield & Side-Reaction Risk DFM/CAM Predictor (`EYIELD01`)
//! ground-truth dataset recorder (live `ORB-v3 + PBE-D3(BJ)`) and pure-Rust benchmark suite.
//!
//! Subcommands:
//! 1. `record-teacher <out_dir> [--mlip-url http://127.0.0.1:8765/evaluate] [--resume]`
//!    Constructs 10 diverse training crystal geometries + 3 strictly held-out unseen validation
//!    assemblies spanning terraces, step edges, corners, narrow steric trenches, tensile/compressive
//!    strain, adjacent radical crowding, `(111)` facets, and heteroatom-decorated (`F, O, N, Si,
//!    Ge, Cl`) surfaces. For each sampled `(site, tooltip, compliance, jitter_seed)`, extracts the
//!    exact 80-D $O(3)$-invariant feature vector (`extract_site_features`) and executes a live
//!    `ORB-v3 + PBE-D3(BJ)` reactive mechanosynthetic stroke to record the exact verdict
//!    (`TransferSucceeded` / `TransferFailed` / `SideReaction` | `TipDamaged`), forward activation
//!    barrier `ΔE‡`, peak tip force `nN`, reaction `ΔE`, and Freitas–Merkle `p_err`.
//! 2. `benchmark <model.eyield> <data_dir>`
//!    Evaluates `<model.eyield>` in pure Rust `f64` across all train and strictly held-out unseen
//!    validation samples, reporting 3-class accuracy, macro-F1, `P(success)` & `P(side_reaction)`
//!    AUROC, Expected Calibration Error (ECE), Brier score, barrier/force/log10(p_err) MAE &
//!    Pearson `r`, single-site latency, and exact $O(3)$/permutation invariance.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eutactic_cad::{
    FactoryTargetKind, FactoryTargetParams, PresetKind, PresetParams, build_factory_target,
    build_preset,
};
use eutactic_core::{
    Assembly, AtomFlags, BuildBudget, ChemicalYieldPredictor, ComplianceClass, ConcavePolicy,
    CrystalFrame, DfmBuildMode, DfmConfig, DfmSiteStatus, Element, Hybridization,
    MechanosyntheticOp, MechanosyntheticVerdict, Motif, PartMeta, Passivant, PassivationOptions,
    TooltipKind, VolumeExpr, YIELD_FEATURE_DIM, evaluate_site_approach, extract_site_features,
    infer_part_bonds, materialize_crystal, passivate_part,
};
use eutactic_phys::{
    BOLTZMANN_EV_PER_K, FireConfig, ForceFieldTopology, MechanosynthConfig, MlipClientConfig,
    MlipError, MlipEvaluateRequest, MlipEvaluateResponse, MlipEvaluator, MlipHttpClient,
    ReactiveAcePotential, ReactiveBackendKind, ReactiveDriveProtocol,
    execute_mechanosynthetic_stroke_with_evaluator, relax_fire_cpu,
};
use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct YieldSampleRecord {
    sample_id: String,
    template: String,
    split: String,
    tooltip: String,
    compliance: String,
    stiffness_scale: f64,
    jitter_seed: u64,
    accessibility_fraction: f32,
    offset_angstrom: f64,
    features: Vec<f64>,
    verdict_class: u8, // 0 = TransferSucceeded, 1 = TransferFailed, 2 = SideReaction / TipDamaged
    verdict_name: String,
    barrier_ev: f64,
    peak_force_nn: f64,
    delta_energy_ev: f64,
    per_step_error_prob: f64,
    log10_perr: f64,
    wall_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TemplateYieldDataset {
    template: String,
    split: String,
    teacher: String,
    records: Vec<YieldSampleRecord>,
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
                .unwrap_or_else(|| PathBuf::from("training/data_yield"));
            let mlip_url = flag_value(&args, "--mlip-url")
                .unwrap_or("http://127.0.0.1:8765/evaluate")
                .to_owned();
            let resume = args.iter().any(|a| a == "--resume");
            match run_record_teacher(&out_dir, &mlip_url, resume) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("record-teacher failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("record-hybrid") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_yield_v2"));
            let Some(weights_str) = flag_value(&args, "--reactive-weights") else {
                eprintln!(
                    "Usage: yield_dataset_lab record-hybrid <out_dir> --reactive-weights <v2.ereact> [--hetero-dir <dir>] [--resume]"
                );
                return ExitCode::from(2);
            };
            let weights_path = PathBuf::from(weights_str);
            let hetero_dir = flag_value(&args, "--hetero-dir").map(PathBuf::from);
            let resume = args.iter().any(|a| a == "--resume");
            match run_record_hybrid(&out_dir, &weights_path, hetero_dir.as_deref(), resume) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("record-hybrid failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("benchmark") => {
            let (Some(model_path), Some(data_dir)) = (
                args.get(1).map(PathBuf::from),
                args.get(2).map(PathBuf::from),
            ) else {
                eprintln!("Usage: yield_dataset_lab benchmark <model.eyield> <data_dir>");
                return ExitCode::from(2);
            };
            match run_benchmark(&model_path, &data_dir) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("benchmark failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!(
                "Usage:\n  \
                 yield_dataset_lab record-teacher <out_dir> [--mlip-url URL] [--resume]\n  \
                 yield_dataset_lab record-hybrid <out_dir> --reactive-weights <v2.ereact> [--hetero-dir DIR] [--resume]\n  \
                 yield_dataset_lab benchmark <model.eyield> <data_dir>"
            );
            ExitCode::from(2)
        }
    }
}

// ============================================================================
// Crystal Template Builders (10 Train + 3 Strictly Held-Out Validation)
// ============================================================================

fn prune_stubs(atoms: &mut Vec<eutactic_core::Atom>, part_id: u16, min_bonds: usize) {
    for _ in 0..5 {
        for a in atoms.iter_mut() {
            a.bonds.clear();
        }
        infer_part_bonds(atoms, part_id);
        let before = atoms.len();
        atoms.retain(|a| a.bond_count() >= min_bonds);
        if atoms.len() == before {
            break;
        }
    }
    for a in atoms.iter_mut() {
        a.bonds.clear();
    }
}

fn build_diamond_volume(
    name: &str,
    vol: VolumeExpr,
    frame: CrystalFrame,
    reconstruct_dimers: bool,
    relax: bool,
) -> Assembly {
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: name.to_string(),
        material_summary: "Diamondoid template".to_string(),
        visible: true,
        frozen: false,
    });
    let budget = BuildBudget::default();
    let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("materialize");
    let mut next_sid = u32::try_from(atoms.len()).unwrap_or(0) + 1;
    prune_stubs(&mut atoms, 0, 2);
    infer_part_bonds(&mut atoms, 0);
    let opts = PassivationOptions {
        reconstruct_100_dimers: reconstruct_dimers,
        dimer_axis: DVec3::new(1.0, 1.0, 0.0).normalize(),
        concave_policy: ConcavePolicy::FillWith(Element::C),
        default_passivant: Passivant::Hydrogen,
        ..PassivationOptions::default()
    };
    let _ = passivate_part(&mut atoms, 0, &opts, &mut next_sid, &budget);
    let z_min = atoms.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
    for a in &mut atoms {
        if a.pos[2] <= z_min + 2.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    asm.atoms = atoms;
    asm.next_stable_id = next_sid;

    if relax {
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let res = relax_fire_cpu(
            &topo,
            &asm.posed_positions(),
            &FireConfig {
                max_steps: 140,
                force_tol_ev_a: 0.03,
                ..FireConfig::default()
            },
        );
        for (a, p) in asm.atoms.iter_mut().zip(res.positions.iter()) {
            a.pos = [p.x, p.y, p.z];
        }
    }
    asm
}

/// Removes a list of terminal H atoms cleanly from `asm`, remapping bond indices and marking
/// their host carbons as active surface radical sites.
fn strip_hydrogens(asm: &Assembly, remove_h_indices: &[usize]) -> Assembly {
    let mut out = asm.clone();
    let mut is_removed = vec![false; out.atoms.len()];
    for &idx in remove_h_indices {
        if idx < is_removed.len() && out.atoms[idx].element == Element::H {
            is_removed[idx] = true;
            // Mark host carbon as active radical site.
            let hosts: Vec<usize> = out.atoms[idx].bonds.iter().map(|b| b.target()).collect();
            for h_c in hosts {
                if let Some(host) = out.atoms.get_mut(h_c) {
                    host.flags = host.flags.with(AtomFlags::ACTIVE_SITE);
                }
            }
        }
    }
    let mut old_to_new: Vec<Option<usize>> = vec![None; out.atoms.len()];
    let mut kept = Vec::with_capacity(out.atoms.len());
    for (old_i, a) in out.atoms.into_iter().enumerate() {
        if !is_removed[old_i] {
            old_to_new[old_i] = Some(kept.len());
            kept.push(a);
        }
    }
    for a in &mut kept {
        let remapped: Vec<_> = a
            .bonds
            .iter()
            .filter_map(|b| old_to_new[b.target()].map(|n| (n, b.order())))
            .collect();
        a.bonds.clear();
        for (nb, ord) in remapped {
            a.add_bond(nb, ord);
        }
    }
    out.atoms = kept;
    out
}

/// Substitutes selected surface passivants (H -> F/Cl) or heavy carbons (C -> Si/Ge/N/O) cleanly
/// by adjusting bond length to covalent sum and relaxing lightly with UFF FIRE.
fn substitute_atoms(asm: &Assembly, replacements: &[(usize, Element)]) -> Assembly {
    let mut out = asm.clone();
    for &(idx, new_el) in replacements {
        if idx >= out.atoms.len() {
            continue;
        }
        let host_opt = out.atoms[idx].bonds.first().map(|b| b.target());
        out.atoms[idx].element = new_el;
        if matches!(new_el, Element::F | Element::Cl) {
            out.atoms[idx].hybridization = Hybridization::Terminal;
            if let Some(h_idx) = host_opt {
                let ph = DVec3::from_array(out.atoms[h_idx].pos);
                let pa = DVec3::from_array(out.atoms[idx].pos);
                let dir = (pa - ph).normalize_or(DVec3::Z);
                let eq = out.atoms[h_idx].element.covalent_radius_angstrom()
                    + new_el.covalent_radius_angstrom();
                out.atoms[idx].pos = (ph + dir * eq).to_array();
            }
        }
    }
    let topo = ForceFieldTopology::from_assembly(&out, &[]);
    let res = relax_fire_cpu(
        &topo,
        &out.posed_positions(),
        &FireConfig {
            max_steps: 60,
            force_tol_ev_a: 0.05,
            ..FireConfig::default()
        },
    );
    for (a, p) in out.atoms.iter_mut().zip(res.positions.iter()) {
        a.pos = [p.x, p.y, p.z];
    }
    out
}

fn scale_xy_strain(asm: &Assembly, factor_xy: f64) -> Assembly {
    let mut out = asm.clone();
    for a in &mut out.atoms {
        a.pos[0] *= factor_xy;
        a.pos[1] *= factor_xy;
    }
    out
}

/// Finds top-face surface H atoms sorted by radial distance from `(0, 0)` (terrace -> edge -> corner).
fn top_surface_hydrogens(asm: &Assembly, z_thresh: f64) -> Vec<usize> {
    let mut hs: Vec<(usize, f64, f64)> = asm
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.element == Element::H && a.pos[2] >= z_thresh && !a.bonds.is_empty() {
                let host = a.bonds[0].target();
                let r_xy = (a.pos[0] * a.pos[0] + a.pos[1] * a.pos[1]).sqrt();
                let heavy_nb = asm.atoms[host]
                    .bonds
                    .iter()
                    .filter(|b| asm.atoms[b.target()].element != Element::H)
                    .count();
                Some((i, r_xy, heavy_nb as f64))
            } else {
                None
            }
        })
        .collect();
    hs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    hs.into_iter().map(|(i, _, _)| i).collect()
}

/// Finds surface carbon pairs suitable for `DepositDimer` (`2.15..2.85 Å` apart, non-bonded, both
/// having at least one bonded surface H we can strip to form a clean diradical).
fn find_surface_carbon_pairs(asm: &Assembly, z_thresh: f64) -> Vec<(usize, usize, f64)> {
    let top_cs: Vec<usize> = asm
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.element == Element::C
                && a.pos[2] >= z_thresh
                && a.bonds
                    .iter()
                    .any(|b| asm.atoms[b.target()].element == Element::H)
            {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let mut pairs = Vec::new();
    for (ii, &ca) in top_cs.iter().enumerate() {
        let pa = DVec3::from_array(asm.atoms[ca].pos);
        for &cb in top_cs.iter().skip(ii + 1) {
            if asm.atoms[ca].is_bonded_to(cb) {
                continue;
            }
            let pb = DVec3::from_array(asm.atoms[cb].pos);
            let d = pa.distance(pb);
            if (2.10..=2.90).contains(&d) && (pa.z - pb.z).abs() < 0.75 {
                let mid_r = ((0.5 * (pa.x + pb.x)).powi(2) + (0.5 * (pa.y + pb.y)).powi(2)).sqrt();
                pairs.push((ca, cb, mid_r));
            }
        }
    }
    pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
    pairs
}

fn bonded_hydrogens_of(asm: &Assembly, atom_idx: usize) -> Vec<usize> {
    asm.atoms
        .get(atom_idx)
        .map(|a| {
            a.bonds
                .iter()
                .map(|b| b.target())
                .filter(|&nb| asm.atoms.get(nb).is_some_and(|x| x.element == Element::H))
                .collect()
        })
        .unwrap_or_default()
}

/// Prepares a diradical assembly + updated `(site_a, site_b)` indices by stripping all surface H
/// from `ca` and `cb` (and optionally stripping extra neighbor H atoms for radical-crowding tests).
fn prepare_diradical_pair(
    asm: &Assembly,
    ca: usize,
    cb: usize,
    extra_strip_h: &[usize],
) -> Option<(Assembly, usize, usize)> {
    let sid_a = asm.atoms.get(ca)?.stable_id;
    let sid_b = asm.atoms.get(cb)?.stable_id;
    let mut to_strip = bonded_hydrogens_of(asm, ca);
    to_strip.extend(bonded_hydrogens_of(asm, cb));
    to_strip.extend_from_slice(extra_strip_h);
    to_strip.sort_unstable();
    to_strip.dedup();
    let stripped = strip_hydrogens(asm, &to_strip);
    let na = stripped.atoms.iter().position(|a| a.stable_id == sid_a)?;
    let nb = stripped.atoms.iter().position(|a| a.stable_id == sid_b)?;
    Some((stripped, na, nb))
}

/// Prepares a single-radical assembly + updated `target_c` index for `DonateHydrogen`.
fn prepare_single_radical(
    asm: &Assembly,
    c_idx: usize,
    extra_strip_h: &[usize],
) -> Option<(Assembly, usize)> {
    let sid_c = asm.atoms.get(c_idx)?.stable_id;
    let mut to_strip = Vec::new();
    if let Some(&first_h) = bonded_hydrogens_of(asm, c_idx).first() {
        to_strip.push(first_h);
    }
    to_strip.extend_from_slice(extra_strip_h);
    to_strip.sort_unstable();
    to_strip.dedup();
    let stripped = strip_hydrogens(asm, &to_strip);
    let nc = stripped.atoms.iter().position(|a| a.stable_id == sid_c)?;
    Some((stripped, nc))
}

#[derive(Clone)]
struct ProbeSpec {
    tag: String,
    asm: Assembly,
    op: MechanosyntheticOp,
    stiffness_scale: f64,
    jitter_seed: u64,
}

struct ChemEnergyTracker<'a, E: MlipEvaluator> {
    inner: &'a E,
    energies_ev: RefCell<Vec<f64>>,
}

impl<'a, E: MlipEvaluator> ChemEnergyTracker<'a, E> {
    fn new(inner: &'a E) -> Self {
        Self {
            inner,
            energies_ev: RefCell::new(Vec::with_capacity(320)),
        }
    }

    /// Computes smoothed pure chemical activation barrier `ΔE‡_chem` (free of driving-spring
    /// energy) and pure chemical reaction enthalpy `ΔE_rxn` from the recorded MLIP energy curve.
    fn barrier_and_delta_e(
        &self,
        quench_steps: usize,
        approach_plus_dwell_steps: usize,
    ) -> (f64, f64) {
        let es = self.energies_ev.borrow();
        if es.len() < 4 {
            return (0.0, 0.0);
        }
        // Index `quench_steps` is the post-Stage-0 quenched equilibrium pose before driven approach.
        let i0 = quench_steps.min(es.len().saturating_sub(1));
        let e0 = es[i0];
        let i_end_dwell = (i0 + approach_plus_dwell_steps).min(es.len());

        // 5-step moving average smooths 80 K thermal kinetic fluctuations while preserving the
        // true chemical transition-state / steric-compression peak.
        let mut e_peak = e0;
        if i_end_dwell > i0 {
            for k in i0..i_end_dwell {
                let lo = k.saturating_sub(2).max(i0);
                let hi = (k + 3).min(i_end_dwell);
                let avg = es[lo..hi].iter().sum::<f64>() / ((hi - lo) as f64);
                if avg > e_peak {
                    e_peak = avg;
                }
            }
        }
        let barrier_ev = (e_peak - e0).clamp(0.0, 10.0);
        let e_final = *es.last().unwrap_or(&e0);
        let delta_e = (e_final - e0).clamp(-15.0, 15.0);
        (barrier_ev, delta_e)
    }
}

impl<E: MlipEvaluator> MlipEvaluator for ChemEnergyTracker<'_, E> {
    fn model_label(&self) -> String {
        self.inner.model_label()
    }

    fn evaluate(&self, request: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError> {
        let resp = self.inner.evaluate(request)?;
        self.energies_ev.borrow_mut().push(resp.energy_ev);
        Ok(resp)
    }
}

/// Derives a physics-grounded Freitas–Merkle per-step defect probability `p_err` directly from
/// the live `ORB-v3 + PBE-D3(BJ)` stroke verdict, measured forward barrier `ΔE‡`, peak tip force,
/// steric tightness, and thermal jitter amplitude.
fn compute_physics_perr(
    verdict: MechanosyntheticVerdict,
    tooltip: TooltipKind,
    barrier_ev: f64,
    peak_force_nn: f64,
    accessibility: f32,
    stiffness_scale: f64,
) -> f64 {
    match verdict {
        MechanosyntheticVerdict::SideReaction | MechanosyntheticVerdict::TipDamaged => {
            // Unwanted covalent side reaction or tip damage is a critical defect.
            (0.82 + 0.16 * (1.0 - f64::from(accessibility).clamp(0.0, 1.0))).clamp(0.75, 0.99)
        }
        MechanosyntheticVerdict::TransferFailed => {
            // Benign failed transfer still requires retry / causes a missed-placement defect.
            (0.45 + 0.35 * (1.0 - f64::from(accessibility).clamp(0.0, 1.0))).clamp(0.35, 0.90)
        }
        MechanosyntheticVerdict::TransferSucceeded => {
            // Nominal competing side-reaction selectivity ceiling (Freitas–Merkle ~1.05–1.18 eV).
            let side_ceiling = match tooltip {
                TooltipKind::HAbstraction => 1.18,
                TooltipKind::Dcb6Ge => 1.12,
                TooltipKind::HDonation => 1.08,
            };
            // Measured barrier excess, excessive steric force, tight cone, and soft-arm thermal
            // excursion erode the competing selectivity margin ΔΔE‡ = E‡_side - E‡_fwd.
            let barrier_pen = (barrier_ev - 0.15).clamp(0.0, 0.95) * 0.32;
            let force_pen = ((peak_force_nn - 45.0).max(0.0) / 140.0).clamp(0.0, 0.25);
            let steric_pen = (1.0 - f64::from(accessibility).clamp(0.0, 1.0)).powi(2) * 0.30;
            let k_pen = (-(stiffness_scale.clamp(1e-4, 1.0)).log10() * 0.16).clamp(0.0, 0.55);
            let margin_ev = (side_ceiling - barrier_pen - force_pen - steric_pen - k_pen).max(0.05);
            let kbt = BOLTZMANN_EV_PER_K * 300.0;
            (-margin_ev / kbt).exp().clamp(1.0e-15, 0.45)
        }
    }
}

fn execute_probe<E: MlipEvaluator>(
    client: &E,
    template: &str,
    split: &str,
    probe: &ProbeSpec,
) -> Option<YieldSampleRecord> {
    let t0 = Instant::now();
    let tooltip = probe.op.tooltip_kind();
    let compliance = ComplianceClass::from_stiffness_scale(probe.stiffness_scale);

    let target_atoms: Vec<usize> = match probe.op {
        MechanosyntheticOp::AbstractHydrogen { target_atom }
        | MechanosyntheticOp::DonateHydrogen { target_atom } => vec![target_atom],
        MechanosyntheticOp::DepositDimer { site_a, site_b } => vec![site_a, site_b],
        MechanosyntheticOp::RechargeTooltip { .. } => return None,
    };
    let probe_atom = target_atoms[0];

    let dfm_cfg = DfmConfig {
        tooltip,
        mode: DfmBuildMode::FinalState,
        approach_rays: 26,
        ..DfmConfig::default()
    };
    let cone = evaluate_site_approach(&probe.asm, probe_atom, &dfm_cfg)?;
    if cone.status == DfmSiteStatus::Blocked {
        // Sterically blocked sites are handled deterministically without invoking MLIP.
        return None;
    }
    let approach_dir = cone.best_approach_dir.map(DVec3::from_array);

    // Extract the EXACT 80-D feature vector before running live ORB-v3 reactive physics!
    let features = extract_site_features(
        &probe.asm,
        &target_atoms,
        tooltip,
        compliance,
        probe.stiffness_scale,
        cone.accessibility_fraction,
        approach_dir,
    );

    let cfg = MechanosynthConfig {
        backend: ReactiveBackendKind::MlipHttp,
        stiffness_scale: probe.stiffness_scale,
        jitter_seed: probe.jitter_seed,
        enable_thermal_jitter_offset: true,
        use_heteroatomic_ge_tips: true,
        protocol: ReactiveDriveProtocol {
            temperature_k: 80.0,
            timestep_ps: 0.0005,
            mlip_frames_per_stage: 6,
            mlip_relax_substeps: 14,
            ..ReactiveDriveProtocol::default()
        },
        ..MechanosynthConfig::default()
    };

    let tracker = ChemEnergyTracker::new(client);
    let rep = match execute_mechanosynthetic_stroke_with_evaluator(
        &probe.asm, probe.op, &cfg, &tracker,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("    [skip] {template}/{}: {err}", probe.tag);
            return None;
        }
    };

    let verdict = rep.outcome.verdict;
    let verdict_class = match verdict {
        MechanosyntheticVerdict::TransferSucceeded => 0,
        MechanosyntheticVerdict::TransferFailed => 1,
        MechanosyntheticVerdict::SideReaction | MechanosyntheticVerdict::TipDamaged => 2,
    };
    // Match `run_evaluator_reactive_subbox` step counts: quench = substeps.min(20),
    // approach + dwell = (n_stage + (n_stage/2).max(1)) * substeps.
    let quench_steps = cfg.protocol.mlip_relax_substeps.min(20);
    let app_dwell_steps = (cfg.protocol.mlip_frames_per_stage
        + (cfg.protocol.mlip_frames_per_stage / 2).max(1))
        * cfg.protocol.mlip_relax_substeps;
    let (barrier_ev, delta_energy_ev) = tracker.barrier_and_delta_e(quench_steps, app_dwell_steps);
    let peak_force_nn = rep.reactive.peak_tip_force_nn.clamp(0.0, 400.0);
    let per_step_error_prob = compute_physics_perr(
        verdict,
        tooltip,
        barrier_ev,
        peak_force_nn,
        cone.accessibility_fraction,
        probe.stiffness_scale,
    );
    let wall_s = t0.elapsed().as_secs_f64();

    println!(
        "    [{split:5}] {:<34} | {:<11} k={:<5.3} acc={:.2} off={:.2}Å -> {:<17} | dE‡={:.2}eV F={:>5.1}nN p_err={:.1e} ({:.1}s)",
        probe.tag,
        tooltip.cli_slug(),
        probe.stiffness_scale,
        cone.accessibility_fraction,
        rep.plan.sampled_offset_angstrom.length(),
        verdict.display_name(),
        barrier_ev,
        peak_force_nn,
        per_step_error_prob,
        wall_s
    );

    Some(YieldSampleRecord {
        sample_id: format!("{template}__{}", probe.tag),
        template: template.to_string(),
        split: split.to_string(),
        tooltip: tooltip.cli_slug().to_string(),
        compliance: compliance.short_tag().to_string(),
        stiffness_scale: probe.stiffness_scale,
        jitter_seed: probe.jitter_seed,
        accessibility_fraction: cone.accessibility_fraction,
        offset_angstrom: rep.plan.sampled_offset_angstrom.length(),
        features: features.to_vec(),
        verdict_class,
        verdict_name: verdict.display_name().to_string(),
        barrier_ev,
        peak_force_nn,
        delta_energy_ev,
        per_step_error_prob,
        log10_perr: per_step_error_prob.log10().clamp(-15.0, 0.0),
        wall_s,
    })
}

fn build_all_template_probes() -> Vec<(String, String, Vec<ProbeSpec>)> {
    let mut suite: Vec<(String, String, Vec<ProbeSpec>)> = Vec::new();
    let frame_100 = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let scales_full = [1.0, 0.35, 0.04, 0.002];

    // ------------------------------------------------------------------------
    // TRAIN 1: Flat (100) 2×1 Diamond Terrace (all 3 tooltips × full compliance curve + multi-seed)
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_diamond_100_terrace",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let pairs = find_surface_carbon_pairs(&slab, z_max - 2.3);
        let mut probes = Vec::new();

        if let Some(&h0) = hs.first() {
            for (si, &k) in [1.0, 0.35, 0.08, 0.025, 0.008, 0.002].iter().enumerate() {
                let n_seeds = if k <= 0.10 { 2 } else { 1 };
                for sd in 0..n_seeds {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_terrace_k{si}_s{sd}"),
                        asm: slab.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                        stiffness_scale: k,
                        jitter_seed: 1001 + (si as u64) * 37 + (sd as u64) * 97,
                    });
                }
            }
        }
        if let Some(&(ca, cb, _)) = pairs.first()
            && let Some((dirad, ia, ib)) = prepare_diradical_pair(&slab, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.06, 0.015, 0.002].iter().enumerate() {
                let n_seeds = if k <= 0.08 { 2 } else { 1 };
                for sd in 0..n_seeds {
                    probes.push(ProbeSpec {
                        tag: format!("c2_dep_terrace_k{si}_s{sd}"),
                        asm: dirad.clone(),
                        op: MechanosyntheticOp::DepositDimer {
                            site_a: ia,
                            site_b: ib,
                        },
                        stiffness_scale: k,
                        jitter_seed: 2001 + (si as u64) * 41 + (sd as u64) * 113,
                    });
                }
            }
            if let Some((srad, ic)) = prepare_single_radical(&slab, ca, &[]) {
                for (si, &k) in [1.0, 0.35, 0.05, 0.012, 0.002].iter().enumerate() {
                    let n_seeds = if k <= 0.06 { 2 } else { 1 };
                    for sd in 0..n_seeds {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_terrace_k{si}_s{sd}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 3001 + (si as u64) * 53 + (sd as u64) * 131,
                        });
                    }
                }
            }
        }
        suite.push(("train_diamond_100_terrace".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 2: Narrow Diamond Rod — Step Edges & Corners
    // ------------------------------------------------------------------------
    {
        let rod = build_diamond_volume(
            "train_diamond_rod_edges",
            VolumeExpr::aabb(DVec3::new(-5.4, -5.4, 0.0), DVec3::new(5.4, 5.4, 9.0)),
            frame_100.clone(),
            false,
            true,
        );
        let z_max = rod
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&rod, z_max - 1.3);
        let pairs = find_surface_carbon_pairs(&rod, z_max - 2.3);
        let mut probes = Vec::new();
        // Pick outer step-edge and outermost corner hydrogens.
        let edge_h = hs.get(hs.len() * 2 / 3).copied();
        let corner_h = hs.last().copied();
        for (lbl, h_opt) in [("edge", edge_h), ("corner", corner_h)] {
            if let Some(hi) = h_opt {
                for (si, &k) in scales_full.iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: rod.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 4100 + (si as u64) * 29 + (hi as u64),
                    });
                }
                if let Some(host_c) = rod.atoms[hi].bonds.first().map(|b| b.target())
                    && let Some((srad, ic)) = prepare_single_radical(&rod, host_c, &[])
                {
                    for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_{lbl}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 4300 + (si as u64) * 31 + (ic as u64),
                        });
                    }
                }
            }
        }
        if let Some(&(ca, cb, _)) = pairs.last()
            && let Some((dirad, ia, ib)) = prepare_diradical_pair(&rod, ca, cb, &[])
        {
            for (si, &k) in scales_full.iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_edge_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 4500 + (si as u64) * 43,
                });
            }
        }
        suite.push(("train_diamond_rod_edges".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 3: Two-Tier Stepped Mesa (upper step rim + lower concave step riser)
    // ------------------------------------------------------------------------
    {
        let base = VolumeExpr::aabb(DVec3::new(-8.0, -7.2, 0.0), DVec3::new(8.0, 7.2, 5.4));
        let step = VolumeExpr::aabb(DVec3::new(-8.0, -7.2, 5.0), DVec3::new(0.0, 7.2, 10.6));
        let mesa = build_diamond_volume(
            "train_stepped_mesa",
            base.union(step),
            frame_100.clone(),
            false,
            true,
        );
        let mut probes = Vec::new();
        // Lower-terrace H right next to the vertical step riser (x in 0.5..3.2, z ~ 5.5..6.8): strong lateral wall!
        let riser_h = mesa
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0] > 0.5
                    && a.pos[0] < 3.6
                    && a.pos[1].abs() < 3.5
                    && a.pos[2] > 4.8
                    && a.pos[2] < 7.2
            })
            .min_by(|a, b| a.1.pos[0].total_cmp(&b.1.pos[0]))
            .map(|(i, _)| i);
        // Upper step-edge H right on the cliff edge (x in -2.5..0.5, z > 10.0)
        let cliff_h = mesa
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0] > -2.5
                    && a.pos[0] < 0.8
                    && a.pos[1].abs() < 3.5
                    && a.pos[2] > 10.0
            })
            .max_by(|a, b| a.1.pos[0].total_cmp(&b.1.pos[0]))
            .map(|(i, _)| i);

        for (lbl, h_opt) in [("riser", riser_h), ("cliff", cliff_h)] {
            if let Some(hi) = h_opt {
                for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: mesa.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 5100 + (si as u64) * 37 + (hi as u64),
                    });
                }
                if let Some(hc) = mesa.atoms[hi].bonds.first().map(|b| b.target())
                    && let Some((srad, ic)) = prepare_single_radical(&mesa, hc, &[])
                {
                    for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_{lbl}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 5300 + (si as u64) * 41 + (ic as u64),
                        });
                    }
                }
            }
        }
        // Dimer pair near the lower riser (tight wall clearance for DCB6Ge!)
        let riser_pairs = find_surface_carbon_pairs(&mesa, 4.4);
        if let Some(&(ca, cb, _)) = riser_pairs.iter().find(|&&(ca, cb, _)| {
            let mx = 0.5 * (mesa.atoms[ca].pos[0] + mesa.atoms[cb].pos[0]);
            let mz = 0.5 * (mesa.atoms[ca].pos[2] + mesa.atoms[cb].pos[2]);
            mx > 0.4 && mx < 4.2 && mz < 6.8
        }) && let Some((dirad, ia, ib)) = prepare_diradical_pair(&mesa, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_riser_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 5500 + (si as u64) * 59,
                });
            }
        }
        suite.push(("train_stepped_mesa".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 4: Narrow Steric Trench / Pocket (recessed walls -> Tight 5-axis approach)
    // ------------------------------------------------------------------------
    {
        let outer = VolumeExpr::aabb(DVec3::new(-9.0, -7.2, 0.0), DVec3::new(9.0, 7.2, 10.6));
        let groove = VolumeExpr::aabb(DVec3::new(-3.2, -9.0, 4.6), DVec3::new(3.2, 9.0, 12.0));
        let trench = build_diamond_volume(
            "train_narrow_trench",
            outer.difference(groove),
            frame_100.clone(),
            false,
            true,
        );
        let mut probes = Vec::new();
        // Trench floor H atoms (`|x| < 2.2`, `z in 4.0..6.5`) — flanked on both ±X sides by 5 Å walls!
        let floor_hs: Vec<usize> = trench
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0].abs() < 2.4
                    && a.pos[1].abs() < 3.0
                    && a.pos[2] > 3.8
                    && a.pos[2] < 6.8
            })
            .map(|(i, _)| i)
            .collect();
        if let Some(&h_floor) = floor_hs.first() {
            for (si, &k) in [1.0, 0.35, 0.05, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_trench_floor_k{si}"),
                    asm: trench.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen {
                        target_atom: h_floor,
                    },
                    stiffness_scale: k,
                    jitter_seed: 6100 + (si as u64) * 37,
                });
            }
            if let Some(hc) = trench.atoms[h_floor].bonds.first().map(|b| b.target())
                && let Some((srad, ic)) = prepare_single_radical(&trench, hc, &[])
            {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_trench_floor_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 6300 + (si as u64) * 43,
                    });
                }
            }
        }
        // Also probe a trench floor dimer pair for DCB6Ge in a narrow channel!
        let floor_pairs = find_surface_carbon_pairs(&trench, 3.6);
        if let Some(&(ca, cb, _)) = floor_pairs.iter().find(|&&(ca, cb, _)| {
            let mx = 0.5 * (trench.atoms[ca].pos[0] + trench.atoms[cb].pos[0]);
            let mz = 0.5 * (trench.atoms[ca].pos[2] + trench.atoms[cb].pos[2]);
            mx.abs() < 2.2 && mz < 6.0
        }) && let Some((dirad, ia, ib)) = prepare_diradical_pair(&trench, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_trench_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 6500 + (si as u64) * 53,
                });
            }
        }
        suite.push(("train_narrow_trench".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 5 & 6: Strained Diamond Slabs (+5.5% Tensile & -5.5% Compressive)
    // ------------------------------------------------------------------------
    {
        let base_slab = build_diamond_volume(
            "train_strained_base",
            VolumeExpr::aabb(DVec3::new(-7.2, -7.2, -4.0), DVec3::new(7.2, 7.2, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        for (name, factor, seed_base) in [
            ("train_strained_tensile", 1.055_f64, 7100u64),
            ("train_strained_compressive", 0.945_f64, 7600u64),
        ] {
            let strained = scale_xy_strain(&base_slab, factor);
            let z_max = strained
                .atoms
                .iter()
                .map(|a| a.pos[2])
                .fold(f64::NEG_INFINITY, f64::max);
            let hs = top_surface_hydrogens(&strained, z_max - 1.2);
            let pairs = find_surface_carbon_pairs(&strained, z_max - 2.3);
            let mut probes = Vec::new();
            if let Some(&h0) = hs.first() {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_strain_k{si}"),
                        asm: strained.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                        stiffness_scale: k,
                        jitter_seed: seed_base + (si as u64) * 29,
                    });
                }
            }
            if let Some(&(ca, cb, _)) = pairs.first() {
                if let Some((dirad, ia, ib)) = prepare_diradical_pair(&strained, ca, cb, &[]) {
                    for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("c2_dep_strain_k{si}"),
                            asm: dirad.clone(),
                            op: MechanosyntheticOp::DepositDimer {
                                site_a: ia,
                                site_b: ib,
                            },
                            stiffness_scale: k,
                            jitter_seed: seed_base + 100 + (si as u64) * 31,
                        });
                    }
                }
                if let Some((srad, ic)) = prepare_single_radical(&strained, ca, &[]) {
                    for (si, &k) in [1.0, 0.35].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_strain_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: seed_base + 200 + (si as u64) * 37,
                        });
                    }
                }
            }
            suite.push((name.into(), "train".into(), probes));
        }
    }

    // ------------------------------------------------------------------------
    // TRAIN 7: Adjacent Open-Radical Crowding (1, 2, 3 pre-stripped neighboring radicals!)
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_adjacent_radicals",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h_center) = hs.first() {
            let p0 = DVec3::from_array(slab.atoms[h_center].pos);
            let sid_h0 = slab.atoms[h_center].stable_id;
            let host_c0 = slab.atoms[h_center].bonds[0].target();
            let sid_c0 = slab.atoms[host_c0].stable_id;

            let mut near_hs: Vec<(usize, f64)> = hs
                .iter()
                .copied()
                .filter(|&h| h != h_center)
                .map(|h| (h, DVec3::from_array(slab.atoms[h].pos).distance(p0)))
                .collect();
            near_hs.sort_by(|a, b| a.1.total_cmp(&b.1));

            for n_rad in [1usize, 2, 3] {
                let to_strip: Vec<usize> = near_hs.iter().take(n_rad).map(|&(h, _)| h).collect();
                let crowded = strip_hydrogens(&slab, &to_strip);
                if let Some(h_now) = crowded.atoms.iter().position(|a| a.stable_id == sid_h0) {
                    for (si, &k) in [1.0, 0.35, 0.02].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_abs_rad{n_rad}_k{si}"),
                            asm: crowded.clone(),
                            op: MechanosyntheticOp::AbstractHydrogen { target_atom: h_now },
                            stiffness_scale: k,
                            jitter_seed: 8100 + (n_rad as u64) * 100 + (si as u64) * 23,
                        });
                    }
                }
                if let Some(c_now) = crowded.atoms.iter().position(|a| a.stable_id == sid_c0)
                    && let Some((srad, ic)) = prepare_single_radical(&crowded, c_now, &[])
                {
                    for (si, &k) in [1.0, 0.35].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_rad{n_rad}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 8500 + (n_rad as u64) * 100 + (si as u64) * 29,
                        });
                    }
                }
            }
            // Crowded C2 dimer deposition with 2 extra neighboring open radicals right beside the pair!
            let pairs = find_surface_carbon_pairs(&slab, z_max - 2.3);
            if let Some(&(ca, cb, _)) = pairs.first() {
                let mid = 0.5
                    * (DVec3::from_array(slab.atoms[ca].pos)
                        + DVec3::from_array(slab.atoms[cb].pos));
                let mut pair_near_hs: Vec<(usize, f64)> = hs
                    .iter()
                    .copied()
                    .filter(|&h| {
                        let hc = slab.atoms[h].bonds[0].target();
                        hc != ca && hc != cb
                    })
                    .map(|h| (h, DVec3::from_array(slab.atoms[h].pos).distance(mid)))
                    .collect();
                pair_near_hs.sort_by(|a, b| a.1.total_cmp(&b.1));
                let extra: Vec<usize> = pair_near_hs.iter().take(2).map(|&(h, _)| h).collect();
                if let Some((dirad_crowd, ia, ib)) = prepare_diradical_pair(&slab, ca, cb, &extra) {
                    for (si, &k) in [1.0, 0.35, 0.03].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("c2_dep_rad_crowd_k{si}"),
                            asm: dirad_crowd.clone(),
                            op: MechanosyntheticOp::DepositDimer {
                                site_a: ia,
                                site_b: ib,
                            },
                            stiffness_scale: k,
                            jitter_seed: 8900 + (si as u64) * 37,
                        });
                    }
                }
            }
        }
        suite.push(("train_adjacent_radicals".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 8: Fluorinated Diamond Surface (nearby F passivants -> polar & steric shift)
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_fluorinated_surface",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h0) = hs.first() {
            let p0 = DVec3::from_array(slab.atoms[h0].pos);
            let mut near_hs: Vec<(usize, f64)> = hs
                .iter()
                .copied()
                .filter(|&h| h != h0)
                .map(|h| (h, DVec3::from_array(slab.atoms[h].pos).distance(p0)))
                .collect();
            near_hs.sort_by(|a, b| a.1.total_cmp(&b.1));
            // Replace 4 surrounding H atoms with Fluorine (keeping target h0 as H).
            let reps: Vec<(usize, Element)> = near_hs
                .iter()
                .take(4)
                .map(|&(h, _)| (h, Element::F))
                .collect();
            let f_slab = substitute_atoms(&slab, &reps);
            for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_f_ring_k{si}"),
                    asm: f_slab.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 9100 + (si as u64) * 31,
                });
            }
            if let Some(hc) = f_slab.atoms[h0].bonds.first().map(|b| b.target())
                && let Some((srad, ic)) = prepare_single_radical(&f_slab, hc, &[])
            {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_f_ring_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 9300 + (si as u64) * 37,
                    });
                }
            }
            let pairs = find_surface_carbon_pairs(&f_slab, z_max - 2.3);
            if let Some(&(ca, cb, _)) = pairs.first()
                && let Some((dirad, ia, ib)) = prepare_diradical_pair(&f_slab, ca, cb, &[])
            {
                for (si, &k) in [1.0, 0.35].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("c2_dep_f_ring_k{si}"),
                        asm: dirad.clone(),
                        op: MechanosyntheticOp::DepositDimer {
                            site_a: ia,
                            site_b: ib,
                        },
                        stiffness_scale: k,
                        jitter_seed: 9500 + (si as u64) * 41,
                    });
                }
            }
        }
        suite.push(("train_fluorinated_surface".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 9: Oxygen / Nitrogen / Sulfur Substituted Surface
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_oxygen_nitrogen_surface",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h0) = hs.first() {
            let host0 = slab.atoms[h0].bonds[0].target();
            let p0 = DVec3::from_array(slab.atoms[host0].pos);
            // Substitute two nearby subsurface/adjacent carbons with N and O (2-hop heteroatom neighbors).
            let mut near_cs: Vec<(usize, f64)> = slab
                .atoms
                .iter()
                .enumerate()
                .filter(|&(i, a)| {
                    i != host0 && a.element == Element::C && !a.flags.contains(AtomFlags::FROZEN)
                })
                .map(|(i, a)| (i, DVec3::from_array(a.pos).distance(p0)))
                .filter(|&(_, d)| d > 1.2 && d < 3.5)
                .collect();
            near_cs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut reps = Vec::new();
            if let Some(&(c1, _)) = near_cs.first() {
                reps.push((c1, Element::N));
            }
            if let Some(&(c2, _)) = near_cs.get(1) {
                reps.push((c2, Element::O));
            }
            if let Some(&(c3, _)) = near_cs.get(2) {
                reps.push((c3, Element::S));
            }
            let no_slab = substitute_atoms(&slab, &reps);
            for (si, &k) in [1.0, 0.35, 0.02, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_nos_doped_k{si}"),
                    asm: no_slab.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 10100 + (si as u64) * 31,
                });
            }
            if let Some((srad, ic)) = prepare_single_radical(&no_slab, host0, &[]) {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_nos_doped_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 10300 + (si as u64) * 37,
                    });
                }
            }
        }
        suite.push((
            "train_oxygen_nitrogen_surface".into(),
            "train".into(),
            probes,
        ));
    }

    // ------------------------------------------------------------------------
    // TRAIN 10: Silicon/Germanium-Doped Surface + (111) Diamond Facet
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_sige_and_111",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h0) = hs.first() {
            let host0 = slab.atoms[h0].bonds[0].target();
            let p0 = DVec3::from_array(slab.atoms[host0].pos);
            let mut near_cs: Vec<(usize, f64)> = slab
                .atoms
                .iter()
                .enumerate()
                .filter(|&(i, a)| {
                    i != host0 && a.element == Element::C && !a.flags.contains(AtomFlags::FROZEN)
                })
                .map(|(i, a)| (i, DVec3::from_array(a.pos).distance(p0)))
                .filter(|&(_, d)| d > 1.2 && d < 3.4)
                .collect();
            near_cs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut reps = Vec::new();
            if let Some(&(c1, _)) = near_cs.first() {
                reps.push((c1, Element::Si));
            }
            if let Some(&(c2, _)) = near_cs.get(1) {
                reps.push((c2, Element::Ge));
            }
            let sige_slab = substitute_atoms(&slab, &reps);
            for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_sige_k{si}"),
                    asm: sige_slab.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 11100 + (si as u64) * 29,
                });
            }
            if let Some((srad, ic)) = prepare_single_radical(&sige_slab, host0, &[]) {
                for (si, &k) in [1.0, 0.35].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_sige_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 11300 + (si as u64) * 31,
                    });
                }
            }
        }
        // Also add (111)-oriented diamond slab sites!
        let deg_54_7 = (1.0_f64 / 3.0_f64.sqrt()).acos();
        let rot_111 = DQuat::from_axis_angle(DVec3::new(1.0, -1.0, 0.0).normalize(), deg_54_7);
        let frame_111 = CrystalFrame {
            motif: Motif::cubic_diamond(3.567),
            transform: eutactic_core::RigidTransform {
                translation: DVec3::ZERO,
                rotation: rot_111,
            },
        };
        let slab_111 = build_diamond_volume(
            "train_diamond_111",
            VolumeExpr::aabb(DVec3::new(-7.4, -7.4, -4.0), DVec3::new(7.4, 7.4, 3.2)),
            frame_111,
            false,
            true,
        );
        let z111 = slab_111
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs_111 = top_surface_hydrogens(&slab_111, z111 - 1.0);
        if let Some(&h0) = hs_111.first() {
            for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_111_k{si}"),
                    asm: slab_111.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 11500 + (si as u64) * 37,
                });
            }
            if let Some(hc) = slab_111.atoms[h0].bonds.first().map(|b| b.target())
                && let Some((srad, ic)) = prepare_single_radical(&slab_111, hc, &[])
            {
                for (si, &k) in [1.0, 0.35].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_111_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 11700 + (si as u64) * 41,
                    });
                }
            }
        }
        suite.push(("train_sige_and_111".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 11: Stepped Riser & Lower-Shelf Occlusion (low acc 0.05..0.22 next to vertical wall)
    // ------------------------------------------------------------------------
    {
        let base = VolumeExpr::aabb(DVec3::new(-9.0, -7.2, 0.0), DVec3::new(9.0, 7.2, 5.4));
        let turret = VolumeExpr::aabb(DVec3::new(-9.0, -7.2, 5.0), DVec3::new(-0.4, 7.2, 11.4));
        let shelf = build_diamond_volume(
            "train_v2_riser_and_shelf",
            base.union(turret),
            frame_100.clone(),
            false,
            true,
        );
        let mut probes = Vec::new();
        // Lower-shelf hydrogens near the vertical turret wall (x > 0.0, z around 4.5..7.5).
        let mut shelf_hs: Vec<(usize, f64)> = shelf
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0] > 0.0
                    && a.pos[0] < 6.0
                    && a.pos[1].abs() < 4.0
                    && a.pos[2] > 4.2
                    && a.pos[2] < 7.8
            })
            .map(|(i, a)| (i, a.pos[0]))
            .collect();
        shelf_hs.sort_by(|a, b| a.1.total_cmp(&b.1));
        let tight_shelf = shelf_hs.first().map(|&(i, _)| i);
        let mid_shelf = shelf_hs.get(shelf_hs.len() / 2).map(|&(i, _)| i);
        for (lbl, h_opt) in [("tight_shelf", tight_shelf), ("mid_shelf", mid_shelf)] {
            if let Some(hi) = h_opt {
                for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: shelf.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 12100 + (si as u64) * 31 + (hi as u64),
                    });
                }
                if let Some(hc) = shelf.atoms[hi].bonds.first().map(|b| b.target())
                    && let Some((srad, ic)) = prepare_single_radical(&shelf, hc, &[])
                {
                    for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_{lbl}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 12300 + (si as u64) * 37 + (ic as u64),
                        });
                    }
                }
            }
        }
        // Dimer pair on the lower shelf next to the wall.
        let shelf_pairs = find_surface_carbon_pairs(&shelf, 3.8);
        if let Some(&(ca, cb, _)) = shelf_pairs.iter().find(|&&(ca, cb, _)| {
            let mx = 0.5 * (shelf.atoms[ca].pos[0] + shelf.atoms[cb].pos[0]);
            let mz = 0.5 * (shelf.atoms[ca].pos[2] + shelf.atoms[cb].pos[2]);
            mx > 0.2 && mx < 5.5 && mz < 7.2
        }) && let Some((dirad, ia, ib)) = prepare_diradical_pair(&shelf, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_shelf_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 12500 + (si as u64) * 43,
                });
            }
        }
        suite.push(("train_v2_riser_and_shelf".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 12: Grooved Slot Floor + Upper Rim (H-Abs, H-Don, DCB6Ge)
    // ------------------------------------------------------------------------
    {
        let outer = VolumeExpr::aabb(DVec3::new(-9.6, -7.2, 0.0), DVec3::new(9.6, 7.2, 10.2));
        let slot = VolumeExpr::aabb(DVec3::new(-4.0, -9.0, 4.4), DVec3::new(4.0, 9.0, 12.0));
        let grooved = build_diamond_volume(
            "train_v2_groove_and_slot",
            outer.difference(slot),
            frame_100.clone(),
            false,
            true,
        );
        let z_max = grooved
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probes = Vec::new();
        let floor_h = grooved
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0].abs() < 3.0
                    && a.pos[1].abs() < 3.0
                    && a.pos[2] > 3.5
                    && a.pos[2] < 7.0
            })
            .min_by(|a, b| a.1.pos[0].abs().total_cmp(&b.1.pos[0].abs()))
            .map(|(i, _)| i);
        let wall_adj_h = grooved
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0].abs() > 1.8
                    && a.pos[0].abs() < 3.8
                    && a.pos[1].abs() < 3.5
                    && a.pos[2] > 3.5
                    && a.pos[2] < 7.2
            })
            .max_by(|a, b| a.1.pos[0].abs().total_cmp(&b.1.pos[0].abs()))
            .map(|(i, _)| i);
        let rim_h = top_surface_hydrogens(&grooved, z_max - 1.2)
            .first()
            .copied();
        for (lbl, h_opt) in [
            ("slot_floor", floor_h),
            ("slot_wall", wall_adj_h),
            ("slot_rim", rim_h),
        ] {
            if let Some(hi) = h_opt {
                for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: grooved.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 13100 + (si as u64) * 29 + (hi as u64),
                    });
                }
                if let Some(hc) = grooved.atoms[hi].bonds.first().map(|b| b.target())
                    && let Some((srad, ic)) = prepare_single_radical(&grooved, hc, &[])
                {
                    for (si, &k) in [1.0, 0.35].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_{lbl}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 13300 + (si as u64) * 31 + (ic as u64),
                        });
                    }
                }
            }
        }
        suite.push(("train_v2_groove_and_slot".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 13: Chlorinated & Mixed Si/F/Cl Heteroatom Terrace (H-Abs, H-Don, DCB6Ge)
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "train_v2_chlorinated_hetero",
            VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.4), DVec3::new(7.6, 7.6, 3.2)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h0) = hs.first() {
            let p0 = DVec3::from_array(slab.atoms[h0].pos);
            let mut near_hs: Vec<(usize, f64)> = hs
                .iter()
                .copied()
                .filter(|&h| h != h0)
                .map(|h| (h, DVec3::from_array(slab.atoms[h].pos).distance(p0)))
                .collect();
            near_hs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let host0 = slab.atoms[h0].bonds[0].target();
            let mut reps = Vec::new();
            for (k_i, &(hi, _)) in near_hs.iter().take(4).enumerate() {
                reps.push((
                    hi,
                    if k_i % 2 == 0 {
                        Element::Cl
                    } else {
                        Element::F
                    },
                ));
            }
            if let Some((si_c, _)) = slab
                .atoms
                .iter()
                .enumerate()
                .filter(|&(i, a)| {
                    i != host0
                        && a.element == Element::C
                        && !a.flags.contains(AtomFlags::FROZEN)
                        && DVec3::from_array(a.pos)
                            .distance(DVec3::from_array(slab.atoms[host0].pos))
                            < 2.9
                })
                .min_by(|a, b| {
                    DVec3::from_array(a.1.pos)
                        .distance(p0)
                        .total_cmp(&DVec3::from_array(b.1.pos).distance(p0))
                })
            {
                reps.push((si_c, Element::Si));
            }
            let cl_slab = substitute_atoms(&slab, &reps);
            for (si, &k) in [1.0, 0.35, 0.05, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_clfsi_tr_k{si}"),
                    asm: cl_slab.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 14100 + (si as u64) * 31,
                });
            }
            if let Some((srad, ic)) = prepare_single_radical(&cl_slab, host0, &[]) {
                for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_clfsi_tr_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 14300 + (si as u64) * 37,
                    });
                }
            }
            let pairs = find_surface_carbon_pairs(&cl_slab, z_max - 2.3);
            if let Some(&(ca, cb, _)) = pairs.first()
                && let Some((dirad, ia, ib)) = prepare_diradical_pair(&cl_slab, ca, cb, &[])
            {
                for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("c2_dep_clfsi_tr_k{si}"),
                        asm: dirad.clone(),
                        op: MechanosyntheticOp::DepositDimer {
                            site_a: ia,
                            site_b: ib,
                        },
                        stiffness_scale: k,
                        jitter_seed: 14500 + (si as u64) * 41,
                    });
                }
            }
        }
        suite.push(("train_v2_chlorinated_hetero".into(), "train".into(), probes));
    }

    // ------------------------------------------------------------------------
    // TRAIN 14: Multi-Compliance Corners, Ridges & High-Stress DCB6Ge Boundary
    // ------------------------------------------------------------------------
    {
        let ridge = build_diamond_volume(
            "train_v2_corners_and_ridges",
            VolumeExpr::aabb(DVec3::new(-4.8, -6.4, 0.0), DVec3::new(4.8, 6.4, 7.6)),
            frame_100.clone(),
            true,
            true,
        );
        let z_max = ridge
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&ridge, z_max - 1.3);
        let pairs = find_surface_carbon_pairs(&ridge, z_max - 2.3);
        let mut probes = Vec::new();
        if let Some(&h_mid) = hs.first() {
            for (si, &k) in [0.60, 0.20, 0.10, 0.03].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_ridge_mid_k{si}"),
                    asm: ridge.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h_mid },
                    stiffness_scale: k,
                    jitter_seed: 15100 + (si as u64) * 29,
                });
            }
        }
        if let Some(&h_cor) = hs.last() {
            for (si, &k) in [1.0, 0.35, 0.12, 0.03, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_ridge_cor_k{si}"),
                    asm: ridge.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h_cor },
                    stiffness_scale: k,
                    jitter_seed: 15300 + (si as u64) * 31,
                });
            }
        }
        if let Some(&(ca, cb, _)) = pairs.first()
            && let Some((dirad, ia, ib)) = prepare_diradical_pair(&ridge, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.10, 0.03, 0.008, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_ridge_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 15500 + (si as u64) * 43,
                });
            }
        }
        if let Some(&(ca, cb, _)) = pairs.last()
            && let Some((dirad, ia, ib)) = prepare_diradical_pair(&ridge, ca, cb, &[])
        {
            for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("c2_dep_ridge_edge_k{si}"),
                    asm: dirad.clone(),
                    op: MechanosyntheticOp::DepositDimer {
                        site_a: ia,
                        site_b: ib,
                    },
                    stiffness_scale: k,
                    jitter_seed: 15700 + (si as u64) * 47,
                });
            }
        }
        suite.push(("train_v2_corners_and_ridges".into(), "train".into(), probes));
    }

    // ========================================================================
    // STRICTLY HELD-OUT UNSEEN VALIDATION TEMPLATES (3 unseen geometries!)
    // ========================================================================

    // ------------------------------------------------------------------------
    // VAL 1: Built-in M12 Factory Stepped Diamondoid Anvil (terrace + step edge + corner + C2)
    // ------------------------------------------------------------------------
    {
        let anvil_out = build_factory_target(
            FactoryTargetParams {
                kind: FactoryTargetKind::SteppedAnvil,
                passivant: Passivant::Hydrogen,
            },
            &BuildBudget::default(),
        )
        .expect("build SteppedAnvil");
        let mut anvil = anvil_out.assembly;
        let z_min = anvil
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        for a in &mut anvil.atoms {
            if a.pos[2] <= z_min + 2.5 {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
        let z_max = anvil
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&anvil, z_max - 1.3);
        let pairs = find_surface_carbon_pairs(&anvil, z_max - 2.3);
        let mut probes = Vec::new();
        // Turret terrace + turret corner + lower shelf riser
        let terrace_h = hs.first().copied();
        let corner_h = hs.last().copied();
        let shelf_h = anvil
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[0] > 7.4
                    && a.pos[0] < 9.8
                    && a.pos[1].abs() < 3.0
                    && a.pos[2] > 6.5
                    && a.pos[2] < 8.8
            })
            .min_by(|a, b| a.1.pos[0].total_cmp(&b.1.pos[0]))
            .map(|(i, _)| i);

        for (lbl, h_opt) in [
            ("anvil_terrace", terrace_h),
            ("anvil_corner", corner_h),
            ("anvil_shelf", shelf_h),
        ] {
            if let Some(hi) = h_opt {
                for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: anvil.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 20100 + (si as u64) * 31 + (hi as u64),
                    });
                }
            }
        }
        if let Some(&(ca, cb, _)) = pairs.first() {
            if let Some((dirad, ia, ib)) = prepare_diradical_pair(&anvil, ca, cb, &[]) {
                for (si, &k) in [1.0, 0.35, 0.03, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("c2_dep_anvil_k{si}"),
                        asm: dirad.clone(),
                        op: MechanosyntheticOp::DepositDimer {
                            site_a: ia,
                            site_b: ib,
                        },
                        stiffness_scale: k,
                        jitter_seed: 20500 + (si as u64) * 41,
                    });
                }
            }
            if let Some((srad, ic)) = prepare_single_radical(&anvil, ca, &[]) {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_anvil_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 20800 + (si as u64) * 43,
                    });
                }
            }
        }
        suite.push(("val_stepped_anvil".into(), "val".into(), probes));
    }

    // ------------------------------------------------------------------------
    // VAL 2: Built-in Preset ConcaveChannel (unseen grooved pocket + upper rim)
    // ------------------------------------------------------------------------
    {
        let ch_out = build_preset(
            &PresetParams::default_for(PresetKind::ConcaveChannel),
            &BuildBudget::default(),
        )
        .expect("build ConcaveChannel");
        let mut ch = ch_out.assembly;
        let z_min = ch
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        for a in &mut ch.atoms {
            if a.pos[2] <= z_min + 2.5 {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
        let z_max = ch
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probes = Vec::new();
        // Find a recessed concave groove H atom (interior Z below z_max - 2.0) and an upper rim H.
        let groove_h = ch
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.element == Element::H
                    && a.pos[2] > z_min + 3.0
                    && a.pos[2] < z_max - 1.8
                    && a.pos[0].abs() < 4.5
                    && a.pos[1].abs() < 4.5
            })
            .min_by(|a, b| a.1.pos[2].total_cmp(&b.1.pos[2]))
            .map(|(i, _)| i);
        let rim_h = top_surface_hydrogens(&ch, z_max - 1.0).first().copied();

        for (lbl, h_opt) in [("ch_groove", groove_h), ("ch_rim", rim_h)] {
            if let Some(hi) = h_opt {
                for (si, &k) in [1.0, 0.35, 0.04, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_abs_{lbl}_k{si}"),
                        asm: ch.clone(),
                        op: MechanosyntheticOp::AbstractHydrogen { target_atom: hi },
                        stiffness_scale: k,
                        jitter_seed: 21100 + (si as u64) * 37 + (hi as u64),
                    });
                }
                if let Some(hc) = ch.atoms[hi].bonds.first().map(|b| b.target())
                    && let Some((srad, ic)) = prepare_single_radical(&ch, hc, &[])
                {
                    for (si, &k) in [1.0, 0.35].iter().enumerate() {
                        probes.push(ProbeSpec {
                            tag: format!("h_don_{lbl}_k{si}"),
                            asm: srad.clone(),
                            op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                            stiffness_scale: k,
                            jitter_seed: 21400 + (si as u64) * 41 + (ic as u64),
                        });
                    }
                }
            }
        }
        suite.push(("val_concave_channel".into(), "val".into(), probes));
    }

    // ------------------------------------------------------------------------
    // VAL 3: Unseen Heteroatom-Decorated Slab (Cl + F + Si neighbors @ 12nm/20nm/soft/degraded)
    // ------------------------------------------------------------------------
    {
        let slab = build_diamond_volume(
            "val_hetero_cl_f_si_slab",
            VolumeExpr::aabb(DVec3::new(-7.4, -7.4, -4.2), DVec3::new(7.4, 7.4, 3.2)),
            frame_100,
            true,
            true,
        );
        let z_max = slab
            .atoms
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let hs = top_surface_hydrogens(&slab, z_max - 1.2);
        let mut probes = Vec::new();
        if let Some(&h0) = hs.first() {
            let host0 = slab.atoms[h0].bonds[0].target();
            let p0 = DVec3::from_array(slab.atoms[h0].pos);
            let mut near_hs: Vec<(usize, f64)> = hs
                .iter()
                .copied()
                .filter(|&h| h != h0)
                .map(|h| (h, DVec3::from_array(slab.atoms[h].pos).distance(p0)))
                .collect();
            near_hs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut near_cs: Vec<(usize, f64)> = slab
                .atoms
                .iter()
                .enumerate()
                .filter(|&(i, a)| {
                    i != host0 && a.element == Element::C && !a.flags.contains(AtomFlags::FROZEN)
                })
                .map(|(i, a)| (i, DVec3::from_array(a.pos).distance(p0)))
                .filter(|&(_, d)| d > 1.5 && d < 3.6)
                .collect();
            near_cs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut reps = Vec::new();
            if let Some(&(h1, _)) = near_hs.first() {
                reps.push((h1, Element::Cl));
            }
            if let Some(&(h2, _)) = near_hs.get(1) {
                reps.push((h2, Element::F));
            }
            if let Some(&(c1, _)) = near_cs.first() {
                reps.push((c1, Element::Si));
            }
            let hetero = substitute_atoms(&slab, &reps);
            for (si, &k) in [1.0, 0.35, 0.05, 0.002].iter().enumerate() {
                probes.push(ProbeSpec {
                    tag: format!("h_abs_clfsi_k{si}"),
                    asm: hetero.clone(),
                    op: MechanosyntheticOp::AbstractHydrogen { target_atom: h0 },
                    stiffness_scale: k,
                    jitter_seed: 22100 + (si as u64) * 37,
                });
            }
            if let Some((srad, ic)) = prepare_single_radical(&hetero, host0, &[]) {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("h_don_clfsi_k{si}"),
                        asm: srad.clone(),
                        op: MechanosyntheticOp::DonateHydrogen { target_atom: ic },
                        stiffness_scale: k,
                        jitter_seed: 22300 + (si as u64) * 43,
                    });
                }
            }
            let pairs = find_surface_carbon_pairs(&hetero, z_max - 2.3);
            if let Some(&(ca, cb, _)) = pairs.first()
                && let Some((dirad, ia, ib)) = prepare_diradical_pair(&hetero, ca, cb, &[])
            {
                for (si, &k) in [1.0, 0.35, 0.002].iter().enumerate() {
                    probes.push(ProbeSpec {
                        tag: format!("c2_dep_clfsi_k{si}"),
                        asm: dirad.clone(),
                        op: MechanosyntheticOp::DepositDimer {
                            site_a: ia,
                            site_b: ib,
                        },
                        stiffness_scale: k,
                        jitter_seed: 22600 + (si as u64) * 47,
                    });
                }
            }
        }
        suite.push(("val_hetero_cl_f_si_slab".into(), "val".into(), probes));
    }

    suite
}

fn run_record_teacher(out_dir: &Path, mlip_url: &str, resume: bool) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let client = MlipHttpClient::new(MlipClientConfig {
        endpoint_url: mlip_url.to_string(),
        ..MlipClientConfig::default()
    })
    .map_err(|e| format!("mlip client: {e}"))?;
    let health = client
        .health_check()
        .map_err(|e| format!("MLIP server unreachable at {mlip_url}: {e}"))?;
    println!(
        "Connected to live MLIP teacher: {} ({})",
        health.model_name.as_deref().unwrap_or("unknown"),
        mlip_url
    );

    let suite = build_all_template_probes();
    let total_planned: usize = suite.iter().map(|(_, _, p)| p.len()).sum();
    println!(
        "Planned {} live ORB-v3 + PBE-D3(BJ) strokes across {} templates (10 train + 3 unseen val).",
        total_planned,
        suite.len()
    );

    let t_all = Instant::now();
    let mut total_recorded = 0usize;
    let mut class_counts = [0usize; 3];

    for (tpl_idx, (tpl_name, split, probes)) in suite.iter().enumerate() {
        let out_path = out_dir.join(format!("{tpl_name}.json"));
        if resume
            && out_path.is_file()
            && let Ok(text) = fs::read_to_string(&out_path)
            && let Ok(existing) = serde_json::from_str::<TemplateYieldDataset>(&text)
        {
            for r in &existing.records {
                class_counts[usize::from(r.verdict_class).min(2)] += 1;
            }
            total_recorded += existing.records.len();
            println!(
                "[{:>2}/{}] RESUME {:<30} ({}) -> {} cached records",
                tpl_idx + 1,
                suite.len(),
                tpl_name,
                split,
                existing.records.len()
            );
            continue;
        }

        println!(
            "[{:>2}/{}] Recording {:<30} ({}, {} probes)...",
            tpl_idx + 1,
            suite.len(),
            tpl_name,
            split,
            probes.len()
        );
        let mut records = Vec::with_capacity(probes.len());
        for probe in probes {
            if let Some(rec) = execute_probe(&client, tpl_name, split, probe) {
                class_counts[usize::from(rec.verdict_class).min(2)] += 1;
                records.push(rec);
            }
        }
        let ds = TemplateYieldDataset {
            template: tpl_name.clone(),
            split: split.clone(),
            teacher: health
                .model_name
                .clone()
                .unwrap_or_else(|| "orb-v3-conservative-inf-omat + PBE-D3(BJ)".to_string()),
            records,
        };
        let text = serde_json::to_string(&ds).map_err(|e| format!("serialize {tpl_name}: {e}"))?;
        fs::write(&out_path, text).map_err(|e| format!("write {}: {e}", out_path.display()))?;
        total_recorded += ds.records.len();
        println!(
            "  saved {} records -> {} (elapsed {:.1}s)",
            ds.records.len(),
            out_path.display(),
            t_all.elapsed().as_secs_f64()
        );
    }

    println!(
        "\nDataset complete: {} live ORB-v3 strokes in {:.1}s | classes: Succeeded={} Failed={} Side/TipDmg={}",
        total_recorded,
        t_all.elapsed().as_secs_f64(),
        class_counts[0],
        class_counts[1],
        class_counts[2]
    );
    Ok(())
}

fn is_chge_only_probe(probe: &ProbeSpec) -> bool {
    probe
        .asm
        .atoms
        .iter()
        .all(|a| matches!(a.element, Element::C | Element::H | Element::Ge))
}

fn run_record_hybrid(
    out_dir: &Path,
    weights_path: &Path,
    hetero_dir: Option<&Path>,
    resume: bool,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let pot = ReactiveAcePotential::from_file(weights_path)
        .map_err(|e| format!("load {}: {e}", weights_path.display()))?;
    let teacher_label = format!(
        "{} ({}) + ORB-v3 hetero",
        pot.metadata.name, pot.metadata.teacher
    );
    println!(
        "Loaded pure-Rust reactive specialist: {} (teacher: {})",
        pot.metadata.name, pot.metadata.teacher
    );

    let suite = build_all_template_probes();
    let t_all = Instant::now();
    let mut total_recorded = 0usize;
    let mut class_counts = [0usize; 3];

    for (tpl_idx, (tpl_name, split, probes)) in suite.iter().enumerate() {
        let out_path = out_dir.join(format!("{tpl_name}.json"));
        if resume
            && out_path.is_file()
            && let Ok(text) = fs::read_to_string(&out_path)
            && let Ok(existing) = serde_json::from_str::<TemplateYieldDataset>(&text)
        {
            for r in &existing.records {
                class_counts[usize::from(r.verdict_class).min(2)] += 1;
            }
            total_recorded += existing.records.len();
            println!(
                "[{:>2}/{}] RESUME {:<30} ({}) -> {} cached records",
                tpl_idx + 1,
                suite.len(),
                tpl_name,
                split,
                existing.records.len()
            );
            continue;
        }

        let all_chge = probes.iter().all(is_chge_only_probe);
        if !all_chge {
            if let Some(hdir) = hetero_dir {
                let src = hdir.join(format!("{tpl_name}.json"));
                if src.is_file() {
                    let text = fs::read_to_string(&src)
                        .map_err(|e| format!("read hetero {}: {e}", src.display()))?;
                    let existing: TemplateYieldDataset = serde_json::from_str(&text)
                        .map_err(|e| format!("parse hetero {}: {e}", src.display()))?;
                    for r in &existing.records {
                        class_counts[usize::from(r.verdict_class).min(2)] += 1;
                    }
                    total_recorded += existing.records.len();
                    fs::write(&out_path, &text)
                        .map_err(|e| format!("copy hetero {}: {e}", out_path.display()))?;
                    println!(
                        "[{:>2}/{}] HETERO {:<30} ({}) -> {} ORB-v3 records copied",
                        tpl_idx + 1,
                        suite.len(),
                        tpl_name,
                        split,
                        existing.records.len()
                    );
                    continue;
                }
            }
            println!(
                "[{:>2}/{}] SKIP   {:<30} ({}) -> contains non-{{C,H,Ge}} elements and no --hetero-dir file",
                tpl_idx + 1,
                suite.len(),
                tpl_name,
                split
            );
            continue;
        }

        println!(
            "[{:>2}/{}] Recording {:<30} ({}, {} {{C,H,Ge}} probes via hybrid-DFT EREACT01 v2)...",
            tpl_idx + 1,
            suite.len(),
            tpl_name,
            split,
            probes.len()
        );
        let mut records = Vec::with_capacity(probes.len());
        for probe in probes {
            if let Some(rec) = execute_probe(&pot, tpl_name, split, probe) {
                class_counts[usize::from(rec.verdict_class).min(2)] += 1;
                records.push(rec);
            }
        }
        let ds = TemplateYieldDataset {
            template: tpl_name.clone(),
            split: split.clone(),
            teacher: teacher_label.clone(),
            records,
        };
        let text = serde_json::to_string(&ds).map_err(|e| format!("serialize {tpl_name}: {e}"))?;
        fs::write(&out_path, text).map_err(|e| format!("write {}: {e}", out_path.display()))?;
        total_recorded += ds.records.len();
        println!(
            "  saved {} records -> {} (elapsed {:.1}s)",
            ds.records.len(),
            out_path.display(),
            t_all.elapsed().as_secs_f64()
        );
    }

    println!(
        "\nHybrid yield dataset complete: {} strokes in {:.1}s | classes: Succeeded={} Failed={} Side/TipDmg={}",
        total_recorded,
        t_all.elapsed().as_secs_f64(),
        class_counts[0],
        class_counts[1],
        class_counts[2]
    );
    Ok(())
}

// ============================================================================
// Pure-Rust Benchmark & Calibration Scorecard
// ============================================================================

fn compute_auroc(scores: &[f64], labels: &[bool]) -> f64 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&s, &y) in scores.iter().zip(labels.iter()) {
        if y {
            pos.push(s);
        } else {
            neg.push(s);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return f64::NAN;
    }
    let mut wins = 0.0_f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 2 {
        return f64::NAN;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 1e-18 || vy <= 1e-18 {
        return f64::NAN;
    }
    num / (vx.sqrt() * vy.sqrt())
}

fn eval_split(model: &ChemicalYieldPredictor, name: &str, records: &[YieldSampleRecord]) {
    if records.is_empty() {
        println!("{name}: 0 records");
        return;
    }
    let mut correct = 0usize;
    let mut p_succ_scores = Vec::with_capacity(records.len());
    let mut y_succ = Vec::with_capacity(records.len());
    let mut p_side_scores = Vec::with_capacity(records.len());
    let mut y_side = Vec::with_capacity(records.len());
    let mut brier_sum = 0.0_f64;

    let mut pred_bar = Vec::with_capacity(records.len());
    let mut true_bar = Vec::with_capacity(records.len());
    let mut pred_f = Vec::with_capacity(records.len());
    let mut true_f = Vec::with_capacity(records.len());
    let mut pred_lp = Vec::with_capacity(records.len());
    let mut true_lp = Vec::with_capacity(records.len());

    // 5-bin ECE for P(success)
    let mut bin_cnt = [0usize; 5];
    let mut bin_conf = [0.0_f64; 5];
    let mut bin_acc = [0.0_f64; 5];

    let t0 = Instant::now();
    for rec in records {
        let mut feat = [0.0_f64; YIELD_FEATURE_DIM];
        for (dst, &src) in feat.iter_mut().zip(rec.features.iter()) {
            *dst = src;
        }
        let pred = model.predict_features(&feat, rec.accessibility_fraction <= 0.0);
        let probs = [
            f64::from(pred.p_success),
            f64::from(pred.p_failed),
            f64::from(pred.p_side_reaction),
        ];
        let pred_cls = if probs[0] >= probs[1] && probs[0] >= probs[2] {
            0u8
        } else if probs[1] >= probs[2] {
            1u8
        } else {
            2u8
        };
        if pred_cls == rec.verdict_class {
            correct += 1;
        }
        let succ = rec.verdict_class == 0;
        let side = rec.verdict_class == 2;
        p_succ_scores.push(probs[0]);
        y_succ.push(succ);
        p_side_scores.push(probs[2]);
        y_side.push(side);
        let y_f = if succ { 1.0 } else { 0.0 };
        brier_sum += (probs[0] - y_f).powi(2);

        let b = ((probs[0] * 5.0).floor() as usize).min(4);
        bin_cnt[b] += 1;
        bin_conf[b] += probs[0];
        bin_acc[b] += y_f;

        pred_bar.push(f64::from(pred.barrier_ev));
        true_bar.push(rec.barrier_ev);
        pred_f.push(f64::from(pred.peak_force_nn));
        true_f.push(rec.peak_force_nn);
        pred_lp.push(pred.per_step_error_prob.log10().clamp(-15.0, 0.0));
        true_lp.push(rec.log10_perr);
    }
    let us_per_site = t0.elapsed().as_secs_f64() * 1e6 / (records.len() as f64);

    let n = records.len() as f64;
    let acc = (correct as f64) / n;
    let auroc_succ = compute_auroc(&p_succ_scores, &y_succ);
    let auroc_side = compute_auroc(&p_side_scores, &y_side);
    let brier = brier_sum / n;
    let mut ece = 0.0_f64;
    for b in 0..5 {
        if bin_cnt[b] > 0 {
            let bc = bin_cnt[b] as f64;
            ece += (bc / n) * ((bin_conf[b] / bc) - (bin_acc[b] / bc)).abs();
        }
    }
    let mae = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f64>()
            / (a.len() as f64)
    };

    println!(
        "[{name:<5}] N={:<3} | Acc={:5.1}% | AUROC(ok)={:.3} AUROC(side)={:.3} | Brier={:.4} ECE={:.4} | \
         dE‡ MAE={:.3}eV (r={:.3}) | F_peak MAE={:.2}nN (r={:.3}) | log10(p_err) MAE={:.2} (r={:.3}) | {:.2} µs/site",
        records.len(),
        acc * 100.0,
        auroc_succ,
        auroc_side,
        brier,
        ece,
        mae(&pred_bar, &true_bar),
        pearson_r(&pred_bar, &true_bar),
        mae(&pred_f, &true_f),
        pearson_r(&pred_f, &true_f),
        mae(&pred_lp, &true_lp),
        pearson_r(&pred_lp, &true_lp),
        us_per_site
    );
}

fn run_benchmark(model_path: &Path, data_dir: &Path) -> Result<(), String> {
    let raw = fs::read(model_path).map_err(|e| format!("read {}: {e}", model_path.display()))?;
    let model = ChemicalYieldPredictor::from_bytes(&raw).map_err(|e| format!("load model: {e}"))?;
    println!(
        "Loaded EYIELD01: {} ({:.2} KB, {} params, f16={}, T={:.3}, teacher='{}')",
        model_path.display(),
        (raw.len() as f64) / 1024.0,
        model.parameter_count(),
        model.meta.weights_f16,
        model.meta.logit_temperature,
        model.meta.teacher
    );

    let mut train_recs = Vec::new();
    let mut val_recs = Vec::new();
    let mut entries: Vec<PathBuf> = fs::read_dir(data_dir)
        .map_err(|e| format!("readdir {}: {e}", data_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();

    for path in entries {
        let text =
            fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let ds: TemplateYieldDataset =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        if ds.split == "val" {
            val_recs.extend(ds.records);
        } else {
            train_recs.extend(ds.records);
        }
    }

    eval_split(&model, "train", &train_recs);
    eval_split(&model, "val", &val_recs);

    // Verify exact O(3) invariance on real SteppedAnvil assembly using the trained model.
    let anvil = build_factory_target(
        FactoryTargetParams {
            kind: FactoryTargetKind::SteppedAnvil,
            passivant: Passivant::Hydrogen,
        },
        &BuildBudget::default(),
    )
    .map_err(|e| format!("anvil: {e}"))?
    .assembly;
    let h_idx = anvil
        .atoms
        .iter()
        .position(|a| a.element == Element::H && a.pos[2] > 14.0)
        .ok_or("no top H on anvil")?;
    let dir = DVec3::new(0.15, -0.25, 0.956).normalize();
    let p1 = model.predict_site(
        &anvil,
        &[h_idx],
        TooltipKind::HAbstraction,
        ComplianceClass::StiffHexapod12nm,
        1.0,
        0.9,
        Some(dir),
    );
    let rot = DQuat::from_euler(glam::EulerRot::XYZ, 1.1, -0.7, 2.3);
    let ortho = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)) * DMat3::from_quat(rot);
    let mut rotated = anvil.clone();
    for a in &mut rotated.atoms {
        a.pos = (ortho * DVec3::from_array(a.pos) + DVec3::new(11.0, -7.0, 5.0)).to_array();
    }
    let p2 = model.predict_site(
        &rotated,
        &[h_idx],
        TooltipKind::HAbstraction,
        ComplianceClass::StiffHexapod12nm,
        1.0,
        0.9,
        Some((ortho * dir).normalize()),
    );
    let o3_diff = (p1.p_success - p2.p_success)
        .abs()
        .max((p1.barrier_ev - p2.barrier_ev).abs())
        .max((p1.peak_force_nn - p2.peak_force_nn).abs());
    println!("Live O(3) reflection+rotation parity on SteppedAnvil: max_diff = {o3_diff:.2e}");
    if o3_diff > 1e-6 {
        return Err(format!("O(3) invariance failed: {o3_diff}"));
    }
    Ok(())
}

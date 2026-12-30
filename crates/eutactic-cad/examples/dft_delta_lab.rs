//! Heteroatomic DFT-class dataset pipeline & closed-loop evaluator for `TwoScaleDeltaPotential`.
//!
//! Workflow:
//! 1. `dft_delta_lab export-templates <templates_dir>`
//!    Builds 18 DRC-checked templates spanning `C, H, Si, Ge, N, O, F, S` (16 train + 2 unseen test),
//!    relaxes each part under UFF FIRE, and writes exact `Assembly` + metadata JSONs.
//! 2. `training/label_orb3_d3.py --templates <templates_dir> --out <teacher_dir>`
//!    Samples 300 K / 600 K teacher Langevin MD, elastic strains, and sliding PMF curves using
//!    `orb-v3-conservative-inf-omat` + analytical PBE-D3(BJ) on GPU (including isolated `A`/`B`).
//! 3. `dft_delta_lab attach-uff <templates_dir> <teacher_dir> <dataset_dir>`
//!    Evaluates `eutactic-phys`'s exact `f64` UFF baseline on every teacher frame (and far-shifted
//!    isolated UFF for 2-part frames) to produce exact two-scale training/evaluation datasets.
//! 4. `dft_delta_lab eval-two-scale <dataset_dir> <weights.json>`
//!    Evaluates trained `TwoScaleDeltaPotential` weights directly in pure Rust `f64`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eutactic_core::{
    Assembly, Atom, AtomFlags, BondOrder, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame,
    DrcConfig, Element, Hybridization, InlineBond, Motif, PartMeta, Passivant, PassivationOptions,
    VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{
    ATOMIC_CONTACT_CUTOFF_A, DeltaAceMlpPotential, FireConfig, ForceFieldTopology,
    TwoScaleDeltaPotential, compute_contact_wolf_charges, evaluate_forces,
    evaluate_forces_with_two_scale_delta, evaluate_inter_part_wolf_dsf, relax_fire_cpu,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TemplateSpec {
    name: String,
    split: String,
    kind: String,
    elements: Vec<String>,
    part_ids: Vec<u16>,
    positions: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slide_axis: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pmf_dir: Option<[f64; 3]>,
    #[serde(default)]
    pmf_span: f64,
    #[serde(default)]
    base_gap: f64,
    assembly: Assembly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TeacherFrame {
    tag: String,
    positions: Vec<[f64; 3]>,
    teacher_energy_ev: f64,
    teacher_forces_ev_a: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacher_iso_a_energy_ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacher_iso_a_forces_ev_a: Option<Vec<[f64; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacher_iso_b_energy_ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacher_iso_b_forces_ev_a: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TeacherDataset {
    name: String,
    split: String,
    teacher: String,
    elements: Vec<String>,
    part_ids: Vec<u16>,
    frames: Vec<TeacherFrame>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FinalFrameRecord {
    tag: String,
    positions: Vec<[f64; 3]>,
    uff_energy_ev: f64,
    uff_forces_ev_a: Vec<[f64; 3]>,
    teacher_energy_ev: f64,
    teacher_forces_ev_a: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_delta_energy_ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_delta_forces_ev_a: Option<Vec<[f64; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_wolf_energy_ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_wolf_forces_ev_a: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FinalDataset {
    name: String,
    split: String,
    teacher: String,
    elements: Vec<String>,
    part_ids: Vec<u16>,
    frames: Vec<FinalFrameRecord>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("export-templates") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_dft/templates"));
            match run_export_templates(&out_dir, false) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("export-templates failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("export-v2-templates") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_dft/templates_9elem_v2"));
            match run_export_templates(&out_dir, true) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("export-v2-templates failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("attach-uff") => {
            let (Some(tmpl), Some(teach), Some(out)) = (args.get(1), args.get(2), args.get(3))
            else {
                eprintln!(
                    "Usage: dft_delta_lab attach-uff <templates_dir> <teacher_dir> <dataset_dir>"
                );
                return ExitCode::from(2);
            };
            match run_attach_uff(Path::new(tmpl), Path::new(teach), Path::new(out)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("attach-uff failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("eval-two-scale") => {
            let (Some(data_dir), Some(weights_path)) = (args.get(1), args.get(2)) else {
                eprintln!("Usage: dft_delta_lab eval-two-scale <dataset_dir> <weights.json>");
                return ExitCode::from(2);
            };
            match run_eval_two_scale(Path::new(data_dir), Path::new(weights_path)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("eval-two-scale failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!("Usage:");
            eprintln!("  dft_delta_lab export-templates <templates_dir>");
            eprintln!("  dft_delta_lab attach-uff <templates_dir> <teacher_dir> <dataset_dir>");
            eprintln!("  dft_delta_lab eval-two-scale <dataset_dir> <weights.json>");
            ExitCode::from(2)
        }
    }
}

fn germanium_motif() -> Motif {
    let mut m = Motif::cubic_diamond(5.658);
    m.name = "Cubic Germanium".to_owned();
    for s in &mut m.sites {
        s.element = Element::Ge;
    }
    m
}

fn prune_stubs(atoms: &mut Vec<Atom>, part_id: u16, min_bonds: usize) {
    loop {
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

#[allow(clippy::too_many_arguments)]
fn build_crystal_part(
    motif: Motif,
    vol: &VolumeExpr,
    part_id: u16,
    reconstruct_dimers: bool,
    passivant: Passivant,
    concave_fill: Option<Element>,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let frame = CrystalFrame::new(motif);
    let mut atoms = materialize_crystal(&frame, vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize_crystal: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    let opts = PassivationOptions {
        reconstruct_100_dimers: reconstruct_dimers,
        default_passivant: passivant,
        concave_policy: match concave_fill {
            Some(el) => ConcavePolicy::FillWith(el),
            None => ConcavePolicy::FlagOnly,
        },
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate_part: {e}"))?;
    Ok(atoms)
}

fn build_cnt_part(
    n: u32,
    m: u32,
    length: f64,
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let spec = CntSpec::carbon(n, m, length);
    let mut atoms =
        generate_cnt(&spec, part_id, *next_id, budget).map_err(|e| format!("generate_cnt: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    infer_part_bonds(&mut atoms, part_id);
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FlagOnly,
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate_part: {e}"))?;
    Ok(atoms)
}

/// Converts selected terminal `C–H` caps into valence-exact `C–X–H` (`X = O` or `S`) without clashes.
#[allow(clippy::too_many_arguments)]
fn decorate_chalcogen_caps(
    atoms: &mut Vec<Atom>,
    chalcogen: Element,
    cx_len: f64,
    xh_len: f64,
    part_id: u16,
    filter: impl Fn(DVec3, DVec3) -> bool,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(), String> {
    let mut candidates = Vec::new();
    for (idx, a) in atoms.iter().enumerate() {
        if a.element != Element::H || a.bond_count() != 1 {
            continue;
        }
        let Some(b) = a.bonds.first() else {
            continue;
        };
        let host_idx = b.target();
        let Some(host) = atoms.get(host_idx) else {
            continue;
        };
        if host.element != Element::C {
            continue;
        }
        let hp = host.position();
        let dir = (a.position() - hp).normalize_or(DVec3::Z);
        if !filter(hp, dir) {
            continue;
        }
        candidates.push((idx, host_idx, dir, hp + dir * cx_len));
    }

    for (h_slot, host_idx, dir, x_pos) in candidates {
        let x_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == h_slot || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (chalcogen.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(x_pos) < min_d * min_d
        });
        if x_crowded {
            continue;
        }

        let ref_axis = if dir.z.abs() < 0.85 {
            DVec3::Z
        } else {
            DVec3::X
        };
        let u = ref_axis.cross(dir).normalize_or(DVec3::X);
        let v = dir.cross(u).normalize_or(DVec3::Y);
        let mut best_h = None;
        for step in 0..8 {
            let phi = f64::from(step) * (std::f64::consts::TAU / 8.0);
            let tang = u * phi.cos() + v * phi.sin();
            let h_dir = (dir * (1.0 / 3.0) + tang * (8.0_f64.sqrt() / 3.0)).normalize();
            let h_pos = x_pos + h_dir * xh_len;
            let h_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
                if other_i == h_slot || other_i == host_idx {
                    return false;
                }
                let min_d =
                    0.62 * (Element::H.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
                other.position().distance_squared(h_pos) < min_d * min_d
            });
            if !h_crowded {
                best_h = Some(h_pos);
                break;
            }
        }
        let Some(h_pos) = best_h else {
            continue;
        };

        budget
            .check_count(atoms.len() + 1)
            .map_err(|e| format!("budget: {e}"))?;
        let new_h_idx = atoms.len();
        if let Some(x_atom) = atoms.get_mut(h_slot) {
            x_atom.element = chalcogen;
            x_atom.hybridization = Hybridization::Sp3;
            x_atom.pos = [x_pos.x, x_pos.y, x_pos.z];
            x_atom.add_bond(new_h_idx, BondOrder::Single);
        }
        let mut new_h = Atom::new(
            [h_pos.x, h_pos.y, h_pos.z],
            Element::H,
            Hybridization::Terminal,
            part_id,
            *next_id,
        );
        *next_id = next_id.wrapping_add(1);
        new_h.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        new_h.add_bond(h_slot, BondOrder::Single);
        atoms.push(new_h);
    }
    Ok(())
}

/// Converts selected terminal `X–H` caps (`X = C, Si, Ge`) into `X–Cl` without steric clashes.
fn decorate_chlorine_caps(atoms: &mut [Atom], filter: impl Fn(DVec3, DVec3, Element) -> bool) {
    let mut candidates = Vec::new();
    for (idx, a) in atoms.iter().enumerate() {
        if a.element != Element::H || a.bond_count() != 1 {
            continue;
        }
        let Some(b) = a.bonds.first() else {
            continue;
        };
        let host_idx = b.target();
        let Some(host) = atoms.get(host_idx) else {
            continue;
        };
        if !matches!(host.element, Element::C | Element::Si | Element::Ge) {
            continue;
        }
        let hp = host.position();
        let dir = (a.position() - hp).normalize_or(DVec3::Z);
        if !filter(hp, dir, host.element) {
            continue;
        }
        let bond_len =
            host.element.covalent_radius_angstrom() + Element::Cl.covalent_radius_angstrom();
        candidates.push((idx, host_idx, hp + dir * bond_len));
    }

    for (idx, host_idx, cl_pos) in candidates {
        let crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == idx || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (Element::Cl.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(cl_pos) < min_d * min_d
        });
        if !crowded && let Some(a) = atoms.get_mut(idx) {
            a.element = Element::Cl;
            a.pos = [cl_pos.x, cl_pos.y, cl_pos.z];
        }
    }
}

/// Converts selected terminal `C–H` caps into `C–F` without clashes.
fn decorate_fluorine_caps(atoms: &mut [Atom], filter: impl Fn(DVec3, DVec3) -> bool) {
    let mut candidates = Vec::new();
    for (idx, a) in atoms.iter().enumerate() {
        if a.element != Element::H || a.bond_count() != 1 {
            continue;
        }
        let Some(b) = a.bonds.first() else {
            continue;
        };
        let host_idx = b.target();
        let Some(host) = atoms.get(host_idx) else {
            continue;
        };
        if host.element != Element::C {
            continue;
        }
        let hp = host.position();
        let dir = (a.position() - hp).normalize_or(DVec3::Z);
        if !filter(hp, dir) {
            continue;
        }
        candidates.push((idx, host_idx, hp + dir * 1.35));
    }

    for (idx, host_idx, f_pos) in candidates {
        let crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == idx || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (Element::F.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(f_pos) < min_d * min_d
        });
        if !crowded && let Some(a) = atoms.get_mut(idx) {
            a.element = Element::F;
            a.pos = [f_pos.x, f_pos.y, f_pos.z];
        }
    }
}

fn assembly_from_single_part(name: &str, atoms: Vec<Atom>) -> Assembly {
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: name.to_owned(),
        material_summary: "Heteroatomic".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;
    asm
}

fn assembly_from_two_parts(
    name: &str,
    part_a: Vec<Atom>,
    mut part_b: Vec<Atom>,
    shift_b: DVec3,
) -> Assembly {
    let offset = part_a.len();
    for a in &mut part_b {
        a.pos[0] += shift_b.x;
        a.pos[1] += shift_b.y;
        a.pos[2] += shift_b.z;
        let remapped: Vec<_> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: "part_a".to_owned(),
        material_summary: "Part A".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "part_b".to_owned(),
        material_summary: "Part B".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.atoms = part_a;
    asm.atoms.extend(part_b);
    asm
}

fn relax_part_in_place(atoms: &mut [Atom]) {
    let mut asm = Assembly::new("tmp");
    asm.parts.push(PartMeta {
        id: 0,
        name: "tmp".to_owned(),
        material_summary: String::new(),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms.to_vec();
    let topo = ForceFieldTopology::from_assembly(&asm, &[]);
    let relaxed = relax_fire_cpu(&topo, &asm.posed_positions(), &FireConfig::default()).positions;
    for (a, p) in atoms.iter_mut().zip(relaxed) {
        a.pos = [p.x, p.y, p.z];
    }
}

fn composition_summary(atoms: &[Atom]) -> String {
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for a in atoms {
        *counts.entry(a.element.symbol()).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[allow(clippy::too_many_arguments)]
fn save_template(
    out_dir: &Path,
    name: &str,
    split: &str,
    kind: &str,
    asm: Assembly,
    slide_axis: Option<[f64; 3]>,
    pmf_dir: Option<[f64; 3]>,
    pmf_span: f64,
    base_gap: f64,
) -> Result<(), String> {
    let drc = run_drc(&asm, &DrcConfig::default());
    let elements: Vec<String> = asm
        .atoms
        .iter()
        .map(|a| a.element.symbol().to_owned())
        .collect();
    let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
    let positions: Vec<[f64; 3]> = asm.atoms.iter().map(|a| a.pos).collect();
    println!(
        "  [{split:5}] {name:<25} {:>3} atoms | DRC err={:<2} | {}",
        asm.atoms.len(),
        drc.error_count,
        composition_summary(&asm.atoms)
    );
    let spec = TemplateSpec {
        name: name.to_owned(),
        split: split.to_owned(),
        kind: kind.to_owned(),
        elements,
        part_ids,
        positions,
        slide_axis,
        pmf_dir,
        pmf_span,
        base_gap,
        assembly: asm,
    };
    let path = out_dir.join(format!("{name}.json"));
    let text = serde_json::to_string(&spec).map_err(|e| format!("serialize {name}: {e}"))?;
    fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

fn build_ether_hydroxyl_slab(
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    // Divalent C-O-C ether bridges on top/side 2-bonded ridge carbons.
    for a in &mut atoms {
        if a.element == Element::C && a.bond_count() == 2 && a.pos[2] > 0.2 {
            a.element = Element::O;
            a.hybridization = Hybridization::Sp3;
        }
    }
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate: {e}"))?;
    // Decorate half of top + bottom surface C-H caps with C-O-H hydroxyls.
    decorate_chalcogen_caps(
        &mut atoms,
        Element::O,
        1.42,
        0.96,
        part_id,
        |hp, dir| (dir.z > 0.35 && hp.x >= -0.5) || (dir.z < -0.35 && hp.y >= 0.0),
        next_id,
        budget,
    )?;
    relax_part_in_place(&mut atoms);
    Ok(atoms)
}

fn build_sulfur_race_slab(
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    // Divalent C-S-C bridges on bottom-facing 2-bonded ridge carbons.
    for a in &mut atoms {
        if a.element == Element::C && a.bond_count() == 2 && a.pos[2] < -0.2 {
            a.element = Element::S;
            a.hybridization = Hybridization::Sp3;
            a.pos[2] -= 0.18;
        }
    }
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate: {e}"))?;
    // Decorate bottom & side C-H caps with C-S-H thiols.
    decorate_chalcogen_caps(
        &mut atoms,
        Element::S,
        1.78,
        1.33,
        part_id,
        |hp, dir| (dir.z < -0.35 && hp.x <= 0.5) || (dir.x.abs() > 0.5 && hp.z < 0.0),
        next_id,
        budget,
    )?;
    relax_part_in_place(&mut atoms);
    Ok(atoms)
}

fn build_nitrogen_fluorine_slab(
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    // 3-bonded lone-pair Nitrogen substitutions on surface sites.
    for a in &mut atoms {
        if a.element == Element::C && a.bond_count() == 3 && a.pos[0] > -0.5 {
            a.element = Element::N;
            a.hybridization = Hybridization::Sp3;
        }
    }
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate: {e}"))?;
    // Convert top/side C-H caps into C-F fluorocarbon caps.
    decorate_fluorine_caps(&mut atoms, |hp, dir| {
        dir.z > 0.35 || (hp.x < -0.5 && dir.z.abs() < 0.5)
    });
    relax_part_in_place(&mut atoms);
    Ok(atoms)
}

fn build_si_doped_diamond(
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    for a in &mut atoms {
        if a.element == Element::C && a.bond_count() == 4 && a.pos[2].abs() > 0.8 {
            a.element = Element::Si;
        }
    }
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate: {e}"))?;
    relax_part_in_place(&mut atoms);
    Ok(atoms)
}

fn build_ge_doped_diamond(
    part_id: u16,
    vol: &VolumeExpr,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    // Substitute a mix of 4-bonded and 3-bonded surface carbons with Ge (DCB6Ge-like C-Ge-C & C-Ge-H).
    for (idx, a) in atoms.iter_mut().enumerate() {
        if a.element == Element::C
            && ((a.bond_count() == 4 && a.pos[2] > 0.4)
                || (a.bond_count() == 3 && idx % 3 == 0 && a.pos[2] > -0.5))
        {
            a.element = Element::Ge;
        }
    }
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    passivate_part(&mut atoms, part_id, &opts, next_id, budget)
        .map_err(|e| format!("passivate: {e}"))?;
    relax_part_in_place(&mut atoms);
    Ok(atoms)
}

fn run_export_templates(out_dir: &Path, include_v2: bool) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let budget = BuildBudget::default();
    let mut next_id = 1u32;

    println!("Exporting 30 heteroatomic DFT-solver templates (C, H, Si, Ge, N, O, F, S, Cl)...");

    // 1. Diamond cube (C, H)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let mut atoms = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "diamond_cube",
            "train",
            "bulk",
            assembly_from_single_part("diamond_cube", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 2. Diamond (100) 2x1 dimer slab (C, H)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-4.5, -3.6, -2.2), DVec3::new(4.5, 3.6, 2.2));
        let mut atoms = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            true,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "diamond_dimer_slab",
            "train",
            "bulk",
            assembly_from_single_part("diamond_dimer_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 3. Armchair (6,6) CNT (C, H)
    {
        let mut atoms = build_cnt_part(6, 6, 11.5, 0, &mut next_id, &budget)?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "cnt_6_6",
            "train",
            "cnt",
            assembly_from_single_part("cnt_6_6", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 4. Zigzag (8,0) CNT (C, H)
    {
        let mut atoms = build_cnt_part(8, 0, 10.0, 0, &mut next_id, &budget)?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "cnt_8_0",
            "train",
            "cnt",
            assembly_from_single_part("cnt_8_0", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 5. Cubic Silicon cube (Si, H)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-6.2), DVec3::splat(6.2));
        let mut atoms = build_crystal_part(
            Motif::silicon(),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::Si),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "silicon_cube",
            "train",
            "bulk",
            assembly_from_single_part("silicon_cube", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 6. Cubic 3C-SiC cube (C, Si, H)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-4.8), DVec3::splat(4.8));
        let mut atoms = build_crystal_part(
            Motif::sic_3c(),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "sic_3c_cube",
            "train",
            "bulk",
            assembly_from_single_part("sic_3c_cube", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 7. Cubic Germanium cube (Ge, H)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-6.4), DVec3::splat(6.4));
        let mut atoms = build_crystal_part(
            germanium_motif(),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::Ge),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "ge_cube",
            "train",
            "bulk",
            assembly_from_single_part("ge_cube", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 8. Ge-doped diamond / DCB6Ge tooltip motif (C, Ge, H)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let atoms = build_ge_doped_diamond(0, &vol, &mut next_id, &budget)?;
        save_template(
            out_dir,
            "dcb6ge_motif",
            "train",
            "bulk",
            assembly_from_single_part("dcb6ge_motif", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 9. Si-doped strained diamond tension shell (C, Si, H)
    {
        let atoms = build_si_doped_diamond(0, &mut next_id, &budget)?;
        save_template(
            out_dir,
            "si_doped_diamond",
            "train",
            "bulk",
            assembly_from_single_part("si_doped_diamond", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 10. Ether + Hydroxyl diamond slab (C, O, H)
    {
        let atoms = build_ether_hydroxyl_slab(0, &mut next_id, &budget)?;
        save_template(
            out_dir,
            "ether_hydroxyl_slab",
            "train",
            "bulk",
            assembly_from_single_part("ether_hydroxyl_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 11. Sulfur bearing-race diamond slab (C, S, H)
    {
        let atoms = build_sulfur_race_slab(0, &mut next_id, &budget)?;
        save_template(
            out_dir,
            "sulfur_race_slab",
            "train",
            "bulk",
            assembly_from_single_part("sulfur_race_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12. Nitrogen-spline + Fluorocarbon diamond slab (C, N, F, H)
    {
        let atoms = build_nitrogen_fluorine_slab(0, &mut next_id, &budget)?;
        save_template(
            out_dir,
            "nitrogen_fluorine_slab",
            "train",
            "bulk",
            assembly_from_single_part("nitrogen_fluorine_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12b. Mixed Si + O-ether/hydroxyl diamond slab (teaches intra-part Si-O environments)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -2.2), DVec3::new(3.6, 3.6, 2.2));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize mixed_si_o: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for a in &mut atoms {
            if a.element == Element::C && a.bond_count() == 4 && a.pos[0] < 0.0 {
                a.element = Element::Si;
            } else if a.element == Element::C && a.bond_count() == 2 && a.pos[2] > 0.2 {
                a.element = Element::O;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate mixed_si_o: {e}"))?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::O,
            1.42,
            0.96,
            0,
            |hp, dir| dir.z > 0.4 && hp.x >= -1.0,
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "mixed_si_o_slab",
            "train",
            "bulk",
            assembly_from_single_part("mixed_si_o_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12c. Mixed S + N + F diamond slab (teaches intra-part S-N, S-F, N-F environments)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -2.2), DVec3::new(3.6, 3.6, 2.2));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize mixed_snf: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for a in &mut atoms {
            if a.element == Element::C && a.bond_count() == 2 && a.pos[2] < -0.2 {
                a.element = Element::S;
                a.hybridization = Hybridization::Sp3;
                a.pos[2] -= 0.18;
            } else if a.element == Element::C && a.bond_count() == 3 && a.pos[0] > -0.5 {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate mixed_snf: {e}"))?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::S,
            1.78,
            1.33,
            0,
            |hp, dir| dir.z < -0.35 && hp.x <= 1.0,
            &mut next_id,
            &budget,
        )?;
        decorate_fluorine_caps(&mut atoms, |_hp, dir| dir.z > 0.45);
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "mixed_s_n_f_slab",
            "train",
            "bulk",
            assembly_from_single_part("mixed_s_n_f_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12d. Curved spherical Si + O diamondoid cluster (diverse non-planar Si-O-C-H environments)
    {
        let vol = VolumeExpr::Sphere {
            center: DVec3::ZERO,
            radius: 4.4,
        };
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize hetero_sphere_si_o: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for (i, a) in atoms.iter_mut().enumerate() {
            if a.element == Element::C && a.bond_count() == 4 && i % 3 == 0 {
                a.element = Element::Si;
            } else if a.element == Element::C && a.bond_count() == 2 && a.pos[0] > 0.0 {
                a.element = Element::O;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate hetero_sphere_si_o: {e}"))?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::O,
            1.42,
            0.96,
            0,
            |hp, dir| dir.x > 0.35 && hp.z >= -1.5,
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "hetero_sphere_si_o",
            "train",
            "bulk",
            assembly_from_single_part("hetero_sphere_si_o", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12e. Curved spherical S + N + F diamondoid cluster (diverse non-planar S-N-F-C-H environments)
    {
        let vol = VolumeExpr::Sphere {
            center: DVec3::ZERO,
            radius: 4.4,
        };
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize hetero_sphere_s_n_f: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for a in &mut atoms {
            if a.element == Element::C && a.bond_count() == 2 && a.pos[0] < 0.0 {
                a.element = Element::S;
                a.hybridization = Hybridization::Sp3;
                a.pos[0] -= 0.15;
            } else if a.element == Element::C && a.bond_count() == 3 && a.pos[0] >= 0.0 {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate hetero_sphere_s_n_f: {e}"))?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::S,
            1.78,
            1.33,
            0,
            |_hp, dir| dir.x < -0.35,
            &mut next_id,
            &budget,
        )?;
        decorate_fluorine_caps(&mut atoms, |_hp, dir| dir.z > 0.35);
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "hetero_sphere_s_n_f",
            "train",
            "bulk",
            assembly_from_single_part("hetero_sphere_s_n_f", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12f. Rich Nitrogen + Fluorine diamond block (many N & F across all facets/corners)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize hetero_rich_n_f: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for (i, a) in atoms.iter_mut().enumerate() {
            if a.element == Element::C && a.bond_count() == 3 && i % 2 == 0 {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate hetero_rich_n_f: {e}"))?;
        decorate_fluorine_caps(&mut atoms, |hp, _dir| hp.z > 0.0 || hp.x > 1.2);
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "hetero_rich_n_f",
            "train",
            "bulk",
            assembly_from_single_part("hetero_rich_n_f", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 12g. Rich Oxygen + Sulfur diamond block (diverse O & S environments)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize hetero_rich_o_s: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for a in &mut atoms {
            if a.element == Element::C && a.bond_count() == 2 {
                if a.pos[2] >= 0.0 {
                    a.element = Element::O;
                    a.hybridization = Hybridization::Sp3;
                } else {
                    a.element = Element::S;
                    a.hybridization = Hybridization::Sp3;
                    a.pos[2] -= 0.15;
                }
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate hetero_rich_o_s: {e}"))?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::O,
            1.42,
            0.96,
            0,
            |hp, dir| hp.z > 0.5 && dir.z > 0.2,
            &mut next_id,
            &budget,
        )?;
        decorate_chalcogen_caps(
            &mut atoms,
            Element::S,
            1.78,
            1.33,
            0,
            |hp, dir| hp.z < -0.5 && dir.z < -0.2,
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "hetero_rich_o_s",
            "train",
            "bulk",
            assembly_from_single_part("hetero_rich_o_s", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 13. Sliding diamond slabs (C, H, 2-part Z-normal, X-slip PMF)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let mut slab_a = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        let mut slab_b = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            1,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut slab_a);
        relax_part_in_place(&mut slab_b);
        let z_max = slab_a
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_b
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_slabs_ch",
            slab_a,
            slab_b,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.65),
        );
        save_template(
            out_dir,
            "sliding_slabs_ch",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            2.65,
        )?;
    }

    // 14. Parallel sliding (6,6) CNTs (C, H, 2-part X-normal, Z-slip PMF)
    {
        let mut cnt_a = build_cnt_part(6, 6, 8.5, 0, &mut next_id, &budget)?;
        let mut cnt_b = build_cnt_part(6, 6, 8.5, 1, &mut next_id, &budget)?;
        relax_part_in_place(&mut cnt_a);
        relax_part_in_place(&mut cnt_b);
        let x_max = cnt_a
            .iter()
            .map(|a| a.pos[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min = cnt_b.iter().map(|a| a.pos[0]).fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_cnts_ch",
            cnt_a,
            cnt_b,
            DVec3::new((x_max - x_min) + 3.1, 0.0, 0.0),
        );
        save_template(
            out_dir,
            "sliding_cnts_ch",
            "train",
            "slide",
            asm,
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 0.0, 1.0]),
            2.46,
            3.10,
        )?;
    }

    // 15. Sliding Oxygen-bore vs Sulfur-race slabs (C, O, S, H, 2-part Z-normal, X-slip PMF)
    {
        let slab_o = build_ether_hydroxyl_slab(0, &mut next_id, &budget)?;
        let slab_s = build_sulfur_race_slab(1, &mut next_id, &budget)?;
        let z_max = slab_o
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_s
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_oh_sh",
            slab_o,
            slab_s,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.85),
        );
        save_template(
            out_dir,
            "sliding_oh_sh",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            2.85,
        )?;
    }

    // 16. Sliding Fluorocarbon/N slab vs Fluorinated/H diamond slab (C, N, F, H)
    {
        let slab_nf = build_nitrogen_fluorine_slab(0, &mut next_id, &budget)?;
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let mut slab_f = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            1,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_fluorine_caps(&mut slab_f, |hp, dir| dir.z < -0.35 && hp.y >= -1.0);
        relax_part_in_place(&mut slab_f);
        let z_max = slab_nf
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_f
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_cf_nf",
            slab_nf,
            slab_f,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.85),
        );
        save_template(
            out_dir,
            "sliding_cf_nf",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            2.85,
        )?;
    }

    // 17. Sliding 3C-SiC vs Ge-doped diamond (C, Si, Ge, H)
    {
        let vol_sic = VolumeExpr::aabb(DVec3::new(-4.3, -4.3, -2.1), DVec3::new(4.3, 4.3, 2.1));
        let mut slab_sic = build_crystal_part(
            Motif::sic_3c(),
            &vol_sic,
            0,
            false,
            Passivant::Hydrogen,
            None,
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut slab_sic);
        let vol_ge = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let slab_ge = build_ge_doped_diamond(1, &vol_ge, &mut next_id, &budget)?;
        let z_max = slab_sic
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_ge
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_sic_ge",
            slab_sic,
            slab_ge,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.85),
        );
        save_template(
            out_dir,
            "sliding_sic_ge",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            2.85,
        )?;
    }

    // 18. HELD-OUT TEST 1: Diamond cylinder + (5,5) CNT (C, H, unseen geometry)
    {
        let cyl = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, 4.0, 2.7);
        let mut diam = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &cyl,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        let mut cnt = build_cnt_part(5, 5, 7.5, 1, &mut next_id, &budget)?;
        relax_part_in_place(&mut diam);
        relax_part_in_place(&mut cnt);
        let x_max = diam
            .iter()
            .map(|a| a.pos[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min = cnt.iter().map(|a| a.pos[0]).fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "heldout_cyl_cnt",
            diam,
            cnt,
            DVec3::new((x_max - x_min) + 2.65, 0.0, 0.0),
        );
        save_template(
            out_dir,
            "heldout_cyl_cnt",
            "test",
            "slide",
            asm,
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 0.0, 1.0]),
            3.6,
            2.65,
        )?;
    }

    // 19. HELD-OUT TEST 2: Unseen heteroatomic interface (C, H, Si, O, S, N, F all together!)
    {
        // Part 0: Cylindrical Si-doped + O-ether/hydroxyl housing patch
        let vol_a = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, 4.0, 2.7);
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut part_a = materialize_crystal(&frame, &vol_a, 0, next_id, &budget)
            .map_err(|e| format!("materialize heldout A: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(part_a.len()).unwrap_or(0));
        prune_stubs(&mut part_a, 0, 2);
        infer_part_bonds(&mut part_a, 0);
        for a in &mut part_a {
            if a.element == Element::C && a.bond_count() == 4 && a.pos[0] < -0.6 {
                a.element = Element::Si;
            } else if a.element == Element::C && a.bond_count() == 2 && a.pos[0] > 0.5 {
                a.element = Element::O;
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut part_a, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate heldout A: {e}"))?;
        decorate_chalcogen_caps(
            &mut part_a,
            Element::O,
            1.42,
            0.96,
            0,
            |_hp, dir| dir.x > 0.45,
            &mut next_id,
            &budget,
        )?;
        relax_part_in_place(&mut part_a);

        // Part 1: Cylindrical S-race + N-spline + F-cap rotor patch
        let vol_b = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, 3.8, 2.7);
        let mut part_b = materialize_crystal(&frame, &vol_b, 1, next_id, &budget)
            .map_err(|e| format!("materialize heldout B: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(part_b.len()).unwrap_or(0));
        prune_stubs(&mut part_b, 1, 2);
        infer_part_bonds(&mut part_b, 1);
        for a in &mut part_b {
            if a.element == Element::C && a.bond_count() == 2 && a.pos[0] < -0.5 {
                a.element = Element::S;
                a.hybridization = Hybridization::Sp3;
                a.pos[0] -= 0.18;
            } else if a.element == Element::C && a.bond_count() == 3 && a.pos[0] > 0.5 {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        passivate_part(&mut part_b, 1, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate heldout B: {e}"))?;
        decorate_chalcogen_caps(
            &mut part_b,
            Element::S,
            1.78,
            1.33,
            1,
            |_hp, dir| dir.x < -0.45,
            &mut next_id,
            &budget,
        )?;
        decorate_fluorine_caps(&mut part_b, |_hp, dir| dir.z > 0.55);
        relax_part_in_place(&mut part_b);

        let x_max = part_a
            .iter()
            .map(|a| a.pos[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min = part_b
            .iter()
            .map(|a| a.pos[0])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "heldout_hetero_bearing",
            part_a,
            part_b,
            DVec3::new((x_max - x_min) + 2.85, 0.0, 0.0),
        );
        save_template(
            out_dir,
            "heldout_hetero_bearing",
            "test",
            "slide",
            asm,
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 0.0, 1.0]),
            3.567,
            2.85,
        )?;
    }

    // 20. Chlorinated diamond slab (C, H, Cl — dense C-Cl surface passivation & Cl-Cl/Cl-H contacts)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let mut atoms = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_chlorine_caps(&mut atoms, |hp, dir, _| {
            dir.z > 0.35 || (dir.z < -0.35 && hp.x >= 0.0) || (dir.x > 0.45 && hp.z >= -0.5)
        });
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "cl_diamond_slab",
            "train",
            "bulk",
            assembly_from_single_part("cl_diamond_slab", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 21. Heteroatomic Si/Ge/N/O/S/F + Cl diamond block (cross-species Cl covalent & steric pairs)
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let mut atoms = materialize_crystal(&frame, &vol, 0, next_id, &budget)
            .map_err(|e| format!("materialize cl_hetero_block: {e}"))?;
        next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        for (i, a) in atoms.iter_mut().enumerate() {
            if a.element == Element::C && a.bond_count() == 4 && a.pos[0] < -0.6 && i % 2 == 0 {
                a.element = Element::Si;
            } else if a.element == Element::C
                && a.bond_count() == 3
                && a.pos[0] > 0.6
                && a.pos[2] > 0.0
                && i % 2 == 0
            {
                a.element = Element::Ge;
            } else if a.element == Element::C && a.bond_count() == 3 && a.pos[1] > 0.6 && i % 3 == 0
            {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            } else if a.element == Element::C && a.bond_count() == 2 && a.pos[2] < -0.2 {
                a.element = if a.pos[0] >= 0.0 {
                    Element::O
                } else {
                    Element::S
                };
                a.hybridization = Hybridization::Sp3;
            }
        }
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget)
            .map_err(|e| format!("passivate cl_hetero_block: {e}"))?;
        decorate_chlorine_caps(&mut atoms, |hp, dir, host_el| {
            matches!(host_el, Element::Si | Element::Ge) || dir.z > 0.35 || hp.x > 0.8
        });
        decorate_fluorine_caps(&mut atoms, |hp, dir| dir.z < -0.35 && hp.y < 0.0);
        relax_part_in_place(&mut atoms);
        save_template(
            out_dir,
            "cl_hetero_block",
            "train",
            "bulk",
            assembly_from_single_part("cl_hetero_block", atoms),
            None,
            None,
            0.0,
            0.0,
        )?;
    }

    // 22. Sliding Cl-passivated slab vs mixed F/O/S/N/H slab (Cl inter-part vdW + dipole pairs)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let mut slab_cl = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_chlorine_caps(&mut slab_cl, |_hp, dir, _| dir.z > 0.35);
        relax_part_in_place(&mut slab_cl);

        let mut slab_mix = build_sulfur_race_slab(1, &mut next_id, &budget)?;
        decorate_fluorine_caps(&mut slab_mix, |hp, dir| dir.z < -0.35 && hp.x > 0.2);
        relax_part_in_place(&mut slab_mix);

        let z_max = slab_cl
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_mix
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_cl_hetero",
            slab_cl,
            slab_mix,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 3.05),
        );
        save_template(
            out_dir,
            "sliding_cl_hetero",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            3.05,
        )?;
    }

    // 23. Sliding Cl-passivated vs Cl-passivated diamond slabs (pins Cl-Cl wall & dispersion tail)
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let mut slab_a = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_chlorine_caps(&mut slab_a, |_hp, dir, _| dir.z > 0.35);
        relax_part_in_place(&mut slab_a);

        let mut slab_b = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol,
            1,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_chlorine_caps(&mut slab_b, |_hp, dir, _| dir.z < -0.35);
        relax_part_in_place(&mut slab_b);

        let z_max = slab_a
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = slab_b
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "sliding_cl_cl",
            slab_a,
            slab_b,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 3.25),
        );
        save_template(
            out_dir,
            "sliding_cl_cl",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            3.25,
        )?;
    }

    // 24. HELD-OUT TEST 3: Chlorinated diamond cylinder + (5,5) CNT (strictly unseen Cl geometry)
    {
        let cyl = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, 4.0, 2.7);
        let mut diam = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &cyl,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            &mut next_id,
            &budget,
        )?;
        decorate_chlorine_caps(&mut diam, |_hp, dir, _| dir.x > 0.30 || dir.z > 0.55);
        let mut cnt = build_cnt_part(5, 5, 7.5, 1, &mut next_id, &budget)?;
        relax_part_in_place(&mut diam);
        relax_part_in_place(&mut cnt);
        let x_max = diam
            .iter()
            .map(|a| a.pos[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min = cnt.iter().map(|a| a.pos[0]).fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "heldout_cl_cnt",
            diam,
            cnt,
            DVec3::new((x_max - x_min) + 3.00, 0.0, 0.0),
        );
        save_template(
            out_dir,
            "heldout_cl_cnt",
            "test",
            "slide",
            asm,
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 0.0, 1.0]),
            3.6,
            3.00,
        )?;
    }

    if include_v2 {
        export_v2_dimer_and_bearing_templates(out_dir, &mut next_id, &budget)?;
    }

    println!("Exported templates into {}", out_dir.display());
    Ok(())
}

/// Builds a closed-shell, valence-exact small probe molecule for `el` whose atom `0` is the
/// target element `el` positioned at `(0, 0, 0)` and sterically exposed along `+Z` (if `flip_z`
/// is `false`) or `-Z` (if `flip_z` is `true`).
fn build_exposed_probe_molecule(
    el: Element,
    part_id: u16,
    flip_z: bool,
    next_id: &mut u32,
) -> Vec<Atom> {
    let sgn = if flip_z { -1.0_f64 } else { 1.0_f64 };
    let mut atoms: Vec<Atom> = Vec::new();
    let mut add = |pos: [f64; 3], element: Element, hyb: Hybridization| -> usize {
        let idx = atoms.len();
        let a = Atom::new(
            [pos[0], pos[1], pos[2] * sgn],
            element,
            hyb,
            part_id,
            *next_id,
        );
        *next_id = next_id.wrapping_add(1);
        atoms.push(a);
        idx
    };
    let link = |atoms: &mut [Atom], i: usize, j: usize, order: BondOrder| {
        atoms[i].add_bond(j, order);
        atoms[j].add_bond(i, order);
    };

    // Tetrahedral back-cone helper around a central atom at `center` pointing its apex along `+Z`.
    let add_tripod = |atoms: &mut Vec<Atom>,
                      next_id: &mut u32,
                      center_idx: usize,
                      center_z: f64,
                      bond_len: f64,
                      z_dir: f64,
                      cap_el: Element| {
        let cos_t = 1.0 / 3.0;
        let sin_t = (8.0_f64 / 9.0).sqrt();
        for k in 0..3 {
            let phi = (k as f64) * (std::f64::consts::TAU / 3.0);
            let p = [
                bond_len * sin_t * phi.cos(),
                bond_len * sin_t * phi.sin(),
                (center_z + z_dir * bond_len * cos_t) * sgn,
            ];
            let idx = atoms.len();
            let a = Atom::new(
                p,
                cap_el,
                if cap_el == Element::H {
                    Hybridization::Terminal
                } else {
                    Hybridization::Sp3
                },
                part_id,
                *next_id,
            );
            *next_id = next_id.wrapping_add(1);
            atoms.push(a);
            atoms[center_idx].add_bond(idx, BondOrder::Single);
            atoms[idx].add_bond(center_idx, BondOrder::Single);
        }
    };

    match el {
        Element::H => {
            // CH4 with apex H at origin, C behind at z = -1.09 Å.
            let h0 = add([0.0, 0.0, 0.0], Element::H, Hybridization::Terminal);
            let c = add([0.0, 0.0, -1.09], Element::C, Hybridization::Sp3);
            link(&mut atoms, h0, c, BondOrder::Single);
            add_tripod(&mut atoms, next_id, c, -1.09, 1.09, -1.0, Element::H);
        }
        Element::C => {
            // Planar C2H4 in xy-plane (sp2 C=C) so C is directly exposed along +/-Z with zero H shield.
            let c0 = add([0.0, 0.0, 0.0], Element::C, Hybridization::Sp2);
            let c1 = add([1.34, 0.0, 0.0], Element::C, Hybridization::Sp2);
            let h0 = add([-0.54, 0.93, 0.0], Element::H, Hybridization::Terminal);
            let h1 = add([-0.54, -0.93, 0.0], Element::H, Hybridization::Terminal);
            let h2 = add([1.88, 0.93, 0.0], Element::H, Hybridization::Terminal);
            let h3 = add([1.88, -0.93, 0.0], Element::H, Hybridization::Terminal);
            link(&mut atoms, c0, c1, BondOrder::Double);
            link(&mut atoms, c0, h0, BondOrder::Single);
            link(&mut atoms, c0, h1, BondOrder::Single);
            link(&mut atoms, c1, h2, BondOrder::Single);
            link(&mut atoms, c1, h3, BondOrder::Single);
        }
        Element::Si => {
            // SiH4 with 3-H face tilted at z = +0.49 Å, r_xy = 1.39 Å so central Si at z = 0
            // is closer along Z than any H inside the repulsive wall (d < 2.2 Å).
            let si = add([0.0, 0.0, 0.0], Element::Si, Hybridization::Sp3);
            let h_back = add([0.0, 0.0, -1.48], Element::H, Hybridization::Terminal);
            link(&mut atoms, si, h_back, BondOrder::Single);
            add_tripod(&mut atoms, next_id, si, 0.0, 1.48, 1.0, Element::H);
        }
        Element::Ge => {
            // GeH4 with Ge at z = 0, single H at -1.53 Å, 3-H tripod at z = +0.51, r_xy = 1.44 Å.
            let ge = add([0.0, 0.0, 0.0], Element::Ge, Hybridization::Sp3);
            let h_back = add([0.0, 0.0, -1.53], Element::H, Hybridization::Terminal);
            link(&mut atoms, ge, h_back, BondOrder::Single);
            add_tripod(&mut atoms, next_id, ge, 0.0, 1.53, 1.0, Element::H);
        }
        Element::N => {
            // NH3 with N lone pair at origin and 3 H pointing back along -Z.
            let n0 = add([0.0, 0.0, 0.0], Element::N, Hybridization::Sp3);
            add_tripod(&mut atoms, next_id, n0, 0.0, 1.01, -1.0, Element::H);
        }
        Element::O => {
            // H2O with O lone pairs at origin and 2 H pointing back along -Z.
            let o0 = add([0.0, 0.0, 0.0], Element::O, Hybridization::Sp3);
            let h0 = add([0.76, 0.0, -0.59], Element::H, Hybridization::Terminal);
            let h1 = add([-0.76, 0.0, -0.59], Element::H, Hybridization::Terminal);
            link(&mut atoms, o0, h0, BondOrder::Single);
            link(&mut atoms, o0, h1, BondOrder::Single);
        }
        Element::F => {
            // CH3F with F exposed at origin and C-H3 behind along -Z.
            let f0 = add([0.0, 0.0, 0.0], Element::F, Hybridization::Sp3);
            let c = add([0.0, 0.0, -1.38], Element::C, Hybridization::Sp3);
            link(&mut atoms, f0, c, BondOrder::Single);
            add_tripod(&mut atoms, next_id, c, -1.38, 1.09, -1.0, Element::H);
        }
        Element::S => {
            // H2S with S lone pairs at origin and 2 H pointing back along -Z.
            let s0 = add([0.0, 0.0, 0.0], Element::S, Hybridization::Sp3);
            let h0 = add([0.96, 0.0, -0.94], Element::H, Hybridization::Terminal);
            let h1 = add([-0.96, 0.0, -0.94], Element::H, Hybridization::Terminal);
            link(&mut atoms, s0, h0, BondOrder::Single);
            link(&mut atoms, s0, h1, BondOrder::Single);
        }
        Element::Cl => {
            // CH3Cl with Cl exposed at origin and C-H3 behind along -Z.
            let cl0 = add([0.0, 0.0, 0.0], Element::Cl, Hybridization::Sp3);
            let c = add([0.0, 0.0, -1.78], Element::C, Hybridization::Sp3);
            link(&mut atoms, cl0, c, BondOrder::Single);
            add_tripod(&mut atoms, next_id, c, -1.78, 1.09, -1.0, Element::H);
        }
        _ => {
            let h0 = add([0.0, 0.0, 0.0], Element::H, Hybridization::Terminal);
            let c = add([0.0, 0.0, -1.09], Element::C, Hybridization::Sp3);
            link(&mut atoms, h0, c, BondOrder::Single);
            add_tripod(&mut atoms, next_id, c, -1.09, 1.09, -1.0, Element::H);
        }
    }
    atoms
}

/// Builds a closed-shell non-H-bonding functional-group probe (`CH3-O-CH3`, `CH3-S-CH3`, `N(CH3)3`,
/// `CF4`, `CCl4`) with the heteroatom exposed along `+Z` (or `-Z` if `flip_z`).
fn build_functional_probe(kind: &str, part_id: u16, flip_z: bool, next_id: &mut u32) -> Vec<Atom> {
    let sgn = if flip_z { -1.0_f64 } else { 1.0_f64 };
    let mut atoms: Vec<Atom> = Vec::new();
    let add = |atoms: &mut Vec<Atom>,
               next_id: &mut u32,
               p: [f64; 3],
               el: Element,
               hyb: Hybridization|
     -> usize {
        let idx = atoms.len();
        atoms.push(Atom::new(
            [p[0], p[1], p[2] * sgn],
            el,
            hyb,
            part_id,
            *next_id,
        ));
        *next_id = next_id.wrapping_add(1);
        idx
    };
    let link = |atoms: &mut [Atom], i: usize, j: usize| {
        atoms[i].add_bond(j, BondOrder::Single);
        atoms[j].add_bond(i, BondOrder::Single);
    };
    let cap_methyl = |atoms: &mut Vec<Atom>, next_id: &mut u32, c_idx: usize, anchor: DVec3| {
        let c_pos = atoms[c_idx].position();
        let axis = (c_pos - anchor).normalize_or(DVec3::NEG_Z);
        let ref_v = if axis.x.abs() < 0.8 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let u = axis.cross(ref_v).normalize();
        let v = axis.cross(u).normalize();
        for k in 0..3 {
            let phi = (k as f64) * (std::f64::consts::TAU / 3.0);
            let dir = (axis * (1.0 / 3.0)
                + (u * phi.cos() + v * phi.sin()) * (8.0_f64.sqrt() / 3.0))
                .normalize();
            let hp = c_pos + dir * 1.09;
            let idx = atoms.len();
            atoms.push(Atom::new(
                [hp.x, hp.y, hp.z],
                Element::H,
                Hybridization::Terminal,
                part_id,
                *next_id,
            ));
            *next_id = next_id.wrapping_add(1);
            atoms[c_idx].add_bond(idx, BondOrder::Single);
            atoms[idx].add_bond(c_idx, BondOrder::Single);
        }
    };

    match kind {
        "ether" => {
            // Dimethyl ether CH3-O-CH3: O exposed at origin, methyls tilted toward -Z.
            let o = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, 0.0],
                Element::O,
                Hybridization::Sp3,
            );
            let c1 = add(
                &mut atoms,
                next_id,
                [1.16, 0.0, -0.82],
                Element::C,
                Hybridization::Sp3,
            );
            let c2 = add(
                &mut atoms,
                next_id,
                [-1.16, 0.0, -0.82],
                Element::C,
                Hybridization::Sp3,
            );
            link(&mut atoms, o, c1);
            link(&mut atoms, o, c2);
            let op = atoms[o].position();
            cap_methyl(&mut atoms, next_id, c1, op);
            cap_methyl(&mut atoms, next_id, c2, op);
        }
        "thioether" => {
            // Dimethyl sulfide CH3-S-CH3: S exposed at origin, methyls tilted toward -Z.
            let s = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, 0.0],
                Element::S,
                Hybridization::Sp3,
            );
            let c1 = add(
                &mut atoms,
                next_id,
                [1.40, 0.0, -1.16],
                Element::C,
                Hybridization::Sp3,
            );
            let c2 = add(
                &mut atoms,
                next_id,
                [-1.40, 0.0, -1.16],
                Element::C,
                Hybridization::Sp3,
            );
            link(&mut atoms, s, c1);
            link(&mut atoms, s, c2);
            let sp = atoms[s].position();
            cap_methyl(&mut atoms, next_id, c1, sp);
            cap_methyl(&mut atoms, next_id, c2, sp);
        }
        "amine" => {
            // Trimethylamine N(CH3)3: N lone pair exposed at origin, 3 methyls toward -Z.
            let n0 = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, 0.0],
                Element::N,
                Hybridization::Sp3,
            );
            let np = atoms[n0].position();
            for k in 0..3 {
                let phi = (k as f64) * (std::f64::consts::TAU / 3.0);
                let c = add(
                    &mut atoms,
                    next_id,
                    [1.38 * phi.cos(), 1.38 * phi.sin(), -0.52],
                    Element::C,
                    Hybridization::Sp3,
                );
                link(&mut atoms, n0, c);
                cap_methyl(&mut atoms, next_id, c, np);
            }
        }
        "cf4" => {
            let f0 = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, 0.0],
                Element::F,
                Hybridization::Sp3,
            );
            let c = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, -1.35],
                Element::C,
                Hybridization::Sp3,
            );
            link(&mut atoms, f0, c);
            let cos_t = 1.0 / 3.0;
            let sin_t = (8.0_f64 / 9.0).sqrt();
            for k in 0..3 {
                let phi = (k as f64) * (std::f64::consts::TAU / 3.0);
                let fk = add(
                    &mut atoms,
                    next_id,
                    [
                        1.35 * sin_t * phi.cos(),
                        1.35 * sin_t * phi.sin(),
                        -1.35 - 1.35 * cos_t,
                    ],
                    Element::F,
                    Hybridization::Sp3,
                );
                link(&mut atoms, c, fk);
            }
        }
        "ccl4" => {
            let cl0 = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, 0.0],
                Element::Cl,
                Hybridization::Sp3,
            );
            let c = add(
                &mut atoms,
                next_id,
                [0.0, 0.0, -1.77],
                Element::C,
                Hybridization::Sp3,
            );
            link(&mut atoms, cl0, c);
            let cos_t = 1.0 / 3.0;
            let sin_t = (8.0_f64 / 9.0).sqrt();
            for k in 0..3 {
                let phi = (k as f64) * (std::f64::consts::TAU / 3.0);
                let clk = add(
                    &mut atoms,
                    next_id,
                    [
                        1.77 * sin_t * phi.cos(),
                        1.77 * sin_t * phi.sin(),
                        -1.77 - 1.77 * cos_t,
                    ],
                    Element::Cl,
                    Hybridization::Sp3,
                );
                link(&mut atoms, c, clk);
            }
        }
        _ => {
            return build_exposed_probe_molecule(Element::H, part_id, flip_z, next_id);
        }
    }
    atoms
}

fn export_v2_dimer_and_bearing_templates(
    out_dir: &Path,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(), String> {
    println!(
        "Exporting v2 45-pair radial dimer sweeps + functional probes + curved bearing slices..."
    );
    let species9 = [
        Element::C,
        Element::H,
        Element::Si,
        Element::Ge,
        Element::N,
        Element::O,
        Element::F,
        Element::S,
        Element::Cl,
    ];

    // 1. All 45 unordered element pairs via sterically exposed closed-shell dimers.
    for (i, &ea) in species9.iter().enumerate() {
        for &eb in &species9[i..] {
            let name = format!(
                "dimer_sweep_{}_{}",
                ea.symbol().to_ascii_lowercase(),
                eb.symbol().to_ascii_lowercase()
            );
            let mut mol_a = build_exposed_probe_molecule(ea, 0, false, next_id);
            let mut mol_b = build_exposed_probe_molecule(eb, 1, true, next_id);
            // Slightly rotate B around Z (60°) so identical molecules stagger hydrogens cleanly.
            let c60 = (std::f64::consts::PI / 3.0).cos();
            let s60 = (std::f64::consts::PI / 3.0).sin();
            for a in &mut mol_b {
                let (x, y) = (a.pos[0], a.pos[1]);
                a.pos[0] = c60 * x - s60 * y;
                a.pos[1] = s60 * x + c60 * y;
            }
            relax_part_in_place(&mut mol_a);
            relax_part_in_place(&mut mol_b);
            // Re-center apex atom 0 at origin after UFF pre-relax.
            let a0 = mol_a[0].pos;
            for a in &mut mol_a {
                a.pos = [a.pos[0] - a0[0], a.pos[1] - a0[1], a.pos[2] - a0[2]];
            }
            let b0 = mol_b[0].pos;
            for a in &mut mol_b {
                a.pos = [a.pos[0] - b0[0], a.pos[1] - b0[1], a.pos[2] - b0[2]];
            }
            let r_vdw = ea.vdw_radius_angstrom() + eb.vdw_radius_angstrom();
            let r_min = (0.58 * r_vdw).clamp(1.55, 2.35);
            let asm = assembly_from_two_parts(&name, mol_a, mol_b, DVec3::new(0.0, 0.0, r_vdw));
            save_template(
                out_dir,
                &name,
                "train",
                "dimer_sweep",
                asm,
                Some([0.0, 0.0, 1.0]),
                None,
                7.5,
                r_min,
            )?;
        }
    }

    // 2. Non-H-bonding functional-group probes vs CH4 (separates nonpolar alkane vdW from H-bonds).
    for (fname, r_min) in [
        ("ether", 1.75_f64),
        ("thioether", 1.95_f64),
        ("amine", 1.80_f64),
        ("cf4", 1.70_f64),
        ("ccl4", 1.95_f64),
    ] {
        let name = format!("dimer_{fname}_ch4");
        let mut mol_a = build_functional_probe(fname, 0, false, next_id);
        let mut mol_b = build_exposed_probe_molecule(Element::H, 1, true, next_id);
        relax_part_in_place(&mut mol_a);
        relax_part_in_place(&mut mol_b);
        let a0 = mol_a[0].pos;
        for a in &mut mol_a {
            a.pos = [a.pos[0] - a0[0], a.pos[1] - a0[1], a.pos[2] - a0[2]];
        }
        let b0 = mol_b[0].pos;
        for a in &mut mol_b {
            a.pos = [a.pos[0] - b0[0], a.pos[1] - b0[1], a.pos[2] - b0[2]];
        }
        let asm = assembly_from_two_parts(&name, mol_a, mol_b, DVec3::new(0.0, 0.0, 3.2));
        save_template(
            out_dir,
            &name,
            "train",
            "dimer_sweep",
            asm,
            Some([0.0, 0.0, 1.0]),
            None,
            7.5,
            r_min,
        )?;
    }

    // 3. Curved strained-shell bearing-slice training templates (distinct geometry from held-out).
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    // 3a. C/N/O/S/H curved bearing slice (mirrors strained-shell heteroatomic bearing contact).
    {
        let vol_a = VolumeExpr::aabb(DVec3::new(-4.0, -3.2, -1.8), DVec3::new(4.0, 3.2, 1.8));
        let mut part_a = materialize_crystal(&frame, &vol_a, 0, *next_id, budget)
            .map_err(|e| format!("bearing_slice_cnosh A: {e}"))?;
        *next_id = next_id.wrapping_add(u32::try_from(part_a.len()).unwrap_or(0));
        prune_stubs(&mut part_a, 0, 2);
        infer_part_bonds(&mut part_a, 0);
        for a in &mut part_a {
            if a.element == Element::C && a.bond_count() == 2 && a.pos[2] > 0.2 {
                a.element = Element::O;
                a.hybridization = Hybridization::Sp3;
            } else if a.element == Element::C
                && a.bond_count() == 3
                && a.pos[0] < 0.0
                && a.pos[2] > 0.0
            {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        passivate_part(&mut part_a, 0, &pass_opts, next_id, budget)
            .map_err(|e| format!("passivate cnosh A: {e}"))?;
        relax_part_in_place(&mut part_a);

        let mut part_b = materialize_crystal(&frame, &vol_a, 1, *next_id, budget)
            .map_err(|e| format!("bearing_slice_cnosh B: {e}"))?;
        *next_id = next_id.wrapping_add(u32::try_from(part_b.len()).unwrap_or(0));
        prune_stubs(&mut part_b, 1, 2);
        infer_part_bonds(&mut part_b, 1);
        for a in &mut part_b {
            if a.element == Element::C && a.bond_count() == 2 && a.pos[2] < -0.2 {
                a.element = Element::S;
                a.hybridization = Hybridization::Sp3;
                a.pos[2] -= 0.16;
            } else if a.element == Element::C
                && a.bond_count() == 3
                && a.pos[0] > 0.0
                && a.pos[2] < 0.0
            {
                a.element = Element::N;
                a.hybridization = Hybridization::Sp3;
            }
        }
        passivate_part(&mut part_b, 1, &pass_opts, next_id, budget)
            .map_err(|e| format!("passivate cnosh B: {e}"))?;
        relax_part_in_place(&mut part_b);

        let z_max = part_a
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = part_b
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "bearing_slice_cnosh",
            part_a,
            part_b,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.75),
        );
        save_template(
            out_dir,
            "bearing_slice_cnosh",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            3.567,
            2.75,
        )?;
    }

    // 3b. Curved Si/O/F/N bearing slice (diamondoid Si+O-ether housing vs CNT+F rotor).
    {
        let vol_a = VolumeExpr::aabb(DVec3::new(-4.0, -3.2, -1.8), DVec3::new(4.0, 3.2, 1.8));
        let mut part_a = materialize_crystal(&frame, &vol_a, 0, *next_id, budget)
            .map_err(|e| format!("bearing_slice_sif A: {e}"))?;
        *next_id = next_id.wrapping_add(u32::try_from(part_a.len()).unwrap_or(0));
        prune_stubs(&mut part_a, 0, 2);
        infer_part_bonds(&mut part_a, 0);
        for (idx, a) in part_a.iter_mut().enumerate() {
            if a.element == Element::C && a.bond_count() == 4 && idx % 3 == 0 {
                a.element = Element::Si;
            } else if a.element == Element::C && a.bond_count() == 2 && a.pos[2] > 0.2 {
                a.element = Element::O;
                a.hybridization = Hybridization::Sp3;
            }
        }
        passivate_part(&mut part_a, 0, &pass_opts, next_id, budget)
            .map_err(|e| format!("passivate sif A: {e}"))?;
        relax_part_in_place(&mut part_a);

        let mut part_b = build_cnt_part(7, 7, 7.5, 1, next_id, budget)?;
        // Orient CNT axis along X so curved CNT wall contacts the Z-normal diamondoid surface.
        for a in &mut part_b {
            let [x, y, z] = a.pos;
            a.pos = [z, y, x];
        }
        decorate_fluorine_caps(&mut part_b, |_hp, dir| dir.z < -0.2);
        relax_part_in_place(&mut part_b);

        let z_max = part_a
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = part_b
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "bearing_slice_sif",
            part_a,
            part_b,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.80),
        );
        save_template(
            out_dir,
            "bearing_slice_sif",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            2.46,
            2.80,
        )?;
    }

    // 3c. Pure C/H curved diamondoid vs (7,7) CNT sleeve bearing slice.
    {
        let vol_a = VolumeExpr::aabb(DVec3::new(-4.0, -3.2, -1.8), DVec3::new(4.0, 3.2, 1.8));
        let mut part_a = build_crystal_part(
            Motif::cubic_diamond(3.567),
            &vol_a,
            0,
            false,
            Passivant::Hydrogen,
            Some(Element::C),
            next_id,
            budget,
        )?;
        relax_part_in_place(&mut part_a);
        let mut part_b = build_cnt_part(7, 7, 7.5, 1, next_id, budget)?;
        for a in &mut part_b {
            let [x, y, z] = a.pos;
            a.pos = [z, y, x];
        }
        relax_part_in_place(&mut part_b);
        let z_max = part_a
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_min = part_b
            .iter()
            .map(|a| a.pos[2])
            .fold(f64::INFINITY, f64::min);
        let asm = assembly_from_two_parts(
            "bearing_slice_ch",
            part_a,
            part_b,
            DVec3::new(0.0, 0.0, (z_max - z_min) + 2.70),
        );
        save_template(
            out_dir,
            "bearing_slice_ch",
            "train",
            "slide",
            asm,
            Some([0.0, 0.0, 1.0]),
            Some([1.0, 0.0, 0.0]),
            2.46,
            2.70,
        )?;
    }

    Ok(())
}

fn run_attach_uff(
    templates_dir: &Path,
    teacher_dir: &Path,
    dataset_dir: &Path,
) -> Result<(), String> {
    fs::create_dir_all(dataset_dir).map_err(|e| format!("mkdir: {e}"))?;
    let mut files: Vec<PathBuf> = fs::read_dir(teacher_dir)
        .map_err(|e| format!("read_dir {}: {e}", teacher_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();

    let far_shift = DVec3::new(0.0, 0.0, 500.0);
    let mut total_envs = 0usize;
    let t0 = Instant::now();

    for path in files {
        let teach_txt =
            fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let teach: TeacherDataset = serde_json::from_str(&teach_txt)
            .map_err(|e| format!("parse {}: {e}", path.display()))?;
        let tmpl_path = templates_dir.join(format!("{}.json", teach.name));
        let tmpl_txt = fs::read_to_string(&tmpl_path)
            .map_err(|e| format!("read template {}: {e}", tmpl_path.display()))?;
        let tmpl: TemplateSpec = serde_json::from_str(&tmpl_txt)
            .map_err(|e| format!("parse template {}: {e}", tmpl_path.display()))?;

        let mut asm = tmpl.assembly;
        if let Some(first) = teach.frames.first() {
            for (atom, &p) in asm.atoms.iter_mut().zip(&first.positions) {
                atom.pos = p;
                atom.bonds.clear();
            }
            let part_count = asm.parts.len();
            for pid in 0..part_count {
                infer_part_bonds(&mut asm.atoms, pid as u16);
            }
        }
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let wolf_charges = compute_contact_wolf_charges(&asm);
        let n = asm.atoms.len();
        let part_ids = &teach.part_ids;
        let idx_a: Vec<usize> = part_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == 0).then_some(i))
            .collect();
        let idx_b: Vec<usize> = part_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p != 0).then_some(i))
            .collect();

        let mut records = Vec::with_capacity(teach.frames.len());
        let mut sum_f2 = 0.0_f64;
        let mut cnt_f = 0usize;

        for fr in teach.frames {
            let pos: Vec<DVec3> = fr.positions.iter().map(|&p| DVec3::from_array(p)).collect();
            let uff = evaluate_forces(&topo, &pos);

            for (fu, ft) in uff.forces.iter().zip(&fr.teacher_forces_ev_a) {
                let dx = ft[0] - fu.x;
                let dy = ft[1] - fu.y;
                let dz = ft[2] - fu.z;
                sum_f2 += dx * dx + dy * dy + dz * dz;
                cnt_f += 3;
            }

            let (inter_de, inter_df, inter_we, inter_wf) =
                if let (Some(ea), Some(fa), Some(eb), Some(fb)) = (
                    fr.teacher_iso_a_energy_ev,
                    fr.teacher_iso_a_forces_ev_a.as_ref(),
                    fr.teacher_iso_b_energy_ev,
                    fr.teacher_iso_b_forces_ev_a.as_ref(),
                ) {
                    let pos_sep: Vec<DVec3> = pos
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| if part_ids[i] != 0 { p + far_shift } else { p })
                        .collect();
                    let uff_sep = evaluate_forces(&topo, &pos_sep);

                    let e_int_teach = fr.teacher_energy_ev - ea - eb;
                    let e_int_uff = uff.energy.total_ev - uff_sep.energy.total_ev;

                    let mut df_int = vec![[0.0_f64; 3]; n];
                    for (loc_i, &glob_i) in idx_a.iter().enumerate() {
                        let ft_int = DVec3::from_array(fr.teacher_forces_ev_a[glob_i])
                            - DVec3::from_array(fa[loc_i]);
                        let fu_int = uff.forces[glob_i] - uff_sep.forces[glob_i];
                        let d = ft_int - fu_int;
                        df_int[glob_i] = [d.x, d.y, d.z];
                    }
                    for (loc_i, &glob_i) in idx_b.iter().enumerate() {
                        let ft_int = DVec3::from_array(fr.teacher_forces_ev_a[glob_i])
                            - DVec3::from_array(fb[loc_i]);
                        let fu_int = uff.forces[glob_i] - uff_sep.forces[glob_i];
                        let d = ft_int - fu_int;
                        df_int[glob_i] = [d.x, d.y, d.z];
                    }
                    let (we, wf) = evaluate_inter_part_wolf_dsf(
                        &pos,
                        part_ids,
                        &wolf_charges,
                        ATOMIC_CONTACT_CUTOFF_A,
                    );
                    let wf_arr: Vec<[f64; 3]> = wf.iter().map(|v| [v.x, v.y, v.z]).collect();
                    (
                        Some(e_int_teach - e_int_uff),
                        Some(df_int),
                        Some(we),
                        Some(wf_arr),
                    )
                } else {
                    (None, None, None, None)
                };

            records.push(FinalFrameRecord {
                tag: fr.tag,
                positions: fr.positions,
                uff_energy_ev: uff.energy.total_ev,
                uff_forces_ev_a: uff.forces.iter().map(|f| [f.x, f.y, f.z]).collect(),
                teacher_energy_ev: fr.teacher_energy_ev,
                teacher_forces_ev_a: fr.teacher_forces_ev_a,
                inter_delta_energy_ev: inter_de,
                inter_delta_forces_ev_a: inter_df,
                inter_wolf_energy_ev: inter_we,
                inter_wolf_forces_ev_a: inter_wf,
            });
        }

        let uff_rmse = (sum_f2 / (cnt_f.max(1) as f64)).sqrt() * 1000.0;
        println!(
            "  [{:<5}] {:<25} {:>3} atoms × {:>3} frames | raw UFF vs teacher F-RMSE = {:>7.1} meV/Å",
            teach.split,
            teach.name,
            n,
            records.len(),
            uff_rmse
        );
        total_envs += n * records.len();

        let out_ds = FinalDataset {
            name: teach.name.clone(),
            split: teach.split,
            teacher: teach.teacher,
            elements: teach.elements,
            part_ids: teach.part_ids,
            frames: records,
        };
        let out_path = dataset_dir.join(format!("{}.json", teach.name));
        let text = serde_json::to_string(&out_ds).map_err(|e| format!("serialize: {e}"))?;
        fs::write(&out_path, text).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    }

    println!(
        "Attached exact Rust UFF to {total_envs} atom environments in {:.2} s.",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_eval_two_scale(data_dir: &Path, weights_path: &Path) -> Result<(), String> {
    let pot = TwoScaleDeltaPotential::from_file(weights_path)
        .map_err(|e| format!("load two-scale weights: {e}"))?;
    let total_params = pot.parameter_count();
    let intra_params = pot.intra.parameter_count();
    let inter_pair_params = pot.inter_pair.parameter_count();
    let inter_mb_params = pot
        .inter_manybody
        .as_ref()
        .map_or(0, DeltaAceMlpPotential::parameter_count);
    println!(
        "Loaded {} ({total_params} params = {:.1} KB f32 | S={} | intra={} r_cut={:.2} Å D={} H={} | inter_pair={} r_cut={:.2} Å | inter_mb={})",
        pot.metadata.name,
        (total_params * 4) as f64 / 1024.0,
        pot.intra.species.len(),
        intra_params,
        pot.intra.r_cut,
        pot.intra.descriptor_dim(),
        pot.intra.hidden_dim,
        inter_pair_params,
        pot.inter_pair.r_cut,
        inter_mb_params,
    );
    println!();

    let mut files: Vec<PathBuf> = fs::read_dir(data_dir)
        .map_err(|e| format!("read_dir: {e}"))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();

    println!(
        "{:<25} {:<5} {:>12} {:>12} {:>8} {:>12} {:>12}",
        "Template", "Split", "UFF F-RMSE", "2S-Δ F-RMSE", "Gain", "UFF ΔE-RMSE", "2S-Δ ΔE-RMSE"
    );
    println!("{}", "-".repeat(94));

    let mut total_atoms_eval = 0usize;
    let mut total_eval_secs = 0.0_f64;

    for file in files {
        let text =
            fs::read_to_string(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
        let ds: FinalDataset =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", file.display()))?;
        let elements: Vec<Element> = ds
            .elements
            .iter()
            .map(|s| Element::from_symbol(s).ok_or_else(|| format!("unknown element {s}")))
            .collect::<Result<_, _>>()?;
        let n = elements.len();
        let part_ids = if ds.part_ids.len() == n {
            ds.part_ids.clone()
        } else {
            vec![0u16; n]
        };

        let mut uff_f2 = 0.0_f64;
        let mut nn_f2 = 0.0_f64;
        let mut f_comp = 0usize;
        let mut clean_uff_mags = Vec::new();
        let mut clean_nn_mags = Vec::new();
        let mut uff_e_diffs = Vec::with_capacity(ds.frames.len());
        let mut nn_e_diffs = Vec::with_capacity(ds.frames.len());
        let mut inter_e_se = 0.0_f64;
        let mut inter_e_raw_se = 0.0_f64;
        let mut inter_e_cnt = 0usize;

        let mut pmf_uff = Vec::new();
        let mut pmf_nn = Vec::new();
        let mut pmf_teacher = Vec::new();

        for fr in &ds.frames {
            let pos: Vec<DVec3> = fr.positions.iter().map(|&p| DVec3::from_array(p)).collect();
            let t0 = Instant::now();
            let delta = pot
                .evaluate(&pos, &elements, &part_ids)
                .map_err(|e| format!("evaluate: {e}"))?;
            total_eval_secs += t0.elapsed().as_secs_f64();
            total_atoms_eval += n;

            let pred_e = fr.uff_energy_ev + delta.total_energy_ev;
            uff_e_diffs.push((fr.uff_energy_ev - fr.teacher_energy_ev) / (n as f64));
            nn_e_diffs.push((pred_e - fr.teacher_energy_ev) / (n as f64));

            if let Some(true_inter_de) = fr.inter_delta_energy_ev {
                let err = delta.inter_energy_ev - true_inter_de;
                inter_e_se += err * err;
                inter_e_raw_se += true_inter_de * true_inter_de;
                inter_e_cnt += 1;
            }

            if fr.tag.starts_with("pmf_slip_") {
                pmf_uff.push(fr.uff_energy_ev);
                pmf_nn.push(pred_e);
                pmf_teacher.push(fr.teacher_energy_ev);
            }

            for i in 0..n {
                let ft = DVec3::from_array(fr.teacher_forces_ev_a[i]);
                let fu = DVec3::from_array(fr.uff_forces_ev_a[i]);
                let fn_tot = fu + delta.forces[i];
                let eu = (ft - fu).length();
                let en = (ft - fn_tot).length();
                uff_f2 += eu * eu;
                nn_f2 += en * en;
                f_comp += 3;
                if fu.length() <= 25.0 {
                    clean_uff_mags.push(eu * 1000.0);
                    clean_nn_mags.push(en * 1000.0);
                }
            }
        }

        clean_uff_mags.sort_by(f64::total_cmp);
        clean_nn_mags.sort_by(f64::total_cmp);
        let med_u = clean_uff_mags
            .get(clean_uff_mags.len() / 2)
            .copied()
            .unwrap_or(0.0);
        let med_n = clean_nn_mags
            .get(clean_nn_mags.len() / 2)
            .copied()
            .unwrap_or(0.0);

        let uff_f_rmse = (uff_f2 / (f_comp.max(1) as f64)).sqrt() * 1000.0;
        let nn_f_rmse = (nn_f2 / (f_comp.max(1) as f64)).sqrt() * 1000.0;
        let gain = uff_f_rmse / nn_f_rmse.max(1e-9);

        let mean_u = uff_e_diffs.iter().sum::<f64>() / (uff_e_diffs.len().max(1) as f64);
        let mean_n = nn_e_diffs.iter().sum::<f64>() / (nn_e_diffs.len().max(1) as f64);
        let uff_e_rmse = (uff_e_diffs
            .iter()
            .map(|v| (v - mean_u).powi(2))
            .sum::<f64>()
            / (uff_e_diffs.len().max(1) as f64))
            .sqrt()
            * 1000.0;
        let nn_e_rmse = (nn_e_diffs.iter().map(|v| (v - mean_n).powi(2)).sum::<f64>()
            / (nn_e_diffs.len().max(1) as f64))
            .sqrt()
            * 1000.0;

        println!(
            "{:<25} {:<5} {:>9.1} meV/Å {:>9.1} meV/Å {:>7.2}× {:>8.2} meV/at {:>8.2} meV/at | med|dF|: {:>5.0} -> {:>4.0}",
            ds.name, ds.split, uff_f_rmse, nn_f_rmse, gain, uff_e_rmse, nn_e_rmse, med_u, med_n
        );

        if inter_e_cnt > 0 {
            let inter_raw = (inter_e_raw_se / (inter_e_cnt as f64)).sqrt() * 1000.0;
            let inter_fit = (inter_e_se / (inter_e_cnt as f64)).sqrt() * 1000.0;
            println!(
                "  -> Isolated ΔE_int RMSE: {inter_raw:.1} -> {inter_fit:.2} meV total ({:.1}×)",
                inter_raw / inter_fit.max(1e-6)
            );
        }

        if !pmf_teacher.is_empty() {
            let barrier = |vals: &[f64]| -> f64 {
                let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (max_v - min_v) * 1000.0
            };
            let b_uff = barrier(&pmf_uff);
            let b_nn = barrier(&pmf_nn);
            let b_t = barrier(&pmf_teacher);
            let m_u = pmf_uff.iter().sum::<f64>() / (pmf_uff.len() as f64);
            let m_n = pmf_nn.iter().sum::<f64>() / (pmf_nn.len() as f64);
            let m_t = pmf_teacher.iter().sum::<f64>() / (pmf_teacher.len() as f64);
            let rmse_u = (pmf_uff
                .iter()
                .zip(&pmf_teacher)
                .map(|(u, t)| ((u - m_u) - (t - m_t)).powi(2))
                .sum::<f64>()
                / (pmf_teacher.len() as f64))
                .sqrt()
                * 1000.0;
            let rmse_n = (pmf_nn
                .iter()
                .zip(&pmf_teacher)
                .map(|(p, t)| ((p - m_n) - (t - m_t)).powi(2))
                .sum::<f64>()
                / (pmf_teacher.len() as f64))
                .sqrt()
                * 1000.0;
            println!(
                "  -> PMF barrier: UFF = {b_uff:.1} meV (curve RMSE {rmse_u:.2}) | UFF+2SΔ = {b_nn:.1} meV (curve RMSE {rmse_n:.2}) | Teacher = {b_t:.1} meV"
            );
        }
    }

    let us_per_atom = (total_eval_secs * 1e6) / (total_atoms_eval.max(1) as f64);
    println!();
    println!(
        "Pure-Rust Two-Scale CPU throughput (single-threaded f64): {:.2} µs/atom ({:.0} atoms/ms)",
        us_per_atom,
        1000.0 / us_per_atom.max(1e-9)
    );

    // Smoke-check on full heteroatomic-bearing elements.
    let vol = VolumeExpr::aabb(DVec3::splat(-2.5), DVec3::splat(2.5));
    let mut next_id = 1u32;
    let atoms = build_crystal_part(
        Motif::cubic_diamond(3.567),
        &vol,
        0,
        false,
        Passivant::Hydrogen,
        Some(Element::C),
        &mut next_id,
        &BuildBudget::default(),
    )?;
    let asm = assembly_from_single_part("smoke", atoms);
    let topo = ForceFieldTopology::from_assembly(&asm, &[]);
    let elems: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
    let pids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
    let combined =
        evaluate_forces_with_two_scale_delta(&topo, &asm.posed_positions(), &elems, &pids, &pot)
            .map_err(|e| format!("evaluate_forces_with_two_scale_delta: {e}"))?;
    println!(
        "Combined UFF+2SΔ smoke check ({} atoms): E_total = {:.3} eV, max |F| = {:.4} eV/Å",
        elems.len(),
        combined.energy.total_ev,
        combined.energy.max_force_ev_a
    );
    Ok(())
}

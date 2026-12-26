//! Dataset generator and closed-loop Rust evaluator for the `AIREBO − UFF` Δ-ACE-MLP solver.
//!
//! Usage:
//! - `cargo run --release -p eutactic-cad --example neural_delta_lab -- generate <out_dir>`
//! - `cargo run --release -p eutactic-cad --example neural_delta_lab -- eval <dataset_dir> <weights.json>`

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use eutactic_core::{
    Assembly, Atom, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, Element, Motif, PartMeta,
    Passivant, PassivationOptions, VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal,
    passivate_part,
};
use eutactic_phys::{
    DeltaAceMlpPotential, FireConfig, ForceFieldTopology, TwoScaleDeltaPotential, evaluate_forces,
    evaluate_forces_with_delta, evaluate_forces_with_two_scale_delta, relax_fire_cpu,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

const DEFAULT_AIREBO_POTENTIAL_PATH: &str = "/opt/homebrew/share/lammps/potentials/CH.airebo";
const DEFAULT_LAMMPS_BIN: &str = "lmp_serial";

fn airebo_potential_path() -> String {
    std::env::var("EUTACTIC_AIREBO_PATH")
        .unwrap_or_else(|_| DEFAULT_AIREBO_POTENTIAL_PATH.to_string())
}

fn lammps_bin() -> String {
    std::env::var("EUTACTIC_LAMMPS_BIN").unwrap_or_else(|_| {
        if Path::new("/opt/homebrew/bin/lmp_serial").exists() {
            "/opt/homebrew/bin/lmp_serial".to_string()
        } else {
            DEFAULT_LAMMPS_BIN.to_string()
        }
    })
}

/// Deterministic PRNG (xorshift64*) for reproducible dataset generation.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FrameRecord {
    tag: String,
    positions: Vec<[f64; 3]>,
    uff_energy_ev: f64,
    uff_forces_ev_a: Vec<[f64; 3]>,
    airebo_energy_ev: f64,
    airebo_forces_ev_a: Vec<[f64; 3]>,
    /// Exact isolated interaction residual `(E_int_AIREBO - E_int_UFF)` for 2-part frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_delta_energy_ev: Option<f64>,
    /// Exact isolated interaction force residual `(F_int_AIREBO - F_int_UFF)` for 2-part frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inter_delta_forces_ev_a: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TemplateDataset {
    name: String,
    split: String,
    elements: Vec<String>,
    #[serde(default)]
    part_ids: Vec<u16>,
    frames: Vec<FrameRecord>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("generate") => {
            let out_dir = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data"));
            match run_generate(&out_dir) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("generate failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("eval") => {
            let Some(data_dir) = args.get(1) else {
                eprintln!("Usage: neural_delta_lab eval <dataset_dir> <weights.json>");
                return ExitCode::from(2);
            };
            let Some(weights_path) = args.get(2) else {
                eprintln!("Usage: neural_delta_lab eval <dataset_dir> <weights.json>");
                return ExitCode::from(2);
            };
            match run_eval(Path::new(data_dir), Path::new(weights_path)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("eval failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("eval-two-scale") => {
            let Some(data_dir) = args.get(1) else {
                eprintln!("Usage: neural_delta_lab eval-two-scale <dataset_dir> <weights.json>");
                return ExitCode::from(2);
            };
            let Some(weights_path) = args.get(2) else {
                eprintln!("Usage: neural_delta_lab eval-two-scale <dataset_dir> <weights.json>");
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
            eprintln!("  neural_delta_lab generate <out_dir>");
            eprintln!("  neural_delta_lab eval <dataset_dir> <weights.json>");
            eprintln!("  neural_delta_lab eval-two-scale <dataset_dir> <weights.json>");
            ExitCode::from(2)
        }
    }
}

fn build_diamond_part(
    vol: &VolumeExpr,
    part_id: u16,
    reconstruct_dimers: bool,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, String> {
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut atoms = materialize_crystal(&frame, vol, part_id, *next_id, budget)
        .map_err(|e| format!("materialize_crystal: {e}"))?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    infer_part_bonds(&mut atoms, part_id);
    let opts = PassivationOptions {
        reconstruct_100_dimers: reconstruct_dimers,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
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

fn assembly_from_single_part(name: &str, atoms: Vec<Atom>) -> Assembly {
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: name.to_owned(),
        material_summary: "Hydrocarbon".to_owned(),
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
                    .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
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
        material_summary: "Hydrocarbon".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "part_b".to_owned(),
        material_summary: "Hydrocarbon".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.atoms = part_a;
    asm.atoms.extend(part_b);
    asm
}

fn apply_strain_and_rattle(
    base: &[DVec3],
    scale: DVec3,
    shear_xy: f64,
    shear_xz: f64,
    rattle_sigma: f64,
    rng: &mut Rng,
) -> Vec<DVec3> {
    let centroid = if base.is_empty() {
        DVec3::ZERO
    } else {
        base.iter().copied().sum::<DVec3>() / (base.len() as f64)
    };
    base.iter()
        .map(|&p| {
            let rel = p - centroid;
            let deformed = DVec3::new(
                rel.x * scale.x + shear_xy * rel.y + shear_xz * rel.z,
                rel.y * scale.y,
                rel.z * scale.z,
            );
            let jitter = DVec3::new(
                rng.next_normal() * rattle_sigma,
                rng.next_normal() * rattle_sigma,
                rng.next_normal() * rattle_sigma,
            );
            centroid + deformed + jitter
        })
        .collect()
}

fn apply_cnt_deform(
    base: &[DVec3],
    axial_scale: f64,
    radial_x: f64,
    radial_y: f64,
    twist_rad_per_a: f64,
    rattle_sigma: f64,
    rng: &mut Rng,
) -> Vec<DVec3> {
    let centroid = if base.is_empty() {
        DVec3::ZERO
    } else {
        base.iter().copied().sum::<DVec3>() / (base.len() as f64)
    };
    base.iter()
        .map(|&p| {
            let rel = p - centroid;
            let z = rel.z * axial_scale;
            let angle = twist_rad_per_a * z;
            let (s, c) = angle.sin_cos();
            let x0 = rel.x * radial_x;
            let y0 = rel.y * radial_y;
            let x = c * x0 - s * y0;
            let y = s * x0 + c * y0;
            let jitter = DVec3::new(
                rng.next_normal() * rattle_sigma,
                rng.next_normal() * rattle_sigma,
                rng.next_normal() * rattle_sigma,
            );
            centroid + DVec3::new(x, y, z) + jitter
        })
        .collect()
}

type AireboBatch = (Vec<f64>, Vec<Vec<[f64; 3]>>);

fn write_lammps_and_eval_airebo(
    work_dir: &Path,
    name: &str,
    elements: &[Element],
    frames: &[Vec<DVec3>],
) -> Result<AireboBatch, String> {
    let n = elements.len();
    let data_path = work_dir.join(format!("{name}.data"));
    let in_dump_path = work_dir.join(format!("{name}_in.lammpstrj"));
    let out_dump_path = work_dir.join(format!("{name}_airebo.lammpstrj"));
    let script_path = work_dir.join(format!("{name}.in.lmp"));
    let log_path = work_dir.join(format!("{name}.log"));

    // Bounding box with generous vacuum padding across all frames.
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for frame in frames {
        for &p in frame {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    let lo = bmin - DVec3::splat(20.0);
    let hi = bmax + DVec3::splat(20.0);

    // 1. Write atoms.data (type 1 = C, type 2 = H).
    let mut data_txt = String::with_capacity(n * 64 + 512);
    let _ = writeln!(data_txt, "# eutactic neural_delta_lab template: {name}");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "{n} atoms");
    let _ = writeln!(data_txt, "2 atom types");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "{:.6} {:.6} xlo xhi", lo.x, hi.x);
    let _ = writeln!(data_txt, "{:.6} {:.6} ylo yhi", lo.y, hi.y);
    let _ = writeln!(data_txt, "{:.6} {:.6} zlo zhi", lo.z, hi.z);
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "Masses");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "1 12.011");
    let _ = writeln!(data_txt, "2 1.008");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "Atoms # atomic");
    let _ = writeln!(data_txt);
    if let Some(first) = frames.first() {
        for (idx, (&p, &el)) in first.iter().zip(elements.iter()).enumerate() {
            let tid = if el == Element::C { 1 } else { 2 };
            let _ = writeln!(
                data_txt,
                "{} {} {:.8} {:.8} {:.8}",
                idx + 1,
                tid,
                p.x,
                p.y,
                p.z
            );
        }
    }
    fs::write(&data_path, data_txt).map_err(|e| format!("write data: {e}"))?;

    // 2. Write multi-frame input dump for LAMMPS `rerun`.
    let mut dump_txt = String::with_capacity(frames.len() * n * 48);
    for (step, frame) in frames.iter().enumerate() {
        let _ = writeln!(dump_txt, "ITEM: TIMESTEP");
        let _ = writeln!(dump_txt, "{step}");
        let _ = writeln!(dump_txt, "ITEM: NUMBER OF ATOMS");
        let _ = writeln!(dump_txt, "{n}");
        let _ = writeln!(dump_txt, "ITEM: BOX BOUNDS ff ff ff");
        let _ = writeln!(dump_txt, "{:.6} {:.6}", lo.x, hi.x);
        let _ = writeln!(dump_txt, "{:.6} {:.6}", lo.y, hi.y);
        let _ = writeln!(dump_txt, "{:.6} {:.6}", lo.z, hi.z);
        let _ = writeln!(dump_txt, "ITEM: ATOMS id type x y z");
        for (idx, (&p, &el)) in frame.iter().zip(elements.iter()).enumerate() {
            let tid = if el == Element::C { 1 } else { 2 };
            let _ = writeln!(
                dump_txt,
                "{} {} {:.8} {:.8} {:.8}",
                idx + 1,
                tid,
                p.x,
                p.y,
                p.z
            );
        }
    }
    fs::write(&in_dump_path, dump_txt).map_err(|e| format!("write in dump: {e}"))?;

    // 3. Write LAMMPS rerun input script.
    let script = format!(
        "units           metal\n\
         dimension       3\n\
         boundary        f f f\n\
         atom_style      atomic\n\
         read_data       {}\n\
         pair_style      airebo 3.0 1 1\n\
         pair_coeff      * * {} C H\n\
         neighbor        2.0 bin\n\
         neigh_modify    every 1 delay 0 check no\n\
         thermo          1\n\
         thermo_style    custom step pe\n\
         thermo_modify   format float %.10f\n\
         dump            fout all custom 1 {} id type x y z fx fy fz\n\
         dump_modify     fout sort id format float %.10f\n\
         rerun           {} dump x y z box no\n",
        data_path.display(),
        airebo_potential_path(),
        out_dump_path.display(),
        in_dump_path.display(),
    );
    fs::write(&script_path, script).map_err(|e| format!("write script: {e}"))?;

    // 4. Invoke lmp_serial.
    let output = Command::new(lammps_bin())
        .arg("-in")
        .arg(&script_path)
        .arg("-log")
        .arg(&log_path)
        .output()
        .map_err(|e| format!("spawn lmp_serial: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!("lmp_serial failed on {name}:\n{stdout}\n{stderr}"));
    }

    // 5. Parse potential energies from LAMMPS log.
    let log_txt = fs::read_to_string(&log_path).map_err(|e| format!("read log: {e}"))?;
    let mut pe_by_step: Vec<(usize, f64)> = Vec::with_capacity(frames.len());
    let mut in_table = false;
    for line in log_txt.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Step") && trimmed.contains("PotEng") {
            in_table = true;
            continue;
        }
        if in_table {
            if trimmed.starts_with("Loop time") || trimmed.is_empty() {
                in_table = false;
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(s_str), Some(pe_str)) = (parts.next(), parts.next())
                && let (Ok(step), Ok(pe)) = (s_str.parse::<usize>(), pe_str.parse::<f64>())
            {
                pe_by_step.push((step, pe));
            }
        }
    }
    if pe_by_step.len() != frames.len() {
        return Err(format!(
            "template {name}: parsed {} PE values from log, expected {}",
            pe_by_step.len(),
            frames.len()
        ));
    }
    let energies: Vec<f64> = pe_by_step.into_iter().map(|(_, pe)| pe).collect();

    // 6. Parse per-atom forces from out_dump_path.
    let out_txt = fs::read_to_string(&out_dump_path).map_err(|e| format!("read out dump: {e}"))?;
    let mut all_forces: Vec<Vec<[f64; 3]>> = Vec::with_capacity(frames.len());
    let mut lines = out_txt.lines();
    while let Some(line) = lines.next() {
        if line.trim() == "ITEM: ATOMS id type x y z fx fy fz" {
            let mut f_frame = vec![[0.0_f64; 3]; n];
            for _ in 0..n {
                let Some(row) = lines.next() else {
                    return Err(format!("truncated dump in {name}"));
                };
                let cols: Vec<&str> = row.split_whitespace().collect();
                if cols.len() < 8 {
                    return Err(format!("malformed force row in {name}: {row}"));
                }
                let id: usize = cols[0].parse().map_err(|e| format!("id parse: {e}"))?;
                let fx: f64 = cols[5].parse().map_err(|e| format!("fx parse: {e}"))?;
                let fy: f64 = cols[6].parse().map_err(|e| format!("fy parse: {e}"))?;
                let fz: f64 = cols[7].parse().map_err(|e| format!("fz parse: {e}"))?;
                if id >= 1 && id <= n {
                    f_frame[id - 1] = [fx, fy, fz];
                }
            }
            all_forces.push(f_frame);
        }
    }
    if all_forces.len() != frames.len() {
        return Err(format!(
            "template {name}: parsed {} force frames, expected {}",
            all_forces.len(),
            frames.len()
        ));
    }

    // Clean up bulky raw LAMMPS scratch files after parsing.
    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_file(&in_dump_path);
    let _ = fs::remove_file(&out_dump_path);
    let _ = fs::remove_file(&script_path);
    let _ = fs::remove_file(&log_path);

    Ok((energies, all_forces))
}

fn process_template(
    out_dir: &Path,
    name: &str,
    split: &str,
    asm: &Assembly,
    frames: Vec<(String, Vec<DVec3>)>,
) -> Result<usize, String> {
    let topo = ForceFieldTopology::from_assembly(asm, &[]);
    let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
    let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
    let pos_only: Vec<Vec<DVec3>> = frames.iter().map(|(_, p)| p.clone()).collect();

    let (airebo_e, airebo_f) = write_lammps_and_eval_airebo(out_dir, name, &elements, &pos_only)?;

    // For 2-part assemblies, also evaluate Part 0 and Part 1 in isolation so we extract
    // the exact intermolecular interaction residual `ΔE_int = (E_AB - E_A - E_B)_AIREBO - (E_AB - E_A - E_B)_UFF`.
    let has_two_parts = asm.parts.len() == 2;
    let isolated_inter: Option<AireboBatch> = if has_two_parts {
        let mut idx_a = Vec::new();
        let mut idx_b = Vec::new();
        for (i, &pid) in part_ids.iter().enumerate() {
            if pid == 0 {
                idx_a.push(i);
            } else {
                idx_b.push(i);
            }
        }
        let elems_a: Vec<Element> = idx_a.iter().map(|&i| elements[i]).collect();
        let elems_b: Vec<Element> = idx_b.iter().map(|&i| elements[i]).collect();
        let pos_a: Vec<Vec<DVec3>> = pos_only
            .iter()
            .map(|fr| idx_a.iter().map(|&i| fr[i]).collect())
            .collect();
        let pos_b: Vec<Vec<DVec3>> = pos_only
            .iter()
            .map(|fr| idx_b.iter().map(|&i| fr[i]).collect())
            .collect();

        let (ae_a, af_a) =
            write_lammps_and_eval_airebo(out_dir, &format!("{name}_isoA"), &elems_a, &pos_a)?;
        let (ae_b, af_b) =
            write_lammps_and_eval_airebo(out_dir, &format!("{name}_isoB"), &elems_b, &pos_b)?;

        // Build isolated UFF topologies by shifting Part 1 far away (+500 Å along Z) once per frame.
        let mut inter_de_all = Vec::with_capacity(frames.len());
        let mut inter_df_all = Vec::with_capacity(frames.len());
        let far_shift = DVec3::new(0.0, 0.0, 500.0);

        for (f_idx, pos) in pos_only.iter().enumerate() {
            let uff_ab = evaluate_forces(&topo, pos);
            let pos_sep: Vec<DVec3> = pos
                .iter()
                .enumerate()
                .map(|(i, &p)| if part_ids[i] == 1 { p + far_shift } else { p })
                .collect();
            let uff_sep = evaluate_forces(&topo, &pos_sep);

            let e_int_airebo = airebo_e[f_idx] - ae_a[f_idx] - ae_b[f_idx];
            let e_int_uff = uff_ab.energy.total_ev - uff_sep.energy.total_ev;
            inter_de_all.push(e_int_airebo - e_int_uff);

            let mut df_int = vec![[0.0_f64; 3]; elements.len()];
            for (local_i, &glob_i) in idx_a.iter().enumerate() {
                let fa_int = DVec3::from_array(airebo_f[f_idx][glob_i])
                    - DVec3::from_array(af_a[f_idx][local_i]);
                let fu_int = uff_ab.forces[glob_i] - uff_sep.forces[glob_i];
                let d = fa_int - fu_int;
                df_int[glob_i] = [d.x, d.y, d.z];
            }
            for (local_i, &glob_i) in idx_b.iter().enumerate() {
                let fa_int = DVec3::from_array(airebo_f[f_idx][glob_i])
                    - DVec3::from_array(af_b[f_idx][local_i]);
                let fu_int = uff_ab.forces[glob_i] - uff_sep.forces[glob_i];
                let d = fa_int - fu_int;
                df_int[glob_i] = [d.x, d.y, d.z];
            }
            inter_df_all.push(df_int);
        }
        Some((inter_de_all, inter_df_all))
    } else {
        None
    };

    let mut records = Vec::with_capacity(frames.len());
    let mut sum_f2_err = 0.0_f64;
    let mut count_f = 0usize;

    for (idx, (tag, pos)) in frames.into_iter().enumerate() {
        let uff = evaluate_forces(&topo, &pos);
        let ae = airebo_e[idx];
        let af = &airebo_f[idx];
        for (fu, fa) in uff.forces.iter().zip(af.iter()) {
            let dx = fa[0] - fu.x;
            let dy = fa[1] - fu.y;
            let dz = fa[2] - fu.z;
            sum_f2_err += dx * dx + dy * dy + dz * dz;
            count_f += 3;
        }
        let (inter_de, inter_df) = match &isolated_inter {
            Some((es, fs)) => (Some(es[idx]), Some(fs[idx].clone())),
            None => (None, None),
        };
        records.push(FrameRecord {
            tag,
            positions: pos.iter().map(|p| [p.x, p.y, p.z]).collect(),
            uff_energy_ev: uff.energy.total_ev,
            uff_forces_ev_a: uff.forces.iter().map(|f| [f.x, f.y, f.z]).collect(),
            airebo_energy_ev: ae,
            airebo_forces_ev_a: af.clone(),
            inter_delta_energy_ev: inter_de,
            inter_delta_forces_ev_a: inter_df,
        });
    }

    let uff_force_rmse_mev = (sum_f2_err / (count_f as f64)).sqrt() * 1000.0;
    println!(
        "  [{split:7}] {name:<22} {:>3} atoms × {:>3} frames  (raw UFF vs AIREBO force RMSE = {:>7.1} meV/Å)",
        elements.len(),
        records.len(),
        uff_force_rmse_mev
    );

    let ds = TemplateDataset {
        name: name.to_owned(),
        split: split.to_owned(),
        elements: elements.iter().map(|e| e.symbol().to_owned()).collect(),
        part_ids,
        frames: records,
    };
    let json_path = out_dir.join(format!("{name}.json"));
    let text = serde_json::to_string(&ds).map_err(|e| format!("serialize {name}: {e}"))?;
    fs::write(&json_path, text).map_err(|e| format!("write {}: {e}", json_path.display()))?;
    Ok(elements.len() * ds.frames.len())
}

struct NvtSampleConfig {
    temp_k: f64,
    n_frames: usize,
    stride_steps: usize,
    vel_seed: u32,
}

/// Samples physically realistic Boltzmann thermal frames via a brief LAMMPS AIREBO NVT trajectory.
fn sample_airebo_nvt_frames(
    work_dir: &Path,
    name: &str,
    elements: &[Element],
    start_pos: &[DVec3],
    cfg: NvtSampleConfig,
) -> Result<Vec<Vec<DVec3>>, String> {
    let NvtSampleConfig {
        temp_k,
        n_frames,
        stride_steps,
        vel_seed,
    } = cfg;
    let n = elements.len();
    let data_path = work_dir.join(format!("{name}_md.data"));
    let dump_path = work_dir.join(format!("{name}_md.lammpstrj"));
    let script_path = work_dir.join(format!("{name}_md.in.lmp"));
    let log_path = work_dir.join(format!("{name}_md.log"));

    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for &p in start_pos {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let lo = bmin - DVec3::splat(20.0);
    let hi = bmax + DVec3::splat(20.0);

    let mut data_txt = String::with_capacity(n * 64 + 512);
    let _ = writeln!(data_txt, "# eutactic MD thermal sampler: {name}");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "{n} atoms");
    let _ = writeln!(data_txt, "2 atom types");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "{:.6} {:.6} xlo xhi", lo.x, hi.x);
    let _ = writeln!(data_txt, "{:.6} {:.6} ylo yhi", lo.y, hi.y);
    let _ = writeln!(data_txt, "{:.6} {:.6} zlo zhi", lo.z, hi.z);
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "Masses");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "1 12.011");
    let _ = writeln!(data_txt, "2 1.008");
    let _ = writeln!(data_txt);
    let _ = writeln!(data_txt, "Atoms # atomic");
    let _ = writeln!(data_txt);
    for (idx, (&p, &el)) in start_pos.iter().zip(elements.iter()).enumerate() {
        let tid = if el == Element::C { 1 } else { 2 };
        let _ = writeln!(
            data_txt,
            "{} {} {:.8} {:.8} {:.8}",
            idx + 1,
            tid,
            p.x,
            p.y,
            p.z
        );
    }
    fs::write(&data_path, data_txt).map_err(|e| format!("write md data: {e}"))?;

    let eq_steps = 200usize;
    let prod_steps = n_frames.saturating_mul(stride_steps);
    let script = format!(
        "units           metal\n\
         dimension       3\n\
         boundary        f f f\n\
         atom_style      atomic\n\
         read_data       {}\n\
         pair_style      airebo 3.0 1 1\n\
         pair_coeff      * * {} C H\n\
         neighbor        2.0 bin\n\
         neigh_modify    every 1 delay 0 check yes\n\
         minimize        1.0e-5 1.0e-6 120 400\n\
         reset_timestep  0\n\
         timestep        0.00025\n\
         velocity        all create {:.1} {} mom yes rot yes dist gaussian\n\
         fix             nvt all nvt temp {:.1} {:.1} 0.025\n\
         run             {}\n\
         dump            mdout all custom {} {} id x y z\n\
         dump_modify     mdout sort id format float %.8f\n\
         run             {}\n",
        data_path.display(),
        airebo_potential_path(),
        temp_k,
        vel_seed,
        temp_k,
        temp_k,
        eq_steps,
        stride_steps,
        dump_path.display(),
        prod_steps,
    );
    fs::write(&script_path, script).map_err(|e| format!("write md script: {e}"))?;

    let output = Command::new(lammps_bin())
        .arg("-in")
        .arg(&script_path)
        .arg("-log")
        .arg(&log_path)
        .output()
        .map_err(|e| format!("spawn lmp_serial md: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "lmp_serial MD failed on {name}:\n{stdout}\n{stderr}"
        ));
    }

    let dump_txt = fs::read_to_string(&dump_path).map_err(|e| format!("read md dump: {e}"))?;
    let mut frames = Vec::with_capacity(n_frames + 1);
    let mut lines = dump_txt.lines();
    while let Some(line) = lines.next() {
        if line.trim() == "ITEM: ATOMS id x y z" {
            let mut pos = vec![DVec3::ZERO; n];
            for _ in 0..n {
                let Some(row) = lines.next() else {
                    return Err(format!("truncated md dump in {name}"));
                };
                let cols: Vec<&str> = row.split_whitespace().collect();
                if cols.len() < 4 {
                    return Err(format!("malformed md row in {name}: {row}"));
                }
                let id: usize = cols[0].parse().map_err(|e| format!("md id: {e}"))?;
                let x: f64 = cols[1].parse().map_err(|e| format!("md x: {e}"))?;
                let y: f64 = cols[2].parse().map_err(|e| format!("md y: {e}"))?;
                let z: f64 = cols[3].parse().map_err(|e| format!("md z: {e}"))?;
                if id >= 1 && id <= n {
                    pos[id - 1] = DVec3::new(x, y, z);
                }
            }
            frames.push(pos);
        }
    }

    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_file(&dump_path);
    let _ = fs::remove_file(&script_path);
    let _ = fs::remove_file(&log_path);

    if frames.len() > n_frames {
        frames.truncate(n_frames);
    }
    Ok(frames)
}

fn run_generate(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let budget = BuildBudget::default();
    let mut rng = Rng(0x2026_1225_E07A_C722);
    let mut next_id = 1u32;
    let t0 = Instant::now();
    let mut total_atom_frames = 0usize;

    println!(
        "Generating physically thermalized (300–600 K AIREBO MD + elastic strain + slip) dataset into {} ...",
        out_dir.display()
    );

    // 1. Diamond cube (bulk sp3 + (100) H-passivated faces): 300 K + 600 K MD + clean elastic strains.
    {
        let vol = VolumeExpr::aabb(DVec3::splat(-3.6), DVec3::splat(3.6));
        let atoms = build_diamond_part(&vol, 0, false, &mut next_id, &budget)?;
        let asm = assembly_from_single_part("diamond_cube", atoms);
        let elems: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let base = relax_fire_cpu(&topo, &asm.posed_positions(), &FireConfig::default()).positions;

        let md300 = sample_airebo_nvt_frames(
            out_dir,
            "dc_300",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 24,
                stride_steps: 40,
                vel_seed: 101,
            },
        )?;
        let md600 = sample_airebo_nvt_frames(
            out_dir,
            "dc_600",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 600.0,
                n_frames: 24,
                stride_steps: 40,
                vel_seed: 202,
            },
        )?;

        let mut frames = Vec::with_capacity(76);
        frames.push(("eq_uff".to_owned(), base.clone()));
        for (k, p) in md300.into_iter().enumerate() {
            frames.push((format!("md300_{k:02}"), p));
        }
        for (k, p) in md600.into_iter().enumerate() {
            frames.push((format!("md600_{k:02}"), p));
        }
        // Clean elastic strain states applied on top of AIREBO-relaxed frame (mild 0.012 Å jitter).
        let eq_ref = frames[1].1.clone();
        for k in 0..27 {
            let scale = if k < 10 {
                DVec3::splat(rng.uniform(0.955, 1.045))
            } else {
                DVec3::new(
                    rng.uniform(0.96, 1.04),
                    rng.uniform(0.96, 1.04),
                    rng.uniform(0.96, 1.04),
                )
            };
            let sxy = if k >= 10 {
                rng.uniform(-0.04, 0.04)
            } else {
                0.0
            };
            let sxz = if k >= 10 {
                rng.uniform(-0.04, 0.04)
            } else {
                0.0
            };
            let sig = if k < 8 { 0.0 } else { 0.012 };
            frames.push((
                format!("strain_{k:02}"),
                apply_strain_and_rattle(&eq_ref, scale, sxy, sxz, sig, &mut rng),
            ));
        }
        total_atom_frames += process_template(out_dir, "diamond_cube", "train", &asm, frames)?;
    }

    // 2. Diamond (100) 2x1 dimer-reconstructed slab: align UFF covalent bond topology to AIREBO-relaxed geometry.
    {
        let vol = VolumeExpr::aabb(DVec3::new(-5.4, -3.6, -2.7), DVec3::new(5.4, 3.6, 2.7));
        let mut atoms = build_diamond_part(&vol, 0, true, &mut next_id, &budget)?;
        let asm0 = assembly_from_single_part("diamond_dimer_slab", atoms.clone());
        let elems: Vec<Element> = asm0.atoms.iter().map(|a| a.element).collect();
        let topo0 = ForceFieldTopology::from_assembly(&asm0, &[]);
        let base_uff =
            relax_fire_cpu(&topo0, &asm0.posed_positions(), &FireConfig::default()).positions;

        // Relax under AIREBO (10 K) and re-infer covalent bond topology so UFF matches AIREBO's bonding.
        let eq_airebo = sample_airebo_nvt_frames(
            out_dir,
            "dd_10",
            &elems,
            &base_uff,
            NvtSampleConfig {
                temp_k: 10.0,
                n_frames: 2,
                stride_steps: 10,
                vel_seed: 301,
            },
        )?;
        for (a, &p) in atoms.iter_mut().zip(&eq_airebo[0]) {
            a.pos = [p.x, p.y, p.z];
            a.bonds.clear();
        }
        infer_part_bonds(&mut atoms, 0);
        let asm = assembly_from_single_part("diamond_dimer_slab", atoms);
        let base = eq_airebo[0].clone();

        let md300 = sample_airebo_nvt_frames(
            out_dir,
            "dd_300",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 24,
                stride_steps: 40,
                vel_seed: 303,
            },
        )?;
        let md600 = sample_airebo_nvt_frames(
            out_dir,
            "dd_600",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 600.0,
                n_frames: 24,
                stride_steps: 40,
                vel_seed: 404,
            },
        )?;

        let mut frames = Vec::with_capacity(72);
        frames.push(("eq_airebo".to_owned(), base.clone()));
        for (k, p) in md300.into_iter().enumerate() {
            frames.push((format!("md300_{k:02}"), p));
        }
        for (k, p) in md600.into_iter().enumerate() {
            frames.push((format!("md600_{k:02}"), p));
        }
        for k in 0..23 {
            let scale = DVec3::new(
                rng.uniform(0.96, 1.04),
                rng.uniform(0.96, 1.04),
                rng.uniform(0.96, 1.04),
            );
            let sxy = rng.uniform(-0.035, 0.035);
            let sxz = rng.uniform(-0.035, 0.035);
            let sig = if k < 6 { 0.0 } else { 0.012 };
            frames.push((
                format!("slab_{k:02}"),
                apply_strain_and_rattle(&base, scale, sxy, sxz, sig, &mut rng),
            ));
        }
        total_atom_frames +=
            process_template(out_dir, "diamond_dimer_slab", "train", &asm, frames)?;
    }

    // 3. Armchair (6,6) CNT: 300 K + 600 K MD + axial/radial/torsion strains.
    {
        let atoms = build_cnt_part(6, 6, 11.5, 0, &mut next_id, &budget)?;
        let asm = assembly_from_single_part("cnt_6_6", atoms);
        let elems: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let base = relax_fire_cpu(&topo, &asm.posed_positions(), &FireConfig::default()).positions;

        let md300 = sample_airebo_nvt_frames(
            out_dir,
            "c66_300",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 22,
                stride_steps: 40,
                vel_seed: 505,
            },
        )?;
        let md600 = sample_airebo_nvt_frames(
            out_dir,
            "c66_600",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 600.0,
                n_frames: 22,
                stride_steps: 40,
                vel_seed: 606,
            },
        )?;

        let mut frames = Vec::with_capacity(68);
        frames.push(("eq_uff".to_owned(), base));
        for (k, p) in md300.into_iter().enumerate() {
            frames.push((format!("md300_{k:02}"), p));
        }
        for (k, p) in md600.into_iter().enumerate() {
            frames.push((format!("md600_{k:02}"), p));
        }
        let eq_ref = frames[1].1.clone();
        for k in 0..23 {
            let ax = rng.uniform(0.955, 1.045);
            let rx = rng.uniform(0.96, 1.04);
            let ry = rng.uniform(0.96, 1.04);
            let twist = rng.uniform(-0.02, 0.02);
            let sig = if k < 6 { 0.0 } else { 0.01 };
            frames.push((
                format!("cnt_{k:02}"),
                apply_cnt_deform(&eq_ref, ax, rx, ry, twist, sig, &mut rng),
            ));
        }
        total_atom_frames += process_template(out_dir, "cnt_6_6", "train", &asm, frames)?;
    }

    // 4. Zigzag (8,0) CNT: 300 K + 600 K MD + axial/radial/torsion strains.
    {
        let atoms = build_cnt_part(8, 0, 10.0, 0, &mut next_id, &budget)?;
        let asm = assembly_from_single_part("cnt_8_0", atoms);
        let elems: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let base = relax_fire_cpu(&topo, &asm.posed_positions(), &FireConfig::default()).positions;

        let md300 = sample_airebo_nvt_frames(
            out_dir,
            "c80_300",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 18,
                stride_steps: 40,
                vel_seed: 707,
            },
        )?;
        let md600 = sample_airebo_nvt_frames(
            out_dir,
            "c80_600",
            &elems,
            &base,
            NvtSampleConfig {
                temp_k: 600.0,
                n_frames: 18,
                stride_steps: 40,
                vel_seed: 808,
            },
        )?;

        let mut frames = Vec::with_capacity(56);
        frames.push(("eq_uff".to_owned(), base));
        for (k, p) in md300.into_iter().enumerate() {
            frames.push((format!("md300_{k:02}"), p));
        }
        for (k, p) in md600.into_iter().enumerate() {
            frames.push((format!("md600_{k:02}"), p));
        }
        let eq_ref = frames[1].1.clone();
        for k in 0..19 {
            let ax = rng.uniform(0.96, 1.04);
            let rx = rng.uniform(0.96, 1.04);
            let ry = rng.uniform(0.96, 1.04);
            let twist = rng.uniform(-0.018, 0.018);
            let sig = if k < 5 { 0.0 } else { 0.01 };
            frames.push((
                format!("cnt80_{k:02}"),
                apply_cnt_deform(&eq_ref, ax, rx, ry, twist, sig, &mut rng),
            ));
        }
        total_atom_frames += process_template(out_dir, "cnt_8_0", "train", &asm, frames)?;
    }

    // 5. Sliding passivated diamond slabs (bearing corrugation & steric contact).
    {
        let vol = VolumeExpr::aabb(DVec3::new(-3.6, -3.6, -1.8), DVec3::new(3.6, 3.6, 1.8));
        let slab_a = build_diamond_part(&vol, 0, false, &mut next_id, &budget)?;
        let slab_b = build_diamond_part(&vol, 1, false, &mut next_id, &budget)?;
        let asm_single = assembly_from_single_part("slab_ref", slab_a.clone());
        let elems_s: Vec<Element> = asm_single.atoms.iter().map(|a| a.element).collect();
        let topo_s = ForceFieldTopology::from_assembly(&asm_single, &[]);
        let rel_uff = relax_fire_cpu(
            &topo_s,
            &asm_single.posed_positions(),
            &FireConfig::default(),
        )
        .positions;
        // Relax single slab under AIREBO + get realistic 300 K thermal snapshots for each slab.
        let slab_md = sample_airebo_nvt_frames(
            out_dir,
            "sl_300",
            &elems_s,
            &rel_uff,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 32,
                stride_steps: 35,
                vel_seed: 909,
            },
        )?;
        let slab_eq = sample_airebo_nvt_frames(
            out_dir,
            "sl_10",
            &elems_s,
            &rel_uff,
            NvtSampleConfig {
                temp_k: 10.0,
                n_frames: 2,
                stride_steps: 10,
                vel_seed: 910,
            },
        )?;
        let rel_a = slab_eq[0].clone();
        let z_max_a = rel_a.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max);
        let z_min_a = rel_a.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let thickness = z_max_a - z_min_a;

        let asm = assembly_from_two_parts(
            "sliding_slabs",
            slab_a,
            slab_b,
            DVec3::new(0.0, 0.0, thickness + 3.0),
        );

        let mut frames = Vec::with_capacity(96);
        // Clean lateral slip PMF curve at 2.65 Å clearance (20 frames).
        for step in 0..20 {
            let sx = (step as f64) / 20.0 * 3.567;
            let shift = DVec3::new(sx, 0.0, thickness + 2.65);
            let mut pos = rel_a.clone();
            pos.extend(rel_a.iter().map(|&p| p + shift));
            frames.push((format!("pmf_slip_{step:02}"), pos));
        }
        // Clean clearance + 2D slip grid (28 frames) + 300 K thermalized sliding slabs (48 frames).
        for k in 0..28 {
            let gap = rng.uniform(2.35, 4.2);
            let sx = rng.uniform(0.0, 3.567);
            let sy = rng.uniform(0.0, 3.567);
            let shift = DVec3::new(sx, sy, thickness + gap);
            let mut pos = rel_a.clone();
            pos.extend(rel_a.iter().map(|&p| p + shift));
            frames.push((format!("clean_slide_{k:02}"), pos));
        }
        for k in 0..48 {
            let gap = rng.uniform(2.4, 4.2);
            let sx = rng.uniform(0.0, 3.567);
            let sy = rng.uniform(0.0, 3.567);
            let shift = DVec3::new(sx, sy, thickness + gap);
            let pa = &slab_md[k % slab_md.len()];
            let pb = &slab_md[(k * 7 + 3) % slab_md.len()];
            let mut pos = pa.clone();
            pos.extend(pb.iter().map(|&p| p + shift));
            frames.push((format!("md_slide_{k:02}"), pos));
        }
        total_atom_frames += process_template(out_dir, "sliding_slabs", "train", &asm, frames)?;
    }

    // 6. STRICTLY HELD-OUT unseen geometry: diamond cylinder + (5,5) CNT contact pair (300 K MD + slip + strain).
    {
        let cyl = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, 4.0, 2.7);
        let diam = build_diamond_part(&cyl, 0, false, &mut next_id, &budget)?;
        let cnt = build_cnt_part(5, 5, 7.5, 1, &mut next_id, &budget)?;
        let asm_d = assembly_from_single_part("d_ref", diam.clone());
        let elems_d: Vec<Element> = asm_d.atoms.iter().map(|a| a.element).collect();
        let rel_d_uff = relax_fire_cpu(
            &ForceFieldTopology::from_assembly(&asm_d, &[]),
            &asm_d.posed_positions(),
            &FireConfig::default(),
        )
        .positions;
        let asm_c = assembly_from_single_part("c_ref", cnt.clone());
        let elems_c: Vec<Element> = asm_c.atoms.iter().map(|a| a.element).collect();
        let rel_c_uff = relax_fire_cpu(
            &ForceFieldTopology::from_assembly(&asm_c, &[]),
            &asm_c.posed_positions(),
            &FireConfig::default(),
        )
        .positions;

        let d_md = sample_airebo_nvt_frames(
            out_dir,
            "hd_300",
            &elems_d,
            &rel_d_uff,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 24,
                stride_steps: 35,
                vel_seed: 1111,
            },
        )?;
        let c_md = sample_airebo_nvt_frames(
            out_dir,
            "hc_300",
            &elems_c,
            &rel_c_uff,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 24,
                stride_steps: 35,
                vel_seed: 1212,
            },
        )?;
        let d_eq = sample_airebo_nvt_frames(
            out_dir,
            "hd_10",
            &elems_d,
            &rel_d_uff,
            NvtSampleConfig {
                temp_k: 10.0,
                n_frames: 2,
                stride_steps: 10,
                vel_seed: 1113,
            },
        )?;
        let c_eq = sample_airebo_nvt_frames(
            out_dir,
            "hc_10",
            &elems_c,
            &rel_c_uff,
            NvtSampleConfig {
                temp_k: 10.0,
                n_frames: 2,
                stride_steps: 10,
                vel_seed: 1214,
            },
        )?;

        let x_max_d = d_eq[0]
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min_c = c_eq[0].iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let base_dx = x_max_d - x_min_c;

        let asm = assembly_from_two_parts(
            "heldout_cyl_cnt",
            diam,
            cnt,
            DVec3::new(base_dx + 2.8, 0.0, 0.0),
        );
        let mut frames = Vec::with_capacity(48);
        // 16 clean unseen axial-slip PMF frames at 2.65 Å clearance!
        for step in 0..16 {
            let dz = -1.8 + (step as f64) / 15.0 * 3.6;
            let shift = DVec3::new(base_dx + 2.65, 0.0, dz);
            let mut pos = d_eq[0].clone();
            pos.extend(c_eq[0].iter().map(|&p| p + shift));
            frames.push((format!("pmf_slip_{step:02}"), pos));
        }
        // 32 300 K thermalized + mildly strained contact frames.
        for k in 0..32 {
            let gap = rng.uniform(2.45, 4.0);
            let dz = rng.uniform(-1.8, 1.8);
            let scale_d = rng.uniform(0.975, 1.025);
            let shift = DVec3::new(base_dx + gap, 0.0, dz);
            let mut pos: Vec<DVec3> = d_md[k % d_md.len()].iter().map(|&p| p * scale_d).collect();
            pos.extend(c_md[(k * 5 + 1) % c_md.len()].iter().map(|&p| p + shift));
            frames.push((format!("heldout_{k:02}"), pos));
        }
        total_atom_frames += process_template(out_dir, "heldout_cyl_cnt", "test", &asm, frames)?;
    }

    // 7. Parallel sliding (6,6) CNTs (train): teaches C-C non-bonded dispersion/sterics across parts.
    {
        let cnt_a = build_cnt_part(6, 6, 8.5, 0, &mut next_id, &budget)?;
        let cnt_b = build_cnt_part(6, 6, 8.5, 1, &mut next_id, &budget)?;
        let asm_s = assembly_from_single_part("cnt_s", cnt_a.clone());
        let elems_s: Vec<Element> = asm_s.atoms.iter().map(|a| a.element).collect();
        let rel_uff = relax_fire_cpu(
            &ForceFieldTopology::from_assembly(&asm_s, &[]),
            &asm_s.posed_positions(),
            &FireConfig::default(),
        )
        .positions;
        let cnt_eq = sample_airebo_nvt_frames(
            out_dir,
            "sc_10",
            &elems_s,
            &rel_uff,
            NvtSampleConfig {
                temp_k: 10.0,
                n_frames: 2,
                stride_steps: 10,
                vel_seed: 1313,
            },
        )?;
        let cnt_md = sample_airebo_nvt_frames(
            out_dir,
            "sc_300",
            &elems_s,
            &rel_uff,
            NvtSampleConfig {
                temp_k: 300.0,
                n_frames: 20,
                stride_steps: 35,
                vel_seed: 1414,
            },
        )?;
        let x_max = cnt_eq[0]
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let x_min = cnt_eq[0].iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let diam_x = x_max - x_min;

        let asm = assembly_from_two_parts(
            "sliding_cnts",
            cnt_a,
            cnt_b,
            DVec3::new(diam_x + 3.2, 0.0, 0.0),
        );
        let mut frames = Vec::with_capacity(60);
        for k in 0..30 {
            let gap = rng.uniform(2.55, 5.2);
            let dz = rng.uniform(-2.0, 2.0);
            let shift = DVec3::new(diam_x + gap, 0.0, dz);
            let mut pos = cnt_eq[0].clone();
            pos.extend(cnt_eq[0].iter().map(|&p| p + shift));
            frames.push((format!("clean_cnt_slide_{k:02}"), pos));
        }
        for k in 0..30 {
            let gap = rng.uniform(2.65, 5.0);
            let dz = rng.uniform(-2.0, 2.0);
            let shift = DVec3::new(diam_x + gap, 0.0, dz);
            let mut pos = cnt_md[k % cnt_md.len()].clone();
            pos.extend(
                cnt_md[(k * 3 + 5) % cnt_md.len()]
                    .iter()
                    .map(|&p| p + shift),
            );
            frames.push((format!("md_cnt_slide_{k:02}"), pos));
        }
        total_atom_frames += process_template(out_dir, "sliding_cnts", "train", &asm, frames)?;
    }

    println!(
        "Done: {total_atom_frames} atomic force environments generated in {:.2} s.",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parse_element(sym: &str) -> Result<Element, String> {
    match sym {
        "C" => Ok(Element::C),
        "H" => Ok(Element::H),
        other => Err(format!("unexpected element symbol: {other}")),
    }
}

fn run_eval(data_dir: &Path, weights_path: &Path) -> Result<(), String> {
    let pot = DeltaAceMlpPotential::from_json_file(weights_path)
        .map_err(|e| format!("load weights: {e}"))?;
    let param_count = pot.parameter_count();
    let f32_kb = (param_count * 4) as f64 / 1024.0;
    println!(
        "Loaded {} ({param_count} params, {:.1} KB in f32, r_cut = {:.2} Å, D = {}, H = {})",
        pot.metadata.name,
        f32_kb,
        pot.r_cut,
        pot.descriptor_dim(),
        pot.hidden_dim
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
        "{:<22} {:<6} {:>12} {:>12} {:>10} {:>12} {:>12}",
        "Template", "Split", "UFF F-RMSE", "Δ-NN F-RMSE", "Gain", "UFF ΔE-RMSE", "Δ-NN ΔE-RMSE"
    );
    println!("{}", "-".repeat(94));

    let mut total_atoms_eval = 0usize;
    let mut total_eval_secs = 0.0_f64;

    for file in files {
        let text =
            fs::read_to_string(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
        let ds: TemplateDataset =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", file.display()))?;
        let elements: Vec<Element> = ds
            .elements
            .iter()
            .map(|s| parse_element(s))
            .collect::<Result<_, _>>()?;
        let n = elements.len();

        let mut uff_f2 = 0.0_f64;
        let mut nn_f2 = 0.0_f64;
        let mut f_comp = 0usize;

        let mut uff_e_diffs = Vec::with_capacity(ds.frames.len());
        let mut nn_e_diffs = Vec::with_capacity(ds.frames.len());

        // Track clean PMF slip curve if present.
        let mut pmf_uff = Vec::new();
        let mut pmf_nn = Vec::new();
        let mut pmf_airebo = Vec::new();

        for fr in &ds.frames {
            let pos: Vec<DVec3> = fr.positions.iter().map(|&p| DVec3::from_array(p)).collect();
            let t0 = Instant::now();
            let delta = pot
                .evaluate(&pos, &elements)
                .map_err(|e| format!("evaluate: {e}"))?;
            total_eval_secs += t0.elapsed().as_secs_f64();
            total_atoms_eval += n;

            let pred_e = fr.uff_energy_ev + delta.total_energy_ev;
            uff_e_diffs.push((fr.uff_energy_ev - fr.airebo_energy_ev) / (n as f64));
            nn_e_diffs.push((pred_e - fr.airebo_energy_ev) / (n as f64));

            if fr.tag.starts_with("pmf_slip_") {
                pmf_uff.push(fr.uff_energy_ev);
                pmf_nn.push(pred_e);
                pmf_airebo.push(fr.airebo_energy_ev);
            }

            for i in 0..n {
                let fa = DVec3::from_array(fr.airebo_forces_ev_a[i]);
                let fu = DVec3::from_array(fr.uff_forces_ev_a[i]);
                let fn_tot = fu + delta.forces[i];
                uff_f2 += (fa - fu).length_squared();
                nn_f2 += (fa - fn_tot).length_squared();
                f_comp += 3;
            }
        }

        let uff_f_rmse = (uff_f2 / (f_comp as f64)).sqrt() * 1000.0;
        let nn_f_rmse = (nn_f2 / (f_comp as f64)).sqrt() * 1000.0;
        let gain = uff_f_rmse / nn_f_rmse.max(1e-9);

        // Relative energy RMSE (subtract template mean offset to measure relative energetics).
        let mean_u = uff_e_diffs.iter().sum::<f64>() / (uff_e_diffs.len() as f64);
        let mean_n = nn_e_diffs.iter().sum::<f64>() / (nn_e_diffs.len() as f64);
        let uff_e_rmse = (uff_e_diffs
            .iter()
            .map(|v| (v - mean_u).powi(2))
            .sum::<f64>()
            / (uff_e_diffs.len() as f64))
            .sqrt()
            * 1000.0;
        let nn_e_rmse = (nn_e_diffs.iter().map(|v| (v - mean_n).powi(2)).sum::<f64>()
            / (nn_e_diffs.len() as f64))
            .sqrt()
            * 1000.0;

        println!(
            "{:<22} {:<6} {:>9.1} meV/Å {:>9.1} meV/Å {:>9.2}× {:>8.2} meV/at {:>8.2} meV/at",
            ds.name, ds.split, uff_f_rmse, nn_f_rmse, gain, uff_e_rmse, nn_e_rmse
        );

        if !pmf_airebo.is_empty() {
            let barrier = |vals: &[f64]| -> f64 {
                let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (max_v - min_v) * 1000.0
            };
            println!(
                "  -> Sliding-slab lateral PMF barrier (2.65 Å gap): UFF = {:.1} meV | UFF+ΔNN = {:.1} meV | AIREBO = {:.1} meV",
                barrier(&pmf_uff),
                barrier(&pmf_nn),
                barrier(&pmf_airebo)
            );
        }
    }

    let us_per_atom = (total_eval_secs * 1e6) / (total_atoms_eval as f64);
    println!();
    println!(
        "Pure-Rust CPU evaluator throughput (single-threaded f64): {:.2} µs/atom ({:.0} atoms/ms)",
        us_per_atom,
        1000.0 / us_per_atom
    );

    // Quick smoke check of evaluate_forces_with_delta integration helper.
    let vol = VolumeExpr::aabb(DVec3::splat(-2.5), DVec3::splat(2.5));
    let mut next_id = 1u32;
    let atoms = build_diamond_part(&vol, 0, false, &mut next_id, &BuildBudget::default())?;
    let asm = assembly_from_single_part("smoke", atoms);
    let topo = ForceFieldTopology::from_assembly(&asm, &[]);
    let elems: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
    let combined = evaluate_forces_with_delta(&topo, &asm.posed_positions(), &elems, &pot)
        .map_err(|e| format!("evaluate_forces_with_delta: {e}"))?;
    println!(
        "Combined UFF+ΔNN smoke check ({} atoms): E_total = {:.3} eV, max |F| = {:.4} eV/Å",
        elems.len(),
        combined.energy.total_ev,
        combined.energy.max_force_ev_a
    );

    Ok(())
}

fn run_eval_two_scale(data_dir: &Path, weights_path: &Path) -> Result<(), String> {
    let pot = TwoScaleDeltaPotential::from_json_file(weights_path)
        .map_err(|e| format!("load two-scale weights: {e}"))?;
    let total_params = pot.parameter_count();
    let intra_params = pot.intra.parameter_count();
    let inter_pair_params = pot.inter_pair.parameter_count();
    let inter_mb_params = pot
        .inter_manybody
        .as_ref()
        .map_or(0, DeltaAceMlpPotential::parameter_count);
    println!(
        "Loaded {} ({total_params} params = {:.1} KB f32 | intra={} r_cut={:.2} Å, inter_pair={} r_cut={:.2} Å, inter_mb={})",
        pot.metadata.name,
        (total_params * 4) as f64 / 1024.0,
        intra_params,
        pot.intra.r_cut,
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
        "{:<22} {:<6} {:>12} {:>12} {:>10} {:>12} {:>12}",
        "Template", "Split", "UFF F-RMSE", "2S-Δ F-RMSE", "Gain", "UFF ΔE-RMSE", "2S-Δ ΔE-RMSE"
    );
    println!("{}", "-".repeat(94));

    let mut total_atoms_eval = 0usize;
    let mut total_eval_secs = 0.0_f64;

    for file in files {
        let text =
            fs::read_to_string(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
        let ds: TemplateDataset =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", file.display()))?;
        let elements: Vec<Element> = ds
            .elements
            .iter()
            .map(|s| parse_element(s))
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

        let mut uff_e_diffs = Vec::with_capacity(ds.frames.len());
        let mut nn_e_diffs = Vec::with_capacity(ds.frames.len());

        let mut inter_e_se = 0.0_f64;
        let mut inter_e_cnt = 0usize;

        let mut pmf_uff = Vec::new();
        let mut pmf_nn = Vec::new();
        let mut pmf_airebo = Vec::new();

        for fr in &ds.frames {
            let pos: Vec<DVec3> = fr.positions.iter().map(|&p| DVec3::from_array(p)).collect();
            let t0 = Instant::now();
            let delta = pot
                .evaluate(&pos, &elements, &part_ids)
                .map_err(|e| format!("evaluate: {e}"))?;
            total_eval_secs += t0.elapsed().as_secs_f64();
            total_atoms_eval += n;

            let pred_e = fr.uff_energy_ev + delta.total_energy_ev;
            uff_e_diffs.push((fr.uff_energy_ev - fr.airebo_energy_ev) / (n as f64));
            nn_e_diffs.push((pred_e - fr.airebo_energy_ev) / (n as f64));

            if let Some(true_inter_de) = fr.inter_delta_energy_ev {
                let err = delta.inter_energy_ev - true_inter_de;
                inter_e_se += err * err;
                inter_e_cnt += 1;
            }

            if fr.tag.starts_with("pmf_slip_") {
                pmf_uff.push(fr.uff_energy_ev);
                pmf_nn.push(pred_e);
                pmf_airebo.push(fr.airebo_energy_ev);
            }

            for i in 0..n {
                let fa = DVec3::from_array(fr.airebo_forces_ev_a[i]);
                let fu = DVec3::from_array(fr.uff_forces_ev_a[i]);
                let fn_tot = fu + delta.forces[i];
                uff_f2 += (fa - fu).length_squared();
                nn_f2 += (fa - fn_tot).length_squared();
                f_comp += 3;
            }
        }

        let uff_f_rmse = (uff_f2 / (f_comp as f64)).sqrt() * 1000.0;
        let nn_f_rmse = (nn_f2 / (f_comp as f64)).sqrt() * 1000.0;
        let gain = uff_f_rmse / nn_f_rmse.max(1e-9);

        let mean_u = uff_e_diffs.iter().sum::<f64>() / (uff_e_diffs.len() as f64);
        let mean_n = nn_e_diffs.iter().sum::<f64>() / (nn_e_diffs.len() as f64);
        let uff_e_rmse = (uff_e_diffs
            .iter()
            .map(|v| (v - mean_u).powi(2))
            .sum::<f64>()
            / (uff_e_diffs.len() as f64))
            .sqrt()
            * 1000.0;
        let nn_e_rmse = (nn_e_diffs.iter().map(|v| (v - mean_n).powi(2)).sum::<f64>()
            / (nn_e_diffs.len() as f64))
            .sqrt()
            * 1000.0;

        println!(
            "{:<22} {:<6} {:>9.1} meV/Å {:>9.1} meV/Å {:>9.2}× {:>8.2} meV/at {:>8.2} meV/at",
            ds.name, ds.split, uff_f_rmse, nn_f_rmse, gain, uff_e_rmse, nn_e_rmse
        );

        if inter_e_cnt > 0 {
            let inter_rmse_mev = (inter_e_se / (inter_e_cnt as f64)).sqrt() * 1000.0;
            println!("  -> Isolated inter-part ΔE_int RMSE = {inter_rmse_mev:.2} meV total");
        }

        if !pmf_airebo.is_empty() {
            let barrier = |vals: &[f64]| -> f64 {
                let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (max_v - min_v) * 1000.0
            };
            let b_uff = barrier(&pmf_uff);
            let b_nn = barrier(&pmf_nn);
            let b_air = barrier(&pmf_airebo);
            // Also compute curve-shape RMSE after aligning curve means.
            let m_u = pmf_uff.iter().sum::<f64>() / (pmf_uff.len() as f64);
            let m_n = pmf_nn.iter().sum::<f64>() / (pmf_nn.len() as f64);
            let m_a = pmf_airebo.iter().sum::<f64>() / (pmf_airebo.len() as f64);
            let curve_rmse_u = (pmf_uff
                .iter()
                .zip(&pmf_airebo)
                .map(|(u, a)| ((u - m_u) - (a - m_a)).powi(2))
                .sum::<f64>()
                / (pmf_airebo.len() as f64))
                .sqrt()
                * 1000.0;
            let curve_rmse_n = (pmf_nn
                .iter()
                .zip(&pmf_airebo)
                .map(|(p, a)| ((p - m_n) - (a - m_a)).powi(2))
                .sum::<f64>()
                / (pmf_airebo.len() as f64))
                .sqrt()
                * 1000.0;
            println!(
                "  -> PMF barrier (2.65 Å): UFF = {b_uff:.1} meV (curve RMSE {curve_rmse_u:.2}) | UFF+2SΔ = {b_nn:.1} meV (curve RMSE {curve_rmse_n:.2}) | AIREBO = {b_air:.1} meV"
            );
        }
    }

    let us_per_atom = (total_eval_secs * 1e6) / (total_atoms_eval as f64);
    println!();
    println!(
        "Pure-Rust Two-Scale CPU throughput (single-threaded f64): {:.2} µs/atom ({:.0} atoms/ms)",
        us_per_atom,
        1000.0 / us_per_atom
    );

    // Smoke check integration helper.
    let vol = VolumeExpr::aabb(DVec3::splat(-2.5), DVec3::splat(2.5));
    let mut next_id = 1u32;
    let atoms = build_diamond_part(&vol, 0, false, &mut next_id, &BuildBudget::default())?;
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

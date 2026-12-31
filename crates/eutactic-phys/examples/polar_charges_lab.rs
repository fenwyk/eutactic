//! Rust feature-extraction & DFT ground-truth benchmark harness for `eutactic`'s
//! Environment-Aware Polar Surface Charge predictor (`EPOLR001`).
//!
//! Subcommands:
//! - `featurize <dft_dataset.json> <out_features.json>`: converts raw PySCF `PBE/def2-SVP`
//!   clusters into real `eutactic_core::Assembly` instances, extracts the **exact** Rust
//!   `18-D` node & `6-D` covalent-edge descriptors (zero Python↔Rust feature drift!), attaches
//!   Classic Gasteiger baselines, and writes the training/validation dataset for MLX.
//! - `benchmark <dft_dataset.json> <weights.epolr>`: evaluates Classic Gasteiger vs. trained
//!   `PolarChargeModel` against exact Kohn–Sham DFT (`PBE/def2-SVP`) vdW-shell electrostatic
//!   potential `V_DFT(r)`, molecular dipole moment `μ_DFT`, and HRESP partial charges on
//!   strictly held-out unseen clusters, plus inference throughput on large assemblies.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eutactic_core::{Assembly, Atom, BondOrder, Element, Hybridization, PartMeta};
use eutactic_phys::{
    POLAR_EDGE_DIM, POLAR_NODE_DIM, PolarChargeModel, compute_gasteiger_charges,
    extract_polar_graph_features,
};
use serde::{Deserialize, Serialize};

/// Coulomb conversion constant: `e^2 / (4 π ε_0)` in `eV · Å` (`14.39964547842567`).
const COULOMB_EV_A: f64 = 14.399_645_478_425_67;
/// `1 e·Å` = `4.80320471257` Debye.
const E_ANGSTROM_TO_DEBYE: f64 = 4.803_204_712_57;
/// `1 eV` = `23.06054783` kcal/mol.
const EV_TO_KCAL_MOL: f64 = 23.060_547_83;

#[derive(Debug, Deserialize)]
struct RawDftDataset {
    teacher: String,
    clusters: Vec<RawDftCluster>,
}

#[derive(Debug, Deserialize)]
struct RawDftCluster {
    name: String,
    split: String,
    family: String,
    elements: Vec<String>,
    positions_a: Vec<[f64; 3]>,
    bonds: Vec<(usize, usize, u8)>,
    dipole_e_a: [f64; 3],
    q_hirshfeld: Vec<f64>,
    q_hresp: Vec<f64>,
    esp_points_a: Vec<[f64; 3]>,
    esp_v_ev: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct FeaturizedDataset {
    teacher: String,
    node_dim: usize,
    edge_dim: usize,
    clusters: Vec<FeaturizedCluster>,
}

#[derive(Debug, Serialize)]
struct FeaturizedCluster {
    name: String,
    split: String,
    family: String,
    n_atoms: usize,
    positions_a: Vec<[f64; 3]>,
    node_feats: Vec<[f64; POLAR_NODE_DIM]>,
    edges: Vec<[usize; 2]>,
    edge_feats: Vec<[f64; POLAR_EDGE_DIM]>,
    dipole_e_a: [f64; 3],
    q_hirshfeld: Vec<f64>,
    q_hresp: Vec<f64>,
    q_gasteiger: Vec<f64>,
    esp_points_a: Vec<[f64; 3]>,
    esp_v_ev: Vec<f64>,
}

fn parse_element(sym: &str) -> Result<Element, String> {
    match sym {
        "C" => Ok(Element::C),
        "H" => Ok(Element::H),
        "Si" => Ok(Element::Si),
        "Ge" => Ok(Element::Ge),
        "N" => Ok(Element::N),
        "O" => Ok(Element::O),
        "F" => Ok(Element::F),
        "S" => Ok(Element::S),
        "P" => Ok(Element::P),
        "Al" => Ok(Element::Al),
        "B" => Ok(Element::B),
        "Cl" => Ok(Element::Cl),
        other => Err(format!("unsupported element symbol '{other}'")),
    }
}

fn parse_bond_order(code: u8) -> BondOrder {
    match code {
        2 => BondOrder::Double,
        3 => BondOrder::Triple,
        4 => BondOrder::Aromatic,
        5 => BondOrder::Reconstructed,
        _ => BondOrder::Single,
    }
}

fn cluster_to_assembly(c: &RawDftCluster) -> Result<Assembly, String> {
    let n = c.elements.len();
    if c.positions_a.len() != n {
        return Err(format!(
            "cluster '{}': element/position length mismatch",
            c.name
        ));
    }
    let mut asm = Assembly::new(&c.name);
    asm.parts.push(PartMeta {
        id: 0,
        name: c.name.clone(),
        material_summary: c.family.clone(),
        visible: true,
        frozen: false,
    });
    for i in 0..n {
        let el = parse_element(&c.elements[i])?;
        asm.atoms.push(Atom::new(
            c.positions_a[i],
            el,
            Hybridization::Unassigned,
            0,
            i as u32,
        ));
    }
    for &(u, v, bo) in &c.bonds {
        if u < n && v < n && u != v {
            let order = parse_bond_order(bo);
            let _ = asm.atoms[u].add_bond(v, order);
            let _ = asm.atoms[v].add_bond(u, order);
        }
    }
    // Assign physically consistent hybridizations matching `eutactic-core`'s builder conventions.
    for atom in &mut asm.atoms {
        let deg = atom.bonds.len();
        let has_triple = atom.bonds.iter().any(|b| b.order() == BondOrder::Triple);
        let has_double_or_arom = atom
            .bonds
            .iter()
            .any(|b| matches!(b.order(), BondOrder::Double | BondOrder::Aromatic));
        atom.hybridization = match atom.element {
            Element::H | Element::F | Element::Cl => Hybridization::Terminal,
            Element::C => {
                if has_triple || deg <= 2 && has_double_or_arom {
                    Hybridization::Sp
                } else if has_double_or_arom || deg == 3 {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            Element::N | Element::O => {
                if has_triple {
                    Hybridization::Sp
                } else if has_double_or_arom {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            Element::B => {
                if deg <= 3 {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            Element::Si | Element::Ge | Element::S | Element::P | Element::Al => {
                if has_double_or_arom && deg <= 3 {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
        };
    }
    Ok(asm)
}

fn eval_esp_ev(positions: &[[f64; 3]], charges: &[f64], grid: &[[f64; 3]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(grid.len());
    for g in grid {
        let mut v = 0.0_f64;
        for (p, &q) in positions.iter().zip(charges) {
            let dx = g[0] - p[0];
            let dy = g[1] - p[1];
            let dz = g[2] - p[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-6);
            v += COULOMB_EV_A * q / r;
        }
        out.push(v);
    }
    out
}

fn eval_dipole_e_a(positions: &[[f64; 3]], charges: &[f64]) -> [f64; 3] {
    let mut d = [0.0_f64; 3];
    for (p, &q) in positions.iter().zip(charges) {
        d[0] += q * p[0];
        d[1] += q * p[1];
        d[2] += q * p[2];
    }
    d
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().max(1) as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let dx = x - ma;
        let dy = y - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va > 1e-12 && vb > 1e-12 {
        cov / (va * vb).sqrt()
    } else {
        0.0
    }
}

fn run_featurize(in_path: &Path, out_path: &Path) -> Result<(), String> {
    let raw_str = fs::read_to_string(in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let raw: RawDftDataset = serde_json::from_str(&raw_str)
        .map_err(|e| format!("failed to parse '{}': {e}", in_path.display()))?;

    let mut out_clusters = Vec::with_capacity(raw.clusters.len());
    let mut n_train = 0usize;
    let mut n_val = 0usize;
    for c in &raw.clusters {
        let asm = cluster_to_assembly(c)?;
        let graph = extract_polar_graph_features(&asm);
        let q_gast = compute_gasteiger_charges(&asm);
        if c.split == "val" {
            n_val += 1;
        } else {
            n_train += 1;
        }
        out_clusters.push(FeaturizedCluster {
            name: c.name.clone(),
            split: c.split.clone(),
            family: c.family.clone(),
            n_atoms: graph.n_atoms,
            positions_a: c.positions_a.clone(),
            node_feats: graph.node_feats,
            edges: graph.edges.into_iter().map(|(u, v)| [u, v]).collect(),
            edge_feats: graph.edge_feats,
            dipole_e_a: c.dipole_e_a,
            q_hirshfeld: c.q_hirshfeld.clone(),
            q_hresp: c.q_hresp.clone(),
            q_gasteiger: q_gast,
            esp_points_a: c.esp_points_a.clone(),
            esp_v_ev: c.esp_v_ev.clone(),
        });
    }

    let out = FeaturizedDataset {
        teacher: raw.teacher,
        node_dim: POLAR_NODE_DIM,
        edge_dim: POLAR_EDGE_DIM,
        clusters: out_clusters,
    };
    let json = serde_json::to_string(&out).map_err(|e| format!("serialize failed: {e}"))?;
    fs::write(out_path, json)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    println!(
        "Featurized {} train + {} val clusters (Rust 18-D node + 6-D edge) -> {}",
        n_train,
        n_val,
        out_path.display()
    );
    Ok(())
}

fn run_benchmark(data_path: &Path, model_path: &Path) -> Result<(), String> {
    let raw_str = fs::read_to_string(data_path)
        .map_err(|e| format!("failed to read '{}': {e}", data_path.display()))?;
    let raw: RawDftDataset = serde_json::from_str(&raw_str)
        .map_err(|e| format!("failed to parse '{}': {e}", data_path.display()))?;
    let model = PolarChargeModel::from_file(model_path).map_err(|e| e.to_string())?;
    println!(
        "Loaded {} ({} params, teacher='{}')",
        model.metadata.name,
        model.parameter_count(),
        model.metadata.teacher
    );

    let mut q_gt_all = Vec::new();
    let mut q_gast_all = Vec::new();
    let mut q_nn_all = Vec::new();
    let mut esp_gt_all = Vec::new();
    let mut esp_gast_all = Vec::new();
    let mut esp_nn_all = Vec::new();
    let mut dip_err_gast = Vec::new();
    let mut dip_err_nn = Vec::new();
    let mut dip_mag_gt = Vec::new();
    let mut dip_mag_gast = Vec::new();
    let mut dip_mag_nn = Vec::new();
    let mut max_neutrality_err = 0.0_f64;

    let mut val_count = 0usize;
    let t_inf = Instant::now();
    let mut total_atoms = 0usize;

    for c in &raw.clusters {
        if c.split != "val" {
            continue;
        }
        val_count += 1;
        let asm = cluster_to_assembly(c)?;
        total_atoms += asm.atoms.len();
        let q_gast = compute_gasteiger_charges(&asm);
        let q_nn = model.predict_charges(&asm);
        max_neutrality_err = max_neutrality_err.max(q_nn.iter().sum::<f64>().abs());

        q_gt_all.extend_from_slice(&c.q_hresp);
        q_gast_all.extend_from_slice(&q_gast);
        q_nn_all.extend_from_slice(&q_nn);

        let v_gast = eval_esp_ev(&c.positions_a, &q_gast, &c.esp_points_a);
        let v_nn = eval_esp_ev(&c.positions_a, &q_nn, &c.esp_points_a);
        esp_gt_all.extend_from_slice(&c.esp_v_ev);
        esp_gast_all.extend_from_slice(&v_gast);
        esp_nn_all.extend_from_slice(&v_nn);

        let d_gast = eval_dipole_e_a(&c.positions_a, &q_gast);
        let d_nn = eval_dipole_e_a(&c.positions_a, &q_nn);
        let vec_norm = |a: [f64; 3], b: [f64; 3]| {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            (dx * dx + dy * dy + dz * dz).sqrt() * E_ANGSTROM_TO_DEBYE
        };
        let norm3 =
            |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() * E_ANGSTROM_TO_DEBYE;
        dip_err_gast.push(vec_norm(d_gast, c.dipole_e_a));
        dip_err_nn.push(vec_norm(d_nn, c.dipole_e_a));
        dip_mag_gt.push(norm3(c.dipole_e_a));
        dip_mag_gast.push(norm3(d_gast));
        dip_mag_nn.push(norm3(d_nn));
    }
    let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

    let mae = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / (a.len().max(1) as f64)
    };
    let rmse = |a: &[f64], b: &[f64]| {
        (a.iter()
            .zip(b)
            .map(|(x, y)| {
                let d = x - y;
                d * d
            })
            .sum::<f64>()
            / (a.len().max(1) as f64))
            .sqrt()
    };

    let q_mae_g = mae(&q_gt_all, &q_gast_all);
    let q_mae_n = mae(&q_gt_all, &q_nn_all);
    let q_r_g = pearson_r(&q_gt_all, &q_gast_all);
    let q_r_n = pearson_r(&q_gt_all, &q_nn_all);

    let esp_rmse_g_kcal = rmse(&esp_gt_all, &esp_gast_all) * EV_TO_KCAL_MOL;
    let esp_rmse_n_kcal = rmse(&esp_gt_all, &esp_nn_all) * EV_TO_KCAL_MOL;
    let esp_r_g = pearson_r(&esp_gt_all, &esp_gast_all);
    let esp_r_n = pearson_r(&esp_gt_all, &esp_nn_all);

    let dip_mae_g = dip_err_gast.iter().sum::<f64>() / (dip_err_gast.len().max(1) as f64);
    let dip_mae_n = dip_err_nn.iter().sum::<f64>() / (dip_err_nn.len().max(1) as f64);
    let dip_r_g = pearson_r(&dip_mag_gt, &dip_mag_gast);
    let dip_r_n = pearson_r(&dip_mag_gt, &dip_mag_nn);

    println!(
        "\nStrictly Held-Out Unseen DFT Benchmark ({val_count} clusters, {total_atoms} atoms, {} vdW-ESP pts, {inf_ms:.2} ms total):",
        esp_gt_all.len()
    );
    println!(
        "  vdW-Shell ESP RMSE : Classic Gasteiger = {:6.2} kcal/mol (r={:.3}) -> Neural EPOLR = {:6.2} kcal/mol (r={:.3}) | {:4.2}× better",
        esp_rmse_g_kcal,
        esp_r_g,
        esp_rmse_n_kcal,
        esp_r_n,
        esp_rmse_g_kcal / esp_rmse_n_kcal.max(1e-6)
    );
    println!(
        "  DFT Dipole Vec MAE : Classic Gasteiger = {:6.3} D        (r={:.3}) -> Neural EPOLR = {:6.3} D        (r={:.3}) | {:4.2}× better",
        dip_mae_g,
        dip_r_g,
        dip_mae_n,
        dip_r_n,
        dip_mae_g / dip_mae_n.max(1e-6)
    );
    println!(
        "  HRESP Charge MAE   : Classic Gasteiger = {:6.4} e        (r={:.3}) -> Neural EPOLR = {:6.4} e        (r={:.3}) | {:4.2}× better",
        q_mae_g,
        q_r_g,
        q_mae_n,
        q_r_n,
        q_mae_g / q_mae_n.max(1e-6)
    );
    println!("  Max neutrality err : {max_neutrality_err:.2e} e");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage:");
        eprintln!("  polar_charges_lab featurize <dft_dataset.json> <out_features.json>");
        eprintln!("  polar_charges_lab benchmark <dft_dataset.json> <weights.epolr>");
        return ExitCode::FAILURE;
    }
    let res = match args[1].as_str() {
        "featurize" => run_featurize(&PathBuf::from(&args[2]), &PathBuf::from(&args[3])),
        "benchmark" => run_benchmark(&PathBuf::from(&args[2]), &PathBuf::from(&args[3])),
        other => Err(format!("unknown subcommand '{other}'")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

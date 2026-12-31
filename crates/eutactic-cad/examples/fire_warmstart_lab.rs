//! Self-supervised dataset generator and head-to-head benchmark harness for `FireWarmStartModel`.
//!
//! Workflow:
//! 1. `cargo run --release -p eutactic-cad --example fire_warmstart_lab -- generate training/data_fire`
//! 2. `python3 training/train_fire_warmstart.py --data training/data_fire --out training/models/fire_warmstart_v1.efire`
//! 3. `cargo run --release -p eutactic-cad --example fire_warmstart_lab -- benchmark training/models/fire_warmstart_v1.efire`

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eutactic_cad::{PresetKind, PresetParams, build_preset};
use eutactic_core::{
    Assembly, AtomFlags, BuildBudget, CntSpec, CrystalFrame, Element, Motif, MotifGraftOptions,
    NanomechMotif, PartMeta, Passivant, PassivationOptions, VolumeExpr, generate_cnt,
    graft_nanomech_motif, infer_part_bonds, materialize_crystal, passivate_part,
};
use eutactic_phys::{
    FireConfig, FireWarmStartModel, ForceFieldTopology, SymMat3, TwoScaleDeltaPotential,
    evaluate_forces, evaluate_forces_with_two_scale_delta, extract_fire_graph_features,
    relax_fire_cpu, relax_fire_cpu_with_delta, relax_pfire_cpu_generic,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FireSampleRecord {
    template: String,
    split: String,
    potential: String,
    perturbation: String,
    n_atoms: usize,
    n_bonds: usize,
    node_features: Vec<[f64; 16]>,
    edge_features: Vec<[f64; 10]>,
    bond_pairs: Vec<[usize; 2]>,
    bond_unit_dirs: Vec<[f64; 3]>,
    bond_k: Vec<f64>,
    bond_bend_scale: Vec<f64>,
    bond_tensors: Vec<[f64; 6]>,
    surface_dirs: Vec<[f64; 3]>,
    nb_tensors: Vec<[f64; 6]>,
    mobile: Vec<u8>,
    forces: Vec<[f64; 3]>,
    target_dr: Vec<[f64; 3]>,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn sym_to_arr(m: SymMat3) -> [f64; 6] {
    [m.xx, m.xy, m.xz, m.yy, m.yz, m.zz]
}

fn pin_bottom_z(asm: &mut Assembly, frac: f64) {
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for a in &asm.atoms {
        z_min = z_min.min(a.pos[2]);
        z_max = z_max.max(a.pos[2]);
    }
    let cutoff = z_min + (z_max - z_min) * frac;
    for a in &mut asm.atoms {
        if a.pos[2] <= cutoff {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
}

fn pin_outer_x_ends(asm: &mut Assembly, frac: f64) {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for a in &asm.atoms {
        x_min = x_min.min(a.pos[0]);
        x_max = x_max.max(a.pos[0]);
    }
    let span = (x_max - x_min).max(1.0);
    for a in &mut asm.atoms {
        if a.pos[0] <= x_min + span * frac || a.pos[0] >= x_max - span * frac {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
}

fn make_passivated_box(
    name: &str,
    motif: Motif,
    half_extents: [f64; 3],
    passivant: Passivant,
    reconstruct_100: bool,
) -> Result<Assembly, String> {
    let budget = BuildBudget::default();
    let vol = VolumeExpr::aabb(
        DVec3::new(-half_extents[0], -half_extents[1], -half_extents[2]),
        DVec3::new(half_extents[0], half_extents[1], half_extents[2]),
    );
    let frame = CrystalFrame::new(motif);
    let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).map_err(|e| e.to_string())?;
    infer_part_bonds(&mut atoms, 0);
    let mut next_id = (atoms.len() as u32) + 1;
    passivate_part(
        &mut atoms,
        0,
        &PassivationOptions {
            default_passivant: passivant,
            reconstruct_100_dimers: reconstruct_100,
            ..PassivationOptions::default()
        },
        &mut next_id,
        &budget,
    )
    .map_err(|e| e.to_string())?;
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: name.to_owned(),
        material_summary: "Crystal".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;
    Ok(asm)
}

fn make_cnt_assembly(name: &str, n: u32, m: u32, length_angstrom: f64) -> Result<Assembly, String> {
    let budget = BuildBudget::default();
    let mut atoms = generate_cnt(&CntSpec::carbon(n, m, length_angstrom), 0, 1, &budget)
        .map_err(|e| e.to_string())?;
    infer_part_bonds(&mut atoms, 0);
    let mut next_id = (atoms.len() as u32) + 1;
    passivate_part(
        &mut atoms,
        0,
        &PassivationOptions::default(),
        &mut next_id,
        &budget,
    )
    .map_err(|e| e.to_string())?;
    let mut asm = Assembly::new(name);
    asm.parts.push(PartMeta {
        id: 0,
        name: name.to_owned(),
        material_summary: "CNT".to_owned(),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;
    Ok(asm)
}

fn dope_interior_hetero(asm: &mut Assembly, elements: &[Element], stride: usize) {
    let mut k = 0usize;
    for (idx, a) in asm.atoms.iter_mut().enumerate() {
        if a.element != Element::C {
            continue;
        }
        if idx % stride == 0 {
            let deg = a.bonds.len();
            let cand = elements[k % elements.len()];
            k += 1;
            let ok = match cand {
                Element::Si | Element::Ge => deg == 4,
                Element::N | Element::P | Element::B | Element::Al => deg == 3,
                Element::O | Element::S => deg == 2,
                Element::F | Element::Cl => deg == 1,
                _ => false,
            };
            if ok {
                a.element = cand;
            }
        }
    }
}

fn build_training_templates() -> Result<Vec<(String, String, Assembly)>, String> {
    let mut out: Vec<(String, String, Assembly)> = Vec::new();

    // 1. Diamond cube (H-passivated, bottom pinned)
    let mut d_cube = make_passivated_box(
        "diamond_cube_h",
        Motif::cubic_diamond(3.567),
        [3.6, 3.6, 3.6],
        Passivant::Hydrogen,
        false,
    )?;
    pin_bottom_z(&mut d_cube, 0.18);
    out.push(("diamond_cube_h".into(), "train".into(), d_cube));

    // 2. Diamond (100) 2x1 dimer slab
    let mut d_slab = make_passivated_box(
        "diamond_slab_dimer",
        Motif::cubic_diamond(3.567),
        [4.5, 4.5, 2.4],
        Passivant::Hydrogen,
        true,
    )?;
    pin_bottom_z(&mut d_slab, 0.25);
    out.push(("diamond_slab_dimer".into(), "train".into(), d_slab));

    // 3. Silicon crystal block
    let mut si_blk = make_passivated_box(
        "silicon_cube_h",
        Motif::silicon(),
        [4.5, 4.5, 4.5],
        Passivant::Hydrogen,
        false,
    )?;
    pin_bottom_z(&mut si_blk, 0.20);
    out.push(("silicon_cube_h".into(), "train".into(), si_blk));

    // 4. 3C-SiC block
    let mut sic_blk = make_passivated_box(
        "sic_block_h",
        Motif::sic_3c(),
        [4.2, 4.2, 4.2],
        Passivant::Hydrogen,
        false,
    )?;
    pin_bottom_z(&mut sic_blk, 0.20);
    out.push(("sic_block_h".into(), "train".into(), sic_blk));

    // 5. Lonsdaleite + Fluorine passivated bar
    let mut lons_f = make_passivated_box(
        "lonsdaleite_bar_f",
        Motif::lonsdaleite(),
        [4.8, 3.2, 3.0],
        Passivant::Fluorine,
        false,
    )?;
    pin_outer_x_ends(&mut lons_f, 0.16);
    out.push(("lonsdaleite_bar_f".into(), "train".into(), lons_f));

    // 6. Clamped diamond cantilever beam (strong bending + torsion modes!)
    let mut beam = make_passivated_box(
        "clamped_cantilever",
        Motif::cubic_diamond(3.567),
        [7.5, 2.3, 2.3],
        Passivant::Hydrogen,
        false,
    )?;
    let mut x_min = f64::INFINITY;
    for a in &beam.atoms {
        x_min = x_min.min(a.pos[0]);
    }
    for a in &mut beam.atoms {
        if a.pos[0] <= x_min + 2.4 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    out.push(("clamped_cantilever".into(), "train".into(), beam));

    // 7. Armchair (5,5) CNT
    let mut cnt55 = make_cnt_assembly("cnt_5_5_short", 5, 5, 14.0)?;
    pin_bottom_z(&mut cnt55, 0.15);
    out.push(("cnt_5_5_short".into(), "train".into(), cnt55));

    // 8. Zigzag (8,0) CNT
    let mut cnt80 = make_cnt_assembly("cnt_8_0_short", 8, 0, 14.0)?;
    pin_bottom_z(&mut cnt80, 0.15);
    out.push(("cnt_8_0_short".into(), "train".into(), cnt80));

    // 9. Heteroatomic diamondoid block (Si, Ge, N, O, S, F, Cl)
    let mut hetero = make_passivated_box(
        "hetero_9elem_block",
        Motif::cubic_diamond(3.567),
        [4.2, 4.2, 3.6],
        Passivant::Hydrogen,
        false,
    )?;
    dope_interior_hetero(
        &mut hetero,
        &[Element::Si, Element::Ge, Element::N, Element::O, Element::S],
        4,
    );
    // Replace a subset of terminal hydrogens with F and Cl.
    let mut h_idx = 0usize;
    for a in &mut hetero.atoms {
        if a.element == Element::H {
            if h_idx.is_multiple_of(5) {
                a.element = Element::F;
            } else if h_idx % 5 == 2 {
                a.element = Element::Cl;
            }
            h_idx += 1;
        }
    }
    pin_bottom_z(&mut hetero, 0.20);
    out.push(("hetero_9elem_block".into(), "train".into(), hetero));

    // 10. Chlorine-passivated diamond + Ge dopants
    let mut ge_cl = make_passivated_box(
        "ge_cl_block",
        Motif::cubic_diamond(3.567),
        [3.6, 3.6, 3.4],
        Passivant::Chlorine,
        false,
    )?;
    dope_interior_hetero(&mut ge_cl, &[Element::Ge, Element::Si], 3);
    pin_bottom_z(&mut ge_cl, 0.20);
    out.push(("ge_cl_block".into(), "train".into(), ge_cl));

    // 11. Concave L-notch diamondoid block (~240 atoms, exercises concave fillet + corners)
    let budget = BuildBudget::default();
    let notch_vol = VolumeExpr::difference(
        VolumeExpr::aabb(DVec3::new(-4.4, -3.6, -3.2), DVec3::new(4.4, 3.6, 3.2)),
        VolumeExpr::aabb(DVec3::new(-1.8, -4.0, 0.0), DVec3::new(1.8, 4.0, 4.0)),
    );
    let notch_frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let mut notch_atoms =
        materialize_crystal(&notch_frame, &notch_vol, 0, 1, &budget).map_err(|e| e.to_string())?;
    infer_part_bonds(&mut notch_atoms, 0);
    let mut next_id = (notch_atoms.len() as u32) + 1;
    passivate_part(
        &mut notch_atoms,
        0,
        &PassivationOptions::default(),
        &mut next_id,
        &budget,
    )
    .map_err(|e| e.to_string())?;
    let mut notch = Assembly::new("concave_notch_train");
    notch.parts.push(PartMeta {
        id: 0,
        name: "Notch".to_owned(),
        material_summary: "Diamond".to_owned(),
        visible: true,
        frozen: false,
    });
    notch.atoms = notch_atoms;
    pin_bottom_z(&mut notch, 0.22);
    out.push(("concave_notch_train".into(), "train".into(), notch));

    // 12. Grafted motif junction (simulates Sculpt / Graft / Settle Local)
    let mut graft_base = make_passivated_box(
        "graft_junction",
        Motif::cubic_diamond(3.567),
        [4.0, 4.0, 3.0],
        Passivant::Hydrogen,
        false,
    )?;
    pin_bottom_z(&mut graft_base, 0.30);
    if let Some(top_h) = graft_base
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == Element::H && !a.flags.contains(AtomFlags::FROZEN))
        .max_by(|(_, a), (_, b)| a.pos[2].total_cmp(&b.pos[2]))
        .map(|(idx, _)| idx)
    {
        let _ = graft_nanomech_motif(
            &mut graft_base,
            top_h,
            NanomechMotif::AdamantaneCage,
            MotifGraftOptions::default(),
        );
    }
    out.push(("grafted_adamantane".into(), "train".into(), graft_base));

    // 13. P/Al/B doped block (covers all 12 elements under UFF)
    let mut pab = make_passivated_box(
        "p_al_b_doped",
        Motif::cubic_diamond(3.567),
        [3.8, 3.8, 3.4],
        Passivant::Hydrogen,
        false,
    )?;
    dope_interior_hetero(&mut pab, &[Element::P, Element::Al, Element::B], 3);
    pin_bottom_z(&mut pab, 0.20);
    out.push(("p_al_b_doped".into(), "train".into(), pab));

    // 14. Two-part sliding interface (non-bonded crowding & repulsion)
    let mut bot = make_passivated_box(
        "sliding_pair",
        Motif::cubic_diamond(3.567),
        [4.2, 4.2, 2.2],
        Passivant::Hydrogen,
        false,
    )?;
    pin_bottom_z(&mut bot, 0.35);
    let top = make_passivated_box(
        "top_slab",
        Motif::cubic_diamond(3.567),
        [4.0, 4.0, 2.2],
        Passivant::Fluorine,
        false,
    )?;
    let top_z_min = top
        .atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let bot_z_max = bot
        .atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let shift_z = bot_z_max - top_z_min + 2.75; // slightly tight steric contact
    let base_idx = bot.atoms.len();
    for mut a in top.atoms {
        a.part_id = 1;
        a.pos[2] += shift_z;
        for b in &mut a.bonds {
            let old = b.target();
            let ord = b.order();
            if let Some(nb) = eutactic_core::InlineBond::new((old + base_idx) as u32, ord) {
                *b = nb;
            }
        }
        bot.atoms.push(a);
    }
    let top_z_max = bot
        .atoms
        .iter()
        .filter(|a| a.part_id == 1)
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    for a in &mut bot.atoms {
        if a.part_id == 1 && a.pos[2] >= top_z_max - 1.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    out.push(("two_part_contact".into(), "train".into(), bot));

    // ---- STRICTLY HELD-OUT VALIDATION TEMPLATES ----

    // Val 1: Diamond (100) seed preset
    let val_seed = build_preset(
        &PresetParams::default_for(PresetKind::Diamond100Seed),
        &BuildBudget::default(),
    )
    .map_err(|e| e.to_string())?
    .assembly;
    out.push(("val_diamond_100_seed".into(), "val".into(), val_seed));

    // Val 2: Clamped heteroslab with Si/O/S/N/F/Cl
    let mut val_het = make_passivated_box(
        "val_hetero_slab",
        Motif::sic_3c(),
        [4.4, 3.8, 3.0],
        Passivant::Hydrogen,
        false,
    )?;
    dope_interior_hetero(
        &mut val_het,
        &[Element::Ge, Element::N, Element::O, Element::S],
        5,
    );
    for (i, a) in val_het.atoms.iter_mut().enumerate() {
        if a.element == Element::H && i % 3 == 0 {
            a.element = Element::F;
        }
    }
    pin_outer_x_ends(&mut val_het, 0.16);
    out.push(("val_hetero_slab".into(), "val".into(), val_het));

    // Val 3: Clamped arch / bridge under bending
    let mut val_bridge = make_passivated_box(
        "val_clamped_bridge",
        Motif::cubic_diamond(3.567),
        [8.0, 2.2, 2.2],
        Passivant::Hydrogen,
        false,
    )?;
    pin_outer_x_ends(&mut val_bridge, 0.14);
    out.push(("val_clamped_bridge".into(), "val".into(), val_bridge));

    // Val 4: Chiral (6,4) CNT (unseen chirality!)
    let mut val_cnt = make_cnt_assembly("val_cnt_6_4", 6, 4, 14.0)?;
    pin_bottom_z(&mut val_cnt, 0.15);
    out.push(("val_cnt_6_4".into(), "val".into(), val_cnt));

    Ok(out)
}

fn relax_to_exact_eq(
    topo: &ForceFieldTopology,
    start_pos: &[DVec3],
    elements: &[Element],
    part_ids: &[u16],
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<Vec<DVec3>, String> {
    let baseline = FireWarmStartModel::analytical_baseline();
    let cfg = FireConfig {
        max_steps: 350,
        force_tol_ev_a: 1e-3,
        ..FireConfig::default()
    };
    let res = if let Some(d) = delta {
        relax_pfire_cpu_generic(topo, start_pos, &cfg, &baseline, None, |p| {
            evaluate_forces_with_two_scale_delta(topo, p, elements, part_ids, d)
        })
        .map_err(|e| e.to_string())?
        .0
    } else {
        match relax_pfire_cpu_generic::<_, std::convert::Infallible>(
            topo,
            start_pos,
            &cfg,
            &baseline,
            None,
            |p| Ok(evaluate_forces(topo, p)),
        ) {
            Ok((r, _)) => r,
            Err(never) => match never {},
        }
    };
    Ok(res.positions)
}

fn make_hessian_probes(
    topo: &ForceFieldTopology,
    base_pos: &[DVec3],
    rng: &mut Rng,
) -> Vec<(String, Vec<DVec3>)> {
    let n = base_pos.len();
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for &p in base_pos {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let center = 0.5 * (min_p + max_p);
    let span = (max_p - min_p).max(DVec3::splat(1.0));

    let mut probes: Vec<(String, Vec<DVec3>)> = Vec::new();

    // 1. High-frequency optical rattle #1 (bond stretches + angles)
    let mut opt1 = vec![DVec3::ZERO; n];
    for i in 0..n {
        if !topo.frozen[i] {
            opt1[i] = DVec3::new(rng.normal(), rng.normal(), rng.normal()) * 0.015;
        }
    }
    probes.push(("hess_optical_1".to_string(), opt1));

    // 2. High-frequency optical rattle #2 (independent draw)
    let mut opt2 = vec![DVec3::ZERO; n];
    for i in 0..n {
        if !topo.frozen[i] {
            opt2[i] = DVec3::new(rng.normal(), rng.normal(), rng.normal()) * 0.015;
        }
    }
    probes.push(("hess_optical_2".to_string(), opt2));

    // 3. Smooth long-wavelength bending & shear mode (directly calibrates transverse w_perp!)
    let mut bend = vec![DVec3::ZERO; n];
    for i in 0..n {
        if !topo.frozen[i] {
            let rel = (base_pos[i] - center) / span;
            bend[i] = DVec3::new(
                0.015 * (rel.z * std::f64::consts::PI).sin(),
                0.025 * (rel.x * std::f64::consts::PI).cos(),
                0.020 * (rel.x * std::f64::consts::PI).sin(),
            );
        }
    }
    probes.push(("hess_bend_long".to_string(), bend));

    // 4. Mid-wavelength torsion + radial breathing mode
    let mut twist = vec![DVec3::ZERO; n];
    for i in 0..n {
        if !topo.frozen[i] {
            let rel = (base_pos[i] - center) / span;
            twist[i] = DVec3::new(-rel.y * rel.z, rel.x * rel.z, 0.5 * rel.z) * 0.04;
        }
    }
    probes.push(("hess_twist_mid".to_string(), twist));

    // 5. Surface / terminal-atom canting mode (isolates surface H/F/Cl and dimer stiffness!)
    let mut surf = vec![DVec3::ZERO; n];
    for i in 0..n {
        let start = topo.bond_csr_offsets.get(i).copied().unwrap_or(0) as usize;
        let end = topo.bond_csr_offsets.get(i + 1).copied().unwrap_or(0) as usize;
        let deg = end.saturating_sub(start);
        if !topo.frozen[i] && deg <= 3 {
            let scale = if deg == 1 { 0.025 } else { 0.012 };
            surf[i] = DVec3::new(rng.normal(), rng.normal(), rng.normal()) * scale;
        }
    }
    probes.push(("hess_surface_cant".to_string(), surf));

    // 6. Localized 2-hop Sculpt/Graft pluck mode
    if let Some(seed) = (0..n)
        .filter(|&i| !topo.frozen[i])
        .max_by(|&a, &b| base_pos[a].z.total_cmp(&base_pos[b].z))
    {
        let mut pluck = vec![DVec3::ZERO; n];
        let dir = DVec3::new(0.022, -0.015, 0.018);
        let seed_p = base_pos[seed];
        for i in 0..n {
            if !topo.frozen[i] {
                let d = (base_pos[i] - seed_p).length();
                if d < 4.0 {
                    pluck[i] = dir * (1.0 - d / 4.0).powi(2);
                }
            }
        }
        probes.push(("hess_local_pluck".to_string(), pluck));
    }

    probes
}

fn run_generate(out_dir: &Path) -> ExitCode {
    let t0 = Instant::now();
    if let Err(err) = fs::create_dir_all(out_dir) {
        eprintln!("Failed to create {}: {err}", out_dir.display());
        return ExitCode::from(1);
    }

    let dft_delta = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2().ok();
    let airebo_delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1().ok();
    let templates = match build_training_templates() {
        Ok(t) => t,
        Err(err) => {
            eprintln!("Failed to build training templates: {err}");
            return ExitCode::from(1);
        }
    };
    let mut rng = Rng::new(0xE07A_C71C_F12E_0001);
    let mut records: Vec<FireSampleRecord> = Vec::new();

    for (name, split, asm) in &templates {
        let topo = ForceFieldTopology::from_assembly(asm, &[]);
        let as_built = asm.posed_positions();
        let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
        let mobile: Vec<u8> = (0..topo.atom_count)
            .map(|i| u8::from(!topo.frozen[i] && topo.inv_mass[i] > 0.0))
            .collect();

        // Build list of potentials to label this template under: always UFF + supported Δ-NN.
        let mut potentials: Vec<(&str, Option<&TwoScaleDeltaPotential>)> = vec![("uff", None)];
        if let Some(ref d) = dft_delta
            && d.check_elements_supported(&elements).is_ok()
        {
            potentials.push(("orb3_d3", Some(d)));
        }
        if let Some(ref a) = airebo_delta
            && a.check_elements_supported(&elements).is_ok()
        {
            potentials.push(("airebo", Some(a)));
        }

        for (pot_name, delta_opt) in potentials {
            let eq_pos = match relax_to_exact_eq(&topo, &as_built, &elements, &part_ids, delta_opt)
            {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("Relax failed on {name}/{pot_name}: {err}");
                    return ExitCode::from(1);
                }
            };
            // Sample exact central-difference Hessian-vector products H(r) * dr = dF at both
            // equilibrium AND a mildly rattled off-equilibrium pose (covers anharmonic curvature!).
            let mut rattled = eq_pos.clone();
            for (i, p) in rattled.iter_mut().enumerate() {
                if !topo.frozen[i] {
                    *p += DVec3::new(rng.normal(), rng.normal(), rng.normal()) * 0.05;
                }
            }
            let base_poses = [("eq", eq_pos), ("strained", rattled)];

            let eval_f = |p: &[DVec3]| -> Result<Vec<DVec3>, String> {
                if let Some(d) = delta_opt {
                    evaluate_forces_with_two_scale_delta(&topo, p, &elements, &part_ids, d)
                        .map(|ev| ev.forces)
                        .map_err(|e| e.to_string())
                } else {
                    Ok(evaluate_forces(&topo, p).forces)
                }
            };

            for (pose_tag, base_pos) in base_poses {
                let feats = extract_fire_graph_features(&topo, &base_pos);
                let probes = make_hessian_probes(&topo, &base_pos, &mut rng);
                for (probe_name, dr) in probes {
                    let pos_plus: Vec<DVec3> = base_pos
                        .iter()
                        .zip(dr.iter())
                        .map(|(&p, &d)| p + d)
                        .collect();
                    let pos_minus: Vec<DVec3> = base_pos
                        .iter()
                        .zip(dr.iter())
                        .map(|(&p, &d)| p - d)
                        .collect();
                    let (Ok(f_plus), Ok(f_minus)) = (eval_f(&pos_plus), eval_f(&pos_minus)) else {
                        continue;
                    };
                    // Central-difference Hessian action: H(r) * dr = (F(r - dr) - F(r + dr)) / 2
                    // (since F = -∇E, d(-∇E) = -H dr => H dr = -(F(r+dr) - F(r-dr))/2)
                    let df: Vec<DVec3> = f_minus
                        .iter()
                        .zip(f_plus.iter())
                        .enumerate()
                        .map(|(i, (&fm, &fp))| {
                            if mobile[i] != 0 {
                                0.5 * (fm - fp)
                            } else {
                                DVec3::ZERO
                            }
                        })
                        .collect();
                    let rayleigh: f64 = dr.iter().zip(df.iter()).map(|(d, f)| d.dot(*f)).sum();
                    if !rayleigh.is_finite() || rayleigh <= 1e-6 {
                        continue;
                    }
                    records.push(FireSampleRecord {
                        template: name.clone(),
                        split: split.clone(),
                        potential: pot_name.to_string(),
                        perturbation: format!("{pose_tag}_{probe_name}"),
                        n_atoms: topo.atom_count,
                        n_bonds: feats.bond_pairs.len(),
                        node_features: feats.node_features.clone(),
                        edge_features: feats.edge_features.clone(),
                        bond_pairs: feats.bond_pairs.iter().map(|&(i, j)| [i, j]).collect(),
                        bond_unit_dirs: feats.bond_unit_dirs.iter().map(|v| v.to_array()).collect(),
                        bond_k: feats.bond_k.clone(),
                        bond_bend_scale: feats.bond_bend_scale.clone(),
                        bond_tensors: feats.bond_tensors.iter().copied().map(sym_to_arr).collect(),
                        surface_dirs: feats.surface_dirs.iter().map(|v| v.to_array()).collect(),
                        nb_tensors: feats.nb_tensors.iter().copied().map(sym_to_arr).collect(),
                        mobile: mobile.clone(),
                        forces: df.iter().map(|v| v.to_array()).collect(),
                        target_dr: dr.iter().map(|v| v.to_array()).collect(),
                    });
                }
            }
        }
        println!(
            "  [{split:>5}] {:<24} ({:>4} atoms) -> total samples: {}",
            name,
            asm.atoms.len(),
            records.len()
        );
    }

    let out_path = out_dir.join("dataset.json");
    let json = match serde_json::to_string(&records) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to serialize dataset: {err}");
            return ExitCode::from(1);
        }
    };
    if let Err(err) = fs::write(&out_path, json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::from(1);
    }
    let n_train = records.iter().filter(|r| r.split == "train").count();
    let n_val = records.iter().filter(|r| r.split == "val").count();
    let total_atoms: usize = records.iter().map(|r| r.n_atoms).sum();
    println!(
        "Wrote {} ({n_train} train + {n_val} val graphs, {total_atoms} atom-samples) in {:.2} s",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

struct BenchCase {
    label: String,
    asm: Assembly,
    rattle_a: f64,
    use_delta: bool,
    tol: f64,
    max_steps: usize,
}

fn run_benchmark(model_path: Option<&str>) -> ExitCode {
    let trained = model_path.map(|p| {
        FireWarmStartModel::from_file(p).unwrap_or_else(|e| {
            eprintln!("Failed to load model '{p}': {e}");
            std::process::exit(1);
        })
    });
    let analytical = FireWarmStartModel::analytical_baseline();
    let dft_delta = TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2().ok();
    let airebo_delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1().ok();

    let mut cases = Vec::new();
    let presets = [
        (
            "telescoping-strut (UFF)",
            PresetKind::TelescopingStrut,
            0.05,
            false,
            0.03,
        ),
        (
            "telescoping-strut (AIREBO Δ)",
            PresetKind::TelescopingStrut,
            0.05,
            true,
            0.03,
        ),
        (
            "flexure-hinge (UFF)",
            PresetKind::FlexureHinge,
            0.05,
            false,
            0.03,
        ),
        (
            "diamond-100-seed (UFF)",
            PresetKind::Diamond100Seed,
            0.06,
            false,
            0.03,
        ),
        (
            "diamond-100-seed (ORB3 Δ)",
            PresetKind::Diamond100Seed,
            0.06,
            true,
            0.03,
        ),
        (
            "concave-channel (UFF)",
            PresetKind::ConcaveChannel,
            0.06,
            false,
            0.03,
        ),
        (
            "pdk0-interlock (UFF)",
            PresetKind::Pdk0Interlock,
            0.04,
            false,
            0.03,
        ),
        (
            "heteroatomic-bearing (UFF)",
            PresetKind::HeteroatomicBearing,
            0.05,
            false,
            0.05,
        ),
    ];

    for (label, kind, rattle_a, use_delta, tol) in presets {
        let asm = match build_preset(&PresetParams::default_for(kind), &BuildBudget::default()) {
            Ok(out) => out.assembly,
            Err(err) => {
                eprintln!("Failed to build preset {label}: {err}");
                return ExitCode::from(1);
            }
        };
        cases.push(BenchCase {
            label: label.to_string(),
            asm,
            rattle_a,
            use_delta,
            tol,
            max_steps: 250,
        });
    }

    println!(
        "{:<30} | {:>6} | {:>14} | {:>16} | {:>16} | {:>8}",
        "Benchmark", "Atoms", "Std FIRE", "Analytic P-FIRE", "Neural P-FIRE", "Speedup"
    );
    println!("{}", "-".repeat(104));

    let mut total_std_steps = 0usize;
    let mut total_ana_steps = 0usize;
    let mut total_nn_steps = 0usize;
    let mut total_std_ms = 0.0_f64;
    let mut total_nn_ms = 0.0_f64;

    for case in &cases {
        let topo = ForceFieldTopology::from_assembly(&case.asm, &[]);
        let elements: Vec<Element> = case.asm.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<u16> = case.asm.atoms.iter().map(|a| a.part_id).collect();
        let mut pos = case.asm.posed_positions();
        let mut rng = Rng::new(0xBEEF_1234 + pos.len() as u64);
        for (i, p) in pos.iter_mut().enumerate() {
            if !topo.frozen[i] {
                *p += DVec3::new(rng.normal(), rng.normal(), rng.normal()) * case.rattle_a;
            }
        }

        let delta_opt: Option<&TwoScaleDeltaPotential> = if case.use_delta {
            if airebo_delta
                .as_ref()
                .is_some_and(|a| a.check_elements_supported(&elements).is_ok())
                && case.label.contains("AIREBO")
            {
                airebo_delta.as_ref()
            } else {
                dft_delta.as_ref()
            }
        } else {
            None
        };

        let cfg_std = FireConfig {
            max_steps: case.max_steps,
            force_tol_ev_a: case.tol,
            use_neural_warmstart: false,
            ..FireConfig::default()
        };

        let t_std = Instant::now();
        let r_std = if let Some(d) = delta_opt {
            match relax_fire_cpu_with_delta(&topo, &pos, &elements, &part_ids, d, &cfg_std) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("Std delta failed on {}: {err}", case.label);
                    return ExitCode::from(1);
                }
            }
        } else {
            relax_fire_cpu(&topo, &pos, &cfg_std)
        };
        let ms_std = t_std.elapsed().as_secs_f64() * 1_000.0;

        let t_ana = Instant::now();
        let r_ana = if let Some(d) = delta_opt {
            match relax_pfire_cpu_generic(&topo, &pos, &cfg_std, &analytical, None, |p| {
                evaluate_forces_with_two_scale_delta(&topo, p, &elements, &part_ids, d)
            }) {
                Ok((r, _)) => r,
                Err(err) => {
                    eprintln!("Analytic delta failed on {}: {err}", case.label);
                    return ExitCode::from(1);
                }
            }
        } else {
            match relax_pfire_cpu_generic::<_, std::convert::Infallible>(
                &topo,
                &pos,
                &cfg_std,
                &analytical,
                None,
                |p| Ok(evaluate_forces(&topo, p)),
            ) {
                Ok((r, _)) => r,
                Err(never) => match never {},
            }
        };
        let ms_ana = t_ana.elapsed().as_secs_f64() * 1_000.0;

        let (nn_col, nn_steps, ms_nn) = if let Some(ref nn) = trained {
            let t_nn = Instant::now();
            let r_nn = if let Some(d) = delta_opt {
                match relax_pfire_cpu_generic(&topo, &pos, &cfg_std, nn, None, |p| {
                    evaluate_forces_with_two_scale_delta(&topo, p, &elements, &part_ids, d)
                }) {
                    Ok((r, _)) => r,
                    Err(err) => {
                        eprintln!("Neural delta failed on {}: {err}", case.label);
                        return ExitCode::from(1);
                    }
                }
            } else {
                match relax_pfire_cpu_generic::<_, std::convert::Infallible>(
                    &topo,
                    &pos,
                    &cfg_std,
                    nn,
                    None,
                    |p| Ok(evaluate_forces(&topo, p)),
                ) {
                    Ok((r, _)) => r,
                    Err(never) => match never {},
                }
            };
            let ms = t_nn.elapsed().as_secs_f64() * 1_000.0;
            let tag = if r_nn.converged { "✓" } else { "·" };
            (
                format!("{:>3}{tag} ({:>6.1}ms)", r_nn.steps_taken, ms),
                r_nn.steps_taken,
                ms,
            )
        } else {
            ("—".to_string(), r_ana.steps_taken, ms_ana)
        };

        total_std_steps += r_std.steps_taken;
        total_ana_steps += r_ana.steps_taken;
        total_nn_steps += nn_steps;
        total_std_ms += ms_std;
        total_nn_ms += ms_nn;

        let std_tag = if r_std.converged { "✓" } else { "·" };
        let ana_tag = if r_ana.converged { "✓" } else { "·" };
        let step_ratio = (r_std.steps_taken as f64) / (nn_steps.max(1) as f64);

        println!(
            "{:<30} | {:>6} | {:>3}{std_tag} ({:>6.1}ms) | {:>3}{ana_tag} ({:>6.1}ms) | {:>16} | {:>6.2}×",
            case.label,
            case.asm.atoms.len(),
            r_std.steps_taken,
            ms_std,
            r_ana.steps_taken,
            ms_ana,
            nn_col,
            step_ratio
        );
    }

    println!("{}", "-".repeat(104));
    println!(
        "TOTAL steps: Std FIRE = {total_std_steps}, Analytic P-FIRE = {total_ana_steps} ({:.2}×), Neural P-FIRE = {total_nn_steps} ({:.2}× steps, {:.2}× wall-time)",
        total_std_steps as f64 / total_ana_steps.max(1) as f64,
        total_std_steps as f64 / total_nn_steps.max(1) as f64,
        total_std_ms / total_nn_ms.max(1e-6),
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("generate") => {
            let dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("training/data_fire"));
            run_generate(&dir)
        }
        Some("benchmark") => run_benchmark(args.get(2).map(String::as_str)),
        _ => {
            eprintln!("Usage:");
            eprintln!("  fire_warmstart_lab generate [out_dir]");
            eprintln!("  fire_warmstart_lab benchmark [model.efire]");
            ExitCode::from(2)
        }
    }
}

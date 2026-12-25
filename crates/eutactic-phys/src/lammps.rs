//! LAMMPS data/input deck generation and thermo log parsing for ground-truth MD verification.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use eutactic_core::{Assembly, AtomFlags, Element};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::forcefield::{ForceFieldTopology, lj_params_for_element};

/// Supported LAMMPS interatomic potential templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LammpsPotential {
    /// Adaptive Intermolecular Reactive Empirical Bond Order (`CH.airebo`, hydrocarbons/diamondoid).
    Airebo,
    /// Pressure-resilient Morse variant (`CH.airebo-m`).
    AireboMorse,
    /// Tersoff covalent bond-order (`SiC.tersoff`, for Si/C/SiC systems).
    Tersoff,
    /// Explicit bonded molecular topology (`atom_style molecular` with `Bonds` & `Angles`, UFF/ND2/PCFF-ready).
    BondedMolecular,
}

impl LammpsPotential {
    /// Plain-language display name for the Export dialog.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Airebo => "AIREBO (Hydrocarbons & Diamondoid)",
            Self::AireboMorse => "AIREBO-M (High-Pressure Diamondoid)",
            Self::Tersoff => "Tersoff (Silicon & Carbon Covalent)",
            Self::BondedMolecular => "Bonded Molecular Topology (ND2 / PCFF / UFF)",
        }
    }

    /// Standard potential parameter filename bundled with LAMMPS (empty for self-contained molecular decks).
    #[must_use]
    pub const fn potential_filename(self) -> &'static str {
        match self {
            Self::Airebo => "CH.airebo",
            Self::AireboMorse => "CH.airebo-m",
            Self::Tersoff => "SiC.tersoff",
            Self::BondedMolecular => "",
        }
    }

    /// LAMMPS `pair_style` declaration.
    #[must_use]
    pub const fn pair_style_line(self) -> &'static str {
        match self {
            Self::Airebo => "pair_style      airebo 3.0 1 1",
            Self::AireboMorse => "pair_style      airebo/morse 3.0 1 1",
            Self::Tersoff => "pair_style      tersoff",
            Self::BondedMolecular => "pair_style      lj/cut 8.5",
        }
    }
}

/// Configuration for exporting a runnable LAMMPS deck.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LammpsExportOptions {
    /// Interatomic potential style.
    pub potential: LammpsPotential,
    /// Target equilibration temperature in Kelvin (default `300.0`).
    pub temperature_k: f64,
    /// Integration timestep in picoseconds (`metal` units; default `0.00025` = `0.25 fs`).
    pub timestep_ps: f64,
    /// Number of NVT equilibration steps.
    pub nvt_steps: usize,
    /// Number of NVE verification steps following equilibration.
    pub nve_steps: usize,
    /// Trajectory dump cadence in steps (`0` disables dumps).
    pub dump_every: usize,
    /// Optional explicit directory containing LAMMPS potential files.
    pub potential_dir: Option<String>,
    /// Vacuum padding around the assembly bounding box in Ångströms.
    pub box_padding_angstrom: f64,
}

impl Default for LammpsExportOptions {
    fn default() -> Self {
        Self {
            potential: LammpsPotential::Airebo,
            temperature_k: 300.0,
            timestep_ps: 0.00025,
            nvt_steps: 2_000,
            nve_steps: 2_000,
            dump_every: 200,
            potential_dir: None,
            box_padding_angstrom: 10.0,
        }
    }
}

/// Rendered LAMMPS `atoms.data` and `in.lmp` text pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LammpsDeck {
    /// Contents of `atoms.data`.
    pub data_file: String,
    /// Contents of `in.lmp`.
    pub input_script: String,
    /// Ordered chemical elements mapped to LAMMPS atom types `1..=K`.
    pub species_order: Vec<Element>,
}

/// Errors returned during physics export or file I/O.
#[derive(Debug, Error)]
pub enum PhysError {
    /// Assembly contains no atoms to export.
    #[error("Cannot export an empty assembly.")]
    EmptyAssembly,
    /// Assembly contains an element unsupported by the chosen LAMMPS potential.
    #[error("Element {element} is not supported by {potential}.")]
    UnsupportedElement {
        /// Unsupported element display name.
        element: &'static str,
        /// Potential display name.
        potential: &'static str,
    },
    /// Filesystem write error.
    #[error("Failed to write output file: {0}")]
    Io(#[from] std::io::Error),
}

/// Generates a runnable LAMMPS `atoms.data` + `in.lmp` deck from `assembly` at its posed coordinates.
pub fn export_lammps_deck(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
) -> Result<LammpsDeck, PhysError> {
    if assembly.atoms.is_empty() {
        return Err(PhysError::EmptyAssembly);
    }

    let mut species_map: BTreeMap<Element, usize> = BTreeMap::new();
    for atom in &assembly.atoms {
        validate_element_for_potential(atom.element, opts.potential)?;
        species_map.entry(atom.element).or_insert(0);
    }
    let species_order: Vec<Element> = species_map.keys().copied().collect();
    for (idx, elem) in species_order.iter().enumerate() {
        if let Some(slot) = species_map.get_mut(elem) {
            *slot = idx + 1;
        }
    }

    let positions = assembly.posed_positions();
    let bounds = assembly.posed_bounds().ok_or(PhysError::EmptyAssembly)?;
    let pad = opts.box_padding_angstrom.max(4.0);
    let lo = bounds.min - glam::DVec3::splat(pad);
    let hi = bounds.max + glam::DVec3::splat(pad);

    let is_molecular = opts.potential == LammpsPotential::BondedMolecular;
    let topo = is_molecular.then(|| ForceFieldTopology::from_assembly(assembly, &[]));

    // Deduplicate bond & angle types deterministically for molecular topology decks.
    let mut bond_type_lookup: BTreeMap<(i64, i64), (usize, f64, f64)> = BTreeMap::new();
    let mut bond_types: Vec<(usize, f64, f64)> = Vec::new();
    let mut bond_type_ids: Vec<usize> = Vec::new();

    let mut angle_type_lookup: BTreeMap<(i64, i64), (usize, f64, f64)> = BTreeMap::new();
    let mut angle_types: Vec<(usize, f64, f64)> = Vec::new();
    let mut angle_type_ids: Vec<usize> = Vec::new();

    if let Some(ref ff) = topo {
        bond_type_ids.reserve(ff.bonds.len());
        for b in &ff.bonds {
            let k_lmp = 0.5 * b.k_ev_per_a2;
            let key = (
                (k_lmp * 1_000.0).round() as i64,
                (b.r0_angstrom * 10_000.0).round() as i64,
            );
            let tid = if let Some(&(id, _, _)) = bond_type_lookup.get(&key) {
                id
            } else {
                let id = bond_types.len() + 1;
                bond_type_lookup.insert(key, (id, k_lmp, b.r0_angstrom));
                bond_types.push((id, k_lmp, b.r0_angstrom));
                id
            };
            bond_type_ids.push(tid);
        }

        angle_type_ids.reserve(ff.angles.len());
        for a in &ff.angles {
            let k_lmp = 0.5 * a.k_ev;
            let theta0_deg = a.cos_theta0.clamp(-1.0, 1.0).acos().to_degrees();
            let key = (
                (k_lmp * 1_000.0).round() as i64,
                (theta0_deg * 1_000.0).round() as i64,
            );
            let tid = if let Some(&(id, _, _)) = angle_type_lookup.get(&key) {
                id
            } else {
                let id = angle_types.len() + 1;
                angle_type_lookup.insert(key, (id, k_lmp, theta0_deg));
                angle_types.push((id, k_lmp, theta0_deg));
                id
            };
            angle_type_ids.push(tid);
        }
    }

    let mut data = String::with_capacity(assembly.atoms.len() * 64 + 1024);
    let _ = writeln!(data, "# Generated by eutactic ({})", assembly.name);
    let _ = writeln!(data);
    let _ = writeln!(data, "{} atoms", assembly.atoms.len());
    if let Some(ref ff) = topo {
        if !ff.bonds.is_empty() {
            let _ = writeln!(data, "{} bonds", ff.bonds.len());
        }
        if !ff.angles.is_empty() {
            let _ = writeln!(data, "{} angles", ff.angles.len());
        }
    }
    let _ = writeln!(data, "{} atom types", species_order.len());
    if !bond_types.is_empty() {
        let _ = writeln!(data, "{} bond types", bond_types.len());
    }
    if !angle_types.is_empty() {
        let _ = writeln!(data, "{} angle types", angle_types.len());
    }
    let _ = writeln!(data);
    let _ = writeln!(data, "{:.6} {:.6} xlo xhi", lo.x, hi.x);
    let _ = writeln!(data, "{:.6} {:.6} ylo yhi", lo.y, hi.y);
    let _ = writeln!(data, "{:.6} {:.6} zlo zhi", lo.z, hi.z);
    let _ = writeln!(data);
    let _ = writeln!(data, "Masses");
    let _ = writeln!(data);
    for (idx, elem) in species_order.iter().enumerate() {
        let _ = writeln!(
            data,
            "{} {:.6} # {}",
            idx + 1,
            elem.mass_amu(),
            elem.symbol()
        );
    }

    if is_molecular {
        let _ = writeln!(data);
        let _ = writeln!(data, "Pair Coeffs # lj/cut");
        let _ = writeln!(data);
        for (idx, elem) in species_order.iter().enumerate() {
            let (sigma, eps) = lj_params_for_element(*elem);
            let _ = writeln!(
                data,
                "{} {:.6} {:.6} # {} (eV, A)",
                idx + 1,
                eps,
                sigma,
                elem.symbol()
            );
        }

        if !bond_types.is_empty() {
            let _ = writeln!(data);
            let _ = writeln!(data, "Bond Coeffs # harmonic");
            let _ = writeln!(data);
            for &(tid, k_lmp, r0) in &bond_types {
                let _ = writeln!(data, "{tid} {k_lmp:.6} {r0:.6}");
            }
        }

        if !angle_types.is_empty() {
            let _ = writeln!(data);
            let _ = writeln!(data, "Angle Coeffs # cosine/squared");
            let _ = writeln!(data);
            for &(tid, k_lmp, theta0_deg) in &angle_types {
                let _ = writeln!(data, "{tid} {k_lmp:.6} {theta0_deg:.4}");
            }
        }
    }

    let _ = writeln!(data);
    if is_molecular {
        let _ = writeln!(data, "Atoms # molecular");
    } else {
        let _ = writeln!(data, "Atoms # atomic");
    }
    let _ = writeln!(data);

    let mut frozen_ids: Vec<usize> = Vec::new();
    for (idx, (atom, pos)) in assembly.atoms.iter().zip(positions.iter()).enumerate() {
        let lmp_id = idx + 1;
        let type_id = species_map.get(&atom.element).copied().unwrap_or(1);
        if is_molecular {
            let mol_id = usize::from(atom.part_id) + 1;
            let _ = writeln!(
                data,
                "{} {} {} {:.6} {:.6} {:.6}",
                lmp_id, mol_id, type_id, pos.x, pos.y, pos.z
            );
        } else {
            let _ = writeln!(
                data,
                "{} {} {:.6} {:.6} {:.6}",
                lmp_id, type_id, pos.x, pos.y, pos.z
            );
        }
        if atom.flags.contains(AtomFlags::FROZEN) {
            frozen_ids.push(lmp_id);
        }
    }

    if let Some(ref ff) = topo {
        if !ff.bonds.is_empty() {
            let _ = writeln!(data);
            let _ = writeln!(data, "Bonds");
            let _ = writeln!(data);
            for (idx, (b, &tid)) in ff.bonds.iter().zip(bond_type_ids.iter()).enumerate() {
                let _ = writeln!(data, "{} {} {} {}", idx + 1, tid, b.i + 1, b.j + 1);
            }
        }
        if !ff.angles.is_empty() {
            let _ = writeln!(data);
            let _ = writeln!(data, "Angles");
            let _ = writeln!(data);
            for (idx, (a, &tid)) in ff.angles.iter().zip(angle_type_ids.iter()).enumerate() {
                let _ = writeln!(
                    data,
                    "{} {} {} {} {}",
                    idx + 1,
                    tid,
                    a.i + 1,
                    a.j + 1,
                    a.k + 1
                );
            }
        }
    }

    let mut script = String::with_capacity(2048);
    let _ = writeln!(script, "# LAMMPS input deck generated by eutactic");
    let _ = writeln!(script, "# Assembly: {}", assembly.name);
    let _ = writeln!(script, "units           metal");
    let _ = writeln!(script, "dimension       3");
    let _ = writeln!(script, "boundary        f f f");
    if is_molecular {
        let _ = writeln!(script, "atom_style      molecular");
        let _ = writeln!(script);
        let _ = writeln!(
            script,
            "# Self-contained UFF/MM3-class bonded topology (swap in external ND2/PCFF/OpenMM"
        );
        let _ = writeln!(
            script,
            "# bond_style table / angle_style table / pair_style table without rebuilding topology)."
        );
        let _ = writeln!(script, "{}", opts.potential.pair_style_line());
        let _ = writeln!(script, "pair_modify     mix arithmetic");
        if !bond_types.is_empty() {
            let _ = writeln!(script, "bond_style      harmonic");
        }
        if !angle_types.is_empty() {
            let _ = writeln!(script, "angle_style     cosine/squared");
        }
        let _ = writeln!(script, "special_bonds   lj 0.0 0.0 0.5");
        let _ = writeln!(script);
        let _ = writeln!(script, "read_data       atoms.data");
    } else {
        let pot_path = match &opts.potential_dir {
            Some(dir) if !dir.trim().is_empty() => {
                format!(
                    "{}/{}",
                    dir.trim_end_matches('/'),
                    opts.potential.potential_filename()
                )
            }
            _ => opts.potential.potential_filename().to_string(),
        };
        let species_syms: String = species_order
            .iter()
            .map(|e| e.symbol())
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(script, "atom_style      atomic");
        let _ = writeln!(script);
        let _ = writeln!(script, "read_data       atoms.data");
        let _ = writeln!(script);
        let _ = writeln!(script, "{}", opts.potential.pair_style_line());
        let _ = writeln!(script, "pair_coeff      * * {} {}", pot_path, species_syms);
    }
    let _ = writeln!(script);
    let _ = writeln!(script, "neighbor        2.0 bin");
    let _ = writeln!(script, "neigh_modify    every 1 delay 0 check yes");
    let _ = writeln!(script);

    if !frozen_ids.is_empty() {
        // Emit compact contiguous ranges (`a:b`) so group commands stay short even for large anchors.
        let mut ranges: Vec<String> = Vec::new();
        let mut idx = 0usize;
        while idx < frozen_ids.len() {
            let start = frozen_ids.get(idx).copied().unwrap_or(1);
            let mut end = start;
            while idx + 1 < frozen_ids.len() && frozen_ids.get(idx + 1).copied() == Some(end + 1) {
                idx += 1;
                end += 1;
            }
            if start == end {
                ranges.push(format!("{start}"));
            } else {
                ranges.push(format!("{start}:{end}"));
            }
            idx += 1;
        }
        let _ = writeln!(script, "group           frozen id {}", ranges.join(" "));
        let _ = writeln!(script, "group           mobile subtract all frozen");
        let _ = writeln!(script, "fix             pin frozen setforce 0.0 0.0 0.0");
        let _ = writeln!(script);
    } else {
        let _ = writeln!(script, "group           mobile union all");
        let _ = writeln!(script);
    }

    let _ = writeln!(script, "thermo          100");
    let _ = writeln!(script, "thermo_style    custom step temp pe ke etotal");
    let _ = writeln!(script);
    let _ = writeln!(script, "# 1. Energy minimization");
    let _ = writeln!(script, "min_style       cg");
    let _ = writeln!(script, "minimize        1.0e-6 1.0e-8 500 5000");
    let _ = writeln!(script, "reset_timestep  0");
    let _ = writeln!(script);

    if opts.dump_every > 0 {
        let _ = writeln!(
            script,
            "dump            traj all custom {} dump.lammpstrj id type x y z",
            opts.dump_every
        );
        let _ = writeln!(script, "dump_modify     traj sort id");
        let _ = writeln!(script);
    }

    let _ = writeln!(script, "timestep        {:.6}", opts.timestep_ps);
    let _ = writeln!(
        script,
        "velocity        mobile create {:.2} 424242 mom yes rot no dist gaussian",
        opts.temperature_k
    );
    let _ = writeln!(script);

    if opts.nvt_steps > 0 {
        let tdamp = (opts.timestep_ps * 100.0).max(0.02);
        let _ = writeln!(script, "# 2. NVT thermal equilibration");
        let _ = writeln!(
            script,
            "fix             eq mobile nvt temp {:.2} {:.2} {:.4}",
            opts.temperature_k, opts.temperature_k, tdamp
        );
        let _ = writeln!(script, "run             {}", opts.nvt_steps);
        let _ = writeln!(script, "unfix           eq");
        let _ = writeln!(script);
    }

    if opts.nve_steps > 0 {
        let _ = writeln!(script, "# 3. NVE energy-conservation verification");
        let _ = writeln!(script, "fix             prod mobile nve");
        let _ = writeln!(script, "run             {}", opts.nve_steps);
        let _ = writeln!(script, "unfix           prod");
    }

    Ok(LammpsDeck {
        data_file: data,
        input_script: script,
        species_order,
    })
}

/// Writes `atoms.data` and `in.lmp` into `dir` (creating the directory if needed).
pub fn write_lammps_deck(deck: &LammpsDeck, dir: &Path) -> Result<(), PhysError> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("atoms.data"), &deck.data_file)?;
    std::fs::write(dir.join("in.lmp"), &deck.input_script)?;
    Ok(())
}

/// One parsed thermo row from a LAMMPS stdout/log file.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermoSample {
    /// Simulation timestep.
    pub step: u64,
    /// Instantaneous temperature in Kelvin.
    pub temp_k: f64,
    /// Potential energy in eV.
    pub pe_ev: f64,
    /// Kinetic energy in eV.
    pub ke_ev: f64,
    /// Total energy in eV.
    pub etotal_ev: f64,
}

/// Parses `step temp pe ke etotal` rows from LAMMPS thermo output.
#[must_use]
pub fn parse_thermo_log(log: &str) -> Vec<ThermoSample> {
    let mut out = Vec::new();
    let mut in_table = false;
    for line in log.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Step") && trimmed.contains("TotEng") {
            in_table = true;
            continue;
        }
        if in_table {
            if trimmed.starts_with("Loop time") || trimmed.is_empty() {
                in_table = false;
                continue;
            }
            let mut cols = trimmed.split_whitespace();
            let (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)) = (
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
            ) else {
                continue;
            };
            if let (Ok(step), Ok(temp_k), Ok(pe_ev), Ok(ke_ev), Ok(etotal_ev)) = (
                s0.parse::<u64>(),
                s1.parse::<f64>(),
                s2.parse::<f64>(),
                s3.parse::<f64>(),
                s4.parse::<f64>(),
            ) {
                out.push(ThermoSample {
                    step,
                    temp_k,
                    pe_ev,
                    ke_ev,
                    etotal_ev,
                });
            }
        }
    }
    out
}

fn validate_element_for_potential(
    elem: Element,
    potential: LammpsPotential,
) -> Result<(), PhysError> {
    let ok = match potential {
        LammpsPotential::Airebo | LammpsPotential::AireboMorse => {
            matches!(elem, Element::C | Element::H)
        }
        LammpsPotential::Tersoff => matches!(elem, Element::C | Element::Si),
        LammpsPotential::BondedMolecular => true,
    };
    if ok {
        Ok(())
    } else {
        Err(PhysError::UnsupportedElement {
            element: elem.display_name(),
            potential: potential.display_name(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use eutactic_core::{Atom, BondOrder, Hybridization, PartMeta};

    use super::*;

    #[test]
    fn bonded_molecular_deck_emits_explicit_bonds_angles_and_heteroatoms() {
        let mut asm = Assembly::new("Heteroatomic Test Fragment");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Fragment".to_string(),
            material_summary: "C/O/S/Si/N/F/H".to_string(),
            visible: true,
            frozen: false,
        });
        let elems = [
            (Element::C, [0.0, 0.0, 0.0]),
            (Element::O, [1.42, 0.0, 0.0]),
            (Element::H, [1.80, 0.88, 0.0]),
            (Element::S, [-1.81, 0.0, 0.0]),
            (Element::Si, [0.0, 1.89, 0.0]),
            (Element::N, [0.0, -1.47, 0.0]),
            (Element::F, [0.0, 0.0, 1.35]),
        ];
        for (idx, (el, pos)) in elems.into_iter().enumerate() {
            asm.atoms.push(Atom::new(
                pos,
                el,
                Hybridization::Sp3,
                0,
                u32::try_from(idx + 1).expect("idx"),
            ));
        }
        // Connect O, S, Si, N, F to C(0), and H(2) to O(1).
        for nb in [1usize, 3, 4, 5, 6] {
            asm.atoms[0].add_bond(nb, BondOrder::Single);
            asm.atoms[nb].add_bond(0, BondOrder::Single);
        }
        asm.atoms[1].add_bond(2, BondOrder::Single);
        asm.atoms[2].add_bond(1, BondOrder::Single);

        let deck = export_lammps_deck(
            &asm,
            &LammpsExportOptions {
                potential: LammpsPotential::BondedMolecular,
                ..LammpsExportOptions::default()
            },
        )
        .expect("bonded molecular export");

        assert_eq!(deck.species_order.len(), 7);
        assert!(deck.input_script.contains("atom_style      molecular"));
        assert!(deck.input_script.contains("bond_style      harmonic"));
        assert!(deck.input_script.contains("angle_style     cosine/squared"));
        assert!(deck.input_script.contains("special_bonds   lj 0.0 0.0 0.5"));
        assert!(deck.data_file.contains("7 atoms"));
        assert!(deck.data_file.contains("6 bonds"));
        assert!(deck.data_file.contains("Atoms # molecular"));
        assert!(deck.data_file.contains("Bond Coeffs # harmonic"));
        assert!(deck.data_file.contains("Angle Coeffs # cosine/squared"));
        assert!(deck.data_file.contains("Bonds\n"));
        assert!(deck.data_file.contains("Angles\n"));
    }
}

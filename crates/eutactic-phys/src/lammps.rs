//! LAMMPS data/input deck generation (with zero-allocation multi-million-atom streaming)
//! and thermo log parsing for ground-truth MD verification.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufWriter, Write as IoWrite};
use std::path::Path;

use eutactic_core::{Aabb, Assembly, AtomFlags, Element, KinematicMate, RigidTransform};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::forcefield::{
    TopologyCounts, for_each_angle, for_each_bond, for_each_dihedral, lj_params_for_element,
};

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
    /// Reactive Force Field (`ffield.reax`, `units real`, `atom_style charge` + QEq for heteroatomic C/H/O/N/Si/F/S).
    Reaxff,
    /// Machine-Learned Interatomic Potential (`pair_style mace`, DFT-class neural potential for any element).
    MlipMace,
}

impl LammpsPotential {
    /// Ordered list of all supported LAMMPS potentials for UI selectors.
    pub const ALL: [Self; 6] = [
        Self::Airebo,
        Self::AireboMorse,
        Self::Tersoff,
        Self::BondedMolecular,
        Self::Reaxff,
        Self::MlipMace,
    ];

    /// Plain-language display name for the Export dialog.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Airebo => "AIREBO (Hydrocarbons & Diamondoid)",
            Self::AireboMorse => "AIREBO-M (High-Pressure Diamondoid)",
            Self::Tersoff => "Tersoff (Silicon & Carbon Covalent)",
            Self::BondedMolecular => "Bonded Molecular Topology (ND2 / PCFF / UFF)",
            Self::Reaxff => "ReaxFF (Heteroatomic Reactive C/H/O/N/Si/F/S)",
            Self::MlipMace => "MLIP / MACE-MP (DFT-Class Neural Potential)",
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
            Self::Reaxff => "ffield.reax",
            Self::MlipMace => "mace-mp-0b3-medium.model-lammps.pt",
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
            Self::Reaxff => "pair_style      reaxff NULL safezone 3.0 mincap 150",
            Self::MlipMace => "pair_style      mace no_domain_decomposition",
        }
    }

    /// LAMMPS unit system (`real` for ReaxFF; `metal` for all others).
    #[must_use]
    pub const fn units_name(self) -> &'static str {
        match self {
            Self::Reaxff => "real",
            _ => "metal",
        }
    }
}

const fn default_true() -> bool {
    true
}

const fn default_actuation_period_ps() -> f64 {
    50.0
}

/// Configuration for exporting a runnable LAMMPS deck.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LammpsExportOptions {
    /// Interatomic potential style.
    pub potential: LammpsPotential,
    /// Target equilibration temperature in Kelvin (default `300.0`).
    pub temperature_k: f64,
    /// Integration timestep in picoseconds (`metal` units; automatically converted to fs for `Reaxff`; default `0.00025` = `0.25 fs`).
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
    /// Emit per-part named LAMMPS `group` definitions, per-part COM/force computes, and mate drive templates (default `true`).
    #[serde(default = "default_true")]
    pub include_part_groups: bool,
    /// Optional driven-machine actuation run steps following NVE (`0` emits documented ready-to-enable drive templates only).
    #[serde(default)]
    pub actuation_steps: usize,
    /// Rotation period (picoseconds per full revolution) for driven revolute/helical mates (default `50.0 ps`).
    #[serde(default = "default_actuation_period_ps")]
    pub actuation_period_ps: f64,
    /// Also emit a binary CHARMM/NAMD `.dcd` trajectory dump alongside `dump.lammpstrj` (requires LAMMPS `EXTRA-DUMP`).
    #[serde(default)]
    pub dump_dcd: bool,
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
            include_part_groups: true,
            actuation_steps: 0,
            actuation_period_ps: default_actuation_period_ps(),
            dump_dcd: false,
        }
    }
}

/// Rendered LAMMPS `atoms.data` and `in.lmp` text pair (in-memory, ideal for small/medium
/// assemblies and `wasm32` downloads; prefer [`write_lammps_deck_streaming`] for 1M+ atoms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LammpsDeck {
    /// Contents of `atoms.data`.
    pub data_file: String,
    /// Contents of `in.lmp`.
    pub input_script: String,
    /// Ordered chemical elements mapped to LAMMPS atom types `1..=K`.
    pub species_order: Vec<Element>,
}

/// Summary metrics returned by [`write_lammps_deck_streaming`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LammpsWriteReport {
    /// Number of exported atoms.
    pub atoms: usize,
    /// Number of exported covalent bonds (`0` for reactive atomic decks).
    pub bonds: usize,
    /// Number of exported covalent angles (`0` for reactive atomic decks).
    pub angles: usize,
    /// Number of exported proper covalent dihedrals (`0` for reactive atomic decks).
    pub dihedrals: usize,
    /// Ordered chemical elements mapped to LAMMPS atom types `1..=K`.
    pub species_order: Vec<Element>,
    /// Total bytes written to `atoms.data`.
    pub data_bytes: u64,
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

/// Computes a compact per-part rigid transform table (`O(parts)` memory) so streaming
/// multi-million-atom exporters never need to allocate a `Vec<DVec3>` copy of all coordinates.
pub(crate) fn part_transforms_for_assembly(assembly: &Assembly) -> Vec<RigidTransform> {
    let max_part = assembly
        .parts
        .iter()
        .map(|p| usize::from(p.id))
        .chain(assembly.atoms.iter().map(|a| usize::from(a.part_id)))
        .max()
        .unwrap_or(0);
    let mut transforms = vec![RigidTransform::IDENTITY; max_part + 1];
    for mate in &assembly.mates {
        let pid = usize::from(mate.part_id());
        if let Some(slot) = transforms.get_mut(pid) {
            *slot = mate.rigid_transform();
        }
    }
    transforms
}

/// Computes the posed bounding box of `assembly` in `O(N)` with zero heap allocation.
pub(crate) fn posed_bounds_streaming(
    assembly: &Assembly,
    transforms: &[RigidTransform],
) -> Option<Aabb> {
    if assembly.atoms.is_empty() {
        return None;
    }
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for atom in &assembly.atoms {
        let tf = transforms
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(RigidTransform::IDENTITY);
        let p = tf.rotation * atom.position() + tf.translation;
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    Some(Aabb {
        min: min_p,
        max: max_p,
    })
}

struct MolecularTypeTables {
    counts: TopologyCounts,
    bond_lookup: BTreeMap<(i64, i64), usize>,
    bond_types: Vec<(usize, f64, f64)>,
    angle_lookup: BTreeMap<(i64, i64), usize>,
    angle_types: Vec<(usize, f64, f64)>,
    dihedral_lookup: BTreeMap<(i64, i8, u8), usize>,
    dihedral_types: Vec<(usize, f64, i8, u8)>,
}

impl MolecularTypeTables {
    fn build(assembly: &Assembly) -> Self {
        let mut counts = TopologyCounts {
            atoms: assembly.atoms.len(),
            ..TopologyCounts::default()
        };
        let mut bond_lookup: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        let mut bond_types: Vec<(usize, f64, f64)> = Vec::new();
        let mut angle_lookup: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        let mut angle_types: Vec<(usize, f64, f64)> = Vec::new();
        let mut dihedral_lookup: BTreeMap<(i64, i8, u8), usize> = BTreeMap::new();
        let mut dihedral_types: Vec<(usize, f64, i8, u8)> = Vec::new();

        let _ = for_each_bond::<()>(assembly, |b| {
            counts.bonds += 1;
            let k_lmp = 0.5 * b.k_ev_per_a2;
            let key = bond_type_key(k_lmp, b.r0_angstrom);
            bond_lookup.entry(key).or_insert_with(|| {
                let id = bond_types.len() + 1;
                bond_types.push((id, k_lmp, b.r0_angstrom));
                id
            });
            Ok(())
        });

        let _ = for_each_angle::<()>(assembly, |a| {
            counts.angles += 1;
            let k_lmp = 0.5 * a.k_ev;
            let theta0_deg = a.cos_theta0.clamp(-1.0, 1.0).acos().to_degrees();
            let key = angle_type_key(k_lmp, theta0_deg);
            angle_lookup.entry(key).or_insert_with(|| {
                let id = angle_types.len() + 1;
                angle_types.push((id, k_lmp, theta0_deg));
                id
            });
            Ok(())
        });

        let _ = for_each_dihedral::<()>(assembly, |d| {
            counts.dihedrals += 1;
            let key = dihedral_type_key(d.k_ev, d.d_sign, d.multiplicity);
            dihedral_lookup.entry(key).or_insert_with(|| {
                let id = dihedral_types.len() + 1;
                dihedral_types.push((id, d.k_ev, d.d_sign, d.multiplicity));
                id
            });
            Ok(())
        });

        Self {
            counts,
            bond_lookup,
            bond_types,
            angle_lookup,
            angle_types,
            dihedral_lookup,
            dihedral_types,
        }
    }
}

fn bond_type_key(k_lmp: f64, r0: f64) -> (i64, i64) {
    (
        (k_lmp * 1_000.0).round() as i64,
        (r0 * 10_000.0).round() as i64,
    )
}

fn angle_type_key(k_lmp: f64, theta0_deg: f64) -> (i64, i64) {
    (
        (k_lmp * 1_000.0).round() as i64,
        (theta0_deg * 1_000.0).round() as i64,
    )
}

fn dihedral_type_key(k_ev: f64, d_sign: i8, mult: u8) -> (i64, i8, u8) {
    ((k_ev * 100_000.0).round() as i64, d_sign, mult)
}

struct CountingWriter<W> {
    inner: W,
    bytes: u64,
}

impl<W: IoWrite> IoWrite for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes = self.bytes.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Streams a LAMMPS `atoms.data` file directly into `writer` using constant `O(1)` extra RAM
/// (safe for 6.4M+ atom mechanisms) and returns the companion `in.lmp` script plus exact counts.
fn write_lammps_data_and_script<W: IoWrite>(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
    writer: W,
) -> Result<(String, LammpsWriteReport), PhysError> {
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

    let transforms = part_transforms_for_assembly(assembly);
    let bounds = posed_bounds_streaming(assembly, &transforms).ok_or(PhysError::EmptyAssembly)?;
    let pad = opts.box_padding_angstrom.max(4.0);
    let lo = bounds.min - DVec3::splat(pad);
    let hi = bounds.max + DVec3::splat(pad);

    let is_molecular = opts.potential == LammpsPotential::BondedMolecular;
    let is_charge = opts.potential == LammpsPotential::Reaxff;
    let mol_tables = is_molecular.then(|| MolecularTypeTables::build(assembly));

    let mut out = CountingWriter {
        inner: writer,
        bytes: 0,
    };

    writeln!(out, "# Generated by eutactic ({})", assembly.name)?;
    writeln!(out)?;
    writeln!(out, "{} atoms", assembly.atoms.len())?;
    if let Some(ref mt) = mol_tables {
        if mt.counts.bonds > 0 {
            writeln!(out, "{} bonds", mt.counts.bonds)?;
        }
        if mt.counts.angles > 0 {
            writeln!(out, "{} angles", mt.counts.angles)?;
        }
        if mt.counts.dihedrals > 0 {
            writeln!(out, "{} dihedrals", mt.counts.dihedrals)?;
        }
    }
    writeln!(out, "{} atom types", species_order.len())?;
    if let Some(ref mt) = mol_tables {
        if !mt.bond_types.is_empty() {
            writeln!(out, "{} bond types", mt.bond_types.len())?;
        }
        if !mt.angle_types.is_empty() {
            writeln!(out, "{} angle types", mt.angle_types.len())?;
        }
        if !mt.dihedral_types.is_empty() {
            writeln!(out, "{} dihedral types", mt.dihedral_types.len())?;
        }
    }
    writeln!(out)?;
    writeln!(out, "{:.6} {:.6} xlo xhi", lo.x, hi.x)?;
    writeln!(out, "{:.6} {:.6} ylo yhi", lo.y, hi.y)?;
    writeln!(out, "{:.6} {:.6} zlo zhi", lo.z, hi.z)?;
    writeln!(out)?;
    writeln!(out, "Masses")?;
    writeln!(out)?;
    for (idx, elem) in species_order.iter().enumerate() {
        writeln!(
            out,
            "{} {:.6} # {}",
            idx + 1,
            elem.mass_amu(),
            elem.symbol()
        )?;
    }

    if let Some(ref mt) = mol_tables {
        writeln!(out)?;
        writeln!(out, "Pair Coeffs # lj/cut")?;
        writeln!(out)?;
        for (idx, elem) in species_order.iter().enumerate() {
            let (sigma, eps) = lj_params_for_element(*elem);
            writeln!(
                out,
                "{} {:.6} {:.6} # {} (eV, A)",
                idx + 1,
                eps,
                sigma,
                elem.symbol()
            )?;
        }

        if !mt.bond_types.is_empty() {
            writeln!(out)?;
            writeln!(out, "Bond Coeffs # harmonic")?;
            writeln!(out)?;
            for &(tid, k_lmp, r0) in &mt.bond_types {
                writeln!(out, "{tid} {k_lmp:.6} {r0:.6}")?;
            }
        }

        if !mt.angle_types.is_empty() {
            writeln!(out)?;
            writeln!(out, "Angle Coeffs # cosine/squared")?;
            writeln!(out)?;
            for &(tid, k_lmp, theta0_deg) in &mt.angle_types {
                writeln!(out, "{tid} {k_lmp:.6} {theta0_deg:.4}")?;
            }
        }

        if !mt.dihedral_types.is_empty() {
            writeln!(out)?;
            writeln!(out, "Dihedral Coeffs # harmonic")?;
            writeln!(out)?;
            for &(tid, k_ev, d_sign, mult) in &mt.dihedral_types {
                writeln!(out, "{tid} {k_ev:.6} {d_sign} {mult}")?;
            }
        }
    }

    writeln!(out)?;
    if is_molecular {
        writeln!(out, "Atoms # molecular")?;
    } else if is_charge {
        writeln!(out, "Atoms # charge")?;
    } else {
        writeln!(out, "Atoms # atomic")?;
    }
    writeln!(out)?;

    // Track frozen and per-part ID ranges inline with O(contiguous-ranges) memory rather than O(N).
    let mut frozen_ranges: Vec<(usize, usize)> = Vec::new();
    let mut part_ranges: BTreeMap<u16, Vec<(usize, usize)>> = BTreeMap::new();
    for (idx, atom) in assembly.atoms.iter().enumerate() {
        let lmp_id = idx + 1;
        let type_id = species_map.get(&atom.element).copied().unwrap_or(1);
        let tf = transforms
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(RigidTransform::IDENTITY);
        let pos = tf.rotation * atom.position() + tf.translation;
        if is_molecular {
            let mol_id = usize::from(atom.part_id) + 1;
            writeln!(
                out,
                "{} {} {} {:.6} {:.6} {:.6}",
                lmp_id, mol_id, type_id, pos.x, pos.y, pos.z
            )?;
        } else if is_charge {
            writeln!(
                out,
                "{} {} 0.000000 {:.6} {:.6} {:.6}",
                lmp_id, type_id, pos.x, pos.y, pos.z
            )?;
        } else {
            writeln!(
                out,
                "{} {} {:.6} {:.6} {:.6}",
                lmp_id, type_id, pos.x, pos.y, pos.z
            )?;
        }
        if atom.flags.contains(AtomFlags::FROZEN) {
            push_id_range(&mut frozen_ranges, lmp_id);
        }
        if opts.include_part_groups {
            push_id_range(part_ranges.entry(atom.part_id).or_default(), lmp_id);
        }
    }

    if let Some(ref mt) = mol_tables {
        if mt.counts.bonds > 0 {
            writeln!(out)?;
            writeln!(out, "Bonds")?;
            writeln!(out)?;
            let mut b_idx = 0usize;
            for_each_bond(assembly, |b| -> Result<(), std::io::Error> {
                b_idx += 1;
                let tid = mt
                    .bond_lookup
                    .get(&bond_type_key(0.5 * b.k_ev_per_a2, b.r0_angstrom))
                    .copied()
                    .unwrap_or(1);
                writeln!(out, "{} {} {} {}", b_idx, tid, b.i + 1, b.j + 1)
            })?;
        }
        if mt.counts.angles > 0 {
            writeln!(out)?;
            writeln!(out, "Angles")?;
            writeln!(out)?;
            let mut a_idx = 0usize;
            for_each_angle(assembly, |a| -> Result<(), std::io::Error> {
                a_idx += 1;
                let theta0_deg = a.cos_theta0.clamp(-1.0, 1.0).acos().to_degrees();
                let tid = mt
                    .angle_lookup
                    .get(&angle_type_key(0.5 * a.k_ev, theta0_deg))
                    .copied()
                    .unwrap_or(1);
                writeln!(out, "{} {} {} {} {}", a_idx, tid, a.i + 1, a.j + 1, a.k + 1)
            })?;
        }
        if mt.counts.dihedrals > 0 {
            writeln!(out)?;
            writeln!(out, "Dihedrals")?;
            writeln!(out)?;
            let mut d_idx = 0usize;
            for_each_dihedral(assembly, |d| -> Result<(), std::io::Error> {
                d_idx += 1;
                let tid = mt
                    .dihedral_lookup
                    .get(&dihedral_type_key(d.k_ev, d.d_sign, d.multiplicity))
                    .copied()
                    .unwrap_or(1);
                writeln!(
                    out,
                    "{} {} {} {} {} {}",
                    d_idx,
                    tid,
                    d.i + 1,
                    d.j + 1,
                    d.k + 1,
                    d.l + 1
                )
            })?;
        }
    }
    out.flush()?;

    let mut script = String::with_capacity(4096);
    let _ = writeln!(script, "# LAMMPS input deck generated by eutactic");
    let _ = writeln!(script, "# Assembly: {}", assembly.name);
    let _ = writeln!(script, "units           {}", opts.potential.units_name());
    let _ = writeln!(script, "dimension       3");
    let _ = writeln!(script, "boundary        s s s");
    if let Some(ref mt) = mol_tables {
        let _ = writeln!(script, "atom_style      molecular");
        let _ = writeln!(script);
        let _ = writeln!(
            script,
            "# Self-contained UFF/MM3-class bonded topology (Bonds + Angles + Dihedrals;"
        );
        let _ = writeln!(
            script,
            "# swap in external ND2/PCFF/OpenMM tables without rebuilding the covalent graph)."
        );
        let _ = writeln!(script, "{}", opts.potential.pair_style_line());
        let _ = writeln!(script, "pair_modify     mix arithmetic");
        if !mt.bond_types.is_empty() {
            let _ = writeln!(script, "bond_style      harmonic");
        }
        if !mt.angle_types.is_empty() {
            let _ = writeln!(script, "angle_style     cosine/squared");
        }
        if !mt.dihedral_types.is_empty() {
            let _ = writeln!(script, "dihedral_style  harmonic");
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
        if is_charge {
            let _ = writeln!(script, "atom_style      charge");
        } else {
            let _ = writeln!(script, "atom_style      atomic");
        }
        let _ = writeln!(script);
        let _ = writeln!(script, "read_data       atoms.data");
        let _ = writeln!(script);
        let _ = writeln!(script, "{}", opts.potential.pair_style_line());
        let _ = writeln!(script, "pair_coeff      * * {} {}", pot_path, species_syms);
        if is_charge {
            let _ = writeln!(
                script,
                "fix             qeq all qeq/reaxff 1 0.0 10.0 1.0e-6 reaxff"
            );
        }
    }
    let _ = writeln!(script);
    let _ = writeln!(script, "neighbor        2.0 bin");
    let _ = writeln!(script, "neigh_modify    every 1 delay 0 check yes");
    let _ = writeln!(script);

    // Per-part named LAMMPS groups (O(ranges) memory, safe for multi-million-atom mechanisms).
    let mut part_group_names: BTreeMap<u16, String> = BTreeMap::new();
    if opts.include_part_groups && !part_ranges.is_empty() {
        let _ = writeln!(script, "# Named assembly part groups");
        for (&pid, ranges) in &part_ranges {
            let meta = assembly.parts.iter().find(|p| p.id == pid);
            let display = meta.map_or("part", |p| p.name.as_str());
            let slug = sanitize_lammps_group_id(pid, display);
            let role = if meta.is_some_and(|p| p.frozen) {
                "anchor"
            } else {
                "mobile"
            };
            let _ = writeln!(script, "# Part {pid}: {display} ({role})");
            write_lammps_group_ranges(&mut script, &slug, ranges);
            part_group_names.insert(pid, slug);
        }
        let _ = writeln!(script);
    }

    if !frozen_ranges.is_empty() {
        write_lammps_group_ranges(&mut script, "frozen", &frozen_ranges);
        let _ = writeln!(script, "group           mobile subtract all frozen");
        let _ = writeln!(script, "fix             pin frozen setforce 0.0 0.0 0.0");
        let _ = writeln!(script);
    } else {
        let _ = writeln!(script, "group           mobile union all");
        let _ = writeln!(script);
    }

    // Universal per-part telemetry (COM + net force per part — valid across AIREBO, Tersoff, ReaxFF, MACE & Bonded).
    let mut extra_thermo_cols = String::new();
    if opts.include_part_groups && part_group_names.len() >= 2 {
        let _ = writeln!(
            script,
            "# Per-part mechanical telemetry (center of mass & net force)"
        );
        for (&pid, gname) in part_group_names.iter().take(4) {
            let _ = writeln!(script, "compute         com_p{pid} {gname} com");
            let _ = writeln!(
                script,
                "compute         netf_p{pid} {gname} reduce sum fx fy fz"
            );
            let _ = write!(extra_thermo_cols, " c_com_p{pid}[3] c_netf_p{pid}[3]");
        }
        let _ = writeln!(script);
    }

    let _ = writeln!(script, "thermo          100");
    let _ = writeln!(
        script,
        "thermo_style    custom step temp pe ke etotal{extra_thermo_cols}"
    );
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
        if opts.dump_dcd {
            let _ = writeln!(
                script,
                "dump            dcd_traj all dcd {} trajectory.dcd",
                opts.dump_every
            );
        }
        let _ = writeln!(script);
    }

    let dt_units = if is_charge {
        // `units real` expects femtoseconds (`1 ps = 1000 fs`).
        opts.timestep_ps * 1000.0
    } else {
        opts.timestep_ps
    };
    let tdamp = if is_charge {
        (dt_units * 100.0).max(20.0)
    } else {
        (dt_units * 100.0).max(0.02)
    };
    let _ = writeln!(script, "timestep        {:.6}", dt_units);
    let _ = writeln!(
        script,
        "velocity        mobile create {:.2} 424242 mom yes rot no dist gaussian",
        opts.temperature_k
    );
    let _ = writeln!(script);

    if opts.nvt_steps > 0 {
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
        let _ = writeln!(script);
    }

    // 4. Kinematic mate actuation stage (emitted from primary non-follower authored mates).
    // Mates listed as `follower_mate_idx` in `assembly.mate_couplings` remain in `free_mobile`
    // so meshing followers are spun purely by real interatomic contact forces.
    if opts.include_part_groups && !assembly.mates.is_empty() {
        let follower_indices: Vec<usize> = assembly
            .mate_couplings
            .iter()
            .map(|c| c.follower_mate_idx)
            .collect();
        let driven_mates: Vec<&KinematicMate> = assembly
            .mates
            .iter()
            .enumerate()
            .filter(|(idx, m)| {
                !matches!(m, KinematicMate::Fixed { .. }) && !follower_indices.contains(idx)
            })
            .map(|(_, m)| m)
            .collect();
        if !driven_mates.is_empty() {
            let active = opts.actuation_steps > 0;
            let pfx = if active { "" } else { "# " };
            let _ = writeln!(
                script,
                "# 4. Authored kinematic mate actuation{}",
                if active {
                    ""
                } else {
                    " (uncomment or export with actuation_steps > 0 to drive)"
                }
            );
            let mut driven_groups: Vec<String> = Vec::new();
            let period_ps = opts.actuation_period_ps.max(1.0);
            for (idx, mate) in driven_mates.iter().enumerate() {
                let pid = mate.part_id();
                let Some(gname) = part_group_names.get(&pid) else {
                    continue;
                };
                if !driven_groups.contains(gname) {
                    driven_groups.push(gname.clone());
                }
                match mate {
                    KinematicMate::Revolute {
                        name,
                        axis_origin,
                        axis_dir,
                        ..
                    } => {
                        let d = axis_dir.normalize_or(DVec3::Z);
                        let period = if is_charge {
                            period_ps * 1_000.0
                        } else {
                            period_ps
                        };
                        let _ = writeln!(
                            script,
                            "# Revolute mate '{name}' (1 rev / {period_ps:.1} ps)"
                        );
                        let _ = writeln!(
                            script,
                            "{pfx}fix             drive_{idx} {gname} move rotate {:.4} {:.4} {:.4} {:.6} {:.6} {:.6} {:.3}",
                            axis_origin.x, axis_origin.y, axis_origin.z, d.x, d.y, d.z, period
                        );
                    }
                    KinematicMate::Prismatic { name, axis_dir, .. } => {
                        let d = axis_dir.normalize_or(DVec3::Z);
                        // 0.5 Å/ps (= 50 m/s gentle nanomechanical stroke)
                        let speed = if is_charge { 0.0005 } else { 0.5 };
                        let v = d * speed;
                        let _ = writeln!(script, "# Prismatic mate '{name}' (0.5 A/ps stroke)");
                        let _ = writeln!(
                            script,
                            "{pfx}fix             drive_{idx} {gname} move linear {:.6} {:.6} {:.6}",
                            v.x, v.y, v.z
                        );
                    }
                    KinematicMate::Helical {
                        name,
                        axis_origin,
                        axis_dir,
                        pitch_angstrom,
                        ..
                    } => {
                        let d = axis_dir.normalize_or(DVec3::Z);
                        let period = if is_charge {
                            period_ps * 1_000.0
                        } else {
                            period_ps
                        };
                        let _ = writeln!(
                            script,
                            "# Helical mate '{name}' (pitch {pitch_angstrom:.2} A/rev)"
                        );
                        let _ = writeln!(
                            script,
                            "{pfx}fix             drive_{idx} {gname} move rotate {:.4} {:.4} {:.4} {:.6} {:.6} {:.6} {:.3}",
                            axis_origin.x, axis_origin.y, axis_origin.z, d.x, d.y, d.z, period
                        );
                    }
                    KinematicMate::Fixed { .. } => {}
                }
            }
            if !driven_groups.is_empty() {
                let driven_list = driven_groups.join(" ");
                let _ = writeln!(
                    script,
                    "{pfx}group           free_mobile subtract mobile {driven_list}"
                );
                let _ = writeln!(
                    script,
                    "{pfx}fix             eq_act free_mobile nvt temp {:.2} {:.2} {:.4}",
                    opts.temperature_k, opts.temperature_k, tdamp
                );
                let run_n = if active { opts.actuation_steps } else { 1_000 };
                let _ = writeln!(script, "{pfx}run             {run_n}");
                let _ = writeln!(script, "{pfx}unfix           eq_act");
                for idx in 0..driven_mates.len() {
                    let _ = writeln!(script, "{pfx}unfix           drive_{idx}");
                }
            }
        }
    }

    let (bonds, angles, dihedrals) = mol_tables
        .map(|mt| (mt.counts.bonds, mt.counts.angles, mt.counts.dihedrals))
        .unwrap_or((0, 0, 0));

    let report = LammpsWriteReport {
        atoms: assembly.atoms.len(),
        bonds,
        angles,
        dihedrals,
        species_order,
        data_bytes: out.bytes,
    };

    Ok((script, report))
}

/// Generates a runnable LAMMPS `atoms.data` + `in.lmp` deck in memory from `assembly`.
///
/// For multi-million-atom mechanisms, prefer [`write_lammps_deck_streaming`] to stream directly
/// to disk with constant memory overhead.
pub fn export_lammps_deck(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
) -> Result<LammpsDeck, PhysError> {
    let mut buf = Vec::with_capacity(
        assembly
            .atoms
            .len()
            .saturating_mul(64)
            .min(64 * 1024 * 1024),
    );
    let (script, report) = write_lammps_data_and_script(assembly, opts, &mut buf)?;
    let data_file = String::from_utf8(buf).map_err(|e| {
        PhysError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            e.to_string(),
        ))
    })?;
    Ok(LammpsDeck {
        data_file,
        input_script: script,
        species_order: report.species_order,
    })
}

/// Streams `atoms.data` and `in.lmp` directly to `dir` through a `1 MiB` buffered writer with
/// `O(1)` extra RAM beyond `assembly` — capable of exporting 1M–10M+ atom mechanisms cleanly.
pub fn write_lammps_deck_streaming(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
    dir: &Path,
) -> Result<LammpsWriteReport, PhysError> {
    std::fs::create_dir_all(dir)?;
    let file = std::fs::File::create(dir.join("atoms.data"))?;
    let writer = BufWriter::with_capacity(1024 * 1024, file);
    let (script, report) = write_lammps_data_and_script(assembly, opts, writer)?;
    std::fs::write(dir.join("in.lmp"), script)?;
    Ok(report)
}

/// Writes an in-memory [`LammpsDeck`] (`atoms.data` and `in.lmp`) into `dir`.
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

fn push_id_range(ranges: &mut Vec<(usize, usize)>, lmp_id: usize) {
    if let Some(last) = ranges.last_mut()
        && last.1 + 1 == lmp_id
    {
        last.1 = lmp_id;
    } else {
        ranges.push((lmp_id, lmp_id));
    }
}

fn write_lammps_group_ranges(script: &mut String, group_name: &str, ranges: &[(usize, usize)]) {
    // Chunk long range lists across multiple `group <name> id ...` lines so LAMMPS
    // never hits its line-length limit even on complex multi-million-atom anchors.
    for chunk in ranges.chunks(32) {
        let mut line = format!("group           {group_name} id");
        for &(a, b) in chunk {
            if a == b {
                let _ = write!(line, " {a}");
            } else {
                let _ = write!(line, " {a}:{b}");
            }
        }
        let _ = writeln!(script, "{line}");
    }
}

fn sanitize_lammps_group_id(pid: u16, display_name: &str) -> String {
    let mut slug = String::new();
    let mut last_us = false;
    for ch in display_name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us && !slug.is_empty() {
            slug.push('_');
            last_us = true;
        }
        if slug.len() >= 18 {
            break;
        }
    }
    let trimmed = slug.trim_end_matches('_');
    if trimmed.is_empty() {
        format!("part_{pid}")
    } else {
        format!("p{pid}_{trimmed}")
    }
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
        LammpsPotential::BondedMolecular | LammpsPotential::Reaxff | LammpsPotential::MlipMace => {
            true
        }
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
        assert!(deck.input_script.contains("dihedral_style  harmonic"));
        assert!(deck.input_script.contains("special_bonds   lj 0.0 0.0 0.5"));
        assert!(deck.data_file.contains("7 atoms"));
        assert!(deck.data_file.contains("6 bonds"));
        assert!(deck.data_file.contains("4 dihedrals"));
        assert!(deck.data_file.contains("Atoms # molecular"));
        assert!(deck.data_file.contains("Bond Coeffs # harmonic"));
        assert!(deck.data_file.contains("Angle Coeffs # cosine/squared"));
        assert!(deck.data_file.contains("Dihedral Coeffs # harmonic"));
        assert!(deck.data_file.contains("Bonds\n"));
        assert!(deck.data_file.contains("Angles\n"));
        assert!(deck.data_file.contains("Dihedrals\n"));
    }

    #[test]
    fn machine_aware_lammps_deck_emits_part_groups_mate_drives_reaxff_and_mace() {
        let mut asm = Assembly::new("Two-Part Bearing Deck Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Diamond Housing".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "CNT Rotor".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = a0.flags.with(AtomFlags::FROZEN);
        let a1 = Atom::new([4.0, 0.0, 0.0], Element::C, Hybridization::Sp2, 1, 2);
        let a2 = Atom::new([5.4, 0.0, 0.0], Element::H, Hybridization::Sp3, 1, 3);
        asm.atoms.extend([a0, a1, a2]);
        asm.mates.push(KinematicMate::Revolute {
            name: "Rotor spin".to_string(),
            part_id: 1,
            axis_origin: DVec3::ZERO,
            axis_dir: DVec3::Z,
            angle_deg: 0.0,
            min_deg: -180.0,
            max_deg: 180.0,
        });

        let reax = export_lammps_deck(
            &asm,
            &LammpsExportOptions {
                potential: LammpsPotential::Reaxff,
                actuation_steps: 500,
                ..LammpsExportOptions::default()
            },
        )
        .expect("reaxff deck");
        assert!(reax.input_script.contains("units           real"));
        assert!(reax.input_script.contains("atom_style      charge"));
        assert!(
            reax.input_script
                .contains("fix             qeq all qeq/reaxff")
        );
        assert!(
            reax.input_script
                .contains("group           p0_diamond_housing id 1")
        );
        assert!(
            reax.input_script
                .contains("group           p1_cnt_rotor id 2:3")
        );
        assert!(
            reax.input_script
                .contains("fix             drive_0 p1_cnt_rotor move rotate")
        );
        assert!(
            reax.input_script
                .contains("group           free_mobile subtract mobile p1_cnt_rotor")
        );
        assert!(reax.data_file.contains("Atoms # charge"));

        let mace = export_lammps_deck(
            &asm,
            &LammpsExportOptions {
                potential: LammpsPotential::MlipMace,
                ..LammpsExportOptions::default()
            },
        )
        .expect("mace deck");
        assert!(
            mace.input_script
                .contains("pair_style      mace no_domain_decomposition")
        );
        assert!(
            mace.input_script
                .contains("compute         com_p0 p0_diamond_housing com")
        );
        assert!(
            mace.input_script
                .contains("# fix             drive_0 p1_cnt_rotor move rotate")
        );

        // Coupled follower mate must NOT be kinematically forced in LAMMPS actuation so it spins
        // freely from interatomic tooth-on-tooth contact.
        asm.parts.push(PartMeta {
            id: 2,
            name: "Follower Gear".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms.push(Atom::new(
            [12.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            2,
            4,
        ));
        asm.mates.push(KinematicMate::Revolute {
            name: "Follower spin".to_string(),
            part_id: 2,
            axis_origin: DVec3::new(12.0, 0.0, 0.0),
            axis_dir: DVec3::Y,
            angle_deg: 0.0,
            min_deg: -180.0,
            max_deg: 180.0,
        });
        asm.mate_couplings.push(eutactic_core::MateCoupling {
            driver_mate_idx: 0,
            follower_mate_idx: 1,
            ratio: 1.0,
        });
        let coupled = export_lammps_deck(
            &asm,
            &LammpsExportOptions {
                potential: LammpsPotential::Airebo,
                actuation_steps: 500,
                actuation_period_ps: 25.0,
                ..LammpsExportOptions::default()
            },
        )
        .expect("coupled deck");
        assert!(
            coupled
                .input_script
                .contains("fix             drive_0 p1_cnt_rotor move rotate")
        );
        assert!(
            coupled.input_script.contains("25.000"),
            "custom actuation period should appear in script"
        );
        assert!(
            !coupled.input_script.contains("drive_1"),
            "coupled follower mate must stay free_mobile, not kinematically forced"
        );

        let dcd = export_lammps_deck(
            &asm,
            &LammpsExportOptions {
                potential: LammpsPotential::BondedMolecular,
                actuation_steps: 1_000,
                actuation_period_ps: 1_000.0,
                dump_dcd: true,
                ..LammpsExportOptions::default()
            },
        )
        .expect("dcd deck");
        assert!(
            dcd.input_script
                .contains("dump            dcd_traj all dcd 200 trajectory.dcd"),
            "dump_dcd should emit a binary DCD dump line"
        );
        assert!(
            dcd.input_script.contains("1000.000"),
            "1000 ps (1 GHz) period should appear in fix move rotate"
        );
    }
}

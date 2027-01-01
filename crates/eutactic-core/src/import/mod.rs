//! Pure-Rust external atomic structure importers for `eutactic` (`wasm32`-ready, zero deps).
//!
//! Supports eight standard nanomechanics, crystallography & molecular formats with automatic format detection:
//! - **Extended XYZ (`.xyz` / `.extxyz`)**: round-trips `eutactic export-xyz` (`part_id`, `frozen`).
//! - **Protein Data Bank (`.pdb` / `.ent`)**: `ATOM`/`HETATM` records, Hybrid-36 serials (`> 99,999` atoms), first-model `ENDMDL` guard, `altLoc` filtering, chain-to-part grouping, and bond-order-aware `CONECT` records.
//! - **NanoEngineer-1 (`.mmp`)**: `mol (Name) def` groups, integer `0.001 Å` (`0.1 pm`) atom coordinates, forward-safe `bond1`/`bond2`/`bond3`/`bonda` records, and clean open-bondpoint (`Z = 0`) skipping.
//! - **LAMMPS Data (`.data` / `.lmpdata`)**: `Masses`, `Atoms` (`atomic`/`charge`/`molecular`/`full`), and optional `Bonds` (round-trips `eutactic export-lammps`).
//! - **Crystallographic Information File (`.cif` / `.mcif`)**: unit-cell triclinic fractional-to-Cartesian conversion or direct Cartesian `_atom_site_Cartn_*` coordinates.
//! - **GROMACS Coordinate File (`.gro`)**: nanometers-to-Ångströms conversion and residue-to-part grouping.
//! - **MDL Molfile / SDfile (`.mol` / `.sdf`, V2000)**: coordinates and explicit bond orders (`Single`/`Double`/`Triple`/`Aromatic`).
//! - **Tripos MOL2 (`.mol2`)**: `@<TRIPOS>ATOM` with Sybyl type hybridization hints and `@<TRIPOS>BOND`.

use std::collections::{BTreeMap, VecDeque};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};
use crate::subbox::{DEFAULT_DYNAMIC_BOND_SCALE, apply_dynamic_bonds, infer_dynamic_bonds};

mod cif;
mod gro;
mod lammps;
mod mmp;
mod mol2;
mod pdb;
mod sdf;
mod xyz;

use cif::parse_cif;
pub use cif::{CifMotifInfo, import_cif_motif};
use gro::parse_gro;
use lammps::parse_lammps_data;
use mmp::parse_mmp;
use mol2::parse_mol2;
pub use pdb::format_pdb_hybrid36;
use pdb::parse_pdb;
use sdf::parse_mol_sdf;
use xyz::parse_xyz;

/// Supported external atomic structure file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructureFormat {
    /// Extended XYZ (`.xyz`, `.extxyz`).
    Xyz,
    /// Protein Data Bank (`.pdb`, `.ent`).
    Pdb,
    /// NanoEngineer-1 molecular machine part (`.mmp`).
    NanoEngineerMmp,
    /// LAMMPS data file (`.data`, `.lmpdata`).
    LammpsData,
    /// Crystallographic Information File (`.cif`, `.mcif`).
    Cif,
    /// GROMACS coordinate file (`.gro`).
    Gro,
    /// MDL V2000 Molfile / SDfile (`.mol`, `.sdf`).
    MolSdf,
    /// Tripos MOL2 (`.mol2`).
    Mol2,
}

impl StructureFormat {
    /// Plain-language format label for UI toasts and CLI reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Xyz => "Extended XYZ",
            Self::Pdb => "PDB",
            Self::NanoEngineerMmp => "NanoEngineer-1 (MMP)",
            Self::LammpsData => "LAMMPS Data",
            Self::Cif => "CIF Crystal",
            Self::Gro => "GROMACS (GRO)",
            Self::MolSdf => "MDL Mol/SDF",
            Self::Mol2 => "Tripos MOL2",
        }
    }

    /// Parses a format hint string (`"xyz"`, `"pdb"`, `"mmp"`, `"lammps"`, `"cif"`, `"gro"`, `"sdf"`, `"mol2"`).
    #[must_use]
    pub fn from_hint(hint: &str) -> Option<Self> {
        match hint.trim().to_ascii_lowercase().as_str() {
            "xyz" | "extxyz" => Some(Self::Xyz),
            "pdb" | "ent" => Some(Self::Pdb),
            "mmp" | "nanoengineer" => Some(Self::NanoEngineerMmp),
            "data" | "lammps" | "lmp" | "lmpdata" => Some(Self::LammpsData),
            "cif" | "mcif" | "mmcif" => Some(Self::Cif),
            "gro" | "gromacs" => Some(Self::Gro),
            "mol" | "sdf" | "mdl" => Some(Self::MolSdf),
            "mol2" | "tripos" => Some(Self::Mol2),
            _ => None,
        }
    }

    /// Infers format from a file path extension or content header.
    #[must_use]
    pub fn detect(path_hint: Option<&str>, content: &str) -> Self {
        if let Some(p) = path_hint {
            let lower = p.to_ascii_lowercase();
            if lower.ends_with(".mmp") {
                return Self::NanoEngineerMmp;
            }
            if lower.ends_with(".pdb") || lower.ends_with(".ent") {
                return Self::Pdb;
            }
            if lower.ends_with(".data") || lower.ends_with(".lmpdata") {
                return Self::LammpsData;
            }
            if lower.ends_with(".cif") || lower.ends_with(".mcif") || lower.ends_with(".mmcif") {
                return Self::Cif;
            }
            if lower.ends_with(".gro") {
                return Self::Gro;
            }
            if lower.ends_with(".mol") || lower.ends_with(".sdf") {
                return Self::MolSdf;
            }
            if lower.ends_with(".mol2") {
                return Self::Mol2;
            }
            if lower.ends_with(".xyz") || lower.ends_with(".extxyz") {
                return Self::Xyz;
            }
        }
        for line in content.lines().take(64) {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.starts_with("mmpformat") || t.starts_with("mol (") {
                return Self::NanoEngineerMmp;
            }
            if t.starts_with("@<TRIPOS>") {
                return Self::Mol2;
            }
            if t.starts_with("data_")
                || t.starts_with("_atom_site_")
                || t.starts_with("_cell_length_")
            {
                return Self::Cif;
            }
            if t.contains("V2000") || t == "M  END" {
                return Self::MolSdf;
            }
            if t.starts_with("ATOM  ") || t.starts_with("HETATM") || t.starts_with("HEADER") {
                return Self::Pdb;
            }
            if t.ends_with(" atoms") || t == "Atoms" || t.starts_with("Atoms #") || t == "Masses" {
                return Self::LammpsData;
            }
        }
        Self::Xyz
    }
}

/// Options controlling external atomic structure import and post-processing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImportOptions {
    /// Explicit format override (`None` = auto-detect from filename & content).
    pub format: Option<StructureFormat>,
    /// Translate imported coordinates so the bounding-box centroid sits at `(0, 0, 0)`.
    pub center_at_origin: bool,
    /// When the input has only one part, split disconnected covalent components (`>= 4` atoms each)
    /// into separate `PartMeta` subassemblies so DRC clearance & kinematic inspection work immediately.
    pub split_disconnected_parts: bool,
    /// Covalent bond-inference scale factor used when explicit bonds are absent (`DEFAULT_DYNAMIC_BOND_SCALE = 1.22`).
    pub bond_scale: f64,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            format: None,
            center_at_origin: false,
            split_disconnected_parts: true,
            bond_scale: DEFAULT_DYNAMIC_BOND_SCALE,
        }
    }
}

/// Diagnostic metadata returned alongside an imported [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportSummary {
    /// Detected or explicitly selected file format.
    pub format: StructureFormat,
    /// Number of imported atoms.
    pub atom_count: usize,
    /// Number of covalent bonds (explicit or inferred).
    pub bond_count: usize,
    /// Number of subassembly parts.
    pub part_count: usize,
    /// True if covalent bonds were inferred spatially rather than read from explicit records.
    pub bonds_inferred: bool,
    /// Number of non-physical open bondpoints (e.g. NanoEngineer-1 `Z = 0` singlets) skipped.
    pub skipped_bondpoints: usize,
}

/// Errors arising while parsing an external atomic structure file.
#[derive(Debug, Error)]
pub enum ImportError {
    /// File contained no valid atoms.
    #[error("No valid atoms found in {0} input.")]
    EmptyStructure(&'static str),
    /// Encountered a chemical element outside `eutactic`'s 12-element nanomechanics palette.
    #[error(
        "Unsupported element '{0}' on line {1} (supported: C, H, Si, Ge, N, O, F, S, P, Al, B, Cl)."
    )]
    UnsupportedElement(String, usize),
    /// Malformed numeric or structural record.
    #[error("Malformed {format} record on line {line}: {detail}")]
    ParseLine {
        /// Format name.
        format: &'static str,
        /// 1-based line number.
        line: usize,
        /// Human-readable parse failure detail.
        detail: String,
    },
}

/// Imports an atomic [`Assembly`] from text in `.xyz`, `.pdb`, `.mmp`, LAMMPS `.data`, `.cif`,
/// `.gro`, `.mol`/`.sdf`, or `.mol2` format.
pub fn import_structure_str(
    name: &str,
    path_hint: Option<&str>,
    content: &str,
    opts: &ImportOptions,
) -> Result<(Assembly, ImportSummary), ImportError> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let format = opts
        .format
        .unwrap_or_else(|| StructureFormat::detect(path_hint, content));
    let clean_name = if name.trim().is_empty() {
        "Imported Structure"
    } else {
        name.trim()
    };

    let (mut asm, explicit_bonds, skipped_bondpoints) = match format {
        StructureFormat::Xyz => parse_xyz(clean_name, content)?,
        StructureFormat::Pdb => parse_pdb(clean_name, content)?,
        StructureFormat::NanoEngineerMmp => parse_mmp(clean_name, content)?,
        StructureFormat::LammpsData => parse_lammps_data(clean_name, content)?,
        StructureFormat::Cif => parse_cif(clean_name, content)?,
        StructureFormat::Gro => parse_gro(clean_name, content)?,
        StructureFormat::MolSdf => parse_mol_sdf(clean_name, content)?,
        StructureFormat::Mol2 => parse_mol2(clean_name, content)?,
    };

    if asm.atoms.is_empty() {
        return Err(ImportError::EmptyStructure(format.display_name()));
    }

    if opts.center_at_origin {
        center_assembly_at_origin(&mut asm);
    }

    let bonds_inferred = !explicit_bonds;
    if !explicit_bonds {
        let elements: Vec<Element> = asm.atoms.iter().map(|a| a.element).collect();
        let positions: Vec<DVec3> = asm.atoms.iter().map(Atom::position).collect();
        let dyn_bonds = infer_dynamic_bonds(&elements, &positions, opts.bond_scale);
        apply_dynamic_bonds(&mut asm.atoms, &dyn_bonds);
    }

    assign_inferred_hybridizations(&mut asm.atoms);

    if opts.split_disconnected_parts && asm.parts.len() <= 1 {
        split_disconnected_components(&mut asm);
    }

    refresh_part_summaries(&mut asm);

    let bond_count = asm.atoms.iter().map(Atom::bond_count).sum::<usize>() / 2;
    let summary = ImportSummary {
        format,
        atom_count: asm.atoms.len(),
        bond_count,
        part_count: asm.parts.len(),
        bonds_inferred,
        skipped_bondpoints,
    };
    Ok((asm, summary))
}

pub(super) fn parse_f64_col(
    cols: &[&str],
    idx: usize,
    format: &'static str,
    line: usize,
) -> Result<f64, ImportError> {
    cols.get(idx)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ImportError::ParseLine {
            format,
            line,
            detail: format!("invalid floating-point coordinate at column {}", idx + 1),
        })
}

pub(super) fn add_undirected_bond(atoms: &mut [Atom], i: usize, j: usize, order: BondOrder) {
    let already = atoms
        .get(i)
        .is_some_and(|a| a.bonds.iter().any(|b| b.target() == j));
    if already {
        return;
    }
    if let Some(ai) = atoms.get_mut(i) {
        let _ = ai.add_bond(j, order);
    }
    if let Some(aj) = atoms.get_mut(j) {
        let _ = aj.add_bond(i, order);
    }
}

fn center_assembly_at_origin(asm: &mut Assembly) {
    if asm.atoms.is_empty() {
        return;
    }
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for a in &asm.atoms {
        let p = a.position();
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let center = 0.5 * (min_p + max_p);
    for a in &mut asm.atoms {
        a.pos[0] -= center.x;
        a.pos[1] -= center.y;
        a.pos[2] -= center.z;
    }
}

fn assign_inferred_hybridizations(atoms: &mut [Atom]) {
    for a in atoms.iter_mut() {
        if a.hybridization != Hybridization::Unassigned {
            continue;
        }
        a.hybridization = match a.element {
            Element::H | Element::F | Element::Cl => Hybridization::Terminal,
            Element::C | Element::Si | Element::Ge => {
                let has_double_or_arom = a
                    .bonds
                    .iter()
                    .any(|b| matches!(b.order(), BondOrder::Double | BondOrder::Aromatic));
                let has_triple = a.bonds.iter().any(|b| b.order() == BondOrder::Triple);
                if has_triple {
                    Hybridization::Sp
                } else if has_double_or_arom || a.bond_count() == 3 {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            _ => Hybridization::Sp3,
        };
    }
}

/// Splits a single-part imported structure into distinct subassemblies when multiple substantial
/// (`>= 4`-atom) disconnected covalent graphs exist (e.g. an imported housing + shaft `.xyz`).
fn split_disconnected_components(asm: &mut Assembly) {
    let n = asm.atoms.len();
    if n < 8 {
        return;
    }
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        if visited.get(start).copied().unwrap_or(true) {
            continue;
        }
        let mut comp = Vec::new();
        if let Some(v) = visited.get_mut(start) {
            *v = true;
        }
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            if let Some(atom) = asm.atoms.get(u) {
                for b in &atom.bonds {
                    let nb = b.target();
                    if let Some(v) = visited.get_mut(nb)
                        && !*v
                    {
                        *v = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        components.push(comp);
    }

    let substantial = components.iter().filter(|c| c.len() >= 4).count();
    if substantial <= 1 || substantial > 32 {
        return;
    }

    // Sort largest-first so Part 0 is the primary housing/frame.
    components.sort_by_key(|c| std::cmp::Reverse(c.len()));
    asm.parts.clear();
    let mut next_pid = 0u16;
    for comp in components {
        let pid = if comp.len() >= 4 {
            let p = next_pid;
            asm.parts.push(PartMeta {
                id: p,
                name: format!("Component {}", p + 1),
                material_summary: String::new(),
                visible: true,
                frozen: false,
            });
            next_pid = next_pid.saturating_add(1);
            p
        } else {
            0
        };
        for idx in comp {
            if let Some(a) = asm.atoms.get_mut(idx) {
                a.part_id = pid;
            }
        }
    }
}

fn refresh_part_summaries(asm: &mut Assembly) {
    for part in &mut asm.parts {
        let mut counts: BTreeMap<Element, usize> = BTreeMap::new();
        for a in &asm.atoms {
            if a.part_id == part.id {
                *counts.entry(a.element).or_insert(0) += 1;
            }
        }
        part.material_summary = counts
            .into_iter()
            .map(|(el, c)| format!("{}{c}", el.symbol()))
            .collect::<Vec<_>>()
            .join(" ");
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::pdb::parse_pdb_hybrid36;
    use super::*;

    #[test]
    fn parses_nanoengineer_mmp_coordinates_groups_bonds_and_skips_bondpoints() {
        let mmp = r#"
mmpformat 050920 required; 051103 preferred
mol (Ethane Tip) def
atom 1 (6) (0, 0, 0) def
info atom atomtype = sp3
atom 2 (6) (1544, 0, 0) def
bond1 1
atom 3 (1) (-515, 892, 0) def
bond1 1
atom 4 (0) (2059, 892, 0) def
bond1 2
mol (Workpiece) def
atom 5 (14) (5000, 0, 0) def
"#;
        let (asm, summary) =
            import_structure_str("Test MMP", Some("tip.mmp"), mmp, &ImportOptions::default())
                .expect("mmp import");
        assert_eq!(summary.format, StructureFormat::NanoEngineerMmp);
        assert_eq!(summary.atom_count, 4);
        assert_eq!(summary.skipped_bondpoints, 1);
        assert_eq!(summary.part_count, 2);
        assert!(!summary.bonds_inferred);
        assert_eq!(summary.bond_count, 2);
        assert!((asm.atoms[1].pos[0] - 1.544).abs() < 1e-6);
        assert_eq!(asm.atoms[3].element, Element::Si);
        assert_eq!(asm.parts[0].name, "Ethane Tip");
        assert_eq!(asm.parts[1].name, "Workpiece");
    }

    #[test]
    fn parses_extxyz_and_splits_disconnected_components() {
        let xyz = r#"10
Properties=species:S:1:pos:R:3
C 0.00 0.00 0.00
H 0.63 0.63 0.63
H -0.63 -0.63 0.63
H -0.63 0.63 -0.63
H 0.63 -0.63 -0.63
C 6.00 0.00 0.00
H 6.63 0.63 0.63
H 5.37 -0.63 0.63
H 5.37 0.63 -0.63
H 6.63 -0.63 -0.63
"#;
        let (asm, summary) =
            import_structure_str("Two CH4", Some("pair.xyz"), xyz, &ImportOptions::default())
                .expect("xyz import");
        assert_eq!(summary.format, StructureFormat::Xyz);
        assert_eq!(summary.atom_count, 10);
        assert_eq!(summary.part_count, 2);
        assert!(summary.bonds_inferred);
        assert_eq!(summary.bond_count, 8);
        assert_eq!(asm.atoms[0].part_id, 0);
        assert_eq!(asm.atoms[5].part_id, 1);
    }

    #[test]
    fn parses_pdb_with_conect_and_lammps_molecular_data() {
        let pdb = "\
ATOM      1  C1  DIA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C2  DIA A   1       1.540   0.000   0.000  1.00  0.00           C
ATOM      3  O1  DIA B   1       4.500   0.000   0.000  1.00  0.00           O
CONECT    1    2
END
";
        let (asm_pdb, sum_pdb) =
            import_structure_str("PDB Test", Some("test.pdb"), pdb, &ImportOptions::default())
                .expect("pdb import");
        assert_eq!(sum_pdb.format, StructureFormat::Pdb);
        assert_eq!(sum_pdb.atom_count, 3);
        assert_eq!(sum_pdb.part_count, 2);
        assert!(!sum_pdb.bonds_inferred);
        assert_eq!(sum_pdb.bond_count, 1);
        assert_eq!(asm_pdb.atoms[2].element, Element::O);

        let lmp = "\
LAMMPS data file

2 atoms
1 bonds
2 atom types
1 bond types

Masses

1 12.011 # C
2 1.00794 # H

Atoms # molecular

1 1 1 0.0 0.0 0.0
2 1 2 1.09 0.0 0.0

Bonds

1 1 1 2
";
        let (asm_lmp, sum_lmp) = import_structure_str(
            "LAMMPS Test",
            Some("atoms.data"),
            lmp,
            &ImportOptions::default(),
        )
        .expect("lammps import");
        assert_eq!(sum_lmp.format, StructureFormat::LammpsData);
        assert_eq!(sum_lmp.atom_count, 2);
        assert_eq!(sum_lmp.bond_count, 1);
        assert!(!sum_lmp.bonds_inferred);
        assert_eq!(asm_lmp.atoms[0].element, Element::C);
        assert_eq!(asm_lmp.atoms[1].element, Element::H);
    }

    #[test]
    fn parses_pdb_hybrid36_serials_chlorine_and_rejects_unknown_explicit_elements() {
        assert_eq!(parse_pdb_hybrid36("99999"), Some(99_999));
        assert_eq!(parse_pdb_hybrid36("A0000"), Some(100_000));
        assert_eq!(parse_pdb_hybrid36("A0001"), Some(100_001));
        assert_eq!(parse_pdb_hybrid36("a0000"), Some(43_770_016));

        let pdb_h36 = "\
HETATMA0000  C   MOL A   1       0.000   0.000   0.000  1.00  0.00           C
HETATMA0001  Cl  MOL A   1       1.770   0.000   0.000  1.00  0.00          Cl
CONECTA0000A0001
END
";
        let (asm, sum) = import_structure_str(
            "Hybrid36 Cl",
            Some("h36.pdb"),
            pdb_h36,
            &ImportOptions::default(),
        )
        .expect("hybrid36 chlorine pdb import");
        assert_eq!(sum.atom_count, 2);
        assert_eq!(sum.bond_count, 1);
        assert_eq!(asm.atoms[1].element, Element::Cl);

        // Explicit unsupported element in cols 77-78 must fail rather than fall back to 'F'.
        let pdb_fe = "\
HETATM    1 Fe   MOL A   1       0.000   0.000   0.000  1.00  0.00          Fe
END
";
        let err = import_structure_str("Iron", Some("fe.pdb"), pdb_fe, &ImportOptions::default())
            .expect_err("explicit Fe must be rejected");
        assert!(matches!(err, ImportError::UnsupportedElement(ref s, 1) if s == "Fe"));
    }

    #[test]
    fn lammps_auto_style_handles_image_flags_charge_and_class2_sections() {
        let lmp_atomic_img = "\
LAMMPS atomic with image flags

2 atoms
1 atom types

Masses

1 12.011 # C

PairIJ Coeffs

1 1 0.1 3.4

Atoms

1 1 0.0 0.0 0.0 0 0 0
2 1 1.54 0.0 0.0 0 0 0
";
        let (asm, sum) = import_structure_str(
            "Atomic Img",
            Some("img.data"),
            lmp_atomic_img,
            &ImportOptions::default(),
        )
        .expect("atomic with image flags");
        assert_eq!(sum.atom_count, 2);
        assert_eq!(asm.next_stable_id, 3);
        assert!((asm.atoms[1].pos[0] - 1.54).abs() < 1e-9);

        let lmp_charge = "\
LAMMPS charge style

2 atoms
1 atom types

Masses

1 12.011

Atoms

1 1 0.15 0.0 0.0 0.0
2 1 -0.15 1.54 0.0 0.0
";
        let (asm_q, sum_q) = import_structure_str(
            "Charge",
            Some("q.data"),
            lmp_charge,
            &ImportOptions::default(),
        )
        .expect("charge style");
        assert_eq!(sum_q.atom_count, 2);
        assert!((asm_q.atoms[1].pos[0] - 1.54).abs() < 1e-9);
    }

    #[test]
    fn pdb_hardening_handles_endmdl_altloc_hybrid36_roundtrip_and_double_conect() {
        assert_eq!(format_pdb_hybrid36(1), "    1");
        assert_eq!(format_pdb_hybrid36(99_999), "99999");
        assert_eq!(format_pdb_hybrid36(100_000), "A0000");
        assert_eq!(format_pdb_hybrid36(43_770_016), "a0000");
        assert_eq!(
            parse_pdb_hybrid36(&format_pdb_hybrid36(123_456)),
            Some(123_456)
        );

        let pdb = "\
MODEL        1
ATOM      1  C1 AC10 A   1       0.000   0.000   0.000  0.60  0.00           C
ATOM      2  C1 BC10 A   1       0.200   0.000   0.000  0.40  0.00           C
ATOM      3  C2  C10 A   1       1.340   0.000   0.000  1.00  0.00           C
CONECT    1    3    3
CONECT    3    1    1
ENDMDL
MODEL        2
ATOM      4  C3  C10 A   1       5.000   0.000   0.000  1.00  0.00           C
ENDMDL
";
        let (asm, sum) =
            import_structure_str("Ethene", Some("ethene.pdb"), pdb, &ImportOptions::default())
                .expect("hardened pdb import");
        assert_eq!(sum.atom_count, 2, "must skip altLoc B and MODEL 2");
        assert_eq!(sum.bond_count, 1);
        assert_eq!(asm.atoms[0].bonds[0].order(), BondOrder::Double);
    }

    #[test]
    fn mmp_resolves_forward_bond_references() {
        let mmp = "\
mmpformat 050920 required; 051103 preferred
mol (Forward Test) def
atom 1 (6) (0, 0, 0) def
bond2 2
atom 2 (6) (1340, 0, 0) def
";
        let (asm, sum) = import_structure_str(
            "Forward MMP",
            Some("fwd.mmp"),
            mmp,
            &ImportOptions::default(),
        )
        .expect("forward mmp import");
        assert_eq!(sum.atom_count, 2);
        assert_eq!(sum.bond_count, 1);
        assert!(!sum.bonds_inferred);
        assert_eq!(asm.atoms[0].bonds[0].order(), BondOrder::Double);
    }

    #[test]
    fn parses_cif_gro_sdf_and_mol2_formats() {
        let cif = "\
data_diamond
_cell_length_a 3.567(1)
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.000 0.000 0.000
C2 C 0.250 0.250 0.250
";
        let (asm_cif, sum_cif) = import_structure_str(
            "Diamond CIF",
            Some("dia.cif"),
            cif,
            &ImportOptions::default(),
        )
        .expect("cif import");
        assert_eq!(sum_cif.format, StructureFormat::Cif);
        assert_eq!(sum_cif.atom_count, 2);
        assert!((asm_cif.atoms[1].pos[0] - 0.89175).abs() < 1e-5);
        assert_eq!(sum_cif.bond_count, 1);

        let gro = "\
Ethane fragment
2
    1P000     C    1   0.000   0.000   0.000
    1P000     C    2   0.154   0.000   0.000
   2.00000   2.00000   2.00000
";
        let (asm_gro, sum_gro) =
            import_structure_str("GRO Test", Some("sys.gro"), gro, &ImportOptions::default())
                .expect("gro import");
        assert_eq!(sum_gro.format, StructureFormat::Gro);
        assert_eq!(sum_gro.atom_count, 2);
        assert!((asm_gro.atoms[1].pos[0] - 1.54).abs() < 1e-6);

        let sdf = "\
Ethyne
  eutactic

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  3  0  0  0  0
M  END
$$$$
";
        let (asm_sdf, sum_sdf) = import_structure_str(
            "SDF Test",
            Some("ethyne.sdf"),
            sdf,
            &ImportOptions::default(),
        )
        .expect("sdf import");
        assert_eq!(sum_sdf.format, StructureFormat::MolSdf);
        assert_eq!(sum_sdf.atom_count, 2);
        assert!(!sum_sdf.bonds_inferred);
        assert_eq!(asm_sdf.atoms[0].bonds[0].order(), BondOrder::Triple);

        let mol2 = "\
@<TRIPOS>MOLECULE
BenzenePair
2 1 1 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
1 C1 0.000 0.000 0.000 C.ar 1 BNZ 0.0
2 C2 1.390 0.000 0.000 C.ar 1 BNZ 0.0
@<TRIPOS>BOND
1 1 2 ar
";
        let (asm_m2, sum_m2) = import_structure_str(
            "MOL2 Test",
            Some("ring.mol2"),
            mol2,
            &ImportOptions::default(),
        )
        .expect("mol2 import");
        assert_eq!(sum_m2.format, StructureFormat::Mol2);
        assert_eq!(sum_m2.atom_count, 2);
        assert!(!sum_m2.bonds_inferred);
        assert_eq!(asm_m2.atoms[0].hybridization, Hybridization::Sp2);
        assert_eq!(asm_m2.atoms[0].bonds[0].order(), BondOrder::Aromatic);
    }

    #[test]
    fn pdb_handles_bom_and_77_column_trimmed_element_lines() {
        // Column 77 (0-based byte 76) has a single-character element with no trailing space
        // (line length == 77) and the file begins with a UTF-8 BOM.
        let mut line1 = format!(
            "{:<76}C",
            "ATOM      1  C1  BRG A   1       0.000   0.000   0.000  1.00  0.00"
        );
        assert_eq!(line1.len(), 77);
        let line2 = format!(
            "{:<76}N",
            "ATOM      2  CA  BRG A   1       1.470   0.000   0.000  1.00  0.00"
        );
        assert_eq!(line2.len(), 77);
        line1.insert(0, '\u{feff}');
        let pdb = format!("{line1}\n{line2}\nCONECT    1    2\nEND\n");
        let (asm, sum) = import_structure_str(
            "large bearing",
            Some("large bearing.pdb"),
            &pdb,
            &ImportOptions::default(),
        )
        .expect("77-col BOM PDB import");
        assert_eq!(sum.format, StructureFormat::Pdb);
        assert_eq!(sum.atom_count, 2);
        assert_eq!(sum.bond_count, 1);
        assert_eq!(asm.atoms[0].element, Element::C);
        // Column 77 explicitly says N even though atom name is CA — proves col 77 was read!
        assert_eq!(asm.atoms[1].element, Element::N);
    }
}

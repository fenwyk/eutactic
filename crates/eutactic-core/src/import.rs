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

use std::collections::{BTreeMap, HashMap, VecDeque};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization};
use crate::subbox::{DEFAULT_DYNAMIC_BOND_SCALE, apply_dynamic_bonds, infer_dynamic_bonds};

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

fn parse_xyz(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let mut lines = content.lines().enumerate();
    let Some((_, first_line)) = lines.find(|(_, l)| !l.trim().is_empty()) else {
        return Err(ImportError::EmptyStructure("Extended XYZ"));
    };
    let expected_n: usize = first_line
        .trim()
        .parse()
        .map_err(|_| ImportError::ParseLine {
            format: "Extended XYZ",
            line: 1,
            detail: format!("expected integer atom count, found '{}'", first_line.trim()),
        })?;

    let comment = lines.next().map_or("", |(_, l)| l);
    let (part_col, frozen_col) = detect_extxyz_extra_columns(comment);

    let mut asm = Assembly::new(name);
    let mut part_ids_seen: BTreeMap<u16, String> = BTreeMap::new();
    let mut next_uid = 1u32;

    for (line_idx, raw) in lines {
        if asm.atoms.len() >= expected_n {
            break;
        }
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let cols: Vec<&str> = t.split_whitespace().collect();
        if cols.len() < 4 {
            return Err(ImportError::ParseLine {
                format: "Extended XYZ",
                line: line_idx + 1,
                detail: "expected at least 4 columns (Symbol X Y Z)".to_string(),
            });
        }
        let sym = cols.first().copied().unwrap_or("");
        let el = Element::from_symbol(sym)
            .or_else(|| sym.parse::<u8>().ok().and_then(Element::from_atomic_number))
            .ok_or_else(|| ImportError::UnsupportedElement(sym.to_string(), line_idx + 1))?;

        let x = parse_f64_col(&cols, 1, "Extended XYZ", line_idx + 1)?;
        let y = parse_f64_col(&cols, 2, "Extended XYZ", line_idx + 1)?;
        let z = parse_f64_col(&cols, 3, "Extended XYZ", line_idx + 1)?;

        let part_id = part_col
            .and_then(|c| cols.get(c))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        part_ids_seen
            .entry(part_id)
            .or_insert_with(|| format!("Part {}", part_id + 1));

        let mut atom = Atom::new([x, y, z], el, Hybridization::Unassigned, part_id, next_uid);
        next_uid = next_uid.saturating_add(1);
        if frozen_col.and_then(|c| cols.get(c)).is_some_and(|v| {
            *v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("T")
        }) {
            atom.flags = AtomFlags::FROZEN;
        }
        asm.atoms.push(atom);
    }

    if part_ids_seen.is_empty() {
        part_ids_seen.insert(0, name.to_string());
    }
    for (id, pname) in part_ids_seen {
        asm.parts.push(PartMeta {
            id,
            name: pname,
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    }
    asm.next_stable_id = next_uid;
    Ok((asm, false, 0))
}

/// Scans an Extended XYZ `Properties=...` header to find 0-based token columns for `part_id` / `frozen`.
fn detect_extxyz_extra_columns(comment: &str) -> (Option<usize>, Option<usize>) {
    let Some(start) = comment.find("Properties=") else {
        return (None, None);
    };
    let rest = comment.get(start + "Properties=".len()..).unwrap_or("");
    let spec = rest.split_whitespace().next().unwrap_or("");
    let tokens: Vec<&str> = spec.split(':').collect();
    let mut col = 0usize;
    let mut part_col = None;
    let mut frozen_col = None;
    let mut i = 0usize;
    while i + 2 < tokens.len() {
        let field = tokens.get(i).copied().unwrap_or("");
        let width: usize = tokens.get(i + 2).and_then(|w| w.parse().ok()).unwrap_or(1);
        if field.eq_ignore_ascii_case("part_id") || field.eq_ignore_ascii_case("mol") {
            part_col = Some(col);
        } else if field.eq_ignore_ascii_case("frozen") {
            frozen_col = Some(col);
        }
        col += width;
        i += 3;
    }
    (part_col, frozen_col)
}

fn parse_pdb(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let mut asm = Assembly::new(name);
    let mut serial_to_idx: HashMap<i64, usize> = HashMap::new();
    let mut chain_to_part: BTreeMap<char, u16> = BTreeMap::new();
    let mut directed_bond_counts: HashMap<(usize, usize), u8> = HashMap::new();
    let mut next_uid = 1u32;
    let mut stopped_at_endmdl = false;

    for (line_idx, line) in content.lines().enumerate() {
        if line.starts_with("ENDMDL") && !asm.atoms.is_empty() {
            stopped_at_endmdl = true;
            continue;
        }
        if !stopped_at_endmdl && (line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
            if line.len() < 54 {
                return Err(ImportError::ParseLine {
                    format: "PDB",
                    line: line_idx + 1,
                    detail: "ATOM/HETATM record shorter than 54 columns".to_string(),
                });
            }
            // Skip secondary alternate conformations (column 17, 0-based byte 16).
            if let Some(&alt_b) = line.as_bytes().get(16)
                && !matches!(alt_b, b' ' | b'A' | b'1')
            {
                continue;
            }
            let serial: i64 = line
                .get(6..11)
                .and_then(parse_pdb_hybrid36)
                .unwrap_or_else(|| i64::try_from(asm.atoms.len() + 1).unwrap_or(i64::MAX));
            let atom_name = line.get(12..16).unwrap_or("").trim();
            let chain_ch = line
                .as_bytes()
                .get(21)
                .map(|&b| b as char)
                .filter(|c| !c.is_whitespace())
                .unwrap_or('A');
            let x: f64 = line
                .get(30..38)
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(|| ImportError::ParseLine {
                    format: "PDB",
                    line: line_idx + 1,
                    detail: "invalid X coordinate".to_string(),
                })?;
            let y: f64 = line
                .get(38..46)
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(|| ImportError::ParseLine {
                    format: "PDB",
                    line: line_idx + 1,
                    detail: "invalid Y coordinate".to_string(),
                })?;
            let z: f64 = line
                .get(46..54)
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(|| ImportError::ParseLine {
                    format: "PDB",
                    line: line_idx + 1,
                    detail: "invalid Z coordinate".to_string(),
                })?;

            let elem_field = if line.len() > 76 {
                line.get(76..line.len().min(78)).unwrap_or("").trim()
            } else {
                ""
            };
            let el = infer_pdb_element(elem_field, atom_name).ok_or_else(|| {
                let raw = if elem_field.is_empty() {
                    atom_name
                } else {
                    elem_field
                };
                ImportError::UnsupportedElement(raw.to_string(), line_idx + 1)
            })?;

            let next_part_id = u16::try_from(chain_to_part.len()).unwrap_or(u16::MAX);
            let part_id = *chain_to_part.entry(chain_ch).or_insert(next_part_id);
            let idx = asm.atoms.len();
            serial_to_idx.insert(serial, idx);
            asm.atoms.push(Atom::new(
                [x, y, z],
                el,
                Hybridization::Unassigned,
                part_id,
                next_uid,
            ));
            next_uid = next_uid.saturating_add(1);
        } else if line.starts_with("CONECT") {
            let mut serials = Vec::new();
            let mut pos = 6usize;
            while pos < line.len() {
                let end = (pos + 5).min(line.len());
                if let Some(tok) = line.get(pos..end)
                    && let Some(s) = parse_pdb_hybrid36(tok)
                {
                    serials.push(s);
                }
                pos += 5;
            }
            if serials.len() < 2 {
                serials.clear();
                for tok in line.get(6..).unwrap_or("").split_whitespace() {
                    if let Some(s) = parse_pdb_hybrid36(tok) {
                        serials.push(s);
                    }
                }
            }
            if let Some(&src_ser) = serials.first()
                && let Some(&i) = serial_to_idx.get(&src_ser)
            {
                for &dst_ser in serials.iter().skip(1) {
                    if let Some(&j) = serial_to_idx.get(&dst_ser)
                        && i != j
                    {
                        let entry = directed_bond_counts.entry((i, j)).or_insert(0);
                        *entry = entry.saturating_add(1);
                    }
                }
            }
        }
    }

    for (&ch, &pid) in &chain_to_part {
        asm.parts.push(PartMeta {
            id: pid,
            name: format!("Chain {ch}"),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    }

    // Merge directed CONECT counts into undirected bond orders (`CONECT 1 2 2` => Double).
    let mut undirected_orders: BTreeMap<(usize, usize), u8> = BTreeMap::new();
    for (&(i, j), &cnt) in &directed_bond_counts {
        let key = if i < j { (i, j) } else { (j, i) };
        let entry = undirected_orders.entry(key).or_insert(0);
        if cnt > *entry {
            *entry = cnt;
        }
    }
    let has_explicit = !undirected_orders.is_empty();
    for ((i, j), mult) in undirected_orders {
        let order = match mult {
            1 => BondOrder::Single,
            2 => BondOrder::Double,
            _ => BondOrder::Triple,
        };
        add_undirected_bond(&mut asm.atoms, i, j, order);
    }
    asm.next_stable_id = next_uid;
    Ok((asm, has_explicit, 0))
}

/// Encodes a 1-based atom serial into a 5-character PDB decimal or Hybrid-36 string
/// (`1..=99_999` decimal, `A0000..=ZZZZZ` for `100_000..=43_770_015`,
/// `a0000..=zzzzz` for `43_770_016..=87_440_031`).
#[must_use]
pub fn format_pdb_hybrid36(serial: usize) -> String {
    const BASE36_4: usize = 36 * 36 * 36 * 36;
    const UPPER_OFFSET: usize = 100_000;
    const LOWER_OFFSET: usize = UPPER_OFFSET + 26 * BASE36_4;
    const MAX_SERIAL: usize = LOWER_OFFSET + 26 * BASE36_4 - 1;

    let s = serial.clamp(1, MAX_SERIAL);
    if s <= 99_999 {
        return format!("{s:>5}");
    }
    let (mut val, alphabet): (usize, &[u8; 36]) = if s < LOWER_OFFSET {
        (
            s - UPPER_OFFSET + 10 * BASE36_4,
            b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        )
    } else {
        (
            s - LOWER_OFFSET + 10 * BASE36_4,
            b"0123456789abcdefghijklmnopqrstuvwxyz",
        )
    };
    let mut chars = [b'0'; 5];
    for idx in (0..5).rev() {
        let digit = val % 36;
        val /= 36;
        if let (Some(slot), Some(&ch)) = (chars.get_mut(idx), alphabet.get(digit)) {
            *slot = ch;
        }
    }
    String::from_utf8_lossy(&chars).into_owned()
}

/// Decodes a standard 5-column PDB decimal or Hybrid-36 atom serial (`1..=99_999`,
/// `A0000..=ZZZZZ` for `100_000..=43_770_015`, `a0000..=zzzzz` for `43_770_016..=87_440_031`).
fn parse_pdb_hybrid36(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(dec) = s.parse::<i64>() {
        return Some(dec);
    }
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    if bytes.len() != 5 {
        return None;
    }
    const BASE36_4: i64 = 36 * 36 * 36 * 36; // 1_679_616
    const UPPER_OFFSET: i64 = 100_000;
    const LOWER_OFFSET: i64 = UPPER_OFFSET + 26 * BASE36_4;
    if first.is_ascii_uppercase() {
        let mut acc: i64 = 0;
        for &b in bytes {
            let d = match b {
                b'0'..=b'9' => i64::from(b - b'0'),
                b'A'..=b'Z' => i64::from(b - b'A') + 10,
                _ => return None,
            };
            acc = acc * 36 + d;
        }
        return Some(UPPER_OFFSET + (acc - 10 * BASE36_4));
    }
    if first.is_ascii_lowercase() {
        let mut acc: i64 = 0;
        for &b in bytes {
            let d = match b {
                b'0'..=b'9' => i64::from(b - b'0'),
                b'a'..=b'z' => i64::from(b - b'a') + 10,
                _ => return None,
            };
            acc = acc * 36 + d;
        }
        return Some(LOWER_OFFSET + (acc - 10 * BASE36_4));
    }
    None
}

fn infer_pdb_element(elem_field: &str, atom_name: &str) -> Option<Element> {
    // When columns 77-78 explicitly declare an element symbol, honor it strictly rather than
    // falling back to the atom name (which could silently misparse e.g. `Fe` as `F`).
    if !elem_field.is_empty() {
        return Element::from_symbol(elem_field);
    }
    let letters: String = atom_name
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.len() >= 2
        && let Some(first2) = letters.get(0..2)
        && let Some(el) = Element::from_symbol(first2)
    {
        return Some(el);
    }
    letters.get(0..1).and_then(Element::from_symbol)
}

/// Parses NanoEngineer-1 `.mmp` molecular machine part files (`0.001 Å` integer coordinates).
fn parse_mmp(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let mut asm = Assembly::new(name);
    let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut active_part: u16 = 0;
    let mut last_atom_idx: Option<usize> = None;
    let mut pending_bonds: Vec<(usize, u32, BondOrder)> = Vec::new();
    let mut skipped_bondpoints = 0usize;
    let mut next_uid = 1u32;

    for (line_idx, raw) in content.lines().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with("mol (") {
            let pname = extract_parens_inner(t)
                .filter(|s| !s.is_empty())
                .unwrap_or("Part")
                .to_string();
            let pid = u16::try_from(asm.parts.len()).unwrap_or(u16::MAX);
            asm.parts.push(PartMeta {
                id: pid,
                name: pname,
                material_summary: String::new(),
                visible: true,
                frozen: false,
            });
            active_part = pid;
            last_atom_idx = None;
        } else if t.starts_with("atom ") {
            if asm.parts.is_empty() {
                asm.parts.push(PartMeta {
                    id: 0,
                    name: name.to_string(),
                    material_summary: String::new(),
                    visible: true,
                    frozen: false,
                });
                active_part = 0;
            }
            // Format: `atom <id> (<Z>) (<x>, <y>, <z>) <style>`
            let after_kw = t.get(5..).unwrap_or("").trim();
            let id_str = after_kw.split_whitespace().next().unwrap_or("");
            let mmp_id: u32 = id_str.parse().map_err(|_| ImportError::ParseLine {
                format: "NanoEngineer-1 (MMP)",
                line: line_idx + 1,
                detail: format!("invalid atom ID '{id_str}'"),
            })?;

            let mut groups = extract_all_parens(after_kw);
            let z_str = groups.first().copied().unwrap_or("").trim();
            let coords_str = groups.get(1).copied().unwrap_or("");
            let z_num: u8 = z_str.parse().map_err(|_| ImportError::ParseLine {
                format: "NanoEngineer-1 (MMP)",
                line: line_idx + 1,
                detail: format!("invalid atomic number '({z_str})'"),
            })?;

            if z_num == 0 {
                // NanoEngineer-1 `X` (atomic number 0) denotes an open bondpoint singlet.
                skipped_bondpoints += 1;
                last_atom_idx = None;
                continue;
            }

            let el = Element::from_atomic_number(z_num).ok_or_else(|| {
                ImportError::UnsupportedElement(format!("Z={z_num}"), line_idx + 1)
            })?;

            let xyz: Vec<f64> = coords_str
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .collect();
            if xyz.len() != 3 {
                return Err(ImportError::ParseLine {
                    format: "NanoEngineer-1 (MMP)",
                    line: line_idx + 1,
                    detail: format!("expected 3 coordinates in '({coords_str})'"),
                });
            }
            // MMP stores coordinates in 0.001 Å (tenths of picometers).
            let pos = [
                xyz.first().copied().unwrap_or(0.0) * 0.001,
                xyz.get(1).copied().unwrap_or(0.0) * 0.001,
                xyz.get(2).copied().unwrap_or(0.0) * 0.001,
            ];
            let idx = asm.atoms.len();
            id_to_idx.insert(mmp_id, idx);
            asm.atoms.push(Atom::new(
                pos,
                el,
                Hybridization::Unassigned,
                active_part,
                next_uid,
            ));
            next_uid = next_uid.saturating_add(1);
            last_atom_idx = Some(idx);
            groups.clear();
        } else if t.starts_with("bond") {
            let mut parts = t.split_whitespace();
            let kw = parts.next().unwrap_or("");
            let order = match kw {
                "bond1" => Some(BondOrder::Single),
                "bond2" => Some(BondOrder::Double),
                "bond3" => Some(BondOrder::Triple),
                "bonda" | "bondg" => Some(BondOrder::Aromatic),
                _ => None,
            };
            if let (Some(ord), Some(src_idx)) = (order, last_atom_idx) {
                for tok in parts {
                    if let Ok(other_id) = tok.parse::<u32>() {
                        pending_bonds.push((src_idx, other_id, ord));
                    }
                }
            }
        } else if t.starts_with("info atom atomtype")
            && let Some(idx) = last_atom_idx
            && let Some(atom) = asm.atoms.get_mut(idx)
        {
            if t.ends_with("sp3") {
                atom.hybridization = Hybridization::Sp3;
            } else if t.ends_with("sp2") {
                atom.hybridization = Hybridization::Sp2;
            } else if t.ends_with("sp") {
                atom.hybridization = Hybridization::Sp;
            }
        }
    }

    let mut explicit_bond_count = 0usize;
    for (src_idx, other_id, ord) in pending_bonds {
        if let Some(&dst_idx) = id_to_idx.get(&other_id)
            && src_idx != dst_idx
        {
            add_undirected_bond(&mut asm.atoms, src_idx, dst_idx, ord);
            explicit_bond_count += 1;
        }
    }

    if asm.parts.is_empty() {
        asm.parts.push(PartMeta {
            id: 0,
            name: name.to_string(),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    }
    asm.next_stable_id = next_uid;
    Ok((asm, explicit_bond_count > 0, skipped_bondpoints))
}

fn parse_lammps_data(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Header,
        Masses,
        Atoms,
        Bonds,
        Other,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AtomStyle {
        Auto,
        Atomic,
        Charge,
        Molecular,
        Full,
    }

    let mut section = Section::Header;
    let mut atom_style = AtomStyle::Auto;
    let mut type_to_el: HashMap<u32, Element> = HashMap::new();
    let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut part_ids: BTreeMap<u16, String> = BTreeMap::new();
    let mut asm = Assembly::new(name);
    let mut explicit_bond_count = 0usize;
    let mut next_uid = 1u32;

    for (line_idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (code_part, comment_part) = match trimmed.split_once('#') {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (trimmed, ""),
        };
        if code_part.is_empty() {
            continue;
        }

        // Section headers
        if code_part.eq_ignore_ascii_case("Masses") {
            section = Section::Masses;
            continue;
        }
        if code_part.eq_ignore_ascii_case("Atoms") {
            section = Section::Atoms;
            let c_low = comment_part.to_ascii_lowercase();
            atom_style = if c_low.contains("full") {
                AtomStyle::Full
            } else if c_low.contains("molecular") {
                AtomStyle::Molecular
            } else if c_low.contains("charge") {
                AtomStyle::Charge
            } else if c_low.contains("atomic") {
                AtomStyle::Atomic
            } else {
                AtomStyle::Auto
            };
            continue;
        }
        if code_part.eq_ignore_ascii_case("Bonds") {
            section = Section::Bonds;
            continue;
        }
        let code_lower = code_part.to_ascii_lowercase();
        if matches!(
            code_lower.as_str(),
            "angles"
                | "dihedrals"
                | "impropers"
                | "velocities"
                | "ellipsoids"
                | "lines"
                | "triangles"
                | "bodies"
        ) || code_lower.ends_with(" coeffs")
        {
            section = Section::Other;
            continue;
        }

        match section {
            Section::Masses => {
                let cols: Vec<&str> = code_part.split_whitespace().collect();
                if cols.len() >= 2
                    && let Ok(t_id) = cols.first().copied().unwrap_or("").parse::<u32>()
                    && let Ok(mass) = cols.get(1).copied().unwrap_or("").parse::<f64>()
                {
                    let sym_hint = comment_part.split_whitespace().next().unwrap_or("");
                    let el = Element::from_symbol(sym_hint)
                        .or_else(|| Element::from_mass_amu(mass))
                        .ok_or_else(|| {
                            ImportError::UnsupportedElement(format!("mass {mass:.2}"), line_idx + 1)
                        })?;
                    type_to_el.insert(t_id, el);
                }
            }
            Section::Atoms => {
                let cols: Vec<&str> = code_part.split_whitespace().collect();
                let (id_c, mol_c, type_c, x_c) = match atom_style {
                    AtomStyle::Full => (0, Some(1), 2, 4),
                    AtomStyle::Molecular => (0, Some(1), 2, 3),
                    AtomStyle::Charge => (0, None, 1, 3),
                    AtomStyle::Atomic => (0, None, 1, 2),
                    AtomStyle::Auto => {
                        let col1_is_type = cols
                            .get(1)
                            .and_then(|s| s.parse::<u32>().ok())
                            .is_some_and(|t| type_to_el.contains_key(&t));
                        let col2_is_type = cols
                            .get(2)
                            .and_then(|s| s.parse::<u32>().ok())
                            .is_some_and(|t| type_to_el.contains_key(&t));
                        let tail3_are_ints = cols.len() >= 8
                            && cols
                                .get(cols.len() - 3..)
                                .is_some_and(|tail| tail.iter().all(|s| s.parse::<i32>().is_ok()));
                        match cols.len() {
                            // `full` (7) or `full` + ix iy iz (10)
                            7 | 10 => (0, Some(1), 2, 4),
                            // 8 cols is `atomic` + ix iy iz unless col 2 is a known type (e.g. padded full)
                            8 if col1_is_type && tail3_are_ints => (0, None, 1, 2),
                            8 => (0, Some(1), 2, 4),
                            // 6 or 9 cols: `charge` (`id type q x y z [ix iy iz]`) vs `molecular` (`id mol type x y z [ix iy iz]`)
                            6 | 9 => {
                                let col2_is_int =
                                    cols.get(2).is_some_and(|s| s.parse::<u32>().is_ok());
                                if col2_is_int && col2_is_type {
                                    (0, Some(1), 2, 3)
                                } else if col1_is_type {
                                    (0, None, 1, 3)
                                } else {
                                    (0, Some(1), 2, 3)
                                }
                            }
                            _ if cols.len() >= 7 => (0, Some(1), 2, 4),
                            _ => (0, None, 1, 2),
                        }
                    }
                };
                if cols.len() < x_c + 3 {
                    return Err(ImportError::ParseLine {
                        format: "LAMMPS Data",
                        line: line_idx + 1,
                        detail: format!("too few columns in Atoms row ({})", cols.len()),
                    });
                }
                let atom_id: u32 = cols
                    .get(id_c)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| u32::try_from(asm.atoms.len() + 1).unwrap_or(u32::MAX));
                let type_id: u32 =
                    cols.get(type_c)
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "LAMMPS Data",
                            line: line_idx + 1,
                            detail: "invalid atom type".to_string(),
                        })?;
                let el =
                    type_to_el
                        .get(&type_id)
                        .copied()
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "LAMMPS Data",
                            line: line_idx + 1,
                            detail: format!("atom type {type_id} missing from Masses section"),
                        })?;
                let x = parse_f64_col(&cols, x_c, "LAMMPS Data", line_idx + 1)?;
                let y = parse_f64_col(&cols, x_c + 1, "LAMMPS Data", line_idx + 1)?;
                let z = parse_f64_col(&cols, x_c + 2, "LAMMPS Data", line_idx + 1)?;

                let raw_mol = mol_c
                    .and_then(|c| cols.get(c))
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(1);
                let part_id = raw_mol.saturating_sub(1);
                part_ids
                    .entry(part_id)
                    .or_insert_with(|| format!("Part {}", part_id + 1));

                let idx = asm.atoms.len();
                id_to_idx.insert(atom_id, idx);
                asm.atoms.push(Atom::new(
                    [x, y, z],
                    el,
                    Hybridization::Unassigned,
                    part_id,
                    next_uid,
                ));
                next_uid = next_uid.saturating_add(1);
            }
            Section::Bonds => {
                let cols: Vec<&str> = code_part.split_whitespace().collect();
                if cols.len() >= 4
                    && let (Ok(id_a), Ok(id_b)) = (
                        cols.get(2).copied().unwrap_or("").parse::<u32>(),
                        cols.get(3).copied().unwrap_or("").parse::<u32>(),
                    )
                    && let (Some(&ia), Some(&ib)) = (id_to_idx.get(&id_a), id_to_idx.get(&id_b))
                    && ia != ib
                {
                    add_undirected_bond(&mut asm.atoms, ia, ib, BondOrder::Single);
                    explicit_bond_count += 1;
                }
            }
            Section::Header | Section::Other => {}
        }
    }

    if part_ids.is_empty() {
        part_ids.insert(0, name.to_string());
    }
    for (id, pname) in part_ids {
        asm.parts.push(PartMeta {
            id,
            name: pname,
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    }
    asm.next_stable_id = next_uid;
    Ok((asm, explicit_bond_count > 0, 0))
}

/// Parses a Crystallographic Information File (`.cif` / `.mcif`), supporting triclinic
/// fractional-to-Cartesian unit-cell conversion and direct Cartesian `_atom_site_Cartn_*` tables.
fn parse_cif(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let mut cell_a = 1.0_f64;
    let mut cell_b = 1.0_f64;
    let mut cell_c = 1.0_f64;
    let mut alpha_deg = 90.0_f64;
    let mut beta_deg = 90.0_f64;
    let mut gamma_deg = 90.0_f64;

    let lines: Vec<&str> = content.lines().collect();
    let mut idx = 0usize;

    // First pass: extract scalar unit-cell parameters anywhere in the file.
    for &raw in &lines {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut toks = t.split_whitespace();
        let key = toks.next().unwrap_or("");
        let val = toks.next().and_then(parse_cif_float);
        if let Some(v) = val {
            match key {
                "_cell_length_a" | "_cell.length_a" => cell_a = v,
                "_cell_length_b" | "_cell.length_b" => cell_b = v,
                "_cell_length_c" | "_cell.length_c" => cell_c = v,
                "_cell_angle_alpha" | "_cell.angle_alpha" => alpha_deg = v,
                "_cell_angle_beta" | "_cell.angle_beta" => beta_deg = v,
                "_cell_angle_gamma" | "_cell.angle_gamma" => gamma_deg = v,
                _ => {}
            }
        }
    }

    // Standard crystallographic triclinic basis vectors (a along +X, b in XY plane).
    let (ar, br, gr) = (
        alpha_deg.to_radians(),
        beta_deg.to_radians(),
        gamma_deg.to_radians(),
    );
    let cos_a = ar.cos();
    let cos_b = br.cos();
    let cos_g = gr.cos();
    let sin_g = gr.sin().max(1e-9);
    let va = DVec3::new(cell_a, 0.0, 0.0);
    let vb = DVec3::new(cell_b * cos_g, cell_b * sin_g, 0.0);
    let cx = cell_c * cos_b;
    let cy = cell_c * (cos_a - cos_b * cos_g) / sin_g;
    let cz_sq = (cell_c * cell_c - cx * cx - cy * cy).max(0.0);
    let vc = DVec3::new(cx, cy, cz_sq.sqrt());

    let mut asm = Assembly::new(name);
    let mut asym_to_part: BTreeMap<String, u16> = BTreeMap::new();
    let mut next_uid = 1u32;

    while idx < lines.len() {
        let t = lines.get(idx).copied().unwrap_or("").trim();
        if !t.eq_ignore_ascii_case("loop_") {
            idx += 1;
            continue;
        }
        idx += 1;
        let mut headers: Vec<&str> = Vec::new();
        while idx < lines.len() {
            let h = lines.get(idx).copied().unwrap_or("").trim();
            if h.is_empty() || h.starts_with('#') {
                idx += 1;
                continue;
            }
            if h.starts_with('_') {
                headers.push(h);
                idx += 1;
            } else {
                break;
            }
        }
        let is_atom_site = headers
            .iter()
            .any(|h| h.starts_with("_atom_site_") || h.starts_with("_atom_site."));
        if !is_atom_site {
            continue;
        }

        let col_of = |names: &[&str]| -> Option<usize> {
            headers
                .iter()
                .position(|h| names.iter().any(|n| h.eq_ignore_ascii_case(n)))
        };
        let type_col = col_of(&["_atom_site_type_symbol", "_atom_site.type_symbol"]);
        let label_col = col_of(&[
            "_atom_site_label",
            "_atom_site.label_atom_id",
            "_atom_site_label_atom_id",
        ]);
        let asym_col = col_of(&[
            "_atom_site.auth_asym_id",
            "_atom_site_auth_asym_id",
            "_atom_site.label_asym_id",
            "_atom_site_label_asym_id",
        ]);
        let cart_cols = match (
            col_of(&["_atom_site_Cartn_x", "_atom_site.Cartn_x"]),
            col_of(&["_atom_site_Cartn_y", "_atom_site.Cartn_y"]),
            col_of(&["_atom_site_Cartn_z", "_atom_site.Cartn_z"]),
        ) {
            (Some(x), Some(y), Some(z)) => Some((x, y, z)),
            _ => None,
        };
        let fract_cols = match (
            col_of(&["_atom_site_fract_x", "_atom_site.fract_x"]),
            col_of(&["_atom_site_fract_y", "_atom_site.fract_y"]),
            col_of(&["_atom_site_fract_z", "_atom_site.fract_z"]),
        ) {
            (Some(x), Some(y), Some(z)) => Some((x, y, z)),
            _ => None,
        };

        let n_cols = headers.len();
        let mut row_tokens: Vec<String> = Vec::with_capacity(n_cols);
        while idx < lines.len() {
            let raw = lines.get(idx).copied().unwrap_or("");
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                idx += 1;
                continue;
            }
            if trimmed.starts_with("loop_")
                || trimmed.starts_with('_')
                || trimmed.starts_with("data_")
            {
                break;
            }
            tokenize_cif_line(trimmed, &mut row_tokens);
            while row_tokens.len() >= n_cols && n_cols > 0 {
                let row: Vec<String> = row_tokens.drain(..n_cols).collect();
                let elem_raw = type_col
                    .and_then(|c| row.get(c))
                    .map(String::as_str)
                    .filter(|s| !s.is_empty() && *s != "." && *s != "?")
                    .or_else(|| label_col.and_then(|c| row.get(c)).map(String::as_str))
                    .unwrap_or("");
                let el = parse_cif_element(elem_raw).ok_or_else(|| {
                    ImportError::UnsupportedElement(elem_raw.to_string(), idx + 1)
                })?;

                let pos = if let Some((cx_i, cy_i, cz_i)) = cart_cols {
                    let x = row
                        .get(cx_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid Cartn_x coordinate".to_string(),
                        })?;
                    let y = row
                        .get(cy_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid Cartn_y coordinate".to_string(),
                        })?;
                    let z = row
                        .get(cz_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid Cartn_z coordinate".to_string(),
                        })?;
                    DVec3::new(x, y, z)
                } else if let Some((fx_i, fy_i, fz_i)) = fract_cols {
                    let fx = row
                        .get(fx_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid fract_x coordinate".to_string(),
                        })?;
                    let fy = row
                        .get(fy_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid fract_y coordinate".to_string(),
                        })?;
                    let fz = row
                        .get(fz_i)
                        .and_then(|s| parse_cif_float(s))
                        .ok_or_else(|| ImportError::ParseLine {
                            format: "CIF Crystal",
                            line: idx + 1,
                            detail: "invalid fract_z coordinate".to_string(),
                        })?;
                    va * fx + vb * fy + vc * fz
                } else {
                    return Err(ImportError::ParseLine {
                        format: "CIF Crystal",
                        line: idx + 1,
                        detail: "atom_site loop missing Cartn or fract coordinates".to_string(),
                    });
                };

                let asym = asym_col
                    .and_then(|c| row.get(c))
                    .map(String::as_str)
                    .filter(|s| !s.is_empty() && *s != "." && *s != "?")
                    .unwrap_or("A")
                    .to_string();
                let next_pid = u16::try_from(asym_to_part.len()).unwrap_or(u16::MAX);
                let part_id = *asym_to_part.entry(asym).or_insert(next_pid);

                asm.atoms.push(Atom::new(
                    [pos.x, pos.y, pos.z],
                    el,
                    Hybridization::Unassigned,
                    part_id,
                    next_uid,
                ));
                next_uid = next_uid.saturating_add(1);
            }
            idx += 1;
        }
    }

    if asym_to_part.is_empty() {
        asm.parts.push(PartMeta {
            id: 0,
            name: name.to_string(),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    } else {
        for (asym, pid) in asym_to_part {
            let pname = if asym == "A" && asm.parts.is_empty() {
                name.to_string()
            } else {
                format!("Chain {asym}")
            };
            asm.parts.push(PartMeta {
                id: pid,
                name: pname,
                material_summary: String::new(),
                visible: true,
                frozen: false,
            });
        }
    }
    asm.next_stable_id = next_uid;
    Ok((asm, false, 0))
}

fn parse_cif_float(tok: &str) -> Option<f64> {
    let base = tok.split('(').next().unwrap_or(tok).trim();
    base.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_cif_element(raw: &str) -> Option<Element> {
    // Strip trailing charge/digits (e.g. `C1`, `Si4+`, `Cl-`, `O2-`).
    let letters: String = raw
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return None;
    }
    Element::from_symbol(&letters)
        .or_else(|| letters.get(0..2).and_then(Element::from_symbol))
        .or_else(|| letters.get(0..1).and_then(Element::from_symbol))
}

fn tokenize_cif_line(line: &str, out: &mut Vec<String>) {
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '#' {
            break;
        }
        if c == '\'' || c == '"' {
            let quote = c;
            chars.next();
            let mut buf = String::new();
            for ch in chars.by_ref() {
                if ch == quote {
                    break;
                }
                buf.push(ch);
            }
            out.push(buf);
        } else {
            let mut buf = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() {
                    break;
                }
                buf.push(ch);
                chars.next();
            }
            out.push(buf);
        }
    }
}

/// Parses a GROMACS `.gro` coordinate file (converting nanometers to Ångströms).
fn parse_gro(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 3 {
        return Err(ImportError::EmptyStructure("GROMACS (GRO)"));
    }
    let count_line = lines.get(1).copied().unwrap_or("").trim();
    let expected_n: usize = count_line.parse().map_err(|_| ImportError::ParseLine {
        format: "GROMACS (GRO)",
        line: 2,
        detail: format!("expected integer atom count, found '{count_line}'"),
    })?;

    let mut asm = Assembly::new(name);
    let mut res_to_part: BTreeMap<(i32, String), u16> = BTreeMap::new();
    let mut next_uid = 1u32;

    for a_i in 0..expected_n {
        let line_no = a_i + 3;
        let line = lines
            .get(a_i + 2)
            .copied()
            .ok_or_else(|| ImportError::ParseLine {
                format: "GROMACS (GRO)",
                line: line_no,
                detail: "unexpected end of file before atom count reached".to_string(),
            })?;

        // Standard GROMACS fixed columns: `%5d%-5s%5s%5d%8.3f%8.3f%8.3f`
        let parsed_fixed = if line.len() >= 44 {
            let res_num = line
                .get(0..5)
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(1);
            let res_name = line.get(5..10).unwrap_or("RES").trim().to_string();
            let atom_name = line.get(10..15).unwrap_or("").trim().to_string();
            let x_nm = line.get(20..28).and_then(|s| s.trim().parse::<f64>().ok());
            let y_nm = line.get(28..36).and_then(|s| s.trim().parse::<f64>().ok());
            let z_nm = line.get(36..44).and_then(|s| s.trim().parse::<f64>().ok());
            match (x_nm, y_nm, z_nm) {
                (Some(x), Some(y), Some(z)) => Some((res_num, res_name, atom_name, x, y, z)),
                _ => None,
            }
        } else {
            None
        };

        let (res_num, res_name, atom_name, x_nm, y_nm, z_nm) = if let Some(v) = parsed_fixed {
            v
        } else {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 6 {
                return Err(ImportError::ParseLine {
                    format: "GROMACS (GRO)",
                    line: line_no,
                    detail: "malformed GRO atom line".to_string(),
                });
            }
            let first = cols.first().copied().unwrap_or("1RES");
            let digits: String = first.chars().take_while(|c| c.is_ascii_digit()).collect();
            let rn = digits.parse::<i32>().unwrap_or(1);
            let rname = first
                .get(digits.len()..)
                .unwrap_or("RES")
                .trim()
                .to_string();
            let aname = cols.get(1).copied().unwrap_or("").to_string();
            let x = parse_f64_col(&cols, 3, "GROMACS (GRO)", line_no)?;
            let y = parse_f64_col(&cols, 4, "GROMACS (GRO)", line_no)?;
            let z = parse_f64_col(&cols, 5, "GROMACS (GRO)", line_no)?;
            (rn, rname, aname, x, y, z)
        };

        let el = infer_pdb_element("", &atom_name)
            .ok_or_else(|| ImportError::UnsupportedElement(atom_name.clone(), line_no))?;

        let key = (res_num, res_name);
        let next_pid = u16::try_from(res_to_part.len()).unwrap_or(u16::MAX);
        let part_id = *res_to_part.entry(key).or_insert(next_pid);

        asm.atoms.push(Atom::new(
            [x_nm * 10.0, y_nm * 10.0, z_nm * 10.0],
            el,
            Hybridization::Unassigned,
            part_id,
            next_uid,
        ));
        next_uid = next_uid.saturating_add(1);
    }

    // Collapse single-atom residue spam (e.g. solvent) into one part if > 32 unique residues.
    if res_to_part.len() > 32 {
        for a in &mut asm.atoms {
            a.part_id = 0;
        }
        asm.parts.push(PartMeta {
            id: 0,
            name: name.to_string(),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    } else {
        for ((rn, rname), pid) in res_to_part {
            let label = if rname.is_empty() {
                format!("Part {rn}")
            } else {
                format!("{rname} ({rn})")
            };
            asm.parts.push(PartMeta {
                id: pid,
                name: label,
                material_summary: String::new(),
                visible: true,
                frozen: false,
            });
        }
    }
    asm.next_stable_id = next_uid;
    Ok((asm, false, 0))
}

/// Parses an MDL V2000 `.mol` / `.sdf` structure (first record in multi-molecule SDF files).
fn parse_mol_sdf(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 4 {
        return Err(ImportError::EmptyStructure("MDL Mol/SDF"));
    }
    let header_title = lines.first().copied().unwrap_or("").trim();
    let counts_line = lines.get(3).copied().unwrap_or("");
    let (n_atoms, n_bonds) = if counts_line.len() >= 6 {
        let na = counts_line
            .get(0..3)
            .and_then(|s| s.trim().parse::<usize>().ok());
        let nb = counts_line
            .get(3..6)
            .and_then(|s| s.trim().parse::<usize>().ok());
        match (na, nb) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                let mut toks = counts_line.split_whitespace();
                let a = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| ImportError::ParseLine {
                        format: "MDL Mol/SDF",
                        line: 4,
                        detail: "invalid V2000 atom count".to_string(),
                    })?;
                let b = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                (a, b)
            }
        }
    } else {
        return Err(ImportError::ParseLine {
            format: "MDL Mol/SDF",
            line: 4,
            detail: "counts line shorter than 6 columns".to_string(),
        });
    };

    let mut asm = Assembly::new(if header_title.is_empty() {
        name
    } else {
        header_title
    });
    asm.parts.push(PartMeta {
        id: 0,
        name: if header_title.is_empty() {
            name.to_string()
        } else {
            header_title.to_string()
        },
        material_summary: String::new(),
        visible: true,
        frozen: false,
    });
    let mut next_uid = 1u32;

    for i in 0..n_atoms {
        let line_no = 5 + i;
        let line = lines
            .get(4 + i)
            .copied()
            .ok_or_else(|| ImportError::ParseLine {
                format: "MDL Mol/SDF",
                line: line_no,
                detail: "unexpected end of atom block".to_string(),
            })?;
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 4 {
            return Err(ImportError::ParseLine {
                format: "MDL Mol/SDF",
                line: line_no,
                detail: "expected X Y Z Symbol columns".to_string(),
            });
        }
        let x = parse_f64_col(&cols, 0, "MDL Mol/SDF", line_no)?;
        let y = parse_f64_col(&cols, 1, "MDL Mol/SDF", line_no)?;
        let z = parse_f64_col(&cols, 2, "MDL Mol/SDF", line_no)?;
        let sym = cols.get(3).copied().unwrap_or("");
        let el = Element::from_symbol(sym)
            .ok_or_else(|| ImportError::UnsupportedElement(sym.to_string(), line_no))?;
        asm.atoms.push(Atom::new(
            [x, y, z],
            el,
            Hybridization::Unassigned,
            0,
            next_uid,
        ));
        next_uid = next_uid.saturating_add(1);
    }

    let mut explicit_bonds = 0usize;
    let bond_start = 4 + n_atoms;
    for b in 0..n_bonds {
        let Some(line) = lines.get(bond_start + b).copied() else {
            break;
        };
        if line.starts_with("M  ") || line.starts_with("$$$$") {
            break;
        }
        let (a1, a2, btype) = if line.len() >= 9 {
            let p1 = line.get(0..3).and_then(|s| s.trim().parse::<usize>().ok());
            let p2 = line.get(3..6).and_then(|s| s.trim().parse::<usize>().ok());
            let bt = line.get(6..9).and_then(|s| s.trim().parse::<u8>().ok());
            match (p1, p2, bt) {
                (Some(i), Some(j), Some(t)) => (i, j, t),
                _ => continue,
            }
        } else {
            let cols: Vec<&str> = line.split_whitespace().collect();
            let p1 = cols.first().and_then(|s| s.parse::<usize>().ok());
            let p2 = cols.get(1).and_then(|s| s.parse::<usize>().ok());
            let bt = cols.get(2).and_then(|s| s.parse::<u8>().ok());
            match (p1, p2, bt) {
                (Some(i), Some(j), Some(t)) => (i, j, t),
                _ => continue,
            }
        };
        if a1 >= 1 && a2 >= 1 && a1 <= n_atoms && a2 <= n_atoms && a1 != a2 {
            let order = match btype {
                2 => BondOrder::Double,
                3 => BondOrder::Triple,
                4 => BondOrder::Aromatic,
                _ => BondOrder::Single,
            };
            add_undirected_bond(&mut asm.atoms, a1 - 1, a2 - 1, order);
            explicit_bonds += 1;
        }
    }

    asm.next_stable_id = next_uid;
    Ok((asm, explicit_bonds > 0, 0))
}

/// Parses a Tripos `.mol2` structure (`@<TRIPOS>ATOM` + `@<TRIPOS>BOND`).
fn parse_mol2(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Atom,
        Bond,
    }
    let mut section = Section::None;
    let mut asm = Assembly::new(name);
    let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut subst_to_part: BTreeMap<(u32, String), u16> = BTreeMap::new();
    let mut explicit_bonds = 0usize;
    let mut next_uid = 1u32;

    for (line_idx, raw) in content.lines().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with("@<TRIPOS>") {
            section = if t.eq_ignore_ascii_case("@<TRIPOS>ATOM") {
                Section::Atom
            } else if t.eq_ignore_ascii_case("@<TRIPOS>BOND") {
                Section::Bond
            } else {
                Section::None
            };
            continue;
        }

        match section {
            Section::Atom => {
                let cols: Vec<&str> = t.split_whitespace().collect();
                if cols.len() < 6 {
                    return Err(ImportError::ParseLine {
                        format: "Tripos MOL2",
                        line: line_idx + 1,
                        detail: "expected at least 6 columns in @<TRIPOS>ATOM".to_string(),
                    });
                }
                let atom_id: u32 = cols
                    .first()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| u32::try_from(asm.atoms.len() + 1).unwrap_or(u32::MAX));
                let x = parse_f64_col(&cols, 2, "Tripos MOL2", line_idx + 1)?;
                let y = parse_f64_col(&cols, 3, "Tripos MOL2", line_idx + 1)?;
                let z = parse_f64_col(&cols, 4, "Tripos MOL2", line_idx + 1)?;
                let atom_type = cols.get(5).copied().unwrap_or("");
                let (sym_part, hyb_part) = match atom_type.split_once('.') {
                    Some((s, h)) => (s, h),
                    None => (atom_type, ""),
                };
                let el = Element::from_symbol(sym_part).ok_or_else(|| {
                    ImportError::UnsupportedElement(atom_type.to_string(), line_idx + 1)
                })?;
                let hyb = match hyb_part.to_ascii_lowercase().as_str() {
                    "3" => Hybridization::Sp3,
                    "2" | "ar" | "am" | "pl3" => Hybridization::Sp2,
                    "1" => Hybridization::Sp,
                    _ => Hybridization::Unassigned,
                };
                let subst_id: u32 = cols.get(6).and_then(|s| s.parse().ok()).unwrap_or(1);
                let subst_name = cols.get(7).copied().unwrap_or("MOL").to_string();
                let next_pid = u16::try_from(subst_to_part.len()).unwrap_or(u16::MAX);
                let part_id = *subst_to_part
                    .entry((subst_id, subst_name))
                    .or_insert(next_pid);

                let idx = asm.atoms.len();
                id_to_idx.insert(atom_id, idx);
                asm.atoms
                    .push(Atom::new([x, y, z], el, hyb, part_id, next_uid));
                next_uid = next_uid.saturating_add(1);
            }
            Section::Bond => {
                let cols: Vec<&str> = t.split_whitespace().collect();
                if cols.len() >= 4
                    && let (Ok(id_a), Ok(id_b)) = (
                        cols.get(1).copied().unwrap_or("").parse::<u32>(),
                        cols.get(2).copied().unwrap_or("").parse::<u32>(),
                    )
                    && let (Some(&ia), Some(&ib)) = (id_to_idx.get(&id_a), id_to_idx.get(&id_b))
                    && ia != ib
                {
                    let btype = cols.get(3).copied().unwrap_or("1").to_ascii_lowercase();
                    let order = match btype.as_str() {
                        "2" => BondOrder::Double,
                        "3" => BondOrder::Triple,
                        "ar" | "am" => BondOrder::Aromatic,
                        _ => BondOrder::Single,
                    };
                    add_undirected_bond(&mut asm.atoms, ia, ib, order);
                    explicit_bonds += 1;
                }
            }
            Section::None => {}
        }
    }

    if subst_to_part.is_empty() {
        asm.parts.push(PartMeta {
            id: 0,
            name: name.to_string(),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    } else if subst_to_part.len() > 32 {
        for a in &mut asm.atoms {
            a.part_id = 0;
        }
        asm.parts.push(PartMeta {
            id: 0,
            name: name.to_string(),
            material_summary: String::new(),
            visible: true,
            frozen: false,
        });
    } else {
        for ((sid, sname), pid) in subst_to_part {
            asm.parts.push(PartMeta {
                id: pid,
                name: format!("{sname} ({sid})"),
                material_summary: String::new(),
                visible: true,
                frozen: false,
            });
        }
    }
    asm.next_stable_id = next_uid;
    Ok((asm, explicit_bonds > 0, 0))
}

fn parse_f64_col(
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

fn extract_parens_inner(s: &str) -> Option<&str> {
    let open = s.find('(')?;
    let rest = s.get(open + 1..)?;
    let close = rest.find(')')?;
    rest.get(..close)
}

fn extract_all_parens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut cur = s;
    while let Some(open) = cur.find('(') {
        let Some(after) = cur.get(open + 1..) else {
            break;
        };
        let Some(close) = after.find(')') else {
            break;
        };
        if let Some(inner) = after.get(..close) {
            out.push(inner);
        }
        cur = after.get(close + 1..).unwrap_or("");
    }
    out
}

fn add_undirected_bond(atoms: &mut [Atom], i: usize, j: usize, order: BondOrder) {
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

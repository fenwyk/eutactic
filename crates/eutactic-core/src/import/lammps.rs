//! LAMMPS data (`.data` / `.lmpdata`) atomic structure parser.

use std::collections::{BTreeMap, HashMap};

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};

use super::{ImportError, add_undirected_bond, parse_f64_col};

pub(super) fn parse_lammps_data(
    name: &str,
    content: &str,
) -> Result<(Assembly, bool, usize), ImportError> {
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

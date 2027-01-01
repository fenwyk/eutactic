//! Tripos MOL2 (`.mol2`) atomic structure parser.

use std::collections::{BTreeMap, HashMap};

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};

use super::{ImportError, add_undirected_bond, parse_f64_col};

/// Parses a Tripos `.mol2` structure (`@<TRIPOS>ATOM` + `@<TRIPOS>BOND`).
pub(super) fn parse_mol2(
    name: &str,
    content: &str,
) -> Result<(Assembly, bool, usize), ImportError> {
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

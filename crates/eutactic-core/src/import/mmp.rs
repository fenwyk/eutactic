//! NanoEngineer-1 (`.mmp`) atomic structure parser.

use std::collections::HashMap;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};

use super::{ImportError, add_undirected_bond};

/// Parses NanoEngineer-1 `.mmp` molecular machine part files (`0.001 Å` integer coordinates).
pub(super) fn parse_mmp(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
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

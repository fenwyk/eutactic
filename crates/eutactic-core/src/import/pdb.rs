//! Protein Data Bank (`.pdb` / `.ent`) atomic structure parser and Hybrid-36 serial codec.

use std::collections::{BTreeMap, HashMap};

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};

use super::{ImportError, add_undirected_bond};

pub(super) fn parse_pdb(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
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
pub(super) fn parse_pdb_hybrid36(raw: &str) -> Option<i64> {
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

pub(super) fn infer_pdb_element(elem_field: &str, atom_name: &str) -> Option<Element> {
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

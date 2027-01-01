//! Extended XYZ (`.xyz` / `.extxyz`) atomic structure parser.

use std::collections::BTreeMap;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, AtomFlags, Element, Hybridization};

use super::{ImportError, parse_f64_col};

pub(super) fn parse_xyz(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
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

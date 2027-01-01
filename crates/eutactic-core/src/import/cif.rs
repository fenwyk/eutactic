//! Crystallographic Information File (`.cif` / `.mcif`) atomic structure parser.

use std::collections::BTreeMap;

use glam::DVec3;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, Element, Hybridization};

use super::ImportError;

/// Parses a Crystallographic Information File (`.cif` / `.mcif`), supporting triclinic
/// fractional-to-Cartesian unit-cell conversion and direct Cartesian `_atom_site_Cartn_*` tables.
pub(super) fn parse_cif(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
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

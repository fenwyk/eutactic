//! Crystallographic Information File (`.cif` / `.mcif`) atomic structure & periodic motif parser.
//!
//! Supports full triclinic `(a, b, c, α, β, γ)` unit cells, affine symmetry-operation expansion
//! (`_symmetry_equiv_pos_as_xyz` / `_space_group_symop_operation_xyz`), fractional deduplication,
//! periodic hybridization inference (`Sp2` planar vs. `Sp3` tetrahedral), and direct Cartesian
//! `_atom_site_Cartn_*` coordinates.

use std::collections::BTreeMap;

use glam::{DMat3, DVec3};

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, Element, Hybridization};
use crate::lattice::{Motif, MotifSite, UnitCell};

use super::ImportError;

/// Symmetry-expanded periodic crystal [`Motif`] and provenance metadata extracted from a `.cif` file.
#[derive(Debug, Clone, PartialEq)]
pub struct CifMotifInfo {
    /// Symmetry-expanded periodic crystal motif ready for [`crate::lattice::materialize_crystal`].
    pub motif: Motif,
    /// Number of asymmetric-unit sites listed in the source CIF `_atom_site_*` loop.
    pub asymmetric_sites: usize,
    /// Number of affine symmetry operators applied (`1` when no symmetry loop was present).
    pub symop_count: usize,
    /// Optional space-group name parsed from `_space_group_name_H-M_alt` / `_symmetry_space_group_name_H-M`.
    pub space_group: Option<String>,
}

/// Affine crystallographic symmetry operator `f' = mat * f + shift` in fractional coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SymOp {
    mat: DMat3,
    shift: DVec3,
}

impl SymOp {
    const IDENTITY: Self = Self {
        mat: DMat3::IDENTITY,
        shift: DVec3::ZERO,
    };

    fn apply(self, frac: DVec3) -> DVec3 {
        let out = self.mat * frac + self.shift;
        DVec3::new(
            out.x.rem_euclid(1.0),
            out.y.rem_euclid(1.0),
            out.z.rem_euclid(1.0),
        )
    }
}

struct ParsedCifSite {
    element: Element,
    frac: Option<DVec3>,
    cart: Option<DVec3>,
    asym: String,
}

struct ParsedCifRaw {
    cell: UnitCell,
    has_explicit_cell: bool,
    space_group: Option<String>,
    symops: Vec<SymOp>,
    sites: Vec<ParsedCifSite>,
}

/// Extracts a symmetry-expanded periodic [`Motif`] from a Crystallographic Information File (`.cif`).
///
/// Expands `_symmetry_equiv_pos_as_xyz` / `_space_group_symop_operation_xyz` operators, wraps
/// coordinates into `[0, 1)³`, deduplicates coincident periodic images (`< 0.15 Å`), and infers
/// per-site hybridization (`Sp2` planar vs. `Sp3` tetrahedral) from periodic covalent geometry.
pub fn import_cif_motif(name: &str, content: &str) -> Result<CifMotifInfo, ImportError> {
    let parsed = parse_cif_raw(content)?;
    if parsed.sites.is_empty() {
        return Err(ImportError::EmptyStructure("CIF Crystal"));
    }
    if !parsed.cell.is_valid() {
        return Err(ImportError::ParseLine {
            format: "CIF Crystal",
            line: 1,
            detail: "missing or degenerate unit-cell parameters (_cell_length_* / _cell_angle_*)"
                .to_string(),
        });
    }

    let basis = parsed.cell.basis_matrix();
    let inv_basis = basis.inverse();
    let ops: Vec<SymOp> = if parsed.symops.is_empty() {
        vec![SymOp::IDENTITY]
    } else {
        parsed.symops
    };
    let symop_count = ops.len();
    let asymmetric_sites = parsed.sites.len();

    let mut expanded: Vec<MotifSite> = Vec::with_capacity(asymmetric_sites * symop_count);
    for site in &parsed.sites {
        let base_frac = if let Some(f) = site.frac {
            DVec3::new(
                f.x.rem_euclid(1.0),
                f.y.rem_euclid(1.0),
                f.z.rem_euclid(1.0),
            )
        } else if let Some(c) = site.cart {
            let f = inv_basis * c;
            DVec3::new(
                f.x.rem_euclid(1.0),
                f.y.rem_euclid(1.0),
                f.z.rem_euclid(1.0),
            )
        } else {
            continue;
        };

        for &op in &ops {
            let f = op.apply(base_frac);
            if !is_duplicate_periodic_site(&expanded, &basis, f) {
                expanded.push(MotifSite {
                    element: site.element,
                    frac: f,
                    hybridization: Hybridization::Sp3,
                });
            }
        }
    }

    if expanded.is_empty() {
        return Err(ImportError::EmptyStructure("CIF Crystal"));
    }

    infer_motif_hybridizations(&parsed.cell, &mut expanded);

    let title = if name.trim().is_empty() {
        "CIF Crystal".to_string()
    } else {
        name.trim().to_string()
    };
    Ok(CifMotifInfo {
        motif: Motif {
            name: title,
            cell: parsed.cell,
            sites: expanded,
        },
        asymmetric_sites,
        symop_count,
        space_group: parsed.space_group,
    })
}

/// Parses a Crystallographic Information File (`.cif` / `.mcif`) into a single-cell [`Assembly`],
/// automatically expanding symmetry operations when fractional coordinates and symops are present.
pub(super) fn parse_cif(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
    let parsed = parse_cif_raw(content)?;
    if parsed.sites.is_empty() {
        return Err(ImportError::EmptyStructure("CIF Crystal"));
    }

    let basis = parsed.cell.basis_matrix();
    let has_frac_sym = parsed.has_explicit_cell
        && parsed.cell.is_valid()
        && parsed.symops.len() > 1
        && parsed.sites.iter().all(|s| s.frac.is_some());

    let mut asm = Assembly::new(name);
    let mut asym_to_part: BTreeMap<String, u16> = BTreeMap::new();
    let mut next_uid = 1u32;

    if has_frac_sym {
        let mut expanded_sites: Vec<(MotifSite, String)> = Vec::new();
        for site in &parsed.sites {
            let Some(f0) = site.frac else {
                continue;
            };
            let base_frac = DVec3::new(
                f0.x.rem_euclid(1.0),
                f0.y.rem_euclid(1.0),
                f0.z.rem_euclid(1.0),
            );
            for &op in &parsed.symops {
                let f = op.apply(base_frac);
                let dup = expanded_sites.iter().any(|(existing, _)| {
                    periodic_distance_sq(&basis, existing.frac, f) < 0.15 * 0.15
                });
                if !dup {
                    expanded_sites.push((
                        MotifSite {
                            element: site.element,
                            frac: f,
                            hybridization: Hybridization::Unassigned,
                        },
                        site.asym.clone(),
                    ));
                }
            }
        }
        let mut only_sites: Vec<MotifSite> = expanded_sites.iter().map(|(s, _)| *s).collect();
        infer_motif_hybridizations(&parsed.cell, &mut only_sites);
        for (site, (_, asym)) in only_sites.into_iter().zip(expanded_sites) {
            let pos = basis * site.frac;
            let next_pid = u16::try_from(asym_to_part.len()).unwrap_or(u16::MAX);
            let part_id = *asym_to_part.entry(asym).or_insert(next_pid);
            asm.atoms.push(Atom::new(
                [pos.x, pos.y, pos.z],
                site.element,
                site.hybridization,
                part_id,
                next_uid,
            ));
            next_uid = next_uid.saturating_add(1);
        }
    } else {
        for site in parsed.sites {
            let pos = if let Some(c) = site.cart {
                c
            } else if let Some(f) = site.frac {
                basis * f
            } else {
                continue;
            };
            let next_pid = u16::try_from(asym_to_part.len()).unwrap_or(u16::MAX);
            let part_id = *asym_to_part.entry(site.asym).or_insert(next_pid);
            asm.atoms.push(Atom::new(
                [pos.x, pos.y, pos.z],
                site.element,
                Hybridization::Unassigned,
                part_id,
                next_uid,
            ));
            next_uid = next_uid.saturating_add(1);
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

fn parse_cif_raw(content: &str) -> Result<ParsedCifRaw, ImportError> {
    let mut cell_a = 1.0_f64;
    let mut cell_b = 1.0_f64;
    let mut cell_c = 1.0_f64;
    let mut alpha_deg = 90.0_f64;
    let mut beta_deg = 90.0_f64;
    let mut gamma_deg = 90.0_f64;
    let mut has_a = false;
    let mut has_b = false;
    let mut has_c = false;
    let mut space_group: Option<String> = None;

    let lines: Vec<&str> = content.lines().collect();

    // First pass: extract scalar unit-cell parameters and space-group name anywhere in the file.
    for &raw in &lines {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut line_toks: Vec<String> = Vec::new();
        tokenize_cif_line(t, &mut line_toks);
        let key = line_toks.first().map(String::as_str).unwrap_or("");
        let val_str = line_toks.get(1).map(String::as_str);
        if matches!(
            key,
            "_symmetry_space_group_name_H-M"
                | "_space_group_name_H-M_alt"
                | "_space_group.name_H-M_alt"
                | "_symmetry.space_group_name_H-M"
        ) && let Some(sg) = val_str
            && !sg.is_empty()
            && sg != "."
            && sg != "?"
        {
            space_group = Some(sg.trim().to_string());
            continue;
        }
        if let Some(v) = val_str.and_then(parse_cif_float) {
            match key {
                "_cell_length_a" | "_cell.length_a" => {
                    cell_a = v;
                    has_a = true;
                }
                "_cell_length_b" | "_cell.length_b" => {
                    cell_b = v;
                    has_b = true;
                }
                "_cell_length_c" | "_cell.length_c" => {
                    cell_c = v;
                    has_c = true;
                }
                "_cell_angle_alpha" | "_cell.angle_alpha" => alpha_deg = v,
                "_cell_angle_beta" | "_cell.angle_beta" => beta_deg = v,
                "_cell_angle_gamma" | "_cell.angle_gamma" => gamma_deg = v,
                _ => {}
            }
        }
    }

    let mut symops: Vec<SymOp> = Vec::new();
    let mut sites: Vec<ParsedCifSite> = Vec::new();
    let mut idx = 0usize;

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
        if headers.is_empty() {
            continue;
        }

        let col_of = |names: &[&str]| -> Option<usize> {
            headers
                .iter()
                .position(|h| names.iter().any(|n| h.eq_ignore_ascii_case(n)))
        };

        // Symmetry operations loop (`_symmetry_equiv_pos_as_xyz` / `_space_group_symop_operation_xyz`)
        if let Some(sym_col) = col_of(&[
            "_symmetry_equiv_pos_as_xyz",
            "_space_group_symop_operation_xyz",
            "_space_group_symop.operation_xyz",
            "_symmetry_equiv.pos_as_xyz",
        ]) {
            let n_cols = headers.len();
            let mut row_tokens: Vec<String> = Vec::with_capacity(n_cols);
            while idx < lines.len() {
                let trimmed = lines.get(idx).copied().unwrap_or("").trim();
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
                    if let Some(expr) = row.get(sym_col)
                        && let Some(op) = parse_symop_xyz(expr)
                    {
                        symops.push(op);
                    }
                }
                idx += 1;
            }
            continue;
        }

        let is_atom_site = headers
            .iter()
            .any(|h| h.starts_with("_atom_site_") || h.starts_with("_atom_site."));
        if !is_atom_site {
            continue;
        }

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
            let trimmed = lines.get(idx).copied().unwrap_or("").trim();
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

                let cart = if let Some((cx_i, cy_i, cz_i)) = cart_cols {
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
                    Some(DVec3::new(x, y, z))
                } else {
                    None
                };

                let frac = if let Some((fx_i, fy_i, fz_i)) = fract_cols {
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
                    Some(DVec3::new(fx, fy, fz))
                } else {
                    None
                };

                if cart.is_none() && frac.is_none() {
                    return Err(ImportError::ParseLine {
                        format: "CIF Crystal",
                        line: idx + 1,
                        detail: "atom_site loop missing Cartn or fract coordinates".to_string(),
                    });
                }

                let asym = asym_col
                    .and_then(|c| row.get(c))
                    .map(String::as_str)
                    .filter(|s| !s.is_empty() && *s != "." && *s != "?")
                    .unwrap_or("A")
                    .to_string();

                sites.push(ParsedCifSite {
                    element: el,
                    frac,
                    cart,
                    asym,
                });
            }
            idx += 1;
        }
    }

    Ok(ParsedCifRaw {
        cell: UnitCell {
            a: cell_a,
            b: cell_b,
            c: cell_c,
            alpha_deg,
            beta_deg,
            gamma_deg,
        },
        has_explicit_cell: has_a && has_b && has_c,
        space_group,
        symops,
        sites,
    })
}

/// Parses one affine CIF symmetry triplet such as `"-x+1/2, y-x, z+1/3"`.
fn parse_symop_xyz(raw: &str) -> Option<SymOp> {
    let mut parts = raw.split(',');
    let r0 = parse_symop_component(parts.next()?)?;
    let r1 = parse_symop_component(parts.next()?)?;
    let r2 = parse_symop_component(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(SymOp {
        mat: DMat3::from_cols(
            DVec3::new(r0.0, r1.0, r2.0),
            DVec3::new(r0.1, r1.1, r2.1),
            DVec3::new(r0.2, r1.2, r2.2),
        ),
        shift: DVec3::new(r0.3, r1.3, r2.3),
    })
}

/// Parses one component `cx*x + cy*y + cz*z + shift` (e.g. `"1/2-x+y"`).
fn parse_symop_component(expr: &str) -> Option<(f64, f64, f64, f64)> {
    let compact: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    let bytes = compact.as_bytes();
    let mut i = 0usize;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut shift = 0.0_f64;

    while i < bytes.len() {
        let mut sign = 1.0_f64;
        if let Some(&b) = bytes.get(i) {
            if b == b'+' {
                i += 1;
            } else if b == b'-' {
                sign = -1.0;
                i += 1;
            }
        }
        let start = i;
        while let Some(&b) = bytes.get(i) {
            if b == b'+' || b == b'-' {
                break;
            }
            i += 1;
        }
        let term = compact.get(start..i)?;
        if term.is_empty() {
            return None;
        }
        let lower = term.to_ascii_lowercase();
        let last_ch = lower.chars().last()?;
        if matches!(last_ch, 'x'..='z') {
            let prefix = lower.get(..lower.len().saturating_sub(1))?;
            let prefix = prefix.trim_end_matches('*');
            let coeff = if prefix.is_empty() {
                1.0
            } else {
                parse_rational_or_float(prefix)?
            };
            match last_ch {
                'x' => cx += sign * coeff,
                'y' => cy += sign * coeff,
                'z' => cz += sign * coeff,
                _ => {}
            }
        } else {
            shift += sign * parse_rational_or_float(&lower)?;
        }
    }
    Some((cx, cy, cz, shift))
}

fn parse_rational_or_float(s: &str) -> Option<f64> {
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num: f64 = num_s.parse().ok()?;
        let den: f64 = den_s.parse().ok()?;
        if den.abs() < 1e-12 || !num.is_finite() || !den.is_finite() {
            return None;
        }
        Some(num / den)
    } else {
        s.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

fn periodic_distance_sq(basis: &DMat3, fa: DVec3, fb: DVec3) -> f64 {
    let mut df = fb - fa;
    df.x -= df.x.round();
    df.y -= df.y.round();
    df.z -= df.z.round();
    (basis * df).length_squared()
}

fn is_duplicate_periodic_site(sites: &[MotifSite], basis: &DMat3, cand: DVec3) -> bool {
    sites
        .iter()
        .any(|s| periodic_distance_sq(basis, s.frac, cand) < 0.15 * 0.15)
}

/// Infers covalent hybridization (`Sp3`, `Sp2`, `Sp`, `Terminal`) for each periodic [`MotifSite`]
/// by measuring covalent neighbors across the `3×3×3` periodic image shell.
fn infer_motif_hybridizations(cell: &UnitCell, sites: &mut [MotifSite]) {
    let basis = cell.basis_matrix();
    let n = sites.len();
    let mut inferred = vec![Hybridization::Sp3; n];

    for (i, si) in sites.iter().enumerate() {
        if matches!(si.element, Element::H | Element::F | Element::Cl) {
            if let Some(slot) = inferred.get_mut(i) {
                *slot = Hybridization::Terminal;
            }
            continue;
        }
        let pi = basis * si.frac;
        let ri = si.element.covalent_radius_angstrom();
        let mut nb_dirs: Vec<DVec3> = Vec::new();

        for dx in -1..=1_i32 {
            for dy in -1..=1_i32 {
                for dz in -1..=1_i32 {
                    let shift = DVec3::new(f64::from(dx), f64::from(dy), f64::from(dz));
                    for (j, sj) in sites.iter().enumerate() {
                        if i == j && dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let pj = basis * (sj.frac + shift);
                        let delta = pj - pi;
                        let d2 = delta.length_squared();
                        let max_b = 1.22 * (ri + sj.element.covalent_radius_angstrom());
                        if d2 > 0.36 && d2 <= max_b * max_b {
                            nb_dirs.push(delta / d2.sqrt());
                        }
                    }
                }
            }
        }

        let hyb = match nb_dirs.len() {
            0 => Hybridization::Sp3,
            1 => Hybridization::Terminal,
            2 => {
                if matches!(si.element, Element::O | Element::S) {
                    Hybridization::Sp3
                } else {
                    let cos_t = nb_dirs
                        .first()
                        .zip(nb_dirs.get(1))
                        .map_or(0.0, |(a, b)| a.dot(*b).clamp(-1.0, 1.0));
                    if cos_t.acos().to_degrees() > 155.0 {
                        Hybridization::Sp
                    } else {
                        Hybridization::Sp2
                    }
                }
            }
            3 => {
                let mut angle_sum = 0.0_f64;
                for a in 0..3 {
                    for b in (a + 1)..3 {
                        if let (Some(va), Some(vb)) = (nb_dirs.get(a), nb_dirs.get(b)) {
                            angle_sum += va.dot(*vb).clamp(-1.0, 1.0).acos().to_degrees();
                        }
                    }
                }
                if angle_sum >= 345.0 {
                    Hybridization::Sp2
                } else {
                    Hybridization::Sp3
                }
            }
            _ => Hybridization::Sp3,
        };
        if let Some(slot) = inferred.get_mut(i) {
            *slot = hyb;
        }
    }

    for (site, hyb) in sites.iter_mut().zip(inferred) {
        site.hybridization = hyb;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{BuildBudget, CrystalFrame, materialize_crystal};
    use crate::volume::VolumeExpr;

    #[test]
    fn cif_symmetry_expansion_reconstructs_hexagonal_bn_and_infers_sp2() {
        let cif = r#"
data_hBN
_symmetry_space_group_name_H-M 'P 63/m m c'
_cell_length_a 2.504
_cell_length_b 2.504
_cell_length_c 6.661
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-y, x-y, z'
'-x+y, -x, z'
'-x, -y, z+1/2'
'y, -x+y, z+1/2'
'x-y, x, z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
B1 B 0.333333 0.666667 0.25
N1 N 0.666667 0.333333 0.25
"#;
        let info = import_cif_motif("h-BN", cif).unwrap();
        assert_eq!(info.asymmetric_sites, 2);
        assert_eq!(info.symop_count, 6);
        assert_eq!(info.space_group.as_deref(), Some("P 63/m m c"));
        assert_eq!(info.motif.sites.len(), 4);
        assert_eq!(info.motif.formula(), "B2 N2");
        assert!(
            info.motif
                .sites
                .iter()
                .all(|s| s.hybridization == Hybridization::Sp2),
            "h-BN sites must auto-classify as planar Sp2: {:?}",
            info.motif.sites
        );

        let frame = CrystalFrame::new(info.motif);
        let slab = VolumeExpr::aabb(DVec3::ZERO, DVec3::new(10.0, 10.0, 10.0));
        let atoms = materialize_crystal(&frame, &slab, 0, 1, &BuildBudget::default()).unwrap();
        assert!(atoms.len() > 80 && atoms.len() < 160, "got {}", atoms.len());
    }

    #[test]
    fn cif_symmetry_expansion_reconstructs_trigonal_alpha_quartz() {
        let cif = r#"
data_alpha_quartz
_space_group_name_H-M_alt 'P 31 2 1'
_cell_length_a 4.916
_cell_length_b 4.916
_cell_length_c 5.405
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_space_group_symop_operation_xyz
'x, y, z'
'-y, x-y, z+1/3'
'-x+y, -x, z+2/3'
'x-y, -y, -z'
'-x, -x+y, -z+2/3'
'y, x, -z+1/3'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0.4697 0.0000 0.0000
O1 O 0.4135 0.2669 0.8809
"#;
        let info = import_cif_motif("Alpha Quartz", cif).unwrap();
        assert_eq!(info.asymmetric_sites, 2);
        assert_eq!(info.symop_count, 6);
        assert_eq!(info.motif.sites.len(), 9);
        assert_eq!(info.motif.formula(), "O6 Si3");
    }
}

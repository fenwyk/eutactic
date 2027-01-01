//! MDL Molfile / SDfile (`.mol` / `.sdf`, V2000) atomic structure parser.

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, BondOrder, Element, Hybridization};

use super::{ImportError, add_undirected_bond, parse_f64_col};

/// Parses an MDL V2000 `.mol` / `.sdf` structure (first record in multi-molecule SDF files).
pub(super) fn parse_mol_sdf(
    name: &str,
    content: &str,
) -> Result<(Assembly, bool, usize), ImportError> {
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

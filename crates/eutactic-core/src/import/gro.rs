//! GROMACS coordinate (`.gro`) atomic structure parser.

use std::collections::BTreeMap;

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, Hybridization};

use super::pdb::infer_pdb_element;
use super::{ImportError, parse_f64_col};

/// Parses a GROMACS `.gro` coordinate file (converting nanometers to Ångströms).
pub(super) fn parse_gro(name: &str, content: &str) -> Result<(Assembly, bool, usize), ImportError> {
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

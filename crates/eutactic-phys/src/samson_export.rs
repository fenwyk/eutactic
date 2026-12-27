//! First-class **SAMSON** handoff exporter: streaming TRIPOS `.mol2` (exact SYBYL atom types,
//! explicit bond orders `1/2/3/ar`, and named `@<TRIPOS>SUBSTRUCTURE` part hierarchy) plus a
//! drop-in SAMSON Python setup script locking frozen anchors and reporting authored kinematic mates.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufWriter, Write as IoWrite};
use std::path::Path;

use eutactic_core::{
    Assembly, AtomFlags, BondOrder, Element, Hybridization, KinematicMate, RigidTransform,
};
use serde::{Deserialize, Serialize};

use crate::lammps::{PhysError, part_transforms_for_assembly};
use crate::topology_export::write_pdb_file;

/// Summary metrics returned by [`write_samson_bundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamsonExportReport {
    /// Number of exported atoms.
    pub atoms: usize,
    /// Number of exported covalent bonds (with explicit bond orders).
    pub bonds: usize,
    /// Number of named assembly parts / substructures preserved.
    pub parts: usize,
    /// Number of frozen anchor atoms pinned in the companion SAMSON setup script.
    pub frozen_atoms: usize,
    /// Total bytes written to the `.mol2` structure file.
    pub mol2_bytes: u64,
}

struct CountingWriter<W> {
    inner: W,
    bytes: u64,
}

impl<W: IoWrite> IoWrite for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes = self.bytes.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Exact SYBYL atom type for TRIPOS `.mol2` so SAMSON UFF / Brenner / Interactive Modeling
/// preserves every sp3/sp2/sp hybridization without manual re-typing.
#[must_use]
pub const fn sybyl_atom_type(el: Element, hyb: Hybridization) -> &'static str {
    match (el, hyb) {
        (Element::C, Hybridization::Sp2) => "C.2",
        (Element::C, Hybridization::Sp) => "C.1",
        (Element::C, _) => "C.3",
        (Element::H, _) => "H",
        (Element::Si, _) => "Si",
        (Element::Ge, _) => "Ge",
        (Element::N, Hybridization::Sp2) => "N.2",
        (Element::N, Hybridization::Sp) => "N.1",
        (Element::N, _) => "N.3",
        (Element::O, Hybridization::Sp2) => "O.2",
        (Element::O, _) => "O.3",
        (Element::F, _) => "F",
        (Element::S, Hybridization::Sp2) => "S.2",
        (Element::S, _) => "S.3",
        (Element::P, _) => "P.3",
        (Element::Al, _) => "Al",
        (Element::B, _) => "B",
        (Element::Cl, _) => "Cl",
    }
}

#[must_use]
const fn mol2_bond_order_str(order: BondOrder) -> &'static str {
    match order {
        BondOrder::Single | BondOrder::Reconstructed => "1",
        BondOrder::Double => "2",
        BondOrder::Triple => "3",
        BondOrder::Aromatic => "ar",
    }
}

fn sanitize_substruct_name(pid: u16, name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else if ch.is_whitespace() && !out.ends_with('_') {
            out.push('_');
        }
        if out.len() >= 18 {
            break;
        }
    }
    let clean = out.trim_matches('_');
    if clean.is_empty() {
        format!("PART_{pid}")
    } else {
        clean.to_string()
    }
}

/// Streams a TRIPOS `.mol2` file with exact SYBYL atom types, explicit bond orders, and per-part
/// `@<TRIPOS>SUBSTRUCTURE` hierarchy directly into `writer` with constant `O(1)` extra RAM.
pub fn write_mol2_to<W: IoWrite>(
    assembly: &Assembly,
    writer: W,
) -> Result<(u64, usize), PhysError> {
    if assembly.atoms.is_empty() {
        return Err(PhysError::EmptyAssembly);
    }
    let transforms = part_transforms_for_assembly(assembly);

    let mut bond_count = 0usize;
    let mut part_first_atom: BTreeMap<u16, usize> = BTreeMap::new();
    for (idx, atom) in assembly.atoms.iter().enumerate() {
        part_first_atom.entry(atom.part_id).or_insert(idx + 1);
        for bond in &atom.bonds {
            let nb = bond.target();
            if nb > idx {
                bond_count += 1;
            }
        }
    }

    let mut substruct_index: BTreeMap<u16, (usize, String)> = BTreeMap::new();
    for (sidx, (&pid, _)) in part_first_atom.iter().enumerate() {
        let name = assembly
            .parts
            .iter()
            .find(|p| p.id == pid)
            .map_or("part", |p| p.name.as_str());
        substruct_index.insert(pid, (sidx + 1, sanitize_substruct_name(pid, name)));
    }

    let mut out = CountingWriter {
        inner: writer,
        bytes: 0,
    };

    writeln!(out, "@<TRIPOS>MOLECULE")?;
    writeln!(out, "{}", assembly.name)?;
    writeln!(
        out,
        "{} {} {} 0 0",
        assembly.atoms.len(),
        bond_count,
        substruct_index.len()
    )?;
    writeln!(out, "SMALL")?;
    writeln!(out, "NO_CHARGES")?;
    writeln!(out, "Generated by eutactic (SAMSON-ready TRIPOS MOL2)")?;
    writeln!(out)?;

    writeln!(out, "@<TRIPOS>ATOM")?;
    for (idx, atom) in assembly.atoms.iter().enumerate() {
        let tf = transforms
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(RigidTransform::IDENTITY);
        let p = tf.rotation * atom.position() + tf.translation;
        let (subst_id, subst_name) = substruct_index
            .get(&atom.part_id)
            .map_or((1usize, "PART_0"), |(i, n)| (*i, n.as_str()));
        let atom_name = format!("{}{}", atom.element.symbol(), (idx + 1) % 10_000);
        let sybyl = sybyl_atom_type(atom.element, atom.hybridization);
        writeln!(
            out,
            "{:>7} {:<8} {:>10.4} {:>10.4} {:>10.4} {:<6} {:>4} {:<18} {:>8.4}",
            idx + 1,
            atom_name,
            p.x,
            p.y,
            p.z,
            sybyl,
            subst_id,
            subst_name,
            0.0_f64
        )?;
    }

    writeln!(out, "@<TRIPOS>BOND")?;
    let mut b_id = 0usize;
    for (idx, atom) in assembly.atoms.iter().enumerate() {
        for bond in &atom.bonds {
            let nb = bond.target();
            if nb > idx {
                b_id += 1;
                writeln!(
                    out,
                    "{:>7} {:>7} {:>7} {}",
                    b_id,
                    idx + 1,
                    nb + 1,
                    mol2_bond_order_str(bond.order())
                )?;
            }
        }
    }

    writeln!(out, "@<TRIPOS>SUBSTRUCTURE")?;
    for (&pid, &root_atom) in &part_first_atom {
        let (subst_id, subst_name) = substruct_index
            .get(&pid)
            .map_or((1usize, "PART_0"), |(i, n)| (*i, n.as_str()));
        let chain = (b'A' + ((subst_id - 1) % 26) as u8) as char;
        writeln!(
            out,
            "{:>4} {:<18} {:>7} RESIDUE {:>4} {} {} 0 ROOT",
            subst_id, subst_name, root_atom, subst_id, chain, subst_name
        )?;
    }

    out.flush()?;
    Ok((out.bytes, bond_count))
}

/// Renders a TRIPOS `.mol2` string in memory (ideal for `wasm32` downloads and small/medium assemblies).
pub fn export_mol2_string(assembly: &Assembly) -> Result<String, PhysError> {
    let mut buf = Vec::with_capacity(assembly.atoms.len().saturating_mul(96));
    let _ = write_mol2_to(assembly, &mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Streams a TRIPOS `.mol2` file directly to `path`.
pub fn write_mol2_file(assembly: &Assembly, path: &Path) -> Result<(u64, usize), PhysError> {
    let file = std::fs::File::create(path)?;
    let writer = BufWriter::with_capacity(1024 * 1024, file);
    write_mol2_to(assembly, writer)
}

/// Generates a drop-in **SAMSON Python Scripting** setup script that imports the exported `.mol2`,
/// locks frozen anchor atoms (`setMobileFlag(False)`), and prints authored kinematic mate axes and
/// recommended simulator choices (Brenner vs UFF).
#[must_use]
pub fn generate_samson_setup_script(assembly: &Assembly, mol2_filename: &str) -> String {
    let mut frozen_ranges: Vec<(usize, usize)> = Vec::new();
    let mut part_ranges: BTreeMap<u16, Vec<(usize, usize)>> = BTreeMap::new();
    let mut has_heteroatom = false;

    for (idx, atom) in assembly.atoms.iter().enumerate() {
        let serial = idx + 1;
        if !matches!(atom.element, Element::C | Element::H) {
            has_heteroatom = true;
        }
        if atom.flags.contains(AtomFlags::FROZEN) {
            if let Some(last) = frozen_ranges.last_mut()
                && last.1 + 1 == serial
            {
                last.1 = serial;
            } else {
                frozen_ranges.push((serial, serial));
            }
        }
        let pr = part_ranges.entry(atom.part_id).or_default();
        if let Some(last) = pr.last_mut()
            && last.1 + 1 == serial
        {
            last.1 = serial;
        } else {
            pr.push((serial, serial));
        }
    }

    let recommended_sim = if has_heteroatom {
        "Universal Force Field (UFF) + FIRE / Langevin (heteroatomic system)"
    } else {
        "Brenner (REBO) + FIRE / Langevin (hydrocarbon / diamondoid system)"
    };

    let mut py = String::with_capacity(2048);
    let _ = writeln!(
        py,
        "\"\"\"SAMSON Python setup script generated by eutactic."
    );
    let _ = writeln!(
        py,
        "Assembly: {} ({} atoms)",
        assembly.name,
        assembly.atoms.len()
    );
    let _ = writeln!(py, "Recommended SAMSON simulator: {recommended_sim}");
    let _ = writeln!(py, "Run inside SAMSON -> Home -> Python Scripting.");
    let _ = writeln!(py, "\"\"\"");
    let _ = writeln!(py, "from pathlib import Path");
    let _ = writeln!(py, "import samson");
    let _ = writeln!(py);
    let _ = writeln!(
        py,
        "MOL2_PATH = str(Path(__file__).with_name({mol2_filename:?}))"
    );
    let _ = writeln!(py, "FROZEN_SERIAL_RANGES = [");
    for &(a, b) in &frozen_ranges {
        let _ = writeln!(py, "    ({a}, {b}),");
    }
    let _ = writeln!(py, "]");
    let _ = writeln!(py);
    let _ = writeln!(py, "PARTS = [");
    for (&pid, ranges) in &part_ranges {
        let meta = assembly.parts.iter().find(|p| p.id == pid);
        let name = meta.map_or("Part", |p| p.name.as_str());
        let frozen = meta.is_some_and(|p| p.frozen);
        let _ = writeln!(
            py,
            "    {{\"id\": {pid}, \"name\": {name:?}, \"frozen\": {}, \"ranges\": {:?}}},",
            if frozen { "True" } else { "False" },
            ranges
        );
    }
    let _ = writeln!(py, "]");
    let _ = writeln!(py);
    let _ = writeln!(py, "MATES = [");
    for mate in &assembly.mates {
        match mate {
            KinematicMate::Fixed { name, part_id } => {
                let _ = writeln!(
                    py,
                    "    {{\"kind\": \"fixed\", \"name\": {name:?}, \"part_id\": {part_id}}},"
                );
            }
            KinematicMate::Revolute {
                name,
                part_id,
                axis_origin,
                axis_dir,
                ..
            } => {
                let _ = writeln!(
                    py,
                    "    {{\"kind\": \"revolute\", \"name\": {name:?}, \"part_id\": {part_id}, \"origin_a\": [{:.4}, {:.4}, {:.4}], \"axis\": [{:.6}, {:.6}, {:.6}]}},",
                    axis_origin.x, axis_origin.y, axis_origin.z, axis_dir.x, axis_dir.y, axis_dir.z
                );
            }
            KinematicMate::Prismatic {
                name,
                part_id,
                axis_dir,
                min_angstrom,
                max_angstrom,
                ..
            } => {
                let _ = writeln!(
                    py,
                    "    {{\"kind\": \"prismatic\", \"name\": {name:?}, \"part_id\": {part_id}, \"axis\": [{:.6}, {:.6}, {:.6}], \"stroke_a\": [{:.3}, {:.3}]}},",
                    axis_dir.x, axis_dir.y, axis_dir.z, min_angstrom, max_angstrom
                );
            }
            KinematicMate::Helical {
                name,
                part_id,
                axis_origin,
                axis_dir,
                pitch_angstrom,
                ..
            } => {
                let _ = writeln!(
                    py,
                    "    {{\"kind\": \"helical\", \"name\": {name:?}, \"part_id\": {part_id}, \"origin_a\": [{:.4}, {:.4}, {:.4}], \"axis\": [{:.6}, {:.6}, {:.6}], \"pitch_a\": {:.3}}},",
                    axis_origin.x,
                    axis_origin.y,
                    axis_origin.z,
                    axis_dir.x,
                    axis_dir.y,
                    axis_dir.z,
                    pitch_angstrom
                );
            }
        }
    }
    let _ = writeln!(py, "]");
    let _ = writeln!(py);
    let _ = writeln!(py, "def is_frozen(serial_1based: int) -> bool:");
    let _ = writeln!(
        py,
        "    return any(lo <= serial_1based <= hi for lo, hi in FROZEN_SERIAL_RANGES)"
    );
    let _ = writeln!(py);
    let _ = writeln!(py, "def setup_eutactic_assembly():");
    let _ = writeln!(py, "    samson.Facade.SAMSON.importFromFile(MOL2_PATH)");
    let _ = writeln!(py, "    doc = samson.Facade.SAMSON.getActiveDocument()");
    let _ = writeln!(py, "    atoms = doc.getNodes('node.type atom')");
    let _ = writeln!(py, "    locked = 0");
    let _ = writeln!(py, "    for idx, atom in enumerate(atoms, start=1):");
    let _ = writeln!(py, "        if is_frozen(idx):");
    let _ = writeln!(py, "            atom.setMobileFlag(False)");
    let _ = writeln!(py, "            locked += 1");
    let _ = writeln!(
        py,
        "    print(f'eutactic -> SAMSON ready: {{len(atoms)}} atoms, {{locked}} frozen anchors, {{len(PARTS)}} parts, {{len(MATES)}} mates.')"
    );
    let _ = writeln!(py, "    print('Recommended simulator: {recommended_sim}')");
    let _ = writeln!(py);
    let _ = writeln!(py, "if __name__ == '__main__':");
    let _ = writeln!(py, "    setup_eutactic_assembly()");
    py
}

/// Streams a complete SAMSON handoff bundle (`<slug>.mol2`, `<slug>.pdb`, `<slug>_samson_setup.py`,
/// and `manifest.json`) into `dir`.
pub fn write_samson_bundle(
    assembly: &Assembly,
    slug: &str,
    dir: &Path,
) -> Result<SamsonExportReport, PhysError> {
    if assembly.atoms.is_empty() {
        return Err(PhysError::EmptyAssembly);
    }
    std::fs::create_dir_all(dir)?;
    let clean_slug = if slug.trim().is_empty() {
        "eutactic_assembly"
    } else {
        slug.trim()
    };
    let mol2_name = format!("{clean_slug}.mol2");
    let pdb_name = format!("{clean_slug}.pdb");
    let py_name = format!("{clean_slug}_samson_setup.py");

    let (mol2_bytes, bonds) = write_mol2_file(assembly, &dir.join(&mol2_name))?;
    let _ = write_pdb_file(assembly, &dir.join(&pdb_name))?;
    let py_src = generate_samson_setup_script(assembly, &mol2_name);
    std::fs::write(dir.join(&py_name), py_src)?;

    let frozen_atoms = assembly
        .atoms
        .iter()
        .filter(|a| a.flags.contains(AtomFlags::FROZEN))
        .count();
    let report = SamsonExportReport {
        atoms: assembly.atoms.len(),
        bonds,
        parts: assembly.parts.len().max(1),
        frozen_atoms,
        mol2_bytes,
    };
    if let Ok(json) = serde_json::to_string_pretty(&report) {
        std::fs::write(dir.join("manifest.json"), json)?;
    }
    Ok(report)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use eutactic_core::{Atom, PartMeta};
    use glam::DVec3;

    use super::*;

    #[test]
    fn samson_mol2_and_setup_script_preserve_sybyl_types_bond_orders_and_anchors() {
        let mut asm = Assembly::new("Heteroatomic SAMSON Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Anchored Housing".to_string(),
            material_summary: "C/Si/F".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "CNT Rotor".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = a0.flags.with(AtomFlags::FROZEN);
        let mut a1 = Atom::new([1.35, 0.0, 0.0], Element::F, Hybridization::Sp3, 0, 2);
        a1.flags = a1.flags.with(AtomFlags::FROZEN);
        let a2 = Atom::new([5.0, 0.0, 0.0], Element::C, Hybridization::Sp2, 1, 3);
        let a3 = Atom::new([6.42, 0.0, 0.0], Element::C, Hybridization::Sp2, 1, 4);
        asm.atoms.extend([a0, a1, a2, a3]);
        asm.atoms[0].add_bond(1, BondOrder::Single);
        asm.atoms[1].add_bond(0, BondOrder::Single);
        asm.atoms[2].add_bond(3, BondOrder::Aromatic);
        asm.atoms[3].add_bond(2, BondOrder::Aromatic);
        asm.mates.push(KinematicMate::Revolute {
            name: "Rotor".to_string(),
            part_id: 1,
            axis_origin: DVec3::ZERO,
            axis_dir: DVec3::Z,
            angle_deg: 0.0,
            min_deg: -180.0,
            max_deg: 180.0,
        });

        let mol2 = export_mol2_string(&asm).expect("mol2 export");
        assert!(mol2.contains("@<TRIPOS>MOLECULE"));
        assert!(mol2.contains("4 2 2 0 0"));
        assert!(mol2.contains("C.3"));
        assert!(mol2.contains("C.2"));
        assert!(mol2.contains("ar"));
        assert!(mol2.contains("Anchored_Housing"));
        assert!(mol2.contains("CNT_Rotor"));

        let py = generate_samson_setup_script(&asm, "bearing.mol2");
        assert!(py.contains("(1, 2),"));
        assert!(py.contains("setMobileFlag(False)"));
        assert!(py.contains("Universal Force Field (UFF)"));
        assert!(py.contains("\"kind\": \"revolute\""));
    }
}

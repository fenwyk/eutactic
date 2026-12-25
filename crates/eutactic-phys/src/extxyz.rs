//! Extended XYZ (`.xyz` / `.extxyz`) exporter compatible with OVITO, VMD, ASE, and MLIPs.

use std::fmt::Write as _;

use eutactic_core::{Assembly, AtomFlags, DrcReport};

/// Serializes `assembly` (at its current posed coordinates) to Extended XYZ format.
#[must_use]
pub fn export_extxyz(assembly: &Assembly, drc: Option<&DrcReport>) -> String {
    let positions = assembly.posed_positions();
    let mut out = String::with_capacity(assembly.atoms.len() * 64 + 256);
    let _ = writeln!(out, "{}", assembly.atoms.len());
    let _ = writeln!(
        out,
        "Properties=species:S:1:pos:R:3:part_id:I:1:frozen:I:1:clearance_A:R:1 comment=\"eutactic: {}\"",
        assembly.name.replace('"', "'")
    );
    for (idx, (atom, pos)) in assembly.atoms.iter().zip(positions.iter()).enumerate() {
        let frozen = i32::from(atom.flags.contains(AtomFlags::FROZEN));
        let clearance = drc
            .and_then(|r| r.per_atom_clearance_angstrom.get(idx).copied())
            .filter(|c| c.is_finite())
            .unwrap_or(-1.0);
        let _ = writeln!(
            out,
            "{} {:.6} {:.6} {:.6} {} {} {:.4}",
            atom.element.symbol(),
            pos.x,
            pos.y,
            pos.z,
            atom.part_id,
            frozen,
            clearance
        );
    }
    out
}

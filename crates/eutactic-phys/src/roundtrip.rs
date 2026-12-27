//! Relaxed-structure round-trip verification (`LAMMPS` / `SAMSON` → `eutactic`).
//!
//! Compares an external relaxed structure (`.mol2`, `.pdb`, `.xyz`, `.data`, `.gro`, `.cif`,
//! `.mmp`, `.sdf`, or the final frame of a `.lammpstrj` trajectory) against the ideal CAD
//! [`Assembly`], reporting overall/per-part RMSD, max atomic drift, covalent bond-graph changes
//! (cold-welds / fractures), and before→after Atomic DRC & clearance deltas.

use std::collections::BTreeMap;

use eutactic_core::{
    Assembly, DEFAULT_DYNAMIC_BOND_SCALE, DrcConfig, DrcReport, ImportOptions, diff_dynamic_bonds,
    import_structure_str, infer_dynamic_bonds, run_drc,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::trajectory::parse_lammps_dump;

/// High-level engineering verification status for a relaxed-structure round-trip check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoundTripVerdict {
    /// Zero new DRC errors, zero unintended bond rearrangements, and low RMSD drift.
    Intact,
    /// Geometry remained covalently intact with zero DRC errors, but drifted noticeably (`> 0.35 Å` RMSD or `> 1.0 Å` max).
    DriftWarning,
    /// Unintended covalent bond formation/cleavage or post-relaxation Atomic DRC errors detected.
    StructuralFailure,
}

impl RoundTripVerdict {
    /// Plain-language status label for UI badges and reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Intact => "Intact (Pass)",
            Self::DriftWarning => "Geometry Drift Warning",
            Self::StructuralFailure => "Structural Failure",
        }
    }
}

/// Per-part RMSD, max displacement, and center-of-mass drift statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartDriftRow {
    /// Part identifier.
    pub part_id: u16,
    /// Plain-language part name.
    pub name: String,
    /// Number of atoms belonging to this part.
    pub atom_count: usize,
    /// Root-mean-square atomic displacement (`Å`).
    pub rmsd_a: f64,
    /// Maximum single-atom displacement (`Å`).
    pub max_disp_a: f64,
    /// Center-of-mass translation magnitude (`Å`).
    pub com_shift_a: f64,
}

/// Quantitative comparison report between the ideal CAD [`Assembly`] and an external relaxed structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxedComparisonReport {
    /// Source filename imported for verification.
    pub source_filename: String,
    /// Number of compared atoms.
    pub atom_count: usize,
    /// Overall root-mean-square displacement (`Å`).
    pub overall_rmsd_a: f64,
    /// 95th-percentile single-atom displacement (`Å`).
    pub p95_disp_a: f64,
    /// Maximum single-atom displacement (`Å`).
    pub max_disp_a: f64,
    /// Zero-based index of the atom with the largest displacement.
    pub max_disp_atom_idx: usize,
    /// Number of new covalent bonds formed during external relaxation (potential cold-welds).
    pub bonds_formed: usize,
    /// Number of covalent bonds broken during external relaxation (potential fractures).
    pub bonds_broken: usize,
    /// Atomic DRC error count on the ideal CAD assembly.
    pub cad_drc_errors: usize,
    /// Atomic DRC error count after applying the relaxed coordinates.
    pub relaxed_drc_errors: usize,
    /// Minimum inter-part clearance on the ideal CAD assembly (`Å`).
    pub cad_min_clearance_a: Option<f64>,
    /// Minimum inter-part clearance after external relaxation (`Å`).
    pub relaxed_min_clearance_a: Option<f64>,
    /// Per-part drift breakdown.
    pub parts: Vec<PartDriftRow>,
    /// Overall engineering pass/warn/fail verdict.
    pub verdict: RoundTripVerdict,
    /// Relaxed atomic coordinates (`Å`, matching `assembly.atoms` order) ready for one-click apply.
    #[serde(skip)]
    pub relaxed_positions: Vec<[f64; 3]>,
    /// Per-atom displacement magnitudes (`Å`, matching `assembly.atoms` order) for the 3D Relaxed Drift lens.
    #[serde(skip)]
    pub per_atom_disp_a: Vec<f32>,
}

/// Parses an external relaxed structure (or final `.lammpstrj` frame) and compares it against `cad`.
pub fn compare_relaxed_structure(
    cad: &Assembly,
    relaxed_text: &str,
    filename: &str,
) -> Result<RelaxedComparisonReport, String> {
    if cad.atoms.is_empty() {
        return Err("Active assembly is empty.".to_string());
    }
    let relaxed_coords = extract_relaxed_coords(relaxed_text, filename)?;
    if relaxed_coords.len() != cad.atoms.len() {
        return Err(format!(
            "Atom count mismatch: active assembly has {} atoms, but '{filename}' has {} atoms.",
            cad.atoms.len(),
            relaxed_coords.len()
        ));
    }

    let cad_posed = cad.posed_positions();
    let mut displacements = Vec::with_capacity(cad.atoms.len());
    let mut sum_sq = 0.0_f64;
    let mut max_disp_a = 0.0_f64;
    let mut max_disp_atom_idx = 0usize;

    // Accumulate per-part drift statistics.
    let mut part_acc: BTreeMap<u16, (usize, f64, f64, DVec3, DVec3)> = BTreeMap::new();
    for (idx, (atom, (&p_cad, &p_rel))) in cad
        .atoms
        .iter()
        .zip(cad_posed.iter().zip(relaxed_coords.iter()))
        .enumerate()
    {
        let pr = DVec3::from_array(p_rel);
        let d = (pr - p_cad).length();
        displacements.push(d);
        sum_sq += d * d;
        if d > max_disp_a {
            max_disp_a = d;
            max_disp_atom_idx = idx;
        }
        let entry = part_acc
            .entry(atom.part_id)
            .or_insert((0, 0.0, 0.0, DVec3::ZERO, DVec3::ZERO));
        entry.0 += 1;
        entry.1 += d * d;
        if d > entry.2 {
            entry.2 = d;
        }
        entry.3 += p_cad;
        entry.4 += pr;
    }

    let overall_rmsd_a = (sum_sq / (cad.atoms.len() as f64)).sqrt();
    let per_atom_disp_a: Vec<f32> = displacements.iter().map(|&d| d as f32).collect();
    displacements.sort_by(f64::total_cmp);
    let p95_idx = ((displacements.len() as f64) * 0.95).floor() as usize;
    let p95_disp_a = displacements
        .get(p95_idx.min(displacements.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);

    let mut parts = Vec::with_capacity(part_acc.len());
    for (pid, (cnt, sq, max_d, com_cad, com_rel)) in part_acc {
        let inv = 1.0 / (cnt.max(1) as f64);
        let name = cad
            .parts
            .iter()
            .find(|p| p.id == pid)
            .map_or_else(|| format!("Part {pid}"), |p| p.name.clone());
        parts.push(PartDriftRow {
            part_id: pid,
            name,
            atom_count: cnt,
            rmsd_a: (sq * inv).sqrt(),
            max_disp_a: max_d,
            com_shift_a: ((com_rel - com_cad) * inv).length(),
        });
    }

    // Dynamic covalent bond-graph diff (detects unintended cold-welds or bond fractures).
    let elements: Vec<eutactic_core::Element> = cad.atoms.iter().map(|a| a.element).collect();
    let rel_dvec: Vec<DVec3> = relaxed_coords
        .iter()
        .copied()
        .map(DVec3::from_array)
        .collect();
    let ref_bonds = infer_dynamic_bonds(&elements, &cad_posed, DEFAULT_DYNAMIC_BOND_SCALE);
    let rel_bonds = infer_dynamic_bonds(&elements, &rel_dvec, DEFAULT_DYNAMIC_BOND_SCALE);
    let bond_diff = diff_dynamic_bonds(&ref_bonds, &rel_bonds);
    let bonds_formed = bond_diff.formed.len();
    let bonds_broken = bond_diff.broken.len();

    // Before -> After Atomic DRC & inter-part clearance diff.
    let cfg = DrcConfig::default();
    let cad_drc = run_drc(cad, &cfg);
    let mut relaxed_asm = cad.clone();
    apply_relaxed_positions(&mut relaxed_asm, &relaxed_coords);
    let rel_drc: DrcReport = run_drc(&relaxed_asm, &cfg);

    let verdict = if rel_drc.error_count > 0 || bonds_formed > 0 || bonds_broken > 0 {
        RoundTripVerdict::StructuralFailure
    } else if overall_rmsd_a > 0.35 || max_disp_a > 1.0 {
        RoundTripVerdict::DriftWarning
    } else {
        RoundTripVerdict::Intact
    };

    Ok(RelaxedComparisonReport {
        source_filename: filename.to_string(),
        atom_count: cad.atoms.len(),
        overall_rmsd_a,
        p95_disp_a,
        max_disp_a,
        max_disp_atom_idx,
        bonds_formed,
        bonds_broken,
        cad_drc_errors: cad_drc.error_count,
        relaxed_drc_errors: rel_drc.error_count,
        cad_min_clearance_a: cad_drc.min_inter_part_clearance_angstrom,
        relaxed_min_clearance_a: rel_drc.min_inter_part_clearance_angstrom,
        parts,
        verdict,
        relaxed_positions: relaxed_coords,
        per_atom_disp_a,
    })
}

/// Applies relaxed world-space coordinates back onto `assembly` (baking any active mate pose into rest coords).
pub fn apply_relaxed_positions(assembly: &mut Assembly, relaxed_coords: &[[f64; 3]]) {
    let transforms = assembly.part_rigid_transforms();
    for (atom, &world_p) in assembly.atoms.iter_mut().zip(relaxed_coords.iter()) {
        let tf = transforms
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or_default();
        let inv = tf.inverse();
        let local = inv.rotation * DVec3::from_array(world_p) + inv.translation;
        atom.pos = local.to_array();
    }
}

fn extract_relaxed_coords(text: &str, filename: &str) -> Result<Vec<[f64; 3]>, String> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".lammpstrj") || text.contains("ITEM: TIMESTEP") {
        let traj = parse_lammps_dump(filename, text).map_err(|e| e.to_string())?;
        let last = traj
            .frames
            .last()
            .ok_or_else(|| "LAMMPS trajectory contains no frames.".to_string())?;
        return Ok(last.positions.iter().map(|v| v.to_array()).collect());
    }
    let (asm, _summary) = import_structure_str(
        filename,
        Some(filename),
        text,
        &ImportOptions {
            center_at_origin: false,
            split_disconnected_parts: false,
            ..ImportOptions::default()
        },
    )
    .map_err(|e| e.to_string())?;
    Ok(asm.atoms.iter().map(|a| a.pos).collect())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use eutactic_core::{Atom, BondOrder, Element, Hybridization, PartMeta};

    use super::*;
    use crate::samson_export::export_mol2_string;

    #[test]
    fn roundtrip_mol2_comparison_detects_clean_relaxation_and_bond_fracture() {
        let mut asm = Assembly::new("Ethane Roundtrip");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Fragment".to_string(),
            material_summary: "C/H".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms.push(Atom::new(
            [0.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            1,
        ));
        asm.atoms.push(Atom::new(
            [1.54, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            2,
        ));
        asm.atoms[0].add_bond(1, BondOrder::Single);
        asm.atoms[1].add_bond(0, BondOrder::Single);

        // 1. Export clean SAMSON .mol2 and compare against itself -> 0 RMSD, 0 bond diffs.
        let mol2 = export_mol2_string(&asm).expect("mol2");
        let rep = compare_relaxed_structure(&asm, &mol2, "ethane.mol2").expect("compare");
        assert!(rep.overall_rmsd_a < 1.0e-3);
        assert_eq!(rep.bonds_formed, 0);
        assert_eq!(rep.bonds_broken, 0);

        // 2. Stretch C-C bond past covalent cutoff in XYZ -> detects bond fracture.
        let stretched_xyz = "2\nstretched\nC 0.0 0.0 0.0\nC 3.20 0.0 0.0\n";
        let rep2 = compare_relaxed_structure(&asm, stretched_xyz, "stretched.xyz")
            .expect("compare stretched");
        assert_eq!(rep2.bonds_broken, 1);
        assert_eq!(rep2.verdict, RoundTripVerdict::StructuralFailure);
        assert!(rep2.max_disp_a > 1.5);
    }
}

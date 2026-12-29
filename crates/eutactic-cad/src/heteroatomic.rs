//! M4.5 Heteroatomic Strained-Shell Diamondoid Bearing (`C, Si, O, S, N, F, H`).
//!
//! Demonstrates authentic Drexler/Merkle/Moore heteroatomic diamondoid chemistry with exact
//! neutral covalent valences (`C:4, Si:4, N:3, O:2, S:2, F:1, H:1`):
//! - Outer diamondoid housing with substitutional **Silicon (`Si`)** tension shell, alternating
//!   crimson **Oxygen (`C–O–H`)** / white **Hydrogen (`C–H`)** crystallographic facet stripes,
//!   and an Oxygen-lined inner bearing bore.
//! - Coaxial diamondoid rotor carrying a gold **Sulfur (`C–S–H`)** bearing race facing the
//!   Oxygen bore across a `~0.35 nm` vdW clearance, plus cobalt **Nitrogen (`N`)** drive splines
//!   and emerald **Fluorine (`F`)** end-cap rims.

use eutactic_core::{
    Assembly, Atom, AtomFlags, BondOrder, BuildBudget, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, Hybridization, InlineBond, KinematicMate, MaterializeError, Motif, PartMeta,
    Passivant, PassivationOptions, VolumeExpr, infer_part_bonds, materialize_crystal,
    passivate_part, run_drc,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};

/// Parametric controls for the heteroatomic strained-shell diamondoid bearing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeteroatomicBearingParams {
    /// Housing outer radius in Ångströms (`19.0..=28.0`).
    pub outer_radius_angstrom: f64,
    /// Housing inner bore radius in Ångströms (`12.5..=17.5`).
    pub bore_radius_angstrom: f64,
    /// Housing axial length in Ångströms (`24.0..=48.0`).
    pub housing_length_angstrom: f64,
    /// Enable alternating Oxygen (`O`) / Hydrogen (`H`) crystallographic exterior stripes.
    pub oxygen_stripes: bool,
    /// Enable Silicon (`Si`) outer tension shell substitution.
    pub silicon_shell: bool,
}

impl Default for HeteroatomicBearingParams {
    fn default() -> Self {
        Self {
            outer_radius_angstrom: 22.0,
            bore_radius_angstrom: 14.2,
            housing_length_angstrom: 34.0,
            oxygen_stripes: true,
            silicon_shell: true,
        }
    }
}

/// Builds a DRC-clean heteroatomic strained-shell diamondoid bearing (`C, Si, O, S, N, F, H`).
pub fn build_heteroatomic_bearing(
    p: HeteroatomicBearingParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let r_out = p.outer_radius_angstrom.clamp(19.0, 28.0);
    let r_bore = p.bore_radius_angstrom.clamp(12.5, r_out - 5.5);
    let len = p.housing_length_angstrom.clamp(24.0, 48.0);

    let mut asm = Assembly::new("Heteroatomic Strained-Shell Bearing");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    // Part 0: Cubic-diamond cylindrical housing with Si outer tension ring + O-lined bore + O/H stripes.
    let housing_vol = VolumeExpr::tube(DVec3::ZERO, DVec3::Z, r_bore, r_out, len * 0.5);
    let mut housing = materialize_crystal(&frame, &housing_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(housing.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut housing, 0, 2);

    // Anchor the outer housing rim for MD & selective housing-only cutaway inspection.
    for a in &mut housing {
        if a.pos[0].hypot(a.pos[1]) >= r_out - 2.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut housing, 0);

    // Substitute outer tension-ring 4-coordinated carbons in two circumferential bands with Silicon (`Si`),
    // and inner-bore 2-bonded `C–[atom]–C` ridge carbons with divalent Oxygen (`C–O–C` ether bridges).
    for a in &mut housing {
        let r = a.pos[0].hypot(a.pos[1]);
        if p.silicon_shell {
            let in_si_band = (a.pos[2].abs() - len * 0.34).abs() < 2.5;
            if a.element == Element::C && a.bond_count() == 4 && r >= r_out - 3.6 && in_si_band {
                a.element = Element::Si;
                continue;
            }
        }
        // Divalent `C–O–C` ether bridges lining the inner bearing bore (exact valence 2, no H protrusion).
        if a.element == Element::C
            && a.bond_count() == 2
            && r <= r_bore + 2.2
            && a.pos[2].abs() <= len * 0.45
        {
            a.element = Element::O;
            a.hybridization = Hybridization::Sp3;
        }
    }

    let mut stats = passivate_part(&mut housing, 0, &pass_opts, &mut asm.next_stable_id, budget)?;

    // Decorate alternating exterior crystallographic stripes with valence-exact crimson
    // Oxygen (`C–O–H`) hydroxyl caps, keeping H safely canted so zero clashes occur.
    decorate_housing_oxygen_bands(
        &mut housing,
        r_bore,
        r_out,
        len,
        p.oxygen_stripes,
        &mut asm.next_stable_id,
        budget,
    )?;

    // Part 1: Coaxial diamondoid rotor shaft with divalent gold Sulfur (`C–S–C`) bearing races,
    // cobalt Nitrogen (`N`) drive splines, and emerald Fluorine (`F`) end-cap rims.
    let r_rotor = (r_bore - 6.8).clamp(5.6, 10.0);
    let rotor_half_len = len * 0.5 + 11.0;
    let rotor_vol = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, r_rotor, rotor_half_len);
    let mut rotor = materialize_crystal(&frame, &rotor_vol, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(rotor.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut rotor, 1, 2);
    infer_part_bonds(&mut rotor, 1);

    // Substitute 2-bonded surface carbons in two central race bands with divalent Sulfur (`C–S–C`),
    // and 3-bonded surface carbons in the overhanging drive collars with lone-pair Nitrogen (`N`).
    for a in &mut rotor {
        let r = a.pos[0].hypot(a.pos[1]);
        if a.element == Element::C
            && a.bond_count() == 2
            && (a.pos[2].abs() - len * 0.22).abs() < 5.0
            && r >= r_rotor - 2.6
        {
            a.element = Element::S;
            a.hybridization = Hybridization::Sp3;
            // Nudge radially outward by +0.18 Å toward the ideal 1.81 Å C–S bond length.
            if r > 1e-3 {
                a.pos[0] += (a.pos[0] / r) * 0.18;
                a.pos[1] += (a.pos[1] / r) * 0.18;
            }
        } else if a.element == Element::C
            && a.bond_count() == 3
            && a.pos[2].abs() > len * 0.5 + 1.2
            && a.pos[2].abs() < rotor_half_len - 2.2
            && r > r_rotor - 2.6
        {
            a.element = Element::N;
            a.hybridization = Hybridization::Sp3;
        }
    }

    let s_rot = passivate_part(&mut rotor, 1, &pass_opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_rot.passivants_added;
    stats.concave_bridges_inserted += s_rot.concave_bridges_inserted;

    decorate_rotor_sulfur_and_fluorine(
        &mut rotor,
        len,
        rotor_half_len,
        &mut asm.next_stable_id,
        budget,
    )?;

    // Combine Part 0 and Part 1 with remapped intra-part bond indices.
    let offset = housing.len();
    for a in &mut rotor {
        let remapped: Vec<InlineBond> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }

    asm.parts.push(PartMeta {
        id: 0,
        name: "Striped Diamondoid Housing (C/Si/O/H)".to_string(),
        material_summary: "Si tension bands · O-lined bore".to_string(),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Sulfur-Raced Rotor Shaft (C/S/N/F)".to_string(),
        material_summary: "S sliding race · N drive splines".to_string(),
        visible: true,
        frozen: false,
    });

    asm.mates.push(KinematicMate::Revolute {
        name: "Rotor rotation".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: 0.0,
        max_deg: 360.0,
    });

    asm.atoms = housing;
    asm.atoms.extend(rotor);

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Converts selected surface `C–H` caps on the housing into valence-exact `C–O–H` hydroxyl caps
/// (along the inner bore race and 4 alternating exterior crystallographic stripes) without clashes.
fn decorate_housing_oxygen_bands(
    atoms: &mut Vec<Atom>,
    r_bore: f64,
    r_out: f64,
    len: f64,
    oxygen_stripes: bool,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(), MaterializeError> {
    let mut candidates: Vec<(usize, usize, DVec3, DVec3)> = Vec::new();
    for (idx, a) in atoms.iter().enumerate() {
        if a.element != Element::H || a.bond_count() != 1 {
            continue;
        }
        let Some(b) = a.bonds.first() else {
            continue;
        };
        let host_idx = b.target();
        let Some(host) = atoms.get(host_idx) else {
            continue;
        };
        if host.element != Element::C {
            continue;
        }
        let hp = host.position();
        let r = hp.x.hypot(hp.y);
        let on_inner_bore = r <= r_bore + 2.2 && hp.z.abs() <= len * 0.45;
        let on_outer_stripe = if oxygen_stripes && r >= r_out - 3.2 && hp.z.abs() <= len * 0.46 {
            // 4 symmetric angular crimson-O stripes alternating with 4 white-H bands (Drexler style).
            let theta = hp.y.atan2(hp.x).rem_euclid(std::f64::consts::TAU);
            let sector = ((theta / std::f64::consts::FRAC_PI_4).floor() as i32).rem_euclid(2);
            sector == 0
        } else {
            false
        };
        if !on_inner_bore && !on_outer_stripe {
            continue;
        }
        let dir = (a.position() - hp).normalize_or(DVec3::Z);
        let o_pos = hp + dir * 1.42;
        candidates.push((idx, host_idx, dir, o_pos));
    }

    for (h_slot, host_idx, dir, o_pos) in candidates {
        // Check O against all non-1-2 and non-1-3 atoms using 0.62 * (r_vdw_O + r_vdw_other).
        let o_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == h_slot || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (Element::O.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(o_pos) < min_d * min_d
        });
        if o_crowded {
            continue;
        }

        // Pick a clash-free azimuthal orientation for the terminal O–H bond (109.5° C–O–H angle).
        let ref_axis = if dir.z.abs() < 0.85 {
            DVec3::Z
        } else {
            DVec3::X
        };
        let u = ref_axis.cross(dir).normalize_or(DVec3::X);
        let v = dir.cross(u).normalize_or(DVec3::Y);
        let mut best_h_pos: Option<DVec3> = None;
        for step in 0..8 {
            let phi = f64::from(step) * (std::f64::consts::TAU / 8.0);
            let tang = u * phi.cos() + v * phi.sin();
            let h_dir = (dir * (1.0 / 3.0) + tang * (8.0_f64.sqrt() / 3.0)).normalize();
            let h_pos = o_pos + h_dir * 0.96;
            let h_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
                // Skip bonded O (`h_slot`) and 1-3 geminal host C (`host_idx`).
                if other_i == h_slot || other_i == host_idx {
                    return false;
                }
                let min_d =
                    0.62 * (Element::H.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
                other.position().distance_squared(h_pos) < min_d * min_d
            });
            if !h_crowded {
                best_h_pos = Some(h_pos);
                break;
            }
        }

        let Some(h_pos) = best_h_pos else {
            continue;
        };

        budget.check_count(atoms.len() + 1)?;
        let new_h_idx = atoms.len();
        if let Some(o_atom) = atoms.get_mut(h_slot) {
            o_atom.element = Element::O;
            o_atom.hybridization = Hybridization::Sp3;
            o_atom.pos = [o_pos.x, o_pos.y, o_pos.z];
            o_atom.add_bond(new_h_idx, BondOrder::Single);
        }
        let mut new_h = Atom::new(
            [h_pos.x, h_pos.y, h_pos.z],
            Element::H,
            Hybridization::Terminal,
            0,
            *next_stable_id,
        );
        *next_stable_id = next_stable_id.wrapping_add(1);
        new_h.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        new_h.add_bond(h_slot, BondOrder::Single);
        atoms.push(new_h);
    }
    Ok(())
}

/// Converts central rotor race `C–H` caps into gold Sulfur (`C–S–H`) bearing teeth and end-cap
/// rims into emerald Fluorine (`C–F`).
fn decorate_rotor_sulfur_and_fluorine(
    atoms: &mut Vec<Atom>,
    housing_len: f64,
    rotor_half_len: f64,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(), MaterializeError> {
    let mut sulfur_candidates: Vec<(usize, usize, DVec3, DVec3)> = Vec::new();
    let mut fluorine_candidates: Vec<(usize, usize, DVec3)> = Vec::new();

    for (idx, a) in atoms.iter().enumerate() {
        if a.element != Element::H || a.bond_count() != 1 {
            continue;
        }
        let Some(b) = a.bonds.first() else {
            continue;
        };
        let host_idx = b.target();
        let Some(host) = atoms.get(host_idx) else {
            continue;
        };
        if host.element != Element::C {
            continue;
        }
        let hp = host.position();
        let dir = (a.position() - hp).normalize_or(DVec3::Z);

        // Two golden Sulfur bearing-race rings inside the housing bore.
        let in_sulfur_race = (hp.z.abs() - housing_len * 0.24).abs() < 4.5 && dir.z.abs() < 0.75;
        // Emerald Fluorine end-cap rings at the very tips of the overhanging drive shaft.
        let on_end_cap = hp.z.abs() >= rotor_half_len - 2.6;

        if in_sulfur_race {
            let s_pos = hp + dir * 1.78;
            sulfur_candidates.push((idx, host_idx, dir, s_pos));
        } else if on_end_cap {
            let f_pos = hp + dir * 1.35;
            fluorine_candidates.push((idx, host_idx, f_pos));
        }
    }

    for (idx, host_idx, f_pos) in fluorine_candidates {
        let crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == idx || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (Element::F.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(f_pos) < min_d * min_d
        });
        if !crowded && let Some(a) = atoms.get_mut(idx) {
            a.element = Element::F;
            a.pos = [f_pos.x, f_pos.y, f_pos.z];
        }
    }

    for (s_slot, host_idx, dir, s_pos) in sulfur_candidates {
        let s_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
            if other_i == s_slot || other_i == host_idx || atoms[host_idx].is_bonded_to(other_i) {
                return false;
            }
            let min_d =
                0.62 * (Element::S.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
            other.position().distance_squared(s_pos) < min_d * min_d
        });
        if s_crowded {
            continue;
        }

        let ref_axis = if dir.z.abs() < 0.85 {
            DVec3::Z
        } else {
            DVec3::X
        };
        let u = ref_axis.cross(dir).normalize_or(DVec3::X);
        let v = dir.cross(u).normalize_or(DVec3::Y);
        let mut best_h_pos: Option<DVec3> = None;
        for step in 0..8 {
            let phi = f64::from(step) * (std::f64::consts::TAU / 8.0);
            let tang = u * phi.cos() + v * phi.sin();
            let h_dir = (dir * (1.0 / 3.0) + tang * (8.0_f64.sqrt() / 3.0)).normalize();
            let h_pos = s_pos + h_dir * 1.33;
            let h_crowded = atoms.iter().enumerate().any(|(other_i, other)| {
                if other_i == s_slot || other_i == host_idx {
                    return false;
                }
                let min_d =
                    0.62 * (Element::H.vdw_radius_angstrom() + other.element.vdw_radius_angstrom());
                other.position().distance_squared(h_pos) < min_d * min_d
            });
            if !h_crowded {
                best_h_pos = Some(h_pos);
                break;
            }
        }
        let Some(h_pos) = best_h_pos else {
            continue;
        };

        budget.check_count(atoms.len() + 1)?;
        let new_h_idx = atoms.len();
        if let Some(s_atom) = atoms.get_mut(s_slot) {
            s_atom.element = Element::S;
            s_atom.hybridization = Hybridization::Sp3;
            s_atom.pos = [s_pos.x, s_pos.y, s_pos.z];
            s_atom.add_bond(new_h_idx, BondOrder::Single);
        }
        let mut new_h = Atom::new(
            [h_pos.x, h_pos.y, h_pos.z],
            Element::H,
            Hybridization::Terminal,
            1,
            *next_stable_id,
        );
        *next_stable_id = next_stable_id.wrapping_add(1);
        new_h.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        new_h.add_bond(s_slot, BondOrder::Single);
        atoms.push(new_h);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heteroatomic_bearing_contains_six_elements_and_passes_zero_error_drc() {
        let out = build_heteroatomic_bearing(
            HeteroatomicBearingParams::default(),
            &BuildBudget::default(),
        )
        .expect("heteroatomic bearing build");
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected DRC errors: {:?}",
            out.drc.findings.iter().take(6).collect::<Vec<_>>()
        );
        let has = |e: Element| out.assembly.atoms.iter().any(|a| a.element == e);
        assert!(has(Element::C), "missing C");
        assert!(has(Element::H), "missing H");
        assert!(has(Element::Si), "missing Si");
        assert!(has(Element::O), "missing O");
        assert!(has(Element::S), "missing S");
        assert!(has(Element::N), "missing N");
        assert!(has(Element::F), "missing F");
        let gap = out.drc.min_inter_part_clearance_angstrom.unwrap();
        assert!(
            gap >= 2.8,
            "expected clean sliding clearance, got {gap:.3} Å"
        );
    }

    #[test]
    fn heteroatomic_bearing_atomic_contact_pmf_matches_orb3_delta() {
        use eutactic_core::RigidTransform;
        use eutactic_phys::{
            AtomicContactEngine, AtomicContactPotentialKind, EV_TO_J, PartSpatialState,
            TwoScaleDeltaPotential, compute_mate_pmf_with_delta,
        };
        use glam::DVec3;

        let out = build_heteroatomic_bearing(
            HeteroatomicBearingParams::default(),
            &BuildBudget::default(),
        )
        .expect("heteroatomic bearing build");
        let delta =
            TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v1().expect("bundled ORB3-D3 delta");
        let samples = 36usize;
        let pmf_ref = compute_mate_pmf_with_delta(&out.assembly, 0, samples, 0, &delta)
            .expect("pmf_with_delta")
            .expect("mate 0 pmf");

        let num_parts = out.assembly.parts.len();
        let coms: Vec<DVec3> = (0..num_parts)
            .map(|pid| {
                let mut sum = DVec3::ZERO;
                let mut cnt = 0usize;
                for a in &out.assembly.atoms {
                    if usize::from(a.part_id) == pid {
                        sum += DVec3::from_array(a.pos);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    sum / cnt as f64
                } else {
                    DVec3::ZERO
                }
            })
            .collect();
        let movable = vec![true; num_parts];
        let mut eng_auto = AtomicContactEngine::from_assembly_with_potential(
            &out.assembly,
            num_parts,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::AutoDelta,
            None,
        );
        let mut eng_uff = AtomicContactEngine::from_assembly_with_potential(
            &out.assembly,
            num_parts,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::UffWolf,
            None,
        );
        assert_eq!(
            eng_auto.resolved_potential_kind(),
            AtomicContactPotentialKind::Orb3D3HeteroDelta
        );

        let eval_barrier_ev = |eng: &mut AtomicContactEngine| -> (f64, Vec<f64>) {
            let mut energies = Vec::with_capacity(samples);
            let (_, min_c, max_c, _) = out.assembly.mates[0].scalar_range().expect("range");
            for idx in 0..samples {
                let frac = idx as f64 / (samples - 1) as f64;
                let coord = min_c + (max_c - min_c) * frac;
                let mut work = out.assembly.clone();
                work.mates[0].set_scalar(coord);
                let tfs = work.part_rigid_transforms();
                let states: Vec<PartSpatialState> = (0..num_parts)
                    .map(|pid| {
                        let tf = tfs.get(pid).copied().unwrap_or(RigidTransform::IDENTITY);
                        PartSpatialState {
                            transform: tf,
                            world_com_a: tf.transform_point(coms[pid]),
                            linear_vel_ms: DVec3::ZERO,
                            angular_vel_rad_s: DVec3::ZERO,
                        }
                    })
                    .collect();
                let (u_j, _) = eng.evaluate_wrenches(&states);
                energies.push(u_j / EV_TO_J);
            }
            let min_e = energies.iter().copied().fold(f64::INFINITY, f64::min);
            let max_e = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (max_e - min_e, energies)
        };

        let (barrier_auto_ev, _) = eval_barrier_ev(&mut eng_auto);
        let (barrier_uff_ev, _) = eval_barrier_ev(&mut eng_uff);
        let barrier_ref_ev = pmf_ref.barrier_ev;
        let rel_err = (barrier_auto_ev - barrier_ref_ev).abs() / barrier_ref_ev.max(1.0e-9);
        eprintln!(
            "Heteroatomic Bearing PMF barrier: ORB3-D3 ref={:.4} eV ({:.2} meV), AtomicContact(ORB3-D3)={:.4} eV ({:.2} meV), UFF+Wolf={:.4} eV ({:.2} meV), rel_err={:.2}%",
            barrier_ref_ev,
            barrier_ref_ev * 1e3,
            barrier_auto_ev,
            barrier_auto_ev * 1e3,
            barrier_uff_ev,
            barrier_uff_ev * 1e3,
            rel_err * 100.0
        );
        assert!(
            rel_err <= 0.15,
            "AtomicContact fluorinated bearing PMF barrier must match ORB3-D3 compute_mate_pmf_with_delta within 15%: ref={barrier_ref_ev:.4} eV, got={barrier_auto_ev:.4} eV (err={:.2}%)",
            rel_err * 100.0
        );
    }

    #[test]
    fn heteroatomic_bearing_spins_continuously_without_stalling_in_atomic_contact() {
        use eutactic_phys::{MachineSpec, MultibodySimulation};

        let out = build_heteroatomic_bearing(
            HeteroatomicBearingParams::default(),
            &BuildBudget::default(),
        )
        .expect("heteroatomic bearing build");
        let asm = &out.assembly;

        // 1. Default 1× drive in 1-DOF Atomic Contact must clear the 86°/176° ORB3-D3 barriers
        //    and sustain continuous multi-revolution rotation without stalling.
        let spec = MachineSpec::from_assembly_mates(asm);
        let mut sim = MultibodySimulation::new(asm, spec.clone()).expect("1-DOF sim");
        sim.step_n(2_500).expect("early 1-DOF steps");
        let q_early_deg = sim.telemetry().joints[0].position_si.to_degrees();
        sim.step_n(7_500).expect("late 1-DOF steps");
        let tel1 = sim.telemetry();
        let q_end_deg = tel1.joints[0].position_si.to_degrees();
        let delta_late_deg = q_end_deg - q_early_deg;
        assert!(
            q_end_deg >= 360.0 && delta_late_deg >= 250.0,
            "Heteroatomic Bearing stalled in 1-DOF Atomic Contact (q_early={q_early_deg:.1}°, q_end={q_end_deg:.1}°, delta_late={delta_late_deg:.1}°)"
        );
        assert!(
            tel1.first_law_residual < 1.0e-3,
            "1-DOF First-Law residual too high: {:.3e}",
            tel1.first_law_residual
        );

        // 2. Even at 0.5× drive, the bearing must clear the 86° barrier instead of getting trapped.
        let mut sim_half = MultibodySimulation::new(asm, spec.clone()).expect("0.5x sim");
        sim_half.drive_scale = 0.5;
        sim_half.step_n(2_500).expect("early 0.5x steps");
        let q_half_early = sim_half.telemetry().joints[0].position_si.to_degrees();
        sim_half.step_n(2_500).expect("late 0.5x steps");
        let q_half_end = sim_half.telemetry().joints[0].position_si.to_degrees();
        assert!(
            q_half_end > 100.0 && (q_half_end - q_half_early) >= 35.0,
            "Heteroatomic Bearing stalled at 0.5× drive (early={q_half_early:.1}°, end={q_half_end:.1}°)"
        );

        // 3. Free 6-DOF Atomic Contact must strictly conserve First-Law energy (< 1e-3) even
        //    under sustained multi-hundred-pair wall contact over 4,000 steps.
        let mut sim6 = MultibodySimulation::new(asm, spec.promote_to_free_6dof()).expect("6-DOF");
        sim6.step_n(4_000).expect("6-DOF steps");
        let tel6 = sim6.telemetry();
        assert!(
            tel6.first_law_residual < 1.0e-3,
            "Free 6-DOF First-Law residual drifted: {:.3e}",
            tel6.first_law_residual
        );
    }
}

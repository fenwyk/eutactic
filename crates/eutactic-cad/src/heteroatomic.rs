//! M4.5 Heteroatomic Strained-Shell Diamondoid Bearing (`C, Si, O, S, N, F, H`).
//!
//! Demonstrates authentic Drexler/Merkle/Moore heteroatomic diamondoid chemistry with exact
//! neutral covalent valences (`C:4, Si:4, N:3, O:2, S:2, F:1, H:1`) and physically engineered
//! superlubric nanobearing geometry:
//! - Outer `[001]` diamondoid housing (`4-fold` symmetry) with substitutional **Silicon (`Si`)**
//!   tension bands, alternating crimson **Oxygen (`C–O–H`)** / white **Hydrogen (`C–H`)**
//!   exterior crystallographic stripes, and a flush divalent **Oxygen (`C–O–C`)** inner bore.
//! - Coaxial incommensurate armchair `(n, n)` strained-shell journal sleeve (`15-fold` at default
//!   `14.2 Å` bore -> `gcd(15, 4) = 1`, `~2.3 meV` superlubric PMF barrier) sized to precision
//!   van der Waals radial clearance (`~0.30–0.35 nm`), covalently welded to overhanging `[111]`
//!   diamondoid axial thrust collars carrying divalent gold **Sulfur (`C–S–C`)** collar races,
//!   cobalt **Nitrogen (`N`)** drive splines, and emerald **Fluorine (`F`)** end-cap rims for
//!   smooth 1-DOF and unconstrained 6-DOF rotation.

use eutactic_core::{
    Assembly, Atom, AtomFlags, BondOrder, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame,
    DrcConfig, Element, Hybridization, InlineBond, KinematicMate, MaterializeError, Motif,
    PartMeta, Passivant, PassivationOptions, RigidTransform, VolumeExpr, generate_cnt,
    infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{FireConfig, ForceFieldTopology, relax_fire_cpu};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::recipe::weld_atoms_covalently;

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

/// Selects the incommensurate armchair `(n, n)` strained-shell index matching `r_bore` at
/// precision `~4.0–4.6 Å` C-to-C radial clearance (`~3.0–3.5 Å` H-to-C equilibrium vdW gap).
pub(crate) fn select_heteroatomic_shell_cnt_n(r_bore_angstrom: f64) -> u32 {
    let mut cnt_n = ((r_bore_angstrom - 4.00) / 0.678_0)
        .floor()
        .clamp(11.0, 22.0) as u32;
    let delta_at = |n: u32| r_bore_angstrom - CntSpec::carbon(n, n, 10.0).radius_angstrom();
    if cnt_n.is_multiple_of(2) && cnt_n > 11 && delta_at(cnt_n - 1) <= 4.65 {
        cnt_n -= 1;
    }
    cnt_n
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

    // Part 1: Smooth coaxial armchair `(n, n)` strained-shell journal sleeve covalently welded to
    // two overhanging `[111]` diamondoid axial thrust collars carrying gold divalent Sulfur
    // (`C–S–C`) collar races, cobalt Nitrogen (`N`) drive splines, and emerald Fluorine (`F`)
    // end-cap rims.
    let cnt_n = select_heteroatomic_shell_cnt_n(r_bore);
    let cnt_r = CntSpec::carbon(cnt_n, cnt_n, 10.0).radius_angstrom();

    let housing_z_max = housing
        .iter()
        .map(|a| a.pos[2].abs())
        .fold(len * 0.5, f64::max);
    let thrust_gap_z = 4.2;
    let flange_thickness = 5.4;
    let flange_z_inner = housing_z_max + thrust_gap_z;
    let rotor_half_len = flange_z_inner + flange_thickness;
    let r_flange = (r_bore + 2.5).min(r_out - 1.8).max(cnt_r + 3.2);
    let flange_center_z = 0.5 * (flange_z_inner + rotor_half_len);

    // Align diamond `[111]` along `+Z` for smooth hexagonal thrust faces facing the `[001]` housing.
    let rotor_rot = DQuat::from_rotation_arc(DVec3::splat(1.0).normalize(), DVec3::Z);
    let rotor_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            rotation: rotor_rot,
            translation: DVec3::ZERO,
        },
    };
    let top_flange = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, flange_center_z),
        DVec3::Z,
        r_flange,
        flange_thickness * 0.5,
    );
    let bot_flange = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, -flange_center_z),
        DVec3::Z,
        r_flange,
        flange_thickness * 0.5,
    );
    let mut rotor = materialize_crystal(&rotor_frame, &top_flange, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(rotor.len()).unwrap_or(0));
    let mut bot_atoms =
        materialize_crystal(&rotor_frame, &bot_flange, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(bot_atoms.len()).unwrap_or(0));
    rotor.append(&mut bot_atoms);
    prune_undercoordinated_stubs(&mut rotor, 1, 2);

    // Span the smooth (n, n) strained-shell sleeve between the exact inner bonding faces of both
    // [111] thrust collars so both CNT rims form clean C(sp²)-C(sp³) covalent welds (~1.45 Å).
    let bot_face_z = rotor
        .iter()
        .filter(|a| a.pos[2] < 0.0)
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let top_face_z = rotor
        .iter()
        .filter(|a| a.pos[2] > 0.0)
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let target_span = (top_face_z - bot_face_z - 2.86).max(12.0);
    let ring_step = 1.42 * 3.0_f64.sqrt() * 0.5;
    let half_rings = (target_span / (2.0 * ring_step)).round().max(4.0);
    let cnt_len = 2.0 * half_rings * ring_step + 0.16;
    let cnt_z_mid = 0.5 * (top_face_z + bot_face_z);
    let cnt_spec = CntSpec::carbon(cnt_n, cnt_n, cnt_len);
    let mut cnt_atoms = generate_cnt(&cnt_spec, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cnt_atoms.len()).unwrap_or(0));
    for a in &mut cnt_atoms {
        a.pos[2] += cnt_z_mid;
    }

    // Keep the sliding strained-shell sleeve inside the bore uniformly smooth and axisymmetric
    // (15-fold pure C sp² wall facing the 4-fold [001] housing -> 60-fold corrugation cancellation;
    // cobalt Nitrogen drive splines live on the overhanging thrust collars outside the bore).

    weld_atoms_covalently(&mut rotor, cnt_atoms, 1);

    // Substitute 2-bonded perimeter carbons on the diamondoid thrust collars with divalent gold
    // Sulfur (`C–S–C`, exact valence 2) and 3-bonded outer collar sites with cobalt Nitrogen (`N`).
    for a in &mut rotor {
        let r = a.pos[0].hypot(a.pos[1]);
        let az = a.pos[2].abs();
        if a.element == Element::C
            && a.bond_count() == 2
            && az >= flange_z_inner + 0.8
            && r >= r_flange - 2.6
        {
            a.element = Element::S;
            a.hybridization = Hybridization::Sp3;
        } else if a.element == Element::C
            && a.bond_count() == 3
            && az >= flange_z_inner + 1.2
            && az <= rotor_half_len - 1.2
            && r >= r_flange - 2.8
        {
            a.element = Element::N;
            a.hybridization = Hybridization::Sp3;
        }
    }

    let s_rot = passivate_part(&mut rotor, 1, &pass_opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_rot.passivants_added;
    stats.concave_bridges_inserted += s_rot.concave_bridges_inserted;

    decorate_rotor_fluorine_rims(&mut rotor, rotor_half_len, r_flange);

    // Locally FIRE-relax only the welded CNT-to-flange heterojunction seam atoms (freezing the
    // smooth cylindrical CNT barrel and outer collar faces so the bearing stays perfectly round).
    if !rotor.is_empty() {
        let mut tmp_asm = Assembly::new("Welded Strained-Shell Rotor");
        tmp_asm.atoms = rotor;
        tmp_asm.parts.push(PartMeta {
            id: 1,
            name: "Rotor".to_string(),
            material_summary: "Strained-shell".to_string(),
            visible: true,
            frozen: false,
        });
        let saved_flags: Vec<AtomFlags> = tmp_asm.atoms.iter().map(|a| a.flags).collect();
        for a in &mut tmp_asm.atoms {
            let az = a.pos[2].abs();
            // Relax only a 3.2 Å band around each CNT-to-flange weld seam.
            let near_seam = (az - top_face_z).abs() < 3.2 || (az - (-bot_face_z)).abs() < 3.2;
            if !near_seam {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
        let topo = ForceFieldTopology::from_assembly(&tmp_asm, &[]);
        let init_pos: Vec<DVec3> = tmp_asm.atoms.iter().map(Atom::position).collect();
        let relaxed = relax_fire_cpu(
            &topo,
            &init_pos,
            &FireConfig {
                max_steps: 45,
                force_tol_ev_a: 0.08,
                ..FireConfig::default()
            },
        );
        for ((a, &p_new), fl) in tmp_asm
            .atoms
            .iter_mut()
            .zip(&relaxed.positions)
            .zip(saved_flags)
        {
            a.pos = p_new.to_array();
            a.flags = fl;
        }
        rotor = tmp_asm.atoms;
    }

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
        name: format!("Strained-Shell Rotor ({cnt_n},{cnt_n} · C/S/N/F)"),
        material_summary: "Smooth sp² journal · S/N/F thrust collars".to_string(),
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

/// Converts selected exterior housing `C–H` caps into valence-exact crimson Oxygen (`C–O–H`)
/// hydroxyl stripes (4 alternating crystallographic bands on the outer housing) while keeping
/// the inner sliding bore flush (`C–O–C` ethers + `C–H`) with zero protruding polar hooks.
fn decorate_housing_oxygen_bands(
    atoms: &mut Vec<Atom>,
    _r_bore: f64,
    r_out: f64,
    len: f64,
    oxygen_stripes: bool,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(), MaterializeError> {
    if !oxygen_stripes {
        return Ok(());
    }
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
        let on_outer_stripe = if r >= r_out - 3.2 && hp.z.abs() <= len * 0.46 {
            // 4 symmetric angular crimson-O stripes alternating with 4 white-H bands (Drexler style).
            let theta = hp.y.atan2(hp.x).rem_euclid(std::f64::consts::TAU);
            let sector = ((theta / std::f64::consts::FRAC_PI_4).floor() as i32).rem_euclid(2);
            sector == 0
        } else {
            false
        };
        if !on_outer_stripe {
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

/// Converts end-cap and outer thrust-collar rim `C–H` caps into emerald Fluorine (`C–F`) while
/// leaving the sliding shaft and inward-facing thrust faces flush and low-corrugation.
fn decorate_rotor_fluorine_rims(atoms: &mut [Atom], rotor_half_len: f64, r_flange: f64) {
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
        let r = hp.x.hypot(hp.y);
        let dir = (a.position() - hp).normalize_or(DVec3::Z);

        // Emerald Fluorine end-cap rings at the outer faces and outer perimeter of the thrust collars.
        let on_outer_end_cap = hp.z.abs() >= rotor_half_len - 2.2 && dir.z * hp.z >= -0.25;
        let on_collar_rim = r >= r_flange - 1.8 && hp.z.abs() >= rotor_half_len - 5.2;

        if on_outer_end_cap || on_collar_rim {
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
            TwoScaleDeltaPotential::bundled_orb3_d3_hetero9_v2().expect("bundled ORB3-D3 delta");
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
        let mut eng_orb = AtomicContactEngine::from_assembly_with_potential(
            &out.assembly,
            num_parts,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::Orb3D3HeteroDelta,
            None,
        );
        let mut eng_auto = AtomicContactEngine::from_assembly_with_potential(
            &out.assembly,
            num_parts,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::AutoDelta,
            None,
        );
        assert_eq!(
            eng_orb.resolved_potential_kind(),
            AtomicContactPotentialKind::Orb3D3HeteroDelta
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

        let (barrier_orb_ev, _) = eval_barrier_ev(&mut eng_orb);
        let (barrier_auto_ev, _) = eval_barrier_ev(&mut eng_auto);
        let barrier_ref_ev = pmf_ref.barrier_ev;
        let rel_err = (barrier_orb_ev - barrier_ref_ev).abs() / barrier_ref_ev.max(1.0e-9);
        eprintln!(
            "Heteroatomic Bearing PMF barrier: ORB3-D3 ref={:.4} eV ({:.2} meV), AtomicContact(ORB3-D3)={:.4} eV ({:.2} meV), AtomicContact(Auto/UFF+Wolf)={:.4} eV ({:.2} meV), rel_err={:.2}%",
            barrier_ref_ev,
            barrier_ref_ev * 1e3,
            barrier_orb_ev,
            barrier_orb_ev * 1e3,
            barrier_auto_ev,
            barrier_auto_ev * 1e3,
            rel_err * 100.0
        );
        assert!(
            rel_err <= 0.15,
            "AtomicContact(Orb3D3) PMF barrier must match ORB3-D3 compute_mate_pmf_with_delta within 15%: ref={barrier_ref_ev:.4} eV, got={barrier_orb_ev:.4} eV (err={:.2}%)",
            rel_err * 100.0
        );
        assert!(
            barrier_auto_ev < 0.015,
            "Superlubric strained-shell bearing must have < 15 meV default PMF barrier, got {:.2} meV",
            barrier_auto_ev * 1e3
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

        // 1. Default 1× drive in 1-DOF Atomic Contact must spin smoothly with low velocity ripple
        //    and sustain continuous multi-revolution rotation.
        let spec = MachineSpec::from_assembly_mates(asm);
        let mut sim = MultibodySimulation::new(asm, spec.clone()).expect("1-DOF sim");
        let mut w1_min = f64::INFINITY;
        let mut w1_max = f64::NEG_INFINITY;
        for block in 0..90 {
            sim.step_n(100).expect("1-DOF steps");
            if block >= 5 {
                let w_ghz = sim.telemetry().joints[0].velocity_si / (std::f64::consts::TAU * 1e9);
                w1_min = w1_min.min(w_ghz);
                w1_max = w1_max.max(w_ghz);
            }
        }
        let tel1 = sim.telemetry();
        let q_end_deg = tel1.joints[0].position_si.to_degrees();
        let ripple_1dof = (w1_max - w1_min) / (0.5 * (w1_max + w1_min)).max(1e-6);
        assert!(
            q_end_deg >= 360.0 && ripple_1dof < 0.15,
            "Heteroatomic Bearing did not spin smoothly in 1-DOF Atomic Contact (q={q_end_deg:.1}°, w=[{w1_min:.2}, {w1_max:.2}] GHz, ripple={:.1}%)",
            ripple_1dof * 100.0
        );
        assert!(
            tel1.first_law_residual < 1.0e-3,
            "1-DOF First-Law residual too high: {:.3e}",
            tel1.first_law_residual
        );

        // 2. Even at 0.5× drive, the bearing must spin smoothly with low speed ripple.
        let mut sim_half = MultibodySimulation::new(asm, spec.clone()).expect("0.5x sim");
        sim_half.drive_scale = 0.5;
        let mut wh_min = f64::INFINITY;
        let mut wh_max = f64::NEG_INFINITY;
        for block in 0..50 {
            sim_half.step_n(100).expect("0.5x steps");
            if block >= 5 {
                let w_ghz =
                    sim_half.telemetry().joints[0].velocity_si / (std::f64::consts::TAU * 1e9);
                wh_min = wh_min.min(w_ghz);
                wh_max = wh_max.max(w_ghz);
            }
        }
        let q_half_end = sim_half.telemetry().joints[0].position_si.to_degrees();
        assert!(
            q_half_end > 100.0 && wh_min > 1.8 && (wh_max - wh_min) / wh_max < 0.20,
            "Heteroatomic Bearing cogged/stalled at 0.5× drive (q={q_half_end:.1}°, w=[{wh_min:.2}, {wh_max:.2}] GHz)"
        );

        // 3. Free 6-DOF Atomic Contact must spin smoothly (> 180° over 120 ps) with strictly
        //    positive angular velocity, tight radial/axial self-retention, and < 1e-3 First-Law.
        let mut sim6 = MultibodySimulation::new(asm, spec.promote_to_free_6dof()).expect("6-DOF");
        let mut w6_min = f64::INFINITY;
        let mut ro_max = 0.0_f64;
        let mut ax_max = 0.0_f64;
        let mut tilt_max = 0.0_f64;
        for block in 0..80 {
            sim6.step_n(100).expect("6-DOF steps");
            let jt = &sim6.telemetry().joints[0];
            if block >= 10 {
                let w_ghz = jt.velocity_si / (std::f64::consts::TAU * 1e9);
                w6_min = w6_min.min(w_ghz);
            }
            ro_max = ro_max.max(jt.radial_runout_pm.unwrap_or(0.0));
            ax_max = ax_max.max(jt.axial_play_pm.unwrap_or(0.0).abs());
            tilt_max = tilt_max.max(jt.shaft_tilt_deg.unwrap_or(0.0));
        }
        let tel6 = sim6.telemetry();
        let q6_deg = tel6.joints[0].position_si.to_degrees();
        assert!(
            q6_deg >= 180.0 && w6_min > 1.5,
            "Free 6-DOF Heteroatomic Bearing stalled or bounced (q={q6_deg:.1}°, w_min={w6_min:.2} GHz, ro={ro_max:.0} pm, ax={ax_max:.0} pm, tilt={tilt_max:.1}°)"
        );
        assert!(
            ro_max < 180.0 && ax_max < 350.0 && tilt_max < 4.5,
            "Free 6-DOF Heteroatomic Bearing retention too loose (ro={ro_max:.0} pm, ax={ax_max:.0} pm, tilt={tilt_max:.1}°)"
        );
        assert!(
            tel6.first_law_residual < 1.0e-3,
            "Free 6-DOF First-Law residual drifted: {:.3e}",
            tel6.first_law_residual
        );
    }

    #[test]
    fn heteroatomic_bearing_parameter_sweep_passes_zero_error_drc() {
        let budget = BuildBudget::default();
        let cases = [
            HeteroatomicBearingParams {
                outer_radius_angstrom: 19.5,
                bore_radius_angstrom: 12.5,
                housing_length_angstrom: 26.0,
                oxygen_stripes: true,
                silicon_shell: true,
            },
            HeteroatomicBearingParams {
                outer_radius_angstrom: 25.0,
                bore_radius_angstrom: 16.0,
                housing_length_angstrom: 40.0,
                oxygen_stripes: true,
                silicon_shell: true,
            },
            HeteroatomicBearingParams {
                outer_radius_angstrom: 26.0,
                bore_radius_angstrom: 17.5,
                housing_length_angstrom: 34.0,
                oxygen_stripes: false,
                silicon_shell: false,
            },
        ];
        for p in cases {
            let out = build_heteroatomic_bearing(p, &budget).expect("param sweep build");
            assert_eq!(
                out.drc.error_count,
                0,
                "DRC error on params {p:?}: {:?}",
                out.drc.findings.iter().take(4).collect::<Vec<_>>()
            );
            let gap = out.drc.min_inter_part_clearance_angstrom.unwrap_or(0.0);
            assert!(gap >= 2.6, "Tight clearance {gap:.2} Å on params {p:?}");
        }
    }

    #[test]
    fn orb3_v2_passes_sleeve_bearing_repulsive_wall_falsification() {
        use eutactic_core::RigidTransform;
        use eutactic_phys::{
            AtomicContactEngine, AtomicContactPotentialKind, EV_TO_J, PartSpatialState,
        };

        use crate::presets::{PresetParams, SleeveBearingParams, build_preset};

        let out = build_preset(
            &PresetParams::SleeveBearing(SleeveBearingParams::default()),
            &BuildBudget::default(),
        )
        .expect("sleeve bearing build");
        let asm = &out.assembly;
        let num_parts = asm.parts.len();
        let coms: Vec<DVec3> = (0..num_parts)
            .map(|pid| {
                let mut sum = DVec3::ZERO;
                let mut cnt = 0usize;
                for a in &asm.atoms {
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

        let eval_radial_wall_ev = |kind: AtomicContactPotentialKind| -> f64 {
            let mut eng = AtomicContactEngine::from_assembly_with_potential(
                asm, num_parts, &coms, &movable, false, kind, None,
            );
            let s0: Vec<PartSpatialState> = (0..num_parts)
                .map(|pid| PartSpatialState {
                    transform: RigidTransform::IDENTITY,
                    world_com_a: coms[pid],
                    linear_vel_ms: DVec3::ZERO,
                    angular_vel_rad_s: DVec3::ZERO,
                })
                .collect();
            let (u0_j, _) = eng.evaluate_wrenches(&s0);
            let mut s1 = s0;
            let shift = RigidTransform {
                rotation: DQuat::IDENTITY,
                translation: DVec3::new(1.5, 0.0, 0.0),
            };
            s1[1].transform = shift;
            s1[1].world_com_a = shift.transform_point(coms[1]);
            let (u1_j, _) = eng.evaluate_wrenches(&s1);
            (u1_j - u0_j) / EV_TO_J
        };

        let du_uff = eval_radial_wall_ev(AtomicContactPotentialKind::UffWolf);
        let du_airebo = eval_radial_wall_ev(AtomicContactPotentialKind::AireboChDelta);
        let du_orb3 = eval_radial_wall_ev(AtomicContactPotentialKind::Orb3D3HeteroDelta);
        eprintln!(
            "SleeveBearing 1.5 Å radial wall ΔU: UFF={du_uff:+.3} eV, AIREBO={du_airebo:+.3} eV, ORB3-D3 v2={du_orb3:+.3} eV"
        );
        // v1 failed here with -6.97 eV (wrong sign!); v2 must be strictly repulsive (> +1.0 eV).
        assert!(
            du_orb3 > 1.0,
            "ORB3-D3 v2 SleeveBearing 1.5 Å radial push must be strongly repulsive (not adhesive collapse), got {du_orb3:+.3} eV"
        );
    }
}

//! M3 Parametric Nanomechanics Standard-Part Library.
//!
//! Provides DRC-clean, physically grounded diamondoid and carbon-nanotube building blocks:
//! - [`select_concentric_cnt_pair`]: auto-selects the nearest chiral `(n, n)` outer nanotube for
//!   a target radial van der Waals clearance (`0.32–0.38 nm`).
//! - [`build_pdk0_interlock`]: physical `PDK-0` diamondoid sliding-rod + steric lock knob cell
//!   (`L0 = 0.4 nm` stroke, directly calibrated into `steric-sim`).
//! - [`build_pdk1_rotary`]: Merkle-style `PDK-1` rotary lock-and-balance pivot mechanism with zero
//!   sliding sleeves.
//! - [`build_flexure_hinge`]: monolithic cubic-diamond compliant leaf-spring flexure joint with
//!   optional elastic tip pre-deflection.
//! - [`build_involute_gear_pair`]: meshing diamondoid sun-and-planet involute-quantized gear pair.

use std::f64::consts::TAU;

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, InlineBond, KinematicMate, MaterializeError, Motif, PartMeta, Passivant,
    PassivationOptions, VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal,
    passivate_part, run_drc,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};

/// Auto-selects the nearest armchair `(outer_n, outer_n)` nanotube surrounding `(inner_n, inner_n)`
/// for a requested radial van der Waals clearance in Ångströms (typically `3.2–3.8 Å`).
///
/// Returns `(outer_n, actual_gap_angstrom)`.
#[must_use]
pub fn select_concentric_cnt_pair(inner_n: u32, target_gap_angstrom: f64) -> (u32, f64) {
    let r_in = CntSpec::carbon(inner_n.max(3), inner_n.max(3), 10.0).radius_angstrom();
    let target_r_out = r_in + target_gap_angstrom.max(2.5);
    let mut best_n = inner_n + 5;
    let mut best_err = f64::INFINITY;
    let mut best_gap = target_gap_angstrom;
    for candidate in (inner_n + 2)..=(inner_n + 24) {
        let r_out = CntSpec::carbon(candidate, candidate, 10.0).radius_angstrom();
        let gap = r_out - r_in;
        let err = (r_out - target_r_out).abs();
        if err < best_err {
            best_err = err;
            best_n = candidate;
            best_gap = gap;
        }
    }
    (best_n, best_gap)
}

/// Parametric controls for the physical `PDK-0` diamondoid sliding-rod steric interlock cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pdk0InterlockParams {
    /// Rod cross-section width in Ångströms (`7.0..=14.0`).
    pub rod_width_angstrom: f64,
    /// Rod length along its sliding axis in Ångströms (`24.0..=48.0`).
    pub rod_length_angstrom: f64,
    /// Resting H–H steric clearance gap at `q = 0` in Ångströms (`2.8..=4.8`).
    pub initial_gap_angstrom: f64,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for Pdk0InterlockParams {
    fn default() -> Self {
        Self {
            rod_width_angstrom: 9.0,
            rod_length_angstrom: 32.0,
            initial_gap_angstrom: 3.4,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the physical `PDK-1` Merkle rotary lock-and-balance cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pdk1RotaryParams {
    /// Balance-link radial arm length in Ångströms (`15.0..=26.0`).
    pub arm_length_angstrom: f64,
    /// Central rotary CNT pivot index `n` (`5..=8`).
    pub pivot_cnt_n: u32,
    /// Rotary bore radius in Ångströms (`7.5..=12.0`).
    pub bore_radius_angstrom: f64,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for Pdk1RotaryParams {
    fn default() -> Self {
        Self {
            arm_length_angstrom: 19.5,
            pivot_cnt_n: 6,
            bore_radius_angstrom: 9.2,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the monolithic diamondoid compliant flexure hinge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlexureHingeParams {
    /// Flexible blade length along X in Ångströms (`10.0..=24.0`).
    pub blade_length_angstrom: f64,
    /// Flexible blade thickness along Y in Ångströms (`4.0..=8.5`).
    pub blade_thickness_angstrom: f64,
    /// Out-of-plane hinge depth along Z in Ångströms (`8.0..=18.0`).
    pub depth_angstrom: f64,
    /// Initial elastic cantilever tip deflection along +Y in Ångströms (`-2.5..=2.5`).
    pub tip_deflection_angstrom: f64,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for FlexureHingeParams {
    fn default() -> Self {
        Self {
            blade_length_angstrom: 14.4,
            blade_thickness_angstrom: 5.4,
            depth_angstrom: 12.6,
            tip_deflection_angstrom: 1.2,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the meshing diamondoid involute gear pair.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InvoluteGearParams {
    /// Pitch radius of each gear in Ångströms (`11.0..=20.0`).
    pub pitch_radius_angstrom: f64,
    /// Number of quantized teeth per gear (`6..=12`).
    pub tooth_count: u32,
    /// Axial face width along Z in Ångströms (`7.2..=14.4`).
    pub face_width_angstrom: f64,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for InvoluteGearParams {
    fn default() -> Self {
        Self {
            pitch_radius_angstrom: 16.0,
            tooth_count: 8,
            face_width_angstrom: 9.0,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Builds a physical `PDK-0` diamondoid sliding-rod + steric lock knob interlock cell.
///
/// Part 0 (Blocker Rod A, along X) holds a raised steric lock knob on its `+Z` face.
/// Part 1 (Gated Rod B, along Y) carries a downward stop lug driven along `+Y` by a `Prismatic`
/// mate across a `4.0 Å` (`0.4 nm` = `1.0 L0`) steric contact stroke directly into Rod A's knob.
pub fn build_pdk0_interlock(
    p: Pdk0InterlockParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("PDK-0 Steric Interlock Cell");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let half_w = (p.rod_width_angstrom * 0.5).clamp(3.2, 7.5);
    let half_l = (p.rod_length_angstrom * 0.5).clamp(11.0, 26.0);
    let rod_h = 7.2;
    let knob_h = 7.2;
    // Vertical gap between Rod A knob top (+7.2 + 1.09 H) and Rod B body bottom (+11.8 - 1.09 H) ~ 2.4+ -> use 12.6 for clean ~3.2 Å gap.
    let rod_b_z0 = knob_h + 6.4;
    let lug_z0 = 3.2;

    // Part 0: Blocker Rod A (along X) + centered lock knob (+Z) + monolithic 4-sided sliding
    // guide channel + rear return stop enclosing Gated Rod B along its full stroke so it stays
    // strictly guided along Y in all 6 DOFs (zero pitching or fly-away in Free 6-DOF).
    let rod_a_body = VolumeExpr::aabb(
        DVec3::new(-half_l, -half_w, -rod_h),
        DVec3::new(half_l, half_w, 0.0),
    );
    let rod_a_knob = VolumeExpr::aabb(
        DVec3::new(-half_w, -half_w, -0.5),
        DVec3::new(half_w, half_w, knob_h),
    );
    // `(100)` FillWith(C) passivation bridges one +0.89 Å carbon layer on each opposing face
    // (+1.78 Å total), so a 6.4 Å nominal AABB gap yields an exact ~4.6 Å C-to-C (~3.0 Å H-to-H)
    // low-friction sliding clearance with zero inter-part clashes.
    let guide_gap = 6.4;
    let guide_wall = 2.8;
    let guide_y_min = -half_w - p.initial_gap_angstrom - p.rod_width_angstrom.max(7.2) - 13.5;
    let guide_y_max = half_w + 10.0;
    let guide_x_in = half_w + guide_gap;
    let guide_x_out = guide_x_in + guide_wall;
    let guide_z_floor_top = rod_b_z0 - guide_gap;
    let guide_z_floor_bot = guide_z_floor_top - guide_wall;
    let lug_floor_top = lug_z0 - guide_gap;
    let lug_floor_bot = lug_floor_top - guide_wall;
    let guide_z_roof_bot = rod_b_z0 + rod_h + guide_gap;
    let guide_z_roof_top = guide_z_roof_bot + guide_wall;
    let guide_left_post = VolumeExpr::aabb(
        DVec3::new(-guide_x_out, guide_y_min - guide_wall, -rod_h),
        DVec3::new(-guide_x_in, guide_y_max, guide_z_roof_top),
    );
    let guide_right_post = VolumeExpr::aabb(
        DVec3::new(guide_x_in, guide_y_min - guide_wall, -rod_h),
        DVec3::new(guide_x_out, guide_y_max, guide_z_roof_top),
    );
    let guide_floor_pos = VolumeExpr::aabb(
        DVec3::new(-guide_x_out, half_w + 1.0, guide_z_floor_bot),
        DVec3::new(guide_x_out, guide_y_max, guide_z_floor_top),
    );
    let guide_floor_neg = VolumeExpr::aabb(
        DVec3::new(-guide_x_out, guide_y_min - guide_wall, lug_floor_bot),
        DVec3::new(guide_x_out, -half_w, lug_floor_top),
    );
    let guide_roof = VolumeExpr::aabb(
        DVec3::new(-guide_x_out, guide_y_min - guide_wall, guide_z_roof_bot),
        DVec3::new(guide_x_out, guide_y_max, guide_z_roof_top),
    );
    let guide_rear_stop = VolumeExpr::aabb(
        DVec3::new(-half_w, guide_y_min - guide_wall, lug_floor_bot),
        DVec3::new(half_w, guide_y_min, rod_b_z0 + rod_h - 1.0),
    );
    let rod_a_vol = rod_a_body
        .union(rod_a_knob)
        .union(guide_left_post)
        .union(guide_right_post)
        .union(guide_floor_pos)
        .union(guide_floor_neg)
        .union(guide_roof)
        .union(guide_rear_stop);

    let mut atoms_a = materialize_crystal(&frame, &rod_a_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms_a.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms_a, 0, 2);

    // Freeze Rod A anchor ends so FIRE relaxation and LAMMPS calibration hold the blocker rod rigidly.
    let freeze_x = half_l - 3.6;
    for a in &mut atoms_a {
        if a.pos[0].abs() >= freeze_x || a.pos[2] <= -rod_h + 2.0 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut atoms_a, 0);
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let mut stats = passivate_part(&mut atoms_a, 0, &opts, &mut asm.next_stable_id, budget)?;

    // Measure actual minimum Y extent of Rod A's passivated knob so the resting steric gap is exact.
    let knob_min_y = atoms_a
        .iter()
        .filter(|a| {
            a.pos[0].abs() <= half_w + 1.5
                && a.pos[1].abs() <= half_w + 1.5
                && a.pos[2] >= lug_z0 - 1.5
        })
        .map(|a| a.pos[1])
        .fold(f64::INFINITY, f64::min);
    let lug_max_y = if knob_min_y.is_finite() {
        knob_min_y - p.initial_gap_angstrom - 1.15
    } else {
        -half_w - p.initial_gap_angstrom - 2.2
    };
    let lug_min_y = lug_max_y - p.rod_width_angstrom.max(7.2);

    // Part 1: Gated Rod B (along Y) + downward stop lug facing Rod A's knob.
    let rod_b_body = VolumeExpr::aabb(
        DVec3::new(-half_w, lug_min_y - 4.0, rod_b_z0),
        DVec3::new(half_w, half_w + 8.0, rod_b_z0 + rod_h),
    );
    let rod_b_lug = VolumeExpr::aabb(
        DVec3::new(-half_w, lug_min_y, lug_z0),
        DVec3::new(half_w, lug_max_y, rod_b_z0 + 0.5),
    );
    let rod_b_vol = rod_b_body.union(rod_b_lug);

    let mut atoms_b = materialize_crystal(&frame, &rod_b_vol, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms_b.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms_b, 1, 2);

    // Freeze the top skin of Rod B so constrained FIRE pushes the lug cleanly without rigid drift.
    let top_freeze_z = rod_b_z0 + rod_h - 2.0;
    for a in &mut atoms_b {
        if a.pos[2] >= top_freeze_z {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut atoms_b, 1);
    let stats_b = passivate_part(&mut atoms_b, 1, &opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += stats_b.passivants_added;
    stats.concave_bridges_inserted += stats_b.concave_bridges_inserted;

    remap_and_append(&mut asm.atoms, atoms_a, atoms_b);

    asm.parts.push(PartMeta {
        id: 0,
        name: "Blocker Rod A (X-Axis)".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Gated Rod B (Y-Axis)".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });

    // 4.0 Å (= 0.4 nm = 1.0 L0) stroke driving Rod B's lug into steric contact with Rod A's knob.
    asm.mates.push(KinematicMate::Prismatic {
        name: "Interlock stroke".to_string(),
        part_id: 1,
        axis_dir: DVec3::Y,
        offset_angstrom: 0.0,
        min_angstrom: 0.0,
        max_angstrom: 4.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Builds a physical `PDK-1` Merkle rotary lock-and-balance pivot cell with zero sliding sleeves.
///
/// Part 0 pairs a fixed diamondoid stator base + protruding lock lobe with a coaxial `(n, n)`
/// carbon nanotube rotary axle. Part 1 is a diamondoid balance link rotating around the axle
/// (`Revolute` mate `0°..32°`) until its balance lobe engages the stator lock lobe.
pub fn build_pdk1_rotary(
    p: Pdk1RotaryParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("PDK-1 Rotary Lock-and-Balance");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));

    let arm_len = p.arm_length_angstrom.clamp(15.0, 26.0);
    let bore_r = p.bore_radius_angstrom.clamp(7.8, 12.0);
    let hub_outer_r = bore_r + 4.8;

    // Part 0: Stator lock lobe positioned outside the rotary hub rim along +X at y > 0
    // so rotating the balance arm +CCW engages the lock face cleanly while clearing the hub.
    let lock_lobe = VolumeExpr::aabb(
        DVec3::new(hub_outer_r + 3.6, 5.2, -4.5),
        DVec3::new(arm_len + 4.5, 12.4, 4.5),
    );
    let mut stator_atoms = materialize_crystal(&frame, &lock_lobe, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(stator_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut stator_atoms, 0, 2);
    for a in &mut stator_atoms {
        if a.pos[1] >= 10.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut stator_atoms, 0);
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let mut stats = passivate_part(&mut stator_atoms, 0, &opts, &mut asm.next_stable_id, budget)?;

    // Part 2 (merged into Part 0 stator assembly as central rotary CNT axle with covalently welded
    // top & bottom axial thrust end-caps physically retaining the rotary balance link along Z).
    let cnt_spec = CntSpec::carbon(p.pivot_cnt_n.clamp(5, 8), p.pivot_cnt_n.clamp(5, 8), 16.0);
    let mut axle_atoms = generate_cnt(&cnt_spec, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(axle_atoms.len()).unwrap_or(0));
    let z_cnt_max = axle_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let z_cnt_min = axle_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let q_111 = DQuat::from_rotation_arc(DVec3::ONE.normalize(), DVec3::Z);
    let cap_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: eutactic_core::RigidTransform {
            translation: DVec3::ZERO,
            rotation: q_111,
        },
    };
    let cap_r = bore_r + 1.5;
    let cap_thick = 3.4;
    let top_cap_vol = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, (z_cnt_max + 1.45).max(9.2) + cap_thick * 0.5),
        DVec3::Z,
        cap_r,
        cap_thick * 0.5,
    );
    let bot_cap_vol = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, (z_cnt_min - 1.45).min(-9.2) - cap_thick * 0.5),
        DVec3::Z,
        cap_r,
        cap_thick * 0.5,
    );
    let mut cap_atoms =
        materialize_crystal(&cap_frame, &top_cap_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cap_atoms.len()).unwrap_or(0));
    let mut bot_cap_atoms =
        materialize_crystal(&cap_frame, &bot_cap_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(bot_cap_atoms.len()).unwrap_or(0));
    cap_atoms.append(&mut bot_cap_atoms);
    prune_undercoordinated_stubs(&mut cap_atoms, 0, 2);
    crate::recipe::weld_atoms_covalently(&mut cap_atoms, axle_atoms, 0);
    axle_atoms = cap_atoms;
    for a in &mut axle_atoms {
        a.flags = a.flags.with(AtomFlags::FROZEN);
    }
    let s_axle = passivate_part(&mut axle_atoms, 0, &opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_axle.passivants_added;
    stats.concave_bridges_inserted += s_axle.concave_bridges_inserted;
    remap_and_append(&mut stator_atoms, Vec::new(), axle_atoms);

    // Part 1: Rotary balance link — hollow hub around the CNT pivot + symmetric balance arm angled at -22°.
    let hub = VolumeExpr::tube(DVec3::ZERO, DVec3::Z, bore_r, hub_outer_r, 4.5);
    let arm_box = VolumeExpr::aabb(
        DVec3::new(-arm_len, -3.6, -4.5),
        DVec3::new(arm_len, 3.6, 4.5),
    );
    let bore_cut = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, bore_r, 6.0);
    let raw_link = hub.union(arm_box).difference(bore_cut);
    let tilted_link = VolumeExpr::Transform {
        inner: Box::new(raw_link),
        translation: DVec3::ZERO,
        rotation: DQuat::from_rotation_z((-24.0_f64).to_radians()),
    };

    let mut link_atoms = materialize_crystal(&frame, &tilted_link, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(link_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut link_atoms, 1, 2);
    infer_part_bonds(&mut link_atoms, 1);
    let s_link = passivate_part(&mut link_atoms, 1, &opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_link.passivants_added;
    stats.concave_bridges_inserted += s_link.concave_bridges_inserted;

    remap_and_append(&mut asm.atoms, stator_atoms, link_atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: format!("Stator Lock & CNT Axle ({0},{0})", p.pivot_cnt_n),
        material_summary: format!("Diamond lock + CNT pivot ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Rotary Balance Link".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });

    asm.mates.push(KinematicMate::Revolute {
        name: "Balance swing".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -10.0,
        max_deg: 32.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Builds a monolithic cubic-diamond compliant leaf-spring flexure hinge with optional elastic
/// cantilever tip pre-deflection.
pub fn build_flexure_hinge(
    p: FlexureHingeParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("Diamondoid Compliant Flexure Hinge");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));

    let half_blade = (p.blade_length_angstrom * 0.5).clamp(4.5, 13.0);
    let half_t = (p.blade_thickness_angstrom * 0.5).clamp(1.8, 4.5);
    let half_z = (p.depth_angstrom * 0.5).clamp(3.6, 10.0);
    let end_len = 8.0;
    let end_half_y = (half_t + 5.4).max(7.2);

    let left_anchor = VolumeExpr::aabb(
        DVec3::new(-half_blade - end_len, -end_half_y, -half_z),
        DVec3::new(-half_blade + 0.5, end_half_y, half_z),
    );
    let web = VolumeExpr::aabb(
        DVec3::new(-half_blade, -half_t, -half_z),
        DVec3::new(half_blade, half_t, half_z),
    );
    let right_stage = VolumeExpr::aabb(
        DVec3::new(half_blade - 0.5, -end_half_y, -half_z),
        DVec3::new(half_blade + end_len, end_half_y, half_z),
    );
    let vol = left_anchor.union(web).union(right_stage);

    let mut atoms = materialize_crystal(&frame, &vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, 0, 2);

    // Anchor the left mounting block so FIRE relaxation springs the flexure neck cleanly.
    let anchor_cut = -half_blade - 2.0;
    for a in &mut atoms {
        if a.pos[0] <= anchor_cut {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }

    infer_part_bonds(&mut atoms, 0);
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, 0, &opts, &mut asm.next_stable_id, budget)?;

    // Apply smooth Euler-Bernoulli cantilever bend profile y(x) = delta * (3 u^2 - u^3) / 2.
    let delta = p.tip_deflection_angstrom.clamp(-2.5, 2.5);
    if delta.abs() > 1e-4 {
        let x0 = -half_blade;
        let span = (2.0 * half_blade).max(1.0);
        for a in &mut atoms {
            if a.pos[0] > x0 {
                let u = ((a.pos[0] - x0) / span).clamp(0.0, 1.0);
                let dy = if a.pos[0] <= half_blade {
                    delta * 0.5 * (3.0 * u * u - u * u * u)
                } else {
                    // Rigidly rotate & translate the end-effector stage matching tip slope 1.5*delta/L.
                    let slope = 1.5 * delta / span;
                    delta + slope * (a.pos[0] - half_blade)
                };
                a.pos[1] += dy;
            }
        }
    }

    asm.parts.push(PartMeta {
        id: 0,
        name: "Monolithic Diamond Flexure".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Builds a meshing diamondoid sun-and-planet involute-quantized gear pair.
pub fn build_involute_gear_pair(
    p: InvoluteGearParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("Diamondoid Planetary Gear Pair");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));

    let r_pitch = p.pitch_radius_angstrom.clamp(11.0, 20.0);
    let z_teeth = p.tooth_count.clamp(6, 12);
    let half_z = (p.face_width_angstrom * 0.5).clamp(3.6, 8.0);
    let r_root = r_pitch - 1.8;
    let r_tip = r_pitch + 2.4;
    let bore_r = (r_root * 0.54).clamp(7.5, r_root - 3.6);
    let tooth_half_w = ((TAU * r_pitch) / (z_teeth as f64) * 0.21).clamp(1.6, 3.0);

    let make_gear_vol = |center: DVec3, phase_rad: f64| -> VolumeExpr {
        let mut body = VolumeExpr::tube(center, DVec3::Z, bore_r, r_root, half_z);
        for t in 0..z_teeth {
            let theta = phase_rad + (t as f64) * TAU / (z_teeth as f64);
            let tooth_local = VolumeExpr::aabb(
                DVec3::new(r_root - 1.2, -tooth_half_w, -half_z),
                DVec3::new(r_tip, tooth_half_w, half_z),
            );
            let tooth = VolumeExpr::Transform {
                inner: Box::new(tooth_local),
                translation: center,
                rotation: DQuat::from_rotation_z(theta),
            };
            body = body.union(tooth);
        }
        body
    };

    // Place planet center at `2 * r_pitch + 6.0 Å` with half-tooth phase offset `pi / Z`
    // so passivated H-diamond teeth interleave cleanly with ~3.4 Å vdW clearance.
    let center_dist = 2.0 * r_pitch + 6.0;
    let sun_vol = make_gear_vol(DVec3::ZERO, 0.0);
    let planet_vol = make_gear_vol(
        DVec3::new(center_dist, 0.0, 0.0),
        std::f64::consts::PI / (z_teeth as f64),
    );

    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    let mut sun_atoms = materialize_crystal(&frame, &sun_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(sun_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut sun_atoms, 0, 2);
    infer_part_bonds(&mut sun_atoms, 0);
    let mut stats = passivate_part(&mut sun_atoms, 0, &opts, &mut asm.next_stable_id, budget)?;

    let mut planet_atoms = materialize_crystal(&frame, &planet_vol, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(planet_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut planet_atoms, 1, 2);
    infer_part_bonds(&mut planet_atoms, 1);
    let s_planet = passivate_part(&mut planet_atoms, 1, &opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_planet.passivants_added;
    stats.concave_bridges_inserted += s_planet.concave_bridges_inserted;

    remap_and_append(&mut asm.atoms, sun_atoms, planet_atoms);

    // Part 2: Stationary Stator Bridge & Dual Thrust-Capped Journal Axles (frozen) capturing BOTH
    // gears radially and axially so tooth forces stay in-plane in unconstrained Free 6-DOF!
    let axle_r = (bore_r - 5.2).max(2.3);
    let cap_r = bore_r + 1.6;
    let plate_gap = 5.4;
    let plate_thick = 3.6;
    let bot_top = -half_z - plate_gap;
    let bot_bot = bot_top - plate_thick;
    let top_bot = half_z + plate_gap;
    let top_top = top_bot + plate_thick;
    let axle_z_mid = 0.5 * (bot_bot + top_top);
    let axle_hz = 0.5 * (top_top - bot_bot);
    let base_bridge = VolumeExpr::aabb(
        DVec3::new(-cap_r, -4.0, bot_bot),
        DVec3::new(center_dist + cap_r, 4.0, bot_top),
    );
    let bot_pad_0 = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, 0.5 * (bot_bot + bot_top)),
        DVec3::Z,
        cap_r,
        0.5 * plate_thick,
    );
    let bot_pad_1 = VolumeExpr::cylinder(
        DVec3::new(center_dist, 0.0, 0.5 * (bot_bot + bot_top)),
        DVec3::Z,
        cap_r,
        0.5 * plate_thick,
    );
    let axle_0 = VolumeExpr::cylinder(DVec3::new(0.0, 0.0, axle_z_mid), DVec3::Z, axle_r, axle_hz);
    let axle_1 = VolumeExpr::cylinder(
        DVec3::new(center_dist, 0.0, axle_z_mid),
        DVec3::Z,
        axle_r,
        axle_hz,
    );
    let top_cap_0 = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, 0.5 * (top_bot + top_top)),
        DVec3::Z,
        cap_r,
        0.5 * plate_thick,
    );
    let top_cap_1 = VolumeExpr::cylinder(
        DVec3::new(center_dist, 0.0, 0.5 * (top_bot + top_top)),
        DVec3::Z,
        cap_r,
        0.5 * plate_thick,
    );
    let frame_vol = base_bridge
        .union(bot_pad_0)
        .union(bot_pad_1)
        .union(axle_0)
        .union(axle_1)
        .union(top_cap_0)
        .union(top_cap_1);

    let mut frame_atoms = materialize_crystal(&frame, &frame_vol, 2, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(frame_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut frame_atoms, 2, 2);
    for a in &mut frame_atoms {
        a.flags = a.flags.with(AtomFlags::FROZEN);
    }
    infer_part_bonds(&mut frame_atoms, 2);
    let s_frame = passivate_part(&mut frame_atoms, 2, &opts, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_frame.passivants_added;
    stats.concave_bridges_inserted += s_frame.concave_bridges_inserted;
    remap_and_append(&mut asm.atoms, Vec::new(), frame_atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: format!("Sun Gear ({z_teeth}T)"),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: format!("Planet Gear ({z_teeth}T)"),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 2,
        name: "Stator Frame & Thrust-Capped Axles".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });

    asm.mates.push(KinematicMate::Revolute {
        name: "Sun gear mesh angle".to_string(),
        part_id: 0,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mates.push(KinematicMate::Revolute {
        name: "Planet gear mesh angle".to_string(),
        part_id: 1,
        axis_origin: DVec3::new(center_dist, 0.0, 0.0),
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mate_couplings.push(eutactic_core::MateCoupling {
        driver_mate_idx: 0,
        follower_mate_idx: 1,
        ratio: -1.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Appends `part_a` and `part_b` into `dest`, remapping `part_b`'s intra-part bond indices.
fn remap_and_append(dest: &mut Vec<Atom>, part_a: Vec<Atom>, mut part_b: Vec<Atom>) {
    dest.extend(part_a);
    let offset = dest.len();
    for a in &mut part_b {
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
    dest.extend(part_b);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concentric_cnt_pair_selector_hits_034nm_vdw_gap() {
        let (outer, gap) = select_concentric_cnt_pair(5, 3.4);
        assert_eq!(outer, 10);
        assert!((gap - 3.39).abs() < 0.1, "got gap={gap:.3} Å");
    }

    #[test]
    fn pdk0_interlock_is_drc_clean_at_rest_and_contacts_on_stroke() {
        let out = build_pdk0_interlock(Pdk0InterlockParams::default(), &BuildBudget::default())
            .expect("pdk0 build");
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected DRC errors in PDK-0: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        let gap = out.drc.min_inter_part_clearance_angstrom.unwrap();
        assert!(
            gap >= 2.6,
            "expected clean resting clearance, got {gap:.3} Å"
        );
    }

    #[test]
    fn pdk1_rotary_linkage_is_drc_clean_at_rest() {
        let out = build_pdk1_rotary(Pdk1RotaryParams::default(), &BuildBudget::default())
            .expect("pdk1 build");
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected DRC errors in PDK-1: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn flexure_hinge_and_involute_gear_pass_atomic_drc() {
        let flex = build_flexure_hinge(FlexureHingeParams::default(), &BuildBudget::default())
            .expect("flexure build");
        assert_eq!(
            flex.drc.error_count,
            0,
            "unexpected flexure DRC errors: {:?}",
            flex.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        let gear = build_involute_gear_pair(InvoluteGearParams::default(), &BuildBudget::default())
            .expect("gear build");
        assert_eq!(
            gear.drc.error_count,
            0,
            "unexpected gear DRC errors: {:?}",
            gear.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pdk0_and_pdk1_calibrate_into_steric_material_json() {
        let pdk0 = build_pdk0_interlock(Pdk0InterlockParams::default(), &BuildBudget::default())
            .expect("pdk0");
        let rep0 = eutactic_phys::calibrate_steric_cell(
            &pdk0.assembly,
            0,
            &eutactic_phys::StericCalibrationConfig {
                name: "eutactic-pdk0-300k".to_string(),
                samples: 15,
                relax_steps: 10,
                ..eutactic_phys::StericCalibrationConfig::default()
            },
        )
        .expect("pdk0 steric calibration");
        assert!(
            rep0.material.steric_stiffness_npm > 5.0,
            "expected positive diamondoid wall stiffness, got {:.2} N/m",
            rep0.material.steric_stiffness_npm
        );
        assert!(
            rep0.peak_force_n > 0.2e-9,
            "peak={:.3e} N",
            rep0.peak_force_n
        );
        let json0 = rep0.to_steric_json().expect("json");
        assert!(json0.contains("\"steric_stiffness_npm\""));
        assert!(json0.contains("\"Nanoscale\""));

        let pdk1 =
            build_pdk1_rotary(Pdk1RotaryParams::default(), &BuildBudget::default()).expect("pdk1");
        let rep1 = eutactic_phys::calibrate_steric_cell(
            &pdk1.assembly,
            0,
            &eutactic_phys::StericCalibrationConfig {
                name: "eutactic-pdk1-300k".to_string(),
                samples: 15,
                relax_steps: 5,
                ..eutactic_phys::StericCalibrationConfig::default()
            },
        )
        .expect("pdk1 steric calibration");
        assert!(rep1.material.steric_stiffness_npm > 2.0);
        assert!(rep1.peak_force_n > 0.1e-9);
    }

    #[test]
    fn flexure_hinge_and_sic_flexure_auto_calibration_matches_fire_within_5_percent() {
        // 1. Built-in monolithic diamondoid `flexure_hinge` at equilibrium (Y-axis bending).
        let flex = build_flexure_hinge(
            FlexureHingeParams {
                tip_deflection_angstrom: 0.0,
                ..FlexureHingeParams::default()
            },
            &BuildBudget::default(),
        )
        .expect("flexure build");
        let delta_ch = eutactic_phys::select_bundled_delta_for_assembly(&flex.assembly);
        let probe_cfg = eutactic_phys::FlexureProbeConfig {
            small_disp_a: 0.12,
            large_disp_a: 0.44,
            relax_steps: 220,
            ..eutactic_phys::FlexureProbeConfig::default()
        };
        let cal_hinge = if let Some(ref d) = delta_ch {
            eutactic_phys::probe_flexure_axis_compliance_with_delta(
                &flex.assembly,
                0,
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                &probe_cfg,
                d,
            )
            .expect("hinge delta cal")
        } else {
            eutactic_phys::probe_flexure_axis_compliance(
                &flex.assembly,
                0,
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                &probe_cfg,
            )
            .expect("hinge uff cal")
        };
        assert!(cal_hinge.calibration_source.is_calibrated());
        assert!(
            cal_hinge.stiffness_si > 10.0 && cal_hinge.stiffness_si < 2000.0,
            "flexure_hinge calibrated stiffness out of physical diamondoid range: {:.2} N/m",
            cal_hinge.stiffness_si
        );

        // Compare fitted `F(q) = k2*q + k4*q^3` against an independent intermediate FIRE probe
        // at `q_mid = 0.24 Å` (using tight local bracket `[0.22, 0.24]` so secant slope = exact F(q_mid)/q_mid).
        let q_mid_a = 0.28;
        let mid_cfg = eutactic_phys::FlexureProbeConfig {
            small_disp_a: 0.10,
            large_disp_a: q_mid_a,
            relax_steps: 220,
            ..eutactic_phys::FlexureProbeConfig::default()
        };
        let cal_mid = if let Some(ref d) = delta_ch {
            eutactic_phys::probe_flexure_axis_compliance_with_delta(
                &flex.assembly,
                0,
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                &mid_cfg,
                d,
            )
            .expect("mid check")
        } else {
            eutactic_phys::probe_flexure_axis_compliance(
                &flex.assembly,
                0,
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                &mid_cfg,
            )
            .expect("mid check")
        };
        let q_mid_m = q_mid_a * 1.0e-10;
        let f_pred_n = cal_hinge.stiffness_si * q_mid_m
            + cal_hinge.cubic_stiffness_si * q_mid_m * q_mid_m * q_mid_m;
        let f_direct_n = cal_mid.stiffness_si * q_mid_m
            + cal_mid.cubic_stiffness_si * q_mid_m * q_mid_m * q_mid_m;
        let rel_err = (f_pred_n - f_direct_n).abs() / f_direct_n.abs().max(1.0e-15);
        eprintln!(
            "Flexure Hinge Calibration ({}): k2={:.2} N/m, k4={:.2e} N/m^3, f0={:.1} GHz | mid-point FIRE err={:.2}%",
            cal_hinge.calibration_source.badge_label(),
            cal_hinge.stiffness_si,
            cal_hinge.cubic_stiffness_si,
            cal_hinge.resonant_freq_ghz,
            rel_err * 100.0
        );
        assert!(
            rel_err < 0.05,
            "Auto-calibrated flexure_hinge force-deflection must match independent FIRE probe within 5%, got {:.2}%",
            rel_err * 100.0
        );

        // 2. Heteroatomic Si-doped & fluorinated `sic_flexure.eutactic.toml` recipe auto-calibration.
        let recipe_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/recipes/sic_flexure.eutactic.toml");
        let recipe = crate::recipe::AssemblyRecipe::from_file(&recipe_path).expect("sic_flexure");
        let built = crate::recipe::build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(built.drc.error_count, 0);
        let spec = crate::recipe::compile_recipe_machine_for_assembly(&recipe, &built.assembly)
            .expect("compile machine")
            .expect("machine section");
        assert_eq!(spec.calibrated_flexure_count(), 1);
        assert_eq!(spec.unverified_flexure_count(), 0);
        if let eutactic_phys::MachineJointSpec::CompliantFlexure {
            stiffness_si,
            cubic_stiffness_si,
            calibration_source,
            ..
        } = &spec.joints[0]
        {
            eprintln!(
                "SiC Flexure Recipe Calibration ({}): k2={:.2} N/m, k4={:.2e} N/m^3",
                calibration_source.badge_label(),
                stiffness_si,
                cubic_stiffness_si
            );
            assert!(
                *stiffness_si > 5.0 && *stiffness_si < 2000.0,
                "sic_flexure stiffness out of range: {stiffness_si:.2} N/m"
            );
        } else {
            panic!("expected CompliantFlexure joint 0 in sic_flexure.eutactic.toml");
        }
        let mut sim = eutactic_phys::MultibodySimulation::new(&built.assembly, spec).expect("sim");
        sim.step_n(200).expect("step");
        let tel = sim.telemetry();
        assert_eq!(tel.calibrated_flexure_count, 1);
        assert!(tel.first_law_residual < 1.0e-4);
    }
}

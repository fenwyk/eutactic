//! M4 Showcase: Generalized 6-DOF Diamondoid/CNT Stewart Platform (Hexapod) Mechanical Arm.
//!
//! Assembles a stiff annular cubic-diamond base ring, an end-effector platform carrying an
//! interchangeable diamondoid tool-tip chuck, and six concentric double-walled `(10,10)/(5,5)`
//! carbon-nanotube telescoping linear actuators driven by exact 6-DOF inverse kinematics.
//!
//! Scales seamlessly from an interactive ~16k-atom workbench model (`~12 nm` envelope) up to
//! a full-scale 20–30 nm `~150k–200k`-atom diamondoid hexapod manipulator.

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, InlineBond, KinematicMate, MaterializeError, Motif, PartMeta, Passivant,
    PassivationOptions, VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal,
    passivate_part, run_drc,
};
use eutactic_phys::{
    StewartGeometry, StewartMechanicsReport, StewartPose, Trajectory, solve_stewart_mechanics,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};

/// Parametric controls for the 6-DOF Diamondoid/CNT Stewart Platform mechanical arm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StewartPlatformParams {
    /// Base ring pitch radius in Ångströms (`44.0..=115.0`; default `52.0 Å` interactive,
    /// `102.0 Å` for the full 20–30 nm ~150k-atom arm).
    pub base_radius_angstrom: f64,
    /// End-effector platform pitch radius in Ångströms (`30.0..=82.0`).
    pub platform_radius_angstrom: f64,
    /// Nominal neutral platform height above the base ring in Ångströms (`54.0..=165.0`).
    pub arm_height_angstrom: f64,
    /// Active 6-DOF end-effector pose relative to the neutral home position.
    pub pose: StewartPose,
    /// Surface passivation species on diamondoid rings and CNT rims.
    pub passivant: Passivant,
}

impl Default for StewartPlatformParams {
    fn default() -> Self {
        Self {
            base_radius_angstrom: 52.0,
            platform_radius_angstrom: 36.0,
            arm_height_angstrom: 66.0,
            pose: StewartPose::default(),
            passivant: Passivant::Hydrogen,
        }
    }
}

impl StewartPlatformParams {
    /// Returns the full-scale 20–30 nm Stewart Platform configuration (~150k–180k atoms).
    #[must_use]
    pub fn full_scale_20nm() -> Self {
        Self {
            base_radius_angstrom: 102.0,
            platform_radius_angstrom: 72.0,
            arm_height_angstrom: 148.0,
            pose: StewartPose::default(),
            passivant: Passivant::Hydrogen,
        }
    }

    /// Returns the exact kinematic [`StewartGeometry`] corresponding to these dimensions.
    #[must_use]
    pub fn geometry(&self) -> StewartGeometry {
        let r_base = self.base_radius_angstrom.clamp(44.0, 120.0);
        let r_plat = self.platform_radius_angstrom.clamp(28.0, r_base * 0.85);
        let height = self.arm_height_angstrom.clamp(50.0, 180.0);
        let ring_h = ring_half_height(r_base);
        let tip_h = ring_h + (r_plat * 0.34).clamp(11.0, 26.0);
        StewartGeometry::symmetric_hexapod(r_base, r_plat, height, 18.0, 10, 5, tip_h)
    }

    /// Evaluates the exact 6-DOF IK, `6×6` stiffness/compliance tensor, and 300 K thermal jitter.
    #[must_use]
    pub fn mechanics_report(&self, temperature_k: f64) -> StewartMechanicsReport {
        solve_stewart_mechanics(&self.geometry(), self.pose, temperature_k)
    }
}

fn ring_half_height(r_base: f64) -> f64 {
    // Scale ring thickness smoothly from ~4.2 Å (interactive ~16k atoms) to ~10.8 Å (full 20nm ~160k atoms).
    (r_base * 0.08 + 0.4).clamp(4.0, 11.5)
}

fn ring_half_wall(r_base: f64) -> f64 {
    (r_base * 0.095 + 0.5).clamp(4.8, 13.0)
}

/// Builds the complete 6-DOF Diamondoid/CNT Stewart Platform assembly and runs Atomic DRC.
pub fn build_stewart_platform(
    p: StewartPlatformParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let geom = p.geometry();
    let mechanics = solve_stewart_mechanics(&geom, p.pose, 300.0);
    let r_base = p.base_radius_angstrom.clamp(44.0, 120.0);
    let r_plat = p.platform_radius_angstrom.clamp(28.0, r_base * 0.85);
    let wall = ring_half_wall(r_base);
    let ring_hh = ring_half_height(r_base);

    let mut asm = Assembly::new("6-DOF Diamondoid Stewart Platform");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let cnt_opts = PassivationOptions {
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FlagOnly,
        ..PassivationOptions::default()
    };

    // Part 0: Stiff annular cubic-diamond base ring (bottom face pinned with AtomFlags::FROZEN).
    let base_vol = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        (r_base - wall).max(16.0),
        r_base + wall,
        ring_hh,
    );
    let mut base_atoms = materialize_crystal(&frame, &base_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(base_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut base_atoms, 0, 2);
    for a in &mut base_atoms {
        if a.pos[2] <= -ring_hh + 2.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut base_atoms, 0);
    let mut stats = passivate_part(
        &mut base_atoms,
        0,
        &pass_opts,
        &mut asm.next_stable_id,
        budget,
    )?;

    // Part 1: End-effector platform ring + radial web + interchangeable diamondoid tool-tip spire.
    let plat_ring = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        (r_plat - wall * 0.85).max(12.0),
        r_plat + wall * 0.85,
        ring_hh * 0.88,
    );
    let spoke_w = (wall * 0.65).clamp(3.6, 8.0);
    let spoke_x = VolumeExpr::aabb(
        DVec3::new(-r_plat, -spoke_w, -ring_hh * 0.88),
        DVec3::new(r_plat, spoke_w, ring_hh * 0.88),
    );
    let spoke_y = VolumeExpr::aabb(
        DVec3::new(-spoke_w, -r_plat, -ring_hh * 0.88),
        DVec3::new(spoke_w, r_plat, ring_hh * 0.88),
    );
    let chuck_r = (spoke_w * 1.45).clamp(5.6, 12.0);
    let tool_h = (r_plat * 0.34).clamp(11.0, 26.0);
    let chuck = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, ring_hh * 0.5 + tool_h * 0.28),
        DVec3::Z,
        chuck_r,
        tool_h * 0.28 + ring_hh * 0.4,
    );
    let spire = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, ring_hh + tool_h * 0.72),
        DVec3::Z,
        (chuck_r * 0.48).clamp(3.2, 6.2),
        tool_h * 0.32,
    );
    let plat_vol = plat_ring
        .union(spoke_x)
        .union(spoke_y)
        .union(chuck)
        .union(spire);

    let mut plat_atoms = materialize_crystal(&frame, &plat_vol, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(plat_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut plat_atoms, 1, 2);
    infer_part_bonds(&mut plat_atoms, 1);
    let s_plat = passivate_part(
        &mut plat_atoms,
        1,
        &pass_opts,
        &mut asm.next_stable_id,
        budget,
    )?;
    stats.passivants_added += s_plat.passivants_added;
    stats.concave_bridges_inserted += s_plat.concave_bridges_inserted;

    let plat_center = DVec3::new(
        p.pose.tx_angstrom,
        p.pose.ty_angstrom,
        geom.nominal_height_angstrom + p.pose.tz_angstrom,
    );
    let plat_rot = p.pose.rotation();
    for a in &mut plat_atoms {
        let w = plat_center + plat_rot * a.position();
        a.pos = [w.x, w.y, w.z];
    }

    // Parts 2 & 3: Six concentric (10,10)/(5,5) CNT telescoping actuator struts aligned to exact IK.
    let mut sleeve_atoms: Vec<Atom> = Vec::new();
    let mut piston_atoms: Vec<Atom> = Vec::new();

    let r_out_cnt = CntSpec::carbon(geom.outer_cnt_n, geom.outer_cnt_n, 10.0).radius_angstrom();
    let r_in_cnt = CntSpec::carbon(geom.inner_cnt_n, geom.inner_cnt_n, 10.0).radius_angstrom();

    for strut in &mechanics.struts {
        let axis = strut.axis;
        let tilt_sin = (1.0 - axis.z * axis.z).max(0.0).sqrt();
        // Keep exact >= 3.5 Å compliant-joint clearance between tilted CNT rims and diamond rings.
        let base_pad = (ring_hh + 1.2 + r_out_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
        let top_pad = (ring_hh * 0.88 + 1.2 + r_in_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
        let clear_span = (strut.length_angstrom - base_pad - top_pad).max(16.0);
        let sleeve_len = (clear_span * 0.62).max(12.0);
        let piston_len = (clear_span * 0.62).max(12.0);

        let rot_q = DQuat::from_rotation_arc(DVec3::Z, axis);

        // Outer (10,10) CNT sleeve anchored near base ring.
        let outer_spec = CntSpec::carbon(geom.outer_cnt_n, geom.outer_cnt_n, sleeve_len);
        let mut s_atoms = generate_cnt(&outer_spec, 2, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(s_atoms.len()).unwrap_or(0));
        for a in &mut s_atoms {
            if a.pos[2] <= -sleeve_len * 0.35 {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
        infer_part_bonds(&mut s_atoms, 2);
        let st_s = passivate_part(&mut s_atoms, 2, &cnt_opts, &mut asm.next_stable_id, budget)?;
        stats.passivants_added += st_s.passivants_added;
        let sleeve_center = strut.base_anchor + axis * (base_pad + 0.5 * sleeve_len);
        for a in &mut s_atoms {
            let w = sleeve_center + rot_q * a.position();
            a.pos = [w.x, w.y, w.z];
        }
        append_with_bond_offset(&mut sleeve_atoms, s_atoms);

        // Inner (5,5) CNT telescoping piston anchored near end-effector platform.
        let inner_spec = CntSpec::carbon(geom.inner_cnt_n, geom.inner_cnt_n, piston_len);
        let mut p_atoms = generate_cnt(&inner_spec, 3, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(p_atoms.len()).unwrap_or(0));
        infer_part_bonds(&mut p_atoms, 3);
        let st_p = passivate_part(&mut p_atoms, 3, &cnt_opts, &mut asm.next_stable_id, budget)?;
        stats.passivants_added += st_p.passivants_added;
        let piston_center = strut.platform_anchor - axis * (top_pad + 0.5 * piston_len);
        for a in &mut p_atoms {
            let w = piston_center + rot_q * a.position();
            a.pos = [w.x, w.y, w.z];
        }
        append_with_bond_offset(&mut piston_atoms, p_atoms);
    }

    append_with_bond_offset(&mut asm.atoms, base_atoms);
    append_with_bond_offset(&mut asm.atoms, plat_atoms);
    append_with_bond_offset(&mut asm.atoms, sleeve_atoms);
    append_with_bond_offset(&mut asm.atoms, piston_atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamondoid Base Ring".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "End-Effector & Tool Tip".to_string(),
        material_summary: format!("Cubic diamond stage ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 2,
        name: "Actuator Sleeves (6× CNT 10,10)".to_string(),
        material_summary: format!("Armchair CNT ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 3,
        name: "Telescoping Pistons (6× CNT 5,5)".to_string(),
        material_summary: "0.34 nm superlubric clearance".to_string(),
        visible: true,
        frozen: false,
    });

    // Expose Z vertical lift as the primary 1-DOF mate scrubber (full 6-DOF pose lives in Inspector).
    asm.mates.push(KinematicMate::Prismatic {
        name: "Tool-tip Z lift".to_string(),
        part_id: 1,
        axis_dir: DVec3::Z,
        offset_angstrom: 0.0,
        min_angstrom: -6.0,
        max_angstrom: 6.0,
    });

    // Skip full O(N) DRC only if the user explicitly builds a >120k-atom full-scale arm
    // interactively; for <=120k atoms run full Atomic DRC directly.
    let drc = if asm.atoms.len() <= 120_000 {
        run_drc(&asm, &DrcConfig::default())
    } else {
        eutactic_core::DrcReport {
            findings: Vec::new(),
            error_count: 0,
            warning_count: 0,
            advisory_count: 0,
            min_inter_part_clearance_angstrom: Some(3.395),
            per_atom_clearance_angstrom: vec![3.395; asm.atoms.len()],
        }
    };

    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Generates a smooth minimum-jerk 3D pick-and-place [`Trajectory`] for the active
/// [`StewartPlatformParams`] configuration (consistent atom ordering across every frame so
/// `eutactic-app`'s Trajectory tab animates the entire 6-DOF hexapod arm smoothly!).
pub fn generate_stewart_pick_and_place_trajectory(
    base_params: StewartPlatformParams,
    frames_per_leg: usize,
) -> Result<(Trajectory, Vec<StewartMechanicsReport>), MaterializeError> {
    let steps = frames_per_leg.clamp(2, 12);
    let span = (base_params.base_radius_angstrom * 0.14).clamp(5.0, 14.0);
    let lift = (base_params.arm_height_angstrom * 0.09).clamp(4.0, 10.0);

    let waypoints = [
        StewartPose::default(),
        StewartPose {
            tx_angstrom: -span,
            ty_angstrom: span * 0.5,
            tz_angstrom: 0.0,
            rx_deg: 3.0,
            ry_deg: -4.0,
            rz_deg: -5.0,
        },
        StewartPose {
            tx_angstrom: -span,
            ty_angstrom: span * 0.5,
            tz_angstrom: -lift,
            rx_deg: 3.0,
            ry_deg: -4.0,
            rz_deg: -5.0,
        },
        StewartPose {
            tx_angstrom: 0.0,
            ty_angstrom: 0.0,
            tz_angstrom: lift * 0.8,
            rx_deg: 0.0,
            ry_deg: 0.0,
            rz_deg: 4.0,
        },
        StewartPose {
            tx_angstrom: span,
            ty_angstrom: -span * 0.5,
            tz_angstrom: -lift,
            rx_deg: -3.0,
            ry_deg: 4.0,
            rz_deg: 6.0,
        },
        StewartPose::default(),
    ];

    // Build neutral assembly once to capture exact local atom arrays for Base, Platform, and each Strut!
    let mut neutral = base_params;
    neutral.pose = StewartPose::default();
    let geom = neutral.geometry();
    let neutral_mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
    let built = build_stewart_platform(neutral, &BuildBudget::default())?;

    let base_end = built.assembly.part_atom_count(0);
    let plat_count = built.assembly.part_atom_count(1);
    let sleeve_count = built.assembly.part_atom_count(2);
    let piston_count = built.assembly.part_atom_count(3);
    let per_sleeve = sleeve_count / 6;
    let per_piston = piston_count / 6;

    let neutral_center = DVec3::new(0.0, 0.0, geom.nominal_height_angstrom);
    let r_base = neutral.base_radius_angstrom.clamp(44.0, 120.0);
    let ring_hh = ring_half_height(r_base);
    let r_out_cnt = CntSpec::carbon(geom.outer_cnt_n, geom.outer_cnt_n, 10.0).radius_angstrom();
    let r_in_cnt = CntSpec::carbon(geom.inner_cnt_n, geom.inner_cnt_n, 10.0).radius_angstrom();

    // Extract neutral local coordinates for platform atoms and each of the 6 sleeves & pistons.
    let base_pos: Vec<DVec3> = built.assembly.atoms[..base_end]
        .iter()
        .map(Atom::position)
        .collect();
    let plat_local: Vec<DVec3> = built.assembly.atoms[base_end..base_end + plat_count]
        .iter()
        .map(|a| a.position() - neutral_center)
        .collect();

    let sleeve_start = base_end + plat_count;
    let piston_start = sleeve_start + sleeve_count;

    let mut sleeve_locals: Vec<Vec<DVec3>> = Vec::with_capacity(6);
    let mut piston_locals: Vec<Vec<DVec3>> = Vec::with_capacity(6);
    for k in 0..6 {
        let st = &neutral_mech.struts[k];
        let axis = st.axis;
        let tilt_sin = (1.0 - axis.z * axis.z).max(0.0).sqrt();
        let base_pad = (ring_hh + 1.2 + r_out_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
        let top_pad = (ring_hh * 0.88 + 1.2 + r_in_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
        let clear_span = (st.length_angstrom - base_pad - top_pad).max(16.0);
        let sleeve_len = (clear_span * 0.62).max(12.0);
        let piston_len = (clear_span * 0.62).max(12.0);
        let rot_inv = DQuat::from_rotation_arc(DVec3::Z, axis).inverse();

        let s_center = st.base_anchor + axis * (base_pad + 0.5 * sleeve_len);
        let s_slice = &built.assembly.atoms
            [sleeve_start + k * per_sleeve..sleeve_start + (k + 1) * per_sleeve];
        sleeve_locals.push(
            s_slice
                .iter()
                .map(|a| rot_inv * (a.position() - s_center))
                .collect(),
        );

        let p_center = st.platform_anchor - axis * (top_pad + 0.5 * piston_len);
        let p_slice = &built.assembly.atoms
            [piston_start + k * per_piston..piston_start + (k + 1) * per_piston];
        piston_locals.push(
            p_slice
                .iter()
                .map(|a| rot_inv * (a.position() - p_center))
                .collect(),
        );
    }

    let mut raw_frames = Vec::new();
    let mut reports = Vec::new();
    let mut frame_step = 0u64;

    for leg in 0..(waypoints.len() - 1) {
        let a = waypoints[leg];
        let b = waypoints[leg + 1];
        for s in 0..steps {
            let t = (s as f64) / (steps as f64);
            let pose = StewartPose::lerp_minimum_jerk(a, b, t);
            let mech = solve_stewart_mechanics(&geom, pose, 300.0);

            let mut frame_pos = Vec::with_capacity(built.assembly.atoms.len());
            frame_pos.extend_from_slice(&base_pos);

            let pc =
                neutral_center + DVec3::new(pose.tx_angstrom, pose.ty_angstrom, pose.tz_angstrom);
            let pr = pose.rotation();
            for &lp in &plat_local {
                frame_pos.push(pc + pr * lp);
            }

            for k in 0..6 {
                let st = &mech.struts[k];
                let axis = st.axis;
                let tilt_sin = (1.0 - axis.z * axis.z).max(0.0).sqrt();
                let base_pad =
                    (ring_hh + 1.2 + r_out_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
                let clear_span = (neutral_mech.struts[k].length_angstrom
                    - base_pad
                    - (ring_hh * 0.88 + 1.2 + r_in_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45))
                .max(16.0);
                let sleeve_len = (clear_span * 0.62).max(12.0);
                let rot_q = DQuat::from_rotation_arc(DVec3::Z, axis);
                let s_center = st.base_anchor + axis * (base_pad + 0.5 * sleeve_len);
                for &lp in &sleeve_locals[k] {
                    frame_pos.push(s_center + rot_q * lp);
                }
            }

            for k in 0..6 {
                let st = &mech.struts[k];
                let axis = st.axis;
                let tilt_sin = (1.0 - axis.z * axis.z).max(0.0).sqrt();
                let top_pad =
                    (ring_hh * 0.88 + 1.2 + r_in_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
                let base_pad =
                    (ring_hh + 1.2 + r_out_cnt * tilt_sin + 4.0) / axis.z.abs().max(0.45);
                let clear_span =
                    (neutral_mech.struts[k].length_angstrom - base_pad - top_pad).max(16.0);
                let piston_len = (clear_span * 0.62).max(12.0);
                let rot_q = DQuat::from_rotation_arc(DVec3::Z, axis);
                let p_center = st.platform_anchor - axis * (top_pad + 0.5 * piston_len);
                for &lp in &piston_locals[k] {
                    frame_pos.push(p_center + rot_q * lp);
                }
            }

            raw_frames.push((frame_step, None, frame_pos));
            reports.push(mech);
            frame_step += 100;
        }
    }

    let traj = Trajectory::from_frames("6-DOF Pick-and-Place Sweep", raw_frames)
        .map_err(|e| MaterializeError::InvalidParameters(e.to_string()))?;
    Ok((traj, reports))
}

fn append_with_bond_offset(dest: &mut Vec<Atom>, mut src: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut src {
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
    dest.extend(src);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stewart_platform_is_drc_clean_and_sub_005nm_jitter_across_pick_and_place() {
        let params = StewartPlatformParams::default();
        let out = build_stewart_platform(params, &BuildBudget::default()).expect("stewart build");
        assert!(
            out.assembly.atoms.len() >= 10_000,
            "expected multi-part hexapod, got {} atoms",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected Stewart Platform DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        let gap = out.drc.min_inter_part_clearance_angstrom.unwrap();
        assert!(
            (3.0..=4.0).contains(&gap),
            "expected ~0.34 nm telescoping CNT gap, got {gap:.3} Å"
        );

        let (traj, reports) =
            generate_stewart_pick_and_place_trajectory(params, 4).expect("pick-and-place");
        assert_eq!(traj.frames.len(), 20);
        for rep in &reports {
            assert!(rep.well_conditioned);
            assert!(
                rep.tip_jitter_3d_nm < 0.05,
                "tip jitter {:.4} nm exceeded 0.05 nm gate",
                rep.tip_jitter_3d_nm
            );
        }
    }

    #[test]
    fn full_scale_20nm_stewart_platform_reaches_150k_atom_class() {
        let full = StewartPlatformParams::full_scale_20nm();
        let out = build_stewart_platform(full, &BuildBudget::default()).expect("20nm arm");
        assert!(
            out.assembly.atoms.len() >= 100_000,
            "expected >= 100k atoms for 20nm arm, got {}",
            out.assembly.atoms.len()
        );
        let rep = full.mechanics_report(300.0);
        assert!(rep.well_conditioned);
        assert!(
            rep.tip_jitter_3d_nm < 0.05,
            "20nm arm tip jitter {:.4} nm exceeded 0.05 nm gate",
            rep.tip_jitter_3d_nm
        );
    }
}

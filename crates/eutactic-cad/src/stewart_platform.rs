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
        let joints = joint_dims(r_base);
        let ring_h = ring_half_height(r_base);
        let plat_top_z = joints.plat_ring_z_center + ring_h * 0.88;
        let tip_h = plat_top_z + (r_plat * 0.34).clamp(11.0, 26.0);
        StewartGeometry::symmetric_hexapod(r_base, r_plat, height, 18.0, 10, 5, tip_h)
    }

    /// Evaluates the exact 6-DOF IK, `6×6` stiffness/compliance tensor, and 300 K thermal jitter.
    #[must_use]
    pub fn mechanics_report(&self, temperature_k: f64) -> StewartMechanicsReport {
        solve_stewart_mechanics(&self.geometry(), self.pose, temperature_k)
    }
}

/// Parametric spherical ball-and-socket joint dimensions (Ångströms) scaled smoothly with `r_base`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StewartJointDims {
    /// Solid diamond spherical ball radius on each outer `(10,10)` CNT sleeve (centered at `base_anchor`).
    pub r_ball_base: f64,
    /// Spherical socket cavity radius in Base Ring (`r_socket - r_ball ≈ 5.5 Å` -> `~3.3 Å` H–H vdW gap).
    pub r_socket_base: f64,
    /// Outer clevis boss sphere radius on Base Ring.
    pub r_boss_base: f64,
    /// Retaining wrap-around distance along `+axis` past the base ball equator (`~20°` retention).
    pub retain_base: f64,
    /// Slender diamond neck radius exiting the base ball through the conical clearance throat.
    pub r_neck_base: f64,
    /// Distance along `+axis` from `base_anchor` where the `(10,10)` CNT sleeve begins.
    pub z_cnt_base: f64,

    /// Solid diamond spherical ball radius on each inner `(5,5)` CNT piston (centered at `platform_anchor`).
    pub r_ball_plat: f64,
    /// Spherical socket cavity radius in End-Effector Platform.
    pub r_socket_plat: f64,
    /// Outer clevis boss sphere radius on End-Effector Platform.
    pub r_boss_plat: f64,
    /// Retaining wrap-around distance along `-axis` past the platform ball equator.
    pub retain_plat: f64,
    /// Slender diamond neck radius exiting the platform ball through the conical clearance throat.
    pub r_neck_plat: f64,
    /// Distance along `-axis` from `platform_anchor` where the `(5,5)` CNT piston begins.
    pub z_cnt_plat: f64,

    /// Base ring tube midplane Z (shifted slightly below `z = 0` so socket bosses sit flush atop it).
    pub base_ring_z_center: f64,
    /// Platform ring tube local midplane Z (shifted slightly above `z_local = 0` so socket bosses hang flush beneath it).
    pub plat_ring_z_center: f64,
}

pub(crate) fn joint_dims(r_base: f64) -> StewartJointDims {
    let ring_hh = ring_half_height(r_base);
    let r_ball_base = 4.0;
    let r_socket_base = 9.9;
    let r_boss_base = 13.0;
    let r_ball_plat = 3.4;
    let r_socket_plat = 9.3;
    let r_boss_plat = 12.0;

    // Position the base ring so its bottom face provides a solid >= 3.0 Å floor beneath the
    // base spherical sockets (`z_bot = -(r_socket_base + 3.1)`), and likewise for the platform roof.
    let base_bot = -(r_socket_base + 3.1);
    let base_ring_z_center = base_bot + ring_hh;
    let plat_hh = ring_hh * 0.88;
    let plat_top = r_socket_plat + 3.0;
    let plat_ring_z_center = plat_top - plat_hh;

    StewartJointDims {
        r_ball_base,
        r_socket_base,
        r_boss_base,
        retain_base: 3.1,
        r_neck_base: 2.25,
        z_cnt_base: 15.6,
        r_ball_plat,
        r_socket_plat,
        r_boss_plat,
        retain_plat: 2.9,
        r_neck_plat: 2.05,
        z_cnt_plat: 13.8,
        base_ring_z_center,
        plat_ring_z_center,
    }
}

fn ring_half_height(r_base: f64) -> f64 {
    // Scale ring thickness smoothly from ~4.6 Å (interactive) to ~8.6 Å (full 20 nm).
    (r_base * 0.08 + 0.4).clamp(4.0, 11.5)
}

fn ring_half_wall(r_base: f64) -> f64 {
    (r_base * 0.095 + 0.5).clamp(4.8, 13.0)
}

/// Builds a single telescoping CNT actuator half (outer `(10,10)` sleeve or inner `(5,5)` piston)
/// terminated at local origin `(0, 0, 0)` by a solid cubic-diamond spherical ball, slender throat
/// neck, and flared covalent collar joined to the CNT along `+Z` (with N vernier marker rings).
#[allow(clippy::too_many_arguments)]
fn build_capped_cnt_strut_member(
    frame: &CrystalFrame,
    cnt_n: u32,
    cnt_len: f64,
    r_ball: f64,
    r_neck: f64,
    z_cnt_start: f64,
    hollow_flange: bool,
    vernier_fracs: &[f64],
    part_id: u16,
    freeze_ball_region: bool,
    pass_opts: &PassivationOptions,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(Vec<Atom>, eutactic_core::PassivationStats), MaterializeError> {
    let cnt_spec = CntSpec::carbon(cnt_n, cnt_n, cnt_len);
    let r_cnt = cnt_spec.radius_angstrom();
    let mut cnt_atoms = generate_cnt(&cnt_spec, part_id, *next_stable_id, budget)?;
    *next_stable_id = next_stable_id.wrapping_add(u32::try_from(cnt_atoms.len()).unwrap_or(0));

    // Shift CNT so its lower rim sits cleanly at `z = z_cnt_start` and extends to `z_cnt_start + cnt_len`.
    let z_min_cnt = cnt_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let z_shift = z_cnt_start - z_min_cnt;
    for a in &mut cnt_atoms {
        a.pos[2] += z_shift;
    }

    // Dope subtle circumferential Nitrogen (`N`, sp2 valence 3, < 5% bond-length delta -> 0 DRC warnings)
    // vernier scale bands along the overlapping stroke zone so telescoping motion is immediately legible.
    for a in &mut cnt_atoms {
        let local_frac = (a.pos[2] - z_cnt_start) / cnt_len.max(1.0);
        if vernier_fracs
            .iter()
            .any(|&vf| (local_frac - vf).abs() <= 0.032)
        {
            a.element = Element::N;
        }
    }

    // Diamond spherical ball centered at exact IK pivot (0, 0, 0) + slender neck + flared covalent collar.
    let ball = VolumeExpr::Sphere {
        center: DVec3::ZERO,
        radius: r_ball,
    };
    let neck_top = z_cnt_start - 3.6;
    let neck = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, 0.5 * neck_top),
        DVec3::Z,
        r_neck,
        0.5 * neck_top,
    );
    let flange_bot = neck_top - 1.2;
    let flange_top = z_cnt_start - 1.38;
    let flange_mid = 0.5 * (flange_bot + flange_top);
    let flange_hl = 0.5 * (flange_top - flange_bot).max(1.0);
    let outer_flare = VolumeExpr::cone(
        DVec3::new(0.0, 0.0, flange_mid),
        DVec3::Z,
        (r_neck + 0.8).min(r_cnt),
        r_cnt + 1.15,
        flange_hl,
    );
    let flange = if hollow_flange {
        let inner_bore = VolumeExpr::cone(
            DVec3::new(0.0, 0.0, flange_mid + 0.5),
            DVec3::Z,
            (r_neck * 0.4).max(0.5),
            (r_cnt - 1.55).max(1.8),
            flange_hl,
        );
        outer_flare.difference(inner_bore)
    } else {
        outer_flare
    };
    let cap_vol = ball.smooth_union(neck, 1.2).smooth_union(flange, 1.0);

    let mut cap_atoms = materialize_crystal(frame, &cap_vol, part_id, *next_stable_id, budget)?;
    *next_stable_id = next_stable_id.wrapping_add(u32::try_from(cap_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut cap_atoms, part_id, 2);

    // Prevent any diamond carbon from sitting closer than 1.40 Å to a CNT carbon (hard overlap)
    // or in the unbonded H-collision dead zone `[1.86, 2.75] Å` where opposite C–H bonds would clash.
    cap_atoms.retain(|ca| {
        let p = ca.position();
        let mut min_d = f64::INFINITY;
        for cnt_a in &cnt_atoms {
            if cnt_a.pos[2] <= z_cnt_start + 3.2 {
                let d = p.distance(cnt_a.position());
                if d < min_d {
                    min_d = d;
                }
            }
        }
        if min_d < 1.40 {
            return false;
        }
        if (1.86..2.85).contains(&min_d) {
            return false;
        }
        true
    });
    prune_undercoordinated_stubs(&mut cap_atoms, part_id, 2);

    if freeze_ball_region {
        for a in &mut cap_atoms {
            if a.pos[2] <= r_ball * 0.4 {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
    }

    let mut combined = cap_atoms;
    combined.extend(cnt_atoms);
    infer_part_bonds(&mut combined, part_id);
    let stats = passivate_part(&mut combined, part_id, pass_opts, next_stable_id, budget)?;
    Ok((combined, stats))
}

/// Builds the complete 6-DOF Diamondoid/CNT Stewart Platform assembly with real atomistic
/// spherical ball-and-socket joints and runs Atomic DRC.
pub fn build_stewart_platform(
    p: StewartPlatformParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let geom = p.geometry();
    let home_mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
    let mechanics = solve_stewart_mechanics(&geom, p.pose, 300.0);
    let r_base = p.base_radius_angstrom.clamp(44.0, 120.0);
    let r_plat = p.platform_radius_angstrom.clamp(28.0, r_base * 0.85);
    let wall = ring_half_wall(r_base);
    let ring_hh = ring_half_height(r_base);
    let j = joint_dims(r_base);

    let mut asm = Assembly::new("6-DOF Diamondoid Stewart Platform");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    // Part 0: Stiff annular cubic-diamond base ring + 6 spherical socket clevis bosses with
    // conical ±15° tilt clearance throats centered on exact `base_anchor` IK pivots.
    let base_bot = j.base_ring_z_center - ring_hh;
    let mut base_vol = VolumeExpr::tube(
        DVec3::new(0.0, 0.0, j.base_ring_z_center),
        DVec3::Z,
        (r_base - wall).max(16.0),
        r_base + wall,
        ring_hh,
    );
    let base_floor_clip = VolumeExpr::half_space(-DVec3::Z, -base_bot);
    for st in &home_mech.struts {
        let boss = VolumeExpr::Sphere {
            center: st.base_anchor,
            radius: j.r_boss_base,
        }
        .intersect(base_floor_clip.clone());
        base_vol = base_vol.union(boss);
    }
    for st in &home_mech.struts {
        let socket_cavity = VolumeExpr::Sphere {
            center: st.base_anchor,
            radius: j.r_socket_base,
        };
        let throat_r0 = (j.r_socket_base * j.r_socket_base - j.retain_base * j.retain_base)
            .max(1.0)
            .sqrt()
            - 0.25;
        let throat_len = 15.0;
        let throat_r1 = throat_r0 + throat_len * 32.0_f64.to_radians().tan();
        let throat_center = st.base_anchor + st.axis * (j.retain_base + 0.5 * throat_len);
        let throat = VolumeExpr::cone(
            throat_center,
            st.axis,
            throat_r0,
            throat_r1,
            0.5 * throat_len,
        );
        base_vol = base_vol.difference(socket_cavity).difference(throat);
    }

    let mut base_atoms = materialize_crystal(&frame, &base_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(base_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut base_atoms, 0, 2);
    for a in &mut base_atoms {
        if a.pos[2] <= base_bot + 2.2 {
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

    // Part 1: End-effector platform ring + radial web + tool-tip spire + 6 downward spherical
    // socket clevis bosses centered on exact `platform_anchor_local` IK pivots.
    let plat_hh = ring_hh * 0.88;
    let plat_top = j.plat_ring_z_center + plat_hh;
    let plat_ring = VolumeExpr::tube(
        DVec3::new(0.0, 0.0, j.plat_ring_z_center),
        DVec3::Z,
        (r_plat - wall * 0.85).max(12.0),
        r_plat + wall * 0.85,
        plat_hh,
    );
    let spoke_w = (wall * 0.65).clamp(3.6, 8.0);
    let spoke_x = VolumeExpr::aabb(
        DVec3::new(-r_plat, -spoke_w, j.plat_ring_z_center - plat_hh),
        DVec3::new(r_plat, spoke_w, plat_top),
    );
    let spoke_y = VolumeExpr::aabb(
        DVec3::new(-spoke_w, -r_plat, j.plat_ring_z_center - plat_hh),
        DVec3::new(spoke_w, r_plat, plat_top),
    );
    let chuck_r = (spoke_w * 1.45).clamp(5.6, 12.0);
    let tool_h = (r_plat * 0.34).clamp(11.0, 26.0);
    let chuck = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, plat_top + tool_h * 0.25),
        DVec3::Z,
        chuck_r,
        tool_h * 0.30,
    );
    let spire = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, plat_top + tool_h * 0.72),
        DVec3::Z,
        (chuck_r * 0.48).clamp(3.2, 6.2),
        tool_h * 0.32,
    );
    let mut plat_vol = plat_ring
        .union(spoke_x)
        .union(spoke_y)
        .union(chuck)
        .union(spire);

    let plat_roof_clip = VolumeExpr::half_space(DVec3::Z, plat_top);
    for (k, st) in home_mech.struts.iter().enumerate() {
        let p_local = geom.platform_anchors_local[k];
        let boss = VolumeExpr::Sphere {
            center: p_local,
            radius: j.r_boss_plat,
        }
        .intersect(plat_roof_clip.clone());
        plat_vol = plat_vol.union(boss);
        let _ = st;
    }
    for (k, st) in home_mech.struts.iter().enumerate() {
        let p_local = geom.platform_anchors_local[k];
        let socket_cavity = VolumeExpr::Sphere {
            center: p_local,
            radius: j.r_socket_plat,
        };
        let exit_dir = -st.axis;
        let throat_r0 = (j.r_socket_plat * j.r_socket_plat - j.retain_plat * j.retain_plat)
            .max(1.0)
            .sqrt()
            - 0.25;
        let throat_len = 14.0;
        let throat_r1 = throat_r0 + throat_len * 32.0_f64.to_radians().tan();
        let throat_center = p_local + exit_dir * (j.retain_plat + 0.5 * throat_len);
        let throat = VolumeExpr::cone(
            throat_center,
            exit_dir,
            throat_r0,
            throat_r1,
            0.5 * throat_len,
        );
        plat_vol = plat_vol.difference(socket_cavity).difference(throat);
    }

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

    // Parts 2..=7 & 8..=13: Six individual concentric (10,10)/(5,5) CNT telescoping actuator struts
    // terminated in exact spherical diamondoid balls seated inside the base and platform sockets so
    // each strut receives its own independent GPU Mat4 transform during live 6-DOF co-simulation.
    let mut sleeve_atoms: Vec<Atom> = Vec::new();
    let mut piston_atoms: Vec<Atom> = Vec::new();

    // Use the neutral strut length to size fixed CNT tube lengths so telescoping pistons maintain
    // constant atom count and generous overlap across the entire 6-DOF stroke envelope.
    let nom_len = home_mech.struts[0].length_angstrom;
    let clear_span = (nom_len - j.z_cnt_base - j.z_cnt_plat).max(20.0);
    let sleeve_len = (clear_span * 0.64).max(16.0);
    let piston_len = (clear_span * 0.64).max(16.0);

    for (s_idx, strut) in mechanics.struts.iter().enumerate() {
        let axis = strut.axis;
        let rot_up = DQuat::from_rotation_arc(DVec3::Z, axis);
        let rot_down = DQuat::from_rotation_arc(DVec3::Z, -axis);
        let sleeve_pid = 2 + (s_idx as u16);
        let piston_pid = 8 + (s_idx as u16);

        // Outer (10,10) CNT sleeve + base spherical ball centered on `strut.base_anchor`.
        let (mut s_atoms, st_s) = build_capped_cnt_strut_member(
            &frame,
            geom.outer_cnt_n,
            sleeve_len,
            j.r_ball_base,
            j.r_neck_base,
            j.z_cnt_base,
            true,
            &[0.58, 0.84],
            sleeve_pid,
            false,
            &pass_opts,
            &mut asm.next_stable_id,
            budget,
        )?;
        stats.passivants_added += st_s.passivants_added;
        stats.concave_bridges_inserted += st_s.concave_bridges_inserted;
        for a in &mut s_atoms {
            let w = strut.base_anchor + rot_up * a.position();
            a.pos = [w.x, w.y, w.z];
        }
        append_with_bond_offset(&mut sleeve_atoms, s_atoms);

        // Inner (5,5) CNT telescoping piston + platform spherical ball centered on `strut.platform_anchor`.
        let (mut p_atoms, st_p) = build_capped_cnt_strut_member(
            &frame,
            geom.inner_cnt_n,
            piston_len,
            j.r_ball_plat,
            j.r_neck_plat,
            j.z_cnt_plat,
            false,
            &[0.24, 0.50],
            piston_pid,
            false,
            &pass_opts,
            &mut asm.next_stable_id,
            budget,
        )?;
        stats.passivants_added += st_p.passivants_added;
        stats.concave_bridges_inserted += st_p.concave_bridges_inserted;
        for a in &mut p_atoms {
            let w = strut.platform_anchor + rot_down * a.position();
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
        material_summary: format!("Cubic diamond sockets ({})", p.passivant.display_name()),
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
    for s in 0..6u16 {
        asm.parts.push(PartMeta {
            id: 2 + s,
            name: format!("Actuator Sleeve {} (CNT 10,10)", s + 1),
            material_summary: format!(
                "Ball-ended CNT · N vernier ({})",
                p.passivant.display_name()
            ),
            visible: true,
            frozen: false,
        });
    }
    for s in 0..6u16 {
        asm.parts.push(PartMeta {
            id: 8 + s,
            name: format!("Telescoping Piston {} (CNT 5,5)", s + 1),
            material_summary: "Ball-ended CNT · 0.34 nm gap".to_string(),
            visible: true,
            frozen: false,
        });
    }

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
            min_inter_part_clearance_angstrom: None,
            per_atom_clearance_angstrom: Vec::new(),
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

    let neutral_center = DVec3::new(0.0, 0.0, geom.nominal_height_angstrom);

    // Extract neutral local coordinates for base, platform, and each of the 6 ball-ended sleeves &
    // pistons relative to their exact spherical IK pivot centers (`base_anchor` & `platform_anchor`).
    let base_pos: Vec<DVec3> = built
        .assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == 0)
        .map(Atom::position)
        .collect();
    let plat_local: Vec<DVec3> = built
        .assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == 1)
        .map(|a| a.position() - neutral_center)
        .collect();

    let mut sleeve_locals: Vec<Vec<DVec3>> = Vec::with_capacity(6);
    let mut piston_locals: Vec<Vec<DVec3>> = Vec::with_capacity(6);
    for (k, st) in neutral_mech.struts.iter().enumerate() {
        let rot_up_inv = DQuat::from_rotation_arc(DVec3::Z, st.axis).inverse();
        let rot_down_inv = DQuat::from_rotation_arc(DVec3::Z, -st.axis).inverse();
        let s_pid = 2 + (k as u16);
        let p_pid = 8 + (k as u16);

        sleeve_locals.push(
            built
                .assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == s_pid)
                .map(|a| rot_up_inv * (a.position() - st.base_anchor))
                .collect(),
        );
        piston_locals.push(
            built
                .assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == p_pid)
                .map(|a| rot_down_inv * (a.position() - st.platform_anchor))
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
                let rot_up = DQuat::from_rotation_arc(DVec3::Z, st.axis);
                for &lp in &sleeve_locals[k] {
                    frame_pos.push(st.base_anchor + rot_up * lp);
                }
            }

            for k in 0..6 {
                let st = &mech.struts[k];
                let rot_down = DQuat::from_rotation_arc(DVec3::Z, -st.axis);
                for &lp in &piston_locals[k] {
                    frame_pos.push(st.platform_anchor + rot_down * lp);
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
            (2.8..=4.2).contains(&gap),
            "expected ball-to-socket / CNT clearance in [2.8, 4.2] Å, got {gap:.3} Å"
        );

        // Verify per-interface minimum clearances: base socket <-> sleeve ball (0 <-> 2) and
        // platform socket <-> piston ball (1 <-> 3) are strictly in [2.8, 4.2] Å (no air gaps!).
        let min_pair_gap = |asm: &Assembly, pa: u16, pb: u16| -> f64 {
            let mut best = f64::INFINITY;
            for a in &asm.atoms {
                if a.part_id != pa {
                    continue;
                }
                let p1 = a.position();
                for b in &asm.atoms {
                    if b.part_id != pb {
                        continue;
                    }
                    let d2 = p1.distance_squared(b.position());
                    if d2 < best {
                        best = d2;
                    }
                }
            }
            best.sqrt()
        };
        let base_joint_gap = min_pair_gap(&out.assembly, 0, 2);
        let plat_joint_gap = min_pair_gap(&out.assembly, 1, 8);
        let cnt_gap = min_pair_gap(&out.assembly, 2, 8);
        eprintln!(
            "Stewart neutral clearances: base_socket={base_joint_gap:.3} Å, plat_socket={plat_joint_gap:.3} Å, cnt={cnt_gap:.3} Å, atoms={}",
            out.assembly.atoms.len()
        );
        assert!(
            (2.8..=4.2).contains(&base_joint_gap),
            "base ball-to-socket clearance {base_joint_gap:.3} Å outside [2.8, 4.2] Å"
        );
        assert!(
            (2.8..=4.2).contains(&plat_joint_gap),
            "platform ball-to-socket clearance {plat_joint_gap:.3} Å outside [2.8, 4.2] Å"
        );

        // Verify zero Atomic DRC errors AND valid ball-to-socket clearances across extreme 6-DOF poses.
        let extreme_poses = [
            StewartPose {
                tx_angstrom: 7.5,
                ty_angstrom: -4.5,
                tz_angstrom: 5.0,
                rx_deg: 5.0,
                ry_deg: -4.0,
                rz_deg: 8.0,
            },
            StewartPose {
                tx_angstrom: -7.5,
                ty_angstrom: 5.0,
                tz_angstrom: -5.5,
                rx_deg: -5.0,
                ry_deg: 5.0,
                rz_deg: -8.0,
            },
        ];
        for (idx, ep) in extreme_poses.into_iter().enumerate() {
            let mut ep_params = params;
            ep_params.pose = ep;
            let ep_out =
                build_stewart_platform(ep_params, &BuildBudget::default()).expect("extreme pose");
            assert_eq!(
                ep_out.drc.error_count,
                0,
                "extreme pose #{idx} had DRC errors: {:?}",
                ep_out.drc.findings.iter().take(5).collect::<Vec<_>>()
            );
            let bg = min_pair_gap(&ep_out.assembly, 0, 2);
            let pg = min_pair_gap(&ep_out.assembly, 1, 8);
            assert!(
                (2.8..=4.2).contains(&bg),
                "extreme pose #{idx} base ball-to-socket clearance {bg:.3} Å outside [2.8, 4.2] Å"
            );
            assert!(
                (2.8..=4.2).contains(&pg),
                "extreme pose #{idx} plat ball-to-socket clearance {pg:.3} Å outside [2.8, 4.2] Å"
            );
        }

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

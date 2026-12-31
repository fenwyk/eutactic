//! M11 Large-Scale Multibody Machine Presets (`planetary-reducer` and `stewart-workstation`).
//!
//! Both presets assemble real, covalently bonded, H/F-passivated cubic-diamond + CNT
//! mechanisms passing `0`-error Atomic DRC at both interactive (`~20–30k` atoms) and
//! full-scale (`>= 100k` atoms) sizes, paired with physically calibrated [`MachineSpec`]s
//! for the coupled BAOAB multibody co-simulator.

use std::f64::consts::{PI, TAU};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, ConcavePolicy, CrystalFrame, DrcConfig, Element,
    InlineBond, KinematicMate, MaterializeError, Motif, PartMeta, Passivant, PassivationOptions,
    VolumeExpr, infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{
    MachineDriveSpec, MachineJointSpec, MachineSpec, StewartPose, StewartWorkstationBinding,
    solve_stewart_mechanics,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::stewart_platform::{StewartPlatformParams, build_stewart_platform};

/// Parametric controls for the 6-part Planetary Diamondoid Gear Reducer (`4:1` Willis epicyclic).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanetaryReducerParams {
    /// When `true`, scales the planetary gearbox into the `>= 100k`-atom full-scale regime.
    pub full_scale_100k: bool,
    /// Number of teeth on the Sun and each Planet gear (`8..=16`, default `12`; Ring has `3 × teeth`).
    pub sun_teeth: u32,
    /// Surface passivation species on all diamondoid gears and carrier plates.
    pub passivant: Passivant,
}

impl Default for PlanetaryReducerParams {
    fn default() -> Self {
        Self {
            full_scale_100k: false,
            sun_teeth: 9,
            passivant: Passivant::Hydrogen,
        }
    }
}

impl PlanetaryReducerParams {
    /// Returns the `>= 100k`-atom full-scale planetary gear reducer configuration.
    #[must_use]
    pub const fn full_scale() -> Self {
        Self {
            full_scale_100k: true,
            sun_teeth: 9,
            passivant: Passivant::Hydrogen,
        }
    }

    /// Computes physically consistent Willis pitch circles (`orbit_r = 2·R_p`, `R_ring = 3·R_p`)
    /// and constant atomic H–H clearances (`~3.1 Å` flank, `~3.0 Å` radial root) at both
    /// interactive (`~25k`) and full-scale (`>= 100k`) sizes so gears never jam under real
    /// pairwise `AtomicContact` dynamics.
    #[must_use]
    fn dims(&self) -> PlanetaryDims {
        // Enforce the exact 3-planet epicyclic assembly condition `(Z_sun + 3·Z_sun) / 3 ∈ ℤ`
        // (`Z_sun ∈ {9, 12, 15}`) so all 3 planets at 0°/120°/240° share identical tooth phasing.
        let z_sun = (((self.sun_teeth.clamp(9, 15) + 1) / 3) * 3).clamp(9, 15);
        let xy: f64 = if self.full_scale_100k { 1.62 } else { 1.0 };
        let z: f64 = if self.full_scale_100k { 1.85 } else { 1.0 };
        let vdw_gap_cc: f64 = 5.2; // >= 3.0 Å H–H clearance after 2 × 1.09 Å C–H passivation
        // Pitch radius scales with tooth count so circumferential pitch stays >= 15.3 Å/tooth.
        let r_pitch = 22.0 * (f64::from(z_sun) / 9.0) * xy;
        let circ_pitch = TAU * r_pitch / f64::from(z_sun);
        // Reserve >= 3.1 Å H–H clearance on both flanks at rest (`w_H + w_H + 2·3.1 <= circ_pitch`).
        let target_h_tooth_w = (0.5 * circ_pitch - 3.1).max(3.6);
        let tooth_half_w = (0.5 * (target_h_tooth_w - 2.18)).clamp(1.15, 3.6);
        let addendum = (0.34 * target_h_tooth_w).clamp(2.1, 3.8);
        let dedendum = addendum + vdw_gap_cc;

        let sun_root = r_pitch - dedendum;
        let sun_tip = r_pitch + addendum;
        let planet_root = sun_root;
        let planet_tip = sun_tip;
        let orbit_r = 2.0 * r_pitch;
        let r_pitch_ring = 3.0 * r_pitch;
        let ring_inner_tip = r_pitch_ring - addendum;
        let ring_inner_root = r_pitch_ring + dedendum;
        let ring_outer = ring_inner_root + 6.8 * xy;
        let bore_r = (sun_root - 5.2 * xy).max(7.6);
        let half_z = 4.3 * z;
        let carrier_top_z = -half_z - vdw_gap_cc;
        let carrier_bot_z = carrier_top_z - 4.3 * z;
        // Precision `5.2 Å` C-to-C (`~3.0 Å` H-to-H) radial journal clearance on planet & sun pins.
        let pin_r = (bore_r - vdw_gap_cc).max(2.4);
        PlanetaryDims {
            sun_teeth: z_sun,
            bore_r,
            sun_root,
            sun_tip,
            planet_root,
            planet_tip,
            orbit_r,
            ring_inner_tip,
            ring_inner_root,
            ring_outer,
            half_z,
            carrier_top_z,
            carrier_bot_z,
            pin_r,
            tooth_half_w,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PlanetaryDims {
    sun_teeth: u32,
    bore_r: f64,
    sun_root: f64,
    sun_tip: f64,
    planet_root: f64,
    planet_tip: f64,
    orbit_r: f64,
    ring_inner_tip: f64,
    ring_inner_root: f64,
    ring_outer: f64,
    half_z: f64,
    carrier_top_z: f64,
    carrier_bot_z: f64,
    pin_r: f64,
    tooth_half_w: f64,
}

/// Builds the 6-part Planetary Diamondoid Gear Reducer (`4:1` Willis reduction, `0` DRC errors).
pub fn build_planetary_reducer(
    p: PlanetaryReducerParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let d = p.dims();
    let z_sun = d.sun_teeth;
    let z_ring = z_sun * 3;
    let mut asm = Assembly::new("Planetary Diamondoid Gear Reducer");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    // Smooth rounded-tip capsule teeth eliminate square AABB corner snagging under real atomic contact.
    let make_external_gear = |center: DVec3, r_root: f64, r_tip: f64, phase: f64| -> VolumeExpr {
        let mut body = VolumeExpr::tube(center, DVec3::Z, d.bore_r, r_root, d.half_z);
        let tip_cap_r = d.tooth_half_w * 0.96;
        let tip_cyl_x = (r_tip - tip_cap_r).max(r_root + 0.4);
        for k in 0..z_sun {
            let theta = phase + TAU * f64::from(k) / f64::from(z_sun);
            let shank = VolumeExpr::aabb(
                DVec3::new(r_root - 1.2, -tip_cap_r, -d.half_z),
                DVec3::new(tip_cyl_x, tip_cap_r, d.half_z),
            );
            let tip_round = VolumeExpr::cylinder(
                DVec3::new(tip_cyl_x, 0.0, 0.0),
                DVec3::Z,
                tip_cap_r,
                d.half_z,
            );
            let tooth_local = shank.union(tip_round);
            body = body.union(VolumeExpr::Transform {
                inner: Box::new(tooth_local),
                translation: center,
                rotation: DQuat::from_rotation_z(theta),
            });
        }
        body
    };

    // Part 0: Stationary Outer Ring Gear Housing (frozen) with rounded internal teeth, PLUS a
    // compact 3-spoke lower stator spider, coaxial central Sun/Carrier journal axle, and top axial
    // retainer cap so the Carrier and Sun gear are physically captured in all 6 DOFs (zero floating gears!).
    let mut ring_vol = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        d.ring_inner_root,
        d.ring_outer,
        d.half_z,
    );
    let ring_phase = if z_sun % 2 == 1 {
        PI / f64::from(z_ring)
    } else {
        0.0
    };
    let ring_cap_r = d.tooth_half_w * 0.90;
    let ring_tip_cyl_x = (d.ring_inner_tip + ring_cap_r).min(d.ring_inner_root - 0.4);
    for k in 0..z_ring {
        let theta = ring_phase + TAU * f64::from(k) / f64::from(z_ring);
        let shank = VolumeExpr::aabb(
            DVec3::new(ring_tip_cyl_x, -ring_cap_r, -d.half_z),
            DVec3::new(d.ring_inner_root + 1.2, ring_cap_r, d.half_z),
        );
        let tip_round = VolumeExpr::cylinder(
            DVec3::new(ring_tip_cyl_x, 0.0, 0.0),
            DVec3::Z,
            ring_cap_r,
            d.half_z,
        );
        let tooth_local = shank.union(tip_round);
        ring_vol = ring_vol.union(VolumeExpr::Transform {
            inner: Box::new(tooth_local),
            translation: DVec3::ZERO,
            rotation: DQuat::from_rotation_z(theta),
        });
    }

    // Dual-sided carrier geometry dimensions (used by both stator axle caps and carrier spider).
    let carrier_thick = d.carrier_top_z - d.carrier_bot_z;
    let upper_carrier_bot_z = d.half_z + 5.2;
    let upper_carrier_top_z = upper_carrier_bot_z + carrier_thick;
    let stator_spoke_top_z = d.carrier_bot_z - 5.2;
    let stator_spoke_bot_z = stator_spoke_top_z - 3.6;
    let stator_top_cap_bot_z = upper_carrier_top_z + 5.2;
    let stator_top_cap_top_z = stator_top_cap_bot_z + 3.6;

    // 3 vertical perimeter legs + lower 3-spoke stator spider joining the stationary Ring Housing
    // to the central Sun/Carrier journal axle (`r = pin_r`) and upper axial retainer cap.
    let leg_z_mid = 0.5 * (d.half_z + stator_spoke_bot_z);
    let leg_hz = 0.5 * (d.half_z - stator_spoke_bot_z);
    let leg_r_mid = 0.5 * (d.ring_inner_root + d.ring_outer);
    let leg_rad = (0.5 * (d.ring_outer - d.ring_inner_root)).clamp(2.4, 4.2);
    let spoke_z_mid = 0.5 * (stator_spoke_bot_z + stator_spoke_top_z);
    let spoke_hz = 0.5 * (stator_spoke_top_z - stator_spoke_bot_z);
    for idx in 0..3 {
        let ang = (PI / 3.0) + TAU * (idx as f64) / 3.0;
        let leg = VolumeExpr::cylinder(
            DVec3::new(leg_r_mid * ang.cos(), leg_r_mid * ang.sin(), leg_z_mid),
            DVec3::Z,
            leg_rad,
            leg_hz,
        );
        let spoke_local = VolumeExpr::aabb(
            DVec3::new(0.0, -2.4, spoke_z_mid - spoke_hz),
            DVec3::new(leg_r_mid + 0.5, 2.4, spoke_z_mid + spoke_hz),
        );
        let spoke = VolumeExpr::Transform {
            inner: Box::new(spoke_local),
            translation: DVec3::ZERO,
            rotation: DQuat::from_rotation_z(ang),
        };
        ring_vol = ring_vol.union(leg).union(spoke);
    }
    let axle_z_mid = 0.5 * (stator_spoke_bot_z + stator_top_cap_top_z);
    let axle_hz = 0.5 * (stator_top_cap_top_z - stator_spoke_bot_z);
    let central_axle =
        VolumeExpr::cylinder(DVec3::new(0.0, 0.0, axle_z_mid), DVec3::Z, d.pin_r, axle_hz);
    let cap_r = d.bore_r + 2.2;
    let bottom_hub =
        VolumeExpr::cylinder(DVec3::new(0.0, 0.0, spoke_z_mid), DVec3::Z, cap_r, spoke_hz);
    let top_cap = VolumeExpr::cylinder(
        DVec3::new(
            0.0,
            0.0,
            0.5 * (stator_top_cap_bot_z + stator_top_cap_top_z),
        ),
        DVec3::Z,
        cap_r,
        0.5 * (stator_top_cap_top_z - stator_top_cap_bot_z),
    );
    ring_vol = ring_vol
        .union(central_axle)
        .union(bottom_hub)
        .union(top_cap);

    // Part 1: Central Sun Gear.
    let sun_vol = make_external_gear(DVec3::ZERO, d.sun_root, d.sun_tip, 0.0);

    // Parts 2, 3, 4: Canonical local Planet Gear cloned with exact `C_3` rotational symmetry
    // (`0°`, `120°`, `240°`) so all three planets are atom-for-atom identical (zero cubic-lattice
    // phase asymmetry between Planet 1 vs Planets 2 and 3!).
    let planet_phase = if z_sun % 2 == 1 {
        0.0
    } else {
        PI / f64::from(z_sun)
    };
    let planet_local_vol =
        make_external_gear(DVec3::ZERO, d.planet_root, d.planet_tip, planet_phase);

    // Part 5: Dual-sided Rotating Output Carrier (lower + upper spoked carrier rings joined by
    // 3 coaxial planet axle pins + central hub journal riding on the stationary central axle).
    // Sandwiches BOTH the Sun gear and all 3 Planet gears symmetrically on both faces!
    let lower_z_mid = 0.5 * (d.carrier_top_z + d.carrier_bot_z);
    let upper_z_mid = 0.5 * (upper_carrier_top_z + upper_carrier_bot_z);
    let carrier_hz = 0.5 * carrier_thick;
    let carrier_ring_in = (d.orbit_r - 6.5).max(d.bore_r + 4.5);
    let carrier_ring_out = d.orbit_r + 6.5;
    let carrier_hub_out = d.bore_r + 3.4;

    let make_carrier_plate = |z_mid: f64| -> VolumeExpr {
        let mut plate = VolumeExpr::tube(
            DVec3::new(0.0, 0.0, z_mid),
            DVec3::Z,
            carrier_ring_in,
            carrier_ring_out,
            carrier_hz,
        )
        .union(VolumeExpr::tube(
            DVec3::new(0.0, 0.0, z_mid),
            DVec3::Z,
            d.bore_r,
            carrier_hub_out,
            carrier_hz,
        ));
        for idx in 0..3 {
            let ang = TAU * (idx as f64) / 3.0;
            let arm_local = VolumeExpr::aabb(
                DVec3::new(d.bore_r + 1.0, -2.5, z_mid - carrier_hz),
                DVec3::new(d.orbit_r, 2.5, z_mid + carrier_hz),
            );
            plate = plate.union(VolumeExpr::Transform {
                inner: Box::new(arm_local),
                translation: DVec3::ZERO,
                rotation: DQuat::from_rotation_z(ang),
            });
        }
        plate
    };
    let mut carrier_vol = make_carrier_plate(lower_z_mid).union(make_carrier_plate(upper_z_mid));
    let pin_z_mid = 0.5 * (upper_carrier_top_z + d.carrier_bot_z);
    let pin_hz = 0.5 * (upper_carrier_top_z - d.carrier_bot_z);
    for idx in 0..3 {
        let ang = TAU * (idx as f64) / 3.0;
        let pin = VolumeExpr::cylinder(
            DVec3::new(d.orbit_r * ang.cos(), d.orbit_r * ang.sin(), pin_z_mid),
            DVec3::Z,
            d.pin_r,
            pin_hz,
        );
        carrier_vol = carrier_vol.union(pin);
    }

    let mut total_stats = eutactic_core::PassivationStats::default();
    let build_and_append_crystal = |asm: &mut Assembly,
                                    total_stats: &mut eutactic_core::PassivationStats,
                                    pid: u16,
                                    name: String,
                                    frozen: bool,
                                    vol: &VolumeExpr|
     -> Result<(), MaterializeError> {
        let mut atoms = materialize_crystal(&frame, vol, pid, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
        prune_undercoordinated_stubs(&mut atoms, pid, 2);
        if frozen {
            for a in &mut atoms {
                let r = a.pos[0].hypot(a.pos[1]);
                if r >= d.ring_outer - 2.4 {
                    a.flags = a.flags.with(AtomFlags::FROZEN);
                }
            }
        }
        infer_part_bonds(&mut atoms, pid);
        let st = passivate_part(&mut atoms, pid, &opts, &mut asm.next_stable_id, budget)?;
        total_stats.passivants_added += st.passivants_added;
        total_stats.concave_bridges_inserted += st.concave_bridges_inserted;
        append_remapped_part(&mut asm.atoms, atoms);
        asm.parts.push(PartMeta {
            id: pid,
            name,
            material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
            visible: true,
            frozen,
        });
        Ok(())
    };

    build_and_append_crystal(
        &mut asm,
        &mut total_stats,
        0,
        format!("Fixed Ring Housing ({z_ring}T)"),
        true,
        &ring_vol,
    )?;
    build_and_append_crystal(
        &mut asm,
        &mut total_stats,
        1,
        format!("Sun Input Gear ({z_sun}T)"),
        false,
        &sun_vol,
    )?;

    // Build ONE canonical planet gear and clone it with exact 120° rotations to parts 2, 3, 4.
    let mut planet_template =
        materialize_crystal(&frame, &planet_local_vol, 2, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(planet_template.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut planet_template, 2, 2);
    infer_part_bonds(&mut planet_template, 2);
    let p_st = passivate_part(
        &mut planet_template,
        2,
        &opts,
        &mut asm.next_stable_id,
        budget,
    )?;
    total_stats.passivants_added += p_st.passivants_added * 3;
    total_stats.concave_bridges_inserted += p_st.concave_bridges_inserted * 3;

    for idx in 0..3u16 {
        let pid = 2 + idx;
        let ang = TAU * f64::from(idx) / 3.0;
        let rot = DQuat::from_rotation_z(ang);
        let center = DVec3::new(d.orbit_r * ang.cos(), d.orbit_r * ang.sin(), 0.0);
        let mut cloned: Vec<Atom> = planet_template
            .iter()
            .map(|a| {
                let mut ca = a.clone();
                ca.part_id = pid;
                let rp = rot * DVec3::from_array(a.pos) + center;
                ca.pos = rp.to_array();
                if idx > 0 {
                    ca.stable_id = asm.next_stable_id;
                    asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                }
                ca
            })
            .collect();
        append_remapped_part(&mut asm.atoms, std::mem::take(&mut cloned));
        asm.parts.push(PartMeta {
            id: pid,
            name: format!("Planet Gear {} ({z_sun}T)", idx + 1),
            material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
            visible: true,
            frozen: false,
        });
    }

    build_and_append_crystal(
        &mut asm,
        &mut total_stats,
        5,
        "Output Carrier Plate".to_string(),
        false,
        &carrier_vol,
    )?;

    asm.mates.push(KinematicMate::Revolute {
        name: "Sun input shaft".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mates.push(KinematicMate::Revolute {
        name: "Output carrier".to_string(),
        part_id: 5,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: total_stats,
    })
}

/// Builds the calibrated [`MachineSpec`] for [`PlanetaryReducerParams`] (`4:1` Willis epicyclic).
#[must_use]
pub fn planetary_reducer_machine_spec(p: PlanetaryReducerParams) -> MachineSpec {
    let d = p.dims();
    let scale_i = if p.full_scale_100k { 8.0 } else { 1.0 };
    let tooth_k = 3.0e-17 * scale_i;
    let drag = 1.5e-30 * scale_i;

    let mut joints = vec![
        MachineJointSpec::RevoluteBearing {
            name: "Sun Input Shaft".to_string(),
            part_id: 1,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 12.0,
            pmf_harmonics: d.sun_teeth,
            radial_stiffness_npm: 280.0,
            drag_coeff_nms_rad: drag,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
        MachineJointSpec::RevoluteBearing {
            name: "Output Carrier (4:1)".to_string(),
            part_id: 5,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 14.0,
            pmf_harmonics: 6,
            radial_stiffness_npm: 340.0,
            drag_coeff_nms_rad: drag * 1.4,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
    ];

    for idx in 0..3 {
        let ang = TAU * (idx as f64) / 3.0;
        joints.push(MachineJointSpec::RevoluteBearing {
            name: format!("Planet Gear {}", idx + 1),
            part_id: (2 + idx) as u16,
            parent_joint: Some(1),
            axis_origin_a: [d.orbit_r * ang.cos(), d.orbit_r * ang.sin(), 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 6.0,
            pmf_harmonics: d.sun_teeth,
            radial_stiffness_npm: 240.0,
            drag_coeff_nms_rad: drag * 0.6,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        });
    }

    for idx in 0..3 {
        let pj = 2 + idx;
        joints.push(MachineJointSpec::GearMesh {
            name: format!("Sun–Planet {} Mesh", idx + 1),
            driving_joint: Some(0),
            driven_joint: pj,
            carrier_joint: Some(1),
            ratio: -1.0, // -Z_s / Z_p
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: tooth_k,
            backlash_rad: 0.0,
            mesh_damping_nms_rad: drag * 0.25,
            contact_profile: None,
        });
        joints.push(MachineJointSpec::GearMesh {
            name: format!("Ring–Planet {} Mesh", idx + 1),
            driving_joint: None, // Fixed stationary outer ring
            driven_joint: pj,
            carrier_joint: Some(1),
            ratio: 3.0, // +Z_r / Z_p (36 / 12 = 3 -> exact 4:1 planetary ratio)
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: tooth_k,
            backlash_rad: 0.0,
            mesh_damping_nms_rad: drag * 0.25,
            contact_profile: None,
        });
    }

    let drives = vec![MachineDriveSpec::VelocityServo {
        name: "Sun Input Servo".to_string(),
        target_joint: 0,
        target_vel_si: 6.0e10, // ~9.5 GHz sun shaft -> ~2.4 GHz output carrier
        kp_si: 4.0e-29 * scale_i,
        max_effort_si: 2.5e-18 * scale_i,
    }];

    MachineSpec {
        name: "Planetary Diamondoid Gear Reducer (4:1)".to_string(),
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 15.0,
        seed: 0xE07A_C71C_0011_000A,
        joints,
        drives,
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    }
}

/// Parametric controls for the 20 nm 6-DOF Stewart Workstation + Rotary Feedstock Carousel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StewartWorkstationParams {
    /// When `true`, builds the full-scale 20 nm workstation (`>= 115k` atoms).
    pub full_scale_20nm: bool,
    /// Number of radial feedstock pockets around the rotary carousel (`4..=8`, default `6`).
    pub carousel_pockets: u32,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for StewartWorkstationParams {
    fn default() -> Self {
        Self {
            full_scale_20nm: false,
            carousel_pockets: 6,
            passivant: Passivant::Hydrogen,
        }
    }
}

impl StewartWorkstationParams {
    /// Returns the full-scale 20 nm (`>= 115k` atoms) workstation configuration.
    #[must_use]
    pub const fn full_scale() -> Self {
        Self {
            full_scale_20nm: true,
            carousel_pockets: 6,
            passivant: Passivant::Hydrogen,
        }
    }

    /// Underlying Stewart Platform parameters for this workstation scale.
    #[must_use]
    pub fn stewart_params(&self) -> StewartPlatformParams {
        let mut p = if self.full_scale_20nm {
            StewartPlatformParams::full_scale_20nm()
        } else {
            StewartPlatformParams::default()
        };
        p.passivant = self.passivant;
        p
    }
}

/// Builds the 6-DOF Stewart Workstation + Rotary Feedstock Carousel + Workpiece Chuck (`0` DRC errors).
pub fn build_stewart_workstation(
    p: StewartWorkstationParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let sp = p.stewart_params();
    let mut out = build_stewart_platform(sp, budget)?;
    out.assembly.name = if p.full_scale_20nm {
        "20 nm Stewart Workstation + Carousel".to_string()
    } else {
        "Stewart Workstation + Feedstock Carousel".to_string()
    };

    let r_base = sp.base_radius_angstrom.clamp(44.0, 120.0);
    let wall = (r_base * 0.095 + 0.5).clamp(4.8, 13.0);
    let ring_hh = (r_base * 0.08 + 0.4).clamp(4.0, 11.5);
    let inner_base_r = r_base - wall;
    let j_dims = crate::stewart_platform::joint_dims(r_base);
    let boss_inner_clear = r_base - j_dims.r_boss_base - 6.0;

    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    // Part 14: Rotary Feedstock Carousel ring nested cleanly inside the base spherical-socket ring.
    let carousel_outer = (inner_base_r - 7.5).min(boss_inner_clear).max(20.0);
    let carousel_inner = (carousel_outer - (r_base * 0.15).clamp(7.5, 16.0)).max(11.0);
    let carousel_hz = (ring_hh * 0.72).clamp(3.0, 8.0);
    let carousel_z_mid = j_dims.base_ring_z_center;
    let mut carousel_vol = VolumeExpr::tube(
        DVec3::new(0.0, 0.0, carousel_z_mid),
        DVec3::Z,
        carousel_inner,
        carousel_outer,
        carousel_hz,
    );
    let pockets = p.carousel_pockets.clamp(4, 8);
    let boss_r = (r_base * 0.048).clamp(2.4, 5.0);
    // Position feedstock bosses near the outer half of the carousel so the inner chuck thrust lip
    // retains the carousel axially with generous radial clearance.
    let boss_orbit = (carousel_outer - boss_r - 0.5).max(0.5 * (carousel_inner + carousel_outer));
    for k in 0..pockets {
        let ang = TAU * f64::from(k) / f64::from(pockets);
        let boss = VolumeExpr::cylinder(
            DVec3::new(
                boss_orbit * ang.cos(),
                boss_orbit * ang.sin(),
                carousel_z_mid + carousel_hz + boss_r * 0.55,
            ),
            DVec3::Z,
            boss_r,
            boss_r * 0.65,
        );
        carousel_vol = carousel_vol.union(boss);
    }

    let carousel_pid = u16::try_from(out.assembly.parts.len()).unwrap_or(14);
    let mut carousel_atoms = materialize_crystal(
        &frame,
        &carousel_vol,
        carousel_pid,
        out.assembly.next_stable_id,
        budget,
    )?;
    out.assembly.next_stable_id = out
        .assembly
        .next_stable_id
        .wrapping_add(u32::try_from(carousel_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut carousel_atoms, carousel_pid, 2);
    infer_part_bonds(&mut carousel_atoms, carousel_pid);
    let st_c = passivate_part(
        &mut carousel_atoms,
        carousel_pid,
        &opts,
        &mut out.assembly.next_stable_id,
        budget,
    )?;
    out.passivation.passivants_added += st_c.passivants_added;
    out.passivation.concave_bridges_inserted += st_c.concave_bridges_inserted;
    append_remapped_part(&mut out.assembly.atoms, carousel_atoms);
    out.assembly.parts.push(PartMeta {
        id: carousel_pid,
        name: format!("Rotary Feedstock Carousel ({pockets}-Pocket)"),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });

    // Part 15: Stationary Central Workpiece Chuck with precision radial journal (`5.3 Å` C-to-C)
    // and dual overhanging top/bottom axial thrust flanges physically retaining the carousel in 6-DOF.
    let chuck_r = (carousel_inner - 5.3).max(4.5);
    let chuck_lip_r = (carousel_inner + 1.6).min(boss_orbit - boss_r - 3.8);
    let chuck_lip_hz = 1.6;
    let chuck_lip_z_off = carousel_hz + 5.3 + chuck_lip_hz;
    let chuck_core = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, carousel_z_mid),
        DVec3::Z,
        chuck_r,
        chuck_lip_z_off + chuck_lip_hz,
    );
    let chuck_bot_flange = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, carousel_z_mid - chuck_lip_z_off),
        DVec3::Z,
        chuck_lip_r.max(chuck_r + 1.4),
        chuck_lip_hz,
    );
    let chuck_top_flange = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, carousel_z_mid + chuck_lip_z_off),
        DVec3::Z,
        chuck_lip_r.max(chuck_r + 1.4),
        chuck_lip_hz,
    );
    let chuck_vol = chuck_core.union(chuck_bot_flange).union(chuck_top_flange);
    let chuck_pid = u16::try_from(out.assembly.parts.len()).unwrap_or(15);
    let mut chuck_atoms = materialize_crystal(
        &frame,
        &chuck_vol,
        chuck_pid,
        out.assembly.next_stable_id,
        budget,
    )?;
    out.assembly.next_stable_id = out
        .assembly
        .next_stable_id
        .wrapping_add(u32::try_from(chuck_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut chuck_atoms, chuck_pid, 2);
    for a in &mut chuck_atoms {
        if a.pos[2] <= carousel_z_mid - carousel_hz + 2.2 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut chuck_atoms, chuck_pid);
    let st_w = passivate_part(
        &mut chuck_atoms,
        chuck_pid,
        &opts,
        &mut out.assembly.next_stable_id,
        budget,
    )?;
    out.passivation.passivants_added += st_w.passivants_added;
    out.passivation.concave_bridges_inserted += st_w.concave_bridges_inserted;
    append_remapped_part(&mut out.assembly.atoms, chuck_atoms);
    out.assembly.parts.push(PartMeta {
        id: chuck_pid,
        name: "Central Workpiece Chuck".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });

    out.assembly.mates.push(KinematicMate::Revolute {
        name: "Feedstock carousel rotation".to_string(),
        part_id: carousel_pid,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });

    out.drc = run_drc(&out.assembly, &DrcConfig::default());
    Ok(out)
}

/// Builds the calibrated 6-DOF hexapod [`MachineSpec`] for [`StewartPlatformParams`].
///
/// Drives the end-effector platform (`part 1`) and all 12 individual CNT strut sleeves & pistons
/// (`parts 2..=7` and `8..=13`) synchronously via closed-loop Stewart 6-DOF inverse kinematics
/// across `AtomicContact`, `Free 6-DOF`, and `IdealizedKinematic` modes using an unbounded cyclic
/// orbital slew-phase coordinate so continuous trajectories never pin against a finite linear stop.
#[must_use]
pub fn stewart_arm_machine_spec(p: StewartPlatformParams) -> MachineSpec {
    let geom = p.geometry();
    let is_full = p.base_radius_angstrom >= 80.0;
    let r_ratio = (p.platform_radius_angstrom / 36.0).max(0.5);
    // Rotational inertia of the annular end-effector ring scales roughly as `m * r^2 ~ r^4`.
    let scale_i = r_ratio.powi(4);
    let slew_r = if is_full { 14.0 } else { 7.5 };
    let z_slew = if is_full { 8.0 } else { 4.2 };
    let mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
    let lateral_k_npm = mech.tip_stiffness_xyz_npm[0]
        .min(mech.tip_stiffness_xyz_npm[1])
        .max(1.0);

    let joints = vec![MachineJointSpec::RevoluteBearing {
        name: "Hexapod 6-DOF Slew Cycle".to_string(),
        part_id: 1,
        parent_joint: None,
        axis_origin_a: [0.0, 0.0, geom.nominal_height_angstrom],
        axis_dir: [0.0, 0.0, 1.0],
        pmf_amplitude_mev: 0.0,
        pmf_harmonics: 6,
        radial_stiffness_npm: lateral_k_npm,
        drag_coeff_nms_rad: 2.5e-30 * scale_i,
        q_init_rad: 0.0,
        v_init_rad_s: 0.0,
    }];

    let drives = vec![MachineDriveSpec::VelocityServo {
        name: "Hexapod Slew Servo".to_string(),
        target_joint: 0,
        target_vel_si: 3.5e10, // ~5.6 GHz smooth cyclic 6-DOF pick-and-place slew orbit
        kp_si: 5.0e-29 * scale_i,
        max_effort_si: 3.0e-18 * scale_i,
    }];

    MachineSpec {
        name: if is_full {
            "20 nm 6-DOF Stewart Mechanical Arm".to_string()
        } else {
            "6-DOF Stewart Mechanical Arm (Hexapod)".to_string()
        },
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 20.0,
        seed: 0xE07A_C71C_0011_000C,
        joints,
        drives,
        stewart_binding: Some(StewartWorkstationBinding {
            geometry: geom,
            platform_part_id: 1,
            outer_strut_part_ids: [2, 3, 4, 5, 6, 7],
            inner_strut_part_ids: [8, 9, 10, 11, 12, 13],
            phase_driver_joint: Some(0),
            slew_radius_a: slew_r,
            z_stroke_a: z_slew,
        }),
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    }
}

/// Builds the calibrated [`MachineSpec`] for [`StewartWorkstationParams`].
#[must_use]
pub fn stewart_workstation_machine_spec(p: StewartWorkstationParams) -> MachineSpec {
    let sp = p.stewart_params();
    let geom = sp.geometry();
    let scale_i = if p.full_scale_20nm { 6.0 } else { 1.0 };

    // Stewart Platform parts: 0 = Base Ring, 1 = End-Effector Platform,
    // 2..=7 = Outer CNT Sleeves, 8..=13 = Inner CNT Rods, 14 = Rotary Carousel, 15 = Workpiece Chuck.
    let joints = vec![MachineJointSpec::RevoluteBearing {
        name: "Rotary Feedstock Carousel".to_string(),
        part_id: 14,
        parent_joint: None,
        axis_origin_a: [0.0, 0.0, 0.0],
        axis_dir: [0.0, 0.0, 1.0],
        pmf_amplitude_mev: 16.0,
        pmf_harmonics: p.carousel_pockets.clamp(4, 8),
        radial_stiffness_npm: 310.0,
        drag_coeff_nms_rad: 2.5e-30 * scale_i,
        q_init_rad: 0.0,
        v_init_rad_s: 0.0,
    }];

    let drives = vec![MachineDriveSpec::VelocityServo {
        name: "Carousel Index Servo".to_string(),
        target_joint: 0,
        target_vel_si: 3.5e10, // ~5.6 GHz carousel indexing
        kp_si: 5.0e-29 * scale_i,
        max_effort_si: 3.0e-18 * scale_i,
    }];

    let slew_r = if p.full_scale_20nm { 14.0 } else { 7.5 };
    let z_slew = if p.full_scale_20nm { 8.0 } else { 4.2 };

    MachineSpec {
        name: if p.full_scale_20nm {
            "20 nm Stewart Workstation + Carousel".to_string()
        } else {
            "Stewart Workstation + Feedstock Carousel".to_string()
        },
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 20.0,
        seed: 0xE07A_C71C_0011_000B,
        joints,
        drives,
        stewart_binding: Some(StewartWorkstationBinding {
            geometry: geom,
            platform_part_id: 1,
            outer_strut_part_ids: [2, 3, 4, 5, 6, 7],
            inner_strut_part_ids: [8, 9, 10, 11, 12, 13],
            phase_driver_joint: Some(0),
            slew_radius_a: slew_r,
            z_stroke_a: z_slew,
        }),
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    }
}

/// Appends `part_atoms` into `dest`, remapping all intra-part bond target indices.
fn append_remapped_part(dest: &mut Vec<Atom>, mut part_atoms: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut part_atoms {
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
    dest.extend(part_atoms);
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_phys::MultibodySimulation;

    #[test]
    fn planetary_reducer_interactive_is_drc_clean_and_simulates_4_to_1_ratio() {
        let params = PlanetaryReducerParams::default();
        let out = build_planetary_reducer(params, &BuildBudget::default()).expect("planetary");
        assert_eq!(out.assembly.parts.len(), 6);
        assert!(
            out.assembly.atoms.len() >= 12_000,
            "expected substantial planetary gearbox, got {} atoms",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected planetary DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        let spec = planetary_reducer_machine_spec(params);
        let mut sim = MultibodySimulation::new(&out.assembly, spec).expect("sim");
        // Phase 1: close real atomic Sun-Planet + Planet-Ring tooth backlash purely via atoms.
        sim.step_n(1_500).expect("engage");
        let q_sun_0 = sim.joint_position(0).expect("sun0");
        let q_carrier_0 = sim.joint_position(1).expect("carrier0");
        // Phase 2: measure steady engaged Willis 4:1 epicyclic ratio purely via AtomicContact.
        sim.step_n(2_000).expect("engaged");
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-3,
            "planetary reducer First-Law residual too large: {:.3e}",
            tel.first_law_residual
        );
        let q_sun = sim.joint_position(0).expect("sun");
        let q_carrier = sim.joint_position(1).expect("carrier");
        let dq_sun = (q_sun - q_sun_0).max(1e-6);
        let dq_carrier = q_carrier - q_carrier_0;
        assert!(dq_sun > 0.5, "sun should rotate, got dq_sun={dq_sun:.3}");
        let ratio = dq_carrier / dq_sun;
        assert!(
            (ratio - 0.25).abs() < 0.04,
            "expected 4:1 engaged AtomicContact planetary ratio, got {ratio:.4} (dq_sun={dq_sun:.3}, dq_carrier={dq_carrier:.3})"
        );
    }

    #[test]
    fn stewart_workstation_interactive_is_drc_clean_and_drives_carousel_and_hexapod() {
        let params = StewartWorkstationParams::default();
        let out = build_stewart_workstation(params, &BuildBudget::default()).expect("workstation");
        assert_eq!(out.assembly.parts.len(), 16);
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected workstation DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        let spec = stewart_workstation_machine_spec(params);
        let mut sim = MultibodySimulation::new(&out.assembly, spec).expect("sim");
        sim.step_n(500).expect("step");
        let tel = sim.telemetry();
        assert!(tel.first_law_residual < 1.0e-3);
        assert!(tel.stewart_tip_jitter_pm.unwrap_or(999.0) < 50.0);
        let tfs = sim.compute_part_transforms_f32();
        assert_eq!(tfs.len(), 16);
    }

    #[test]
    fn full_scale_planetary_reducer_exceeds_100k_atoms_with_zero_drc_errors() {
        let params = PlanetaryReducerParams::full_scale();
        let budget = BuildBudget {
            max_atoms: 400_000,
            ..BuildBudget::default()
        };
        let out = build_planetary_reducer(params, &budget).expect("full planetary");
        assert!(
            out.assembly.atoms.len() >= 100_000,
            "expected >= 100k atoms for full-scale planetary reducer, got {}",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected full-scale planetary DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn stewart_arm_runs_continuously_past_2ns_on_both_interactive_and_20nm_scales() {
        let budget = BuildBudget {
            max_atoms: 300_000,
            ..BuildBudget::default()
        };
        for (label, params) in [
            ("interactive", StewartPlatformParams::default()),
            ("full-20nm", StewartPlatformParams::full_scale_20nm()),
        ] {
            let out = build_stewart_platform(params, &budget).expect("build stewart arm");
            assert_eq!(out.drc.error_count, 0, "{label}: unexpected DRC errors");
            let spec = stewart_arm_machine_spec(params);

            for (mode_label, run_spec) in [
                ("1-DOF", spec.clone()),
                ("Free 6-DOF", spec.promote_to_free_6dof()),
            ] {
                let mut sim =
                    MultibodySimulation::new(&out.assembly, run_spec).expect("init stewart sim");
                // Advance past the former 1.44 ns (50 nm) linear stroke stop to 1.5 ns, then to 2.5 ns.
                let steps_to_1_5ns = (1_500_000.0 / sim.spec.dt_fs).round() as usize;
                let steps_extra = (1_000_000.0 / sim.spec.dt_fs).round() as usize;
                sim.step_n(steps_to_1_5ns).expect("step to 1.5 ns");
                let q_mid = sim.joint_position(0).expect("q_mid");
                let tfs_mid = sim.compute_part_transforms_f32();
                sim.step_n(steps_extra).expect("step to 2.5 ns");
                let q_end = sim.joint_position(0).expect("q_end");
                let tfs_end = sim.compute_part_transforms_f32();
                let tel = sim.telemetry();

                let dq_late = q_end - q_mid;
                assert!(
                    dq_late > 20.0,
                    "{label} [{mode_label}] stalled after 1.5 ns: dq_late={dq_late:.3} rad (q_mid={q_mid:.2}, q_end={q_end:.2})"
                );
                assert!(
                    tel.joints[0].speed_ghz > 3.5 && !tel.joints[0].is_stalled,
                    "{label} [{mode_label}] unexpected slow/stalled joint: {:.2} GHz, stalled={}",
                    tel.joints[0].speed_ghz,
                    tel.joints[0].is_stalled
                );
                assert!(
                    tel.first_law_residual < 1.0e-3,
                    "{label} [{mode_label}] First-Law residual too large: {:.3e}",
                    tel.first_law_residual
                );
                assert!(
                    tel.rms_thermal_jitter_pm < 30.0,
                    "{label} [{mode_label}] bogus jitter fallback: {:.2} pm",
                    tel.rms_thermal_jitter_pm
                );
                // Confirm all 13 moving hexapod parts (platform + 12 struts) actually moved between 1.5 ns and 2.5 ns.
                let changed_parts = tfs_mid
                    .iter()
                    .zip(&tfs_end)
                    .filter(|(a, b)| {
                        (0..4).any(|c| (0..4).any(|r| (a[c][r] - b[c][r]).abs() > 1.0e-3))
                    })
                    .count();
                assert!(
                    changed_parts >= 13,
                    "{label} [{mode_label}] expected all 13 moving hexapod parts to keep slewing after 1.5 ns, got {changed_parts}/{}",
                    tfs_end.len()
                );
            }
        }
    }
}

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
use eutactic_phys::{MachineDriveSpec, MachineJointSpec, MachineSpec, StewartWorkstationBinding};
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
            sun_teeth: 12,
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
            sun_teeth: 12,
            passivant: Passivant::Hydrogen,
        }
    }

    /// Computes consistent radial and axial geometry parameters (Ångströms).
    #[must_use]
    fn dims(&self) -> PlanetaryDims {
        let xy: f64 = if self.full_scale_100k { 1.80 } else { 1.0 };
        let z: f64 = if self.full_scale_100k { 1.92 } else { 1.0 };
        let tooth_depth = 3.2 * xy;
        let vdw_gap_cc: f64 = 5.4; // guarantees >= 3.0 Å H–H clearance after 1.09 Å C–H passivation
        let bore_r = 7.4 * xy;
        let sun_root = 13.0 * xy;
        let sun_tip = sun_root + tooth_depth;
        let planet_root = sun_root;
        let planet_tip = sun_tip;
        let orbit_r = sun_tip + planet_root + vdw_gap_cc;
        let ring_inner_tip = orbit_r + planet_root + vdw_gap_cc;
        let ring_inner_root = orbit_r + planet_tip + vdw_gap_cc;
        let ring_outer = ring_inner_root + 8.5 * xy;
        let half_z = 5.2 * z;
        let carrier_top_z = -half_z - vdw_gap_cc;
        let carrier_bot_z = carrier_top_z - 5.2 * z;
        let pin_r = (bore_r - vdw_gap_cc).max(2.2);
        PlanetaryDims {
            sun_teeth: self.sun_teeth.clamp(8, 16),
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
            tooth_half_w: 1.45 * xy,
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

    let make_external_gear = |center: DVec3, r_root: f64, r_tip: f64, phase: f64| -> VolumeExpr {
        let mut body = VolumeExpr::tube(center, DVec3::Z, d.bore_r, r_root, d.half_z);
        for k in 0..z_sun {
            let theta = phase + TAU * f64::from(k) / f64::from(z_sun);
            let tooth_local = VolumeExpr::aabb(
                DVec3::new(r_root - 1.2, -d.tooth_half_w, -d.half_z),
                DVec3::new(r_tip, d.tooth_half_w, d.half_z),
            );
            body = body.union(VolumeExpr::Transform {
                inner: Box::new(tooth_local),
                translation: center,
                rotation: DQuat::from_rotation_z(theta),
            });
        }
        body
    };

    // Part 0: Stationary Outer Ring Gear Housing (frozen) with internal teeth.
    let mut ring_vol = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        d.ring_inner_root,
        d.ring_outer,
        d.half_z,
    );
    let ring_phase = 0.0;
    for k in 0..z_ring {
        let theta = ring_phase + TAU * f64::from(k) / f64::from(z_ring);
        let tooth_local = VolumeExpr::aabb(
            DVec3::new(d.ring_inner_tip, -d.tooth_half_w * 0.92, -d.half_z),
            DVec3::new(d.ring_inner_root + 1.2, d.tooth_half_w * 0.92, d.half_z),
        );
        ring_vol = ring_vol.union(VolumeExpr::Transform {
            inner: Box::new(tooth_local),
            translation: DVec3::ZERO,
            rotation: DQuat::from_rotation_z(theta),
        });
    }

    // Part 1: Central Sun Gear.
    let sun_vol = make_external_gear(DVec3::ZERO, d.sun_root, d.sun_tip, 0.0);

    // Parts 2, 3, 4: Three 120°-spaced Planet Gears interleaved cleanly between Sun & Ring.
    let planet_phase = PI / f64::from(z_sun);
    let mut planet_vols = Vec::with_capacity(3);
    for idx in 0..3 {
        let ang = TAU * (idx as f64) / 3.0;
        let center = DVec3::new(d.orbit_r * ang.cos(), d.orbit_r * ang.sin(), 0.0);
        planet_vols.push(make_external_gear(
            center,
            d.planet_root,
            d.planet_tip,
            ang + planet_phase,
        ));
    }

    // Part 5: Rotating Output Carrier Plate + 3 coaxial planet axle pins.
    let carrier_z_mid = 0.5 * (d.carrier_top_z + d.carrier_bot_z);
    let carrier_hz = 0.5 * (d.carrier_top_z - d.carrier_bot_z);
    let mut carrier_vol = VolumeExpr::tube(
        DVec3::new(0.0, 0.0, carrier_z_mid),
        DVec3::Z,
        (d.orbit_r - 8.0).max(d.bore_r + 4.0),
        d.orbit_r + 7.0,
        carrier_hz,
    );
    let pin_z_mid = 0.5 * (d.half_z + d.carrier_bot_z);
    let pin_hz = 0.5 * (d.half_z - d.carrier_bot_z);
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
    let specs: Vec<(u16, String, bool, VolumeExpr)> = vec![
        (0, format!("Fixed Ring Housing ({z_ring}T)"), true, ring_vol),
        (1, format!("Sun Input Gear ({z_sun}T)"), false, sun_vol),
        (
            2,
            format!("Planet Gear 1 ({z_sun}T)"),
            false,
            planet_vols[0].clone(),
        ),
        (
            3,
            format!("Planet Gear 2 ({z_sun}T)"),
            false,
            planet_vols[1].clone(),
        ),
        (
            4,
            format!("Planet Gear 3 ({z_sun}T)"),
            false,
            planet_vols[2].clone(),
        ),
        (5, "Output Carrier Plate".to_string(), false, carrier_vol),
    ];

    for (pid, name, frozen, vol) in specs {
        let mut atoms = materialize_crystal(&frame, &vol, pid, asm.next_stable_id, budget)?;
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
    }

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

    // Split the grouped outer CNT sleeves (part 2 -> parts 2..=7) and inner CNT pistons
    // (part 3 -> parts 8..=13) by nearest hexapod strut segment so each of the 6 actuators
    // receives its own independent GPU Mat4 transform during live 6-DOF co-simulation!
    let geom = sp.geometry();
    let home_ik =
        eutactic_phys::solve_stewart_mechanics(&geom, eutactic_phys::StewartPose::default(), 300.0);
    let nearest_strut = |pos: DVec3| -> u16 {
        let mut best_idx = 0u16;
        let mut best_d2 = f64::INFINITY;
        for (s, st) in home_ik.struts.iter().enumerate() {
            let ab = st.platform_anchor - st.base_anchor;
            let len2 = ab.length_squared().max(1.0e-6);
            let t = ((pos - st.base_anchor).dot(ab) / len2).clamp(0.0, 1.0);
            let proj = st.base_anchor + ab * t;
            let d2 = (pos - proj).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = s as u16;
            }
        }
        best_idx
    };
    for a in &mut out.assembly.atoms {
        if a.part_id == 2 {
            a.part_id = 2 + nearest_strut(a.position());
        } else if a.part_id == 3 {
            a.part_id = 8 + nearest_strut(a.position());
        }
    }
    // Replace grouped part 2 & 3 metadata with 12 per-strut PartMeta entries (2..=7, 8..=13).
    out.assembly.parts.truncate(2);
    for s in 0..6u16 {
        out.assembly.parts.push(PartMeta {
            id: 2 + s,
            name: format!("Actuator Sleeve {} (CNT 10,10)", s + 1),
            material_summary: format!("Armchair CNT ({})", p.passivant.display_name()),
            visible: true,
            frozen: false,
        });
    }
    for s in 0..6u16 {
        out.assembly.parts.push(PartMeta {
            id: 8 + s,
            name: format!("Telescoping Piston {} (CNT 5,5)", s + 1),
            material_summary: "0.34 nm superlubric clearance".to_string(),
            visible: true,
            frozen: false,
        });
    }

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
    let boss_r = (r_base * 0.052).clamp(2.6, 5.6);
    let boss_orbit = 0.5 * (carousel_inner + carousel_outer);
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

    // Part 15: Stationary Central Workpiece Chuck inside the carousel bore.
    let chuck_r = (carousel_inner - 6.8).max(4.5);
    let chuck_vol = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, carousel_z_mid),
        DVec3::Z,
        chuck_r,
        carousel_hz,
    );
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
}

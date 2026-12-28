//! 90° Orthogonal Diamondoid Gear Pair with Concentric CNT Journal & Thrust-Flange Bearings.
//!
//! Models a classic right-angle molecular gear transmission (two `(111)`-oriented cubic-diamond
//! gears meshing at 90°, each riding on a dark armchair carbon-nanotube journal sleeve retained
//! axially by hexagonal `(111)` diamondoid end-cap thrust flanges):
//!
//! - **Part 0 — Top Horizontal Drive Gear (`Z`-axis):** rotates around `+Z` centered at
//!   `(0, 0, +R_pitch)`.
//! - **Part 1 — Front Vertical Follower Gear (`Y`-axis):** rotates around `+Y` centered at
//!   `(0, -R_pitch, 0)`, offset by half a tooth pitch (`π / Z`) so teeth interleave cleanly at
//!   `(0, -R_pitch, +R_pitch)` with `+1:1` right-hand coupling (`v = ω R_pitch x̂` for both gears).
//! - **Part 2 — Top Axle & Hexagonal Thrust Caps (frozen):** monolithic `(n, n)` armchair CNT
//!   journal shaft covalently welded directly into both its solid hexagonal `(111)` front end-cap
//!   and solid rear thrust retainer disc (zero air gap).
//! - **Part 3 — Front Axle & Hexagonal Thrust Caps (frozen):** exact 90°-rotated twin supporting
//!   the Front Follower Gear during both 60 fps multibody and unconstrained full-atomistic MD.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, InlineBond, KinematicMate, MateCoupling, MaterializeError, Motif, PartMeta, Passivant,
    PassivationOptions, PassivationStats, RigidTransform, VolumeExpr, generate_cnt,
    infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{MachineDriveSpec, MachineJointSpec, MachineSpec};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::recipe::weld_atoms_covalently;

/// Parametric controls for the 90° Orthogonal Diamondoid + CNT-Bearing Gear Pair.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthogonalGearsParams {
    /// Number of quantized radial teeth per gear (`6..=10`, default `8`).
    pub tooth_count: u32,
    /// Gear face thickness along its shaft axis in Ångströms (`6.4..=10.0`, default `8.4 Å`, 4 full `(111)` bilayers).
    pub face_width_angstrom: f64,
    /// Armchair CNT journal bearing index `n` (`7..=10`, default `8` → `R = 5.43 Å`).
    pub bearing_cnt_n: u32,
    /// Surface passivation species on all diamondoid gear wheels, teeth, and thrust caps.
    pub passivant: Passivant,
}

impl Default for OrthogonalGearsParams {
    fn default() -> Self {
        Self {
            tooth_count: 8,
            face_width_angstrom: 8.4,
            bearing_cnt_n: 8,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Consistent derived geometry dimensions (Ångströms) for [`OrthogonalGearsParams`].
#[derive(Debug, Clone, Copy)]
pub struct OrthogonalGearsDims {
    /// Clamped tooth count per gear.
    pub tooth_count: u32,
    /// Half face thickness `h` (Å).
    pub half_thickness: f64,
    /// Armchair CNT bearing chiral index `n`.
    pub cnt_n: u32,
    /// CNT bearing radius (Å).
    pub cnt_radius: f64,
    /// Gear inner bore radius (Å).
    pub bore_radius: f64,
    /// Gear root cylinder radius (Å).
    pub root_radius: f64,
    /// Pitch radius & orthogonal axis offset (Å).
    pub pitch_radius: f64,
    /// Gear outer tooth tip radius (Å).
    pub tip_radius: f64,
    /// Half-width of each tooth near the root (Å).
    pub tooth_half_width: f64,
    /// Hexagonal thrust cap apothem radius (Å).
    pub cap_apothem: f64,
    /// Distance from gear mid-plane to outer thrust-cap inner face (Å).
    pub front_cap_inner_z: f64,
    /// Outer thrust-cap axial thickness (Å).
    pub front_cap_thickness: f64,
    /// Distance from gear mid-plane to rear thrust-collar inner face (Å).
    pub rear_cap_inner_z: f64,
    /// Rear thrust-collar axial thickness (Å).
    pub rear_cap_thickness: f64,
}

impl OrthogonalGearsParams {
    /// Computes self-consistent radial, axial, and tooth-mesh clearances (Ångströms).
    #[must_use]
    pub fn dims(&self) -> OrthogonalGearsDims {
        let z = self.tooth_count.clamp(6, 10);
        let cnt_n = self.bearing_cnt_n.clamp(7, 10);
        let cnt_radius = CntSpec::carbon(cnt_n, cnt_n, 10.0).radius_angstrom();
        // 8.4 Å face width captures 4 full (111) cubic-diamond bilayers (~17× stiffer out-of-plane
        // than a 2-bilayer 6.4 Å gear, preventing tooth flexure during full-atomistic MD).
        let half_thickness = (self.face_width_angstrom * 0.5).clamp(3.2, 5.0);

        // Precision radial journal bearing clearance: 4.30 Å C-C -> ~3.21 Å H-C (0.32 nm band)
        // for crisp rotational centering with minimal radial bearing slop.
        let bore_radius = cnt_radius + 4.30;
        let rim_wall = 5.8;
        let min_root = bore_radius + rim_wall;

        // Stubby, wide-root diamondoid teeth (~7.2 Å C-C root tapering to ~5.2 Å C-C tip) in a
        // 23.0 Å circular pitch (~3.4 Å H-H flank clearance) for rock-rigid cantilevered stiffness.
        let tooth_half_width = 3.6;
        let min_pitch_from_teeth = (f64::from(z) * 23.0) / TAU;
        // Root-vs-orthogonal-gear-face clearance: R_pitch >= R_root + half_thickness + 5.0 Å.
        let root_clearance_margin = half_thickness + 5.0;

        // Solid front hexagonal (111) end-cap (k=+6 bilayer at +12.356 Å) & solid rear thrust
        // disc (k=-4 bilayer at -7.723 Å) covalently welded directly onto both ends of the
        // continuous (n,n) CNT journal shaft (dz ≈ 1.43 Å C(sp²)-C(sp³) covalent heterojunction
        // at BOTH ends, zero air gap, ~8 Å of exposed dark CNT matching classical molecular gears).
        let front_cap_inner_z = half_thickness + 8.0;
        let front_cap_thickness = 5.6;
        let rear_cap_inner_z = half_thickness + 3.4;
        let rear_cap_thickness = 3.6;
        let rear_cap_outer_z = rear_cap_inner_z + rear_cap_thickness;
        let cap_apothem = bore_radius + 2.8;
        // Ensure the two orthogonal solid rear thrust discs clear each other at the inner corner
        // by at least sqrt(2) * 4.2 = 5.94 Å C-C (>= 3.7 Å H-H) for every tooth count 6..=10.
        let min_pitch_from_caps = rear_cap_outer_z + cap_apothem + 4.2;

        let pitch_radius = min_pitch_from_teeth
            .max(min_root + root_clearance_margin)
            .max(min_pitch_from_caps);
        let root_radius = (pitch_radius - root_clearance_margin).max(min_root);
        let cap_apothem = cap_apothem.min(root_radius - 1.4);
        // Short, stubby tooth reach (`pitch_radius + 1.2 Å`, length ~10.4 Å vs 4-bilayer 8.4 Å face)
        // engages cleanly past the mating gear's mid-plane while keeping tooth flexure < 0.8 Å.
        let tip_radius = pitch_radius + 1.2;

        OrthogonalGearsDims {
            tooth_count: z,
            half_thickness,
            cnt_n,
            cnt_radius,
            bore_radius,
            root_radius,
            pitch_radius,
            tip_radius,
            tooth_half_width,
            cap_apothem,
            front_cap_inner_z,
            front_cap_thickness,
            rear_cap_inner_z,
            rear_cap_thickness,
        }
    }

    /// World-space center & rotation axis of Part 0 (Top Horizontal Drive Gear).
    #[must_use]
    pub fn top_gear_axis(&self) -> (DVec3, DVec3) {
        let d = self.dims();
        (DVec3::new(0.0, 0.0, d.pitch_radius), DVec3::Z)
    }

    /// World-space center & rotation axis of Part 1 (Front Vertical Follower Gear).
    #[must_use]
    pub fn front_gear_axis(&self) -> (DVec3, DVec3) {
        let d = self.dims();
        (DVec3::new(0.0, -d.pitch_radius, 0.0), DVec3::Y)
    }
}

/// Builds a tapered diamondoid radial tooth volume along `+X` in local gear coordinates.
fn make_tapered_tooth_local(d: OrthogonalGearsDims) -> VolumeExpr {
    let r_start = d.root_radius - 1.4;
    let r_mid = 0.55 * d.root_radius + 0.45 * d.tip_radius;
    let root_seg = VolumeExpr::aabb(
        DVec3::new(r_start, -d.tooth_half_width, -d.half_thickness),
        DVec3::new(r_mid + 0.8, d.tooth_half_width, d.half_thickness),
    );
    let tip_half_w = (d.tooth_half_width * 0.72).max(2.2);
    let tip_half_z = (d.half_thickness * 0.94).max(3.0);
    let tip_seg = VolumeExpr::aabb(
        DVec3::new(r_mid - 0.6, -tip_half_w, -tip_half_z),
        DVec3::new(d.tip_radius, tip_half_w, tip_half_z),
    );
    root_seg.union(tip_seg)
}

/// Builds one local-Z-axis diamondoid gear wheel (`tube` rim + `Z` radial tapered teeth).
fn make_gear_volume_local(d: OrthogonalGearsDims, phase_rad: f64) -> VolumeExpr {
    let mut body = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        d.bore_radius,
        d.root_radius,
        d.half_thickness,
    );
    let tooth = make_tapered_tooth_local(d);
    for k in 0..d.tooth_count {
        let theta = phase_rad + TAU * f64::from(k) / f64::from(d.tooth_count);
        body = body.union(VolumeExpr::Transform {
            inner: Box::new(tooth.clone()),
            translation: DVec3::ZERO,
            rotation: DQuat::from_rotation_z(theta),
        });
    }
    body
}

/// Builds a crisp hexagonal prism along local Z (`z_min..=z_max`, apothem `apothem_a`),
/// displaying hexagonal `(111)` atomic packing on its flat end faces.
fn make_hex_cap_local(apothem_a: f64, z_min: f64, z_max: f64) -> VolumeExpr {
    let z_mid = 0.5 * (z_min + z_max);
    let hz = 0.5 * (z_max - z_min);
    let mut vol = VolumeExpr::cylinder(DVec3::new(0.0, 0.0, z_mid), DVec3::Z, apothem_a * 1.25, hz);
    for k in 0..6 {
        let ang = TAU * (k as f64) / 6.0;
        let normal = DVec3::new(ang.cos(), ang.sin(), 0.0);
        vol = vol.intersect(VolumeExpr::half_space(normal, apothem_a));
    }
    vol
}

/// Builds the two solid axial thrust-retainer caps in local gear-shaft coordinates:
/// - Solid front hexagonal `(111)` end-cap covalently grafted directly onto the CNT axle.
/// - Solid cylindrical rear thrust disc covalently grafted onto the opposite end of the CNT axle,
///   overhanging the gear bore by `~2.7 Å` (`360°`) to lock axial retention & prevent gear tilt.
fn make_thrust_caps_local(d: OrthogonalGearsDims) -> VolumeExpr {
    let front_cap = make_hex_cap_local(
        d.cap_apothem,
        d.front_cap_inner_z,
        d.front_cap_inner_z + d.front_cap_thickness,
    );
    let rear_z_mid = -(d.rear_cap_inner_z + 0.5 * d.rear_cap_thickness);
    let rear_cap = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, rear_z_mid),
        DVec3::Z,
        d.cap_apothem,
        0.5 * d.rear_cap_thickness,
    );
    front_cap.union(rear_cap)
}

/// Applies a rigid transform `(rotation, translation)` in-place to a part's atoms.
fn transform_part_atoms(atoms: &mut [Atom], tf: RigidTransform) {
    for a in atoms {
        let p = tf.transform_point(a.position());
        a.pos = p.to_array();
    }
}

#[allow(clippy::too_many_arguments)]
fn append_diamond_part(
    asm: &mut Assembly,
    total_stats: &mut PassivationStats,
    local_frame: &CrystalFrame,
    opts: &PassivationOptions,
    passivant: Passivant,
    budget: &BuildBudget,
    pid: u16,
    name: String,
    frozen: bool,
    vol_local: &VolumeExpr,
    tf: RigidTransform,
) -> Result<(), MaterializeError> {
    let mut atoms = materialize_crystal(local_frame, vol_local, pid, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, pid, 2);
    infer_part_bonds(&mut atoms, pid);
    let st = passivate_part(&mut atoms, pid, opts, &mut asm.next_stable_id, budget)?;
    total_stats.passivants_added += st.passivants_added;
    total_stats.concave_bridges_inserted += st.concave_bridges_inserted;
    if frozen {
        for a in &mut atoms {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    transform_part_atoms(&mut atoms, tf);
    append_remapped_part(&mut asm.atoms, atoms);
    asm.parts.push(PartMeta {
        id: pid,
        name,
        material_summary: format!("Cubic diamond (111) ({})", passivant.display_name()),
        visible: true,
        frozen,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_welded_axle_and_caps_part(
    asm: &mut Assembly,
    total_stats: &mut PassivationStats,
    local_frame: &CrystalFrame,
    opts: &PassivationOptions,
    d: OrthogonalGearsDims,
    passivant: Passivant,
    budget: &BuildBudget,
    pid: u16,
    name: String,
    caps_local: &VolumeExpr,
    tf: RigidTransform,
) -> Result<(), MaterializeError> {
    let mut cap_atoms =
        materialize_crystal(local_frame, caps_local, pid, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cap_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut cap_atoms, pid, 2);

    // Span the (n,n) CNT journal shaft between the actual rear and front (111) diamond bonding
    // faces so both CNT rims sit ~1.43 Å from their mating (111) planes (`weld_atoms_covalently`
    // forms real C(sp²)-C(sp³) bonds around both 360° rims with zero air gap).
    let rear_cap_face_z = cap_atoms
        .iter()
        .filter(|a| a.pos[2] < 0.0)
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let front_cap_face_z = cap_atoms
        .iter()
        .filter(|a| a.pos[2] > 0.0)
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let (cnt_len, cnt_z_mid) = if rear_cap_face_z.is_finite() && front_cap_face_z.is_finite() {
        let target_span = (front_cap_face_z - rear_cap_face_z - 2.86).max(10.0);
        // Snap CNT length just above an integer number of half-cells (1.22976 Å) so both rims
        // land symmetrically ~1.43 Å from the rear & front (111) diamond faces.
        let ring_step = 1.42 * 3.0_f64.sqrt() * 0.5;
        let half_rings = (target_span / (2.0 * ring_step)).round().max(4.0);
        let len = 2.0 * half_rings * ring_step + 0.16;
        let mid = 0.5 * (front_cap_face_z + rear_cap_face_z);
        (len, mid)
    } else {
        let cnt_z_min = -(d.rear_cap_inner_z - 1.35);
        let cnt_z_max = d.front_cap_inner_z - 1.35;
        (
            (cnt_z_max - cnt_z_min).max(12.0),
            0.5 * (cnt_z_min + cnt_z_max),
        )
    };
    let spec = CntSpec::carbon(d.cnt_n, d.cnt_n, cnt_len);
    let mut cnt_atoms = generate_cnt(&spec, pid, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cnt_atoms.len()).unwrap_or(0));
    for a in &mut cnt_atoms {
        a.pos[2] += cnt_z_mid;
    }

    weld_atoms_covalently(&mut cap_atoms, cnt_atoms, pid);
    let st = passivate_part(&mut cap_atoms, pid, opts, &mut asm.next_stable_id, budget)?;
    total_stats.passivants_added += st.passivants_added;
    total_stats.concave_bridges_inserted += st.concave_bridges_inserted;
    for a in &mut cap_atoms {
        a.flags = a.flags.with(AtomFlags::FROZEN);
    }
    transform_part_atoms(&mut cap_atoms, tf);
    append_remapped_part(&mut asm.atoms, cap_atoms);
    asm.parts.push(PartMeta {
        id: pid,
        name,
        material_summary: format!(
            "Cubic diamond (111) + ({}, {}) CNT ({})",
            d.cnt_n,
            d.cnt_n,
            passivant.display_name()
        ),
        visible: true,
        frozen: true,
    });
    Ok(())
}

/// Builds the 4-part 90° Orthogonal Diamondoid + CNT-Bearing Gear Pair (`0` DRC errors).
pub fn build_orthogonal_gears(
    p: OrthogonalGearsParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let d = p.dims();
    let mut asm = Assembly::new("90° Orthogonal Diamondoid Gear Pair");

    // Align diamond [1, 1, 1] along local +Z so end-caps and gear faces show clean hexagonal
    // (111) packing matching classical diamondoid bevel/right-angle molecular gears.
    let q_111 = DQuat::from_rotation_arc(DVec3::ONE.normalize(), DVec3::Z);
    let local_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::ZERO,
            rotation: q_111,
        },
    };
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    let tf_top = RigidTransform {
        translation: DVec3::new(0.0, 0.0, d.pitch_radius),
        rotation: DQuat::IDENTITY,
    };
    // Rotating local XY by +90° about +X maps: local +X -> +X, local +Y -> +Z, local +Z -> -Y
    // (so the Front Gear's hexagonal end-cap faces the viewer along -Y and its teeth mesh at +Z).
    let tf_front = RigidTransform {
        translation: DVec3::new(0.0, -d.pitch_radius, 0.0),
        rotation: DQuat::from_rotation_x(FRAC_PI_2),
    };

    let mut total_stats = PassivationStats::default();

    // Part 0: Top Horizontal Drive Gear (tooth 0 points straight along -Y at x = 0).
    let top_gear_vol = make_gear_volume_local(d, -FRAC_PI_2);
    append_diamond_part(
        &mut asm,
        &mut total_stats,
        &local_frame,
        &opts,
        p.passivant,
        budget,
        0,
        format!("Top Horizontal Drive Gear ({}T)", d.tooth_count),
        false,
        &top_gear_vol,
        tf_top,
    )?;

    // Part 1: Front Vertical Follower Gear (half-tooth phase offset at local +Y -> world +Z
    // so Top Gear's -Y tooth sits centered in Front Gear's +Z valley).
    let front_gear_vol = make_gear_volume_local(d, FRAC_PI_2 + PI / f64::from(d.tooth_count));
    append_diamond_part(
        &mut asm,
        &mut total_stats,
        &local_frame,
        &opts,
        p.passivant,
        budget,
        1,
        format!("Front Vertical Follower Gear ({}T)", d.tooth_count),
        false,
        &front_gear_vol,
        tf_front,
    )?;

    // Part 2 & Part 3: Monolithic CNT journal axles covalently welded to their hexagonal (111)
    // front end-caps & solid rear thrust discs (zero floating air gap).
    let caps_local = make_thrust_caps_local(d);
    append_welded_axle_and_caps_part(
        &mut asm,
        &mut total_stats,
        &local_frame,
        &opts,
        d,
        p.passivant,
        budget,
        2,
        "Top Axle & Hexagonal Thrust Caps".to_string(),
        &caps_local,
        tf_top,
    )?;
    append_welded_axle_and_caps_part(
        &mut asm,
        &mut total_stats,
        &local_frame,
        &opts,
        d,
        p.passivant,
        budget,
        3,
        "Front Axle & Hexagonal Thrust Caps".to_string(),
        &caps_local,
        tf_front,
    )?;

    // Coupled orthogonal revolute mates (+1:1 ratio around +Z and +Y).
    asm.mates.push(KinematicMate::Revolute {
        name: "Top gear input shaft (Z)".to_string(),
        part_id: 0,
        axis_origin: DVec3::new(0.0, 0.0, d.pitch_radius),
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mates.push(KinematicMate::Revolute {
        name: "Front gear output shaft (Y)".to_string(),
        part_id: 1,
        axis_origin: DVec3::new(0.0, -d.pitch_radius, 0.0),
        axis_dir: DVec3::Y,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mate_couplings.push(MateCoupling {
        driver_mate_idx: 0,
        follower_mate_idx: 1,
        ratio: 1.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: total_stats,
    })
}

/// Builds the calibrated 300 K [`MachineSpec`] for [`OrthogonalGearsParams`] (`+1:1` right-angle mesh).
#[must_use]
pub fn orthogonal_gears_machine_spec(p: OrthogonalGearsParams) -> MachineSpec {
    let d = p.dims();
    let joints = vec![
        MachineJointSpec::RevoluteBearing {
            name: "Top Drive Gear (Z-Axis)".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, d.pitch_radius],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 12.0,
            pmf_harmonics: d.cnt_n.max(6),
            radial_stiffness_npm: 290.0,
            drag_coeff_nms_rad: 1.8e-30,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
        MachineJointSpec::RevoluteBearing {
            name: "Front Follower Gear (Y-Axis)".to_string(),
            part_id: 1,
            parent_joint: None,
            axis_origin_a: [0.0, -d.pitch_radius, 0.0],
            axis_dir: [0.0, 1.0, 0.0],
            pmf_amplitude_mev: 12.0,
            pmf_harmonics: d.cnt_n.max(6),
            radial_stiffness_npm: 290.0,
            drag_coeff_nms_rad: 1.8e-30,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
        MachineJointSpec::GearMesh {
            name: "90° Right-Angle Tooth Mesh (+1:1)".to_string(),
            driving_joint: Some(0),
            driven_joint: 1,
            carrier_joint: None,
            ratio: 1.0,
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: 3.4e-17,
            backlash_rad: 0.02,
            mesh_damping_nms_rad: 4.0e-31,
        },
    ];

    let drives = vec![MachineDriveSpec::VelocityServo {
        name: "Top Shaft Input Servo".to_string(),
        target_joint: 0,
        target_vel_si: 5.5e10, // ~8.75 GHz molecular gear rotation
        kp_si: 4.0e-29,
        max_effort_si: 2.5e-18,
    }];

    MachineSpec {
        name: "90° Orthogonal Diamondoid Gear Pair".to_string(),
        temperature_k: 300.0,
        dt_fs: 15.0,
        seed: 0xE07A_C71C_0090_0001,
        joints,
        drives,
        stewart_binding: None,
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
    use eutactic_core::{SweptPoseSource, run_swept_drc};
    use eutactic_phys::{
        ForceFieldTopology, LangevinConfig, MultibodySimulation, md_drives_from_assembly_mates,
        measure_part_com_drift_a, measure_part_rotation_deg, run_langevin_md_cpu,
    };

    #[test]
    fn orthogonal_gears_passes_static_and_360_swept_drc() {
        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        assert_eq!(out.assembly.parts.len(), 4);
        assert!(
            out.assembly.atoms.len() >= 3_500 && out.assembly.atoms.len() <= 16_000,
            "unexpected atom count: {}",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "static DRC errors: {:?}",
            out.drc.findings.iter().take(6).collect::<Vec<_>>()
        );
        let floating = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.bonds.is_empty())
            .count();
        assert_eq!(floating, 0, "unexpected floating atoms: {floating}");

        // Verify both front AND rear thrust caps materialized on Part 3 AND are covalently
        // bonded to the CNT axle (single connected covalent graph, zero air gap).
        let d = params.dims();
        let front_cap_atoms = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 3 && a.pos[1] < -d.pitch_radius - 11.5)
            .count();
        let rear_cap_atoms = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 3 && a.pos[1] > -d.pitch_radius + 7.0)
            .count();
        assert!(
            front_cap_atoms >= 200 && rear_cap_atoms >= 150,
            "both front ({front_cap_atoms}) and rear ({rear_cap_atoms}) thrust caps must be solid diamondoid"
        );
        // Count sp²(CNT)-sp³(diamond) cross-interface covalent bonds at BOTH front and rear
        // end-caps on both axle parts (2 & 3) so neither end-cap can ever float disconnected.
        for axle_pid in [2_u16, 3_u16] {
            let mut front_weld_bonds = 0usize;
            let mut rear_weld_bonds = 0usize;
            for (i, a) in out.assembly.atoms.iter().enumerate() {
                if a.part_id != axle_pid || a.hybridization != eutactic_core::Hybridization::Sp2 {
                    continue;
                }
                let is_front = if axle_pid == 2 {
                    a.pos[2] > d.pitch_radius
                } else {
                    a.pos[1] < -d.pitch_radius
                };
                for b in &a.bonds {
                    let j = b.target();
                    if j != i
                        && out.assembly.atoms[j].part_id == axle_pid
                        && out.assembly.atoms[j].hybridization == eutactic_core::Hybridization::Sp3
                    {
                        if is_front {
                            front_weld_bonds += 1;
                        } else {
                            rear_weld_bonds += 1;
                        }
                    }
                }
            }
            eprintln!(
                "Axle part {axle_pid} covalent sp2-sp3 weld bonds: front={front_weld_bonds}, rear={rear_weld_bonds}"
            );
            assert!(
                front_weld_bonds >= 4 && rear_weld_bonds >= 4,
                "axle part {axle_pid} must be covalently welded to BOTH end-caps (front={front_weld_bonds}, rear={rear_weld_bonds})"
            );
        }

        let swept = run_swept_drc(
            &out.assembly,
            &SweptPoseSource::MateSweep {
                mate_idx: 0,
                samples: 36,
            },
            &DrcConfig::default(),
        );
        assert_eq!(
            swept.error_count,
            0,
            "360° swept DRC errors (worst={:?} Å): {:?}",
            swept.worst_clearance_angstrom,
            swept.findings.iter().take(6).collect::<Vec<_>>()
        );
    }

    #[test]
    fn orthogonal_gears_multibody_drives_exact_1_to_1_ratio() {
        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        let spec = orthogonal_gears_machine_spec(params);
        let mut sim = MultibodySimulation::new(&out.assembly, spec).expect("sim");
        sim.step_n(2_000).expect("step");
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-3,
            "First-Law residual too large: {:.3e}",
            tel.first_law_residual
        );
        let q_top = sim.joint_position(0).expect("top");
        let q_front = sim.joint_position(1).expect("front");
        assert!(q_top > 0.3, "top gear should rotate, got {q_top:.3}");
        let ratio = q_front / q_top;
        assert!(
            (ratio - 1.0).abs() < 0.04,
            "expected +1:1 orthogonal ratio, got {ratio:.4} (top={q_top:.3}, front={q_front:.3})"
        );
    }

    #[test]
    fn orthogonal_gears_full_atom_md_spins_follower_purely_via_tooth_contact() {
        let params = OrthogonalGearsParams::default();
        let mut out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        assert_eq!(
            out.drc.error_count, 0,
            "8T orthogonal gears must be DRC clean"
        );
        // Pre-close the ~6° centered valley backlash on the driver mate alone so CPU test time
        // measures pure tooth-on-tooth torque transfer rather than empty gap closure.
        if let Some(KinematicMate::Revolute { angle_deg, .. }) = out.assembly.mates.first_mut() {
            *angle_deg = 6.0;
        }
        let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
        let posed = out.assembly.posed_positions();

        // Only Part 0 (Top Drive Gear) is kinematically rotated with a physically safe C² ramp
        // (<= 6°/ps² keeps peak tooth acceleration load < 6 nN, well below diamond flexure).
        let omega_rad_ps = TAU / 48.0; // 7.5°/ps (~380 m/s smooth nanomechanical speed)
        let mut drives = md_drives_from_assembly_mates(&out.assembly, omega_rad_ps, 0.0);
        if let Some(d0) = drives.first_mut()
            && let eutactic_phys::MdDriveKind::KinematicRotate { ramp_ps, .. } = &mut d0.kind
        {
            *ramp_ps = 1.5;
        }
        assert_eq!(
            drives.len(),
            1,
            "only the primary driver gear should be actuated"
        );
        assert_eq!(drives[0].part_id, 0);

        let relaxed = eutactic_phys::relax_fire_cpu(
            &topo,
            &posed,
            &eutactic_phys::FireConfig {
                max_steps: 25,
                ..eutactic_phys::FireConfig::default()
            },
        );

        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.75,
            damp_fs: 0.0, // NVE after 300 K velocity init: zero artificial bath drag on rotation
            steps: 2_800, // 2.1 ps (1.5 ps gentle C² ramp + 0.6 ps cruise) -> 10.1° smooth push
            max_frames: 24,
            seed: 0x0090_6EA2,
            thermostat_mask: None,
            drives,
        };
        let res = run_langevin_md_cpu(&topo, &relaxed.positions, None, &cfg);

        let (top_orig, top_dir) = params.top_gear_axis();
        let (front_orig, front_dir) = params.front_gear_axis();
        let top_deg = measure_part_rotation_deg(
            &res.trajectory.frames,
            &topo.part_ids,
            0,
            top_orig.to_array(),
            top_dir.to_array(),
        );
        let front_deg = measure_part_rotation_deg(
            &res.trajectory.frames,
            &topo.part_ids,
            1,
            front_orig.to_array(),
            front_dir.to_array(),
        );
        let front_drift = measure_part_com_drift_a(&res.trajectory.frames, &topo.part_ids, 1);

        // Measure BOTH (1) out-of-plane rigid-body tilt of Part 1 and (2) true internal elastic
        // tooth bending (rotation-invariant change in tip-to-COM radius and tip-to-opposite-tip
        // diameter, which vanishes identically for any rigid 3D rotation or tilt).
        let f0 = &res.trajectory.frames[0].positions;
        let fe = &res.trajectory.frames.last().expect("last frame").positions;
        let p1_c: Vec<usize> = out
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.part_id == 1 && a.element == Element::C).then_some(i))
            .collect();
        let com_of = |pos: &[DVec3]| -> DVec3 {
            p1_c.iter().map(|&i| pos[i]).sum::<DVec3>() / (p1_c.len().max(1) as f64)
        };
        let c0 = com_of(f0);
        let ce = com_of(fe);

        // True internal elastic distortion: max change in atom-to-COM distance + chord length between
        // adjacent tooth tips (invariant to any 3D rigid rotation/tilt).
        let mut max_radial_bend = 0.0_f64;
        for &i in &p1_c {
            let d0 = (f0[i] - c0).length();
            let de = (fe[i] - ce).length();
            max_radial_bend = max_radial_bend.max((de - d0).abs());
        }
        // Also compute tooth-to-tooth chord distortion between the 8 tooth tip centroids.
        let d = params.dims();
        let mut tip_groups: [Vec<usize>; 8] = std::array::from_fn(|_| Vec::new());
        for &i in &p1_c {
            let rel = f0[i] - c0;
            if rel.x.hypot(rel.z) >= d.pitch_radius - 2.0 {
                let mut ang = rel.z.atan2(rel.x) - (FRAC_PI_2 + PI / f64::from(d.tooth_count));
                ang = ang.rem_euclid(TAU);
                let bucket = ((ang / (TAU / 8.0)).round() as usize) % 8;
                tip_groups[bucket].push(i);
            }
        }
        let tip_centers = |pos: &[DVec3]| -> [DVec3; 8] {
            std::array::from_fn(|k| {
                let g = &tip_groups[k];
                if g.is_empty() {
                    DVec3::ZERO
                } else {
                    g.iter().map(|&i| pos[i]).sum::<DVec3>() / (g.len() as f64)
                }
            })
        };
        let tc0 = tip_centers(f0);
        let tce = tip_centers(fe);
        let mut max_chord_bend = 0.0_f64;
        for a in 0..8 {
            for b in (a + 1)..8 {
                if !tip_groups[a].is_empty() && !tip_groups[b].is_empty() {
                    let l0 = (tc0[a] - tc0[b]).length();
                    let le = (tce[a] - tce[b]).length();
                    max_chord_bend = max_chord_bend.max((le - l0).abs());
                }
            }
        }
        let q_fit = DQuat::from_rotation_y(front_deg.to_radians());
        let max_y_axis_residual = p1_c
            .iter()
            .map(|&i| (fe[i] - (ce + q_fit * (f0[i] - c0))).length())
            .fold(0.0_f64, f64::max);

        eprintln!(
            "90° Rigid-Tooth Full-Atom MD ({} atoms): driver={top_deg:.2}°, follower={front_deg:.2}°, drift={front_drift:.2} Å, radial_bend={max_radial_bend:.2} Å, chord_bend={max_chord_bend:.2} Å, y_axis_res={max_y_axis_residual:.2} Å, T={:.1} K",
            out.assembly.atoms.len(),
            res.mean_temperature_k
        );

        assert!(
            (top_deg - 10.125).abs() < 1.0,
            "driver gear should rotate ~10.1°, got {top_deg:.2}°"
        );
        assert!(
            front_deg > 2.5,
            "unconstrained follower gear must spin via real interatomic tooth contact (got {front_deg:.2}° for driver {top_deg:.2}°, drift={front_drift:.2} Å, chord_bend={max_chord_bend:.2} Å, T={:.1} K)",
            res.mean_temperature_k
        );
        assert!(
            max_chord_bend < 2.2,
            "4-bilayer diamondoid gear teeth must stay rigid under gentle C² acceleration (got max_chord_bend={max_chord_bend:.2} Å, radial_bend={max_radial_bend:.2} Å)"
        );
        assert!(
            front_drift < 2.2,
            "follower gear must stay seated on its continuous CNT + thrust-cap bearing (drift={front_drift:.2} Å)"
        );
    }
}

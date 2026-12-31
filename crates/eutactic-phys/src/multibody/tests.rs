use super::drives::solve_exact_velocity_servo;
use super::*;
use crate::steric_bridge::AMU_TO_KG;
use crate::stiffness::ModalPartBasis;
use eutactic_core::{Atom, Element, Hybridization, KinematicMate, PartMeta};
use glam::DMat3;

/// Builds a lightweight synthetic 6-part planetary assembly for analytical physics verification.
fn synthetic_planetary_assembly() -> Assembly {
    let mut asm = Assembly::new("Synthetic Planetary Test");
    let names = [
        "Ring Housing",
        "Sun Gear",
        "Planet 1",
        "Planet 2",
        "Planet 3",
        "Output Carrier",
    ];
    let mut sid = 1u32;
    for (pid, name) in names.iter().enumerate() {
        asm.parts.push(PartMeta {
            id: pid as u16,
            name: (*name).to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: pid == 0,
        });
    }
    // Populate symmetric rings of carbon atoms around each part's axis so inertias are realistic.
    let mut add_ring = |pid: u16, cx: f64, cy: f64, radius: f64, count: usize| {
        for i in 0..count {
            let th = TAU * (i as f64) / (count as f64);
            let pos = [cx + radius * th.cos(), cy + radius * th.sin(), 0.0];
            asm.atoms
                .push(Atom::new(pos, Element::C, Hybridization::Sp3, pid, sid));
            sid += 1;
        }
    };
    add_ring(0, 0.0, 0.0, 32.0, 48); // Ring
    add_ring(1, 0.0, 0.0, 10.0, 36); // Sun
    for p in 0..3 {
        let ang = TAU * (p as f64) / 3.0;
        add_ring((2 + p) as u16, 20.0 * ang.cos(), 20.0 * ang.sin(), 10.0, 36);
    }
    add_ring(5, 0.0, 0.0, 20.0, 48); // Carrier
    asm
}

fn planetary_spec(temp_k: f64, drag: f64, torque_nm: f64) -> MachineSpec {
    // Z_s = 12, Z_p = 12, Z_r = 36 -> exact Willis ratio omega_carrier / omega_sun = 12 / (12 + 36) = 0.25!
    let mut joints = vec![
        MachineJointSpec::RevoluteBearing {
            name: "Sun Shaft".to_string(),
            part_id: 1,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 8.0,
            pmf_harmonics: 12,
            radial_stiffness_npm: 240.0,
            drag_coeff_nms_rad: drag,
            q_init_rad: 0.0,
            v_init_rad_s: if torque_nm == 0.0 { 4.0e10 } else { 0.0 },
        },
        MachineJointSpec::RevoluteBearing {
            name: "Output Carrier".to_string(),
            part_id: 5,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 10.0,
            pmf_harmonics: 6,
            radial_stiffness_npm: 320.0,
            drag_coeff_nms_rad: drag,
            q_init_rad: 0.0,
            v_init_rad_s: if torque_nm == 0.0 { 1.0e10 } else { 0.0 },
        },
    ];
    // Planet joints 2, 3, 4 parented to Carrier (joint 1).
    for p in 0..3 {
        let ang = TAU * (p as f64) / 3.0;
        joints.push(MachineJointSpec::RevoluteBearing {
            name: format!("Planet {}", p + 1),
            part_id: (2 + p) as u16,
            parent_joint: Some(1),
            axis_origin_a: [20.0 * ang.cos(), 20.0 * ang.sin(), 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 4.0,
            pmf_harmonics: 12,
            radial_stiffness_npm: 220.0,
            drag_coeff_nms_rad: drag,
            q_init_rad: 0.0,
            v_init_rad_s: if torque_nm == 0.0 { -3.0e10 } else { 0.0 },
        });
    }
    // Sun-Planet and Ring-Planet compliant gear meshes.
    for p in 0..3 {
        let pj = 2 + p;
        joints.push(MachineJointSpec::GearMesh {
            name: format!("Sun-Planet {} Mesh", p + 1),
            driving_joint: Some(0),
            driven_joint: pj,
            carrier_joint: Some(1),
            ratio: -1.0, // -Z_s / Z_p = -12 / 12
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: 4.0e-17,
            backlash_rad: 0.0,
            mesh_damping_nms_rad: drag * 0.25,
            contact_profile: None,
        });
        joints.push(MachineJointSpec::GearMesh {
            name: format!("Ring-Planet {} Mesh", p + 1),
            driving_joint: None, // Fixed ring
            driven_joint: pj,
            carrier_joint: Some(1),
            ratio: 3.0, // +Z_r / Z_p = +36 / 12
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: 4.0e-17,
            backlash_rad: 0.0,
            mesh_damping_nms_rad: drag * 0.25,
            contact_profile: None,
        });
    }

    let drives = if torque_nm != 0.0 {
        vec![MachineDriveSpec::ConstantTorque {
            name: "Sun Input Torque".to_string(),
            target_joint: 0,
            effort_si: torque_nm,
        }]
    } else {
        Vec::new()
    };

    MachineSpec {
        name: "Planetary 4:1 Test".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: temp_k,
        dt_fs: 5.0,
        seed: 42,
        joints,
        drives,
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    }
}

#[test]
fn planetary_gearbox_conserves_energy_and_reproduces_exact_willis_ratio() {
    let asm = synthetic_planetary_assembly();
    // 1. Pure NVE conservative check: First-Law residual must be << 1e-3!
    let mut nve = MultibodySimulation::new(&asm, planetary_spec(0.0, 0.0, 0.0)).expect("sim");
    nve.step_n(4_000).expect("nve step");
    let tel_nve = nve.telemetry();
    assert!(
        tel_nve.first_law_residual < 1.0e-4,
        "expected NVE First-Law residual < 1e-4, got {:.3e}",
        tel_nve.first_law_residual
    );

    // 2. Driven 300 K BAOAB planetary reduction check: Sun torque drives Carrier at exact 1/4 ratio!
    let mut driven =
        MultibodySimulation::new(&asm, planetary_spec(300.0, 2.0e-30, 8.0e-19)).expect("sim");
    driven.step_n(6_000).expect("driven step");
    let tel = driven.telemetry();
    let q_sun = driven.joint_position(0).expect("sun");
    let q_carrier = driven.joint_position(1).expect("carrier");
    let q_planet = driven.joint_position(2).expect("planet");
    assert!(q_sun > 0.5, "sun should rotate forward, got {q_sun:.3} rad");
    let ratio = q_carrier / q_sun;
    assert!(
        (ratio - 0.25).abs() < 0.02,
        "expected exact 1/4 planetary reduction ratio, got {ratio:.4} (sun={q_sun:.3}, carrier={q_carrier:.3})"
    );
    let p_ratio = q_planet / q_sun;
    assert!(
        (p_ratio + 0.75).abs() < 0.03,
        "expected planet spin ratio -0.75, got {p_ratio:.4}"
    );
    assert!(
        tel.first_law_residual < 1.0e-3,
        "expected driven 300 K First-Law residual < 1e-3, got {:.3e}",
        tel.first_law_residual
    );
}

#[test]
fn baoab_thermal_flexure_matches_analytical_equipartition_jitter() {
    let mut asm = Assembly::new("Flexure Equipartition Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Tip Mass".to_string(),
        material_summary: "Cubic diamond".to_string(),
        visible: true,
        frozen: false,
    });
    for i in 0..40 {
        asm.atoms.push(Atom::new(
            [i as f64 * 0.2, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            i + 1,
        ));
    }

    let k_npm = 40.0; // N/m -> analytical sigma = sqrt(k_B * 300 / 40) = 10.18 pm
    let spec = MachineSpec {
        name: "Equipartition Oscillator".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 300.0,
        dt_fs: 10.0,
        seed: 99,
        joints: vec![MachineJointSpec::CompliantFlexure {
            name: "Blade Flexure".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 1.0, 0.0],
            is_rotational: false,
            stiffness_si: k_npm,
            cubic_stiffness_si: 0.0,
            drag_coeff_si: 8.0e-13,
            q_init: 0.0,
            v_init: 0.0,
            calibration_source: ComplianceCalibrationSource::HandTyped,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    // Equilibrate then sample variance over 40,000 steps.
    sim.step_n(4_000).expect("equilibrate");
    let mut q2_sum = 0.0;
    let samples = 40_000usize;
    for _ in 0..samples {
        sim.step_n(1).expect("sample");
        let q = sim.joint_position(0).expect("q");
        q2_sum += q * q;
    }
    let rms_pm = (q2_sum / (samples as f64)).sqrt() * 1.0e12;
    let expected_pm = (BOLTZMANN_J_PER_K * 300.0 / k_npm).sqrt() * 1.0e12;
    let rel_err = (rms_pm - expected_pm).abs() / expected_pm;
    assert!(
        rel_err < 0.12,
        "BAOAB thermal jitter {rms_pm:.2} pm drifted from analytical equipartition {expected_pm:.2} pm (rel_err={rel_err:.3})"
    );
    assert!(
        sim.telemetry().first_law_residual < 1.0e-3,
        "expected thermal flexure First-Law residual < 1e-3, got {:.3e}",
        sim.telemetry().first_law_residual
    );
}

#[test]
fn hard_stop_and_helical_screw_transforms_are_physically_exact() {
    let mut asm = Assembly::new("Helical Screw Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Lead Screw".to_string(),
        material_summary: "Cubic diamond".to_string(),
        visible: true,
        frozen: false,
    });
    for i in 0..24 {
        let th = TAU * (i as f64) / 24.0;
        asm.atoms.push(Atom::new(
            [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            i + 1,
        ));
    }

    let spec = MachineSpec {
        name: "Screw + HardStop".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 2.0,
        seed: 7,
        joints: vec![
            MachineJointSpec::HelicalScrew {
                name: "Diamond Screw".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pitch_a_per_rev: 6.0,
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 8.0e10,
            },
            MachineJointSpec::HardStop {
                name: "Upper Travel Stop".to_string(),
                target_joint: 0,
                min_q: -0.5,
                max_q: 0.5,
                wall_stiffness_si: 5.0e-17,
                cubic_wall_si: 1.0e-16,
            },
        ],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(4_000).expect("bounce");
    let q = sim.joint_position(0).expect("q");
    assert!(
        q.abs() < 0.75,
        "HardStop failed to contain travel: q={q:.3} rad"
    );
    let tfs = sim.compute_part_rigid_transforms();
    let expected_z = (q / TAU) * 6.0;
    assert!(
        (tfs[0].translation.z - expected_z).abs() < 1.0e-9,
        "Helical axial translation mismatch"
    );
    assert!(
        sim.telemetry().first_law_residual < 5.0e-4,
        "HardStop bounce broke energy conservation: {:.3e}",
        sim.telemetry().first_law_residual
    );
}

#[test]
fn interactive_joint_drive_and_pmf_mutators_preserve_energy_accounting() {
    let mut asm = Assembly::new("Interactive Joint Setup Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Rotor".to_string(),
        material_summary: "CNT".to_string(),
        visible: true,
        frozen: false,
    });
    for i in 0..24 {
        let th = TAU * (i as f64) / 24.0;
        asm.atoms.push(Atom::new(
            [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
            Element::C,
            Hybridization::Sp2,
            0,
            i + 1,
        ));
    }
    let spec = MachineSpec {
        name: "Rotor Test".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 5.0,
        seed: 42,
        joints: vec![MachineJointSpec::RevoluteBearing {
            name: "Rotor Bearing".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 10.0,
            pmf_harmonics: 6,
            radial_stiffness_npm: 250.0,
            drag_coeff_nms_rad: 0.0,
            q_init_rad: 0.3,
            v_init_rad_s: 0.0,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    assert!(!sim.is_joint_driven(0));
    assert!(sim.set_joint_pmf_amplitude(0, 28.0));
    assert!((sim.joint_pmf_amplitude_mev(0).expect("pmf") - 28.0).abs() < 1e-9);
    sim.step_n(200).expect("step after pmf change");
    assert!(
        sim.telemetry().first_law_residual < 1.0e-3,
        "PMF update broke First-Law residual: {:.3e}",
        sim.telemetry().first_law_residual
    );

    assert!(sim.set_joint_driven(0, true));
    assert!(sim.is_joint_driven(0));
    let (v0, unit) = sim.joint_drive_target_si(0).expect("drive target");
    assert_eq!(unit, "rad/s");
    assert!(sim.scale_joint_drive_target(0, 2.0));
    let (v1, _) = sim.joint_drive_target_si(0).expect("scaled target");
    assert!((v1 - v0 * 2.0).abs() < 1e-3);
    sim.step_n(200).expect("step driven");
    assert!(sim.set_joint_driven(0, false));
    assert!(!sim.is_joint_driven(0));
}

#[test]
fn sync_from_assembly_mates_updates_joint_and_preserves_first_law() {
    let mut asm = Assembly::new("Scrub Sync Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Wheel".to_string(),
        material_summary: "C".to_string(),
        visible: true,
        frozen: false,
    });
    for i in 0..24 {
        let th = TAU * (i as f64) / 24.0;
        asm.atoms.push(Atom::new(
            [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
            Element::C,
            Hybridization::Sp2,
            0,
            i + 1,
        ));
    }
    asm.mates.push(KinematicMate::Revolute {
        name: "Wheel rotation".to_string(),
        part_id: 0,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: 0.0,
        max_deg: 360.0,
    });
    let spec = MachineSpec {
        name: "Wheel Sim".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 5.0,
        seed: 7,
        joints: vec![MachineJointSpec::RevoluteBearing {
            name: "Wheel Bearing".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 0.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 15.0,
            pmf_harmonics: 6,
            radial_stiffness_npm: 250.0,
            drag_coeff_nms_rad: 0.0,
            q_init_rad: 0.0,
            v_init_rad_s: 1.0e8,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(100).expect("initial rollout");

    // Scrub the wheel mate to 72° while spinning and sync into the multibody sim.
    asm.set_mate_scalar(0, 72.0);
    assert!(sim.sync_from_assembly_mates(&asm));
    assert!(
        (sim.joint_position(0).expect("q") - 72.0_f64.to_radians()).abs() < 1e-12,
        "joint position did not match scrubbed mate angle"
    );
    assert!(
        sim.joint_velocity(0).expect("v").abs() < 1e-12,
        "scrubbing should zero instantaneous momentum"
    );
    assert!(
        sim.telemetry().first_law_residual < 1e-6,
        "sync_from_assembly_mates broke First-Law residual: {:.3e}",
        sim.telemetry().first_law_residual
    );

    // Resuming playback after scrubbing must maintain exact First-Law conservation.
    sim.step_n(200).expect("resume rollout");
    assert!(
        sim.telemetry().first_law_residual < 1e-3,
        "post-scrub rollout broke First-Law residual: {:.3e}",
        sim.telemetry().first_law_residual
    );

    // Exercise interactive drive waveform cycling, harmonic frequency tuning, and hard-stop toggle.
    assert_eq!(
        sim.cycle_joint_drive_kind(0),
        Some(JointDriveKind::HarmonicOscillator)
    );
    assert!(sim.set_joint_harmonic_freq_ghz(0, 15.0));
    let freq = sim.joint_harmonic_freq_ghz(0).expect("harmonic freq");
    assert!((freq - 15.0).abs() < 1.0e-9, "unexpected freq {freq}");
    assert!(sim.toggle_joint_hard_stop(0));
    let (lo0, hi0) = sim.joint_hard_stop_bounds(0).expect("hard stop active");
    assert!(hi0 > lo0);
    assert!(sim.scale_joint_hard_stop_span(0, 0.5));
    let (lo1, hi1) = sim.joint_hard_stop_bounds(0).expect("scaled hard stop");
    assert!((hi1 - lo1) < (hi0 - lo0));
    assert!(!sim.toggle_joint_hard_stop(0));
    assert!(sim.joint_hard_stop_bounds(0).is_none());
    assert!(
        sim.telemetry().first_law_residual < 1e-3,
        "interactive drive/stop edits broke First-Law residual: {:.3e}",
        sim.telemetry().first_law_residual
    );
}

#[test]
fn gear_mesh_contact_audit_detects_phantom_gap_and_auto_calibrates_from_atoms() {
    // Two simple pin gears with centers 20 Å apart along +X:
    //   Part 0 (driver) has 1 tooth at (10, 0, 0) (radius 10 Å around (0, 0, 0)).
    //   Part 1 (driven) has 2 valley-bounding teeth at ±25° around (-10, 0, 0) relative to (20, 0, 0),
    //   so there is ~10° of open backlash on each side before real 2.75 Å vdW flank contact.
    let mut asm = Assembly::new("Synthetic Backlash Pin Gears");
    let mut sid = 1u32;
    asm.atoms.push(Atom::new(
        [10.0, 0.0, 0.0],
        Element::C,
        Hybridization::Sp3,
        0,
        sid,
    ));
    sid += 1;
    asm.atoms.push(Atom::new(
        [0.0, 0.0, 0.0],
        Element::C,
        Hybridization::Sp3,
        0,
        sid,
    ));
    sid += 1;
    for sign in [-1.0_f64, 1.0_f64] {
        let ang = sign * 25.0_f64.to_radians();
        asm.atoms.push(Atom::new(
            [20.0 - 10.0 * ang.cos(), 10.0 * ang.sin(), 0.0],
            Element::C,
            Hybridization::Sp3,
            1,
            sid,
        ));
        sid += 1;
    }
    asm.parts.push(PartMeta {
        id: 0,
        name: "Driver Pin Gear".to_string(),
        material_summary: "Carbon".to_string(),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Driven Pin Gear".to_string(),
        material_summary: "Carbon".to_string(),
        visible: true,
        frozen: false,
    });

    let mut spec = MachineSpec {
        name: "Phantom Gap Test".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 10.0,
        seed: 7,
        joints: vec![
            MachineJointSpec::RevoluteBearing {
                name: "Driver".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            MachineJointSpec::RevoluteBearing {
                name: "Driven".to_string(),
                part_id: 1,
                parent_joint: None,
                axis_origin_a: [20.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            MachineJointSpec::GearMesh {
                name: "Pin Mesh".to_string(),
                driving_joint: Some(0),
                driven_joint: 1,
                carrier_joint: None,
                ratio: -1.0,
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: 1.0e-17,
                backlash_rad: 0.02, // Deliberately tiny magic number -> phantom gap!
                mesh_damping_nms_rad: 0.0,
                contact_profile: None,
            },
        ],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let before = audit_gear_mesh_contacts(&asm, &spec);
    assert_eq!(before.len(), 1);
    assert!(
        matches!(before[0].status, GearMeshContactStatus::PhantomGap { .. }),
        "expected PhantomGap for tiny hardcoded backlash, got {:?}",
        before[0]
    );

    let after = spec.calibrate_gear_meshes(&asm);
    assert_eq!(after.len(), 1);
    assert_eq!(
        after[0].status,
        GearMeshContactStatus::Calibrated,
        "auto-calibrated mesh must engage cleanly at real vdW contact: {:?}",
        after[0]
    );
    assert!(
        after[0].configured_backlash_rad.to_degrees() > 14.0,
        "expected physical backlash > 14°, got {:.2}°",
        after[0].configured_backlash_rad.to_degrees()
    );
}

#[test]
fn contact_profile_preserves_first_law_energy_with_non_involute_ripple() {
    let mut asm = Assembly::new("Non-Involute Ripple Energy Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Driver".to_string(),
        material_summary: "Cubic diamond".to_string(),
        frozen: false,
        visible: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Driven".to_string(),
        material_summary: "Cubic diamond".to_string(),
        frozen: false,
        visible: true,
    });
    for k in 0..8u32 {
        let a = TAU * (f64::from(k)) / 8.0;
        asm.atoms.push(Atom::new(
            [10.0 * a.cos(), 10.0 * a.sin(), 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            2 * k + 1,
        ));
        asm.atoms.push(Atom::new(
            [25.0 + 10.0 * a.cos(), 10.0 * a.sin(), 0.0],
            Element::C,
            Hybridization::Sp3,
            1,
            2 * k + 2,
        ));
    }

    // Build a strongly rippled non-involute contact profile (`±2.5°` variation over 8 teeth).
    let n = 144;
    let samples: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let phi = TAU * (i as f64) / (n as f64);
            let ripple = 2.5_f64.to_radians() * (8.0 * phi).sin();
            [
                (-10.0_f64.to_radians() + ripple),
                10.0_f64.to_radians() - ripple,
            ]
        })
        .collect();
    let profile = GearMeshContactProfile {
        period_rad: TAU,
        samples,
    };
    assert!(profile.ripple_deg() > 4.5);

    let spec = MachineSpec {
        name: "Rippled NVE Gear Test".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 0.5,
        seed: 42,
        joints: vec![
            MachineJointSpec::RevoluteBearing {
                name: "Driver".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 4.0e10,
            },
            MachineJointSpec::RevoluteBearing {
                name: "Driven".to_string(),
                part_id: 1,
                parent_joint: None,
                axis_origin_a: [25.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: -10.5_f64.to_radians(),
                v_init_rad_s: 3.5e10,
            },
            MachineJointSpec::GearMesh {
                name: "Rippled Mesh".to_string(),
                driving_joint: Some(0),
                driven_joint: 1,
                carrier_joint: None,
                ratio: 1.0,
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: 2.0e-17,
                backlash_rad: 20.0_f64.to_radians(),
                mesh_damping_nms_rad: 0.0,
                contact_profile: Some(profile),
            },
        ],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(2_000).expect("step");
    let tel = sim.telemetry();
    assert!(
        tel.first_law_residual < 1.0e-4,
        "C1 periodic contact_profile must conserve NVE energy strictly (residual={:.3e})",
        tel.first_law_residual
    );
}

#[test]
fn atomic_contact_conserves_first_law_nve_energy_across_revolute_and_prismatic_collisions() {
    // Two rigid multi-atom clusters: Part 0 slides linearly along +X (`PrismaticSlide`) and
    // strikes an eccentric arm on Part 1 (`RevoluteBearing` about Z) — ZERO GearMesh or
    // HardStop constraints! Momentum transfers purely via shifted-force LJ/Pauli atoms.
    let mut asm = Assembly::new("Atomic Impact NVE Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Slider Striker".to_string(),
        material_summary: "H-terminated diamond".to_string(),
        frozen: false,
        visible: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Pivoting Cam Arm".to_string(),
        material_summary: "H-terminated diamond".to_string(),
        frozen: false,
        visible: true,
    });
    let mut sid = 1u32;
    for iz in -1..=1 {
        for iy in -1..=1 {
            asm.atoms.push(Atom::new(
                [-4.2, 6.0 + f64::from(iy) * 1.6, f64::from(iz) * 1.6],
                Element::H,
                Hybridization::Sp3,
                0,
                sid,
            ));
            sid += 1;
            asm.atoms.push(Atom::new(
                [0.0, 6.0 + f64::from(iy) * 1.6, f64::from(iz) * 1.6],
                Element::H,
                Hybridization::Sp3,
                1,
                sid,
            ));
            sid += 1;
        }
    }
    // Add heavy anchor atoms on Part 1 near the pivot so inertia is realistic.
    for k in 0..8 {
        let a = TAU * f64::from(k) / 8.0;
        asm.atoms.push(Atom::new(
            [3.0 * a.cos(), 3.0 * a.sin(), 0.0],
            Element::C,
            Hybridization::Sp3,
            1,
            sid,
        ));
        sid += 1;
    }

    let spec = MachineSpec {
        name: "Atomic Collision NVE".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 0.0,
        dt_fs: 1.0,
        seed: 7,
        joints: vec![
            MachineJointSpec::PrismaticSlide {
                name: "Striker".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_dir: [1.0, 0.0, 0.0],
                pmf_amplitude_mev: 0.0,
                pmf_period_a: 2.5,
                lateral_stiffness_npm: 200.0,
                drag_coeff_ns_m: 0.0,
                q_init_m: 0.0,
                v_init_m_s: 900.0, // 900 m/s (~0.04 eV) nanomechanical striker moving toward +X
                min_m: None,
                max_m: None,
            },
            MachineJointSpec::RevoluteBearing {
                name: "Cam Arm".to_string(),
                part_id: 1,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
        ],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(800).expect("step");
    let tel = sim.telemetry();
    let q_cam = sim.joint_position(1).expect("cam");
    assert!(
        q_cam.abs() > 0.15,
        "pure interatomic Pauli impact must rotate pivoting cam arm, got q_cam={q_cam:.4} rad"
    );
    assert!(
        tel.first_law_residual < 1.0e-4,
        "AtomicContact NVE collision must strictly conserve First-Law energy (residual={:.3e})",
        tel.first_law_residual
    );
}

#[test]
fn atomic_contact_refuses_phantom_torque_across_empty_air() {
    // Two gears placed 5.0 Å apart (too far for physical contact), with a telepathic
    // `GearMesh` declared in the spec. In `AtomicContact` mode, the driven gear MUST stay
    // stationary — proving zero phantom torque across empty vacuum!
    let mut asm = Assembly::new("Phantom Gap Refusal Test");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Driver".to_string(),
        material_summary: "H".to_string(),
        frozen: false,
        visible: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Disconnected Follower".to_string(),
        material_summary: "H".to_string(),
        frozen: false,
        visible: true,
    });
    asm.atoms.push(Atom::new(
        [10.0, 0.0, 0.0],
        Element::H,
        Hybridization::Sp3,
        0,
        1,
    ));
    asm.atoms.push(Atom::new(
        [18.0, 0.0, 0.0], // 8.0 Å away -> beyond 6.5 Å vdW cutoff!
        Element::H,
        Hybridization::Sp3,
        1,
        2,
    ));

    let spec = MachineSpec {
        name: "Disconnected Gear Test".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 0.0,
        dt_fs: 5.0,
        seed: 11,
        joints: vec![
            MachineJointSpec::RevoluteBearing {
                name: "Driver".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 5.0e10,
            },
            MachineJointSpec::RevoluteBearing {
                name: "Follower".to_string(),
                part_id: 1,
                parent_joint: None,
                axis_origin_a: [28.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 0.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 200.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            MachineJointSpec::GearMesh {
                name: "Phantom Mesh".to_string(),
                driving_joint: Some(0),
                driven_joint: 1,
                carrier_joint: None,
                ratio: -1.0,
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: 3.0e-17,
                backlash_rad: 0.0,
                mesh_damping_nms_rad: 0.0,
                contact_profile: None,
            },
        ],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(400).expect("step");
    let q_drv = sim.joint_position(0).expect("drv");
    let q_fol = sim.joint_position(1).expect("fol");
    assert!(q_drv > 0.05, "driver should rotate");
    assert!(
        q_fol.abs() < 1.0e-6,
        "AtomicContact must NOT teleport torque across 8 Å empty air (q_fol={q_fol:.4} rad)"
    );
}

#[test]
fn free_rigid_body_asymmetric_nve_conserves_energy_below_1e6_over_10k_steps() {
    // Construct a genuinely asymmetric 3D rigid cluster (I1 != I2 != I3, tilted off world axes
    // so all off-diagonal inertia entries Ixy, Ixz, Iyz are non-zero!).
    let mut asm = Assembly::new("Asymmetric Tumbling Top");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Asymmetric Body".to_string(),
        material_summary: "C/Si".to_string(),
        frozen: false,
        visible: true,
    });
    let pts = [
        ([3.2, 0.7, -0.4], Element::Si),
        ([-2.8, -0.5, 0.9], Element::Si),
        ([0.4, 1.9, 0.6], Element::C),
        ([-0.6, -1.7, -0.3], Element::C),
        ([0.8, 0.3, 1.3], Element::C),
        ([-0.3, 0.2, -1.1], Element::C),
    ];
    for (idx, (p, el)) in pts.iter().enumerate() {
        asm.atoms
            .push(Atom::new(*p, *el, Hybridization::Sp3, 0, (idx + 1) as u32));
    }

    // Verify exact Jacobi eigendecomposition: R * diag(I_1, I_2, I_3) * R^T == I_cm.
    let inertias = compute_part_inertias(&asm);
    let (i_prin, q_prin) = inertias[0].principal_axes();
    assert!(
        (i_prin.x - i_prin.y).abs() / i_prin.x.max(i_prin.y) > 0.15
            && (i_prin.y - i_prin.z).abs() / i_prin.y.max(i_prin.z) > 0.15
            && (i_prin.x - i_prin.z).abs() / i_prin.x.max(i_prin.z) > 0.15,
        "body must be genuinely asymmetric (I_prin={i_prin:?})"
    );
    let r_mat = DMat3::from_quat(q_prin);
    let diag = DMat3::from_diagonal(i_prin);
    let recon = r_mat * diag * r_mat.transpose();
    let [ixx, iyy, izz, ixy, ixz, iyz] = inertias[0].inertia_cm_kg_m2;
    let orig = DMat3::from_cols(
        DVec3::new(ixx, ixy, ixz),
        DVec3::new(ixy, iyy, iyz),
        DVec3::new(ixz, iyz, izz),
    );
    let scale = (ixx + iyy + izz).max(1.0e-44);
    let max_err = (recon.x_axis - orig.x_axis)
        .abs()
        .max((recon.y_axis - orig.y_axis).abs())
        .max((recon.z_axis - orig.z_axis).abs())
        .max_element();
    assert!(
        max_err / scale < 1.0e-13,
        "Jacobi inertia eigendecomposition mismatch: {:.3e}",
        max_err / scale
    );

    let spec = MachineSpec {
        name: "Asymmetric NVE Top".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 0.0,
        dt_fs: 5.0,
        seed: 42,
        joints: vec![MachineJointSpec::FreeRigidBody {
            name: "Asymmetric Body".to_string(),
            part_id: 0,
            reference_origin_a: [0.0, 0.0, 0.0],
            reference_axis: [0.0, 0.0, 1.0],
            drag_linear_ns_m: 0.0,
            drag_rotational_nms_rad: 0.0,
            pos_init_a: [0.0, 0.0, 0.0],
            vel_init_m_s: [120.0, -85.0, 40.0],
            omega_init_rad_s: [4.0e10, 9.5e10, 6.2e10],
            drive_is_linear: false,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    let l0 = sim.free_body_world_ang_mom(0).expect("l0");
    let ke0 = sim.kinetic_energy_j();
    sim.step_n(10_000).expect("10k NVE steps");
    let l1 = sim.free_body_world_ang_mom(0).expect("l1");
    let ke1 = sim.kinetic_energy_j();
    let tel = sim.telemetry();

    let l_err = (l1 - l0).length() / l0.length().max(1.0e-40);
    let ke_err = (ke1 - ke0).abs() / ke0.max(1.0e-40);
    assert!(
        l_err < 1.0e-12,
        "DLM free rotation must conserve world angular momentum to machine precision: l_err={l_err:.3e}"
    );
    assert!(
        ke_err < 1.0e-6 && tel.first_law_residual < 1.0e-6,
        "asymmetric torque-free rigid body NVE drift must be < 1e-6 over 10,000 steps: ke_err={ke_err:.3e}, residual={:.3e}",
        tel.first_law_residual
    );
    assert!(tel.has_free_6dof);
    assert!(tel.joints[0].is_free_6dof);
}

#[test]
fn free_rigid_body_thermal_equipartition_matches_3kbt() {
    let mut asm = Assembly::new("Thermal 6-DOF Body");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Body".to_string(),
        material_summary: "C".to_string(),
        frozen: false,
        visible: true,
    });
    for (idx, p) in [
        [1.5, 0.0, 0.0],
        [-1.5, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 2.5],
        [0.0, 0.0, -2.5],
    ]
    .iter()
    .enumerate()
    {
        asm.atoms.push(Atom::new(
            *p,
            Element::C,
            Hybridization::Sp3,
            0,
            (idx + 1) as u32,
        ));
    }

    let spec = MachineSpec {
        name: "Thermal 6-DOF".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 10.0,
        seed: 99,
        joints: vec![MachineJointSpec::FreeRigidBody {
            name: "Thermal Body".to_string(),
            part_id: 0,
            reference_origin_a: [0.0, 0.0, 0.0],
            reference_axis: [0.0, 0.0, 1.0],
            drag_linear_ns_m: 1.0e-12,
            drag_rotational_nms_rad: 5.0e-31,
            pos_init_a: [0.0, 0.0, 0.0],
            vel_init_m_s: [0.0, 0.0, 0.0],
            omega_init_rad_s: [0.0, 0.0, 0.0],
            drive_is_linear: false,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(500).expect("burn-in");
    let mut sum_t = 0.0;
    let samples = 1500usize;
    for _ in 0..samples {
        sim.step_n(2).expect("sample");
        sum_t += sim.telemetry().instantaneous_temp_k;
    }
    let mean_t = sum_t / (samples as f64);
    let tel = sim.telemetry();
    assert!(
        (mean_t - 300.0).abs() < 40.0,
        "6-DOF Langevin equipartition must match 300 K (3 k_B T), got {mean_t:.1} K"
    );
    assert!(
        tel.first_law_residual < 1.0e-5,
        "6-DOF Langevin bath heat accounting must conserve First Law: {:.3e}",
        tel.first_law_residual
    );
}

#[test]
fn modal_elastic_nve_conserves_first_law_and_deflects_under_atomic_contact() {
    use eutactic_core::{Atom, Element, Hybridization, PartMeta};

    let mut asm = Assembly::new("modal-contact-nve");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Striker".to_string(),
        material_summary: "H".to_string(),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Elastic Wall".to_string(),
        material_summary: "C".to_string(),
        visible: true,
        frozen: true,
    });
    asm.atoms.push(Atom::new(
        [0.0, 0.0, 0.0],
        Element::H,
        Hybridization::Terminal,
        0,
        1,
    ));
    asm.atoms.push(Atom::new(
        [3.2, 0.0, 0.0],
        Element::C,
        Hybridization::Sp3,
        1,
        2,
    ));
    asm.atoms.push(Atom::new(
        [4.7, 0.0, 0.0],
        Element::C,
        Hybridization::Sp3,
        1,
        3,
    ));

    // Attach a compliant +X covalent bending mode to the front atom of Part 1.
    let m_c = Element::C.mass_amu() * AMU_TO_KG;
    let k_mode = 18.0; // N/m
    let basis = ModalPartBasis {
        part_id: 1,
        part_name: "Elastic Wall".to_string(),
        calibration_source: ComplianceCalibrationSource::CalibratedUff,
        modes: vec![crate::stiffness::ElasticMode {
            label: "Mode 1 (Cantilever X)".to_string(),
            shape: vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            modal_mass_kg: m_c,
            modal_stiffness_npm: k_mode,
            freq_ghz: (k_mode / m_c).sqrt() / (TAU * 1.0e9),
            modal_damping_ns_m: 0.0,
        }],
    };

    let spec = MachineSpec {
        name: "Modal Elastic Impact NVE".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 0.0,
        dt_fs: 2.0,
        seed: 42,
        joints: vec![MachineJointSpec::PrismaticSlide {
            name: "Striker Slide".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_dir: [1.0, 0.0, 0.0],
            pmf_amplitude_mev: 0.0,
            pmf_period_a: 2.46,
            lateral_stiffness_npm: 200.0,
            drag_coeff_ns_m: 0.0,
            q_init_m: 0.0,
            v_init_m_s: 900.0,
            min_m: None,
            max_m: None,
        }],
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: vec![basis],
        fluid_zones: Vec::new(),
    };

    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    let mut peak_defl_pm = 0.0_f64;
    for _ in 0..400 {
        sim.step_n(1).expect("step");
        peak_defl_pm = peak_defl_pm.max(sim.modal_part_peak_deflection_pm(1));
    }
    let tel = sim.telemetry();
    assert!(tel.has_modal_elasticity);
    assert!(
        tel.fidelity_tier_label().contains("Modal"),
        "unexpected tier label: {}",
        tel.fidelity_tier_label()
    );
    assert!(
        peak_defl_pm > 2.0,
        "Pauli collision must elastically deflect the covalent modal wall (> 2 pm), got {peak_defl_pm:.2} pm"
    );
    assert!(
        tel.first_law_residual < 1.0e-4,
        "Symplectic modal + atomic contact NVE must conserve First Law < 1e-4, got {:.3e}",
        tel.first_law_residual
    );
}

#[test]
fn modal_elastic_300k_equipartition_matches_half_kbt_per_mode() {
    use eutactic_core::{Atom, Element, Hybridization, PartMeta};

    let mut asm = Assembly::new("modal-thermal-300k");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Elastic Beam".to_string(),
        material_summary: "C".to_string(),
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
    let m_c = Element::C.mass_amu() * AMU_TO_KG;
    let k_mode = 25.0; // N/m -> sigma_u = sqrt(k_B * 300 / 25) = 12.87 pm
    let basis = ModalPartBasis {
        part_id: 0,
        part_name: "Elastic Beam".to_string(),
        calibration_source: ComplianceCalibrationSource::CalibratedUff,
        modes: vec![crate::stiffness::ElasticMode {
            label: "Mode 1".to_string(),
            shape: vec![[0.0, 1.0, 0.0]],
            modal_mass_kg: m_c,
            modal_stiffness_npm: k_mode,
            freq_ghz: (k_mode / m_c).sqrt() / (TAU * 1.0e9),
            modal_damping_ns_m: 0.08 * (k_mode * m_c).sqrt(),
        }],
    };
    let spec = MachineSpec {
        name: "Modal Thermal".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 300.0,
        dt_fs: 5.0,
        seed: 77,
        joints: Vec::new(),
        drives: Vec::new(),
        stewart_binding: None,
        modal_parts: vec![basis],
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(1_000).expect("burn-in");
    let mut u2_sum = 0.0;
    let samples = 8_000usize;
    for _ in 0..samples {
        sim.step_n(2).expect("sample");
        let u = sim.modal_amplitude_m(0, 0).expect("u0");
        u2_sum += u * u;
    }
    let measured_pot_j = 0.5 * k_mode * (u2_sum / (samples as f64));
    let expected_half_kbt = 0.5 * BOLTZMANN_J_PER_K * 300.0;
    let rel_err = (measured_pot_j - expected_half_kbt).abs() / expected_half_kbt;
    let tel = sim.telemetry();
    assert!(
        rel_err < 0.15,
        "Modal 300 K potential equipartition mismatch: got {:.3e} J vs {:.3e} J (err {:.1}%)",
        measured_pot_j,
        expected_half_kbt,
        rel_err * 100.0
    );
    assert!(
        tel.first_law_residual < 1.0e-5,
        "Modal Langevin bath heat must conserve First Law < 1e-5, got {:.3e}",
        tel.first_law_residual
    );
}

#[test]
fn tight_conformal_bearing_auto_sizes_servo_and_normalizes_parallel_damping() {
    // Construct a tight conformal S/N heteroatomic sleeve bearing (inner ring at R=10.5 Å
    // with 12 Sulfur lobes + C backbone, outer ring at R=13.15 Å with 16 Nitrogen sites)
    // producing ~100+ simultaneous repulsive pairs and > 2 nN·nm corrugation torque.
    let mut asm = Assembly::new("Tight Conformal Bearing");
    asm.parts.push(PartMeta {
        id: 0,
        name: "Inner Ring".to_string(),
        material_summary: "C/S".to_string(),
        visible: true,
        frozen: false,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Outer Ring".to_string(),
        material_summary: "C/N".to_string(),
        visible: true,
        frozen: true,
    });
    let mut sid = 1u32;
    for &z in &[-3.6_f64, -1.2, 1.2, 3.6] {
        for k in 0..34 {
            let th = std::f64::consts::TAU * (k as f64) / 34.0;
            let r = if k % 2 == 0 { 11.20 } else { 10.60 };
            let el = if k % 2 == 0 { Element::S } else { Element::C };
            asm.atoms.push(Atom::new(
                [(r + 0.12) * th.cos(), (r - 0.12) * th.sin(), z],
                el,
                Hybridization::Sp3,
                0,
                sid,
            ));
            sid += 1;
        }
        for k in 0..46 {
            let th = std::f64::consts::TAU * (k as f64) / 46.0;
            let r = if k % 2 == 0 { 13.85 } else { 14.35 };
            let el = if k % 2 == 0 { Element::N } else { Element::C };
            let mut a = Atom::new(
                [(r + 0.12) * th.cos(), (r - 0.12) * th.sin(), z],
                el,
                Hybridization::Sp3,
                1,
                sid,
            );
            a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
            asm.atoms.push(a);
            sid += 1;
        }
    }
    asm.mates.push(KinematicMate::Revolute {
        name: "Inner Ring Bearing".to_string(),
        part_id: 0,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -180.0,
        max_deg: 180.0,
    });

    let spec = MachineSpec::from_assembly_mates(&asm);
    let init_effort = match &spec.drives[0] {
        MachineDriveSpec::VelocityServo { max_effort_si, .. } => *max_effort_si,
        other => panic!("expected VelocityServo, got {other:?}"),
    };
    assert!(
        init_effort > 2.0e-18,
        "corrugation probe should raise max_effort_si above 2 nN·nm baseline, got {init_effort:.3e}"
    );

    // 1-DOF Atomic Contact with default 1/sqrt(N) damping enabled must spin cleanly.
    let mut sim_1dof = MultibodySimulation::new(&asm, spec.clone()).expect("1dof");
    sim_1dof.step_n(1_500).expect("step 1dof");
    let t1 = sim_1dof.telemetry();
    assert!(
        t1.joints[0].position_si.to_degrees() > 30.0,
        "1-DOF tight bearing stalled: {:.2} deg",
        t1.joints[0].position_si.to_degrees()
    );
    assert!(
        t1.first_law_residual < 1.0e-3,
        "1-DOF First-Law drift too large: {:.3e}",
        t1.first_law_residual
    );

    // Free 6-DOF Atomic Contact with default 1/sqrt(N) damping enabled must also spin cleanly.
    let mut sim_6dof = MultibodySimulation::new(&asm, spec.promote_to_free_6dof()).expect("6dof");
    sim_6dof.step_n(1_500).expect("step 6dof");
    let t6 = sim_6dof.telemetry();
    assert!(
        t6.joints[0].position_si.to_degrees() > 25.0,
        "Free 6-DOF tight bearing stalled: {:.2} deg",
        t6.joints[0].position_si.to_degrees()
    );
    assert!(
        t6.first_law_residual < 1.0e-3,
        "Free 6-DOF First-Law drift too large: {:.3e}",
        t6.first_law_residual
    );

    // Scaling a VelocityServo target must also scale its max_effort_si cap.
    assert!(sim_1dof.scale_joint_drive_target(0, 2.0));
    let scaled_effort = match &sim_1dof.spec.drives[0] {
        MachineDriveSpec::VelocityServo { max_effort_si, .. } => *max_effort_si,
        _ => 0.0,
    };
    assert!(
        (scaled_effort - (init_effort * 2.0).min(5.0e-16)).abs() < 1e-22,
        "expected scaled max_effort_si, got {scaled_effort:.3e} vs init {init_effort:.3e}"
    );
}

#[test]
fn exact_velocity_servo_matches_fine_integration_and_handles_stiff_tau_without_blowup() {
    let inertia = 6.0e-41;
    let target_v = 3.0e10;
    let max_effort = 8.0e-17;
    let kp = 3.2e-27; // tau = 18.75 fs
    let dt_s = 25.0 * FS_TO_S;

    // Compare closed-form solution against 20,000-substep Euler integration across all 3 regimes:
    // purely linear, purely saturated, and saturated-to-linear crossing.
    for &v0 in &[0.0_f64, 1.5e10, 2.5e10, -2.0e10, 6.0e10] {
        let v_exact = solve_exact_velocity_servo(v0, inertia, target_v, kp, max_effort, dt_s);
        let n = 20_000usize;
        let h = dt_s / (n as f64);
        let mut v_num = v0;
        for _ in 0..n {
            let f = (kp * (target_v - v_num)).clamp(-max_effort, max_effort);
            v_num += h * f / inertia;
        }
        let rel = (v_exact - v_num).abs() / target_v.abs();
        assert!(
            rel < 1.0e-4,
            "solve_exact_velocity_servo mismatch for v0={v0:.2e}: exact={v_exact:.6e}, num={v_num:.6e}, rel={rel:.3e}"
        );
    }

    // Arbitrarily stiff servo (`tau = 0.01 fs << dt = 25 fs`) stays finite & exact.
    let kp_stiff = inertia / (0.01 * FS_TO_S);
    let v_stiff = solve_exact_velocity_servo(0.0, inertia, target_v, kp_stiff, max_effort, dt_s);
    assert!(
        v_stiff.is_finite() && (v_stiff - target_v).abs() < 1.0e-3 * target_v,
        "stiff servo must converge cleanly to target_v without overshoot: {v_stiff:.6e}"
    );
}

#[test]
fn idealized_mesh_damping_is_unconditionally_stable_and_second_law_exact() {
    let asm = synthetic_planetary_assembly();
    let mut spec = planetary_spec(0.0, 0.0, 0.0);
    spec.physics_mode = MachinePhysicsMode::IdealizedKinematic;
    spec.dt_fs = 1.0;
    // Inject an extreme viscous mesh damping coefficient (1e6x above explicit Euler CFL)
    // plus an initial velocity mismatch across the sun-planet mesh.
    if let MachineJointSpec::RevoluteBearing { v_init_rad_s, .. } = &mut spec.joints[0] {
        *v_init_rad_s = 2.0e10;
    }
    for joint in &mut spec.joints {
        if let MachineJointSpec::GearMesh {
            mesh_damping_nms_rad,
            ..
        } = joint
        {
            *mesh_damping_nms_rad = 1.0e-22;
        }
    }
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    sim.step_n(100)
        .expect("stiff idealized mesh damping must not blow up");
    let tel = sim.telemetry();
    assert!(
        tel.first_law_residual < 1.0e-5,
        "First-Law residual drifted under extreme mesh damping: {:.3e}",
        tel.first_law_residual
    );
    assert!(
        tel.mesh_damping_heat_ev > 0.0,
        "Second Law violated: expected strictly positive mesh damping heat, got {:.3e} eV",
        tel.mesh_damping_heat_ev
    );
    assert!(
        tel.kinetic_ev.is_finite() && tel.potential_ev.is_finite(),
        "non-finite energies under extreme mesh damping"
    );
}

#[test]
fn linear_velocity_servo_scaling_respects_linear_units() {
    let asm = synthetic_planetary_assembly();
    let spec = MachineSpec {
        name: "Linear Servo Test".to_string(),
        physics_mode: MachinePhysicsMode::IdealizedKinematic,
        temperature_k: 0.0,
        dt_fs: 20.0,
        seed: 7,
        joints: vec![MachineJointSpec::PrismaticSlide {
            name: "Slide".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 0.0,
            pmf_period_a: 2.46,
            lateral_stiffness_npm: 250.0,
            drag_coeff_ns_m: 1.0e-13,
            q_init_m: 0.0,
            v_init_m_s: 0.0,
            min_m: None,
            max_m: None,
        }],
        drives: vec![MachineDriveSpec::VelocityServo {
            name: "Slide Servo".to_string(),
            target_joint: 0,
            target_vel_si: 35.0,
            kp_si: 2.0e-11,
            max_effort_si: 2.0e-9,
        }],
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
    assert!(sim.scale_joint_drive_target(0, 0.5));
    match &sim.spec.drives[0] {
        MachineDriveSpec::VelocityServo {
            target_vel_si,
            max_effort_si,
            ..
        } => {
            assert!(
                (*target_vel_si - 17.5).abs() < 1e-9,
                "expected 17.5 m/s, got {target_vel_si}"
            );
            assert!(
                (*max_effort_si - 1.0e-9).abs() < 1e-18,
                "expected 1.0 nN, got {max_effort_si}"
            );
        }
        other => panic!("unexpected drive: {other:?}"),
    }
}

#[test]
fn promote_to_free_6dof_keeps_stewart_binding_phase_driver_intact() {
    let geom =
        crate::stewart_ik::StewartGeometry::symmetric_hexapod(52.0, 36.0, 66.0, 18.0, 10, 5, 25.0);
    let spec = MachineSpec {
        name: "Stewart Arm".to_string(),
        physics_mode: MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 20.0,
        seed: 11,
        joints: vec![MachineJointSpec::RevoluteBearing {
            name: "Hexapod 6-DOF Slew Cycle".to_string(),
            part_id: 1,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, 66.0],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 0.0,
            pmf_harmonics: 6,
            radial_stiffness_npm: 40.0,
            drag_coeff_nms_rad: 2.5e-30,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        }],
        drives: vec![MachineDriveSpec::VelocityServo {
            name: "Hexapod Slew Servo".to_string(),
            target_joint: 0,
            target_vel_si: 3.5e10,
            kp_si: 5.0e-29,
            max_effort_si: 3.0e-18,
        }],
        stewart_binding: Some(StewartWorkstationBinding {
            geometry: geom,
            platform_part_id: 1,
            outer_strut_part_ids: [2, 3, 4, 5, 6, 7],
            inner_strut_part_ids: [8, 9, 10, 11, 12, 13],
            phase_driver_joint: Some(0),
            slew_radius_a: 7.5,
            z_stroke_a: 4.2,
        }),
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    };
    let promoted = spec.promote_to_free_6dof();
    assert!(
        !promoted.joints[0].is_free_6dof(),
        "Stewart IK-bound platform phase driver must not be released as an unrestrained FreeRigidBody"
    );
}

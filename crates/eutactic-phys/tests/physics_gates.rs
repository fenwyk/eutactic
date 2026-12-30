#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Adversarial physics-invariant, timestep-convergence, stiff-servo, and release-throughput gate
//! suite for [`eutactic_phys::MultibodySimulation`].
//!
//! All mechanism fixtures are self-contained and deterministic (no external PDB/MMP file
//! dependencies) and deliberately mirror the failure seams exposed by real third-party
//! assemblies:
//! 1. Tight heteroatomic strained-shell bearing (`C/N/O/S/H`, off-origin centroid, `1,000+`
//!    simultaneous repulsive pairs, polar Gasteiger charges, stiff `VelocityServo`).
//! 2. Ultra-lightweight synthetic rotor (`I ~ 1e-43 kg·m²`, high corrugation-to-inertia ratio).
//! 3. Multi-part atomic-contact toothed gear train (pure surface-atom torque transmission).
//! 4. Near-overlap high-strain start (`min_d ≈ 1.9 Å` testing repulsive stability without NaN).
//! 5. Reduced-order covalent modal flexure + explicit 6-DOF working-fluid cavity.

use std::f64::consts::TAU;
use std::time::Instant;

use eutactic_core::{Assembly, Atom, BondOrder, Element, Hybridization, KinematicMate, PartMeta};
use eutactic_phys::{
    AMU_TO_KG, ComplianceCalibrationSource, ElasticMode, FS_TO_S, FluidSpecies, FluidVolumeSpec,
    FluidZoneSpec, MachineDriveSpec, MachineJointSpec, MachinePhysicsMode, MachineSpec,
    ModalPartBasis, MultibodySimulation,
};
use glam::DVec3;

/// Deterministic off-origin centroid matching real external bearing imports (`large_bearing.pdb`).
const BEARING_ORIGIN: [f64; 3] = [-2.968, -0.498, 0.0];

fn push_part(asm: &mut Assembly, id: u16, name: &str, frozen: bool) {
    asm.parts.push(PartMeta {
        id,
        name: name.to_string(),
        material_summary: "Synthetic test".to_string(),
        visible: true,
        frozen,
    });
}

fn push_atom(
    asm: &mut Assembly,
    pos: [f64; 3],
    element: Element,
    hyb: Hybridization,
    part_id: u16,
) -> usize {
    let idx = asm.atoms.len();
    let sid = asm.next_stable_id;
    asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
    asm.atoms.push(Atom::new(pos, element, hyb, part_id, sid));
    idx
}

fn link_bond(asm: &mut Assembly, a: usize, b: usize, order: BondOrder) {
    if a != b && a < asm.atoms.len() && b < asm.atoms.len() {
        let _ = asm.atoms[a].add_bond(b, order);
        let _ = asm.atoms[b].add_bond(a, order);
    }
}

/// Builds a deterministic, covalently bonded heteroatomic (`C/N/O/S/H`) strained-shell rotary
/// bearing off-origin at [`BEARING_ORIGIN`].
///
/// Setting `n_rings = 22, n_per_ring = 32` yields `2,816` atoms with `> 1,000` simultaneous
/// active repulsive pairs (`min_d ≈ 2.65–2.95 Å`) and strong Gasteiger polar charges.
fn build_tight_heteroatomic_bearing(
    n_rings: usize,
    n_per_ring: usize,
    radial_clearance_a: f64,
) -> Assembly {
    let mut asm = Assembly::new("Adversarial Tight Heteroatomic Bearing");
    push_part(&mut asm, 0, "Outer Casing", true);
    push_part(&mut asm, 1, "Inner Rotor", false);

    let cx = BEARING_ORIGIN[0];
    let cy = BEARING_ORIGIN[1];
    let cz = BEARING_ORIGIN[2];
    let r_inner = 11.4_f64;
    let r_outer = r_inner + radial_clearance_a;
    let dz = 1.32_f64;
    let z0 = -0.5 * ((n_rings.saturating_sub(1)) as f64) * dz;

    let heavy_cycle_outer = [
        Element::C,
        Element::C,
        Element::N,
        Element::C,
        Element::O,
        Element::S,
    ];
    let heavy_cycle_inner = [
        Element::C,
        Element::N,
        Element::C,
        Element::C,
        Element::S,
        Element::O,
    ];

    // Part 0: outer stator shell (heavy backbone ring + radially inward H passivants).
    let mut outer_heavy_ids = Vec::with_capacity(n_rings * n_per_ring);
    for ring in 0..n_rings {
        let z = cz + z0 + (ring as f64) * dz;
        let phase = if ring % 2 == 0 {
            0.0
        } else {
            0.5 * TAU / (n_per_ring as f64)
        };
        for k in 0..n_per_ring {
            let theta = phase + TAU * (k as f64) / (n_per_ring as f64);
            let el = heavy_cycle_outer[(ring + k) % heavy_cycle_outer.len()];
            let (s, c) = theta.sin_cos();
            let id = push_atom(
                &mut asm,
                [cx + r_outer * c, cy + r_outer * s, z],
                el,
                Hybridization::Sp3,
                0,
            );
            outer_heavy_ids.push(id);
            let h_id = push_atom(
                &mut asm,
                [cx + (r_outer - 0.98) * c, cy + (r_outer - 0.98) * s, z],
                Element::H,
                Hybridization::Sp3,
                0,
            );
            link_bond(&mut asm, id, h_id, BondOrder::Single);
        }
    }
    for ring in 0..n_rings {
        for k in 0..n_per_ring {
            let a = outer_heavy_ids[ring * n_per_ring + k];
            let b = outer_heavy_ids[ring * n_per_ring + (k + 1) % n_per_ring];
            link_bond(&mut asm, a, b, BondOrder::Single);
            if ring + 1 < n_rings {
                let c_id = outer_heavy_ids[(ring + 1) * n_per_ring + k];
                link_bond(&mut asm, a, c_id, BondOrder::Single);
            }
        }
    }

    // Part 1: inner rotor shell (heavy backbone ring + radially outward H passivants).
    let mut inner_heavy_ids = Vec::with_capacity(n_rings * n_per_ring);
    for ring in 0..n_rings {
        let z = cz + z0 + (ring as f64) * dz;
        let phase = if ring % 2 == 0 {
            0.25 * TAU / (n_per_ring as f64)
        } else {
            0.75 * TAU / (n_per_ring as f64)
        };
        for k in 0..n_per_ring {
            let theta = phase + TAU * (k as f64) / (n_per_ring as f64);
            let el = heavy_cycle_inner[(ring * 3 + k) % heavy_cycle_inner.len()];
            let (s, c) = theta.sin_cos();
            let id = push_atom(
                &mut asm,
                [cx + r_inner * c, cy + r_inner * s, z],
                el,
                Hybridization::Sp3,
                1,
            );
            inner_heavy_ids.push(id);
            let h_id = push_atom(
                &mut asm,
                [cx + (r_inner + 0.98) * c, cy + (r_inner + 0.98) * s, z],
                Element::H,
                Hybridization::Sp3,
                1,
            );
            link_bond(&mut asm, id, h_id, BondOrder::Single);
        }
    }
    for ring in 0..n_rings {
        for k in 0..n_per_ring {
            let a = inner_heavy_ids[ring * n_per_ring + k];
            let b = inner_heavy_ids[ring * n_per_ring + (k + 1) % n_per_ring];
            link_bond(&mut asm, a, b, BondOrder::Single);
            if ring + 1 < n_rings {
                let c_id = inner_heavy_ids[(ring + 1) * n_per_ring + k];
                link_bond(&mut asm, a, c_id, BondOrder::Single);
            }
        }
    }

    asm.mates.push(KinematicMate::Revolute {
        name: "Inner Rotor".to_string(),
        part_id: 1,
        axis_origin: DVec3::from_array(BEARING_ORIGIN),
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -3600.0,
        max_deg: 3600.0,
    });
    asm
}

/// Builds an ultra-lightweight 16-atom rotor (`I ~ 1.5e-43 kg·m²`) nested inside a 24-atom
/// stator with tight `2.55 Å` interfacial clearance — mirrors `coaxial_rotor.mmp`.
fn build_ultra_lightweight_rotor() -> Assembly {
    let mut asm = Assembly::new("Adversarial Ultra-Lightweight Rotor");
    push_part(&mut asm, 0, "Stator Ring", true);
    push_part(&mut asm, 1, "Micro Rotor", false);

    // Part 0: 24-atom stator shell (2 rings of 12 C atoms at r = 5.45 Å).
    for (ring, &z) in [-1.0_f64, 1.0].iter().enumerate() {
        for k in 0..12 {
            let th = TAU * (k as f64) / 12.0 + (ring as f64) * (TAU / 24.0);
            push_atom(
                &mut asm,
                [5.45 * th.cos(), 5.45 * th.sin(), z],
                Element::C,
                Hybridization::Sp3,
                0,
            );
        }
    }

    // Part 1: 16-atom micro rotor (8 C at r = 2.15 Å + 8 outward H at r = 2.90 Å).
    for (ring, &z) in [-0.75_f64, 0.75].iter().enumerate() {
        for k in 0..4 {
            let th = TAU * (k as f64) / 4.0 + (ring as f64) * (TAU / 8.0);
            let c_id = push_atom(
                &mut asm,
                [2.15 * th.cos(), 2.15 * th.sin(), z],
                Element::C,
                Hybridization::Sp3,
                1,
            );
            let h_id = push_atom(
                &mut asm,
                [2.90 * th.cos(), 2.90 * th.sin(), z],
                Element::H,
                Hybridization::Sp3,
                1,
            );
            link_bond(&mut asm, c_id, h_id, BondOrder::Single);
        }
    }

    asm.mates.push(KinematicMate::Revolute {
        name: "Micro Rotor".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -3600.0,
        max_deg: 3600.0,
    });
    asm
}

/// Builds a deterministic 3-part atomic-contact meshing gear pair (fixed base + driving gear +
/// driven toothed gear) whose protruding atomic teeth physically mesh via `AtomicContact`.
fn build_atomic_gear_pair(n_layers: usize, n_teeth: usize) -> Assembly {
    let mut asm = Assembly::new("Adversarial Atomic Gear Pair");
    push_part(&mut asm, 0, "Base Frame", true);
    push_part(&mut asm, 1, "Driver Gear", false);
    push_part(&mut asm, 2, "Driven Gear", false);

    let pitch_r = 10.0_f64;
    let tooth_h = 2.35_f64;
    // Tip-to-root radial clearance of 2.85 Å (zero resting overlap) while adjacent tooth tips
    // engage cleanly on rotation (`r_tip = 12.35`, `r_root = 10.0`, `center_dist = 25.20 Å`).
    let center_dist = 2.0 * pitch_r + tooth_h + 2.85;
    let dz = 1.55_f64;
    let z0 = -0.5 * ((n_layers.saturating_sub(1)) as f64) * dz;

    for k in 0..16 {
        let th = TAU * (k as f64) / 16.0;
        push_atom(
            &mut asm,
            [14.0 * th.cos(), 14.0 * th.sin(), z0 - 6.0],
            Element::C,
            Hybridization::Sp3,
            0,
        );
    }

    let mut add_gear = |part_id: u16, cx: f64, phase_offset: f64| {
        let rim_pts = n_teeth * 4;
        for layer in 0..n_layers {
            let z = z0 + (layer as f64) * dz;
            for k in 0..rim_pts {
                let th = phase_offset + TAU * (k as f64) / (rim_pts as f64);
                push_atom(
                    &mut asm,
                    [
                        cx + (pitch_r - 1.6) * th.cos(),
                        (pitch_r - 1.6) * th.sin(),
                        z,
                    ],
                    Element::C,
                    Hybridization::Sp3,
                    part_id,
                );
                push_atom(
                    &mut asm,
                    [cx + pitch_r * th.cos(), pitch_r * th.sin(), z],
                    Element::C,
                    Hybridization::Sp3,
                    part_id,
                );
            }
            for t in 0..n_teeth {
                let th = phase_offset + TAU * (t as f64) / (n_teeth as f64);
                for &r_add in &[0.95_f64, tooth_h] {
                    let r = pitch_r + r_add;
                    push_atom(
                        &mut asm,
                        [cx + r * th.cos(), r * th.sin(), z],
                        Element::C,
                        Hybridization::Sp3,
                        part_id,
                    );
                }
            }
        }
    };

    add_gear(1, 0.0, 0.0);
    add_gear(2, center_dist, 0.5 * TAU / (n_teeth as f64));

    asm.mates.push(KinematicMate::Revolute {
        name: "Driver Gear".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -3600.0,
        max_deg: 3600.0,
    });
    asm.mates.push(KinematicMate::Revolute {
        name: "Driven Gear".to_string(),
        part_id: 2,
        axis_origin: DVec3::new(center_dist, 0.0, 0.0),
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -3600.0,
        max_deg: 3600.0,
    });
    asm
}

/// Constructs a physically consistent single-mode [`ModalPartBasis`] on `part_id` (radial
/// breathing/flex mode) so modal elasticity can be composed into the cross-product matrix.
fn synthetic_modal_basis(asm: &Assembly, part_id: u16) -> ModalPartBasis {
    let mut shape = Vec::new();
    let mut modal_mass_kg = 0.0;
    let cx = BEARING_ORIGIN[0];
    let cy = BEARING_ORIGIN[1];
    for atom in &asm.atoms {
        if atom.part_id != part_id {
            continue;
        }
        let radial = DVec3::new(atom.pos[0] - cx, atom.pos[1] - cy, 0.0).normalize_or(DVec3::X);
        shape.push(radial.to_array());
        modal_mass_kg += atom.element.mass_amu() * AMU_TO_KG;
    }
    let modal_stiffness_npm = 420.0_f64;
    let freq_ghz = (modal_stiffness_npm / modal_mass_kg.max(1.0e-26)).sqrt() / (TAU * 1.0e9);
    let modal_damping_ns_m = 0.08 * (modal_stiffness_npm * modal_mass_kg).sqrt();
    ModalPartBasis {
        part_id,
        part_name: "Inner Rotor".to_string(),
        calibration_source: ComplianceCalibrationSource::CalibratedUff,
        modes: vec![ElasticMode {
            label: format!("Radial Breathing ({freq_ghz:.0} GHz)"),
            shape,
            modal_mass_kg,
            modal_stiffness_npm,
            freq_ghz,
            modal_damping_ns_m,
        }],
    }
}

/// Constructs a deterministic [`FluidZoneSpec`] packed inside the bearing's hollow bore.
fn bore_fluid_zone(temp_k: f64) -> FluidZoneSpec {
    FluidZoneSpec {
        name: "Bore Cavity (Ne)".to_string(),
        species: FluidSpecies::Ne,
        molecule_count: 16,
        target_pressure_mpa: None,
        volume: FluidVolumeSpec::Cylinder {
            center_a: BEARING_ORIGIN,
            axis: [0.0, 0.0, 1.0],
            radius_a: 6.5,
            half_length_a: 3.5,
        },
        temperature_k: temp_k.max(150.0),
        port_plane: None,
        enforce_volume_walls: true,
        seed: 42,
    }
}

/// Cross-product invariant matrix:
/// `(1-DOF, Free 6-DOF, Modal, Fluid) × (0 K NVE, 300 K BAOAB) × (0× undriven, 1× nominal, 2× overdrive)`.
#[test]
fn invariant_1_cross_product_matrix_thermodynamics_and_motion() {
    let asm = build_tight_heteroatomic_bearing(8, 16, 4.46);
    let modal_basis = synthetic_modal_basis(&asm, 1);

    #[derive(Clone, Copy, Debug)]
    enum BodyTier {
        Dof1,
        Free6Dof,
        Modal,
        Fluid,
    }

    let tiers = [
        BodyTier::Dof1,
        BodyTier::Free6Dof,
        BodyTier::Modal,
        BodyTier::Fluid,
    ];
    let temps = [0.0_f64, 300.0_f64];
    let drive_scales = [0.0_f64, 1.0_f64, 2.0_f64];

    for tier in tiers {
        for &temp_k in &temps {
            for &drive_scale in &drive_scales {
                let mut spec = MachineSpec::from_assembly_mates(&asm);
                spec.physics_mode = MachinePhysicsMode::AtomicContact;
                spec.temperature_k = temp_k;
                spec.dt_fs = match tier {
                    BodyTier::Fluid => 4.0,
                    BodyTier::Modal if temp_k == 0.0 && drive_scale == 0.0 => 1.5,
                    BodyTier::Modal => 3.0,
                    BodyTier::Free6Dof if temp_k == 0.0 && drive_scale == 0.0 => 5.0,
                    BodyTier::Free6Dof => 10.0,
                    _ => 15.0,
                };
                if temp_k == 0.0 && drive_scale == 0.0 {
                    for j in &mut spec.joints {
                        if let MachineJointSpec::RevoluteBearing {
                            drag_coeff_nms_rad,
                            v_init_rad_s,
                            ..
                        } = j
                        {
                            *drag_coeff_nms_rad = 0.0;
                            *v_init_rad_s = 1.8e10;
                        }
                    }
                    spec.drives.clear();
                } else if drive_scale == 0.0 {
                    for j in &mut spec.joints {
                        if let MachineJointSpec::RevoluteBearing { v_init_rad_s, .. } = j {
                            *v_init_rad_s = 2.0e10;
                        }
                    }
                    spec.drives.clear();
                }

                match tier {
                    BodyTier::Dof1 => {}
                    BodyTier::Free6Dof => {
                        spec = spec.promote_to_free_6dof();
                        if temp_k == 0.0 && drive_scale == 0.0 {
                            for j in &mut spec.joints {
                                if let MachineJointSpec::FreeRigidBody {
                                    drag_linear_ns_m,
                                    drag_rotational_nms_rad,
                                    omega_init_rad_s,
                                    ..
                                } = j
                                {
                                    *drag_linear_ns_m = 0.0;
                                    *drag_rotational_nms_rad = 0.0;
                                    *omega_init_rad_s = [0.0, 0.0, 1.8e10];
                                }
                            }
                        }
                    }
                    BodyTier::Modal => {
                        spec.modal_parts = vec![modal_basis.clone()];
                    }
                    BodyTier::Fluid => {
                        spec.fluid_zones = vec![bore_fluid_zone(temp_k)];
                    }
                }

                let mut sim = MultibodySimulation::new(&asm, spec).expect("sim init");
                sim.drive_scale = drive_scale;
                let n_steps = match tier {
                    BodyTier::Modal => 60,
                    BodyTier::Fluid => 50,
                    _ => 40,
                };
                sim.step_n(n_steps).unwrap_or_else(|e| {
                    panic!("step_n failed for tier={tier:?}, T={temp_k}, drive={drive_scale}: {e}")
                });
                let tel = sim.telemetry();
                let ctx = format!("tier={tier:?}, T={temp_k}K, drive={drive_scale}x");

                assert!(
                    tel.kinetic_ev.is_finite()
                        && tel.potential_ev.is_finite()
                        && tel.first_law_residual.is_finite(),
                    "non-finite telemetry for {ctx}"
                );
                let first_law_limit = if temp_k == 0.0 && drive_scale == 0.0 {
                    1.0e-5
                } else {
                    1.0e-4
                };
                assert!(
                    tel.first_law_residual < first_law_limit,
                    "First-Law residual {:.3e} exceeded {:.1e} for {ctx} \
                     (KE={:.3} eV, PE={:.3} eV, W={:.3} eV, Qbath={:.3} eV, Qmesh={:.3} eV, min_d={:?})",
                    tel.first_law_residual,
                    first_law_limit,
                    tel.kinetic_ev,
                    tel.potential_ev,
                    tel.drive_work_ev,
                    tel.bath_heat_ev,
                    tel.mesh_damping_heat_ev,
                    tel.min_contact_dist_a
                );

                assert!(
                    tel.mesh_damping_heat_ev >= -1.0e-12,
                    "Second Law violated (negative mesh damping heat {:.3e} eV) for {ctx}",
                    tel.mesh_damping_heat_ev
                );
                let damping_enabled = temp_k > 0.0 || drive_scale > 0.0;
                if damping_enabled && tel.active_contact_pairs > 0 {
                    assert!(
                        tel.mesh_damping_heat_ev > 0.0,
                        "collision damping was silently skipped (heat={:.3e} eV, pairs={}) for {ctx}",
                        tel.mesh_damping_heat_ev,
                        tel.active_contact_pairs
                    );
                }

                let rotor = &tel.joints[0];
                assert!(rotor.position_si.is_finite() && rotor.velocity_si.is_finite());
                if drive_scale > 0.0 {
                    let deg = rotor.position_si.to_degrees().abs();
                    assert!(
                        deg > 0.2 && rotor.speed_ghz > 0.1,
                        "driven bearing stalled (deg={deg:.3}°, speed={:.3} GHz) for {ctx}",
                        rotor.speed_ghz
                    );
                }
                if let Some(runout_pm) = rotor.radial_runout_pm {
                    assert!(
                        runout_pm < 250.0,
                        "6-DOF rotor ejected from casing (runout={runout_pm:.1} pm) for {ctx}"
                    );
                }
            }
        }
    }
}

/// Timestep convergence (`dt` vs `dt/2`): asserts final angle, velocity, and mechanical energy
/// agree within tight tolerances for both conservative NVE and driven `VelocityServo` trajectories.
#[test]
fn invariant_2_timestep_convergence_dt_vs_half_dt() {
    let asm = build_tight_heteroatomic_bearing(6, 16, 4.46);

    // Case A: Pure 0 K NVE free coasting (2nd-order Verlet convergence).
    let run_nve = |dt_fs: f64, steps: usize| {
        let mut spec = MachineSpec::from_assembly_mates(&asm);
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 0.0;
        spec.dt_fs = dt_fs;
        spec.drives.clear();
        for j in &mut spec.joints {
            if let MachineJointSpec::RevoluteBearing {
                drag_coeff_nms_rad,
                v_init_rad_s,
                ..
            } = j
            {
                *drag_coeff_nms_rad = 0.0;
                *v_init_rad_s = 2.5e10;
            }
        }
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(steps).expect("step");
        let tel = sim.telemetry();
        (
            tel.joints[0].position_si,
            tel.joints[0].velocity_si,
            tel.total_mechanical_ev,
        )
    };
    let (q_coarse, v_coarse, e_coarse) = run_nve(10.0, 40);
    let (q_fine, v_fine, e_fine) = run_nve(5.0, 80);
    let q_rel = (q_coarse - q_fine).abs() / q_fine.abs().max(1.0e-6);
    let v_rel = (v_coarse - v_fine).abs() / v_fine.abs().max(1.0);
    let e_rel = (e_coarse - e_fine).abs() / e_fine.abs().max(1.0);
    assert!(
        q_rel < 2.0e-3 && v_rel < 5.0e-3 && e_rel < 1.0e-4,
        "NVE dt vs dt/2 divergence: q_rel={q_rel:.3e}, v_rel={v_rel:.3e}, e_rel={e_rel:.3e}"
    );

    // Case B: Driven 0 K VelocityServo (verifies trapezoidal long-range closure + inner O_servo).
    let run_driven = |dt_fs: f64, steps: usize| {
        let mut spec = MachineSpec::from_assembly_mates(&asm);
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 0.0;
        spec.dt_fs = dt_fs;
        for j in &mut spec.joints {
            if let MachineJointSpec::RevoluteBearing {
                drag_coeff_nms_rad, ..
            } = j
            {
                *drag_coeff_nms_rad = 0.0;
            }
        }
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(steps).expect("step");
        let tel = sim.telemetry();
        (
            tel.joints[0].position_si,
            tel.joints[0].velocity_si,
            tel.first_law_residual,
        )
    };
    let (qs_coarse, vs_coarse, res_coarse) = run_driven(20.0, 30);
    let (qs_fine, vs_fine, res_fine) = run_driven(10.0, 60);
    let qs_rel = (qs_coarse - qs_fine).abs() / qs_fine.abs().max(1.0e-6);
    let vs_rel = (vs_coarse - vs_fine).abs() / vs_fine.abs().max(1.0);
    assert!(
        res_coarse < 1.0e-4 && res_fine < 1.0e-4,
        "First-Law residual exceeded 1e-4: coarse={res_coarse:.3e}, fine={res_fine:.3e}"
    );
    assert!(
        qs_rel < 2.0e-2 && vs_rel < 3.0e-2,
        "Driven servo dt vs dt/2 divergence: q_rel={qs_rel:.3e}, v_rel={vs_rel:.3e}"
    );
}

/// Stiff-servo invariance: sweeping `tau_servo = I / kp` across four orders of magnitude
/// (`0.01 fs` to `100 fs`) at fixed `dt_fs = 25.0` keeps `< 1e-4` First-Law conservation,
/// continuous rotation, and zero CFL substep cliff.
#[test]
fn invariant_3_stiff_servo_invariance_and_no_cfl_cliff() {
    let asm = build_tight_heteroatomic_bearing(6, 16, 4.46);
    let base_spec = MachineSpec::from_assembly_mates(&asm);
    let base_sim = MultibodySimulation::new(&asm, base_spec.clone()).expect("base sim");
    let inertia_si = base_sim.telemetry().joints[0].inertia_si;

    let mut rebuild_counts = Vec::new();
    for &tau_fs in &[0.01_f64, 1.0, 15.0, 100.0] {
        let mut spec = base_spec.clone();
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 300.0;
        spec.dt_fs = 25.0;
        let kp_si = inertia_si / (tau_fs * FS_TO_S);
        for d in &mut spec.drives {
            if let MachineDriveSpec::VelocityServo { kp_si: kp, .. } = d {
                *kp = kp_si;
            }
        }
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(40)
            .unwrap_or_else(|e| panic!("failed at tau_servo={tau_fs} fs: {e}"));
        let tel = sim.telemetry();
        let (_sp, _lp, _s_reb, l_reb) = sim.atomic_contact_shell_stats();
        rebuild_counts.push(l_reb);

        assert!(
            tel.first_law_residual < 1.0e-4,
            "tau_servo={tau_fs} fs broke First Law: {:.3e}",
            tel.first_law_residual
        );
        assert!(
            tel.mesh_damping_heat_ev > 0.0,
            "tau_servo={tau_fs} fs skipped collision damping"
        );
        let deg = tel.joints[0].position_si.to_degrees().abs();
        assert!(
            deg > 1.0 && tel.joints[0].speed_ghz > 0.5,
            "tau_servo={tau_fs} fs stalled: deg={deg:.2}°, speed={:.2} GHz",
            tel.joints[0].speed_ghz
        );
    }

    let min_reb = rebuild_counts.iter().copied().min().unwrap_or(0);
    let max_reb = rebuild_counts.iter().copied().max().unwrap_or(0);
    assert!(
        max_reb <= min_reb.saturating_add(4) && max_reb <= 20,
        "stiff servo triggered abnormal rebuild cliff: {rebuild_counts:?}"
    );
}

/// Ultra-lightweight rotor (anti-stall), near-overlap start (`min_d ≈ 1.9 Å` survival), and
/// pure atomic-contact multi-part gear transmission.
#[test]
fn invariant_4_ultra_lightweight_rotor_near_overlap_and_gear_mesh() {
    // 4a. Ultra-lightweight rotor (`I ~ 1e-43 kg·m²`) must spin smoothly in both 1-DOF and 6-DOF.
    let micro_asm = build_ultra_lightweight_rotor();
    for free_6dof in [false, true] {
        let mut spec = MachineSpec::from_assembly_mates(&micro_asm);
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 300.0;
        spec.dt_fs = 25.0;
        if free_6dof {
            spec = spec.promote_to_free_6dof();
        }
        let mut sim = MultibodySimulation::new(&micro_asm, spec).expect("micro sim");
        sim.step_n(400).expect("micro rotor first half");
        let deg_mid = sim.telemetry().joints[0].position_si.to_degrees().abs();
        sim.step_n(400).expect("micro rotor second half");
        let tel = sim.telemetry();
        let deg = tel.joints[0].position_si.to_degrees().abs();
        assert!(
            tel.first_law_residual < 1.0e-4,
            "micro rotor (6dof={free_6dof}) First-Law residual {:.3e}",
            tel.first_law_residual
        );
        assert!(
            deg > deg_mid + 5.0 && deg > 15.0 && tel.joints[0].speed_ghz > 0.5,
            "micro rotor (6dof={free_6dof}) stalled on corrugation barrier (mid={deg_mid:.2}°, end={deg:.2}°, speed={:.2} GHz)",
            tel.joints[0].speed_ghz
        );
    }

    // 4b. Near-overlap high-strain bearing (`radial_clearance_a = 3.60 Å` -> H..H gap ~ 1.95 Å).
    let overlap_asm = build_tight_heteroatomic_bearing(6, 16, 3.60);
    for free_6dof in [false, true] {
        let mut spec = MachineSpec::from_assembly_mates(&overlap_asm);
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 300.0;
        spec.dt_fs = 5.0;
        if free_6dof {
            spec = spec.promote_to_free_6dof();
        }
        let mut sim = MultibodySimulation::new(&overlap_asm, spec).expect("overlap sim");
        let min_d0 = sim.telemetry().min_contact_dist_a.unwrap_or(99.0);
        assert!(
            min_d0 < 2.25,
            "near-overlap fixture expected min_d < 2.25 Å, got {min_d0:.3} Å"
        );
        sim.step_n(40)
            .expect("near-overlap start must survive without NaN");
        let tel = sim.telemetry();
        assert!(
            tel.kinetic_ev.is_finite()
                && tel.potential_ev.is_finite()
                && tel.first_law_residual < 1.0e-3,
            "near-overlap (6dof={free_6dof}) instability: res={:.3e}",
            tel.first_law_residual
        );
        assert!(tel.mesh_damping_heat_ev > 0.0);
    }

    // 4c. Multi-part atomic gear pair transmits torque through real surface-atom contact.
    let gear_asm = build_atomic_gear_pair(4, 10);
    let mut gear_spec = MachineSpec::from_assembly_mates(&gear_asm);
    gear_spec.physics_mode = MachinePhysicsMode::AtomicContact;
    gear_spec.temperature_k = 300.0;
    gear_spec.dt_fs = 15.0;
    gear_spec.drives.retain(|d| d.target_joint() == 0);
    assert_eq!(gear_spec.drives.len(), 1, "driver gear must have 1 drive");
    let mut gear_sim = MultibodySimulation::new(&gear_asm, gear_spec).expect("gear sim");
    gear_sim.step_n(1_000).expect("gear step");
    let gtel = gear_sim.telemetry();
    let driver_deg = gtel.joints[0].position_si.to_degrees();
    let driven_deg = gtel.joints[1].position_si.to_degrees();
    assert!(
        gtel.first_law_residual < 1.0e-4,
        "atomic gear pair First-Law residual {:.3e}",
        gtel.first_law_residual
    );
    assert!(
        driver_deg.abs() > 10.0 && driven_deg.abs() > 2.0 && driver_deg * driven_deg < 0.0,
        "atomic gear mesh failed counter-rotation transmission: driver={driver_deg:.2}°, driven={driven_deg:.2}°"
    );
    assert!(
        gtel.mesh_damping_heat_ev > 0.0,
        "atomic gear contact must dissipate positive damping heat"
    );
}

/// Release-mode throughput & Verlet-efficiency gate.
///
/// Run with:
/// `cargo test --release -p eutactic-phys --test physics_gates -- --ignored --nocapture`
#[test]
#[ignore = "Release throughput benchmark gate; run via --release -- --ignored"]
fn release_throughput_and_verlet_efficiency_gate() {
    let bearing_asm = build_tight_heteroatomic_bearing(22, 32, 4.18);
    assert!(
        bearing_asm.atoms.len() >= 2800,
        "expected >= 2,800 atoms, got {}",
        bearing_asm.atoms.len()
    );

    let run_bench = |label: &str,
                     asm: &Assembly,
                     free_6dof: bool,
                     steps: usize,
                     max_us_per_step: f64| {
        let mut spec = MachineSpec::from_assembly_mates(asm);
        spec.physics_mode = MachinePhysicsMode::AtomicContact;
        spec.temperature_k = 300.0;
        spec.dt_fs = 25.0;
        if free_6dof {
            spec = spec.promote_to_free_6dof();
        }
        let mut sim = MultibodySimulation::new(asm, spec).expect("bench sim");
        sim.step_n(10).expect("warmup");
        let (_, _, s_reb0, l_reb0) = sim.atomic_contact_shell_stats();

        let t0 = Instant::now();
        sim.step_n(steps).expect("bench step");
        let elapsed_us = t0.elapsed().as_secs_f64() * 1.0e6;
        let us_per_step = elapsed_us / (steps as f64);

        let tel = sim.telemetry();
        let (sp, lp, s_reb1, l_reb1) = sim.atomic_contact_shell_stats();
        let s_rebs = s_reb1.saturating_sub(s_reb0);
        let l_rebs = l_reb1.saturating_sub(l_reb0);
        let deg = tel
            .joints
            .first()
            .map_or(0.0, |j| j.position_si.to_degrees());

        eprintln!(
            "[THROUGHPUT] {label:<34} atoms={:<5} pairs={:<5} short_list={:<6} long_list={:<7} \
                 rebuilds=(S:{s_rebs}, L:{l_rebs}) deg={deg:>6.2}° 1stLaw={:.2e} {:.1} us/step (budget < {max_us_per_step:.0})",
            asm.atoms.len(),
            tel.active_contact_pairs,
            sp,
            lp,
            tel.first_law_residual,
            us_per_step
        );

        assert!(
            tel.first_law_residual < 1.0e-4,
            "{label}: First-Law residual {:.3e} exceeded 1e-4",
            tel.first_law_residual
        );
        assert!(
            tel.mesh_damping_heat_ev > 0.0 || tel.active_contact_pairs == 0,
            "{label}: expected positive damping heat"
        );
        assert!(
            l_rebs <= (steps / 4).max(4),
            "{label}: excessive long-range Verlet rebuild cadence ({l_rebs} rebuilds in {steps} steps)"
        );
        assert!(
            us_per_step < max_us_per_step,
            "{label}: throughput regression ({us_per_step:.1} us/step >= ceiling {max_us_per_step:.0} us/step)"
        );
        tel.active_contact_pairs
    };

    let ci_factor = if std::env::var("CI").is_ok() {
        2.5
    } else {
        1.0
    };
    let pairs_1dof = run_bench(
        "Tight Polar Bearing 2.8k (1-DOF)",
        &bearing_asm,
        false,
        200,
        1_500.0 * ci_factor,
    );
    assert!(
        pairs_1dof >= 1_000,
        "tight bearing stress fixture must exceed 1,000 active repulsive pairs (got {pairs_1dof})"
    );
    run_bench(
        "Tight Polar Bearing 2.8k (6-DOF)",
        &bearing_asm,
        true,
        120,
        2_500.0 * ci_factor,
    );

    let large_gears = build_atomic_gear_pair(32, 16);
    assert!(
        large_gears.atoms.len() >= 10_000,
        "expected >= 10,000 atoms, got {}",
        large_gears.atoms.len()
    );
    run_bench(
        "Atomic Gear Pair 10.4k (1-DOF)",
        &large_gears,
        false,
        100,
        4_500.0 * ci_factor,
    );
}

/// Tilting a rotor directly into its housing (severe interpenetration, `min_d < 1.6 Å`) must
/// never explode into multi-THz spinning: the C¹-bounded Pauli wall + severe-overlap substep
/// cap must conserve energy cleanly and physically seize/stall the rotor against the housing.
#[test]
fn invariant_5_tilted_interpenetrating_rotor_seizes_without_explosion() {
    let mut asm = build_tight_heteroatomic_bearing(10, 28, 4.40);
    let tilt = glam::DQuat::from_rotation_x(35.0_f64.to_radians());
    let shift = glam::DVec3::new(0.0, 2.2, 0.0);
    for atom in &mut asm.atoms {
        if atom.part_id == 1 {
            let p = glam::DVec3::from_array(atom.pos);
            atom.pos = (tilt * p + shift).to_array();
        }
    }

    let mut spec = MachineSpec::from_assembly_mates(&asm);
    spec.physics_mode = MachinePhysicsMode::AtomicContact;
    spec.temperature_k = 300.0;
    spec.dt_fs = 25.0;
    let mut sim = MultibodySimulation::new(&asm, spec).expect("tilted overlap sim");
    let tel0 = sim.telemetry();
    assert!(
        tel0.initial_severe_overlap && tel0.initial_min_contact_dist_a.is_some_and(|d| d < 1.60),
        "tilted rotor fixture must start deeply interpenetrating (min_d0={:?})",
        tel0.initial_min_contact_dist_a
    );

    sim.step_n(200)
        .expect("tilted interpenetrating rotor must remain numerically stable");
    let tel = sim.telemetry();
    let deg = tel.joints[0].position_si.to_degrees();
    assert!(
        tel.first_law_residual < 1.0e-3,
        "First-Law drift too large on tilted overlap: {:.3e}",
        tel.first_law_residual
    );
    assert!(
        deg.abs() < 45.0 && tel.joints[0].speed_ghz < 1.5,
        "tilted rotor must seize instead of spinning through the housing (deg={deg:.2}°, speed={:.3} GHz)",
        tel.joints[0].speed_ghz
    );
    assert!(
        tel.joints[0].is_stalled,
        "seized rotor joint must report is_stalled=true (speed={:.3} GHz)",
        tel.joints[0].speed_ghz
    );
}

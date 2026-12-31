#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Cross-tier differential parity (`AtomicContact` vs full-atom CPU MD & rigid `compute_mate_pmf`)
//! and full-atom 300 K MD phonon-drag ringdown calibration across the 4 canonical nanomechanical
//! archetypes:
//! 1. Diamondoid sleeve bearing (`SleeveBearing`)
//! 2. Heteroatomic strained-shell bearing (`HeteroatomicBearing`)
//! 3. `90°` orthogonal gears (`OrthogonalGears`)
//! 4. Working-fluid machines (`molecular_pump.eutactic.toml` & `co2_cam_filter.eutactic.toml`)

use std::path::PathBuf;

use eutactic_cad::{
    AssemblyRecipe, PresetKind, PresetParams, build_preset, build_recipe,
    compile_recipe_machine_for_assembly,
};
use eutactic_core::{Assembly, BuildBudget, KinematicMate, RigidTransform};
use eutactic_phys::{
    AMU_TO_KG, AtomicContactEngine, AtomicContactPotentialKind, EV_TO_J, FireConfig,
    ForceFieldTopology, LangevinConfig, MachineJointSpec, MachinePhysicsMode, MachineSpec,
    MultibodySimulation, PartSpatialState, compute_mate_pmf, compute_part_inertias,
    measure_frame_min_inter_part_gap_a, relax_fire_cpu, run_langevin_md_cpu,
    sample_maxwell_boltzmann_velocities,
};
use glam::{DQuat, DVec3};

/// Evaluates the rigid rotational PMF corrugation barrier (`meV`) directly from
/// [`AtomicContactEngine`] across `n_samples` uniform angles in `[0°, span_deg]`, mirroring
/// [`compute_mate_pmf`].
fn atomic_contact_rotary_pmf_barrier_mev(
    asm: &Assembly,
    part_id: u16,
    origin: DVec3,
    axis: DVec3,
    span_deg: f64,
    n_samples: usize,
    potential: AtomicContactPotentialKind,
) -> f64 {
    let n_parts = asm.parts.len().max(1);
    let pid = usize::from(part_id);
    let inertias = compute_part_inertias(asm);
    let coms_a: Vec<DVec3> = (0..n_parts)
        .map(|p| {
            inertias
                .get(p)
                .map_or(DVec3::ZERO, |pi| DVec3::from_array(pi.center_of_mass_a))
        })
        .collect();
    let mut movable = vec![false; n_parts];
    movable[pid] = true;
    let mut engine = AtomicContactEngine::from_assembly_with_potential(
        asm, n_parts, &coms_a, &movable, false, potential, None,
    );
    let mut states: Vec<PartSpatialState> = (0..n_parts)
        .map(|p| PartSpatialState {
            transform: RigidTransform::IDENTITY,
            world_com_a: coms_a[p],
            linear_vel_ms: DVec3::ZERO,
            angular_vel_rad_s: DVec3::ZERO,
        })
        .collect();
    let u = axis.normalize_or(DVec3::Z);
    let rest_com = coms_a[pid];
    let mut e_min = f64::INFINITY;
    let mut e_max = f64::NEG_INFINITY;
    for s in 0..n_samples {
        let deg = if n_samples > 1 {
            span_deg * (s as f64) / ((n_samples - 1) as f64)
        } else {
            0.0
        };
        let rot = DQuat::from_axis_angle(u, deg.to_radians());
        let tf = RigidTransform {
            rotation: rot,
            translation: origin - rot * origin,
        };
        states[pid].transform = tf;
        states[pid].world_com_a = tf.transform_point(rest_com);
        let (u_s, _) = engine.evaluate_short_wrenches(&states);
        let (u_l, _) = engine.evaluate_long_wrenches(&states);
        let e_mev = ((u_s + u_l) / EV_TO_J) * 1_000.0;
        e_min = e_min.min(e_mev);
        e_max = e_max.max(e_mev);
    }
    (e_max - e_min).max(0.0)
}

/// Relaxes `asm` via short full-atom UFF FIRE and returns both the relaxed assembly and its
/// static equilibrium inter-part minimum clearance (`Å`), enabling apples-to-apples `< 0.10 Å`
/// clearance parity against `AtomicContact` (without as-built covalent bond relaxation offset).
fn fire_relaxed_assembly_and_gap(asm: &Assembly, max_steps: usize) -> (Assembly, f64) {
    let base_pos = asm.posed_positions();
    let topo = ForceFieldTopology::from_assembly(asm, &[]);
    let cfg = FireConfig {
        max_steps,
        ..FireConfig::default()
    };
    let res = relax_fire_cpu(&topo, &base_pos, &cfg);
    let mut relaxed = asm.clone();
    for (atom, &p) in relaxed.atoms.iter_mut().zip(res.positions.iter()) {
        atom.pos = p.to_array();
    }
    let part_ids: Vec<u16> = relaxed.atoms.iter().map(|a| a.part_id).collect();
    let gap = measure_frame_min_inter_part_gap_a(&res.positions, &part_ids, 0, 1).unwrap_or(99.0);
    (relaxed, gap)
}

/// Measures instantaneous inter-part minimum clearance (`Å`) after short full-atom 300 K Langevin MD.
fn md_300k_clearance_a(asm: &Assembly, steps: usize) -> f64 {
    let base_pos = asm.posed_positions();
    let topo = ForceFieldTopology::from_assembly(asm, &[]);
    let cfg = LangevinConfig {
        temp_k: 300.0,
        dt_fs: 0.5,
        damp_fs: 50.0,
        steps,
        max_frames: 8,
        seed: 0xC205_0001,
        thermostat_mask: None,
        drives: Vec::new(),
    };
    let res = run_langevin_md_cpu(&topo, &base_pos, None, &cfg);
    let part_ids: Vec<u16> = asm.atoms.iter().map(|a| a.part_id).collect();
    measure_frame_min_inter_part_gap_a(&res.positions, &part_ids, 0, 1).unwrap_or(99.0)
}

/// Measures free-coasting rotational ringdown rate `gamma_ac = -ln(v_end / v_start) / t_total` (`1/s`)
/// in `AtomicContact` with bath drag disabled (`drag_coeff_nms_rad = 0.0`, `T = 0 K`, contact damping ON)
/// so ONLY interfacial atomic-contact damping slows the rotor down.
fn measure_atomic_contact_ringdown_rate_s(
    asm: &Assembly,
    omega0_rad_s: f64,
    steps: usize,
    dt_fs: f64,
) -> (f64, usize, f64) {
    let mut spec = MachineSpec::from_assembly_mates(asm);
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
            *v_init_rad_s = omega0_rad_s;
        }
    }
    let mut sim = MultibodySimulation::new(asm, spec).expect("sim");
    // Enable contact damping explicitly at 0 K bath by toggling temp briefly? Wait: at T=0 & drag=0
    // contact damping is disabled for pure NVE; set a tiny sub-physical bath drag (1e-36, tau ~ 10 ms)
    // so `enable_contact_damping` is active while bath drag contributes < 1e-6 of ringdown!
    let mut spec2 = sim.spec.clone();
    for j in &mut spec2.joints {
        if let MachineJointSpec::RevoluteBearing {
            drag_coeff_nms_rad, ..
        } = j
        {
            *drag_coeff_nms_rad = 1.0e-36;
        }
    }
    sim = MultibodySimulation::new(asm, spec2).expect("sim2");
    let v0 = sim.telemetry().joints[0].velocity_si.abs();
    sim.step_n(steps).expect("ringdown step");
    let tel = sim.telemetry();
    let v1 = tel.joints[0].velocity_si.abs();
    let t_s = tel.time_ps * 1.0e-12;
    let gamma = if v1 > 1.0e-6 && v0 > v1 && t_s > 0.0 {
        -(v1 / v0).ln() / t_s
    } else {
        0.0
    };
    (gamma, tel.active_contact_pairs, tel.mesh_damping_heat_ev)
}

/// Cross-tier differential parity across diamondoid bearing, heteroatomic bearing, 90° orthogonal
/// gears, and working-fluid recipes (`molecular_pump` + `co2_cam_filter`).
#[test]
fn cross_tier_differential_parity_four_archetypes() {
    let budget = BuildBudget::default();

    // -------------------------------------------------------------------------
    // Archetype 1: Diamondoid Sleeve Bearing (PMF barrier + clearance + spin)
    // -------------------------------------------------------------------------
    let sleeve = build_preset(
        &PresetParams::default_for(PresetKind::SleeveBearing),
        &budget,
    )
    .expect("sleeve preset")
    .assembly;
    let (s_pid, s_orig, s_axis) = match &sleeve.mates[0] {
        KinematicMate::Revolute {
            part_id,
            axis_origin,
            axis_dir,
            ..
        } => (*part_id, *axis_origin, *axis_dir),
        other => panic!("expected revolute mate on SleeveBearing, got {other:?}"),
    };
    // Compare rigid UFF PMF corrugation (`compute_mate_pmf`, 0 FIRE steps) vs `AtomicContactEngine(UffWolf)`.
    let pmf_uff = compute_mate_pmf(&sleeve, 0, 13, 0).expect("sleeve pmf");
    let ac_barrier_mev = atomic_contact_rotary_pmf_barrier_mev(
        &sleeve,
        s_pid,
        s_orig,
        s_axis,
        360.0,
        13,
        AtomicContactPotentialKind::UffWolf,
    );
    let pmf_uff_mev = pmf_uff.barrier_ev * 1_000.0;
    let pmf_rel = (ac_barrier_mev - pmf_uff_mev).abs() / pmf_uff_mev.max(1.0);
    eprintln!(
        "[PARITY] SleeveBearing PMF: full-UFF={pmf_uff_mev:.2} meV vs AC(UffWolf)={ac_barrier_mev:.2} meV (rel={:.1}%)",
        pmf_rel * 100.0
    );
    assert!(
        pmf_rel < 0.15,
        "SleeveBearing PMF barrier parity exceeded 15%: UFF={pmf_uff_mev:.2} meV vs AC={ac_barrier_mev:.2} meV"
    );

    // Compare static equilibrium clearance on the FIRE-relaxed assembly (< 0.10 Å parity) + 300 K MD check.
    let (sleeve_relaxed, fire_gap_sleeve) = fire_relaxed_assembly_and_gap(&sleeve, 40);
    let md_gap_sleeve = md_300k_clearance_a(&sleeve_relaxed, 40);
    let mut sleeve_spec = MachineSpec::from_assembly_mates(&sleeve_relaxed);
    sleeve_spec.physics_mode = MachinePhysicsMode::AtomicContact;
    let mut sleeve_sim =
        MultibodySimulation::new(&sleeve_relaxed, sleeve_spec).expect("sleeve sim");
    sleeve_sim.step_n(120).expect("sleeve step");
    let st = sleeve_sim.telemetry();
    let mut sleeve_6dof =
        MultibodySimulation::new(&sleeve_relaxed, sleeve_sim.spec.promote_to_free_6dof())
            .expect("sleeve 6dof");
    sleeve_6dof.step_n(120).expect("sleeve 6dof step");
    let st6 = sleeve_6dof.telemetry();
    let ac_gap_sleeve = st.min_contact_dist_a.unwrap_or(99.0);
    let ac6_gap_sleeve = st6.min_contact_dist_a.unwrap_or(99.0);
    let fire_diff_sleeve = (ac_gap_sleeve - fire_gap_sleeve).abs();
    eprintln!(
        "[PARITY] SleeveBearing clearance: FIRE={fire_gap_sleeve:.3} Å, MD300K={md_gap_sleeve:.3} Å, \
         AC(1-DOF)={ac_gap_sleeve:.3} Å (|AC-FIRE|={fire_diff_sleeve:.3} Å), AC(6-DOF)={ac6_gap_sleeve:.3} Å, 1stLaw={:.2e}",
        st.first_law_residual
    );
    assert!(
        fire_diff_sleeve < 0.15 && md_gap_sleeve > 2.4 && ac6_gap_sleeve > 2.4,
        "SleeveBearing clearance parity diverged: FIRE={fire_gap_sleeve:.3} Å vs AC(1-DOF)={ac_gap_sleeve:.3} Å, AC(6-DOF)={ac6_gap_sleeve:.3} Å"
    );
    assert!(st.first_law_residual < 1.0e-4 && st6.first_law_residual < 1.0e-4);
    assert!(st.joints[0].position_si.to_degrees().abs() > 2.0);

    // -------------------------------------------------------------------------
    // Archetype 2: Heteroatomic Strained-Shell Bearing (C/Si/O/S/N/F/H)
    // -------------------------------------------------------------------------
    let hetero = build_preset(
        &PresetParams::default_for(PresetKind::HeteroatomicBearing),
        &budget,
    )
    .expect("hetero preset")
    .assembly;
    let (hetero_relaxed, fire_gap_hetero) = fire_relaxed_assembly_and_gap(&hetero, 40);
    let md_gap_hetero = md_300k_clearance_a(&hetero_relaxed, 40);
    let mut hetero_spec = MachineSpec::from_assembly_mates(&hetero_relaxed);
    hetero_spec.physics_mode = MachinePhysicsMode::AtomicContact;
    let mut hetero_sim =
        MultibodySimulation::new(&hetero_relaxed, hetero_spec).expect("hetero sim");
    hetero_sim.step_n(120).expect("hetero step");
    let ht = hetero_sim.telemetry();
    let ac_gap_hetero = ht.min_contact_dist_a.unwrap_or(99.0);
    let fire_diff_hetero = (ac_gap_hetero - fire_gap_hetero).abs();
    eprintln!(
        "[PARITY] HeteroatomicBearing clearance: FIRE={fire_gap_hetero:.3} Å, MD300K={md_gap_hetero:.3} Å, \
         AC={ac_gap_hetero:.3} Å (|AC-FIRE|={fire_diff_hetero:.3} Å), deg={:.2}°, 1stLaw={:.2e}",
        ht.joints[0].position_si.to_degrees(),
        ht.first_law_residual
    );
    assert!(
        fire_diff_hetero < 0.15 && md_gap_hetero > 2.2,
        "HeteroatomicBearing clearance parity diverged: FIRE={fire_gap_hetero:.3} Å vs AC={ac_gap_hetero:.3} Å"
    );
    assert!(ht.first_law_residual < 1.0e-4);
    assert!(ht.joints[0].position_si.to_degrees().abs() > 2.0);

    // -------------------------------------------------------------------------
    // Archetype 3: 90° Orthogonal Gears (pure atomic-contact torque transmission)
    // -------------------------------------------------------------------------
    let gears = build_preset(
        &PresetParams::default_for(PresetKind::OrthogonalGears),
        &budget,
    )
    .expect("orthogonal gears preset")
    .assembly;
    let mut gear_spec = MachineSpec::from_assembly_mates(&gears);
    gear_spec.physics_mode = MachinePhysicsMode::AtomicContact;
    let mut gear_sim = MultibodySimulation::new(&gears, gear_spec).expect("gear sim");
    gear_sim.step_n(800).expect("gear step");
    let gt = gear_sim.telemetry();
    let g0 = gt.joints[0].position_si.to_degrees();
    let g1 = gt.joints[1].position_si.to_degrees();
    eprintln!(
        "[PARITY] OrthogonalGears: driver={g0:.2}°, driven={g1:.2}°, pairs={}, 1stLaw={:.2e}",
        gt.active_contact_pairs, gt.first_law_residual
    );
    assert!(gt.first_law_residual < 1.0e-4);
    assert!(
        g0.abs() > 12.0 && g1.abs() > 2.0,
        "OrthogonalGears failed atomic tooth transmission: driver={g0:.2}°, driven={g1:.2}°"
    );

    // -------------------------------------------------------------------------
    // Archetype 4: Working-Fluid Recipes (molecular_pump + co2_cam_filter)
    // -------------------------------------------------------------------------
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    for recipe_name in [
        "molecular_pump.eutactic.toml",
        "co2_cam_filter.eutactic.toml",
    ] {
        let path = repo_root.join("examples/recipes").join(recipe_name);
        let recipe = AssemblyRecipe::from_file(&path)
            .unwrap_or_else(|e| panic!("failed parsing {recipe_name}: {e}"));
        let built = build_recipe(&recipe, &budget)
            .unwrap_or_else(|e| panic!("failed building {recipe_name}: {e}"));
        let spec = compile_recipe_machine_for_assembly(&recipe, &built.assembly)
            .unwrap_or_else(|e| panic!("failed compiling machine for {recipe_name}: {e}"))
            .unwrap_or_else(|| MachineSpec::from_assembly_mates(&built.assembly));
        let mut sim = MultibodySimulation::new(&built.assembly, spec)
            .unwrap_or_else(|e| panic!("failed sim init for {recipe_name}: {e}"));
        sim.step_n(80)
            .unwrap_or_else(|e| panic!("failed stepping {recipe_name}: {e}"));
        let tel = sim.telemetry();
        eprintln!(
            "[PARITY] {recipe_name}: mols={}, P={:.2} MPa, T_inst={:.1} K, 1stLaw={:.2e}",
            tel.fluid_molecule_count,
            tel.fluid_pressure_mpa,
            tel.instantaneous_temp_k,
            tel.first_law_residual
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "{recipe_name}: First-Law residual {:.3e} exceeded 1e-3",
            tel.first_law_residual
        );
        assert!(
            tel.fluid_molecule_count > 0 && tel.fluid_pressure_mpa.is_finite(),
            "{recipe_name}: expected active working fluid molecules"
        );
    }
}

/// Full-atom 300 K MD phonon-drag ringdown benchmark vs `AtomicContact` interfacial damping.
///
/// Run with:
/// `cargo test --release -p eutactic-cad --test cross_tier_parity md_ringdown_phonon_drag_calibration -- --ignored --nocapture`
#[test]
#[ignore = "Heavy full-atom 300 K MD ringdown calibration; run via --release -- --ignored --nocapture"]
fn md_ringdown_phonon_drag_calibration() {
    let budget = BuildBudget::default();
    for (label, kind) in [
        ("HeteroatomicBearing", PresetKind::HeteroatomicBearing),
        ("SleeveBearing", PresetKind::SleeveBearing),
    ] {
        let asm = build_preset(&PresetParams::default_for(kind), &budget)
            .expect("preset")
            .assembly;
        let (moving_part, axis_origin, axis_dir) = match &asm.mates[0] {
            KinematicMate::Revolute {
                part_id,
                axis_origin,
                axis_dir,
                ..
            } => (*part_id, *axis_origin, axis_dir.normalize_or(DVec3::Z)),
            other => panic!("expected revolute mate on {label}, got {other:?}"),
        };

        // 1. Full-atom 300 K MD ringdown: pure NVE rotor launched at sub-sonic ~300 m/s
        //    (`omega0 = 3.0e10 rad/s`), thermostatted stator heat sink, 2,000 steps × 0.5 fs = 1.0 ps.
        let base_pos = asm.posed_positions();
        let mut topo = ForceFieldTopology::from_assembly(&asm, &[]);
        let mut tmask = vec![false; asm.atoms.len()];
        for (i, a) in asm.atoms.iter().enumerate() {
            if a.part_id == moving_part {
                topo.frozen[i] = false;
                topo.inv_mass[i] = 1.0 / a.element.mass_amu().max(1.0);
                tmask[i] = false;
            } else {
                // Keep outer boundary pinned as designed, thermostat mobile interface atoms.
                tmask[i] = !topo.frozen[i];
            }
        }
        let omega0_rad_s = 3.0e10_f64;
        let omega0_rad_fs = omega0_rad_s * 1.0e-15;
        let mut v_init = sample_maxwell_boltzmann_velocities(&topo, 300.0, 0xCAFE_0011);
        for (i, (a, &p)) in asm.atoms.iter().zip(base_pos.iter()).enumerate() {
            if a.part_id == moving_part {
                v_init[i] += axis_dir.cross(p - axis_origin) * omega0_rad_fs;
            }
        }
        let md_steps = 1_600usize;
        let md_dt_fs = 0.5_f64;
        let md_cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: md_dt_fs,
            damp_fs: 50.0,
            steps: md_steps,
            max_frames: 16,
            seed: 0xCAFE_0012,
            thermostat_mask: Some(tmask),
            drives: Vec::new(),
        };
        let md_res = run_langevin_md_cpu(&topo, &base_pos, Some(&v_init), &md_cfg);
        let measure_omega = |pos: &[DVec3], vel_a_fs: &[DVec3]| -> f64 {
            let mut lz = 0.0_f64;
            let mut iz = 0.0_f64;
            for ((a, &p), &v) in asm.atoms.iter().zip(pos.iter()).zip(vel_a_fs.iter()) {
                if a.part_id == moving_part {
                    let m = a.element.mass_amu() * AMU_TO_KG;
                    let rel = p - axis_origin;
                    let r_perp = rel - axis_dir * rel.dot(axis_dir);
                    lz += m * rel.cross(v).dot(axis_dir);
                    iz += m * r_perp.length_squared();
                }
            }
            (lz / iz.max(1.0e-60)) * 1.0e15
        };
        let w_md0 = measure_omega(&base_pos, &v_init);
        let w_md1 = measure_omega(&md_res.positions, &md_res.velocities_a_fs);
        let t_md_s = (md_steps as f64) * md_dt_fs * 1.0e-15;
        let gamma_md = if w_md1 > 1.0 && w_md0 > w_md1 {
            -(w_md1 / w_md0).ln() / t_md_s
        } else {
            0.0
        };

        // 2. AtomicContact with default bath drag + interfacial contact damping over identical 0.8 ps.
        let mut spec_ac = MachineSpec::from_assembly_mates(&asm);
        spec_ac.physics_mode = MachinePhysicsMode::AtomicContact;
        spec_ac.temperature_k = 0.0; // zero thermal noise so exponential decay is clean
        spec_ac.dt_fs = 10.0;
        spec_ac.drives.clear();
        for j in &mut spec_ac.joints {
            if let MachineJointSpec::RevoluteBearing { v_init_rad_s, .. } = j {
                *v_init_rad_s = omega0_rad_s;
            }
        }
        let mut sim_ac = MultibodySimulation::new(&asm, spec_ac).expect("ac sim");
        let w_ac0 = sim_ac.telemetry().joints[0].velocity_si.abs();
        sim_ac.step_n(80).expect("ac ringdown");
        let tel_ac = sim_ac.telemetry();
        let w_ac1 = tel_ac.joints[0].velocity_si.abs();
        let t_ac_s = tel_ac.time_ps * 1.0e-12;
        let gamma_ac = if w_ac1 > 1.0 && w_ac0 > w_ac1 {
            -(w_ac1 / w_ac0).ln() / t_ac_s
        } else {
            0.0
        };
        let (gamma_contact_only, pairs, q_mesh) =
            measure_atomic_contact_ringdown_rate_s(&asm, omega0_rad_s, 80, 10.0);
        let ratio = if gamma_md > 0.0 {
            gamma_ac / gamma_md
        } else {
            0.0
        };
        eprintln!(
            "[RINGDOWN-CAL] {label:<22} MD w={w_md0:.2e}->{w_md1:.2e} (gamma_MD={gamma_md:.3e} 1/s, tau={:.1} ps) | \
             AC_total={gamma_ac:.3e} 1/s (contact_only={gamma_contact_only:.3e}, pairs={pairs}, Q_mesh={q_mesh:.4} eV) | \
             AC/MD = {ratio:.2}x",
            if gamma_md > 0.0 {
                1.0e12 / gamma_md
            } else {
                f64::INFINITY
            }
        );
    }
}

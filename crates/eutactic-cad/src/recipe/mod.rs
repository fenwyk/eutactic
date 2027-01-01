//! M6 Declarative Assembly Recipe Schema, TOML/JSON Parser, Compiler, and Starter Templates.
//!
//! Enables authoring arbitrary multi-part crystal + chiral CNT + analytic CSG + heteroatomic
//! substitution + surface passivation + kinematic mate assemblies in clean, git-diffable
//! `.eutactic.toml` or `.eutactic.json` files without editing Rust source.

mod compile;
mod machine;
mod schema;
mod templates;

pub use compile::build_recipe;
pub(crate) use compile::weld_atoms_covalently;
pub use machine::{
    compile_recipe_machine, compile_recipe_machine_for_assembly, recipe_machine_from_spec,
    recipe_machine_to_toml_snippet,
};
pub use schema::{
    AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeCamera, RecipeConcavePolicy, RecipeError,
    RecipeFluidZone, RecipeFormat, RecipeFreezeRegion, RecipeGeometry, RecipeMachine,
    RecipeMachineDrive, RecipeMachineJoint, RecipeMate, RecipeMotif, RecipeMotifSite, RecipeParam,
    RecipePart, RecipePassivantKind, RecipePassivation, RecipePassivationRegion, RecipeRepeat,
    RecipeSubstitution, RecipeVolume,
};
pub use templates::RecipeTemplate;

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{Atom, AtomFlags, BuildBudget, Element};

    #[test]
    fn all_three_starter_templates_parse_roundtrip_json_and_pass_zero_error_drc() {
        for tmpl in RecipeTemplate::ALL {
            let recipe = AssemblyRecipe::parse_str(tmpl.toml_source(), Some(RecipeFormat::Toml))
                .expect("starter toml parse");
            let json = recipe.to_json_string().expect("to json");
            let from_json =
                AssemblyRecipe::parse_str(&json, Some(RecipeFormat::Json)).expect("from json");
            assert_eq!(recipe, from_json);

            let out = build_recipe(&recipe, &BuildBudget::default()).expect("build recipe");
            assert!(
                out.assembly.atoms.len() >= 200,
                "template {:?} produced too few atoms: {}",
                tmpl,
                out.assembly.atoms.len()
            );
            assert_eq!(
                out.drc.error_count,
                0,
                "template {:?} had DRC errors: {:?}",
                tmpl,
                out.drc.findings.iter().take(5).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn param_override_changes_materialized_atom_count_deterministically() {
        let mut recipe =
            AssemblyRecipe::parse_str(RecipeTemplate::SleeveBearing.toml_source(), None)
                .expect("parse");
        let base = build_recipe(&recipe, &BuildBudget::default()).expect("base build");
        recipe
            .apply_param_overrides(&[("housing_length".to_string(), 44.0)])
            .expect("override");
        let longer = build_recipe(&recipe, &BuildBudget::default()).expect("longer build");
        assert!(
            longer.assembly.atoms.len() > base.assembly.atoms.len() + 1_000,
            "expected longer housing to increase atom count significantly"
        );
        assert_eq!(longer.drc.error_count, 0);
    }

    #[test]
    fn rejects_unknown_mate_part_and_bad_schema_version() {
        let bad_ver = r#"
schema_version = 99
name = "Bad"
[[parts]]
id = "a"
name = "A"
kind = "cnt"
n = 5
m = 5
length = 10.0
"#;
        assert!(AssemblyRecipe::parse_str(bad_ver, Some(RecipeFormat::Toml)).is_err());

        let bad_mate = r#"
schema_version = 1
name = "Bad Mate"
[[parts]]
id = "a"
name = "A"
kind = "cnt"
n = 5
m = 5
length = 10.0
[[mates]]
kind = "fixed"
name = "Pin"
part = "nonexistent"
"#;
        assert!(AssemblyRecipe::parse_str(bad_mate, Some(RecipeFormat::Toml)).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn imports_external_mmp_structure_part_in_recipe() {
        let dir = std::env::temp_dir().join("eutactic_m8_recipe_import_test");
        let _ = std::fs::create_dir_all(&dir);
        let mmp_path = dir.join("methane.mmp");
        let mmp = r#"mmpformat 050920 required; 051103 preferred
mol (Methane) def
atom 1 (6) (0, 0, 0) def
atom 2 (1) (629, 629, 629) def
bond1 1
atom 3 (1) (-629, -629, 629) def
bond1 1
atom 4 (1) (-629, 629, -629) def
bond1 1
atom 5 (1) (629, -629, -629) def
bond1 1
end
"#;
        std::fs::write(&mmp_path, mmp).expect("write mmp");

        let recipe_path = dir.join("imported_methane.eutactic.toml");
        let recipe_toml = r#"
schema_version = 1
name = "Imported Methane Assembly"

[params]
z_shift = { value = 5.0, min = -20.0, max = 20.0, step = 1.0, unit = "Å" }

[[parts]]
id = "ch4"
name = "Methane Molecule"
kind = "import"
path = "methane.mmp"
center_at_origin = true
translation = [0.0, 0.0, "z_shift"]
"#;
        std::fs::write(&recipe_path, recipe_toml).expect("write recipe");

        let recipe = AssemblyRecipe::from_file(&recipe_path).expect("load recipe");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build imported recipe");
        assert_eq!(out.assembly.atoms.len(), 5);
        assert_eq!(out.drc.error_count, 0);
        assert!((out.assembly.atoms[0].pos[2] - 5.0).abs() < 1e-3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase2_recipe_locals_math_repeat_cnt_autoselect_volumes_chlorine_and_coupled_mates() {
        let toml = r#"
schema_version = 1
name = "Phase 2 Expressive Mechanism"

[params.bore_r]
value = 10.5
min = 8.0
max = 16.0

[locals]
outer_r = "pow(bore_r, 1.0) + round(3.6) + (7 % 3)"
half_len = "atan2(1.0, 1.0) * 4.0 / pi + tan(0.0) + 5.0"

[[parts]]
id = "cone_pillar"
name = "Tapered Pillar"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "intersect", items = [
    { op = "cone", center = [14.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], base_radius = 4.2, top_radius = 2.6, half_length = "half_len" },
    { op = "miller_half_space", miller = [1, 1, 1], offset_d = 14.0 }
] }
passivation = { default = "chlorine" }
repeat = { kind = "polar", count = 3, axis = [0.0, 0.0, 1.0], separate_parts = true }

[[parts]]
id = "cnt_auto"
name = "Auto-Selected CNT Shaft"
kind = "cnt"
around_radius = "bore_r"
target_clearance = 3.4
bond_length = 1.42
length = 14.0

[[mates]]
id = "driver"
kind = "revolute"
name = "Drive Shaft"
part = "cnt_auto"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
min_deg = -180.0
max_deg = 180.0

[[mates]]
id = "follower"
kind = "revolute"
name = "Coupled Pillar"
part = "cone_pillar"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
min_deg = -180.0
max_deg = 180.0
coupled_to = "driver"
ratio = -0.5
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let env = recipe.resolved_env().expect("locals");
        assert!((env["outer_r"] - (10.5 + 4.0 + 1.0)).abs() < 1e-9);
        assert!((env["half_len"] - 6.0).abs() < 1e-9);

        let mut out = build_recipe(&recipe, &BuildBudget::default()).expect("build phase2 recipe");
        // 3 polar-repeated crystal pillars (separate_parts = true) + 1 auto-selected CNT = 4 parts!
        assert_eq!(out.assembly.parts.len(), 4);
        assert!(out.assembly.atoms.iter().any(|a| a.element == Element::Cl));
        assert_eq!(out.assembly.mate_couplings.len(), 1);

        // Driving mate 0 to +60° must drive coupled mate 1 to -30° in lockstep!
        out.assembly.set_mate_scalar(0, 60.0);
        let follower_val = out.assembly.mates[1].scalar_range().expect("follower").0;
        assert!((follower_val + 30.0).abs() < 1e-9);
    }

    #[test]
    fn declarative_machine_recipe_compiles_and_simulates_cleanly() {
        let toml = include_str!("../../../../examples/recipes/planetary_gearbox.eutactic.toml");
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(out.drc.error_count, 0);
        let spec = compile_recipe_machine(&recipe)
            .expect("compile machine")
            .expect("has machine section");
        let mut sim = eutactic_phys::MultibodySimulation::new(&out.assembly, spec).expect("sim");
        sim.step_n(1_000).expect("step");
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-3,
            "expected First-Law residual < 1e-3, got {:.3e}",
            tel.first_law_residual
        );
        let q_drv = sim.joint_position(0).expect("driver");
        let q_fol = sim.joint_position(1).expect("follower");
        assert!(q_drv > 0.2);
        assert!((q_fol / q_drv + 1.0).abs() < 0.05);

        // Verify reverse conversion (`MachineSpec` -> `RecipeMachine` -> TOML -> `MachineSpec`).
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &sim.spec));
        let toml_out = synced.to_toml_string().expect("serialize synced recipe");
        let reparsed = AssemblyRecipe::parse_str(&toml_out, Some(RecipeFormat::Toml))
            .expect("reparse synced recipe");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile machine")
            .expect("has machine");
        assert_eq!(recompiled.joints.len(), sim.spec.joints.len());
        assert_eq!(recompiled.drives.len(), sim.spec.drives.len());
    }

    #[test]
    fn crystal_part_translation_and_recipe_camera_roundtrip() {
        let toml = r#"
schema_version = 1
name = "Translated Crystal + Hero Camera"

[camera]
yaw_deg = -90.0
pitch_deg = 20.0
distance = 85.0
target = [12.5, 0.0, 0.0]

[[parts]]
id = "origin_block"
name = "Origin Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 4.0 }

[[parts]]
id = "shifted_block"
name = "Shifted Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
translation = [25.0, 0.0, 0.0]
rotation_deg = [0.0, 0.0, 45.0]
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 4.0 }

[[parts.substitutions]]
from = "C"
to = "Si"
only_bond_count = 4
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 3.0, half_length = 4.0 }

[parts.passivation]
default = "hydrogen"
reconstruct_100_dimers = true
[[parts.passivation.regions]]
passivant = "fluorine"
volume = { op = "cylinder", center = [0.0, 0.0, 4.0], axis = [0.0, 0.0, 1.0], radius = 5.5, half_length = 1.5 }
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let cam = recipe.camera.as_ref().expect("camera hint");
        assert_eq!(cam.yaw_deg, Some(-90.0));
        assert_eq!(cam.pitch_deg, Some(20.0));
        assert_eq!(cam.distance, Some(85.0));
        assert_eq!(cam.target, Some([12.5, 0.0, 0.0]));

        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(
            out.drc.error_count, 0,
            "DRC must be clean: {:?}",
            out.drc.findings
        );

        // Verify part 1 atoms are centered near x = 25.0 Å and carried their local Si & F regions!
        let p1_atoms: Vec<&Atom> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 1)
            .collect();
        let mean_x = p1_atoms.iter().map(|a| a.pos[0]).sum::<f64>() / (p1_atoms.len() as f64);
        assert!(
            (mean_x - 25.0).abs() < 0.6,
            "expected shifted crystal mean_x ~25.0 Å, got {mean_x:.2} Å"
        );
        assert!(
            p1_atoms.iter().any(|a| a.element == Element::Si),
            "local-space Si substitution must follow crystal part translation"
        );
        assert!(
            p1_atoms.iter().any(|a| a.element == Element::F),
            "local-space F passivation region must follow crystal part translation"
        );

        // Verify TOML round-trip preserves [camera] verbatim.
        let rt_toml = recipe.to_toml_string().expect("serialize");
        let reparsed =
            AssemblyRecipe::parse_str(&rt_toml, Some(RecipeFormat::Toml)).expect("reparse");
        assert_eq!(reparsed.camera, recipe.camera);
    }

    #[test]
    fn molecular_pump_compresses_fluid_and_physically_lifts_passive_check_valve() {
        let toml = include_str!("../../../../examples/recipes/molecular_pump.eutactic.toml");
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build");
        assert_eq!(
            out.drc.error_count, 0,
            "molecular_pump DRC must be clean: {:?}",
            out.drc.findings
        );
        let spec = compile_recipe_machine(&recipe)
            .expect("compile machine")
            .expect("has machine section");
        assert_eq!(spec.fluid_zones.len(), 1);
        assert_eq!(spec.fluid_zones[0].molecule_count, 64);

        // Verify bidirectional TOML round-trip preserves [[machine.fluid_zones]].
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &spec));
        let toml_out = synced.to_toml_string().expect("serialize synced recipe");
        let reparsed = AssemblyRecipe::parse_str(&toml_out, Some(RecipeFormat::Toml))
            .expect("reparse synced recipe");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile machine")
            .expect("has machine");
        assert_eq!(recompiled.fluid_zones.len(), 1);
        assert_eq!(recompiled.fluid_zones[0].molecule_count, 64);

        // Run wet compression stroke with 48 explicit 6-DOF Ne molecules.
        let mut sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, spec.clone()).expect("sim");
        let mut peak_pressure_mpa = 0.0_f64;
        let mut min_valve_a = f64::INFINITY;
        let mut max_valve_lift_a = f64::NEG_INFINITY;
        let mut max_piston_a = 0.0_f64;
        let t0 = std::time::Instant::now();
        let total_steps = 3_000usize;
        for _ in 0..(total_steps / 25) {
            sim.step_n(25).expect("step");
            let tel = sim.telemetry();
            peak_pressure_mpa = peak_pressure_mpa.max(tel.fluid_pressure_mpa);
            let q_piston_a = sim.joint_position(0).unwrap_or(0.0) * 1.0e10;
            let q_valve_a = sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_piston_a = max_piston_a.max(q_piston_a);
            min_valve_a = min_valve_a.min(q_valve_a);
            max_valve_lift_a = max_valve_lift_a.max(q_valve_a);
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1.0e6 / (total_steps as f64);
        let tel = sim.telemetry();
        let sites = sim.fluid_site_spheres();
        let (mut z_min, mut z_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut above_13 = 0usize;
        let mut below_neg12 = 0usize;
        for s in &sites {
            z_min = z_min.min(s.pos_a[2]);
            z_max = z_max.max(s.pos_a[2]);
            if s.pos_a[2] > 13.5 {
                above_13 += 1;
            }
            if s.pos_a[2] < -12.0 {
                below_neg12 += 1;
            }
        }
        eprintln!(
            "[Phase 4 Pump] Ne={}: piston={max_piston_a:.2} Å, peak_P={peak_pressure_mpa:.1} MPa, \
             valve=[{min_valve_a:.2}, {max_valve_lift_a:.2}] Å (end={:.2} Å), \
             Ne_z=[{z_min:.1}, {z_max:.1}] (>13.5:{above_13}, <-12:{below_neg12}), \
             ejected={}, throughput={:.1} mol/ns, first_law={:.2e}, {us_per_step:.1} µs/step",
            tel.fluid_molecule_count,
            sim.joint_position(1).unwrap_or(0.0) * 1.0e10,
            tel.fluid_ejected_count,
            tel.fluid_throughput_mol_per_ns,
            tel.first_law_residual
        );

        assert_eq!(tel.fluid_molecule_count, 64);
        assert!(
            max_piston_a > 6.0,
            "piston should compress into chamber, got {max_piston_a:.2} Å"
        );
        assert!(
            peak_pressure_mpa > 15.0,
            "compressed gas must generate real MPa chamber pressure, got {peak_pressure_mpa:.2} MPa"
        );
        assert!(
            max_valve_lift_a > 1.0 && max_valve_lift_a <= 5.0,
            "passive check-valve must physically lift > 1.0 Å purely from gas impacts while remaining bounded by the overhead atomic lift-limiter cage (<= 5.0 Å), got {max_valve_lift_a:.3} Å"
        );
        assert!(
            min_valve_a >= -0.6,
            "passive check-valve must seat cleanly on the valve flange with zero bore plunge (>= -0.6 Å), got {min_valve_a:.3} Å"
        );
        assert_eq!(
            below_neg12, 0,
            "concentric (17,17)/(12,12) CNT seal must prevent downward gas blow-by below the piston crown (found {below_neg12} molecules below z=-12 Å, z_min={z_min:.2} Å)"
        );
        assert!(
            tel.fluid_ejected_count > 0 && tel.fluid_throughput_mol_per_ns > 0.0,
            "gas molecules must physically eject past the exhaust port (ejected={}, throughput={:.2})",
            tel.fluid_ejected_count,
            tel.fluid_throughput_mol_per_ns
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "coupled fluid-solid First-Law residual must stay < 1e-3, got {:.3e}",
            tel.first_law_residual
        );

        // Negative control: 0 working-fluid molecules with identical piston drive.
        // The passive check-valve must remain seated (zero spurious actuation!).
        let mut dry_spec = spec;
        dry_spec.fluid_zones.clear();
        let mut dry_sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, dry_spec).expect("dry sim");
        let mut max_dry_valve_lift_a = 0.0_f64;
        for _ in 0..(total_steps / 20) {
            dry_sim.step_n(20).expect("dry step");
            let q_valve_a = dry_sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_dry_valve_lift_a = max_dry_valve_lift_a.max(q_valve_a);
        }
        eprintln!("[Phase 4 Pump Dry Control] max_valve_lift={max_dry_valve_lift_a:.4} Å");
        assert!(
            max_dry_valve_lift_a < 0.25,
            "without working fluid, passive check-valve must remain seated (< 0.25 Å thermal jitter), got {max_dry_valve_lift_a:.3} Å"
        );
    }

    #[test]
    fn inline_import_part_builds_without_filesystem_access() {
        let mmp = "\
mmpformat 050920 required; 051103 preferred
mol (Adamantane) def
atom 1 (6) (892, 892, 892) def
atom 2 (6) (-892, -892, 892) def
atom 3 (6) (-892, 892, -892) def
atom 4 (6) (892, -892, -892) def
atom 5 (6) (0, 0, 1784) def
bond1 1 2
atom 6 (6) (0, 1784, 0) def
bond1 1 3
atom 7 (6) (1784, 0, 0) def
bond1 1 4
atom 8 (6) (-1784, 0, 0) def
bond1 2 3
atom 9 (6) (0, -1784, 0) def
bond1 2 4
atom 10 (6) (0, 0, -1784) def
bond1 3 4
end
";
        let mut recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(RecipeFormat::Toml),
        )
        .expect("parse base recipe");
        let id = crate::recipe_builder::recipe_add_imported_part_with_content(
            &mut recipe,
            "nonexistent_browser_path/adamantane.mmp".to_string(),
            "Adamantane Cage".to_string(),
            Some(mmp.to_string()),
        );
        let toml = recipe.to_toml_string().expect("serialize inline recipe");
        assert!(toml.contains("inline_content"));
        let reparsed =
            AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml)).expect("reparse recipe");
        let built = build_recipe(&reparsed, &BuildBudget::default()).expect("build inline import");
        assert!(
            built
                .assembly
                .parts
                .iter()
                .any(|p| p.name == "Adamantane Cage")
        );
        assert!(built.assembly.atoms.len() > 10);
        assert!(!id.is_empty());
    }

    #[test]
    fn element_selective_freezing_locks_carbons_while_keeping_hydrogens_mobile() {
        let toml = r#"
schema_version = 1
name = "Element-Selective Freeze Test"

[[parts]]
id = "carbon_locked_plate"
name = "Carbon-Locked Plate"
kind = "crystal"
motif = { type = "cubic_diamond" }
frozen = true
freeze_elements = ["C"]
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = 5.0, half_length = 2.0 }

[[parts]]
id = "region_filtered_block"
name = "Region-Filtered Block"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "aabb", min = [10.0, -4.0, -2.0], max = [18.0, 4.0, 2.0] }

[[parts.freeze_regions]]
op = "aabb"
min = [10.0, -4.0, -2.0]
max = [14.0, 4.0, 2.0]
elements = ["C"]

[[parts]]
id = "legacy_region_block"
name = "Legacy Unfiltered Region"
kind = "crystal"
motif = { type = "cubic_diamond" }
volume = { op = "aabb", min = [-18.0, -4.0, -2.0], max = [-10.0, 4.0, 2.0] }

[[parts.freeze_regions]]
op = "aabb"
min = [-18.0, -4.0, -2.0]
max = [-14.0, 4.0, 2.0]
"#;
        let recipe = AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml))
            .expect("parse element-selective freeze recipe");
        // Verify TOML round-trip preserves `freeze_elements` and flattened `freeze_regions.elements`.
        let serialized = recipe.to_toml_string().expect("serialize recipe");
        let reparsed = AssemblyRecipe::parse_str(&serialized, Some(RecipeFormat::Toml))
            .expect("reparse serialized recipe");
        assert_eq!(recipe, reparsed);

        let built = build_recipe(&reparsed, &BuildBudget::default()).expect("build recipe");
        let asm = &built.assembly;

        // Part 0: `frozen = true` + `freeze_elements = ["C"]` -> PartMeta frozen, ALL C frozen, ALL H mobile.
        assert!(asm.parts[0].frozen);
        let p0_c: Vec<_> = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::C)
            .collect();
        let p0_h: Vec<_> = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::H)
            .collect();
        assert!(!p0_c.is_empty() && !p0_h.is_empty());
        assert!(
            p0_c.iter().all(|a| a.flags.contains(AtomFlags::FROZEN)),
            "all part 0 C must be frozen"
        );
        assert!(
            p0_h.iter().all(|a| !a.flags.contains(AtomFlags::FROZEN)),
            "all part 0 H must stay mobile"
        );

        // Part 1: `freeze_regions` with `elements = ["C"]` -> C inside [10..14, -4..4, -2..2] frozen,
        // C outside x>14 mobile, ALL H mobile.
        let in_freeze_box = |a: &Atom| {
            a.pos[0] >= 10.0 && a.pos[0] <= 14.0 && a.pos[1].abs() <= 4.0 && a.pos[2].abs() <= 2.0
        };
        let p1_c_in = asm
            .atoms
            .iter()
            .filter(|a| a.part_id == 1 && a.element == Element::C && in_freeze_box(a))
            .count();
        let p1_c_in_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1
                    && a.element == Element::C
                    && in_freeze_box(a)
                    && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        let p1_c_out_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1
                    && a.element == Element::C
                    && a.pos[0] > 14.0
                    && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        let p1_h_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 1 && a.element == Element::H && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        assert!(p1_c_in > 0 && p1_c_in == p1_c_in_frozen);
        assert_eq!(p1_c_out_frozen, 0);
        assert_eq!(p1_h_frozen, 0);

        // Part 2: legacy bare `freeze_regions` (no `elements`) -> propagates FROZEN to bonded H passivants.
        let p2_h_frozen = asm
            .atoms
            .iter()
            .filter(|a| {
                a.part_id == 2 && a.element == Element::H && a.flags.contains(AtomFlags::FROZEN)
            })
            .count();
        assert!(
            p2_h_frozen > 0,
            "legacy unfiltered freeze_regions must still freeze passivant H on frozen C hosts"
        );
    }

    #[test]
    fn co2_cam_filter_reciprocates_follower_via_tilted_cam_contact_and_compresses_co2_n2_mixture() {
        let toml = include_str!("../../../../examples/recipes/co2_cam_filter.eutactic.toml");
        let recipe =
            AssemblyRecipe::parse_str(toml, Some(RecipeFormat::Toml)).expect("parse co2 cam");
        let out = build_recipe(&recipe, &BuildBudget::default()).expect("build co2 cam");
        assert_eq!(
            out.drc.error_count, 0,
            "co2_cam_filter static DRC must be clean: {:?}",
            out.drc.findings
        );

        // Verify element-selective carbon locking on monolithic compressor_housing (part 0).
        assert!(out.assembly.parts[0].frozen);
        let c_atoms: Vec<_> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::C)
            .collect();
        let h_atoms: Vec<_> = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 0 && a.element == Element::H)
            .collect();
        assert!(!c_atoms.is_empty() && !h_atoms.is_empty());
        assert!(c_atoms.iter().all(|a| a.flags.contains(AtomFlags::FROZEN)));
        assert!(h_atoms.iter().all(|a| !a.flags.contains(AtomFlags::FROZEN)));

        let spec = compile_recipe_machine(&recipe)
            .expect("compile co2 cam machine")
            .expect("has machine");
        assert_eq!(spec.fluid_zones.len(), 2);
        assert_eq!(
            spec.fluid_zones[0].species,
            eutactic_phys::FluidSpecies::Co2
        );
        assert_eq!(spec.fluid_zones[1].species, eutactic_phys::FluidSpecies::H2);
        // Mechanically real desmodromic swashplate: ZERO `parent` magic, ZERO phantom spring!
        assert_eq!(spec.joints[1].parent_joint(), None);

        // Verify TOML round-trip preserves `freeze_elements` and fluid zones.
        let mut synced = recipe.clone();
        synced.machine = Some(recipe_machine_from_spec(Some(&recipe), &spec));
        let serialized = synced.to_toml_string().expect("serialize co2 cam");
        let reparsed =
            AssemblyRecipe::parse_str(&serialized, Some(RecipeFormat::Toml)).expect("reparse");
        let recompiled = compile_recipe_machine(&reparsed)
            .expect("recompile")
            .expect("has machine");
        assert_eq!(recompiled.fluid_zones.len(), 2);

        // Run ~1.5 revolutions in real AtomicContact + 32 explicit 5-DOF CO2 + N2 molecules.
        let mut sim =
            eutactic_phys::MultibodySimulation::new(&out.assembly, spec).expect("co2 cam sim");
        let mut max_lift_a = f64::NEG_INFINITY;
        let mut min_lift_after_peak_a = f64::INFINITY;
        let mut saw_peak = false;
        let mut peak_pressure_mpa = 0.0_f64;
        let total_steps = 12_000usize;
        let t0 = std::time::Instant::now();
        for _ in 0..(total_steps / 25) {
            sim.step_n(25).expect("step");
            let tel = sim.telemetry();
            peak_pressure_mpa = peak_pressure_mpa.max(tel.fluid_pressure_mpa);
            let theta_deg = sim.joint_position(0).unwrap_or(0.0).to_degrees();
            let q_lift_a = sim.joint_position(1).unwrap_or(0.0) * 1.0e10;
            max_lift_a = max_lift_a.max(q_lift_a);
            if theta_deg > 180.0 && max_lift_a > 2.5 {
                saw_peak = true;
            }
            if saw_peak {
                min_lift_after_peak_a = min_lift_after_peak_a.min(q_lift_a);
            }
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1.0e6 / (total_steps as f64);
        let tel = sim.telemetry();
        let final_deg = sim.joint_position(0).unwrap_or(0.0).to_degrees();
        let return_drop_a = max_lift_a - min_lift_after_peak_a;

        let mol_pos = sim.fluid_molecule_positions();
        // A molecule has exited the sealed chamber if it lies above the top polar throat
        // (`z > 49.5 Å`) or has drifted radially outside the barrel exterior (`r_xy > 16.0 Å`)
        // after venting through the throat.
        let is_outside_chamber = |p: [f64; 3]| p[2] > 49.5 || p[0].hypot(p[1]) > 16.0;
        let co2_ejected = mol_pos
            .iter()
            .filter(|(sp, p)| *sp == eutactic_phys::FluidSpecies::Co2 && is_outside_chamber(*p))
            .count();
        let h2_ejected = mol_pos
            .iter()
            .filter(|(sp, p)| *sp == eutactic_phys::FluidSpecies::H2 && is_outside_chamber(*p))
            .count();
        let co2_total = mol_pos
            .iter()
            .filter(|(sp, _)| *sp == eutactic_phys::FluidSpecies::Co2)
            .count();
        let h2_total = mol_pos
            .iter()
            .filter(|(sp, _)| *sp == eutactic_phys::FluidSpecies::H2)
            .count();
        eprintln!(
            "[CO2 Capture Filter] atoms={}, mols={} (CO2={co2_total}, H2={h2_total}), \
             rot={final_deg:.1}°, max_lift={max_lift_a:.2} Å, return_drop={return_drop_a:.2} Å, \
             peak_P={peak_pressure_mpa:.1} MPa, vented={} (H2={h2_ejected}/{h2_total} permeated, CO2={co2_ejected}/{co2_total} escaped -> {} CO2 captured), \
             first_law={:.2e}, {us_per_step:.1} µs/step",
            out.assembly.atoms.len(),
            tel.fluid_molecule_count,
            tel.fluid_ejected_count,
            co2_total - co2_ejected,
            tel.first_law_residual
        );

        assert_eq!(tel.fluid_molecule_count, 32);
        assert!(
            final_deg > 300.0,
            "swashplate rotor should complete nearly a full revolution, got {final_deg:.1}°"
        );
        assert!(
            max_lift_a > 3.0,
            "rotating swashplate must physically lift piston > 3.0 Å via atomic contact, got {max_lift_a:.2} Å"
        );
        assert!(
            saw_peak && return_drop_a > 2.0,
            "desmodromic yoke must physically pull piston back down > 2.0 Å with ZERO return spring (drop {return_drop_a:.2} Å)"
        );
        assert!(
            peak_pressure_mpa > 40.0,
            "sealed CO2+H2 chamber must compress to > 40 MPa, got {peak_pressure_mpa:.2} MPa"
        );
        // Under 300 K chaotic MD + DFT EPOLR001 fluorinated throat dipoles, 12k steps (~1.4 revs)
        // reliably permeates 2–3 H2 molecules while rejecting 100% of CO2 across x86-64/ARM64 libm.
        assert!(
            h2_ejected >= 2 && co2_ejected == 0,
            "polar fluorinated molecular sieve must trap 100% of CO2 while passing purified H2 (H2_permeated={h2_ejected}, CO2_escaped={co2_ejected})"
        );
        // Verify zero piston blow-by (no molecule slips downward past the gas-tight piston into the cam zone).
        let blowby_sites: Vec<_> = sim
            .fluid_site_spheres()
            .into_iter()
            .filter(|s| {
                let r_xy = f64::from(s.pos_a[0]).hypot(f64::from(s.pos_a[1]));
                s.pos_a[2] < 20.0 && r_xy < 16.0
            })
            .map(|s| s.pos_a)
            .collect();
        assert!(
            blowby_sites.is_empty(),
            "sealed barrel and 4.2 Å C-to-C piston seal must have zero downward blow-by, found: {blowby_sites:?}"
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "First-Law energy residual must stay < 1e-3, got {:.3e}",
            tel.first_law_residual
        );

        // Negative control: zero cam tilt (`cam_tilt_deg = 0.0`) must NOT lift the follower.
        let mut flat_recipe = recipe.clone();
        if let Some(p) = flat_recipe.params.get_mut("cam_tilt_deg") {
            p.value = 0.0;
        }
        let flat_out = build_recipe(&flat_recipe, &BuildBudget::default()).expect("build flat cam");
        let flat_spec = compile_recipe_machine(&flat_recipe)
            .expect("compile flat")
            .expect("has machine");
        let mut flat_sim = eutactic_phys::MultibodySimulation::new(&flat_out.assembly, flat_spec)
            .expect("flat sim");
        let mut flat_max_lift_a = f64::NEG_INFINITY;
        for _ in 0..(4_000 / 25) {
            flat_sim.step_n(25).expect("flat step");
            flat_max_lift_a =
                flat_max_lift_a.max(flat_sim.joint_position(1).unwrap_or(0.0) * 1.0e10);
        }
        assert!(
            flat_max_lift_a < 1.5,
            "flat (0° tilt) negative control must not undergo cam lift, got {flat_max_lift_a:.2} Å"
        );

        // Short full-atom 300 K MD check: locked C atoms on cam/backstop stay stationary while H vibrates!
        let topo = eutactic_phys::ForceFieldTopology::from_assembly(&out.assembly, &[]);
        let init_pos = out.assembly.posed_positions();
        let md_cfg = eutactic_phys::LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.5,
            damp_fs: 80.0,
            steps: 40,
            max_frames: 4,
            ..eutactic_phys::LangevinConfig::default()
        };
        let md_res = eutactic_phys::run_langevin_md_cpu(&topo, &init_pos, None, &md_cfg);
        let mut max_c_disp = 0.0_f64;
        let mut max_h_disp = 0.0_f64;
        for (i, atom) in out.assembly.atoms.iter().enumerate() {
            if atom.part_id == 0 {
                let d = (md_res.positions[i] - init_pos[i]).length();
                if atom.element == Element::C {
                    max_c_disp = max_c_disp.max(d);
                } else if atom.element == Element::H {
                    max_h_disp = max_h_disp.max(d);
                }
            }
        }
        assert!(
            max_c_disp < 1.0e-12,
            "carbon-locked backstop/cam C atoms must stay fixed in full-atom MD, got {max_c_disp:.3e} Å"
        );
        assert!(
            max_h_disp > 0.01,
            "surface H atoms on carbon-locked backstop/cam must vibrate thermally in full-atom MD, got {max_h_disp:.4} Å"
        );
    }
}

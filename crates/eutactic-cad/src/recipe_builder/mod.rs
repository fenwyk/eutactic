//! Phase 3 Bi-Directional Visual CAD Builder, Preset Forker, and Click-to-Mate Aligner.
//!
//! Mutates [`crate::recipe::AssemblyRecipe`] cleanly as the single deterministic, git-diffable `.eutactic.toml`
//! source of truth for visual part additions, CSG booleans, material/passivation edits, part
//! transforms, preset forking, and click-to-mate `0.34 nm` coaxial/gear-mesh alignment.

mod align;
mod mutations;
mod parts;
mod presets;
mod types;

pub use align::{
    compute_coaxial_auto_align, compute_coaxial_auto_align_with_options, recipe_add_mate,
    recipe_add_mate_with_options,
};
pub use mutations::{
    recipe_add_imported_part, recipe_add_imported_part_with_content, recipe_add_passivation_region,
    recipe_add_substitution, recipe_apply_boolean, recipe_delete_part,
    recipe_link_concentric_clearance, recipe_remove_csg_feature, recipe_remove_mate,
    recipe_remove_passivation_region, recipe_remove_substitution, recipe_rotate_part,
    recipe_scale_assembly, recipe_set_part_miller_align, recipe_set_part_transform,
    recipe_subtract_crystal_parts, recipe_translate_part, recipe_update_part_geometry,
    recipe_update_part_material, recipe_weld_crystal_parts,
};
pub use parts::{
    materialize_shape_fill_standalone, recipe_add_part, recipe_add_part_with_reference,
    recipe_add_shape_fill_part, recipe_carve_shape_from_part, recipe_duplicate_part,
    recipe_inspect_part, recipe_set_part_polar_array,
};
pub use presets::{
    assembly_to_editable_recipe, build_new_machine_recipe, preset_has_exact_recipe,
    preset_to_editable_recipe, preset_to_editable_recipe_with_assembly,
};
pub use types::{
    CoaxialAlignResult, CsgFeatureItem, EditablePartGeometry, NewMachineTemplate,
    PartInspectorSnapshot, ShapeFillKind, ShapeFillMode, ShapeFillSpec, SurfaceRuleItem,
    VisualBooleanOp, VisualDopingPreset, VisualMateKind, VisualMateOptions, VisualPartTemplate,
    VisualSurfaceZone,
};

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::presets::{PresetKind, PresetParams};
    use crate::recipe::{AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeMotif, RecipePassivantKind};
    use crate::recipe::{RecipeFormat, build_recipe};
    use eutactic_core::BuildBudget;
    use eutactic_core::Element;

    #[test]
    fn preset_fork_add_parts_booleans_and_coaxial_mate_roundtrip_toml_cleanly() {
        let mut rec =
            preset_to_editable_recipe(&PresetParams::default_for(PresetKind::SleeveBearing));
        assert_eq!(rec.parts.len(), 2);
        assert_eq!(rec.mates.len(), 1);

        // Add a new Diamond Cylinder offset in +X (outside housing r=21 + cyl r=7.5 + 3.5 Å gap) and cut a concentric bore into it.
        let cyl_id = recipe_add_part(
            &mut rec,
            VisualPartTemplate::DiamondCylinder,
            [32.0, 0.0, 0.0],
        );
        let cyl_idx = rec.parts.iter().position(|p| p.id == cyl_id).expect("cyl");
        let desc = recipe_apply_boolean(
            &mut rec,
            cyl_idx,
            VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
        )
        .expect("bore cut");
        assert!(desc.contains("bore"));

        // Translate and rotate the new part, update its passivant to Fluorine, and add a gear mesh mate.
        recipe_translate_part(&mut rec, cyl_idx, [2.0, 0.0, 0.0]).expect("translate");
        recipe_rotate_part(&mut rec, cyl_idx, [0.0, 0.0, 15.0]).expect("rotate");
        recipe_update_part_material(
            &mut rec,
            cyl_idx,
            None,
            Some(RecipePassivantKind::Fluorine),
            Some(false),
        )
        .expect("material");

        // Build and verify zero-error DRC + TOML round-trip.
        let toml = rec.to_toml_string().expect("serialize");
        let reparsed = AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml)).expect("reparse");
        let out = build_recipe(&reparsed, &BuildBudget::default()).expect("build");
        assert_eq!(out.assembly.parts.len(), 3);
        assert_eq!(
            out.drc.error_count, 0,
            "forked+edited recipe must be DRC-clean"
        );

        // Verify coaxial auto-align snaps an offset CNT shaft cleanly onto the housing center.
        let align = compute_coaxial_auto_align(&out.assembly, 2, Some(0), VisualMateKind::GearMesh);
        assert_eq!(align.estimated_clearance_a, Some(3.4));
        assert!(align.axis_origin_a.x > 25.0);

        // Add a coupled GearMesh mate and confirm compilation produces a MateCoupling.
        let mut rec2 = reparsed;
        let msg = recipe_add_mate(
            &mut rec2,
            2,
            Some(1),
            VisualMateKind::GearMesh,
            align.axis_origin_a,
            align.axis_dir,
        )
        .expect("add gear mate");
        assert!(msg.contains("Gear Mesh"));
        let out2 = build_recipe(&rec2, &BuildBudget::default()).expect("build with gear mate");
        assert!(!out2.assembly.mate_couplings.is_empty());
    }

    #[test]
    fn all_six_visual_part_templates_build_cleanly() {
        let mut rec = AssemblyRecipe {
            schema_version: RECIPE_SCHEMA_VERSION,
            name: "Template Sweep".to_string(),
            description: String::new(),
            max_atoms: None,
            params: BTreeMap::new(),
            locals: BTreeMap::new(),
            parts: Vec::new(),
            mates: Vec::new(),
            machine: None,
            camera: None,
            base_dir: None,
        };
        for (i, tmpl) in VisualPartTemplate::ALL.iter().enumerate() {
            recipe_add_part(&mut rec, *tmpl, [(i as f64) * 50.0, 0.0, 0.0]);
        }
        let out = build_recipe(&rec, &BuildBudget::default()).expect("build all 9 templates");
        assert_eq!(out.assembly.parts.len(), VisualPartTemplate::ALL.len());
        assert_eq!(
            out.drc.error_count,
            0,
            "all 9 visual templates must build with 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn all_new_machine_templates_build_cleanly_with_zero_drc_errors() {
        for tmpl in NewMachineTemplate::ALL {
            let rec = build_new_machine_recipe(tmpl, None);
            let out = build_recipe(&rec, &BuildBudget::default()).expect("build starter machine");
            assert!(
                !out.assembly.atoms.is_empty(),
                "{:?} must contain atoms",
                tmpl
            );
            assert_eq!(
                out.drc.error_count,
                0,
                "starter {:?} must be DRC-clean: {:?}",
                tmpl,
                out.drc.findings.iter().take(5).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn selected_part_inspect_resize_transform_feature_stack_and_mate_removal_roundtrip() {
        let mut rec =
            build_new_machine_recipe(NewMachineTemplate::SpurGearTrain, Some("Test Gear"));
        // Inspect gear 0, resize to 10 teeth, cut a bore, verify feature stack, then remove bore.
        let snap0 = recipe_inspect_part(&rec, 0).expect("inspect gear 0");
        assert!(matches!(
            snap0.geometry,
            EditablePartGeometry::CrystalGear { teeth: 8, .. }
        ));
        recipe_update_part_geometry(
            &mut rec,
            0,
            EditablePartGeometry::CrystalGear {
                hub_radius_a: 11.0,
                teeth: 10,
                tooth_radius_a: 2.3,
                thickness_a: 10.0,
            },
        )
        .expect("resize gear");
        recipe_apply_boolean(
            &mut rec,
            0,
            VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
        )
        .expect("add bore");
        recipe_set_part_miller_align(&mut rec, 0, Some([1, 1, 1])).expect("align 111");
        let snap1 = recipe_inspect_part(&rec, 0).expect("inspect after bore");
        assert_eq!(snap1.csg_features.len(), 1);
        assert_eq!(snap1.align_miller_to_z, Some([1, 1, 1]));
        assert!(matches!(
            snap1.geometry,
            EditablePartGeometry::CrystalGear { teeth: 10, .. }
        ));

        recipe_remove_csg_feature(&mut rec, 0, 0).expect("remove bore");
        let snap2 = recipe_inspect_part(&rec, 0).expect("inspect after unwrap");
        assert!(snap2.csg_features.is_empty());

        // Absolute transform + duplicate + polar array + mate removal.
        recipe_set_part_transform(&mut rec, 1, [38.0, 0.0, 0.0], [0.0, 0.0, 18.0])
            .expect("set transform");
        let (dup_idx, _) = recipe_duplicate_part(&mut rec, 0, [0.0, 42.0, 0.0]).expect("duplicate");
        assert_eq!(dup_idx, 2);
        recipe_set_part_polar_array(&mut rec, 2, 2, false).expect("polar array");
        recipe_set_part_polar_array(&mut rec, 2, 1, false).expect("clear polar array");

        let mate_count_before = rec.mates.len();
        recipe_remove_mate(&mut rec, 1).expect("remove mate");
        assert_eq!(rec.mates.len(), mate_count_before - 1);

        let out = build_recipe(&rec, &BuildBudget::default()).expect("build edited machine");
        assert_eq!(out.assembly.parts.len(), 3);
        assert_eq!(
            out.drc.error_count, 0,
            "edited gear train must be DRC-clean"
        );
    }

    #[test]
    fn wave3_region_passivation_doping_covalent_weld_and_linked_clearance_scaling() {
        // 1. Rotary bearing: fluorinate inner bore raceway, dope O 2-bond bridges & Si tension band,
        //    link housing + CNT parametrically at 3.4 Å, then scale assembly 1.25× with 0 DRC errors!
        let mut rec = build_new_machine_recipe(NewMachineTemplate::RotaryBearing, None);
        recipe_add_passivation_region(
            &mut rec,
            0,
            VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
            RecipePassivantKind::Fluorine,
        )
        .expect("add F bore region");
        recipe_add_substitution(
            &mut rec,
            0,
            VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
            VisualDopingPreset::OxygenBridge,
        )
        .expect("add O bridge doping");
        recipe_add_substitution(
            &mut rec,
            0,
            VisualSurfaceZone::OuterRimBand {
                inner_radius_a: 15.0,
            },
            VisualDopingPreset::SiliconTensionBand,
        )
        .expect("add Si band");

        let snap = recipe_inspect_part(&rec, 0).expect("inspect housing");
        assert_eq!(snap.passivation_regions.len(), 1);
        assert_eq!(snap.substitutions.len(), 2);

        recipe_link_concentric_clearance(&mut rec, 0, 1, 3.4).expect("link concentric clearance");
        assert!(rec.params.contains_key("bore_radius"));
        assert!(rec.params.contains_key("vdw_clearance"));

        recipe_scale_assembly(&mut rec, 1.25).expect("scale 1.25x");
        assert!(
            (rec.params["vdw_clearance"].value - 3.4).abs() < 1.0e-6,
            "vdw_clearance must remain invariant under assembly scaling"
        );

        let out =
            build_recipe(&rec, &BuildBudget::default()).expect("build doped & scaled bearing");
        assert_eq!(
            out.drc.error_count,
            0,
            "doped + fluorinated + scaled bearing must have 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        assert!(
            out.assembly.atoms.iter().any(|a| a.element == Element::F),
            "must contain Fluorine raceway passivants"
        );
        assert!(
            out.assembly.atoms.iter().any(|a| a.element == Element::Si),
            "must contain Silicon tension band dopants"
        );

        // 2. Covalent part welding via SmoothUnion: weld a diamond cylinder collar onto a base block.
        let mut weld_rec = build_new_machine_recipe(NewMachineTemplate::BlankDiamondBlock, None);
        recipe_add_part(
            &mut weld_rec,
            VisualPartTemplate::DiamondCylinder,
            [0.0, 0.0, 5.0],
        );
        assert_eq!(weld_rec.parts.len(), 2);
        recipe_weld_crystal_parts(&mut weld_rec, 0, 1, 2.0).expect("weld parts");
        assert_eq!(weld_rec.parts.len(), 1);
        let weld_snap = recipe_inspect_part(&weld_rec, 0).expect("inspect welded part");
        assert_eq!(weld_snap.csg_features.len(), 1);
        let weld_out =
            build_recipe(&weld_rec, &BuildBudget::default()).expect("build welded crystal");
        assert_eq!(
            weld_out.drc.error_count,
            0,
            "covalently welded crystal must have 0 DRC errors: {:?}",
            weld_out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        // 3. Boolean Cut (A − B): carve an off-center cylinder pocket out of a diamond block.
        let mut cut_rec = build_new_machine_recipe(NewMachineTemplate::BlankDiamondBlock, None);
        let base_atoms = build_recipe(&cut_rec, &BuildBudget::default())
            .expect("build base block")
            .assembly
            .atoms
            .len();
        recipe_add_part(
            &mut cut_rec,
            VisualPartTemplate::DiamondCylinder,
            [6.0, 0.0, 0.0],
        );
        assert_eq!(cut_rec.parts.len(), 2);
        recipe_subtract_crystal_parts(&mut cut_rec, 0, 1).expect("subtract cutter part");
        assert_eq!(cut_rec.parts.len(), 1);
        let cut_snap = recipe_inspect_part(&cut_rec, 0).expect("inspect carved part");
        assert_eq!(cut_snap.csg_features.len(), 1);
        let cut_out = build_recipe(&cut_rec, &BuildBudget::default()).expect("build carved block");
        assert!(
            cut_out.assembly.atoms.len() < base_atoms,
            "boolean cut must carve atoms out of target block ({} < {})",
            cut_out.assembly.atoms.len(),
            base_atoms
        );
        assert_eq!(
            cut_out.drc.error_count,
            0,
            "boolean carved crystal must have 0 DRC errors: {:?}",
            cut_out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn shape_fill_box_cylinder_sphere_hollow_and_carve_build_cleanly() {
        let mut rec = build_new_machine_recipe(NewMachineTemplate::FreehandSeed, Some("Sandbox"));

        let box_spec = ShapeFillSpec {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [18.0, 0.0, 0.0],
            half_extents_a: [6.0, 6.0, 5.0],
            ..ShapeFillSpec::default()
        };
        assert!(box_spec.estimate_atoms() > 150);
        recipe_add_shape_fill_part(&mut rec, &box_spec).expect("add box fill");

        let cyl_spec = ShapeFillSpec {
            kind: ShapeFillKind::Cylinder,
            mode: ShapeFillMode::HollowShell,
            center_a: [44.0, 0.0, 0.0],
            half_extents_a: [8.0, 8.0, 6.0],
            wall_thickness_a: 3.5,
            ..ShapeFillSpec::default()
        };
        recipe_add_shape_fill_part(&mut rec, &cyl_spec).expect("add hollow cylinder");

        let sph_spec = ShapeFillSpec {
            kind: ShapeFillKind::Sphere,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [-20.0, 0.0, 0.0],
            half_extents_a: [6.5, 6.5, 6.5],
            motif: RecipeMotif::Silicon { a: None },
            ..ShapeFillSpec::default()
        };
        recipe_add_shape_fill_part(&mut rec, &sph_spec).expect("add silicon sphere");

        // Carve a pocket into the filled box (part index 1).
        let carve_spec = ShapeFillSpec {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::CarveFromSelected,
            center_a: [18.0, 0.0, 5.0],
            half_extents_a: [3.0, 3.0, 3.0],
            ..ShapeFillSpec::default()
        };
        recipe_carve_shape_from_part(&mut rec, 1, &carve_spec).expect("carve box pocket");

        let out = build_recipe(&rec, &BuildBudget::default()).expect("build shape-filled scene");
        assert_eq!(out.assembly.parts.len(), 4);
        assert_eq!(
            out.drc.error_count,
            0,
            "shape-filled + carved scene must have 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        // Standalone non-recipe materialization also builds a DRC-clean crystal part.
        let standalone = materialize_shape_fill_standalone(
            &box_spec,
            0,
            "Standalone Block",
            &BuildBudget::default(),
        )
        .expect("standalone box fill");
        assert!(standalone.atoms.len() > 150);
        let drc = eutactic_core::run_drc(&standalone, &eutactic_core::DrcConfig::default());
        assert_eq!(
            drc.error_count, 0,
            "standalone shape fill must be DRC-clean"
        );
    }

    #[test]
    fn rotated_cylinder_and_box_fill_and_carve_preserve_3d_orientation() {
        let budget = BuildBudget::default();

        // 1. Standalone cylinder rotated 90° around Y aligns its long Z axis along world X.
        let cyl_x = ShapeFillSpec {
            kind: ShapeFillKind::Cylinder,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [0.0, 0.0, 0.0],
            half_extents_a: [4.5, 4.5, 13.0],
            rotation_deg: [0.0, 90.0, 0.0],
            ..ShapeFillSpec::default()
        };
        let asm_cyl =
            materialize_shape_fill_standalone(&cyl_x, 0, "X Cylinder", &budget).expect("cyl fill");
        let bb = asm_cyl.posed_bounds().expect("cylinder bounds");
        let span_x = bb.max.x - bb.min.x;
        let span_y = bb.max.y - bb.min.y;
        let span_z = bb.max.z - bb.min.z;
        assert!(
            span_x > 22.0 && span_y < 14.0 && span_z < 14.0,
            "90° Y-rotated cylinder must extend along X, got spans ({span_x:.1}, {span_y:.1}, {span_z:.1})"
        );
        let drc = eutactic_core::run_drc(&asm_cyl, &eutactic_core::DrcConfig::default());
        assert_eq!(drc.error_count, 0, "rotated cylinder must be DRC-clean");

        // 2. Recipe fill + rotated horizontal cylinder carve produces a clean through-bore along X.
        let mut rec = build_new_machine_recipe(NewMachineTemplate::FreehandSeed, Some("RotCarve"));
        let block_spec = ShapeFillSpec {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [30.0, 0.0, 0.0],
            half_extents_a: [10.0, 10.0, 10.0],
            rotation_deg: [0.0, 0.0, 25.0],
            ..ShapeFillSpec::default()
        };
        recipe_add_shape_fill_part(&mut rec, &block_spec).expect("add rotated box");

        let bore_x = ShapeFillSpec {
            kind: ShapeFillKind::Cylinder,
            mode: ShapeFillMode::CarveFromSelected,
            center_a: [30.0, 0.0, 0.0],
            half_extents_a: [4.2, 4.2, 16.0],
            rotation_deg: [0.0, 90.0, 0.0],
            ..ShapeFillSpec::default()
        };
        recipe_carve_shape_from_part(&mut rec, 1, &bore_x).expect("carve X-aligned cylinder");
        let built = build_recipe(&rec, &budget).expect("build rotated box + X-bore");
        let block_c_atoms: Vec<_> = built
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 1 && a.element == eutactic_core::Element::C)
            .collect();
        assert!(block_c_atoms.len() > 1_000);
        // No carbon atom may remain inside the horizontal X-aligned bore (y^2 + z^2 < 3.4^2).
        assert!(
            block_c_atoms
                .iter()
                .all(|a| a.pos[1] * a.pos[1] + a.pos[2] * a.pos[2] > 3.4 * 3.4),
            "found carbon atom inside horizontal X-aligned carved cylinder bore"
        );
        // Carbon atoms above and below the bore along +/-Z must remain intact.
        assert!(
            block_c_atoms.iter().any(|a| a.pos[2] > 7.0)
                && block_c_atoms.iter().any(|a| a.pos[2] < -7.0),
            "top/bottom walls around horizontal X bore should remain intact"
        );
    }

    #[test]
    fn all_builtin_presets_fork_faithfully_without_sleeve_bearing_fallback() {
        let budget = BuildBudget::default();
        for kind in PresetKind::ALL {
            let params = PresetParams::default_for(kind);
            if kind == PresetKind::MillionAtomBenchmark {
                let rec = preset_to_editable_recipe(&params);
                assert!(
                    !rec.params.is_empty(),
                    "{kind:?} should expose sweepable params"
                );
                let toml = rec.to_toml_string().expect("serialize million-atom recipe");
                let parsed = AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml))
                    .expect("parse million-atom recipe");
                assert_eq!(parsed.parts.len(), 1);
                continue;
            }
            let built = crate::presets::build_preset(&params, &budget)
                .unwrap_or_else(|e| panic!("{kind:?} build failed: {e}"));
            let rec = preset_to_editable_recipe_with_assembly(&params, Some(&built.assembly));
            assert!(
                !rec.params.is_empty(),
                "{kind:?} forked recipe must expose sweepable [params]"
            );
            let toml = rec
                .to_toml_string()
                .unwrap_or_else(|e| panic!("{kind:?} TOML serialize failed: {e}"));
            let parsed = AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml))
                .unwrap_or_else(|e| panic!("{kind:?} TOML parse failed: {e}"));
            let out = build_recipe(&parsed, &budget)
                .unwrap_or_else(|e| panic!("{kind:?} forked recipe build failed: {e}"));
            assert_eq!(
                out.drc.error_count, 0,
                "{kind:?} forked recipe must be DRC-clean"
            );
            assert_eq!(
                out.assembly.parts.len(),
                built.assembly.parts.len(),
                "{kind:?} forked recipe must preserve exact part count"
            );
            if !preset_has_exact_recipe(kind) {
                assert_eq!(
                    out.assembly.atoms.len(),
                    built.assembly.atoms.len(),
                    "{kind:?} procedural preset fork must preserve exact atom count"
                );
            }
            if kind == PresetKind::HeteroatomicBearing {
                assert!(
                    out.assembly.atoms.iter().any(|a| a.element == Element::S),
                    "HeteroatomicBearing fork must preserve sulfur collar atoms"
                );
                assert!(
                    out.assembly.atoms.iter().any(|a| a.element == Element::F),
                    "HeteroatomicBearing fork must preserve fluorine rim atoms"
                );
            }
        }
    }

    #[test]
    fn assembly_to_editable_recipe_preserves_custom_multipart_assembly_and_sweeps() {
        let mut asm = eutactic_core::Assembly::new("Custom Two-Part Mechanism");
        let mut a0 = eutactic_core::Atom::new(
            [0.0, 0.0, 0.0],
            Element::C,
            eutactic_core::Hybridization::Sp3,
            0,
            1,
        );
        let mut a1 = eutactic_core::Atom::new(
            [1.54, 0.0, 0.0],
            Element::Si,
            eutactic_core::Hybridization::Sp3,
            0,
            2,
        );
        let _ = a0.add_bond(1, eutactic_core::BondOrder::Single);
        let _ = a1.add_bond(0, eutactic_core::BondOrder::Single);

        let mut b0 = eutactic_core::Atom::new(
            [0.0, 0.0, 6.0],
            Element::N,
            eutactic_core::Hybridization::Sp3,
            1,
            3,
        );
        let mut b1 = eutactic_core::Atom::new(
            [0.0, 1.45, 6.0],
            Element::O,
            eutactic_core::Hybridization::Sp3,
            1,
            4,
        );
        let _ = b0.add_bond(3, eutactic_core::BondOrder::Single);
        let _ = b1.add_bond(2, eutactic_core::BondOrder::Single);

        asm.atoms = vec![a0, a1, b0, b1];
        asm.parts = vec![
            eutactic_core::PartMeta {
                id: 0,
                name: "Base Anchor".to_string(),
                material_summary: "Custom C-Si".to_string(),
                visible: true,
                frozen: true,
            },
            eutactic_core::PartMeta {
                id: 1,
                name: "Probe Head".to_string(),
                material_summary: "Custom N-O".to_string(),
                visible: true,
                frozen: false,
            },
        ];
        asm.mates.push(eutactic_core::KinematicMate::Prismatic {
            name: "Approach stroke".to_string(),
            part_id: 1,
            axis_dir: glam::DVec3::Z,
            offset_angstrom: 0.5,
            min_angstrom: -3.0,
            max_angstrom: 3.0,
        });

        let rec = assembly_to_editable_recipe(&asm, Some(1)).expect("fork custom assembly");
        assert_eq!(rec.parts.len(), 2);
        assert_eq!(rec.mates.len(), 1);
        assert!(rec.params.contains_key("part_shift_x"));
        assert!(rec.params.contains_key("mate_stroke"));

        let toml = rec.to_toml_string().expect("serialize custom recipe");
        let mut parsed = AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml))
            .expect("parse custom recipe");
        let out = build_recipe(&parsed, &BuildBudget::default()).expect("compile custom recipe");
        assert_eq!(out.assembly.parts.len(), 2);
        assert_eq!(out.assembly.atoms.len(), 4);
        assert_eq!(out.assembly.mates.len(), 1);
        assert_eq!(out.assembly.atoms[1].element, Element::Si);
        assert_eq!(out.assembly.atoms[2].element, Element::N);
        assert_eq!(out.assembly.atoms[3].element, Element::O);
        assert!((out.assembly.atoms[2].pos[2] - 6.0).abs() < 1e-3);

        // Mutating part_shift_x must move Part 1 while keeping Part 0 fixed.
        parsed
            .params
            .get_mut("part_shift_x")
            .expect("shift_x")
            .value = 2.5;
        let shifted = build_recipe(&parsed, &BuildBudget::default()).expect("compile shifted");
        assert!((shifted.assembly.atoms[0].pos[0] - 0.0).abs() < 1e-3);
        assert!((shifted.assembly.atoms[2].pos[0] - 2.5).abs() < 1e-3);

        // Empty assembly must return an error rather than fabricating a preset.
        let empty = eutactic_core::Assembly::new("Empty");
        assert!(assembly_to_editable_recipe(&empty, None).is_err());
    }
}

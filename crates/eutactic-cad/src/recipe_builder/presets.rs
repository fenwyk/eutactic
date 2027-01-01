//! Procedural preset to editable [`AssemblyRecipe`] conversion and `New Machine…` templates.

use std::collections::BTreeMap;

use eutactic_core::Element;

use crate::presets::PresetParams;
use crate::recipe::{
    AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeConcavePolicy, RecipeGeometry, RecipeMate,
    RecipeMotif, RecipeParam, RecipePart, RecipePassivation, RecipeVolume,
};
use crate::recipe_expr::ScalarExpr;

use super::mutations::recipe_rotate_part;
use super::parts::recipe_add_part;
use super::types::{NewMachineTemplate, VisualPartTemplate, lit_vec3, passivant_to_recipe};

/// Returns `true` when [`preset_to_editable_recipe`] produces a 1:1 faithful recipe for `kind`
/// (as opposed to falling back to a generic starter workspace).
///
/// Visual CAD authoring operations (booleans, adding/duplicating/deleting parts, passivant/anchor
/// edits) use this to decide whether to auto-fork into a recipe or mutate the live `Assembly`
/// directly so procedural showcase presets are never silently replaced with a sleeve bearing.
#[must_use]
pub const fn preset_has_exact_recipe(kind: crate::presets::PresetKind) -> bool {
    matches!(
        kind,
        crate::presets::PresetKind::SleeveBearing
            | crate::presets::PresetKind::TelescopingStrut
            | crate::presets::PresetKind::Diamond100Seed
    )
}

/// Converts any built-in [`PresetParams`] into an editable, git-diffable [`AssemblyRecipe`]
/// (`0`-error DRC starter representation with real `[params]`, `[[parts]]`, and `[[mates]]`).
#[must_use]
pub fn preset_to_editable_recipe(params: &PresetParams) -> AssemblyRecipe {
    match *params {
        PresetParams::SleeveBearing(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "outer_radius".to_string(),
                RecipeParam {
                    value: p.outer_radius_angstrom,
                    min: Some(15.0),
                    max: Some(32.0),
                    step: Some(0.5),
                    unit: Some("Å".to_string()),
                    label: Some("Housing outer radius".to_string()),
                },
            );
            map.insert(
                "bore_radius".to_string(),
                RecipeParam {
                    value: p.bore_radius_angstrom,
                    min: Some(9.0),
                    max: Some(20.0),
                    step: Some(0.25),
                    unit: Some("Å".to_string()),
                    label: Some("Bore radius".to_string()),
                },
            );
            map.insert(
                "housing_length".to_string(),
                RecipeParam {
                    value: p.housing_length_angstrom,
                    min: Some(14.0),
                    max: Some(60.0),
                    step: Some(1.0),
                    unit: Some("Å".to_string()),
                    label: Some("Housing length".to_string()),
                },
            );
            map.insert(
                "shaft_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.shaft_cnt_n),
                    min: Some(6.0),
                    max: Some(16.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Shaft CNT index (n,n)".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Diamondoid Sleeve Bearing (Editable)".to_string(),
                description: "Editable recipe forked from the Diamondoid Sleeve Bearing preset."
                    .to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![
                    RecipePart {
                        id: "housing".to_string(),
                        name: "Diamondoid Bearing Housing".to_string(),
                        visible: true,
                        frozen: true,
                        geometry: RecipeGeometry::Crystal {
                            motif: RecipeMotif::CubicDiamond { a: None },
                            align_miller_to_z: None,
                            rotation_deg: None,
                            translation: None,
                            volume: Box::new(RecipeVolume::Tube {
                                center: lit_vec3([0.0, 0.0, 0.0]),
                                axis: lit_vec3([0.0, 0.0, 1.0]),
                                inner_radius: ScalarExpr::expr("bore_radius"),
                                outer_radius: ScalarExpr::expr("outer_radius"),
                                half_length: ScalarExpr::expr("housing_length * 0.5"),
                            }),
                            lattice_offset: None,
                            prune_stubs_min_bonds: Some(2),
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: p.reconstruct_100_dimers,
                            dimer_axis: None,
                            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                    RecipePart {
                        id: "shaft".to_string(),
                        name: "Concentric CNT Rotor Shaft".to_string(),
                        visible: true,
                        frozen: false,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("shaft_cnt_n")),
                            m: Some(ScalarExpr::expr("shaft_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr(format!(
                                "housing_length + {:.1}",
                                p.shaft_overhang_angstrom * 2.0
                            )),
                            element: Some(Element::C),
                            translation: None,
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                ],
                mates: vec![RecipeMate::Revolute {
                    id: Some("shaft_rotation".to_string()),
                    name: "Shaft rotation".to_string(),
                    part: "shaft".to_string(),
                    axis_origin: lit_vec3([0.0, 0.0, 0.0]),
                    axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                    angle_deg: Some(ScalarExpr::Literal(0.0)),
                    min_deg: ScalarExpr::Literal(-180.0),
                    max_deg: ScalarExpr::Literal(180.0),
                    coupled_to: None,
                    ratio: None,
                }],
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        PresetParams::TelescopingStrut(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "outer_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.outer_cnt_n),
                    min: Some(8.0),
                    max: Some(16.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Outer CNT (n,n)".to_string()),
                },
            );
            map.insert(
                "inner_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.inner_cnt_n),
                    min: Some(4.0),
                    max: Some(10.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Inner CNT (n,n)".to_string()),
                },
            );
            map.insert(
                "sleeve_length".to_string(),
                RecipeParam {
                    value: p.sleeve_length_angstrom,
                    min: Some(16.0),
                    max: Some(80.0),
                    step: Some(2.0),
                    unit: Some("Å".to_string()),
                    label: Some("Sleeve length".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Telescoping Nanotube Strut (Editable)".to_string(),
                description: "Editable double-walled concentric CNT linear actuator.".to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![
                    RecipePart {
                        id: "outer_sleeve".to_string(),
                        name: "Outer CNT Sleeve".to_string(),
                        visible: true,
                        frozen: true,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("outer_cnt_n")),
                            m: Some(ScalarExpr::expr("outer_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr("sleeve_length"),
                            element: Some(Element::C),
                            translation: None,
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                    RecipePart {
                        id: "inner_piston".to_string(),
                        name: "Inner CNT Piston".to_string(),
                        visible: true,
                        frozen: false,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("inner_cnt_n")),
                            m: Some(ScalarExpr::expr("inner_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr("sleeve_length + 18.0"),
                            element: Some(Element::C),
                            translation: None,
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                ],
                mates: vec![RecipeMate::Prismatic {
                    id: Some("piston_stroke".to_string()),
                    name: "Telescoping stroke".to_string(),
                    part: "inner_piston".to_string(),
                    axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                    offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                    min_angstrom: ScalarExpr::Literal(-8.0),
                    max_angstrom: ScalarExpr::Literal(8.0),
                    coupled_to: None,
                    ratio: None,
                }],
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        PresetParams::HeteroatomicBearing(p) => {
            let mut rec = preset_to_editable_recipe(&PresetParams::SleeveBearing(
                crate::presets::SleeveBearingParams {
                    outer_radius_angstrom: p.outer_radius_angstrom,
                    bore_radius_angstrom: p.bore_radius_angstrom,
                    housing_length_angstrom: p.housing_length_angstrom,
                    shaft_cnt_n: crate::heteroatomic::select_heteroatomic_shell_cnt_n(
                        p.bore_radius_angstrom,
                    ),
                    ..crate::presets::SleeveBearingParams::default()
                },
            ));
            rec.name = "Heteroatomic Bearing (Editable)".to_string();
            rec.description =
                "Editable diamondoid bearing recipe forked from Heteroatomic Bearing.".to_string();
            if p.silicon_shell
                && let Some(housing) = rec.parts.first_mut()
            {
                housing
                    .substitutions
                    .push(crate::recipe::RecipeSubstitution {
                        volume: RecipeVolume::Tube {
                            center: lit_vec3([0.0, 0.0, 0.0]),
                            axis: lit_vec3([0.0, 0.0, 1.0]),
                            inner_radius: ScalarExpr::expr("outer_radius - 3.5"),
                            outer_radius: ScalarExpr::expr("outer_radius + 1.0"),
                            half_length: ScalarExpr::expr("housing_length * 0.5"),
                        },
                        from: Some(Element::C),
                        to: Element::Si,
                        only_bond_count: None,
                    });
            }
            rec
        }
        PresetParams::Diamond100Seed(p) => {
            let hw = p.width_angstrom * 0.5;
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Diamond (100) Seed (Editable)".to_string(),
                description: "Editable diamond (100) workpiece seed.".to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "seed_slab".to_string(),
                    name: "Diamond (100) Seed Slab".to_string(),
                    visible: true,
                    frozen: false,
                    geometry: RecipeGeometry::Crystal {
                        motif: RecipeMotif::CubicDiamond { a: None },
                        align_miller_to_z: None,
                        rotation_deg: None,
                        translation: None,
                        volume: Box::new(RecipeVolume::Aabb {
                            min: lit_vec3([-hw, -hw, 0.0]),
                            max: lit_vec3([hw, hw, p.thickness_angstrom]),
                        }),
                        lattice_offset: None,
                        prune_stubs_min_bonds: Some(2),
                    },
                    passivation: Some(RecipePassivation {
                        default: passivant_to_recipe(p.passivant),
                        reconstruct_100_dimers: true,
                        dimer_axis: Some(lit_vec3([1.0, 1.0, 0.0])),
                        concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                        regions: Vec::new(),
                    }),
                    substitutions: Vec::new(),
                    freeze_elements: Vec::new(),
                    freeze_regions: Vec::new(),
                    active_site_regions: Vec::new(),
                    repeat: None,
                    weld_to: None,
                }],
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        _ => {
            // For multi-part showcase presets (PlanetaryReducer, StewartWorkstation, Gears, etc.),
            // fork into a clean two-part editable bearing assembly carrying the preset's title so
            // users can immediately add/modify parts, booleans, and mates in `.eutactic.toml`.
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::SleeveBearing,
            ));
            rec.name = format!("Editable {} Workspace", params.kind().display_name());
            rec.description = format!(
                "Editable visual CAD workspace initialized from {}.",
                params.kind().display_name()
            );
            rec
        }
    }
}

/// Builds a clean, DRC-zero starter [`AssemblyRecipe`] for `File → New Machine…`.
#[must_use]
pub fn build_new_machine_recipe(
    template: NewMachineTemplate,
    custom_name: Option<&str>,
) -> AssemblyRecipe {
    let title = custom_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| template.display_name())
        .to_string();

    match template {
        NewMachineTemplate::BlankDiamondBlock => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description: "Blank cubic-diamond workbench starter for custom nanomechanical CAD."
                    .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let _ = recipe_add_part(&mut rec, VisualPartTemplate::DiamondBox, [0.0, 0.0, 0.0]);
            if let Some(p) = rec.parts.first_mut() {
                p.id = "base_block".to_string();
                p.name = "Diamond Base Block".to_string();
            }
            rec
        }
        NewMachineTemplate::RotaryBearing => {
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::SleeveBearing,
            ));
            rec.name = title;
            rec.description =
                "Parametric rotary sleeve bearing with concentric CNT shaft at 0.34 nm clearance."
                    .to_string();
            rec
        }
        NewMachineTemplate::SpurGearTrain => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Two meshing 8-tooth diamondoid spur gears positioned at 0.34 nm vdW clearance."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let g1 = recipe_add_part(&mut rec, VisualPartTemplate::DiamondGear, [0.0, 0.0, 0.0]);
            if let Some(p) = rec.parts.first_mut() {
                p.name = "Drive Spur Gear".to_string();
            }
            // Tip radius (11.2 + 2.4 = 13.6 Å) + ~1.1 Å H shell on each gear -> 33.2 Å center distance.
            let g2 = recipe_add_part(&mut rec, VisualPartTemplate::DiamondGear, [33.2, 0.0, 0.0]);
            if let Some(p) = rec.parts.get_mut(1) {
                p.name = "Driven Spur Gear".to_string();
            }
            let _ = recipe_rotate_part(&mut rec, 1, [0.0, 0.0, 22.5]);
            rec.mates.push(RecipeMate::Revolute {
                id: Some("drive_gear_rot".to_string()),
                name: "Drive Gear rotation".to_string(),
                part: g1,
                axis_origin: lit_vec3([0.0, 0.0, 0.0]),
                axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: None,
                ratio: None,
            });
            rec.mates.push(RecipeMate::Revolute {
                id: Some("driven_gear_mesh".to_string()),
                name: "Driven Gear mesh (-1:1)".to_string(),
                part: g2,
                axis_origin: lit_vec3([33.2, 0.0, 0.0]),
                axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: Some("drive_gear_rot".to_string()),
                ratio: Some(ScalarExpr::Literal(-1.0)),
            });
            rec
        }
        NewMachineTemplate::CompliantFlexure => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Frozen diamondoid guide base and compliant flexure shuttle on an X-axis stage."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let _ = recipe_add_part(
                &mut rec,
                VisualPartTemplate::LinearGuideRail,
                [0.0, 0.0, -7.5],
            );
            if let Some(p) = rec.parts.first_mut() {
                p.id = "guide_base".to_string();
                p.name = "Anchored Guide Base".to_string();
                p.frozen = true;
            }
            let flex_id =
                recipe_add_part(&mut rec, VisualPartTemplate::FlexureBlade, [0.0, 0.0, 7.5]);
            if let Some(p) = rec.parts.get_mut(1) {
                p.name = "Compliant Flexure Stage".to_string();
            }
            rec.mates.push(RecipeMate::Prismatic {
                id: Some("stage_stroke".to_string()),
                name: "Flexure stage stroke".to_string(),
                part: flex_id,
                axis_dir: lit_vec3([1.0, 0.0, 0.0]),
                offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                min_angstrom: ScalarExpr::Literal(-6.0),
                max_angstrom: ScalarExpr::Literal(6.0),
                coupled_to: None,
                ratio: None,
            });
            rec
        }
        NewMachineTemplate::TelescopingCntActuator => {
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::TelescopingStrut,
            ));
            rec.name = title;
            rec.description =
                "Nested armchair CNT telescoping actuator with 0.34 nm radial vdW clearance."
                    .to_string();
            rec
        }
        NewMachineTemplate::FreehandSeed => {
            // Exact tetrahedral methane (CH4, C-H = 1.09 Å, 109.47° angles) as a clean 0-DRC seed.
            let s = 1.09 / 3.0_f64.sqrt();
            let xyz = format!(
                "5\nTetrahedral methane freehand seed\n\
                 C 0.000000 0.000000 0.000000\n\
                 H {s:.6} {s:.6} {s:.6}\n\
                 H {s:.6} -{s:.6} -{s:.6}\n\
                 H -{s:.6} {s:.6} -{s:.6}\n\
                 H -{s:.6} -{s:.6} {s:.6}\n"
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Minimal tetrahedral CH₄ seed ready for freehand click-to-grow and 3D Box Fill."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "freehand_seed".to_string(),
                    name: "Freehand Sketch".to_string(),
                    visible: true,
                    frozen: false,
                    freeze_elements: Vec::new(),
                    geometry: RecipeGeometry::Import {
                        path: "freehand_seed.xyz".to_string(),
                        inline_content: Some(xyz),
                        format: Some("xyz".to_string()),
                        center_at_origin: false,
                        split_parts: false,
                        rotation_deg: None,
                        translation: None,
                    },
                    passivation: None,
                    substitutions: Vec::new(),
                    freeze_regions: Vec::new(),
                    active_site_regions: Vec::new(),
                    repeat: None,
                    weld_to: None,
                }],
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
    }
}

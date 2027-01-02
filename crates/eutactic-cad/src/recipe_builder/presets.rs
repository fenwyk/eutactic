//! Procedural preset to editable [`AssemblyRecipe`] conversion and `New Machine…` templates.

use std::collections::{BTreeMap, HashMap, HashSet};

use eutactic_core::{
    Assembly, BuildBudget, Element, InlineBond, KinematicMate, PartMeta, Passivant,
};

use crate::presets::{PresetKind, PresetParams, build_preset};
use crate::recipe::{
    AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeConcavePolicy, RecipeGeometry, RecipeMate,
    RecipeMotif, RecipeParam, RecipePart, RecipePassivantKind, RecipePassivation, RecipeVolume,
};
use crate::recipe_expr::ScalarExpr;

use super::mutations::recipe_rotate_part;
use super::parts::recipe_add_part;
use super::types::{NewMachineTemplate, VisualPartTemplate, lit_vec3, passivant_to_recipe};

/// Returns `true` when [`preset_to_editable_recipe`] produces a native analytic `Crystal`/`Cnt`
/// recipe for `kind` (supporting direct recipe-level CSG booleans and crystal volume edits).
///
/// Visual CAD authoring operations (booleans, adding/duplicating/deleting parts, passivant/anchor
/// edits) use this to decide whether to auto-fork into a recipe or mutate the live `Assembly`
/// directly so procedural showcase presets keep direct CSG editing without losing their chemistry.
#[must_use]
pub const fn preset_has_exact_recipe(kind: PresetKind) -> bool {
    matches!(
        kind,
        PresetKind::SleeveBearing
            | PresetKind::TelescopingStrut
            | PresetKind::Diamond100Seed
            | PresetKind::ConcaveChannel
    )
}

/// Converts any built-in [`PresetParams`] into a faithful, editable, git-diffable
/// [`AssemblyRecipe`] preserving the exact preset geometry, parts, mates, and sweepable `[params]`.
#[must_use]
pub fn preset_to_editable_recipe(params: &PresetParams) -> AssemblyRecipe {
    preset_to_editable_recipe_with_assembly(params, None)
}

/// Converts any built-in [`PresetParams`] into a faithful editable [`AssemblyRecipe`], reusing
/// an already-built `assembly` for part/mate metadata when available to avoid rebuilding the
/// preset on the UI thread.
#[must_use]
pub fn preset_to_editable_recipe_with_assembly(
    params: &PresetParams,
    assembly: Option<&Assembly>,
) -> AssemblyRecipe {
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
            map.insert(
                "piston_length".to_string(),
                RecipeParam {
                    value: p.piston_length_angstrom,
                    min: Some(24.0),
                    max: Some(110.0),
                    step: Some(2.0),
                    unit: Some("Å".to_string()),
                    label: Some("Piston length".to_string()),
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
                            length: ScalarExpr::expr("piston_length"),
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
        PresetParams::Diamond100Seed(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "width".to_string(),
                RecipeParam {
                    value: p.width_angstrom,
                    min: Some(10.0),
                    max: Some(36.0),
                    step: Some(1.0),
                    unit: Some("Å".to_string()),
                    label: Some("Slab width".to_string()),
                },
            );
            map.insert(
                "thickness".to_string(),
                RecipeParam {
                    value: p.thickness_angstrom,
                    min: Some(5.0),
                    max: Some(18.0),
                    step: Some(0.5),
                    unit: Some("Å".to_string()),
                    label: Some("Slab thickness".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Diamond (100) Seed (Editable)".to_string(),
                description: "Editable diamond (100) workpiece seed.".to_string(),
                max_atoms: None,
                params: map,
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
                            min: [
                                ScalarExpr::expr("-width * 0.5"),
                                ScalarExpr::expr("-width * 0.5"),
                                ScalarExpr::expr("3.2 - thickness"),
                            ],
                            max: [
                                ScalarExpr::expr("width * 0.5"),
                                ScalarExpr::expr("width * 0.5"),
                                ScalarExpr::Literal(3.2),
                            ],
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
        PresetParams::ConcaveChannel(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "span".to_string(),
                RecipeParam {
                    value: p.span_angstrom,
                    min: Some(12.0),
                    max: Some(32.0),
                    step: Some(1.0),
                    unit: Some("Å".to_string()),
                    label: Some("Channel outer span".to_string()),
                },
            );
            map.insert(
                "depth".to_string(),
                RecipeParam {
                    value: p.depth_angstrom,
                    min: Some(8.0),
                    max: Some(28.0),
                    step: Some(1.0),
                    unit: Some("Å".to_string()),
                    label: Some("Channel depth".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Concave Diamond Channel (Editable)".to_string(),
                description: "Editable L-shaped cubic-diamond concave channel.".to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "diamond_channel".to_string(),
                    name: "Diamond L-Channel".to_string(),
                    visible: true,
                    frozen: false,
                    geometry: RecipeGeometry::Crystal {
                        motif: RecipeMotif::CubicDiamond { a: None },
                        align_miller_to_z: None,
                        rotation_deg: None,
                        translation: None,
                        volume: Box::new(RecipeVolume::Subtract {
                            base: Box::new(RecipeVolume::Aabb {
                                min: [
                                    ScalarExpr::expr("-span * 0.5"),
                                    ScalarExpr::expr("-span * 0.5"),
                                    ScalarExpr::expr("-depth * 0.5"),
                                ],
                                max: [
                                    ScalarExpr::expr("span * 0.5"),
                                    ScalarExpr::expr("span * 0.5"),
                                    ScalarExpr::expr("depth * 0.5"),
                                ],
                            }),
                            cut: Box::new(RecipeVolume::Aabb {
                                min: [
                                    ScalarExpr::Literal(0.0),
                                    ScalarExpr::Literal(0.0),
                                    ScalarExpr::expr("-depth * 0.5 - 1.0"),
                                ],
                                max: [
                                    ScalarExpr::expr("span * 0.5 + 1.0"),
                                    ScalarExpr::expr("span * 0.5 + 1.0"),
                                    ScalarExpr::expr("depth * 0.5 + 1.0"),
                                ],
                            }),
                        }),
                        lattice_offset: None,
                        prune_stubs_min_bonds: Some(2),
                    },
                    passivation: Some(RecipePassivation {
                        default: passivant_to_recipe(p.passivant),
                        reconstruct_100_dimers: p.reconstruct_100_dimers,
                        dimer_axis: None,
                        concave_policy: Some(if p.bridge_concave_corners {
                            RecipeConcavePolicy::FillCarbon
                        } else {
                            RecipeConcavePolicy::FlagOnly
                        }),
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
        PresetParams::MillionAtomBenchmark => {
            let mut map = BTreeMap::new();
            map.insert(
                "cube_size".to_string(),
                RecipeParam {
                    value: 178.5,
                    min: Some(40.0),
                    max: Some(190.0),
                    step: Some(5.0),
                    unit: Some("Å".to_string()),
                    label: Some("Cube edge length".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "One-Million-Atom Benchmark (Editable)".to_string(),
                description: "Editable bulk cubic-diamond benchmark cube.".to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "bulk_diamond_cube".to_string(),
                    name: "Bulk Diamond Cube".to_string(),
                    visible: true,
                    frozen: false,
                    geometry: RecipeGeometry::Crystal {
                        motif: RecipeMotif::CubicDiamond { a: None },
                        align_miller_to_z: None,
                        rotation_deg: None,
                        translation: None,
                        volume: Box::new(RecipeVolume::Aabb {
                            min: [
                                ScalarExpr::expr("-cube_size * 0.5"),
                                ScalarExpr::expr("-cube_size * 0.5"),
                                ScalarExpr::expr("-cube_size * 0.5"),
                            ],
                            max: [
                                ScalarExpr::expr("cube_size * 0.5"),
                                ScalarExpr::expr("cube_size * 0.5"),
                                ScalarExpr::expr("cube_size * 0.5"),
                            ],
                        }),
                        lattice_offset: None,
                        prune_stubs_min_bonds: Some(0),
                    },
                    passivation: Some(RecipePassivation {
                        default: RecipePassivantKind::Bare,
                        reconstruct_100_dimers: false,
                        dimer_axis: None,
                        concave_policy: Some(RecipeConcavePolicy::FlagOnly),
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
        other => build_procedural_preset_recipe(&other, assembly),
    }
}

/// Converts any live [`Assembly`] (freehand drawing, imported structure, or directly edited preset)
/// into a faithful, self-contained editable [`AssemblyRecipe`] that preserves every part, atom,
/// element, covalent bond, frozen/visible flag, and kinematic mate, while exposing sweepable
/// placement/mate `[params]` for multi-part assemblies.
pub fn assembly_to_editable_recipe(
    assembly: &Assembly,
    selected_part: Option<u16>,
) -> Result<AssemblyRecipe, String> {
    const MAX_INLINE_SNAPSHOT_ATOMS: usize = 50_000;

    if assembly.atoms.is_empty() {
        return Err(
            "Current assembly has no atoms to fork into an editable recipe. Add a part or draw atoms first."
                .to_string(),
        );
    }
    if assembly.atoms.len() > MAX_INLINE_SNAPSHOT_ATOMS {
        return Err(format!(
            "Current assembly has {} atoms (exceeds the {MAX_INLINE_SNAPSHOT_ATOMS}-atom inline recipe snapshot limit). Save as a .eutactic project or fork an unmodified parametric preset instead.",
            assembly.atoms.len()
        ));
    }

    let mut used_slugs: HashSet<String> = HashSet::new();
    let mut pid_to_slug: HashMap<u16, String> = HashMap::new();
    let mut parts: Vec<RecipePart> = Vec::new();
    let mut part_pids: Vec<u16> = Vec::new();

    for meta in &assembly.parts {
        let mut old_to_new: Vec<Option<u32>> = vec![None; assembly.atoms.len()];
        let mut part_atoms = Vec::new();
        for (old_idx, atom) in assembly.atoms.iter().enumerate() {
            if atom.part_id == meta.id {
                let new_idx = u32::try_from(part_atoms.len())
                    .map_err(|_| "Part exceeded maximum addressable atom index.".to_string())?;
                old_to_new[old_idx] = Some(new_idx);
                let mut cloned = atom.clone();
                cloned.part_id = 0;
                part_atoms.push(cloned);
            }
        }
        if part_atoms.is_empty() {
            continue;
        }
        for atom in &mut part_atoms {
            let remapped: Vec<InlineBond> = atom
                .bonds
                .iter()
                .filter_map(|b| {
                    old_to_new
                        .get(b.target())
                        .copied()
                        .flatten()
                        .and_then(|nt| InlineBond::new(nt, b.order()))
                })
                .collect();
            atom.bonds.clear();
            for b in remapped {
                atom.bonds.push(b);
            }
        }

        let mut part_asm = Assembly::new(meta.name.clone());
        part_asm.atoms = part_atoms;
        part_asm.parts.push(PartMeta {
            id: 0,
            name: meta.name.clone(),
            material_summary: meta.material_summary.clone(),
            visible: meta.visible,
            frozen: meta.frozen,
        });

        let mol2 = eutactic_phys::export_mol2_string(&part_asm).map_err(|e| {
            format!(
                "Failed to serialize part '{}' for recipe fork: {e}",
                meta.name
            )
        })?;
        let slug = unique_slug_in_set(&meta.name, &mut used_slugs, parts.len());
        pid_to_slug.insert(meta.id, slug.clone());
        part_pids.push(meta.id);
        parts.push(RecipePart {
            id: slug.clone(),
            name: meta.name.clone(),
            visible: meta.visible,
            frozen: meta.frozen,
            geometry: RecipeGeometry::Import {
                path: format!("{slug}.mol2"),
                inline_content: Some(mol2),
                format: Some("mol2".to_string()),
                center_at_origin: false,
                split_parts: false,
                rotation_deg: None,
                translation: None,
            },
            passivation: None,
            substitutions: Vec::new(),
            freeze_elements: Vec::new(),
            freeze_regions: Vec::new(),
            active_site_regions: Vec::new(),
            repeat: None,
            weld_to: None,
        });
    }

    if parts.is_empty() {
        return Err("Current assembly has no non-empty parts to fork into a recipe.".to_string());
    }

    let mut mates = convert_assembly_mates(assembly, &pid_to_slug);
    let mut params_map: BTreeMap<String, RecipeParam> = BTreeMap::new();

    // For multi-part assemblies, bind sweepable zero-default translation offsets (and any
    // revolute/prismatic mate coordinate) to the primary movable part so Design Sweep works
    // immediately while preserving 100% identical resting geometry at default values.
    if parts.len() >= 2 {
        let target_idx = choose_sweep_target_part_idx(&parts, &part_pids, assembly, selected_part);
        let target_slug = parts[target_idx].id.clone();
        let target_name = parts[target_idx].name.clone();

        params_map.insert(
            "part_shift_x".to_string(),
            RecipeParam {
                value: 0.0,
                min: Some(-4.0),
                max: Some(4.0),
                step: Some(0.25),
                unit: Some("Å".to_string()),
                label: Some(format!("{target_name} X shift")),
            },
        );
        params_map.insert(
            "part_shift_y".to_string(),
            RecipeParam {
                value: 0.0,
                min: Some(-4.0),
                max: Some(4.0),
                step: Some(0.25),
                unit: Some("Å".to_string()),
                label: Some(format!("{target_name} Y shift")),
            },
        );
        params_map.insert(
            "part_shift_z".to_string(),
            RecipeParam {
                value: 0.0,
                min: Some(-4.0),
                max: Some(4.0),
                step: Some(0.25),
                unit: Some("Å".to_string()),
                label: Some(format!("{target_name} Z shift")),
            },
        );
        if let RecipeGeometry::Import { translation, .. } = &mut parts[target_idx].geometry {
            *translation = Some([
                ScalarExpr::expr("part_shift_x"),
                ScalarExpr::expr("part_shift_y"),
                ScalarExpr::expr("part_shift_z"),
            ]);
        }

        // Also expose the primary movable mate on the target part (if any) as a sweepable axis.
        for mate in &mut mates {
            match mate {
                RecipeMate::Revolute {
                    part,
                    name,
                    angle_deg,
                    min_deg,
                    max_deg,
                    ..
                } if part == &target_slug => {
                    let cur = match angle_deg {
                        Some(ScalarExpr::Literal(v)) => *v,
                        _ => 0.0,
                    };
                    let lo = match min_deg {
                        ScalarExpr::Literal(v) => *v,
                        _ => -180.0,
                    };
                    let hi = match max_deg {
                        ScalarExpr::Literal(v) => *v,
                        _ => 180.0,
                    };
                    params_map.insert(
                        "mate_angle_deg".to_string(),
                        RecipeParam {
                            value: cur,
                            min: Some(lo),
                            max: Some(hi),
                            step: Some(5.0),
                            unit: Some("°".to_string()),
                            label: Some(name.clone()),
                        },
                    );
                    *angle_deg = Some(ScalarExpr::expr("mate_angle_deg"));
                    break;
                }
                RecipeMate::Prismatic {
                    part,
                    name,
                    offset_angstrom,
                    min_angstrom,
                    max_angstrom,
                    ..
                } if part == &target_slug => {
                    let cur = match offset_angstrom {
                        Some(ScalarExpr::Literal(v)) => *v,
                        _ => 0.0,
                    };
                    let lo = match min_angstrom {
                        ScalarExpr::Literal(v) => *v,
                        _ => -8.0,
                    };
                    let hi = match max_angstrom {
                        ScalarExpr::Literal(v) => *v,
                        _ => 8.0,
                    };
                    params_map.insert(
                        "mate_stroke".to_string(),
                        RecipeParam {
                            value: cur,
                            min: Some(lo),
                            max: Some(hi),
                            step: Some(0.25),
                            unit: Some("Å".to_string()),
                            label: Some(name.clone()),
                        },
                    );
                    *offset_angstrom = Some(ScalarExpr::expr("mate_stroke"));
                    break;
                }
                _ => {}
            }
        }
    }

    let base_title = if assembly.name.trim().is_empty() {
        "Current Assembly".to_string()
    } else {
        assembly.name.trim().to_string()
    };
    let name = if base_title.ends_with("(Editable)") {
        base_title.clone()
    } else {
        format!("{base_title} (Editable)")
    };

    Ok(AssemblyRecipe {
        schema_version: RECIPE_SCHEMA_VERSION,
        name,
        description: format!(
            "Editable recipe forked directly from the active '{base_title}' assembly ({} parts, {} atoms).",
            parts.len(),
            assembly.atoms.len()
        ),
        max_atoms: None,
        params: params_map,
        locals: BTreeMap::new(),
        parts,
        mates,
        machine: None,
        camera: None,
        base_dir: None,
    })
}

fn passivant_option_str(p: Passivant) -> &'static str {
    match p {
        Passivant::Hydrogen => "hydrogen",
        Passivant::Fluorine => "fluorine",
        Passivant::Chlorine => "chlorine",
        Passivant::BareActiveSite => "bare",
    }
}

fn unique_slug_in_set(raw: &str, used: &mut HashSet<String>, fallback_idx: usize) -> String {
    let mut base = String::new();
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            base.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !base.is_empty() && !prev_underscore {
            base.push('_');
            prev_underscore = true;
        }
        if base.len() >= 28 {
            break;
        }
    }
    let clean = base.trim_matches('_');
    let stem = if clean.is_empty() {
        format!("part_{}", fallback_idx + 1)
    } else {
        clean.to_string()
    };
    if used.insert(stem.clone()) {
        return stem;
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{stem}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

fn choose_sweep_target_part_idx(
    parts: &[RecipePart],
    part_pids: &[u16],
    assembly: &Assembly,
    selected_part: Option<u16>,
) -> usize {
    if let Some(sel_pid) = selected_part
        && let Some(idx) = part_pids.iter().position(|&pid| pid == sel_pid)
        && !parts[idx].frozen
    {
        return idx;
    }
    for mate in &assembly.mates {
        if !matches!(mate, KinematicMate::Fixed { .. })
            && let Some(idx) = part_pids.iter().position(|&pid| pid == mate.part_id())
        {
            return idx;
        }
    }
    if let Some(idx) = parts.iter().position(|p| !p.frozen) {
        return idx;
    }
    if let Some(sel_pid) = selected_part
        && let Some(idx) = part_pids.iter().position(|&pid| pid == sel_pid)
    {
        return idx;
    }
    1.min(parts.len().saturating_sub(1))
}

fn convert_assembly_mates(
    assembly: &Assembly,
    pid_to_slug: &HashMap<u16, String>,
) -> Vec<RecipeMate> {
    let mut used_mate_ids: HashSet<String> = HashSet::new();
    let mut mate_ids: Vec<Option<String>> = Vec::with_capacity(assembly.mates.len());
    for (idx, mate) in assembly.mates.iter().enumerate() {
        if pid_to_slug.contains_key(&mate.part_id()) {
            mate_ids.push(Some(unique_slug_in_set(
                mate.name(),
                &mut used_mate_ids,
                idx,
            )));
        } else {
            mate_ids.push(None);
        }
    }

    let mut out = Vec::new();
    for (idx, mate) in assembly.mates.iter().enumerate() {
        let Some(part_slug) = pid_to_slug.get(&mate.part_id()).cloned() else {
            continue;
        };
        let mate_id = mate_ids.get(idx).cloned().flatten();
        let coupling = assembly
            .mate_couplings
            .iter()
            .find(|c| c.follower_mate_idx == idx)
            .and_then(|c| {
                mate_ids
                    .get(c.driver_mate_idx)
                    .cloned()
                    .flatten()
                    .map(|drv| (drv, c.ratio))
            });
        let (coupled_to, ratio) = match coupling {
            Some((drv, r)) => (Some(drv), Some(ScalarExpr::Literal(r))),
            None => (None, None),
        };
        let recipe_mate = match mate {
            KinematicMate::Fixed { name, .. } => RecipeMate::Fixed {
                id: mate_id,
                name: name.clone(),
                part: part_slug,
            },
            KinematicMate::Revolute {
                name,
                axis_origin,
                axis_dir,
                angle_deg,
                min_deg,
                max_deg,
                ..
            } => RecipeMate::Revolute {
                id: mate_id,
                name: name.clone(),
                part: part_slug,
                axis_origin: lit_vec3(axis_origin.to_array()),
                axis_dir: lit_vec3(axis_dir.to_array()),
                angle_deg: Some(ScalarExpr::Literal(*angle_deg)),
                min_deg: ScalarExpr::Literal(*min_deg),
                max_deg: ScalarExpr::Literal(*max_deg),
                coupled_to,
                ratio,
            },
            KinematicMate::Prismatic {
                name,
                axis_dir,
                offset_angstrom,
                min_angstrom,
                max_angstrom,
                ..
            } => RecipeMate::Prismatic {
                id: mate_id,
                name: name.clone(),
                part: part_slug,
                axis_dir: lit_vec3(axis_dir.to_array()),
                offset_angstrom: Some(ScalarExpr::Literal(*offset_angstrom)),
                min_angstrom: ScalarExpr::Literal(*min_angstrom),
                max_angstrom: ScalarExpr::Literal(*max_angstrom),
                coupled_to,
                ratio,
            },
            KinematicMate::Helical {
                name,
                axis_origin,
                axis_dir,
                pitch_angstrom,
                turns,
                min_turns,
                max_turns,
                ..
            } => RecipeMate::Helical {
                id: mate_id,
                name: name.clone(),
                part: part_slug,
                axis_origin: lit_vec3(axis_origin.to_array()),
                axis_dir: lit_vec3(axis_dir.to_array()),
                pitch_angstrom: ScalarExpr::Literal(*pitch_angstrom),
                turns: Some(ScalarExpr::Literal(*turns)),
                min_turns: ScalarExpr::Literal(*min_turns),
                max_turns: ScalarExpr::Literal(*max_turns),
                coupled_to,
                ratio,
            },
        };
        out.push(recipe_mate);
    }
    out
}

fn build_procedural_preset_recipe(
    params: &PresetParams,
    existing_assembly: Option<&Assembly>,
) -> AssemblyRecipe {
    let kind = params.kind();
    let slug = kind.cli_slug().to_string();
    let mut recipe_params: BTreeMap<String, RecipeParam> = BTreeMap::new();
    let mut preset_options: BTreeMap<String, String> = BTreeMap::new();

    let mut add_param =
        |key: &str, value: f64, min: f64, max: f64, step: f64, unit: Option<&str>, label: &str| {
            recipe_params.insert(
                key.to_string(),
                RecipeParam {
                    value,
                    min: Some(min),
                    max: Some(max),
                    step: Some(step),
                    unit: unit.map(str::to_string),
                    label: Some(label.to_string()),
                },
            );
        };

    match *params {
        PresetParams::HeteroatomicBearing(p) => {
            add_param(
                "outer_radius",
                p.outer_radius_angstrom,
                19.0,
                28.0,
                0.5,
                Some("Å"),
                "Housing outer radius",
            );
            add_param(
                "bore_radius",
                p.bore_radius_angstrom,
                12.5,
                17.5,
                0.25,
                Some("Å"),
                "Bore radius",
            );
            add_param(
                "housing_length",
                p.housing_length_angstrom,
                24.0,
                48.0,
                1.0,
                Some("Å"),
                "Housing length",
            );
            preset_options.insert("oxygen_stripes".to_string(), p.oxygen_stripes.to_string());
            preset_options.insert("silicon_shell".to_string(), p.silicon_shell.to_string());
        }
        PresetParams::StewartArm(p) => {
            add_param(
                "base_radius",
                p.base_radius_angstrom,
                44.0,
                115.0,
                2.0,
                Some("Å"),
                "Base ring radius",
            );
            add_param(
                "platform_radius",
                p.platform_radius_angstrom,
                30.0,
                82.0,
                2.0,
                Some("Å"),
                "Platform radius",
            );
            add_param(
                "arm_height",
                p.arm_height_angstrom,
                54.0,
                165.0,
                2.0,
                Some("Å"),
                "Neutral arm height",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::ReactiveSubbox(p) => {
            add_param(
                "patch_radius",
                p.patch_radius_angstrom,
                6.5,
                12.0,
                0.5,
                Some("Å"),
                "Workpiece patch radius",
            );
            add_param(
                "approach_gap",
                p.approach_gap_angstrom,
                2.0,
                4.5,
                0.15,
                Some("Å"),
                "Tip approach clearance",
            );
            preset_options.insert("scenario".to_string(), p.scenario.cli_slug().to_string());
            preset_options.insert("arm_scale".to_string(), p.arm_scale.cli_slug().to_string());
        }
        PresetParams::PlanetaryReducer(p) => {
            add_param(
                "sun_teeth",
                f64::from(p.sun_teeth),
                9.0,
                15.0,
                3.0,
                None,
                "Sun gear teeth",
            );
            preset_options.insert("full_scale".to_string(), p.full_scale_100k.to_string());
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::StewartWorkstation(p) => {
            add_param(
                "carousel_pockets",
                f64::from(p.carousel_pockets),
                4.0,
                8.0,
                1.0,
                None,
                "Carousel feedstock pockets",
            );
            preset_options.insert("full_scale".to_string(), p.full_scale_20nm.to_string());
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::Pdk0Interlock(p) => {
            add_param(
                "rod_width",
                p.rod_width_angstrom,
                7.0,
                14.0,
                0.5,
                Some("Å"),
                "Rod width",
            );
            add_param(
                "rod_length",
                p.rod_length_angstrom,
                24.0,
                48.0,
                1.0,
                Some("Å"),
                "Rod length",
            );
            add_param(
                "initial_gap",
                p.initial_gap_angstrom,
                2.8,
                4.8,
                0.2,
                Some("Å"),
                "Resting steric gap",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::Pdk1Rotary(p) => {
            add_param(
                "arm_length",
                p.arm_length_angstrom,
                15.0,
                26.0,
                0.5,
                Some("Å"),
                "Balance-link arm length",
            );
            add_param(
                "bore_radius",
                p.bore_radius_angstrom,
                7.5,
                12.0,
                0.25,
                Some("Å"),
                "Rotary bore radius",
            );
            add_param(
                "pivot_cnt_n",
                f64::from(p.pivot_cnt_n),
                5.0,
                8.0,
                1.0,
                None,
                "Pivot CNT index (n,n)",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::FlexureHinge(p) => {
            add_param(
                "blade_length",
                p.blade_length_angstrom,
                10.0,
                24.0,
                0.5,
                Some("Å"),
                "Flexure blade length",
            );
            add_param(
                "blade_thickness",
                p.blade_thickness_angstrom,
                4.0,
                8.5,
                0.25,
                Some("Å"),
                "Flexure blade thickness",
            );
            add_param(
                "depth",
                p.depth_angstrom,
                8.0,
                18.0,
                0.5,
                Some("Å"),
                "Hinge depth",
            );
            add_param(
                "tip_deflection",
                p.tip_deflection_angstrom,
                -2.5,
                2.5,
                0.25,
                Some("Å"),
                "Tip deflection",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::InvoluteGear(p) => {
            add_param(
                "pitch_radius",
                p.pitch_radius_angstrom,
                11.0,
                20.0,
                0.5,
                Some("Å"),
                "Gear pitch radius",
            );
            add_param(
                "tooth_count",
                f64::from(p.tooth_count),
                6.0,
                12.0,
                1.0,
                None,
                "Tooth count",
            );
            add_param(
                "face_width",
                p.face_width_angstrom,
                7.2,
                14.4,
                0.6,
                Some("Å"),
                "Gear face width",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        PresetParams::OrthogonalGears(p) => {
            add_param(
                "face_width",
                p.face_width_angstrom,
                6.4,
                10.0,
                0.4,
                Some("Å"),
                "Gear face width",
            );
            add_param(
                "bearing_cnt_n",
                f64::from(p.bearing_cnt_n),
                10.0,
                16.0,
                1.0,
                None,
                "Axle CNT index (n,n)",
            );
            add_param(
                "tooth_count",
                f64::from(p.tooth_count),
                6.0,
                10.0,
                1.0,
                None,
                "Tooth count",
            );
            preset_options.insert(
                "passivant".to_string(),
                passivant_option_str(p.passivant).to_string(),
            );
        }
        _ => {}
    }

    let preset_param_bindings: BTreeMap<String, ScalarExpr> = recipe_params
        .keys()
        .map(|k| (k.clone(), ScalarExpr::expr(k.clone())))
        .collect();

    let owned_asm;
    let src_asm: Option<&Assembly> = if let Some(asm) = existing_assembly {
        Some(asm)
    } else {
        owned_asm = build_preset(params, &BuildBudget::default())
            .ok()
            .map(|out| out.assembly);
        owned_asm.as_ref()
    };

    let mut used_slugs: HashSet<String> = HashSet::new();
    let mut pid_to_slug: HashMap<u16, String> = HashMap::new();
    let mut parts: Vec<RecipePart> = Vec::new();

    if let Some(asm) = src_asm {
        for (part_index, meta) in asm.parts.iter().enumerate() {
            let part_slug = unique_slug_in_set(&meta.name, &mut used_slugs, part_index);
            pid_to_slug.insert(meta.id, part_slug.clone());
            parts.push(RecipePart {
                id: part_slug,
                name: meta.name.clone(),
                visible: meta.visible,
                frozen: meta.frozen,
                geometry: RecipeGeometry::PresetPart {
                    preset: slug.clone(),
                    part_index,
                    preset_params: preset_param_bindings.clone(),
                    preset_options: preset_options.clone(),
                    rotation_deg: None,
                    translation: None,
                },
                passivation: None,
                substitutions: Vec::new(),
                freeze_elements: Vec::new(),
                freeze_regions: Vec::new(),
                active_site_regions: Vec::new(),
                repeat: None,
                weld_to: None,
            });
        }
    }

    if parts.is_empty() {
        parts.push(RecipePart {
            id: "part_1".to_string(),
            name: kind.display_name().to_string(),
            visible: true,
            frozen: false,
            geometry: RecipeGeometry::PresetPart {
                preset: slug,
                part_index: 0,
                preset_params: preset_param_bindings,
                preset_options,
                rotation_deg: None,
                translation: None,
            },
            passivation: None,
            substitutions: Vec::new(),
            freeze_elements: Vec::new(),
            freeze_regions: Vec::new(),
            active_site_regions: Vec::new(),
            repeat: None,
            weld_to: None,
        });
    }

    let mates = src_asm
        .map(|asm| convert_assembly_mates(asm, &pid_to_slug))
        .unwrap_or_default();

    AssemblyRecipe {
        schema_version: RECIPE_SCHEMA_VERSION,
        name: format!("{} (Editable)", kind.display_name()),
        description: format!(
            "Editable parametric recipe forked from {}.",
            kind.display_name()
        ),
        max_atoms: None,
        params: recipe_params,
        locals: BTreeMap::new(),
        parts,
        mates,
        machine: None,
        camera: None,
        base_dir: None,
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

//! Visual part creation, shape-fill materialization, polar arrays, and live part inspection.

use std::collections::BTreeMap;

use eutactic_core::{Assembly, Element};
use glam::DVec3;

use crate::recipe::{
    AssemblyRecipe, RecipeConcavePolicy, RecipeGeometry, RecipeMotif, RecipePart,
    RecipePassivantKind, RecipePassivation, RecipeRepeat, RecipeVolume,
};
use crate::recipe_expr::{ScalarExpr, eval_expr_str, eval_vec3};

use super::mutations::recipe_translate_part;
use super::types::{
    CsgFeatureItem, EditablePartGeometry, PartInspectorSnapshot, ShapeFillKind, ShapeFillMode,
    ShapeFillSpec, SurfaceRuleItem, VisualPartTemplate, lit_vec3, unique_part_slug,
};

/// Appends a parametric crystal part matching `spec` (`Box`, `Cylinder`, or `Sphere`, solid or
/// hollow shell) to `recipe` and returns its unique part slug `id`.
pub fn recipe_add_shape_fill_part(
    recipe: &mut AssemblyRecipe,
    spec: &ShapeFillSpec,
) -> Result<String, String> {
    if spec
        .half_extents_a
        .iter()
        .any(|v| !v.is_finite() || v.abs() < 1.5)
    {
        return Err(
            "Shape dimensions must be at least 3.0 Å across to enclose crystal lattice atoms."
                .to_string(),
        );
    }
    let base_slug = match (spec.kind, spec.mode) {
        (ShapeFillKind::Box, ShapeFillMode::HollowShell) => "hollow_box",
        (ShapeFillKind::Box, _) => "filled_box",
        (ShapeFillKind::Cylinder, ShapeFillMode::HollowShell) => "hollow_cylinder",
        (ShapeFillKind::Cylinder, _) => "filled_cylinder",
        (ShapeFillKind::Sphere, ShapeFillMode::HollowShell) => "hollow_sphere",
        (ShapeFillKind::Sphere, _) => "filled_sphere",
    };
    let id = unique_part_slug(recipe, base_slug);
    let prefix = if spec.mode == ShapeFillMode::HollowShell {
        "Hollow"
    } else {
        "Filled"
    };
    let name = format!("{prefix} {} ({id})", spec.kind.display_name());
    let has_center = spec.center_a.iter().any(|&v| v.abs() > 1.0e-6);
    let local_spec = ShapeFillSpec {
        center_a: [0.0, 0.0, 0.0],
        ..spec.clone()
    };
    let volume = Box::new(local_spec.to_recipe_volume());
    let translation = has_center.then(|| lit_vec3(spec.center_a));
    recipe.parts.push(RecipePart {
        id: id.clone(),
        name,
        visible: true,
        frozen: spec.frozen,
        freeze_elements: Vec::new(),
        geometry: RecipeGeometry::Crystal {
            motif: spec.motif.clone(),
            align_miller_to_z: None,
            rotation_deg: None,
            translation,
            volume,
            lattice_offset: None,
            prune_stubs_min_bonds: Some(2),
        },
        passivation: Some(RecipePassivation {
            default: spec.passivant,
            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
            reconstruct_100_dimers: false,
            dimer_axis: None,
            regions: Vec::new(),
        }),
        substitutions: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat: None,
        weld_to: None,
    });
    Ok(id)
}

/// Subtracts the 3D reference shape `spec` from the crystal part at `part_idx` (`base \ shape`).
pub fn recipe_carve_shape_from_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    spec: &ShapeFillSpec,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Select a crystal part to carve.".to_string());
    };
    let RecipeGeometry::Crystal {
        volume,
        translation,
        rotation_deg,
        ..
    } = &mut part.geometry
    else {
        return Err(
            "Carve Cut applies to crystal parts (select a diamond, silicon, or SiC part)."
                .to_string(),
        );
    };
    // Convert world-space carve center into the target part's local coordinates when the part's
    // `volume` is in local space (i.e. not already carrying an identical outer `Transform`).
    let vol_has_matching_xform = matches!(
        volume.as_ref(),
        RecipeVolume::Transform {
            translation: vt,
            rotation_deg: vr,
            ..
        } if vt == translation && vr == rotation_deg
    );
    let mut carve_spec = ShapeFillSpec {
        mode: ShapeFillMode::SolidCrystal,
        ..spec.clone()
    };
    if !vol_has_matching_xform {
        let part_t = translation
            .as_ref()
            .and_then(|t| eval_vec3(t, &env).ok())
            .unwrap_or(DVec3::ZERO);
        let part_r = rotation_deg
            .as_ref()
            .and_then(|r| eval_vec3(r, &env).ok())
            .map_or(glam::DQuat::IDENTITY, |deg| {
                glam::DQuat::from_euler(
                    glam::EulerRot::XYZ,
                    deg.x.to_radians(),
                    deg.y.to_radians(),
                    deg.z.to_radians(),
                )
            });
        let local_c = part_r.inverse() * (DVec3::from_array(spec.center_a) - part_t);
        carve_spec.center_a = [local_c.x, local_c.y, local_c.z];
    }
    let solid_cut = carve_spec.to_recipe_volume();
    let prev = std::mem::replace(
        volume,
        Box::new(RecipeVolume::Sphere {
            center: lit_vec3([0.0, 0.0, 0.0]),
            radius: ScalarExpr::Literal(1.0),
        }),
    );
    **volume = RecipeVolume::Subtract {
        base: prev,
        cut: Box::new(solid_cut),
    };
    Ok(format!(
        "Carved {} from '{}'",
        spec.kind.display_name(),
        part.name
    ))
}

/// Materializes a standalone passivated crystal part directly from `spec` without requiring a
/// declarative recipe (used when box-filling inside a pure freehand canvas).
pub fn materialize_shape_fill_standalone(
    spec: &ShapeFillSpec,
    part_id: u16,
    part_name: &str,
    budget: &eutactic_core::BuildBudget,
) -> Result<Assembly, eutactic_core::MaterializeError> {
    let (motif, mat_label) = match &spec.motif {
        RecipeMotif::CubicDiamond { a } => {
            let a_val = a
                .as_ref()
                .and_then(|e| match e {
                    ScalarExpr::Literal(v) => Some(*v),
                    _ => None,
                })
                .unwrap_or(3.567);
            (eutactic_core::Motif::cubic_diamond(a_val), "Diamond")
        }
        RecipeMotif::Silicon { .. } => (eutactic_core::Motif::silicon(), "Silicon"),
        RecipeMotif::Sic3c { .. } => (eutactic_core::Motif::sic_3c(), "3C-SiC"),
        RecipeMotif::Lonsdaleite => (eutactic_core::Motif::lonsdaleite(), "Lonsdaleite"),
        RecipeMotif::Custom { .. } => (eutactic_core::Motif::cubic_diamond(3.567), "Diamond"),
    };
    let mut frame = eutactic_core::CrystalFrame::new(motif);
    frame.transform.translation = DVec3::from_array(spec.center_a);
    let vol = spec.to_volume_expr();
    let mut atoms = eutactic_core::materialize_crystal(&frame, &vol, part_id, 1, budget)?;
    let mut next_uid = atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    if atoms.is_empty() {
        return Err(eutactic_core::MaterializeError::InvalidParameters(
            "Reference shape enclosed zero crystal atoms; enlarge the shape slightly.".to_string(),
        ));
    }
    crate::presets::prune_undercoordinated_stubs(&mut atoms, part_id, 2);
    eutactic_core::infer_part_bonds(&mut atoms, part_id);
    let passivant = match spec.passivant {
        RecipePassivantKind::Hydrogen => eutactic_core::Passivant::Hydrogen,
        RecipePassivantKind::Fluorine => eutactic_core::Passivant::Fluorine,
        RecipePassivantKind::Chlorine => eutactic_core::Passivant::Chlorine,
        RecipePassivantKind::Bare => eutactic_core::Passivant::BareActiveSite,
    };
    let pass_opts = eutactic_core::PassivationOptions {
        default_passivant: passivant,
        ..eutactic_core::PassivationOptions::default()
    };
    let _ = eutactic_core::passivate_part(&mut atoms, part_id, &pass_opts, &mut next_uid, budget)?;
    if spec.frozen {
        for a in &mut atoms {
            a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
        }
    }
    let mut asm = Assembly::new(part_name);
    asm.parts.push(eutactic_core::PartMeta {
        id: part_id,
        name: part_name.to_string(),
        material_summary: mat_label.to_string(),
        visible: true,
        frozen: spec.frozen,
    });
    asm.atoms = atoms;
    asm.next_stable_id = next_uid;
    Ok(asm)
}

/// Helper building a parametric diamondoid spur gear volume (`hub + N radial teeth`).
pub(super) fn build_gear_volume(
    hub_radius_a: f64,
    teeth: u32,
    tooth_radius_a: f64,
    thickness_a: f64,
) -> RecipeVolume {
    let n = teeth.clamp(4, 24);
    let hub_r = hub_radius_a.clamp(5.0, 40.0);
    let tr = tooth_radius_a.clamp(1.6, 8.0);
    let half_h = (thickness_a * 0.5).clamp(2.5, 25.0);
    let orbit_r = hub_r + tr * 0.50;
    let hub = RecipeVolume::Cylinder {
        center: lit_vec3([0.0, 0.0, 0.0]),
        axis: lit_vec3([0.0, 0.0, 1.0]),
        radius: ScalarExpr::Literal(hub_r),
        half_length: ScalarExpr::Literal(half_h),
    };
    let mut items = Vec::with_capacity((n as usize) + 1);
    items.push(hub);
    for k in 0..n {
        let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n);
        items.push(RecipeVolume::Cylinder {
            center: lit_vec3([orbit_r * ang.cos(), orbit_r * ang.sin(), 0.0]),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            radius: ScalarExpr::Literal(tr),
            half_length: ScalarExpr::Literal((half_h - 0.3).max(2.2)),
        });
    }
    RecipeVolume::Union { items }
}

/// Appends a new visual CAD primitive part to `recipe` at `offset_a` and returns its unique slug `id`.
pub fn recipe_add_part(
    recipe: &mut AssemblyRecipe,
    template: VisualPartTemplate,
    offset_a: [f64; 3],
) -> String {
    recipe_add_part_with_reference(recipe, template, offset_a, None)
}

/// Appends a visual CAD part with an optional reference radius (`Å`) for [`VisualPartTemplate::AutoFitCntSleeve`].
pub fn recipe_add_part_with_reference(
    recipe: &mut AssemblyRecipe,
    template: VisualPartTemplate,
    offset_a: [f64; 3],
    around_radius_a: Option<f64>,
) -> String {
    let base_slug = match template {
        VisualPartTemplate::DiamondCylinder => "cylinder",
        VisualPartTemplate::DiamondTube => "housing_tube",
        VisualPartTemplate::DiamondBox => "block",
        VisualPartTemplate::DiamondCone => "cone",
        VisualPartTemplate::ChiralCnt => "cnt_shaft",
        VisualPartTemplate::DiamondGear => "gear",
        VisualPartTemplate::AutoFitCntSleeve => "cnt_sleeve",
        VisualPartTemplate::FlexureBlade => "flexure_blade",
        VisualPartTemplate::LinearGuideRail => "guide_rail",
    };
    let id = unique_part_slug(recipe, base_slug);
    let name = format!("{} ({id})", template.display_name());
    let has_offset = offset_a.iter().any(|&v| v.abs() > 1.0e-6);
    let translation = has_offset.then(|| lit_vec3(offset_a));

    let wrap_offset = |vol: RecipeVolume| -> Box<RecipeVolume> {
        if has_offset {
            Box::new(RecipeVolume::Transform {
                inner: Box::new(vol),
                translation: Some(lit_vec3(offset_a)),
                rotation_deg: None,
            })
        } else {
            Box::new(vol)
        }
    };

    let (geometry, repeat) = match template {
        VisualPartTemplate::DiamondCylinder => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Cylinder {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    radius: ScalarExpr::Literal(7.5),
                    half_length: ScalarExpr::Literal(9.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondTube => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Tube {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    inner_radius: ScalarExpr::Literal(10.2),
                    outer_radius: ScalarExpr::Literal(18.0),
                    half_length: ScalarExpr::Literal(12.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondBox => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Aabb {
                    min: lit_vec3([-8.0, -8.0, -6.0]),
                    max: lit_vec3([8.0, 8.0, 6.0]),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondCone => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Cone {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    base_radius: ScalarExpr::Literal(9.0),
                    top_radius: ScalarExpr::Literal(4.2),
                    half_length: ScalarExpr::Literal(8.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::ChiralCnt => (
            RecipeGeometry::Cnt {
                n: Some(ScalarExpr::Literal(10.0)),
                m: Some(ScalarExpr::Literal(10.0)),
                around_radius: None,
                target_clearance: None,
                bond_length: None,
                length: ScalarExpr::Literal(28.0),
                element: Some(Element::C),
                translation,
                rotation_deg: None,
            },
            None,
        ),
        VisualPartTemplate::DiamondGear => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(build_gear_volume(10.0, 8, 2.4, 9.0)),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::AutoFitCntSleeve => {
            let ref_r = around_radius_a.unwrap_or(10.2).clamp(6.0, 45.0);
            (
                RecipeGeometry::Cnt {
                    n: None,
                    m: None,
                    around_radius: Some(ScalarExpr::Literal(ref_r)),
                    target_clearance: Some(ScalarExpr::Literal(3.4)),
                    bond_length: None,
                    length: ScalarExpr::Literal(28.0),
                    element: Some(Element::C),
                    translation,
                    rotation_deg: None,
                },
                None,
            )
        }
        VisualPartTemplate::FlexureBlade => {
            let blade = RecipeVolume::Aabb {
                min: lit_vec3([-14.0, -5.0, -2.5]),
                max: lit_vec3([14.0, 5.0, 2.5]),
            };
            let left_boss = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -7.0, -5.0]),
                max: lit_vec3([-9.0, 7.0, 5.0]),
            };
            let right_boss = RecipeVolume::Aabb {
                min: lit_vec3([9.0, -7.0, -5.0]),
                max: lit_vec3([16.0, 7.0, 5.0]),
            };
            (
                RecipeGeometry::Crystal {
                    motif: RecipeMotif::CubicDiamond { a: None },
                    align_miller_to_z: None,
                    rotation_deg: None,
                    translation,
                    volume: wrap_offset(RecipeVolume::Union {
                        items: vec![blade, left_boss, right_boss],
                    }),
                    lattice_offset: None,
                    prune_stubs_min_bonds: Some(2),
                },
                None,
            )
        }
        VisualPartTemplate::LinearGuideRail => {
            let base = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -9.0, -4.5]),
                max: lit_vec3([16.0, 9.0, 1.5]),
            };
            let rib = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -4.0, 0.5]),
                max: lit_vec3([16.0, 4.0, 4.5]),
            };
            (
                RecipeGeometry::Crystal {
                    motif: RecipeMotif::CubicDiamond { a: None },
                    align_miller_to_z: None,
                    rotation_deg: None,
                    translation,
                    volume: wrap_offset(RecipeVolume::Union {
                        items: vec![base, rib],
                    }),
                    lattice_offset: None,
                    prune_stubs_min_bonds: Some(2),
                },
                None,
            )
        }
    };

    recipe.parts.push(RecipePart {
        id: id.clone(),
        name,
        visible: true,
        frozen: matches!(
            template,
            VisualPartTemplate::DiamondTube | VisualPartTemplate::LinearGuideRail
        ),
        geometry,
        passivation: Some(RecipePassivation {
            default: RecipePassivantKind::Hydrogen,
            reconstruct_100_dimers: false,
            dimer_axis: None,
            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
            regions: Vec::new(),
        }),
        substitutions: Vec::new(),
        freeze_elements: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat,
        weld_to: None,
    });
    id
}

/// Duplicates `recipe.parts[part_idx]` with a unique slug and translates the clone by `offset_a` (`Å`).
pub fn recipe_duplicate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    offset_a: [f64; 3],
) -> Result<(usize, String), String> {
    let Some(orig) = recipe.parts.get(part_idx).cloned() else {
        return Err("Selected part index is out of range.".to_string());
    };
    let new_id = unique_part_slug(recipe, &orig.id);
    let mut cloned = orig;
    cloned.id = new_id.clone();
    cloned.name = format!("{} (Copy)", cloned.name);
    let new_idx = recipe.parts.len();
    recipe.parts.push(cloned);
    if offset_a.iter().any(|&v| v.abs() > 1.0e-6) {
        recipe_translate_part(recipe, new_idx, offset_a)?;
    }
    Ok((new_idx, format!("Duplicated part as '{new_id}'")))
}

/// Sets or clears a symmetric Z-axis polar array (`count >= 2`) on `recipe.parts[part_idx]`.
pub fn recipe_set_part_polar_array(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    count: u32,
    separate_parts: bool,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if count <= 1 {
        part.repeat = None;
        Ok(format!("Cleared polar array on '{}'", part.name))
    } else {
        let clamped = count.clamp(2, 16);
        part.repeat = Some(RecipeRepeat::Polar {
            count: ScalarExpr::Literal(f64::from(clamped)),
            center: Some(lit_vec3([0.0, 0.0, 0.0])),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            step_deg: None,
            separate_parts,
        });
        Ok(format!(
            "Set {clamped}× polar array around +Z on '{}'",
            part.name
        ))
    }
}

pub(super) fn eval_scalar(expr: &ScalarExpr, env: &BTreeMap<String, f64>, fallback: f64) -> f64 {
    match expr {
        ScalarExpr::Literal(v) => *v,
        ScalarExpr::Expr(s) => eval_expr_str(s, env).unwrap_or(fallback),
    }
}

pub(super) fn describe_csg_feature(
    vol: &RecipeVolume,
    env: &BTreeMap<String, f64>,
) -> Option<String> {
    match vol {
        RecipeVolume::Subtract { cut, .. } => match cut.as_ref() {
            RecipeVolume::Cylinder { radius, .. } => {
                let r = eval_scalar(radius, env, 4.5);
                Some(format!("− Concentric Bore ({r:.1} Å)"))
            }
            RecipeVolume::Union { items } if !items.is_empty() => {
                Some(format!("− {}× Polar Holes", items.len()))
            }
            _ => Some("− Boolean Cut".to_string()),
        },
        RecipeVolume::Intersect { items } if items.len() == 2 => match items.get(1) {
            Some(RecipeVolume::MillerHalfSpace { miller, offset_d }) => {
                let d = eval_scalar(offset_d, env, 0.0);
                Some(format!(
                    "∩ ({}{}{}) Facet Cut ({d:.1} d)",
                    miller[0], miller[1], miller[2]
                ))
            }
            _ => Some("∩ Boolean Intersect".to_string()),
        },
        RecipeVolume::SmoothUnion { k, items } if items.len() == 2 => {
            let fillet = eval_scalar(k, env, 2.0);
            Some(format!("+ Covalent Weld (fillet {fillet:.1} Å)"))
        }
        RecipeVolume::Union { items }
            if items.len() == 2 && matches!(items.get(1), Some(RecipeVolume::Cylinder { .. })) =>
        {
            if let Some(RecipeVolume::Cylinder { radius, .. }) = items.get(1) {
                let r = eval_scalar(radius, env, 20.0);
                Some(format!("+ Collar Flange ({r:.1} Å)"))
            } else {
                Some("+ Boolean Union".to_string())
            }
        }
        RecipeVolume::Union { items } if items.len() == 2 => {
            Some("+ Covalent Weld (hard union)".to_string())
        }
        _ => None,
    }
}

pub(super) fn unwrap_csg_step<'a>(
    vol: &'a RecipeVolume,
    env: &BTreeMap<String, f64>,
) -> Option<(&'a RecipeVolume, String)> {
    let label = describe_csg_feature(vol, env)?;
    let inner = match vol {
        RecipeVolume::Subtract { base, .. } => base.as_ref(),
        RecipeVolume::Intersect { items }
        | RecipeVolume::Union { items }
        | RecipeVolume::SmoothUnion { items, .. } => items.first()?,
        _ => return None,
    };
    Some((inner, label))
}

fn inspect_base_crystal_volume(
    vol: &RecipeVolume,
    env: &BTreeMap<String, f64>,
) -> EditablePartGeometry {
    match vol {
        RecipeVolume::Cylinder {
            radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalCylinder {
            radius_a: eval_scalar(radius, env, 7.5),
            length_a: eval_scalar(half_length, env, 9.0) * 2.0,
        },
        RecipeVolume::Tube {
            inner_radius,
            outer_radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalTube {
            inner_radius_a: eval_scalar(inner_radius, env, 10.2),
            outer_radius_a: eval_scalar(outer_radius, env, 18.0),
            length_a: eval_scalar(half_length, env, 12.0) * 2.0,
        },
        RecipeVolume::Aabb { min, max } => {
            let mn = eval_vec3(min, env).unwrap_or(DVec3::splat(-8.0));
            let mx = eval_vec3(max, env).unwrap_or(DVec3::splat(8.0));
            let sz = (mx - mn).abs();
            EditablePartGeometry::CrystalBox {
                size_x_a: sz.x.max(2.0),
                size_y_a: sz.y.max(2.0),
                size_z_a: sz.z.max(2.0),
            }
        }
        RecipeVolume::Cone {
            base_radius,
            top_radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalCone {
            base_radius_a: eval_scalar(base_radius, env, 9.0),
            top_radius_a: eval_scalar(top_radius, env, 4.2),
            length_a: eval_scalar(half_length, env, 8.0) * 2.0,
        },
        RecipeVolume::Sphere { radius, .. } => EditablePartGeometry::CrystalSphere {
            radius_a: eval_scalar(radius, env, 8.0),
        },
        RecipeVolume::Union { items }
            if items.len() >= 5
                && items
                    .iter()
                    .all(|it| matches!(it, RecipeVolume::Cylinder { .. })) =>
        {
            if let (
                Some(RecipeVolume::Cylinder {
                    radius: hub_r,
                    half_length,
                    ..
                }),
                Some(RecipeVolume::Cylinder {
                    radius: tooth_r, ..
                }),
            ) = (items.first(), items.get(1))
            {
                EditablePartGeometry::CrystalGear {
                    hub_radius_a: eval_scalar(hub_r, env, 10.0),
                    teeth: (items.len() - 1) as u32,
                    tooth_radius_a: eval_scalar(tooth_r, env, 2.4),
                    thickness_a: eval_scalar(half_length, env, 4.5) * 2.0,
                }
            } else {
                EditablePartGeometry::CompoundCrystal
            }
        }
        _ => EditablePartGeometry::CompoundCrystal,
    }
}

pub(super) fn summarize_zone_volume(vol: &RecipeVolume, env: &BTreeMap<String, f64>) -> String {
    match vol {
        RecipeVolume::Cylinder { radius, .. } => {
            let r = eval_scalar(radius, env, 12.0);
            format!("Inner Bore ≤ {r:.1} Å")
        }
        RecipeVolume::Tube { inner_radius, .. } => {
            let r = eval_scalar(inner_radius, env, 14.0);
            format!("Outer Rim ≥ {r:.1} Å")
        }
        RecipeVolume::HalfSpace { normal, offset } => {
            let n = eval_vec3(normal, env).unwrap_or(DVec3::Z);
            let d = eval_scalar(offset, env, 0.0);
            if n.z < 0.0 {
                format!("Top Cap z ≥ {:.1} Å", -d)
            } else {
                format!("Bottom Cap z ≤ {d:.1} Å")
            }
        }
        _ => "Custom Zone".to_string(),
    }
}

pub(super) fn passivant_short_label(p: RecipePassivantKind) -> &'static str {
    match p {
        RecipePassivantKind::Hydrogen => "Hydrogen (H)",
        RecipePassivantKind::Fluorine => "Fluorine (F)",
        RecipePassivantKind::Chlorine => "Chlorine (Cl)",
        RecipePassivantKind::Bare => "Bare Active Site",
    }
}

/// Extracts all visual property inspector fields, transforms, CSG history, and surface rules for `recipe.parts[part_idx]`.
#[must_use]
pub fn recipe_inspect_part(
    recipe: &AssemblyRecipe,
    part_idx: usize,
) -> Option<PartInspectorSnapshot> {
    let part = recipe.parts.get(part_idx)?;
    let env = recipe.resolved_env().unwrap_or_default();
    let polar_repeat_count = match &part.repeat {
        Some(RecipeRepeat::Polar { count, .. }) => {
            eval_scalar(count, &env, 1.0).round().max(1.0) as u32
        }
        _ => 1,
    };
    let passivation_regions: Vec<SurfaceRuleItem> = part
        .passivation
        .as_ref()
        .map(|p| {
            p.regions
                .iter()
                .enumerate()
                .map(|(index, r)| SurfaceRuleItem {
                    index,
                    label: format!(
                        "{} · {}",
                        passivant_short_label(r.passivant),
                        summarize_zone_volume(&r.volume, &env)
                    ),
                })
                .collect()
        })
        .unwrap_or_default();
    let substitutions: Vec<SurfaceRuleItem> = part
        .substitutions
        .iter()
        .enumerate()
        .map(|(index, s)| {
            let bond_tag = s
                .only_bond_count
                .map_or_else(String::new, |b| format!(" ({b}-bond)"));
            SurfaceRuleItem {
                index,
                label: format!(
                    "{}{bond_tag} · {}",
                    s.to.symbol(),
                    summarize_zone_volume(&s.volume, &env)
                ),
            }
        })
        .collect();

    match &part.geometry {
        RecipeGeometry::Crystal {
            align_miller_to_z,
            rotation_deg,
            translation,
            volume,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let mut cur: &RecipeVolume = match volume.as_ref() {
                RecipeVolume::Transform { inner, .. } => inner.as_ref(),
                other => other,
            };
            let mut csg_features = Vec::new();
            let mut depth = 0usize;
            while let Some((next, label)) = unwrap_csg_step(cur, &env) {
                csg_features.push(CsgFeatureItem { depth, label });
                cur = next;
                depth += 1;
                if depth >= 16 {
                    break;
                }
            }
            let geometry = inspect_base_crystal_volume(cur, &env);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: *align_miller_to_z,
                polar_repeat_count,
                geometry,
                csg_features,
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::Cnt {
            n,
            m,
            around_radius,
            target_clearance,
            length,
            translation,
            rotation_deg,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let n_val = n.as_ref().map_or(10, |e| {
                eval_scalar(e, &env, 10.0).round().clamp(3.0, 40.0) as u32
            });
            let m_val = m.as_ref().map_or(n_val, |e| {
                eval_scalar(e, &env, 10.0).round().clamp(0.0, 40.0) as u32
            });
            let len = eval_scalar(length, &env, 28.0);
            let around = around_radius.as_ref().map(|e| eval_scalar(e, &env, 10.2));
            let clr = target_clearance
                .as_ref()
                .map_or(3.4, |e| eval_scalar(e, &env, 3.4));
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::Cnt {
                    n: n_val,
                    m: m_val,
                    length_a: len,
                    around_radius_a: around,
                    target_clearance_a: clr,
                },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::Import {
            path,
            rotation_deg,
            translation,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::Imported { path: path.clone() },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::SpokedRingGear {
            tooth_count,
            face_width,
            hoop_outer_radius,
            tip_radius,
            rotation_deg,
            translation,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let z = tooth_count
                .eval(&env)
                .unwrap_or(8.0)
                .round()
                .clamp(4.0, 16.0) as u32;
            let fw = face_width.eval(&env).unwrap_or(8.2);
            let ho = hoop_outer_radius.eval(&env).unwrap_or(24.5);
            let tr = tip_radius.eval(&env).unwrap_or(36.0);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::CrystalGear {
                    hub_radius_a: ho,
                    teeth: z,
                    tooth_radius_a: (tr - ho).max(1.5),
                    thickness_a: fw,
                },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::PresetPart {
            preset,
            part_index,
            rotation_deg,
            translation,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let display_name = crate::presets::PresetKind::from_cli_slug(preset)
                .map_or_else(|| preset.clone(), |k| k.display_name().to_string());
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::PresetPart {
                    preset_display_name: display_name,
                    part_index: *part_index,
                },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
    }
}

//! Bi-directional recipe mutations: geometry edits, CSG booleans, surface chemistry, scaling, and transforms.

use std::collections::BTreeMap;

use eutactic_core::Element;
use glam::DVec3;

use crate::recipe::{
    AssemblyRecipe, RecipeConcavePolicy, RecipeGeometry, RecipeMachineJoint, RecipeMate,
    RecipeMotif, RecipeParam, RecipePart, RecipePassivantKind, RecipePassivation,
    RecipePassivationRegion, RecipeSubstitution, RecipeVolume,
};
use crate::recipe_expr::{ScalarExpr, Vec3Expr, eval_vec3};

use super::parts::{
    build_gear_volume, describe_csg_feature, passivant_short_label, recipe_inspect_part,
    summarize_zone_volume,
};
use super::types::{
    EditablePartGeometry, RecipeMateExt, VisualBooleanOp, VisualDopingPreset, VisualSurfaceZone,
    lit_vec3, unique_part_slug,
};

fn replace_base_volume_mut(
    vol: &mut RecipeVolume,
    env: &BTreeMap<String, f64>,
    replacement: RecipeVolume,
) {
    if describe_csg_feature(vol, env).is_some() {
        match vol {
            RecipeVolume::Subtract { base, .. } => {
                replace_base_volume_mut(base.as_mut(), env, replacement);
                return;
            }
            RecipeVolume::Intersect { items }
            | RecipeVolume::Union { items }
            | RecipeVolume::SmoothUnion { items, .. } => {
                if let Some(first) = items.first_mut() {
                    replace_base_volume_mut(first, env, replacement);
                    return;
                }
            }
            _ => {}
        }
    }
    *vol = replacement;
}

/// Updates the editable base geometry dimensions of `recipe.parts[part_idx]` while preserving
/// its rigid placement transform and any outer CSG boolean feature layers.
pub fn recipe_update_part_geometry(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    geom: EditablePartGeometry,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let part_name = part.name.clone();
    match (&mut part.geometry, geom) {
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalCylinder { radius_a, length_a },
        ) => {
            let r = radius_a.clamp(2.5, 80.0);
            let hl = (length_a * 0.5).clamp(2.0, 150.0);
            let new_base = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(r),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (r={r:.1} Å, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalTube {
                inner_radius_a,
                outer_radius_a,
                length_a,
            },
        ) => {
            let r_in = inner_radius_a.clamp(2.5, 70.0);
            let r_out = outer_radius_a.max(r_in + 3.0).clamp(5.5, 90.0);
            let hl = (length_a * 0.5).clamp(2.5, 150.0);
            let new_base = RecipeVolume::Tube {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                inner_radius: ScalarExpr::Literal(r_in),
                outer_radius: ScalarExpr::Literal(r_out),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (r_in={r_in:.1}, r_out={r_out:.1}, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalBox {
                size_x_a,
                size_y_a,
                size_z_a,
            },
        ) => {
            let hx = (size_x_a * 0.5).clamp(2.0, 100.0);
            let hy = (size_y_a * 0.5).clamp(2.0, 100.0);
            let hz = (size_z_a * 0.5).clamp(2.0, 100.0);
            let new_base = RecipeVolume::Aabb {
                min: lit_vec3([-hx, -hy, -hz]),
                max: lit_vec3([hx, hy, hz]),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' ({:.1} × {:.1} × {:.1} Å)",
                hx * 2.0,
                hy * 2.0,
                hz * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalCone {
                base_radius_a,
                top_radius_a,
                length_a,
            },
        ) => {
            let rb = base_radius_a.clamp(2.5, 80.0);
            let rt = top_radius_a.clamp(1.5, 80.0);
            let hl = (length_a * 0.5).clamp(2.5, 150.0);
            let new_base = RecipeVolume::Cone {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                base_radius: ScalarExpr::Literal(rb),
                top_radius: ScalarExpr::Literal(rt),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (base={rb:.1}, top={rt:.1}, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalSphere { radius_a },
        ) => {
            let r = radius_a.clamp(3.0, 60.0);
            let new_base = RecipeVolume::Sphere {
                center: lit_vec3([0.0, 0.0, 0.0]),
                radius: ScalarExpr::Literal(r),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!("Resized '{part_name}' (r={r:.1} Å)"))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalGear {
                hub_radius_a,
                teeth,
                tooth_radius_a,
                thickness_a,
            },
        ) => {
            let n = teeth.clamp(4, 24);
            let new_base = build_gear_volume(hub_radius_a, n, tooth_radius_a, thickness_a);
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Updated gear '{part_name}' (Z={n}, hub={hub_radius_a:.1} Å, t={thickness_a:.1} Å)"
            ))
        }
        (
            RecipeGeometry::Cnt {
                n: slot_n,
                m: slot_m,
                around_radius,
                target_clearance,
                length,
                ..
            },
            EditablePartGeometry::Cnt {
                n,
                m,
                length_a,
                around_radius_a,
                target_clearance_a,
            },
        ) => {
            let len = length_a.clamp(6.0, 200.0);
            *length = ScalarExpr::Literal(len);
            if let Some(ar) = around_radius_a {
                *slot_n = None;
                *slot_m = None;
                *around_radius = Some(ScalarExpr::Literal(ar.clamp(6.0, 80.0)));
                *target_clearance = Some(ScalarExpr::Literal(target_clearance_a.clamp(2.4, 8.0)));
                Ok(format!(
                    "Updated auto-fit CNT '{part_name}' (around={ar:.1} Å, gap={target_clearance_a:.2} Å, L={len:.1} Å)"
                ))
            } else {
                let cn = n.clamp(3, 40);
                let cm = m.clamp(0, cn);
                *slot_n = Some(ScalarExpr::Literal(f64::from(cn)));
                *slot_m = Some(ScalarExpr::Literal(f64::from(cm)));
                *around_radius = None;
                *target_clearance = None;
                Ok(format!(
                    "Updated CNT '{part_name}' to ({cn},{cm}), L={len:.1} Å"
                ))
            }
        }
        _ => Err(format!(
            "Geometry edit is not compatible with part '{part_name}'."
        )),
    }
}

/// Removes CSG feature layer `depth` (`0` = outermost boolean wrapper) from crystal part `part_idx`.
pub fn recipe_remove_csg_feature(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    depth: usize,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal { ref mut volume, .. } = part.geometry else {
        return Err("Selected part does not have a crystal CSG volume.".to_string());
    };
    let mut cursor: &mut RecipeVolume = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => inner.as_mut(),
        other => other,
    };
    for _ in 0..depth {
        cursor = match cursor {
            RecipeVolume::Subtract { base, .. } => base.as_mut(),
            RecipeVolume::Intersect { items }
            | RecipeVolume::Union { items }
            | RecipeVolume::SmoothUnion { items, .. } => items
                .first_mut()
                .ok_or_else(|| "CSG feature index out of range.".to_string())?,
            _ => return Err("CSG feature index out of range.".to_string()),
        };
    }
    let Some(label) = describe_csg_feature(cursor, &env) else {
        return Err("Selected CSG entry is the base volume and cannot be unwrapped.".to_string());
    };
    let inner = match cursor {
        RecipeVolume::Subtract { base, .. } => (**base).clone(),
        RecipeVolume::Intersect { items }
        | RecipeVolume::Union { items }
        | RecipeVolume::SmoothUnion { items, .. } => items
            .first()
            .cloned()
            .ok_or_else(|| "CSG feature has no inner base volume.".to_string())?,
        _ => return Err("CSG feature cannot be unwrapped.".to_string()),
    };
    *cursor = inner;
    Ok(format!(
        "Removed CSG feature '{label}' from '{}'",
        part.name
    ))
}

/// Sets the crystallographic Miller plane aligned to `+Z` on crystal part `part_idx`.
pub fn recipe_set_part_miller_align(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    miller: Option<[i32; 3]>,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal {
        ref mut align_miller_to_z,
        ..
    } = part.geometry
    else {
        return Err("Crystal orientation only applies to crystal parts.".to_string());
    };
    *align_miller_to_z = miller;
    let lbl = match miller {
        Some([h, k, l]) => format!("[{h}{k}{l}]"),
        None => "[001] (default)".to_string(),
    };
    Ok(format!("Aligned '{}' lattice Z-axis to {lbl}", part.name))
}

/// Sets exact absolute world translation `[x, y, z]` (`Å`) and XYZ Euler rotation `[rx, ry, rz]` (`°`)
/// on `recipe.parts[part_idx]`.
pub fn recipe_set_part_transform(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    translation_a: [f64; 3],
    rotation_deg: [f64; 3],
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let has_t = translation_a.iter().any(|&v| v.abs() > 1.0e-6);
    let has_r = rotation_deg.iter().any(|&v| v.abs() > 1.0e-6);
    let t_opt = has_t.then(|| lit_vec3(translation_a));
    let r_opt = has_r.then(|| lit_vec3(rotation_deg));

    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut translation,
            ref mut rotation_deg,
            ref mut volume,
            ..
        } => {
            *translation = t_opt.clone();
            *rotation_deg = r_opt.clone();
            match volume.as_mut() {
                RecipeVolume::Transform {
                    translation: vt,
                    rotation_deg: vr,
                    inner,
                } => {
                    if !has_t && !has_r {
                        let unwrapped = (**inner).clone();
                        **volume = unwrapped;
                    } else {
                        *vt = t_opt;
                        *vr = r_opt;
                    }
                }
                _ if has_t || has_r => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: t_opt,
                        rotation_deg: r_opt,
                    };
                }
                _ => {}
            }
        }
        RecipeGeometry::Cnt {
            ref mut translation,
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::Import {
            ref mut translation,
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut translation,
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::PresetPart {
            ref mut translation,
            ref mut rotation_deg,
            ..
        } => {
            *translation = t_opt;
            *rotation_deg = r_opt;
        }
    }
    Ok(format!(
        "Set '{}' transform to ({:.1}, {:.1}, {:.1}) Å / ({:.1}°, {:.1}°, {:.1}°)",
        part.name,
        translation_a[0],
        translation_a[1],
        translation_a[2],
        rotation_deg[0],
        rotation_deg[1],
        rotation_deg[2]
    ))
}

/// Removes kinematic mate `mate_idx` from `recipe.mates` (and clears any stale `coupled_to` links).
pub fn recipe_remove_mate(recipe: &mut AssemblyRecipe, mate_idx: usize) -> Result<String, String> {
    if mate_idx >= recipe.mates.len() {
        return Err("Mate index is out of range.".to_string());
    }
    let removed = recipe.mates.remove(mate_idx);
    let removed_id = removed.id_opt().map(ToString::to_string);
    if let Some(ref rid) = removed_id {
        for m in &mut recipe.mates {
            match m {
                RecipeMate::Revolute { coupled_to, .. }
                | RecipeMate::Prismatic { coupled_to, .. }
                | RecipeMate::Helical { coupled_to, .. } => {
                    if coupled_to.as_deref() == Some(rid.as_str()) {
                        *coupled_to = None;
                    }
                }
                RecipeMate::Fixed { .. } => {}
            }
        }
    }
    let name = match removed {
        RecipeMate::Fixed { name, .. }
        | RecipeMate::Revolute { name, .. }
        | RecipeMate::Prismatic { name, .. }
        | RecipeMate::Helical { name, .. } => name,
    };
    Ok(format!("Removed mate '{name}'"))
}

fn part_world_center(part: &RecipePart, env: &BTreeMap<String, f64>) -> DVec3 {
    match &part.geometry {
        RecipeGeometry::Crystal { translation, .. }
        | RecipeGeometry::Cnt { translation, .. }
        | RecipeGeometry::Import { translation, .. }
        | RecipeGeometry::SpokedRingGear { translation, .. }
        | RecipeGeometry::PresetPart { translation, .. } => translation
            .as_ref()
            .and_then(|v| eval_vec3(v, env).ok())
            .unwrap_or(DVec3::ZERO),
    }
}

fn build_zone_volume(zone: VisualSurfaceZone, center: DVec3) -> RecipeVolume {
    match zone {
        VisualSurfaceZone::InnerBoreRaceway { radius_a } => RecipeVolume::Cylinder {
            center: lit_vec3(center.to_array()),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            radius: ScalarExpr::Literal(radius_a.clamp(3.0, 80.0)),
            half_length: ScalarExpr::Literal(200.0),
        },
        VisualSurfaceZone::OuterRimBand { inner_radius_a } => RecipeVolume::Tube {
            center: lit_vec3(center.to_array()),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            inner_radius: ScalarExpr::Literal(inner_radius_a.clamp(3.0, 80.0)),
            outer_radius: ScalarExpr::Literal(200.0),
            half_length: ScalarExpr::Literal(200.0),
        },
        VisualSurfaceZone::TopFaceCap { z_offset_a } => RecipeVolume::HalfSpace {
            normal: lit_vec3([0.0, 0.0, -1.0]),
            offset: ScalarExpr::Literal(-(center.z + z_offset_a)),
        },
        VisualSurfaceZone::BottomFaceCap { z_offset_a } => RecipeVolume::HalfSpace {
            normal: lit_vec3([0.0, 0.0, 1.0]),
            offset: ScalarExpr::Literal(center.z + z_offset_a),
        },
    }
}

/// Adds a region-scoped surface passivation override (e.g. fluorinated inner bore) to `part_idx`.
pub fn recipe_add_passivation_region(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    zone: VisualSurfaceZone,
    passivant: RecipePassivantKind,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let center = part_world_center(part, &env);
    let volume = build_zone_volume(zone, center);
    let zone_lbl = summarize_zone_volume(&volume, &env);
    let rule = RecipePassivationRegion { volume, passivant };
    match part.passivation {
        Some(ref mut pass) => pass.regions.push(rule),
        None => {
            part.passivation = Some(RecipePassivation {
                default: RecipePassivantKind::Hydrogen,
                reconstruct_100_dimers: false,
                dimer_axis: None,
                concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                regions: vec![rule],
            });
        }
    }
    Ok(format!(
        "Added {} passivation on '{}' ({zone_lbl})",
        passivant_short_label(passivant),
        part.name
    ))
}

/// Removes passivation region rule `region_idx` from `part_idx`.
pub fn recipe_remove_passivation_region(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    region_idx: usize,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let Some(ref mut pass) = part.passivation else {
        return Err("Selected part has no passivation rules.".to_string());
    };
    if region_idx >= pass.regions.len() {
        return Err("Passivation region index is out of range.".to_string());
    }
    pass.regions.remove(region_idx);
    Ok(format!(
        "Removed surface passivation region from '{}'",
        part.name
    ))
}

/// Adds a valence-safe heteroatomic substitutional doping rule to `part_idx`.
pub fn recipe_add_substitution(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    zone: VisualSurfaceZone,
    preset: VisualDopingPreset,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let center = part_world_center(part, &env);
    let volume = build_zone_volume(zone, center);
    let zone_lbl = summarize_zone_volume(&volume, &env);
    let (to, only_bond_count) = match preset {
        VisualDopingPreset::SiliconTensionBand => (Element::Si, Some(4)),
        VisualDopingPreset::GermaniumCore => (Element::Ge, Some(4)),
        VisualDopingPreset::OxygenBridge => (Element::O, Some(2)),
        VisualDopingPreset::SulfurRaceway => (Element::S, Some(2)),
        VisualDopingPreset::NitrogenSpline => (Element::N, Some(3)),
    };
    part.substitutions.push(RecipeSubstitution {
        volume,
        from: Some(Element::C),
        to,
        only_bond_count,
    });
    Ok(format!(
        "Added {} on '{}' ({zone_lbl})",
        preset.display_name(),
        part.name
    ))
}

/// Removes heteroatomic substitution rule `sub_idx` from `part_idx`.
pub fn recipe_remove_substitution(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    sub_idx: usize,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if sub_idx >= part.substitutions.len() {
        return Err("Substitution rule index is out of range.".to_string());
    }
    part.substitutions.remove(sub_idx);
    Ok(format!(
        "Removed heteroatomic doping rule from '{}'",
        part.name
    ))
}

/// Covalently welds `source_part_idx` into `target_part_idx` as one monolithic crystal via
/// `SmoothUnion` (when `fillet_radius_a > 0.05`) or `Union`, pruning the absorbed source part.
pub fn recipe_weld_crystal_parts(
    recipe: &mut AssemblyRecipe,
    target_part_idx: usize,
    source_part_idx: usize,
    fillet_radius_a: f64,
) -> Result<String, String> {
    if target_part_idx == source_part_idx {
        return Err("Choose two different crystal parts to weld.".to_string());
    }
    if target_part_idx >= recipe.parts.len() || source_part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let env = recipe.resolved_env().unwrap_or_default();
    let src_vol_world = match &recipe.parts[source_part_idx].geometry {
        RecipeGeometry::Crystal {
            volume,
            translation,
            rotation_deg,
            ..
        } => {
            if matches!(volume.as_ref(), RecipeVolume::Transform { .. }) {
                (**volume).clone()
            } else if translation.is_some() || rotation_deg.is_some() {
                RecipeVolume::Transform {
                    inner: volume.clone(),
                    translation: translation.clone(),
                    rotation_deg: rotation_deg.clone(),
                }
            } else {
                (**volume).clone()
            }
        }
        _ => {
            return Err(
                "Covalent welding requires two crystal parts (diamond, silicon, or SiC)."
                    .to_string(),
            );
        }
    };
    let tgt_center = part_world_center(&recipe.parts[target_part_idx], &env);
    let src_name = recipe.parts[source_part_idx].name.clone();
    let tgt_name = recipe.parts[target_part_idx].name.clone();

    let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[target_part_idx].geometry
    else {
        return Err(
            "Covalent welding requires two crystal parts (diamond, silicon, or SiC).".to_string(),
        );
    };

    let (target_slot, welded_src) = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => {
            let rel_src = if tgt_center.length_squared() > 1.0e-8 {
                RecipeVolume::Transform {
                    inner: Box::new(src_vol_world),
                    translation: Some(lit_vec3((-tgt_center).to_array())),
                    rotation_deg: None,
                }
            } else {
                src_vol_world
            };
            (inner.as_mut(), rel_src)
        }
        other => (other, src_vol_world),
    };
    let base = target_slot.clone();
    let k = fillet_radius_a.clamp(0.0, 8.0);
    *target_slot = if k > 0.05 {
        RecipeVolume::SmoothUnion {
            k: ScalarExpr::Literal(k),
            items: vec![base, welded_src],
        }
    } else {
        RecipeVolume::Union {
            items: vec![base, welded_src],
        }
    };

    let _ = recipe_delete_part(recipe, source_part_idx)?;
    Ok(format!(
        "Covalently welded '{src_name}' into '{tgt_name}' (fillet {k:.1} Å)"
    ))
}

/// Carves `cutter_part_idx` out of `target_part_idx` via analytic CSG `Subtract` (`A − B`),
/// enabling arbitrary off-center cutaway windows, pockets, and valve notches directly from the UI
/// (undoable and removable via the CSG Feature Stack).
pub fn recipe_subtract_crystal_parts(
    recipe: &mut AssemblyRecipe,
    target_part_idx: usize,
    cutter_part_idx: usize,
) -> Result<String, String> {
    if target_part_idx == cutter_part_idx {
        return Err("Choose a different crystal part to use as the boolean cutter.".to_string());
    }
    if target_part_idx >= recipe.parts.len() || cutter_part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let env = recipe.resolved_env().unwrap_or_default();
    let cutter_vol_world = match &recipe.parts[cutter_part_idx].geometry {
        RecipeGeometry::Crystal {
            volume,
            translation,
            rotation_deg,
            ..
        } => {
            if matches!(volume.as_ref(), RecipeVolume::Transform { .. }) {
                (**volume).clone()
            } else if translation.is_some() || rotation_deg.is_some() {
                RecipeVolume::Transform {
                    inner: volume.clone(),
                    translation: translation.clone(),
                    rotation_deg: rotation_deg.clone(),
                }
            } else {
                (**volume).clone()
            }
        }
        _ => {
            return Err(
                "Boolean Cut (A − B) requires two crystal parts (diamond, silicon, or SiC)."
                    .to_string(),
            );
        }
    };
    let tgt_center = part_world_center(&recipe.parts[target_part_idx], &env);
    let cut_name = recipe.parts[cutter_part_idx].name.clone();
    let tgt_name = recipe.parts[target_part_idx].name.clone();

    let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[target_part_idx].geometry
    else {
        return Err(
            "Boolean Cut (A − B) requires two crystal parts (diamond, silicon, or SiC)."
                .to_string(),
        );
    };

    let (target_slot, rel_cutter) = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => {
            let rel = if tgt_center.length_squared() > 1.0e-8 {
                RecipeVolume::Transform {
                    inner: Box::new(cutter_vol_world),
                    translation: Some(lit_vec3((-tgt_center).to_array())),
                    rotation_deg: None,
                }
            } else {
                cutter_vol_world
            };
            (inner.as_mut(), rel)
        }
        other => (other, cutter_vol_world),
    };
    let base = target_slot.clone();
    *target_slot = RecipeVolume::Subtract {
        base: Box::new(base),
        cut: Box::new(rel_cutter),
    };

    let _ = recipe_delete_part(recipe, cutter_part_idx)?;
    Ok(format!(
        "Carved '{cut_name}' out of '{tgt_name}' (boolean subtract)"
    ))
}

fn passivant_bond_protrusion_a(kind: RecipePassivantKind) -> f64 {
    match kind {
        RecipePassivantKind::Bare => 0.0,
        RecipePassivantKind::Hydrogen => 1.15,
        RecipePassivantKind::Fluorine => 1.35,
        RecipePassivantKind::Chlorine => 1.77,
    }
}

fn crystal_passivant_shell_a(part: &RecipePart) -> f64 {
    if !matches!(part.geometry, RecipeGeometry::Crystal { .. }) {
        return 0.0;
    }
    let Some(ref pass) = part.passivation else {
        return 0.0;
    };
    let mut max_p = passivant_bond_protrusion_a(pass.default);
    for reg in &pass.regions {
        max_p = max_p.max(passivant_bond_protrusion_a(reg.passivant));
    }
    max_p
}

/// Automatically creates shared parametric `[params]` (`bore_radius`, `vdw_clearance`,
/// `housing_wall`, `assembly_length`) linking `housing_idx` and `rotor_idx` so scaling
/// `bore_radius` keeps exact van der Waals clearance across any nanomechanical scale.
pub fn recipe_link_concentric_clearance(
    recipe: &mut AssemblyRecipe,
    housing_idx: usize,
    rotor_idx: usize,
    target_gap_a: f64,
) -> Result<String, String> {
    if housing_idx == rotor_idx {
        return Err("Choose two different parts to link parametrically.".to_string());
    }
    if housing_idx >= recipe.parts.len() || rotor_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let gap = target_gap_a.clamp(2.4, 8.0);
    let snap_h = recipe_inspect_part(recipe, housing_idx)
        .ok_or_else(|| "Could not inspect housing part.".to_string())?;
    let snap_r = recipe_inspect_part(recipe, rotor_idx)
        .ok_or_else(|| "Could not inspect rotor part.".to_string())?;
    let housing_shell_a = crystal_passivant_shell_a(&recipe.parts[housing_idx]);
    let rotor_shell_a = crystal_passivant_shell_a(&recipe.parts[rotor_idx]);

    let (bore_r, wall_t, len_a) = match snap_h.geometry {
        EditablePartGeometry::CrystalTube {
            inner_radius_a,
            outer_radius_a,
            length_a,
        } => (
            inner_radius_a.clamp(7.0, 60.0),
            (outer_radius_a - inner_radius_a).clamp(4.0, 30.0),
            length_a.clamp(12.0, 120.0),
        ),
        EditablePartGeometry::CrystalCylinder { radius_a, length_a } => (
            (radius_a + gap).clamp(7.0, 60.0),
            8.0,
            length_a.clamp(12.0, 120.0),
        ),
        _ => (10.2, 7.8, 24.0),
    };

    if recipe.parts.len() == 2 {
        recipe.params.remove("outer_radius");
        recipe.params.remove("housing_length");
        recipe.params.remove("shaft_cnt_n");
    }

    recipe.params.insert(
        "bore_radius".to_string(),
        RecipeParam {
            value: bore_r,
            min: Some(7.0),
            max: Some(45.0),
            step: Some(0.5),
            unit: Some("Å".to_string()),
            label: Some("Linked bore radius".to_string()),
        },
    );
    recipe.params.insert(
        "vdw_clearance".to_string(),
        RecipeParam {
            value: gap,
            min: Some(2.6),
            max: Some(6.0),
            step: Some(0.1),
            unit: Some("Å".to_string()),
            label: Some("Target vdW clearance".to_string()),
        },
    );
    recipe.params.insert(
        "housing_wall".to_string(),
        RecipeParam {
            value: wall_t,
            min: Some(4.5),
            max: Some(25.0),
            step: Some(0.5),
            unit: Some("Å".to_string()),
            label: Some("Housing wall thickness".to_string()),
        },
    );
    recipe.params.insert(
        "assembly_length".to_string(),
        RecipeParam {
            value: len_a,
            min: Some(12.0),
            max: Some(90.0),
            step: Some(1.0),
            unit: Some("Å".to_string()),
            label: Some("Assembly axial length".to_string()),
        },
    );

    let env = recipe.resolved_env().unwrap_or_default();
    let h_name = recipe.parts[housing_idx].name.clone();
    let r_name = recipe.parts[rotor_idx].name.clone();

    if let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[housing_idx].geometry {
        let linked_tube = RecipeVolume::Tube {
            center: lit_vec3([0.0, 0.0, 0.0]),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            inner_radius: ScalarExpr::expr("bore_radius"),
            outer_radius: ScalarExpr::expr("bore_radius + housing_wall"),
            half_length: ScalarExpr::expr("assembly_length * 0.5"),
        };
        let target = match volume.as_mut() {
            RecipeVolume::Transform { inner, .. } => inner.as_mut(),
            other => other,
        };
        replace_base_volume_mut(target, &env, linked_tube);
    }

    match &mut recipe.parts[rotor_idx].geometry {
        RecipeGeometry::Cnt {
            n,
            m,
            around_radius,
            target_clearance,
            length,
            ..
        } => {
            *n = None;
            *m = None;
            *around_radius = if housing_shell_a > 0.01 {
                Some(ScalarExpr::expr(format!(
                    "bore_radius - {housing_shell_a:.2}"
                )))
            } else {
                Some(ScalarExpr::expr("bore_radius"))
            };
            *target_clearance = Some(ScalarExpr::expr("vdw_clearance"));
            *length = ScalarExpr::expr("assembly_length + 8.0");
        }
        RecipeGeometry::Crystal { volume, .. } => {
            let total_shell = housing_shell_a + rotor_shell_a;
            let radius_expr = if total_shell > 0.01 {
                ScalarExpr::expr(format!("bore_radius - vdw_clearance - {total_shell:.2}"))
            } else {
                ScalarExpr::expr("bore_radius - vdw_clearance")
            };
            let linked_shaft = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: radius_expr,
                half_length: ScalarExpr::expr("assembly_length * 0.5 + 4.0"),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, linked_shaft);
        }
        RecipeGeometry::Import { .. }
        | RecipeGeometry::SpokedRingGear { .. }
        | RecipeGeometry::PresetPart { .. } => {
            return Err(format!(
                "Cannot parametrically resize '{r_name}' via concentric tube linking."
            ));
        }
    }

    let _ = snap_r;
    Ok(format!(
        "Linked '{h_name}' & '{r_name}' via shared [params] (gap locked at {gap:.2} Å)"
    ))
}

fn scale_scalar_literal(expr: &mut ScalarExpr, s: f64, min_v: f64, max_v: f64) {
    if let ScalarExpr::Literal(v) = expr {
        *v = (*v * s).clamp(min_v, max_v);
    }
}

fn scale_vec3_literal(vec: &mut Vec3Expr, s: f64) {
    for c in vec.iter_mut() {
        if let ScalarExpr::Literal(v) = c {
            *v *= s;
        }
    }
}

fn scale_volume_literals(vol: &mut RecipeVolume, s: f64) {
    match vol {
        RecipeVolume::Aabb { min, max } => {
            scale_vec3_literal(min, s);
            scale_vec3_literal(max, s);
        }
        RecipeVolume::Sphere { center, radius } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(radius, s, 3.0, 120.0);
        }
        RecipeVolume::Cylinder {
            center,
            radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(radius, s, 2.0, 120.0);
            scale_scalar_literal(half_length, s, 2.0, 200.0);
        }
        RecipeVolume::Tube {
            center,
            inner_radius,
            outer_radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(inner_radius, s, 2.5, 100.0);
            scale_scalar_literal(outer_radius, s, 5.5, 130.0);
            scale_scalar_literal(half_length, s, 2.5, 200.0);
        }
        RecipeVolume::Cone {
            center,
            base_radius,
            top_radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(base_radius, s, 2.0, 120.0);
            scale_scalar_literal(top_radius, s, 1.5, 120.0);
            scale_scalar_literal(half_length, s, 2.5, 200.0);
        }
        RecipeVolume::HalfSpace { offset, .. } => {
            scale_scalar_literal(offset, s, -250.0, 250.0);
        }
        RecipeVolume::MillerHalfSpace { offset_d, .. } => {
            scale_scalar_literal(offset_d, s, -80.0, 80.0);
        }
        RecipeVolume::Union { items }
        | RecipeVolume::Intersect { items }
        | RecipeVolume::SmoothUnion { items, .. } => {
            for item in items {
                scale_volume_literals(item, s);
            }
        }
        RecipeVolume::Subtract { base, cut } => {
            scale_volume_literals(base, s);
            scale_volume_literals(cut, s);
        }
        RecipeVolume::Transform {
            inner, translation, ..
        } => {
            scale_volume_literals(inner, s);
            if let Some(t) = translation {
                scale_vec3_literal(t, s);
            }
        }
    }
}

/// Scales the entire assembly by `scale_factor` (`0.5×..2.5×`) while preserving invariant atomic
/// van der Waals clearance parameters (`vdw_clearance` / `target_clearance` stay untouched!).
pub fn recipe_scale_assembly(
    recipe: &mut AssemblyRecipe,
    scale_factor: f64,
) -> Result<String, String> {
    let s = scale_factor.clamp(0.5, 2.5);
    if (s - 1.0).abs() < 1.0e-4 {
        return Ok("Scale factor is 1.0× (no change).".to_string());
    }
    for (k, param) in &mut recipe.params {
        let lower = k.to_ascii_lowercase();
        if lower.contains("clearance") || lower.contains("gap") {
            continue;
        }
        if lower.contains("cnt") {
            param.value = (param.value * s).round().clamp(4.0, 36.0);
        } else {
            let mut next = param.value * s;
            if let Some(mn) = param.min {
                next = next.max(mn);
            }
            if let Some(mx) = param.max
                && next > mx
            {
                param.max = Some((next * 1.25).ceil());
            }
            param.value = next;
        }
    }
    for part in &mut recipe.parts {
        match &mut part.geometry {
            RecipeGeometry::Crystal {
                translation,
                volume,
                ..
            } => {
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
                scale_volume_literals(volume, s);
            }
            RecipeGeometry::Cnt {
                n,
                m,
                around_radius,
                length,
                translation,
                ..
            } => {
                if let Some(ar) = around_radius {
                    scale_scalar_literal(ar, s, 6.0, 80.0);
                } else {
                    if let Some(ScalarExpr::Literal(nv)) = n {
                        *nv = (*nv * s).round().clamp(4.0, 36.0);
                    }
                    if let Some(ScalarExpr::Literal(mv)) = m {
                        *mv = (*mv * s).round().clamp(0.0, 36.0);
                    }
                }
                scale_scalar_literal(length, s, 8.0, 240.0);
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
            }
            RecipeGeometry::Import { translation, .. }
            | RecipeGeometry::SpokedRingGear { translation, .. }
            | RecipeGeometry::PresetPart { translation, .. } => {
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
            }
        }
        if let Some(ref mut pass) = part.passivation {
            for reg in &mut pass.regions {
                scale_volume_literals(&mut reg.volume, s);
            }
        }
        for sub in &mut part.substitutions {
            scale_volume_literals(&mut sub.volume, s);
        }
        for reg in &mut part.freeze_regions {
            scale_volume_literals(&mut reg.volume, s);
        }
        for vol in &mut part.active_site_regions {
            scale_volume_literals(vol, s);
        }
    }
    for mate in &mut recipe.mates {
        match mate {
            RecipeMate::Revolute { axis_origin, .. } | RecipeMate::Helical { axis_origin, .. } => {
                scale_vec3_literal(axis_origin, s);
            }
            RecipeMate::Prismatic {
                min_angstrom,
                max_angstrom,
                ..
            } => {
                scale_scalar_literal(min_angstrom, s, -120.0, 120.0);
                scale_scalar_literal(max_angstrom, s, -120.0, 120.0);
            }
            RecipeMate::Fixed { .. } => {}
        }
    }
    Ok(format!(
        "Scaled '{}' by {s:.2}× (atomic vdW clearances preserved)",
        recipe.name
    ))
}

/// Appends an imported external structure file as a declarative `kind = "import"` part.
pub fn recipe_add_imported_part(
    recipe: &mut AssemblyRecipe,
    path: String,
    display_name: String,
) -> String {
    recipe_add_imported_part_with_content(recipe, path, display_name, None)
}

/// Appends an imported structure part to `recipe`, optionally embedding `inline_content` so
/// browser (`wasm32`) and portable recipes build cleanly without local filesystem access.
pub fn recipe_add_imported_part_with_content(
    recipe: &mut AssemblyRecipe,
    path: String,
    display_name: String,
    inline_content: Option<String>,
) -> String {
    let id = unique_part_slug(recipe, "imported_part");
    recipe.parts.push(RecipePart {
        id: id.clone(),
        name: display_name,
        visible: true,
        frozen: false,
        geometry: RecipeGeometry::Import {
            path,
            inline_content,
            format: None,
            center_at_origin: true,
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
    id
}

/// Applies an analytic CSG boolean operation (`ConcentricBore`, `MillerPlaneCut`, `PolarHoleArray`,
/// or `UnionFlange`) directly to the crystal volume of `recipe.parts[part_idx]`.
pub fn recipe_apply_boolean(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    op: VisualBooleanOp,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal { ref mut volume, .. } = part.geometry else {
        return Err(
            "Boolean CSG cuts apply to crystal parts (select a diamond/silicon crystal part)."
                .to_string(),
        );
    };
    // Apply booleans inside any outer rigid placement Transform so bores/holes stay coaxial with the part.
    let target_vol: &mut Box<RecipeVolume> = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => inner,
        _ => volume,
    };
    let base = target_vol.clone();
    let (next_vol, desc) = match op {
        VisualBooleanOp::ConcentricBore { radius_a } => {
            let cut = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(radius_a.clamp(2.5, 40.0)),
                half_length: ScalarExpr::Literal(120.0),
            };
            (
                RecipeVolume::Subtract {
                    base,
                    cut: Box::new(cut),
                },
                format!("Cut {radius_a:.1} Å concentric bore in '{}'", part.name),
            )
        }
        VisualBooleanOp::MillerPlaneCut { miller, offset_d } => {
            let plane = RecipeVolume::MillerHalfSpace {
                miller,
                offset_d: ScalarExpr::Literal(offset_d),
            };
            (
                RecipeVolume::Intersect {
                    items: vec![*base, plane],
                },
                format!(
                    "Applied ({}{}{}) plane cut to '{}'",
                    miller[0], miller[1], miller[2], part.name
                ),
            )
        }
        VisualBooleanOp::PolarHoleArray {
            count,
            orbit_r,
            hole_r,
        } => {
            let n = count.clamp(2, 16);
            let mut holes = Vec::with_capacity(n as usize);
            for k in 0..n {
                let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n);
                holes.push(RecipeVolume::Cylinder {
                    center: lit_vec3([orbit_r * ang.cos(), orbit_r * ang.sin(), 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    radius: ScalarExpr::Literal(hole_r.clamp(1.5, 10.0)),
                    half_length: ScalarExpr::Literal(120.0),
                });
            }
            (
                RecipeVolume::Subtract {
                    base,
                    cut: Box::new(RecipeVolume::Union { items: holes }),
                },
                format!("Cut {n}× polar bolt holes in '{}'", part.name),
            )
        }
        VisualBooleanOp::UnionFlange { outer_r, half_h } => {
            let flange = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(outer_r.clamp(5.0, 50.0)),
                half_length: ScalarExpr::Literal(half_h.clamp(2.0, 20.0)),
            };
            (
                RecipeVolume::Union {
                    items: vec![*base, flange],
                },
                format!("Added {outer_r:.1} Å collar flange to '{}'", part.name),
            )
        }
    };
    **target_vol = next_vol;
    Ok(desc)
}

/// Updates crystal motif, surface passivant, or frozen anchor status on `recipe.parts[part_idx]`.
pub fn recipe_update_part_material(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    motif: Option<RecipeMotif>,
    passivant: Option<RecipePassivantKind>,
    frozen: Option<bool>,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if let Some(m) = motif
        && let RecipeGeometry::Crystal {
            motif: ref mut slot,
            ..
        } = part.geometry
    {
        *slot = m;
    }
    if let Some(p) = passivant {
        match part.passivation {
            Some(ref mut pass) => pass.default = p,
            None => {
                part.passivation = Some(RecipePassivation {
                    default: p,
                    reconstruct_100_dimers: false,
                    dimer_axis: None,
                    concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                    regions: Vec::new(),
                });
            }
        }
    }
    if let Some(f) = frozen {
        part.frozen = f;
    }
    Ok(format!(
        "Updated material & surface rules on '{}'",
        part.name
    ))
}

/// Applies an incremental world-space translation `delta_a` (`Å`) to `recipe.parts[part_idx]`.
pub fn recipe_translate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    delta_a: [f64; 3],
) -> Result<(), String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut translation,
            ref mut volume,
            ..
        } => {
            let cur = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let next = [cur.x + delta_a[0], cur.y + delta_a[1], cur.z + delta_a[2]];
            *translation = Some(lit_vec3(next));
            match volume.as_mut() {
                RecipeVolume::Transform {
                    translation: v_trans,
                    ..
                } => {
                    let v_cur = v_trans
                        .as_ref()
                        .and_then(|v| eval_vec3(v, &env).ok())
                        .unwrap_or(DVec3::ZERO);
                    *v_trans = Some(lit_vec3([
                        v_cur.x + delta_a[0],
                        v_cur.y + delta_a[1],
                        v_cur.z + delta_a[2],
                    ]));
                }
                _ => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: Some(lit_vec3(delta_a)),
                        rotation_deg: None,
                    };
                }
            }
        }
        RecipeGeometry::Cnt {
            ref mut translation,
            ..
        }
        | RecipeGeometry::Import {
            ref mut translation,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut translation,
            ..
        }
        | RecipeGeometry::PresetPart {
            ref mut translation,
            ..
        } => {
            let cur = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            *translation = Some(lit_vec3([
                cur.x + delta_a[0],
                cur.y + delta_a[1],
                cur.z + delta_a[2],
            ]));
        }
    }
    Ok(())
}

/// Applies an incremental XYZ Euler rotation `delta_deg` (`°`) to `recipe.parts[part_idx]`.
pub fn recipe_rotate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    delta_deg: [f64; 3],
) -> Result<(), String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut rotation_deg,
            ref mut volume,
            ..
        } => {
            let cur = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let next = [
                cur.x + delta_deg[0],
                cur.y + delta_deg[1],
                cur.z + delta_deg[2],
            ];
            *rotation_deg = Some(lit_vec3(next));
            match volume.as_mut() {
                RecipeVolume::Transform {
                    rotation_deg: v_rot,
                    ..
                } => {
                    let v_cur = v_rot
                        .as_ref()
                        .and_then(|v| eval_vec3(v, &env).ok())
                        .unwrap_or(DVec3::ZERO);
                    *v_rot = Some(lit_vec3([
                        v_cur.x + delta_deg[0],
                        v_cur.y + delta_deg[1],
                        v_cur.z + delta_deg[2],
                    ]));
                }
                _ => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: None,
                        rotation_deg: Some(lit_vec3(delta_deg)),
                    };
                }
            }
        }
        RecipeGeometry::Cnt {
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::Import {
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::PresetPart {
            ref mut rotation_deg,
            ..
        } => {
            let cur = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            *rotation_deg = Some(lit_vec3([
                cur.x + delta_deg[0],
                cur.y + delta_deg[1],
                cur.z + delta_deg[2],
            ]));
        }
    }
    Ok(())
}

/// Deletes `recipe.parts[part_idx]` and prunes any mates/machine entries referencing it.
pub fn recipe_delete_part(recipe: &mut AssemblyRecipe, part_idx: usize) -> Result<String, String> {
    if recipe.parts.len() <= 1 {
        return Err("Cannot delete the last remaining part in the assembly.".to_string());
    }
    if part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let removed = recipe.parts.remove(part_idx);
    recipe.mates.retain(|m| m.part_slug() != removed.id);
    if let Some(ref mut machine) = recipe.machine {
        let mut removed_joint_ids: Vec<String> = Vec::new();
        machine.joints.retain(|j| {
            let matches_part = match j {
                RecipeMachineJoint::RevoluteBearing { id, part, .. }
                | RecipeMachineJoint::PrismaticSlide { id, part, .. }
                | RecipeMachineJoint::HelicalScrew { id, part, .. }
                | RecipeMachineJoint::CompliantFlexure { id, part, .. }
                | RecipeMachineJoint::FreeRigidBody { id, part, .. } => {
                    if *part == removed.id {
                        removed_joint_ids.push(id.clone());
                        true
                    } else {
                        false
                    }
                }
                RecipeMachineJoint::GearMesh { .. } | RecipeMachineJoint::HardStop { .. } => false,
            };
            !matches_part
        });
        if !removed_joint_ids.is_empty() {
            machine.joints.retain(|j| match j {
                RecipeMachineJoint::GearMesh {
                    driving,
                    driven,
                    carrier,
                    ..
                } => {
                    !removed_joint_ids.contains(driven)
                        && driving
                            .as_ref()
                            .is_none_or(|d| !removed_joint_ids.contains(d))
                        && carrier
                            .as_ref()
                            .is_none_or(|c| !removed_joint_ids.contains(c))
                }
                RecipeMachineJoint::HardStop { target, .. } => !removed_joint_ids.contains(target),
                _ => true,
            });
            machine.drives.retain(|d| {
                let target = match d {
                    crate::recipe::RecipeMachineDrive::ConstantTorque { target, .. }
                    | crate::recipe::RecipeMachineDrive::VelocityServo { target, .. }
                    | crate::recipe::RecipeMachineDrive::HarmonicOscillator { target, .. } => {
                        target
                    }
                };
                !removed_joint_ids.contains(target)
            });
        }
    }
    Ok(format!("Removed part '{}'", removed.name))
}

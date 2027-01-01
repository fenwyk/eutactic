//! Click-to-mate coaxial/gear-mesh auto-alignment (`0.34 nm` clearance) and kinematic mate creation.

use eutactic_core::Assembly;
use glam::DVec3;

use crate::recipe::{AssemblyRecipe, RecipeMate};
use crate::recipe_expr::ScalarExpr;

use super::types::{
    CoaxialAlignResult, RecipeMateExt, VisualMateKind, VisualMateOptions, lit_vec3,
    unique_mate_slug,
};

/// Computes the exact rigid translation needed to coaxially align `moving_part_id` to
/// `ref_part_id` (or Ground) for a bearing/slide/screw mate, or position pitch circles at an
/// exact `0.34 nm` (`3.4 Å`) van der Waals clearance for a [`VisualMateKind::GearMesh`].
#[must_use]
pub fn compute_coaxial_auto_align(
    assembly: &Assembly,
    moving_part_id: u16,
    ref_part_id: Option<u16>,
    mate_kind: VisualMateKind,
) -> CoaxialAlignResult {
    compute_coaxial_auto_align_with_options(
        assembly,
        moving_part_id,
        ref_part_id,
        mate_kind,
        VisualMateOptions::default(),
    )
}

/// Computes rigid alignment for any axis (`X`, `Y`, `Z`, or arbitrary unit vector) and custom
/// target van der Waals clearance (`options.clearance_a`).
#[must_use]
pub fn compute_coaxial_auto_align_with_options(
    assembly: &Assembly,
    moving_part_id: u16,
    ref_part_id: Option<u16>,
    mate_kind: VisualMateKind,
    options: VisualMateOptions,
) -> CoaxialAlignResult {
    let axis = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
    let clearance = options.clearance_a.clamp(2.0, 12.0);
    let sep_dir = if axis.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let sep_dir = (sep_dir - axis * sep_dir.dot(axis)).normalize_or(DVec3::X);

    let posed = assembly.posed_positions();
    let part_stats = |pid: u16| -> Option<(DVec3, f64, f64)> {
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let center = 0.5 * (min_p + max_p);
        let mut min_r = f64::INFINITY;
        let mut max_r = 0.0_f64;
        for (a, &p) in assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let rel = p - center;
                let radial = (rel - axis * rel.dot(axis)).length();
                min_r = min_r.min(radial);
                max_r = max_r.max(radial);
            }
        }
        Some((center, min_r, max_r))
    };

    let Some((mov_c, _mov_r_in, mov_r_out)) = part_stats(moving_part_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: DVec3::ZERO,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    let Some(ref_id) = ref_part_id else {
        // Align coaxially onto the world axis line passing through the origin.
        let along = axis * mov_c.dot(axis);
        let delta = along - mov_c;
        return CoaxialAlignResult {
            delta_translation_a: delta,
            axis_origin_a: along,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    let Some((ref_c, ref_r_in, ref_r_out)) = part_stats(ref_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: mov_c,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    match mate_kind {
        VisualMateKind::GearMesh => {
            let target_sep = ref_r_out + mov_r_out + clearance;
            let target_center = ref_c + sep_dir * target_sep;
            let delta = target_center - mov_c;
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: target_center,
                axis_dir: axis,
                estimated_clearance_a: Some(clearance),
            }
        }
        VisualMateKind::RevoluteBearing
        | VisualMateKind::PrismaticSlide
        | VisualMateKind::HelicalScrew => {
            let delta = ref_c - mov_c;
            let est_gap = if ref_r_in > mov_r_out {
                Some(ref_r_in - mov_r_out)
            } else {
                Some((ref_r_out - mov_r_out).abs())
            };
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: ref_c,
                axis_dir: axis,
                estimated_clearance_a: est_gap,
            }
        }
    }
}

/// Appends a declarative kinematic mate (`Revolute`, `Prismatic`, `Helical`, or coupled `GearMesh`)
/// to `recipe.mates`, unlocking the Inspector scrubber, 3D mate axis gizmo, and `Simulate` mode.
pub fn recipe_add_mate(
    recipe: &mut AssemblyRecipe,
    moving_part_idx: usize,
    ref_part_idx: Option<usize>,
    mate_kind: VisualMateKind,
    axis_origin_a: DVec3,
    axis_dir: DVec3,
) -> Result<String, String> {
    recipe_add_mate_with_options(
        recipe,
        moving_part_idx,
        ref_part_idx,
        mate_kind,
        axis_origin_a,
        VisualMateOptions {
            axis_dir: axis_dir.to_array(),
            ..VisualMateOptions::default()
        },
    )
}

/// Appends a declarative kinematic mate using custom [`VisualMateOptions`] (axis, ratio, pitch, stroke).
pub fn recipe_add_mate_with_options(
    recipe: &mut AssemblyRecipe,
    moving_part_idx: usize,
    ref_part_idx: Option<usize>,
    mate_kind: VisualMateKind,
    axis_origin_a: DVec3,
    options: VisualMateOptions,
) -> Result<String, String> {
    let Some(moving_part) = recipe.parts.get(moving_part_idx) else {
        return Err("Moving part index is out of range.".to_string());
    };
    let moving_slug = moving_part.id.clone();
    let moving_name = moving_part.name.clone();
    let dir = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
    let stroke = options.stroke_limit_a.clamp(1.0, 60.0);
    let pitch = options.screw_pitch_a.clamp(1.0, 24.0);
    let ratio = if options.gear_ratio.abs() < 0.05 {
        -1.0
    } else {
        options.gear_ratio.clamp(-12.0, 12.0)
    };

    let mate_id = unique_mate_slug(recipe, &format!("{moving_slug}_mate"));
    let (mate, summary) = match mate_kind {
        VisualMateKind::RevoluteBearing => (
            RecipeMate::Revolute {
                id: Some(mate_id),
                name: format!("{moving_name} rotation"),
                part: moving_slug,
                axis_origin: lit_vec3(axis_origin_a.to_array()),
                axis_dir: lit_vec3(dir.to_array()),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Revolute Bearing mate on '{moving_name}'"),
        ),
        VisualMateKind::PrismaticSlide => (
            RecipeMate::Prismatic {
                id: Some(mate_id),
                name: format!("{moving_name} slide"),
                part: moving_slug,
                axis_dir: lit_vec3(dir.to_array()),
                offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                min_angstrom: ScalarExpr::Literal(-stroke),
                max_angstrom: ScalarExpr::Literal(stroke),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Prismatic Slide (±{stroke:.1} Å) on '{moving_name}'"),
        ),
        VisualMateKind::HelicalScrew => (
            RecipeMate::Helical {
                id: Some(mate_id),
                name: format!("{moving_name} screw"),
                part: moving_slug,
                axis_origin: lit_vec3(axis_origin_a.to_array()),
                axis_dir: lit_vec3(dir.to_array()),
                pitch_angstrom: ScalarExpr::Literal(pitch),
                turns: Some(ScalarExpr::Literal(0.0)),
                min_turns: ScalarExpr::Literal(-2.0),
                max_turns: ScalarExpr::Literal(2.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Helical Screw ({pitch:.1} Å/rev) on '{moving_name}'"),
        ),
        VisualMateKind::GearMesh => {
            let driver_mate_id = if let Some(ref_idx) = ref_part_idx
                && let Some(ref_part) = recipe.parts.get(ref_idx)
            {
                let ref_slug = ref_part.id.clone();
                let ref_name = ref_part.name.clone();
                if let Some(existing) = recipe
                    .mates
                    .iter()
                    .find(|m| m.part_slug() == ref_slug && matches!(m, RecipeMate::Revolute { .. }))
                    .and_then(|m| m.id_opt().map(ToString::to_string))
                {
                    Some(existing)
                } else {
                    let drv_id = unique_mate_slug(recipe, &format!("{ref_slug}_driver"));
                    recipe.mates.push(RecipeMate::Revolute {
                        id: Some(drv_id.clone()),
                        name: format!("{ref_name} rotation"),
                        part: ref_slug,
                        axis_origin: lit_vec3([0.0, 0.0, axis_origin_a.z]),
                        axis_dir: lit_vec3(dir.to_array()),
                        angle_deg: Some(ScalarExpr::Literal(0.0)),
                        min_deg: ScalarExpr::Literal(-180.0),
                        max_deg: ScalarExpr::Literal(180.0),
                        coupled_to: None,
                        ratio: None,
                    });
                    Some(drv_id)
                }
            } else {
                None
            };
            (
                RecipeMate::Revolute {
                    id: Some(mate_id),
                    name: format!("{moving_name} gear mesh"),
                    part: moving_slug,
                    axis_origin: lit_vec3(axis_origin_a.to_array()),
                    axis_dir: lit_vec3(dir.to_array()),
                    angle_deg: Some(ScalarExpr::Literal(0.0)),
                    min_deg: ScalarExpr::Literal(-180.0),
                    max_deg: ScalarExpr::Literal(180.0),
                    coupled_to: driver_mate_id,
                    ratio: Some(ScalarExpr::Literal(ratio)),
                },
                format!("Added coupled {ratio:.2}:1 Gear Mesh mate on '{moving_name}'"),
            )
        }
    };

    recipe.mates.push(mate);
    Ok(summary)
}

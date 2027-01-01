//! Multibody `MachineSpec` compilation and reverse-export from declarative [`AssemblyRecipe`] definitions.

use std::collections::HashMap;

use eutactic_core::Assembly;
use glam::DVec3;
use serde::Serialize;

use crate::recipe_expr::{ScalarExpr, Vec3Expr, eval_vec3};

use super::schema::{
    AssemblyRecipe, RecipeError, RecipeFluidZone, RecipeMachine, RecipeMachineDrive,
    RecipeMachineJoint,
};

/// Compiles an [`AssemblyRecipe`]'s optional `[machine]` section into a validated
/// [`eutactic_phys::MachineSpec`] ready for [`eutactic_phys::MultibodySimulation`].
pub fn compile_recipe_machine(
    recipe: &AssemblyRecipe,
) -> Result<Option<eutactic_phys::MachineSpec>, RecipeError> {
    let Some(ref m) = recipe.machine else {
        return Ok(None);
    };
    let params = recipe.resolved_env()?;
    let mut part_lookup: HashMap<&str, u16> = HashMap::new();
    let mut next_pid: u16 = 0;
    for p in &recipe.parts {
        if p.weld_to.is_some() {
            continue;
        }
        let pid = next_pid;
        next_pid = next_pid.checked_add(1).ok_or_else(|| {
            RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
        })?;
        part_lookup.insert(p.id.as_str(), pid);
    }
    for p in &recipe.parts {
        if let Some(ref target) = p.weld_to
            && let Some(&pid) = part_lookup.get(target.as_str())
        {
            part_lookup.insert(p.id.as_str(), pid);
        }
    }

    // First pass: collect primary joint slug -> index mapping.
    let mut joint_lookup: HashMap<&str, usize> = HashMap::new();
    for (j_idx, j) in m.joints.iter().enumerate() {
        let id_opt = match j {
            RecipeMachineJoint::RevoluteBearing { id, .. }
            | RecipeMachineJoint::PrismaticSlide { id, .. }
            | RecipeMachineJoint::HelicalScrew { id, .. }
            | RecipeMachineJoint::CompliantFlexure { id, .. }
            | RecipeMachineJoint::FreeRigidBody { id, .. } => Some(id.as_str()),
            RecipeMachineJoint::GearMesh { .. } | RecipeMachineJoint::HardStop { .. } => None,
        };
        if let Some(slug) = id_opt
            && joint_lookup.insert(slug, j_idx).is_some()
        {
            return Err(RecipeError::Validation(format!(
                "Duplicate machine joint id '{slug}'."
            )));
        }
    }

    let lookup_part = |slug: &str| -> Result<u16, RecipeError> {
        part_lookup.get(slug).copied().ok_or_else(|| {
            RecipeError::Validation(format!(
                "Machine joint references unknown part id '{slug}'."
            ))
        })
    };
    let lookup_joint = |slug: &str| -> Result<usize, RecipeError> {
        joint_lookup.get(slug).copied().ok_or_else(|| {
            RecipeError::Validation(format!(
                "Machine constraint/drive references unknown joint id '{slug}'."
            ))
        })
    };

    let mut compiled_joints = Vec::with_capacity(m.joints.len());
    for j in &m.joints {
        let cj = match j {
            RecipeMachineJoint::RevoluteBearing {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                pmf_amplitude_mev,
                pmf_harmonics,
                radial_stiffness_npm,
                drag_coeff_nms_rad,
                ..
            } => eutactic_phys::MachineJointSpec::RevoluteBearing {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 12.0,
                },
                pmf_harmonics: pmf_harmonics.unwrap_or(6),
                radial_stiffness_npm: match radial_stiffness_npm {
                    Some(e) => e.eval(&params)?,
                    None => 250.0,
                },
                drag_coeff_nms_rad: match drag_coeff_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-30,
                },
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            RecipeMachineJoint::PrismaticSlide {
                name,
                part,
                parent,
                axis_dir,
                pmf_amplitude_mev,
                pmf_period_a,
                lateral_stiffness_npm,
                drag_coeff_ns_m,
                ..
            } => eutactic_phys::MachineJointSpec::PrismaticSlide {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 14.0,
                },
                pmf_period_a: match pmf_period_a {
                    Some(e) => e.eval(&params)?,
                    None => 2.46,
                },
                lateral_stiffness_npm: match lateral_stiffness_npm {
                    Some(e) => e.eval(&params)?,
                    None => 280.0,
                },
                drag_coeff_ns_m: match drag_coeff_ns_m {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-13,
                },
                q_init_m: 0.0,
                v_init_m_s: 0.0,
                min_m: None,
                max_m: None,
            },
            RecipeMachineJoint::HelicalScrew {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                pitch_a_per_rev,
                pmf_amplitude_mev,
                pmf_harmonics,
                drag_coeff_nms_rad,
                ..
            } => eutactic_phys::MachineJointSpec::HelicalScrew {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                pitch_a_per_rev: pitch_a_per_rev.eval(&params)?,
                pmf_amplitude_mev: match pmf_amplitude_mev {
                    Some(e) => e.eval(&params)?,
                    None => 18.0,
                },
                pmf_harmonics: pmf_harmonics.unwrap_or(6),
                drag_coeff_nms_rad: match drag_coeff_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 2.0e-30,
                },
                q_init_rad: 0.0,
                v_init_rad_s: 0.0,
            },
            RecipeMachineJoint::GearMesh {
                name,
                driving,
                driven,
                carrier,
                ratio,
                tooth_stiffness_nm_rad,
                backlash_rad,
                mesh_damping_nms_rad,
            } => eutactic_phys::MachineJointSpec::GearMesh {
                name: name.clone(),
                driving_joint: match driving {
                    Some(d) => Some(lookup_joint(d)?),
                    None => None,
                },
                driven_joint: lookup_joint(driven)?,
                carrier_joint: match carrier {
                    Some(c) => Some(lookup_joint(c)?),
                    None => None,
                },
                ratio: ratio.eval(&params)?,
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: match tooth_stiffness_nm_rad {
                    Some(e) => e.eval(&params)?,
                    None => 3.0e-17,
                },
                backlash_rad: match backlash_rad {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                mesh_damping_nms_rad: match mesh_damping_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 4.0e-31,
                },
                contact_profile: None,
            },
            RecipeMachineJoint::CompliantFlexure {
                name,
                part,
                parent,
                axis_origin,
                axis_dir,
                is_rotational,
                stiffness_si,
                cubic_stiffness_si,
                drag_coeff_si,
                ..
            } => eutactic_phys::MachineJointSpec::CompliantFlexure {
                name: name.clone(),
                part_id: lookup_part(part)?,
                parent_joint: match parent {
                    Some(p) => Some(lookup_joint(p)?),
                    None => None,
                },
                axis_origin_a: eval_vec3(axis_origin, &params)?.to_array(),
                axis_dir: eval_vec3(axis_dir, &params)?
                    .normalize_or(DVec3::Z)
                    .to_array(),
                is_rotational: *is_rotational,
                stiffness_si: match stiffness_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                cubic_stiffness_si: match cubic_stiffness_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                drag_coeff_si: match drag_coeff_si {
                    Some(e) => e.eval(&params)?,
                    None => 0.0,
                },
                q_init: 0.0,
                v_init: 0.0,
                calibration_source: eutactic_phys::ComplianceCalibrationSource::HandTyped,
            },
            RecipeMachineJoint::HardStop {
                name,
                target,
                min_q,
                max_q,
                wall_stiffness_si,
            } => eutactic_phys::MachineJointSpec::HardStop {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                min_q: min_q.eval(&params)?,
                max_q: max_q.eval(&params)?,
                wall_stiffness_si: wall_stiffness_si.eval(&params)?,
                cubic_wall_si: 0.0,
            },
            RecipeMachineJoint::FreeRigidBody {
                name,
                part,
                reference_origin,
                reference_axis,
                drag_linear_ns_m,
                drag_rotational_nms_rad,
                pos_init_a,
                vel_init_m_s,
                omega_init_rad_s,
                drive_is_linear,
                ..
            } => eutactic_phys::MachineJointSpec::FreeRigidBody {
                name: name.clone(),
                part_id: lookup_part(part)?,
                reference_origin_a: match reference_origin {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                reference_axis: match reference_axis {
                    Some(v) => eval_vec3(v, &params)?.normalize_or(DVec3::Z).to_array(),
                    None => [0.0, 0.0, 1.0],
                },
                drag_linear_ns_m: match drag_linear_ns_m {
                    Some(e) => e.eval(&params)?,
                    None => 1.0e-12,
                },
                drag_rotational_nms_rad: match drag_rotational_nms_rad {
                    Some(e) => e.eval(&params)?,
                    None => 1.5e-30,
                },
                pos_init_a: match pos_init_a {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                vel_init_m_s: match vel_init_m_s {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                omega_init_rad_s: match omega_init_rad_s {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                },
                drive_is_linear: *drive_is_linear,
            },
        };
        compiled_joints.push(cj);
    }

    let mut compiled_drives = Vec::with_capacity(m.drives.len());
    for d in &m.drives {
        let cd = match d {
            RecipeMachineDrive::ConstantTorque {
                name,
                target,
                effort_si,
            } => eutactic_phys::MachineDriveSpec::ConstantTorque {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                effort_si: effort_si.eval(&params)?,
            },
            RecipeMachineDrive::VelocityServo {
                name,
                target,
                target_vel_si,
                kp_si,
                max_effort_si,
            } => eutactic_phys::MachineDriveSpec::VelocityServo {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                target_vel_si: target_vel_si.eval(&params)?,
                kp_si: kp_si.eval(&params)?,
                max_effort_si: max_effort_si.eval(&params)?,
            },
            RecipeMachineDrive::HarmonicOscillator {
                name,
                target,
                amplitude_si,
                frequency_hz,
            } => eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                name: name.clone(),
                target_joint: lookup_joint(target)?,
                amplitude_si: amplitude_si.eval(&params)?,
                frequency_hz: frequency_hz.eval(&params)?,
                phase_rad: 0.0,
            },
        };
        compiled_drives.push(cd);
    }

    let mut compiled_fluid_zones = Vec::with_capacity(m.fluid_zones.len());
    for (z_idx, fz) in m.fluid_zones.iter().enumerate() {
        let species = eutactic_phys::FluidSpecies::from_name(&fz.species).ok_or_else(|| {
            RecipeError::Validation(format!(
                "fluid_zones[{z_idx}] unknown species '{}' (expected ne, ar, h2, n2, o2, co2, ch4, h2o, c2h2, c2h4)",
                fz.species
            ))
        })?;
        let volume = match fz.shape.trim().to_ascii_lowercase().as_str() {
            "box" | "aabb" => {
                let min_v = match fz.min.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [-10.0, -10.0, -10.0],
                };
                let max_v = match fz.max.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [10.0, 10.0, 10.0],
                };
                eutactic_phys::FluidVolumeSpec::Box {
                    min_a: min_v,
                    max_a: max_v,
                }
            }
            "cylinder" | "tube" => {
                let center_v = match fz.center.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.to_array(),
                    None => [0.0, 0.0, 0.0],
                };
                let axis_v = match fz.axis.as_ref() {
                    Some(v) => eval_vec3(v, &params)?.normalize_or(DVec3::Z).to_array(),
                    None => [0.0, 0.0, 1.0],
                };
                let r = match fz.radius.as_ref() {
                    Some(e) => e.eval(&params)?,
                    None => 10.0,
                };
                let hl = match fz.half_length.as_ref() {
                    Some(e) => e.eval(&params)?,
                    None => 8.0,
                };
                eutactic_phys::FluidVolumeSpec::Cylinder {
                    center_a: center_v,
                    axis: axis_v,
                    radius_a: r,
                    half_length_a: hl,
                }
            }
            other => {
                return Err(RecipeError::Validation(format!(
                    "fluid_zones[{z_idx}] unknown shape '{other}' (expected 'box' or 'cylinder')"
                )));
            }
        };
        let port_plane =
            if let (Some(po), Some(pn)) = (fz.port_origin.as_ref(), fz.port_normal.as_ref()) {
                let aperture = match fz.port_aperture_radius.as_ref() {
                    Some(e) => Some(e.eval(&params)?),
                    None => None,
                };
                Some(eutactic_phys::FluidPortPlane {
                    origin_a: eval_vec3(po, &params)?.to_array(),
                    normal: eval_vec3(pn, &params)?.normalize_or(DVec3::Z).to_array(),
                    aperture_radius_a: aperture,
                })
            } else {
                None
            };
        let temp_k = match fz.temperature_k.as_ref() {
            Some(e) => e.eval(&params)?,
            None => {
                if m.temperature_k > 0.0 {
                    m.temperature_k
                } else {
                    300.0
                }
            }
        };
        let target_p = match fz.target_pressure_mpa.as_ref() {
            Some(e) => Some(e.eval(&params)?),
            None => None,
        };
        compiled_fluid_zones.push(eutactic_phys::FluidZoneSpec {
            name: fz.name.clone(),
            species,
            molecule_count: fz.molecule_count,
            target_pressure_mpa: target_p,
            volume,
            temperature_k: temp_k,
            port_plane,
            enforce_volume_walls: fz.enforce_volume_walls,
            seed: 0xF101_D000_0000_0042_u64.wrapping_add(z_idx as u64 * 17),
        });
    }

    Ok(Some(eutactic_phys::MachineSpec {
        name: recipe.name.clone(),
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: m.temperature_k,
        dt_fs: m.dt_fs,
        seed: 0xE07A_C71C_0011_0001,
        joints: compiled_joints,
        drives: compiled_drives,
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: compiled_fluid_zones,
    }))
}

/// Compiles an [`AssemblyRecipe`]'s `[machine]` section AND automatically derives exact physical
/// van der Waals flank-contact deadbands from `assembly`'s real atomic coordinates for every
/// `GearMesh` whose `backlash_rad` was omitted (`None`) in the recipe.
pub fn compile_recipe_machine_for_assembly(
    recipe: &AssemblyRecipe,
    assembly: &Assembly,
) -> Result<Option<eutactic_phys::MachineSpec>, RecipeError> {
    let Some(mut spec) = compile_recipe_machine(recipe)? else {
        return Ok(None);
    };
    let Some(ref m) = recipe.machine else {
        return Ok(Some(spec));
    };
    let auto_indices: Vec<usize> = m
        .joints
        .iter()
        .enumerate()
        .filter_map(|(idx, j)| {
            matches!(
                j,
                RecipeMachineJoint::GearMesh {
                    backlash_rad: None,
                    ..
                }
            )
            .then_some(idx)
        })
        .collect();
    if !auto_indices.is_empty() {
        let mut calibrated_copy = spec.clone();
        let _ = calibrated_copy.calibrate_gear_meshes(assembly);
        for &idx in &auto_indices {
            if let (Some(src), Some(dst)) =
                (calibrated_copy.joints.get(idx), spec.joints.get_mut(idx))
            {
                *dst = src.clone();
            }
        }
    }
    let auto_flex_indices: Vec<usize> = m
        .joints
        .iter()
        .enumerate()
        .filter_map(|(idx, j)| {
            matches!(
                j,
                RecipeMachineJoint::CompliantFlexure {
                    stiffness_si: None,
                    ..
                }
            )
            .then_some(idx)
        })
        .collect();
    if !auto_flex_indices.is_empty() {
        let delta = eutactic_phys::select_bundled_delta_for_assembly(assembly);
        let cfg = eutactic_phys::FlexureProbeConfig {
            relax_steps: 70,
            ..eutactic_phys::FlexureProbeConfig::default()
        };
        let mut calibrated_copy = spec.clone();
        if eutactic_phys::calibrate_machine_compliance(
            assembly,
            &mut calibrated_copy,
            &cfg,
            delta.as_ref(),
        )
        .is_ok()
        {
            for &idx in &auto_flex_indices {
                if let (Some(src), Some(dst)) =
                    (calibrated_copy.joints.get(idx), spec.joints.get_mut(idx))
                {
                    *dst = src.clone();
                }
            }
        }
    }
    if !m.modal_elastic_parts.is_empty() {
        let mut modal_pids = Vec::new();
        for slug in &m.modal_elastic_parts {
            if let Some(pos) = recipe.parts.iter().position(|p| p.id == *slug)
                && let Ok(pid) = u16::try_from(pos)
            {
                modal_pids.push(pid);
            }
        }
        if !modal_pids.is_empty() {
            let delta = eutactic_phys::select_bundled_delta_for_assembly(assembly);
            let cfg = eutactic_phys::ModalElasticConfig::default();
            let _ = eutactic_phys::enable_modal_elasticity(
                assembly,
                &mut spec,
                &modal_pids,
                &cfg,
                delta.as_ref(),
            );
        }
    }
    Ok(Some(spec))
}

fn slugify_identifier(raw: &str, fallback_prefix: &str, index: usize) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        format!("{fallback_prefix}_{index}")
    } else {
        trimmed.to_string()
    }
}

/// Converts a live [`eutactic_phys::MachineSpec`] back into a declarative [`RecipeMachine`]
/// section referencing part `id` slugs from `recipe` (or `part_N` fallback slugs if `recipe` is
/// `None`), suitable for serializing cleanly back into `.eutactic.toml`.
#[must_use]
pub fn recipe_machine_from_spec(
    recipe: Option<&AssemblyRecipe>,
    spec: &eutactic_phys::MachineSpec,
) -> RecipeMachine {
    let part_slug = |part_id: u16| -> String {
        recipe
            .and_then(|r| r.parts.get(usize::from(part_id)).map(|p| p.id.clone()))
            .unwrap_or_else(|| format!("part_{part_id}"))
    };

    // Assign deterministic unique slugs for every joint in `spec.joints`.
    let mut used_slugs = std::collections::BTreeSet::new();
    let mut joint_slugs: Vec<String> = Vec::with_capacity(spec.joints.len());
    for (idx, j) in spec.joints.iter().enumerate() {
        let base = slugify_identifier(j.name(), "joint", idx);
        let mut candidate = base.clone();
        let mut suffix = 2usize;
        while !used_slugs.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        joint_slugs.push(candidate);
    }

    let lit_vec3 = |v: [f64; 3]| -> Vec3Expr {
        [
            ScalarExpr::Literal(v[0]),
            ScalarExpr::Literal(v[1]),
            ScalarExpr::Literal(v[2]),
        ]
    };

    let mut joints = Vec::with_capacity(spec.joints.len());
    for (idx, j) in spec.joints.iter().enumerate() {
        let id = joint_slugs[idx].clone();
        match j {
            eutactic_phys::MachineJointSpec::RevoluteBearing {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                pmf_amplitude_mev,
                pmf_harmonics,
                radial_stiffness_npm,
                drag_coeff_nms_rad,
                ..
            } => joints.push(RecipeMachineJoint::RevoluteBearing {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_harmonics: Some(*pmf_harmonics),
                radial_stiffness_npm: Some(ScalarExpr::Literal(*radial_stiffness_npm)),
                drag_coeff_nms_rad: Some(ScalarExpr::Literal(*drag_coeff_nms_rad)),
            }),
            eutactic_phys::MachineJointSpec::PrismaticSlide {
                name,
                part_id,
                parent_joint,
                axis_dir,
                pmf_amplitude_mev,
                pmf_period_a,
                lateral_stiffness_npm,
                drag_coeff_ns_m,
                ..
            } => joints.push(RecipeMachineJoint::PrismaticSlide {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_dir: lit_vec3(*axis_dir),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_period_a: Some(ScalarExpr::Literal(*pmf_period_a)),
                lateral_stiffness_npm: Some(ScalarExpr::Literal(*lateral_stiffness_npm)),
                drag_coeff_ns_m: Some(ScalarExpr::Literal(*drag_coeff_ns_m)),
            }),
            eutactic_phys::MachineJointSpec::HelicalScrew {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                pitch_a_per_rev,
                pmf_amplitude_mev,
                pmf_harmonics,
                drag_coeff_nms_rad,
                ..
            } => joints.push(RecipeMachineJoint::HelicalScrew {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                pitch_a_per_rev: ScalarExpr::Literal(*pitch_a_per_rev),
                pmf_amplitude_mev: Some(ScalarExpr::Literal(*pmf_amplitude_mev)),
                pmf_harmonics: Some(*pmf_harmonics),
                drag_coeff_nms_rad: Some(ScalarExpr::Literal(*drag_coeff_nms_rad)),
            }),
            eutactic_phys::MachineJointSpec::GearMesh {
                name,
                driving_joint,
                driven_joint,
                carrier_joint,
                ratio,
                tooth_stiffness_nm_rad,
                backlash_rad,
                mesh_damping_nms_rad,
                ..
            } => {
                if let Some(driven) = joint_slugs.get(*driven_joint).cloned() {
                    joints.push(RecipeMachineJoint::GearMesh {
                        name: name.clone(),
                        driving: driving_joint.and_then(|d| joint_slugs.get(d).cloned()),
                        driven,
                        carrier: carrier_joint.and_then(|c| joint_slugs.get(c).cloned()),
                        ratio: ScalarExpr::Literal(*ratio),
                        tooth_stiffness_nm_rad: Some(ScalarExpr::Literal(*tooth_stiffness_nm_rad)),
                        backlash_rad: Some(ScalarExpr::Literal(*backlash_rad)),
                        mesh_damping_nms_rad: Some(ScalarExpr::Literal(*mesh_damping_nms_rad)),
                    });
                }
            }
            eutactic_phys::MachineJointSpec::CompliantFlexure {
                name,
                part_id,
                parent_joint,
                axis_origin_a,
                axis_dir,
                is_rotational,
                stiffness_si,
                cubic_stiffness_si,
                drag_coeff_si,
                ..
            } => joints.push(RecipeMachineJoint::CompliantFlexure {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                parent: parent_joint.and_then(|p| joint_slugs.get(p).cloned()),
                axis_origin: lit_vec3(*axis_origin_a),
                axis_dir: lit_vec3(*axis_dir),
                is_rotational: *is_rotational,
                stiffness_si: Some(ScalarExpr::Literal(*stiffness_si)),
                cubic_stiffness_si: Some(ScalarExpr::Literal(*cubic_stiffness_si)),
                drag_coeff_si: Some(ScalarExpr::Literal(*drag_coeff_si)),
            }),
            eutactic_phys::MachineJointSpec::HardStop {
                name,
                target_joint,
                min_q,
                max_q,
                wall_stiffness_si,
                ..
            } => {
                if let Some(target) = joint_slugs.get(*target_joint).cloned() {
                    joints.push(RecipeMachineJoint::HardStop {
                        name: name.clone(),
                        target,
                        min_q: ScalarExpr::Literal(*min_q),
                        max_q: ScalarExpr::Literal(*max_q),
                        wall_stiffness_si: ScalarExpr::Literal(*wall_stiffness_si),
                    });
                }
            }
            eutactic_phys::MachineJointSpec::FreeRigidBody {
                name,
                part_id,
                reference_origin_a,
                reference_axis,
                drag_linear_ns_m,
                drag_rotational_nms_rad,
                pos_init_a,
                vel_init_m_s,
                omega_init_rad_s,
                drive_is_linear,
            } => joints.push(RecipeMachineJoint::FreeRigidBody {
                id,
                name: name.clone(),
                part: part_slug(*part_id),
                reference_origin: Some(lit_vec3(*reference_origin_a)),
                reference_axis: Some(lit_vec3(*reference_axis)),
                drag_linear_ns_m: Some(ScalarExpr::Literal(*drag_linear_ns_m)),
                drag_rotational_nms_rad: Some(ScalarExpr::Literal(*drag_rotational_nms_rad)),
                pos_init_a: Some(lit_vec3(*pos_init_a)),
                vel_init_m_s: Some(lit_vec3(*vel_init_m_s)),
                omega_init_rad_s: Some(lit_vec3(*omega_init_rad_s)),
                drive_is_linear: *drive_is_linear,
            }),
            eutactic_phys::MachineJointSpec::StewartStrut { .. } => {
                // Stewart hexapod strut linkages are bound by the parametric workstation preset.
            }
        }
    }

    let mut drives = Vec::with_capacity(spec.drives.len());
    for d in &spec.drives {
        let Some(target) = joint_slugs.get(d.target_joint()).cloned() else {
            continue;
        };
        match d {
            eutactic_phys::MachineDriveSpec::ConstantTorque {
                name, effort_si, ..
            } => drives.push(RecipeMachineDrive::ConstantTorque {
                name: name.clone(),
                target,
                effort_si: ScalarExpr::Literal(*effort_si),
            }),
            eutactic_phys::MachineDriveSpec::VelocityServo {
                name,
                target_vel_si,
                kp_si,
                max_effort_si,
                ..
            } => drives.push(RecipeMachineDrive::VelocityServo {
                name: name.clone(),
                target,
                target_vel_si: ScalarExpr::Literal(*target_vel_si),
                kp_si: ScalarExpr::Literal(*kp_si),
                max_effort_si: ScalarExpr::Literal(*max_effort_si),
            }),
            eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                name,
                amplitude_si,
                frequency_hz,
                ..
            } => drives.push(RecipeMachineDrive::HarmonicOscillator {
                name: name.clone(),
                target,
                amplitude_si: ScalarExpr::Literal(*amplitude_si),
                frequency_hz: ScalarExpr::Literal(*frequency_hz),
            }),
        }
    }

    let modal_elastic_parts = spec
        .modal_parts
        .iter()
        .map(|mp| part_slug(mp.part_id))
        .collect();
    let fluid_zones = spec
        .fluid_zones
        .iter()
        .map(|fz| {
            let (shape, min, max, center, axis, radius, half_length) = match fz.volume {
                eutactic_phys::FluidVolumeSpec::Box { min_a, max_a } => (
                    "box".to_string(),
                    Some(lit_vec3(min_a)),
                    Some(lit_vec3(max_a)),
                    None,
                    None,
                    None,
                    None,
                ),
                eutactic_phys::FluidVolumeSpec::Cylinder {
                    center_a,
                    axis,
                    radius_a,
                    half_length_a,
                } => (
                    "cylinder".to_string(),
                    None,
                    None,
                    Some(lit_vec3(center_a)),
                    Some(lit_vec3(axis)),
                    Some(ScalarExpr::Literal(radius_a)),
                    Some(ScalarExpr::Literal(half_length_a)),
                ),
            };
            RecipeFluidZone {
                name: fz.name.clone(),
                species: fz.species.slug().to_string(),
                molecule_count: fz.molecule_count,
                target_pressure_mpa: fz.target_pressure_mpa.map(ScalarExpr::Literal),
                shape,
                min,
                max,
                center,
                axis,
                radius,
                half_length,
                temperature_k: Some(ScalarExpr::Literal(fz.temperature_k)),
                port_origin: fz.port_plane.map(|p| lit_vec3(p.origin_a)),
                port_normal: fz.port_plane.map(|p| lit_vec3(p.normal)),
                port_aperture_radius: fz
                    .port_plane
                    .and_then(|p| p.aperture_radius_a)
                    .map(ScalarExpr::Literal),
                enforce_volume_walls: fz.enforce_volume_walls,
            }
        })
        .collect();

    RecipeMachine {
        temperature_k: spec.temperature_k,
        dt_fs: spec.dt_fs,
        joints,
        drives,
        modal_elastic_parts,
        fluid_zones,
    }
}

/// Formats a standalone `[machine]` TOML snippet for copying into any `.eutactic.toml` recipe.
pub fn recipe_machine_to_toml_snippet(machine: &RecipeMachine) -> Result<String, RecipeError> {
    #[derive(Serialize)]
    struct Wrapper<'a> {
        machine: &'a RecipeMachine,
    }
    Ok(toml::to_string_pretty(&Wrapper { machine })?)
}

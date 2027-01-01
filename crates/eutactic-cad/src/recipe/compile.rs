//! Declarative recipe compiler: CSG volumes, crystal/CNT materialization, covalent welding, and passivation.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, Hybridization, ImportOptions, InlineBond, KinematicMate, MateCoupling, MillerPlane,
    Motif, MotifSite, PartMeta, Passivant, PassivationOptions, PassivationRegion, RigidTransform,
    SpatialHash, StructureFormat, UnitCell, VolumeExpr, generate_cnt, import_structure_str,
    infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use glam::{DQuat, DVec3, EulerRot};

use crate::orthogonal_gears::{SpokedRingGearSpec, build_spoked_ring_gear_local};
use crate::presets::{
    BuildOutput, PresetKind, PresetParams, build_preset, prune_undercoordinated_stubs,
};
use crate::reactive_subbox::{ReactiveArmScale, ReactiveScenario};
use crate::recipe_expr::eval_vec3;

use super::schema::{
    AssemblyRecipe, RecipeError, RecipeGeometry, RecipeMate, RecipeMotif, RecipePassivantKind,
    RecipePassivation, RecipeRepeat, RecipeVolume,
};

/// Covalently grafts `child_atoms` (for example a CNT journal shaft) onto `host_atoms`
/// (for example diamondoid thrust endcaps) under a single shared `part_id`.
///
/// 1. Removes host atoms closer than `1.38 Å` to any child atom (hard steric overlap) and
///    prunes under-coordinated host stubs.
/// 2. Merges `child_atoms` into `host_atoms` and infers all intra-part + cross-interface
///    covalent bonds (`1.38–1.85 Å`, e.g. `C(sp²)–C(sp³)` heterojunction bonds).
/// 3. Removes only *unbonded* (non-1-2, non-1-3) surface host atoms sitting in the
///    `[1.86, 2.75) Å` H–H collision dead zone of `child_atoms`—preserving the covalently
///    bonded interface atoms AND their 4-coordinated 1-3 diamond bilayer neighbors—then
///    re-infers clean covalent bonds for passivation.
pub(crate) fn weld_atoms_covalently(
    host_atoms: &mut Vec<Atom>,
    mut child_atoms: Vec<Atom>,
    part_id: u16,
) {
    let mut child_grid = SpatialHash::new(3.0);
    for (idx, a) in child_atoms.iter().enumerate() {
        child_grid.insert(idx, a.position());
    }
    // Step 1: Drop only true atomic collisions (< 1.15 Å) so covalent bond distances (1.15..1.85 Å,
    // which relax to ~1.52 Å under FIRE) and 1-3 bilayer neighbors survive intact into bond inference.
    host_atoms.retain(|ha| {
        let p = ha.position();
        let mut overlap = false;
        child_grid.for_each_in_radius(p, 1.15, |j| {
            if let Some(ca) = child_atoms.get(j)
                && p.distance(ca.position()) < 1.15
            {
                overlap = true;
            }
        });
        !overlap
    });
    prune_undercoordinated_stubs(host_atoms, part_id, 2);

    // Step 2: Merge and infer real cross-interface covalent bonds.
    let host_len = host_atoms.len();
    for a in &mut child_atoms {
        a.part_id = part_id;
        a.bonds.clear();
    }
    host_atoms.extend(child_atoms);
    infer_part_bonds(host_atoms, part_id);

    // Step 3: Iteratively prune any host atom that has a non-1-2, non-1-3 steric conflict
    // with any child atom:
    //   - `< 2.15 Å` against any non-1-2/non-1-3 child atom (prevents C-C intra-part clash)
    //   - `< 2.85 Å` whenever either atom still has open valence (prevents C-H / H-H clash
    //     once `passivate_part` caps the remaining dangling bonds).
    // Directly bonded (1-2) interface atoms and their 1-3 diamond bilayer neighbors are kept
    // intact so real C(sp²)-C(sp³) covalent heterojunction bonds survive cleanly.
    let is_12_or_13 = |atoms: &[Atom], u: usize, v: usize| -> bool {
        if atoms[u].bonds.iter().any(|b| b.target() == v) {
            return true;
        }
        atoms[u].bonds.iter().any(|b| {
            let mid = b.target();
            atoms
                .get(mid)
                .is_some_and(|am| am.bonds.iter().any(|b2| b2.target() == v))
        })
    };

    let mut cur_host_len = host_len;
    for _ in 0..8 {
        let mut drop_host = vec![false; cur_host_len];
        let mut any_dropped = false;
        for i in 0..cur_host_len {
            let ai = &host_atoms[i];
            let pi = ai.position();
            let host_bonded_to_child = ai.bonds.iter().any(|b| b.target() >= cur_host_len);
            let host_needs_h = ai.bond_count() < ai.target_valence();
            for c in cur_host_len..host_atoms.len() {
                let ac = &host_atoms[c];
                let d = pi.distance(ac.position());
                if d >= 3.10 {
                    continue;
                }
                if is_12_or_13(host_atoms, i, c) {
                    continue;
                }
                let child_needs_h = ac.bond_count() < ac.target_valence();
                let min_allowed = if host_bonded_to_child && !host_needs_h {
                    // Already covalently anchored to the CNT (0 H atoms on this carbon): only
                    // drop if there is a true non-1-3 steric collision (< 1.85 Å) so FIRE can
                    // relax `dz ~ 1.23 Å` heterojunction seams cleanly to 1.52 Å.
                    1.85
                } else if host_needs_h {
                    3.05
                } else if child_needs_h {
                    2.80
                } else {
                    2.15
                };
                if d < min_allowed {
                    drop_host[i] = true;
                    any_dropped = true;
                    break;
                }
            }
        }
        if !any_dropped {
            break;
        }
        let mut new_host: Vec<Atom> = Vec::with_capacity(cur_host_len);
        for (i, a) in host_atoms.drain(..cur_host_len).enumerate() {
            if !drop_host[i] {
                new_host.push(a);
            }
        }
        let kept_child: Vec<Atom> = std::mem::take(host_atoms);
        prune_undercoordinated_stubs(&mut new_host, part_id, 2);
        cur_host_len = new_host.len();
        *host_atoms = new_host;
        for mut a in kept_child {
            a.bonds.clear();
            host_atoms.push(a);
        }
        infer_part_bonds(host_atoms, part_id);
    }
}

/// Compiles and materializes a validated [`AssemblyRecipe`] into a full [`BuildOutput`]
/// (atoms, covalent bonds, passivation, kinematic mates, and Atomic DRC).
pub fn build_recipe(
    recipe: &AssemblyRecipe,
    host_budget: &BuildBudget,
) -> Result<BuildOutput, RecipeError> {
    recipe.validate_structure()?;
    let params = recipe.resolved_env()?;

    let effective_max = match recipe.max_atoms {
        Some(m) => m.min(host_budget.max_atoms),
        None => host_budget.max_atoms,
    };
    let budget = BuildBudget {
        max_atoms: effective_max,
        cancel: host_budget.cancel.clone(),
    };

    let mut asm = Assembly::new(recipe.name.clone());
    let mut part_id_lookup: HashMap<String, u16> = HashMap::new();
    let mut combined_stats = eutactic_core::PassivationStats::default();
    let mut next_pid_u16: u16 = 0;
    type PresetCacheKey = (PresetKind, Vec<(String, u64)>, Vec<(String, String)>);
    let mut preset_cache: HashMap<PresetCacheKey, BuildOutput> = HashMap::new();

    // Collect parts that covalently weld onto a host part so both are combined before passivation.
    let mut welded_children: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, p) in recipe.parts.iter().enumerate() {
        if let Some(ref target) = p.weld_to {
            welded_children
                .entry(target.as_str())
                .or_default()
                .push(idx);
        }
    }

    for part in &recipe.parts {
        if part.weld_to.is_some() {
            continue;
        }
        budget.check_cancelled()?;
        let pid = next_pid_u16;
        next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
            RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
        })?;
        part_id_lookup.insert(part.id.clone(), pid);

        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut extra_imported_parts: Vec<PartMeta> = Vec::new();
        let mut active_crystal_frame: Option<CrystalFrame> = None;
        let mut part_local_xform: Option<(DVec3, DQuat)> = None;

        let (mut part_atoms, mut material_summary, is_cnt, skip_default_passivation) = match &part
            .geometry
        {
            RecipeGeometry::Crystal {
                motif,
                align_miller_to_z,
                rotation_deg,
                translation,
                lattice_offset,
                volume,
                prune_stubs_min_bonds,
            } => {
                let (core_motif, mat_label) = build_motif(motif, &params)?;
                let mut miller_rot = DQuat::IDENTITY;
                if let Some([h, k, l]) = *align_miller_to_z
                    && let Some((normal, _)) = core_motif
                        .cell
                        .miller_plane_normal_and_d_spacing(MillerPlane { h, k, l })
                {
                    miller_rot = DQuat::from_rotation_arc(normal, DVec3::Z);
                }
                let part_rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let part_trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                let lat_off = match lattice_offset {
                    Some(lo) => eval_vec3(lo, &params)?,
                    None => DVec3::ZERO,
                };
                let rot = part_rot * miller_rot;
                let frame = CrystalFrame {
                    motif: core_motif,
                    transform: RigidTransform {
                        translation: part_trans + lat_off,
                        rotation: rot,
                    },
                };
                let raw_vol = build_volume(volume, &params, Some(&frame))?;
                // Preserve backward compatibility with legacy GUI recipes that duplicate the exact
                // part transform onto an outer `RecipeVolume::Transform`; otherwise apply
                // `translation` / `rotation_deg` uniformly to the clipping volume and local
                // chemistry/freeze regions — matching `kind = "cnt"` and `kind = "import"`.
                let volume_already_has_matching_xform = matches!(
                    volume.as_ref(),
                    RecipeVolume::Transform {
                        translation: vt,
                        rotation_deg: vr,
                        ..
                    } if vt == translation && vr == rotation_deg
                );
                let has_part_xform = part_trans != DVec3::ZERO || part_rot != DQuat::IDENTITY;
                let vol_expr = if has_part_xform && !volume_already_has_matching_xform {
                    part_local_xform = Some((part_trans, part_rot));
                    VolumeExpr::Transform {
                        inner: Box::new(raw_vol),
                        translation: part_trans,
                        rotation: part_rot,
                    }
                } else {
                    raw_vol
                };
                active_crystal_frame = Some(frame.clone());
                let mut atoms =
                    materialize_crystal(&frame, &vol_expr, pid, asm.next_stable_id, &budget)?;
                asm.next_stable_id = asm
                    .next_stable_id
                    .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                let min_bonds = prune_stubs_min_bonds.unwrap_or(2);
                if min_bonds > 0 {
                    prune_undercoordinated_stubs(&mut atoms, pid, min_bonds);
                }
                infer_part_bonds(&mut atoms, pid);
                (atoms, mat_label, false, false)
            }
            RecipeGeometry::Cnt {
                n,
                m,
                around_radius,
                target_clearance,
                bond_length,
                length,
                element,
                translation,
                rotation_deg,
            } => {
                let bond_a = match bond_length {
                    Some(bl) => bl.eval(&params)?,
                    None => 1.42,
                };
                if !(0.8..=3.0).contains(&bond_a) {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': CNT bond_length {bond_a} Å is outside [0.8, 3.0] Å.",
                        part.id
                    )));
                }
                let (n_u32, m_u32) = if let Some(outer_r_expr) = around_radius {
                    let outer_r = outer_r_expr.eval(&params)?;
                    let clear_a = match target_clearance {
                        Some(tc) => tc.eval(&params)?,
                        None => 3.4,
                    };
                    let target_r = (outer_r - clear_a).max(1.5);
                    // Armchair (n, n) radius R = 3 * bond_a * n / (2 * pi)
                    let est = (target_r * std::f64::consts::TAU / (3.0 * bond_a)).floor();
                    let best_n = est.clamp(3.0, 200.0) as u32;
                    (best_n, best_n)
                } else {
                    let nv = n
                        .as_ref()
                        .ok_or_else(|| {
                            RecipeError::Validation(format!(
                                "Part '{}': CNT requires either (n, m) or around_radius.",
                                part.id
                            ))
                        })?
                        .eval(&params)?
                        .round();
                    let mv = m
                        .as_ref()
                        .ok_or_else(|| {
                            RecipeError::Validation(format!(
                                "Part '{}': CNT requires either (n, m) or around_radius.",
                                part.id
                            ))
                        })?
                        .eval(&params)?
                        .round();
                    if nv < 2.0 || mv < 0.0 || nv > 200.0 || mv > 200.0 {
                        return Err(RecipeError::Validation(format!(
                            "Part '{}': invalid CNT chiral indices ({nv}, {mv}).",
                            part.id
                        )));
                    }
                    (nv as u32, mv as u32)
                };
                let len_a = length.eval(&params)?;
                if len_a <= 1.0 {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': CNT length must exceed 1.0 Å (got {len_a}).",
                        part.id
                    )));
                }
                let mut spec = CntSpec::carbon(n_u32, m_u32, len_a);
                spec.bond_length_angstrom = bond_a;
                if let Some(el) = *element {
                    spec.element = el;
                }
                let mut atoms = generate_cnt(&spec, pid, asm.next_stable_id, &budget)?;
                asm.next_stable_id = asm
                    .next_stable_id
                    .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));

                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                    for a in &mut atoms {
                        let p = rot * a.position() + trans;
                        a.pos = [p.x, p.y, p.z];
                    }
                }
                infer_part_bonds(&mut atoms, pid);
                (
                    atoms,
                    format!(
                        "Chiral ({n_u32},{m_u32}) {} nanotube",
                        spec.element.display_name()
                    ),
                    true,
                    false,
                )
            }
            RecipeGeometry::Import {
                path,
                inline_content,
                format,
                center_at_origin,
                split_parts,
                rotation_deg,
                translation,
            } => {
                let (text, filename_hint, display_source): (String, Option<String>, String) =
                    if let Some(embedded) = inline_content {
                        let fname = PathBuf::from(path)
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .or_else(|| (!path.is_empty()).then(|| path.clone()));
                        (embedded.clone(), fname, path.clone())
                    } else {
                        #[cfg(target_arch = "wasm32")]
                        {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': external path '{}' requires embedded inline_content in browser builds (import the structure file from the browser picker instead).",
                                part.id, path
                            )));
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let raw_path = PathBuf::from(path);
                            let resolved = if raw_path.is_absolute() {
                                raw_path
                            } else if let Some(ref base) = recipe.base_dir {
                                base.join(raw_path)
                            } else {
                                raw_path
                            };
                            let loaded = std::fs::read_to_string(&resolved).map_err(|e| {
                                RecipeError::Validation(format!(
                                    "Part '{}': could not read import file '{}': {e}",
                                    part.id,
                                    resolved.display()
                                ))
                            })?;
                            let fname = resolved
                                .file_name()
                                .map(|f| f.to_string_lossy().to_string());
                            let disp = resolved.display().to_string();
                            (loaded, fname, disp)
                        }
                    };
                let format_override = match format.as_deref() {
                    None => None,
                    Some(s) => match StructureFormat::from_hint(s) {
                        Some(f) => Some(f),
                        None => {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': unknown import format '{s}' (expected xyz, pdb, mmp, lammps, cif, gro, sdf, or mol2).",
                                part.id
                            )));
                        }
                    },
                };
                let opts = ImportOptions {
                    format: format_override,
                    split_disconnected_parts: *split_parts,
                    center_at_origin: *center_at_origin,
                    ..ImportOptions::default()
                };
                let (imported, summary) =
                    import_structure_str(&part.name, filename_hint.as_deref(), &text, &opts)
                        .map_err(|e| {
                            RecipeError::Validation(format!(
                                "Part '{}': failed to import '{}': {e}",
                                part.id, display_source
                            ))
                        })?;
                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                let mut atoms = imported.atoms;
                if *split_parts && imported.parts.len() > 1 {
                    let mut remap: HashMap<u16, u16> = HashMap::new();
                    for (k, imp_part) in imported.parts.iter().enumerate() {
                        let assigned = if k == 0 {
                            pid
                        } else {
                            let np = next_pid_u16;
                            next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
                                RecipeError::Validation(
                                    "Recipe exceeded maximum 65,535 parts.".to_string(),
                                )
                            })?;
                            extra_imported_parts.push(PartMeta {
                                id: np,
                                name: format!("{} · {}", part.name, imp_part.name),
                                material_summary: imp_part.material_summary.clone(),
                                visible: part.visible,
                                frozen: part.frozen,
                            });
                            np
                        };
                        remap.insert(imp_part.id, assigned);
                    }
                    for a in &mut atoms {
                        a.part_id = remap.get(&a.part_id).copied().unwrap_or(pid);
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            let p = rot * a.position() + trans;
                            a.pos = [p.x, p.y, p.z];
                        }
                    }
                } else {
                    for a in &mut atoms {
                        a.part_id = pid;
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            let p = rot * a.position() + trans;
                            a.pos = [p.x, p.y, p.z];
                        }
                    }
                }
                (
                    atoms,
                    format!("Imported {}", summary.format.display_name()),
                    false,
                    part.passivation.is_none(),
                )
            }
            RecipeGeometry::SpokedRingGear {
                tooth_count,
                face_width,
                bore_radius,
                collar_outer_radius,
                hoop_inner_radius,
                hoop_outer_radius,
                tip_radius,
                tooth_half_width,
                spoke_half_width,
                relax_steps,
                rotation_deg,
                translation,
            } => {
                let z = tooth_count.eval(&params)?.round().clamp(4.0, 16.0) as u32;
                let fw = face_width.eval(&params)?;
                let br = bore_radius.eval(&params)?;
                let co = collar_outer_radius.eval(&params)?;
                let hi = hoop_inner_radius.eval(&params)?;
                let ho = hoop_outer_radius.eval(&params)?;
                let tr = tip_radius.eval(&params)?;
                let thw = match tooth_half_width {
                    Some(e) => e.eval(&params)?,
                    None => 2.00,
                };
                let shw = match spoke_half_width {
                    Some(e) => e.eval(&params)?,
                    None => 1.65,
                };
                let pass =
                    part.passivation
                        .as_ref()
                        .map_or(Passivant::Hydrogen, |p| match p.default {
                            RecipePassivantKind::Hydrogen => Passivant::Hydrogen,
                            RecipePassivantKind::Fluorine => Passivant::Fluorine,
                            RecipePassivantKind::Chlorine => Passivant::Chlorine,
                            RecipePassivantKind::Bare => Passivant::BareActiveSite,
                        });
                let spec = SpokedRingGearSpec {
                    tooth_count: z,
                    face_width_a: fw,
                    bore_radius_a: br,
                    collar_outer_radius_a: co,
                    hoop_inner_radius_a: hi,
                    hoop_outer_radius_a: ho,
                    tip_radius_a: tr,
                    tooth_half_width_a: thw,
                    spoke_half_width_a: shw,
                    passivant: pass,
                    relax_steps: relax_steps.unwrap_or(300),
                };
                let (mut atoms, st) =
                    build_spoked_ring_gear_local(spec, pid, &mut asm.next_stable_id, &budget)?;
                combined_stats.passivants_added += st.passivants_added;
                combined_stats.concave_bridges_inserted += st.concave_bridges_inserted;
                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                    part_local_xform = Some((trans, rot));
                    for a in &mut atoms {
                        let p = rot * a.position() + trans;
                        a.pos = [p.x, p.y, p.z];
                    }
                }
                (
                    atoms,
                    format!("C{z} spoked cubic diamond ({})", pass.display_name()),
                    false,
                    true, // Already symmetrically passivated & FIRE-relaxed.
                )
            }
            RecipeGeometry::PresetPart {
                preset,
                part_index,
                preset_params,
                preset_options,
                rotation_deg,
                translation,
            } => {
                let kind = PresetKind::from_cli_slug(preset).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Part '{}': unknown built-in preset '{}'.",
                        part.id, preset
                    ))
                })?;
                let mut eval_scalars: BTreeMap<String, f64> = BTreeMap::new();
                for (k, expr) in preset_params {
                    eval_scalars.insert(k.clone(), expr.eval(&params)?);
                }
                let cache_key = (
                    kind,
                    eval_scalars
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_bits()))
                        .collect::<Vec<_>>(),
                    preset_options
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<Vec<_>>(),
                );
                if !preset_cache.contains_key(&cache_key) {
                    let resolved_params =
                        resolve_preset_params(kind, &eval_scalars, preset_options);
                    let built = build_preset(&resolved_params, &budget)?;
                    preset_cache.insert(cache_key.clone(), built);
                }
                let built = preset_cache.get(&cache_key).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Part '{}': failed to cache preset '{}'.",
                        part.id, preset
                    ))
                })?;
                let Some(src_part) = built.assembly.parts.get(*part_index) else {
                    return Err(RecipeError::Validation(format!(
                        "Part '{}': preset '{}' has only {} parts (requested part_index {}).",
                        part.id,
                        preset,
                        built.assembly.parts.len(),
                        part_index
                    )));
                };
                let src_pid = src_part.id;
                let mut old_to_new: Vec<Option<u32>> = vec![None; built.assembly.atoms.len()];
                let mut atoms: Vec<Atom> = Vec::new();
                for (old_idx, a) in built.assembly.atoms.iter().enumerate() {
                    if a.part_id == src_pid {
                        let new_idx = u32::try_from(atoms.len()).map_err(|_| {
                            RecipeError::Validation(
                                "Part exceeded maximum addressable atom index.".to_string(),
                            )
                        })?;
                        old_to_new[old_idx] = Some(new_idx);
                        atoms.push(a.clone());
                    }
                }
                let rot = match rotation_deg {
                    Some(r_expr) => {
                        let r_deg = eval_vec3(r_expr, &params)?;
                        DQuat::from_euler(
                            EulerRot::XYZ,
                            r_deg.x.to_radians(),
                            r_deg.y.to_radians(),
                            r_deg.z.to_radians(),
                        )
                    }
                    None => DQuat::IDENTITY,
                };
                let trans = match translation {
                    Some(t) => eval_vec3(t, &params)?,
                    None => DVec3::ZERO,
                };
                if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                    part_local_xform = Some((trans, rot));
                }
                for a in &mut atoms {
                    a.part_id = pid;
                    a.stable_id = asm.next_stable_id;
                    asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                    if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                        let p = rot * a.position() + trans;
                        a.pos = [p.x, p.y, p.z];
                    }
                    let remapped: Vec<InlineBond> = a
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
                    a.bonds.clear();
                    for b in remapped {
                        a.bonds.push(b);
                    }
                }
                (
                    atoms,
                    src_part.material_summary.clone(),
                    false,
                    part.passivation.is_none(),
                )
            }
        };

        // Covalently graft any child parts declaring `weld_to = "<part.id>"` into this part
        // before chemistry/passivation so cross-interface C-C bonds form with zero air gap.
        if let Some(child_indices) = welded_children.get(part.id.as_str()) {
            for &cidx in child_indices {
                let child = &recipe.parts[cidx];
                part_id_lookup.insert(child.id.clone(), pid);
                let (child_atoms, child_summary) = match &child.geometry {
                    RecipeGeometry::Cnt {
                        n,
                        m,
                        around_radius,
                        target_clearance,
                        bond_length,
                        length,
                        element,
                        translation,
                        rotation_deg,
                    } => {
                        let bond_a = match bond_length {
                            Some(bl) => bl.eval(&params)?,
                            None => 1.42,
                        };
                        if !(0.8..=3.0).contains(&bond_a) {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': CNT bond_length {bond_a} Å is outside [0.8, 3.0] Å.",
                                child.id
                            )));
                        }
                        let (n_u32, m_u32) = if let Some(outer_r_expr) = around_radius {
                            let outer_r = outer_r_expr.eval(&params)?;
                            let clear_a = match target_clearance {
                                Some(tc) => tc.eval(&params)?,
                                None => 3.4,
                            };
                            let target_r = (outer_r - clear_a).max(1.5);
                            let est = (target_r * std::f64::consts::TAU / (3.0 * bond_a)).floor();
                            let best_n = est.clamp(3.0, 200.0) as u32;
                            (best_n, best_n)
                        } else {
                            let nv = n
                                .as_ref()
                                .ok_or_else(|| {
                                    RecipeError::Validation(format!(
                                        "Part '{}': CNT requires either (n, m) or around_radius.",
                                        child.id
                                    ))
                                })?
                                .eval(&params)?
                                .round();
                            let mv = m
                                .as_ref()
                                .ok_or_else(|| {
                                    RecipeError::Validation(format!(
                                        "Part '{}': CNT requires either (n, m) or around_radius.",
                                        child.id
                                    ))
                                })?
                                .eval(&params)?
                                .round();
                            if nv < 2.0 || mv < 0.0 || nv > 200.0 || mv > 200.0 {
                                return Err(RecipeError::Validation(format!(
                                    "Part '{}': invalid CNT chiral indices ({nv}, {mv}).",
                                    child.id
                                )));
                            }
                            (nv as u32, mv as u32)
                        };
                        let len_a = length.eval(&params)?;
                        if len_a <= 1.0 {
                            return Err(RecipeError::Validation(format!(
                                "Part '{}': CNT length must exceed 1.0 Å (got {len_a}).",
                                child.id
                            )));
                        }
                        let mut spec = CntSpec::carbon(n_u32, m_u32, len_a);
                        spec.bond_length_angstrom = bond_a;
                        if let Some(el) = *element {
                            spec.element = el;
                        }
                        let mut atoms = generate_cnt(&spec, pid, asm.next_stable_id, &budget)?;
                        asm.next_stable_id = asm
                            .next_stable_id
                            .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                        let rot = match rotation_deg {
                            Some(r_expr) => {
                                let r_deg = eval_vec3(r_expr, &params)?;
                                DQuat::from_euler(
                                    EulerRot::XYZ,
                                    r_deg.x.to_radians(),
                                    r_deg.y.to_radians(),
                                    r_deg.z.to_radians(),
                                )
                            }
                            None => DQuat::IDENTITY,
                        };
                        let trans = match translation {
                            Some(t) => eval_vec3(t, &params)?,
                            None => DVec3::ZERO,
                        };
                        if rot != DQuat::IDENTITY || trans != DVec3::ZERO {
                            for a in &mut atoms {
                                let p = rot * a.position() + trans;
                                a.pos = [p.x, p.y, p.z];
                            }
                        }
                        (atoms, format!("({n_u32},{m_u32}) CNT"))
                    }
                    RecipeGeometry::Crystal {
                        motif,
                        align_miller_to_z,
                        rotation_deg,
                        translation,
                        lattice_offset,
                        volume,
                        prune_stubs_min_bonds,
                    } => {
                        let (core_motif, mat_label) = build_motif(motif, &params)?;
                        let mut miller_rot = DQuat::IDENTITY;
                        if let Some([h, k, l]) = *align_miller_to_z
                            && let Some((normal, _)) = core_motif
                                .cell
                                .miller_plane_normal_and_d_spacing(MillerPlane { h, k, l })
                        {
                            miller_rot = DQuat::from_rotation_arc(normal, DVec3::Z);
                        }
                        let part_rot = match rotation_deg {
                            Some(r_expr) => {
                                let r_deg = eval_vec3(r_expr, &params)?;
                                DQuat::from_euler(
                                    EulerRot::XYZ,
                                    r_deg.x.to_radians(),
                                    r_deg.y.to_radians(),
                                    r_deg.z.to_radians(),
                                )
                            }
                            None => DQuat::IDENTITY,
                        };
                        let part_trans = match translation {
                            Some(t) => eval_vec3(t, &params)?,
                            None => DVec3::ZERO,
                        };
                        let lat_off = match lattice_offset {
                            Some(lo) => eval_vec3(lo, &params)?,
                            None => DVec3::ZERO,
                        };
                        let rot = part_rot * miller_rot;
                        let frame = CrystalFrame {
                            motif: core_motif,
                            transform: RigidTransform {
                                translation: part_trans + lat_off,
                                rotation: rot,
                            },
                        };
                        let raw_vol = build_volume(volume, &params, Some(&frame))?;
                        let has_xform = part_trans != DVec3::ZERO || part_rot != DQuat::IDENTITY;
                        let vol_expr = if has_xform {
                            VolumeExpr::Transform {
                                inner: Box::new(raw_vol),
                                translation: part_trans,
                                rotation: part_rot,
                            }
                        } else {
                            raw_vol
                        };
                        let mut atoms = materialize_crystal(
                            &frame,
                            &vol_expr,
                            pid,
                            asm.next_stable_id,
                            &budget,
                        )?;
                        asm.next_stable_id = asm
                            .next_stable_id
                            .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
                        let min_bonds = prune_stubs_min_bonds.unwrap_or(2);
                        if min_bonds > 0 {
                            prune_undercoordinated_stubs(&mut atoms, pid, min_bonds);
                        }
                        (atoms, mat_label)
                    }
                    RecipeGeometry::Import { .. }
                    | RecipeGeometry::SpokedRingGear { .. }
                    | RecipeGeometry::PresetPart { .. } => {
                        return Err(RecipeError::Validation(format!(
                            "Part '{}': weld_to currently supports 'cnt' and 'crystal' parts.",
                            child.id
                        )));
                    }
                };
                weld_atoms_covalently(&mut part_atoms, child_atoms, pid);
                material_summary = format!("{material_summary} + {child_summary}");
            }
        }

        let wrap_local_vol = |vol: VolumeExpr| -> VolumeExpr {
            if let Some((t, r)) = part_local_xform {
                VolumeExpr::Transform {
                    inner: Box::new(vol),
                    translation: t,
                    rotation: r,
                }
            } else {
                vol
            }
        };

        // Apply substitutional heteroatomic chemistry before passivation so valence adjusts cleanly.
        for sub in &part.substitutions {
            let vol = wrap_local_vol(build_volume(
                &sub.volume,
                &params,
                active_crystal_frame.as_ref(),
            )?);
            for atom in &mut part_atoms {
                if !vol.contains(atom.position()) {
                    continue;
                }
                if let Some(req_from) = sub.from
                    && atom.element != req_from
                {
                    continue;
                }
                if let Some(req_b) = sub.only_bond_count
                    && atom.bond_count() != req_b
                {
                    continue;
                }
                atom.element = sub.to;
            }
        }

        // Apply active-site radical regions prior to passivation so those sites stay bare.
        for active_vol_spec in &part.active_site_regions {
            let vol = wrap_local_vol(build_volume(
                active_vol_spec,
                &params,
                active_crystal_frame.as_ref(),
            )?);
            for atom in &mut part_atoms {
                if vol.contains(atom.position()) && atom.bond_count() < atom.target_valence() {
                    atom.flags = atom.flags.with(AtomFlags::ACTIVE_SITE);
                }
            }
        }

        // Apply unconditional freeze regions (or whole-part `frozen = true` without `freeze_elements`)
        // before passivation so legacy behavior and passivant propagation stay bit-for-bit identical.
        if !part.freeze_regions.is_empty() {
            for f_spec in &part.freeze_regions {
                if !f_spec.elements.is_empty() {
                    continue;
                }
                let vol = wrap_local_vol(build_volume(
                    &f_spec.volume,
                    &params,
                    active_crystal_frame.as_ref(),
                )?);
                for atom in &mut part_atoms {
                    if vol.contains(atom.position()) {
                        atom.flags = atom.flags.with(AtomFlags::FROZEN);
                    }
                }
            }
        } else if part.frozen && part.freeze_elements.is_empty() {
            for atom in &mut part_atoms {
                atom.flags = atom.flags.with(AtomFlags::FROZEN);
            }
        }

        // Passivate surface dangling bonds according to recipe options (skipped by default for imported files).
        let pass_opts = build_passivation_options(
            part.passivation.as_ref(),
            is_cnt,
            &params,
            active_crystal_frame.as_ref(),
            part_local_xform,
        )?;
        if !skip_default_passivation {
            let st = passivate_part(
                &mut part_atoms,
                pid,
                &pass_opts,
                &mut asm.next_stable_id,
                &budget,
            )?;
            combined_stats.dimers_formed += st.dimers_formed;
            combined_stats.concave_clashes_detected += st.concave_clashes_detected;
            combined_stats.concave_bridges_inserted += st.concave_bridges_inserted;
            combined_stats.passivants_added += st.passivants_added;
        }

        // Equilibrium-relax covalent weld junctions (`weld_to`) with FIRE so cross-interface
        // C(sp²)-C(sp³) bonds settle cleanly without unrelaxed bond-length/angle strain.
        if welded_children.contains_key(part.id.as_str()) && !part_atoms.is_empty() {
            let mut tmp_asm = Assembly::new("Welded Part Relax");
            tmp_asm.atoms = part_atoms;
            for a in &mut tmp_asm.atoms {
                a.flags = a.flags.without(AtomFlags::FROZEN);
            }
            tmp_asm.parts.push(PartMeta {
                id: pid,
                name: part.name.clone(),
                material_summary: material_summary.clone(),
                visible: true,
                frozen: false,
            });
            let topo = eutactic_phys::ForceFieldTopology::from_assembly(&tmp_asm, &[]);
            let init_pos: Vec<DVec3> = tmp_asm.atoms.iter().map(Atom::position).collect();
            let relaxed = eutactic_phys::relax_fire_cpu(
                &topo,
                &init_pos,
                &eutactic_phys::FireConfig {
                    max_steps: 80,
                    force_tol_ev_a: 0.08,
                    ..eutactic_phys::FireConfig::default()
                },
            );
            for (a, p) in tmp_asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
                a.pos = p.to_array();
                if part.frozen && part.freeze_regions.is_empty() && part.freeze_elements.is_empty()
                {
                    a.flags = a.flags.with(AtomFlags::FROZEN);
                }
            }
            part_atoms = tmp_asm.atoms;
        }

        // Propagate FROZEN flag to passivants bonded exclusively to unconditionally frozen hosts.
        let mut frozen_flags = vec![false; part_atoms.len()];
        for (i, a) in part_atoms.iter().enumerate() {
            frozen_flags[i] = a.flags.contains(AtomFlags::FROZEN);
        }
        for a in &mut part_atoms {
            if a.flags.contains(AtomFlags::PASSIVANT)
                && !a.bonds.is_empty()
                && a.bonds
                    .iter()
                    .all(|b| frozen_flags.get(b.target()).copied().unwrap_or(false))
            {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }

        // Apply element-selective freeze rules AFTER passivant propagation so e.g.
        // `freeze_elements = ["C"]` or `[[parts.freeze_regions]] elements = ["C"]` locks only the
        // listed elements while leaving unmentioned surface passivants thermally mobile in MD.
        if !part.freeze_regions.is_empty() {
            for f_spec in &part.freeze_regions {
                if f_spec.elements.is_empty() {
                    continue;
                }
                let vol = wrap_local_vol(build_volume(
                    &f_spec.volume,
                    &params,
                    active_crystal_frame.as_ref(),
                )?);
                for atom in &mut part_atoms {
                    if vol.contains(atom.position()) && f_spec.elements.contains(&atom.element) {
                        atom.flags = atom.flags.with(AtomFlags::FROZEN);
                    }
                }
            }
        } else if part.frozen && !part.freeze_elements.is_empty() {
            for atom in &mut part_atoms {
                if part.freeze_elements.contains(&atom.element) {
                    atom.flags = atom.flags.with(AtomFlags::FROZEN);
                }
            }
        }

        let summary_str = if skip_default_passivation {
            material_summary
        } else {
            format!(
                "{material_summary} ({})",
                pass_opts.default_passivant.display_name()
            )
        };

        // Optional polar or linear pattern repetition (`repeat`).
        if let Some(ref rep) = part.repeat {
            let (transforms, separate_parts) = eval_repeat_transforms(rep, &params)?;
            let template_atoms = part_atoms;
            for (copy_idx, tf) in transforms.into_iter().enumerate() {
                let copy_pid = if copy_idx == 0 || !separate_parts {
                    pid
                } else {
                    let np = next_pid_u16;
                    next_pid_u16 = next_pid_u16.checked_add(1).ok_or_else(|| {
                        RecipeError::Validation("Recipe exceeded maximum 65,535 parts.".to_string())
                    })?;
                    part_id_lookup.insert(format!("{}_{}", part.id, copy_idx + 1), np);
                    asm.parts.push(PartMeta {
                        id: np,
                        name: format!("{} #{}", part.name, copy_idx + 1),
                        material_summary: summary_str.clone(),
                        visible: part.visible,
                        frozen: part.frozen,
                    });
                    np
                };
                if copy_idx == 0 {
                    asm.parts.push(PartMeta {
                        id: pid,
                        name: if separate_parts {
                            format!("{} #1", part.name)
                        } else {
                            part.name.clone()
                        },
                        material_summary: summary_str.clone(),
                        visible: part.visible,
                        frozen: part.frozen,
                    });
                }
                let mut cloned = template_atoms.clone();
                for a in &mut cloned {
                    let p = tf.transform_point(a.position());
                    a.pos = [p.x, p.y, p.z];
                    a.part_id = copy_pid;
                    if copy_idx > 0 {
                        a.stable_id = asm.next_stable_id;
                        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
                    }
                }
                budget.check_count(asm.atoms.len() + cloned.len())?;
                append_atoms_with_offset(&mut asm.atoms, cloned);
            }
        } else {
            budget.check_count(asm.atoms.len() + part_atoms.len())?;
            append_atoms_with_offset(&mut asm.atoms, part_atoms);
            asm.parts.push(PartMeta {
                id: pid,
                name: part.name.clone(),
                material_summary: summary_str,
                visible: part.visible,
                frozen: part.frozen,
            });
            asm.parts.extend(extra_imported_parts);
        }
    }

    // Build kinematic mates and resolve optional lockstep mate couplings (`coupled_to`, `ratio`).
    let mut mate_slug_to_idx: HashMap<String, usize> = HashMap::new();
    let mut pending_couplings: Vec<(usize, String, f64)> = Vec::new();
    for (mate_idx, mate_spec) in recipe.mates.iter().enumerate() {
        let (mate, slug_opt, coupled_opt, ratio_expr) = match mate_spec {
            RecipeMate::Fixed { id, name, part } => (
                KinematicMate::Fixed {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                },
                id.as_ref(),
                None,
                None,
            ),
            RecipeMate::Revolute {
                id,
                name,
                part,
                axis_origin,
                axis_dir,
                angle_deg,
                min_deg,
                max_deg,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Revolute {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_origin: eval_vec3(axis_origin, &params)?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    angle_deg: match angle_deg {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_deg: min_deg.eval(&params)?,
                    max_deg: max_deg.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
            RecipeMate::Prismatic {
                id,
                name,
                part,
                axis_dir,
                offset_angstrom,
                min_angstrom,
                max_angstrom,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Prismatic {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    offset_angstrom: match offset_angstrom {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_angstrom: min_angstrom.eval(&params)?,
                    max_angstrom: max_angstrom.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
            RecipeMate::Helical {
                id,
                name,
                part,
                axis_origin,
                axis_dir,
                pitch_angstrom,
                turns,
                min_turns,
                max_turns,
                coupled_to,
                ratio,
            } => (
                KinematicMate::Helical {
                    name: name.clone(),
                    part_id: *part_id_lookup.get(part).ok_or_else(|| {
                        RecipeError::Validation(format!("Unknown mate part '{part}'."))
                    })?,
                    axis_origin: eval_vec3(axis_origin, &params)?,
                    axis_dir: eval_vec3(axis_dir, &params)?.normalize_or(DVec3::Z),
                    pitch_angstrom: pitch_angstrom.eval(&params)?,
                    turns: match turns {
                        Some(e) => e.eval(&params)?,
                        None => 0.0,
                    },
                    min_turns: min_turns.eval(&params)?,
                    max_turns: max_turns.eval(&params)?,
                },
                id.as_ref(),
                coupled_to.as_ref(),
                ratio.as_ref(),
            ),
        };
        mate_slug_to_idx.insert(mate.name().to_string(), mate_idx);
        if let Some(slug) = slug_opt {
            mate_slug_to_idx.insert(slug.clone(), mate_idx);
        }
        if let Some(driver_ref) = coupled_opt {
            let ratio_val = match ratio_expr {
                Some(r) => r.eval(&params)?,
                None => 1.0,
            };
            pending_couplings.push((mate_idx, driver_ref.clone(), ratio_val));
        }
        asm.mates.push(mate);
    }
    for (follower_idx, driver_ref, ratio) in pending_couplings {
        let Some(&driver_idx) = mate_slug_to_idx.get(&driver_ref) else {
            return Err(RecipeError::Validation(format!(
                "Mate coupling references unknown driver mate '{driver_ref}'."
            )));
        };
        if driver_idx == follower_idx {
            return Err(RecipeError::Validation(format!(
                "Mate '{driver_ref}' cannot couple to itself."
            )));
        }
        asm.mate_couplings.push(MateCoupling {
            driver_mate_idx: driver_idx,
            follower_mate_idx: follower_idx,
            ratio,
        });
    }

    let drc = if asm.atoms.len() <= 200_000 {
        run_drc(&asm, &DrcConfig::default())
    } else {
        eutactic_core::DrcReport {
            findings: Vec::new(),
            error_count: 0,
            warning_count: 0,
            advisory_count: 0,
            min_inter_part_clearance_angstrom: None,
            per_atom_clearance_angstrom: vec![f32::INFINITY; asm.atoms.len()],
        }
    };

    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: combined_stats,
    })
}

fn build_motif(
    spec: &RecipeMotif,
    params: &BTreeMap<String, f64>,
) -> Result<(Motif, String), RecipeError> {
    match spec {
        RecipeMotif::CubicDiamond { a } => {
            let lat = match a {
                Some(e) => e.eval(params)?,
                None => 3.567,
            };
            Ok((Motif::cubic_diamond(lat), "Cubic diamond".to_string()))
        }
        RecipeMotif::Silicon { a } => {
            let mut m = Motif::silicon();
            if let Some(e) = a {
                m.cell = UnitCell::cubic(e.eval(params)?);
            }
            Ok((m, "Diamond-cubic silicon".to_string()))
        }
        RecipeMotif::Sic3c { a } => {
            let mut m = Motif::sic_3c();
            if let Some(e) = a {
                m.cell = UnitCell::cubic(e.eval(params)?);
            }
            Ok((m, "3C silicon carbide".to_string()))
        }
        RecipeMotif::Lonsdaleite => Ok((Motif::lonsdaleite(), "Lonsdaleite".to_string())),
        RecipeMotif::Germanium { a } => {
            let mut m = Motif::germanium();
            if let Some(e) = a {
                m.cell = UnitCell::cubic(e.eval(params)?);
            }
            Ok((m, "Cubic germanium".to_string()))
        }
        RecipeMotif::HexagonalBn => Ok((
            Motif::hexagonal_bn(),
            "Hexagonal boron nitride (h-BN)".to_string(),
        )),
        RecipeMotif::Graphite => Ok((Motif::graphite(), "Graphite (sp2 carbon)".to_string())),
        RecipeMotif::Sic2h => Ok((
            Motif::sic_2h(),
            "Wurtzite silicon carbide (2H-SiC)".to_string(),
        )),
        RecipeMotif::AlphaQuartz => Ok((Motif::alpha_quartz(), "Alpha-quartz (SiO2)".to_string())),
        RecipeMotif::BlackPhosphorus => Ok((
            Motif::black_phosphorus(),
            "Black phosphorus (orthorhombic)".to_string(),
        )),
        RecipeMotif::Cif { path, name } => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let text = std::fs::read_to_string(path).map_err(|e| {
                    RecipeError::Validation(format!("Failed to read CIF motif '{path}': {e}"))
                })?;
                let fallback = std::path::Path::new(path)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "CIF Crystal".to_string());
                let title = name.as_deref().unwrap_or(&fallback);
                let info = eutactic_core::import_cif_motif(title, &text)
                    .map_err(|e| RecipeError::Validation(e.to_string()))?;
                let lbl = info.motif.name.clone();
                Ok((info.motif, lbl))
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = (path, name);
                Err(RecipeError::Validation(
                    "File-path CIF motifs are desktop-only; embed them as kind = \"custom\" for browser WebGPU."
                        .to_string(),
                ))
            }
        }
        RecipeMotif::Custom {
            name,
            abc,
            angles_deg,
            sites,
        } => {
            let lens = eval_vec3(abc, params)?;
            let ang = match angles_deg {
                Some(a) => eval_vec3(a, params)?,
                None => DVec3::splat(90.0),
            };
            if sites.is_empty() {
                return Err(RecipeError::Validation(format!(
                    "Custom motif '{name}' must contain at least one site."
                )));
            }
            let mut out_sites = Vec::with_capacity(sites.len());
            for s in sites {
                out_sites.push(MotifSite {
                    element: s.element,
                    frac: eval_vec3(&s.frac, params)?,
                    hybridization: s.hybridization.unwrap_or(Hybridization::Sp3),
                });
            }
            let motif = Motif {
                name: name.clone(),
                cell: UnitCell {
                    a: lens.x,
                    b: lens.y,
                    c: lens.z,
                    alpha_deg: ang.x,
                    beta_deg: ang.y,
                    gamma_deg: ang.z,
                },
                sites: out_sites,
            };
            motif.validate().map_err(RecipeError::Validation)?;
            Ok((motif, name.clone()))
        }
    }
}

fn eval_repeat_transforms(
    repeat: &RecipeRepeat,
    params: &BTreeMap<String, f64>,
) -> Result<(Vec<RigidTransform>, bool), RecipeError> {
    match repeat {
        RecipeRepeat::Polar {
            count,
            axis,
            center,
            step_deg,
            separate_parts,
        } => {
            let n = count.eval(params)?.round() as isize;
            if !(1..=256).contains(&n) {
                return Err(RecipeError::Validation(format!(
                    "Polar repeat count {n} must be in 1..=256."
                )));
            }
            let n_usize = n as usize;
            let axis_dir = eval_vec3(axis, params)?.normalize_or(DVec3::Z);
            let origin = match center {
                Some(c) => eval_vec3(c, params)?,
                None => DVec3::ZERO,
            };
            let deg_step = match step_deg {
                Some(s) => s.eval(params)?,
                None => 360.0 / (n_usize as f64),
            };
            let mut out = Vec::with_capacity(n_usize);
            for k in 0..n_usize {
                let ang = (deg_step * (k as f64)).to_radians();
                let rot = DQuat::from_axis_angle(axis_dir, ang);
                let translation = origin - rot * origin;
                out.push(RigidTransform {
                    translation,
                    rotation: rot,
                });
            }
            Ok((out, *separate_parts))
        }
        RecipeRepeat::Linear {
            count,
            step,
            separate_parts,
        } => {
            let n = count.eval(params)?.round() as isize;
            if !(1..=256).contains(&n) {
                return Err(RecipeError::Validation(format!(
                    "Linear repeat count {n} must be in 1..=256."
                )));
            }
            let n_usize = n as usize;
            let stride = eval_vec3(step, params)?;
            let mut out = Vec::with_capacity(n_usize);
            for k in 0..n_usize {
                out.push(RigidTransform {
                    translation: stride * (k as f64),
                    rotation: DQuat::IDENTITY,
                });
            }
            Ok((out, *separate_parts))
        }
    }
}

fn build_volume(
    spec: &RecipeVolume,
    params: &BTreeMap<String, f64>,
    crystal_frame: Option<&CrystalFrame>,
) -> Result<VolumeExpr, RecipeError> {
    match spec {
        RecipeVolume::Aabb { min, max } => Ok(VolumeExpr::aabb(
            eval_vec3(min, params)?,
            eval_vec3(max, params)?,
        )),
        RecipeVolume::Sphere { center, radius } => Ok(VolumeExpr::Sphere {
            center: eval_vec3(center, params)?,
            radius: radius.eval(params)?,
        }),
        RecipeVolume::Cylinder {
            center,
            axis,
            radius,
            half_length,
        } => Ok(VolumeExpr::cylinder(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::Tube {
            center,
            axis,
            inner_radius,
            outer_radius,
            half_length,
        } => Ok(VolumeExpr::tube(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            inner_radius.eval(params)?,
            outer_radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::Cone {
            center,
            axis,
            base_radius,
            top_radius,
            half_length,
        } => Ok(VolumeExpr::cone(
            eval_vec3(center, params)?,
            eval_vec3(axis, params)?,
            base_radius.eval(params)?,
            top_radius.eval(params)?,
            half_length.eval(params)?,
        )),
        RecipeVolume::HalfSpace { normal, offset } => Ok(VolumeExpr::half_space(
            eval_vec3(normal, params)?,
            offset.eval(params)?,
        )),
        RecipeVolume::MillerHalfSpace { miller, offset_d } => {
            let [h, k, l] = *miller;
            let d_off = offset_d.eval(params)?;
            let plane = MillerPlane { h, k, l };
            if let Some(frame) = crystal_frame {
                frame.miller_half_space(plane, d_off).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Degenerate Miller indices [{h}, {k}, {l}] in miller_half_space."
                    ))
                })
            } else {
                let fallback = CrystalFrame {
                    motif: Motif::cubic_diamond(3.567),
                    transform: RigidTransform::IDENTITY,
                };
                fallback.miller_half_space(plane, d_off).ok_or_else(|| {
                    RecipeError::Validation(format!(
                        "Degenerate Miller indices [{h}, {k}, {l}] in miller_half_space."
                    ))
                })
            }
        }
        RecipeVolume::Union { items } => {
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'union' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.union(build_volume(item, params, crystal_frame)?);
            }
            Ok(acc)
        }
        RecipeVolume::SmoothUnion { k, items } => {
            let k_val = k.eval(params)?.max(0.0);
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'smooth_union' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.smooth_union(build_volume(item, params, crystal_frame)?, k_val);
            }
            Ok(acc)
        }
        RecipeVolume::Intersect { items } => {
            let mut iter = items.iter();
            let Some(first) = iter.next() else {
                return Err(RecipeError::Validation(
                    "Volume 'intersect' requires at least one item.".to_string(),
                ));
            };
            let mut acc = build_volume(first, params, crystal_frame)?;
            for item in iter {
                acc = acc.intersect(build_volume(item, params, crystal_frame)?);
            }
            Ok(acc)
        }
        RecipeVolume::Subtract { base, cut } => Ok(build_volume(base, params, crystal_frame)?
            .difference(build_volume(cut, params, crystal_frame)?)),
        RecipeVolume::Transform {
            inner,
            translation,
            rotation_deg,
        } => {
            let trans = match translation {
                Some(t) => eval_vec3(t, params)?,
                None => DVec3::ZERO,
            };
            let rot = match rotation_deg {
                Some(r) => {
                    let deg = eval_vec3(r, params)?;
                    DQuat::from_euler(
                        EulerRot::XYZ,
                        deg.x.to_radians(),
                        deg.y.to_radians(),
                        deg.z.to_radians(),
                    )
                }
                None => DQuat::IDENTITY,
            };
            Ok(VolumeExpr::Transform {
                inner: Box::new(build_volume(inner, params, crystal_frame)?),
                translation: trans,
                rotation: rot,
            })
        }
    }
}

fn build_passivation_options(
    spec: Option<&RecipePassivation>,
    is_cnt: bool,
    params: &BTreeMap<String, f64>,
    crystal_frame: Option<&CrystalFrame>,
    part_local_xform: Option<(DVec3, DQuat)>,
) -> Result<PassivationOptions, RecipeError> {
    let default_concave = if is_cnt {
        ConcavePolicy::FlagOnly
    } else {
        ConcavePolicy::FillWith(Element::C)
    };
    let Some(s) = spec else {
        return Ok(PassivationOptions {
            concave_policy: default_concave,
            ..PassivationOptions::default()
        });
    };

    let mut regions = Vec::with_capacity(s.regions.len());
    for r in &s.regions {
        let base_vol = build_volume(&r.volume, params, crystal_frame)?;
        let vol = if let Some((t, rot)) = part_local_xform {
            VolumeExpr::Transform {
                inner: Box::new(base_vol),
                translation: t,
                rotation: rot,
            }
        } else {
            base_vol
        };
        regions.push(PassivationRegion {
            region: Some(vol),
            passivant: r.passivant.into(),
        });
    }
    let dimer_axis = match &s.dimer_axis {
        Some(v) => eval_vec3(v, params)?.normalize_or(DVec3::new(1.0, 1.0, 0.0).normalize()),
        None => DVec3::new(1.0, 1.0, 0.0).normalize(),
    };
    Ok(PassivationOptions {
        reconstruct_100_dimers: s.reconstruct_100_dimers,
        dimer_axis,
        concave_policy: s.concave_policy.map_or(default_concave, Into::into),
        regions,
        default_passivant: s.default.into(),
    })
}

fn append_atoms_with_offset(dest: &mut Vec<Atom>, mut src: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut src {
        let remapped: Vec<InlineBond> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }
    dest.extend(src);
}

fn parse_passivant_option(val: &str) -> Option<Passivant> {
    match val.trim().to_ascii_lowercase().as_str() {
        "hydrogen" | "h" => Some(Passivant::Hydrogen),
        "fluorine" | "f" => Some(Passivant::Fluorine),
        "chlorine" | "cl" => Some(Passivant::Chlorine),
        "bare" | "none" | "active_site" => Some(Passivant::BareActiveSite),
        _ => None,
    }
}

fn parse_bool_option(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

fn resolve_preset_params(
    kind: PresetKind,
    scalars: &BTreeMap<String, f64>,
    options: &BTreeMap<String, String>,
) -> PresetParams {
    let mut params = PresetParams::default_for(kind);
    let pass_opt = options
        .get("passivant")
        .and_then(|s| parse_passivant_option(s));

    match &mut params {
        PresetParams::HeteroatomicBearing(p) => {
            if let Some(&v) = scalars.get("outer_radius") {
                p.outer_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("bore_radius") {
                p.bore_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("housing_length") {
                p.housing_length_angstrom = v;
            }
            if let Some(b) = options
                .get("oxygen_stripes")
                .and_then(|s| parse_bool_option(s))
            {
                p.oxygen_stripes = b;
            }
            if let Some(b) = options
                .get("silicon_shell")
                .and_then(|s| parse_bool_option(s))
            {
                p.silicon_shell = b;
            }
        }
        PresetParams::SleeveBearing(p) => {
            if let Some(&v) = scalars.get("outer_radius") {
                p.outer_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("bore_radius") {
                p.bore_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("housing_length") {
                p.housing_length_angstrom = v;
            }
            if let Some(&v) = scalars.get("shaft_overhang") {
                p.shaft_overhang_angstrom = v;
            }
            if let Some(&v) = scalars.get("shaft_cnt_n") {
                p.shaft_cnt_n = v.round().clamp(4.0, 40.0) as u32;
            }
            if let Some(b) = options
                .get("reconstruct_100_dimers")
                .and_then(|s| parse_bool_option(s))
            {
                p.reconstruct_100_dimers = b;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::TelescopingStrut(p) => {
            if let Some(&v) = scalars.get("outer_cnt_n") {
                p.outer_cnt_n = v.round().clamp(6.0, 32.0) as u32;
            }
            if let Some(&v) = scalars.get("inner_cnt_n") {
                p.inner_cnt_n = v.round().clamp(3.0, 24.0) as u32;
            }
            if let Some(&v) = scalars.get("sleeve_length") {
                p.sleeve_length_angstrom = v;
            }
            if let Some(&v) = scalars.get("piston_length") {
                p.piston_length_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::StewartArm(p) => {
            if let Some(&v) = scalars.get("base_radius") {
                p.base_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("platform_radius") {
                p.platform_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("arm_height") {
                p.arm_height_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::ReactiveSubbox(p) => {
            if let Some(&v) = scalars.get("patch_radius") {
                p.patch_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("approach_gap") {
                p.approach_gap_angstrom = v;
            }
            if let Some(sc) = options
                .get("scenario")
                .and_then(|s| ReactiveScenario::from_cli_slug(s))
            {
                p.scenario = sc;
            }
            if let Some(arm) = options.get("arm_scale") {
                p.arm_scale = match arm.as_str() {
                    "full-20nm" => ReactiveArmScale::Full20nm,
                    _ => ReactiveArmScale::Interactive12nm,
                };
            }
        }
        PresetParams::Diamond100Seed(p) => {
            if let Some(&v) = scalars.get("width") {
                p.width_angstrom = v;
            }
            if let Some(&v) = scalars.get("thickness") {
                p.thickness_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::PlanetaryReducer(p) => {
            if let Some(&v) = scalars.get("sun_teeth") {
                p.sun_teeth = v.round().clamp(9.0, 15.0) as u32;
            }
            if let Some(b) = options.get("full_scale").and_then(|s| parse_bool_option(s)) {
                p.full_scale_100k = b;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::StewartWorkstation(p) => {
            if let Some(&v) = scalars.get("carousel_pockets") {
                p.carousel_pockets = v.round().clamp(4.0, 8.0) as u32;
            }
            if let Some(b) = options.get("full_scale").and_then(|s| parse_bool_option(s)) {
                p.full_scale_20nm = b;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::Pdk0Interlock(p) => {
            if let Some(&v) = scalars.get("rod_width") {
                p.rod_width_angstrom = v;
            }
            if let Some(&v) = scalars.get("rod_length") {
                p.rod_length_angstrom = v;
            }
            if let Some(&v) = scalars.get("initial_gap") {
                p.initial_gap_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::Pdk1Rotary(p) => {
            if let Some(&v) = scalars.get("arm_length") {
                p.arm_length_angstrom = v;
            }
            if let Some(&v) = scalars.get("pivot_cnt_n") {
                p.pivot_cnt_n = v.round().clamp(5.0, 8.0) as u32;
            }
            if let Some(&v) = scalars.get("bore_radius") {
                p.bore_radius_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::FlexureHinge(p) => {
            if let Some(&v) = scalars.get("blade_length") {
                p.blade_length_angstrom = v;
            }
            if let Some(&v) = scalars.get("blade_thickness") {
                p.blade_thickness_angstrom = v;
            }
            if let Some(&v) = scalars.get("depth") {
                p.depth_angstrom = v;
            }
            if let Some(&v) = scalars.get("tip_deflection") {
                p.tip_deflection_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::InvoluteGear(p) => {
            if let Some(&v) = scalars.get("pitch_radius") {
                p.pitch_radius_angstrom = v;
            }
            if let Some(&v) = scalars.get("tooth_count") {
                p.tooth_count = v.round().clamp(6.0, 12.0) as u32;
            }
            if let Some(&v) = scalars.get("face_width") {
                p.face_width_angstrom = v;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::OrthogonalGears(p) => {
            if let Some(&v) = scalars.get("tooth_count") {
                p.tooth_count = v.round().clamp(6.0, 10.0) as u32;
            }
            if let Some(&v) = scalars.get("face_width") {
                p.face_width_angstrom = v;
            }
            if let Some(&v) = scalars.get("bearing_cnt_n") {
                p.bearing_cnt_n = v.round().clamp(10.0, 16.0) as u32;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::ConcaveChannel(p) => {
            if let Some(&v) = scalars.get("span") {
                p.span_angstrom = v;
            }
            if let Some(&v) = scalars.get("depth") {
                p.depth_angstrom = v;
            }
            if let Some(b) = options
                .get("reconstruct_100_dimers")
                .and_then(|s| parse_bool_option(s))
            {
                p.reconstruct_100_dimers = b;
            }
            if let Some(b) = options
                .get("bridge_concave_corners")
                .and_then(|s| parse_bool_option(s))
            {
                p.bridge_concave_corners = b;
            }
            if let Some(pass) = pass_opt {
                p.passivant = pass;
            }
        }
        PresetParams::MillionAtomBenchmark => {}
    }

    params
}

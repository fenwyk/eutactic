//! M12 Additive Nanofactory Diamondoid Target Parts & End-to-End CAM Builders.
//!
//! Provides ready-to-manufacture `>= 1,000`-atom passivated diamondoid parts specifically
//! engineered for layer-by-layer mechanosynthetic growth (`0`-error Atomic DRC on both the
//! starting seed crystal and the final grown target).

use eutactic_core::{
    Assembly, Atom, AtomFlags, AtomicCamPlan, BuildBudget, CamConfig, CamError, ConcavePolicy,
    CrystalFrame, DrcConfig, Element, Hybridization, InlineBond, MaterializeError, Motif, PartMeta,
    Passivant, PassivationOptions, VolumeExpr, compile_atomic_cam, infer_part_bonds,
    materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{
    FactoryExecutionConfig, FactoryExecutionReport, MotifCache, MotifCacheError,
    execute_cam_plan_with_cache,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};

/// Target selection for the Additive Nanofactory CAM pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "kebab-case")]
pub enum FactoryTarget {
    /// Compile and grow the user's currently active assembly from Design mode.
    #[default]
    ActiveAssembly,
    /// Compile and grow one of the built-in `>= 1,000`-atom diamondoid showcase targets.
    Preset {
        /// Built-in target preset.
        kind: FactoryTargetKind,
    },
}

impl FactoryTarget {
    /// Returns the built-in [`FactoryTargetKind`] when a showcase preset is selected.
    #[must_use]
    pub const fn preset_kind(self) -> Option<FactoryTargetKind> {
        match self {
            Self::ActiveAssembly => None,
            Self::Preset { kind } => Some(kind),
        }
    }

    /// Returns `true` when targeting the user's own active design assembly.
    #[must_use]
    pub const fn is_active_assembly(self) -> bool {
        matches!(self, Self::ActiveAssembly)
    }

    /// Plain-language display label for dropdowns and banners.
    #[must_use]
    pub fn display_name(self, active_assembly_name: &str) -> String {
        match self {
            Self::ActiveAssembly => format!("Active Assembly ({active_assembly_name})"),
            Self::Preset { kind } => kind.display_name().to_string(),
        }
    }
}

/// Catalog of `>= 1,000`-atom diamondoid target geometries for the M12 Additive Nanofactory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactoryTargetKind {
    /// Passivated rectangular diamondoid structural beam (`~1,200` atoms, 16 atomic layers).
    #[default]
    DiamondRod,
    /// Passivated two-tier stepped diamondoid anvil/gear blank (`~1,450` atoms) exercising
    /// terrace, step-edge, epitaxial-bridge, and corner motifs.
    SteppedAnvil,
}

impl FactoryTargetKind {
    /// All available factory target presets.
    pub const ALL: [Self; 2] = [Self::DiamondRod, Self::SteppedAnvil];

    /// Plain-language display name for UI and reports.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::DiamondRod => "Diamondoid Rod (1,200+ atoms)",
            Self::SteppedAnvil => "Stepped Diamondoid Anvil (1,450+ atoms)",
        }
    }

    /// CLI slug accepted by `--target`.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::DiamondRod => "diamond-rod",
            Self::SteppedAnvil => "stepped-anvil",
        }
    }

    /// Parses a CLI `--target` slug.
    #[must_use]
    pub fn from_cli_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "diamond-rod" | "rod" => Some(Self::DiamondRod),
            "stepped-anvil" | "anvil" | "stepped-gear" => Some(Self::SteppedAnvil),
            _ => None,
        }
    }
}

/// Parameters controlling an additive nanofactory target part.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FactoryTargetParams {
    /// Which diamondoid target geometry to synthesize.
    pub kind: FactoryTargetKind,
    /// Surface passivation species (default `Passivant::Hydrogen`).
    pub passivant: Passivant,
}

impl Default for FactoryTargetParams {
    fn default() -> Self {
        Self {
            kind: FactoryTargetKind::DiamondRod,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Errors returned by [`compile_and_execute_factory`].
#[derive(Debug, Error)]
pub enum FactoryBuildError {
    /// Failed to compile the target part into an [`AtomicCamPlan`].
    #[error(transparent)]
    Cam(#[from] CamError),
    /// Failed to execute or live-verify the compiled plan.
    #[error(transparent)]
    Execution(#[from] MotifCacheError),
}

/// Builds a `>= 1,000`-atom passivated diamondoid additive manufacturing target (`0` DRC errors).
pub fn build_factory_target(
    p: FactoryTargetParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new(p.kind.display_name());
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let vol = match p.kind {
        FactoryTargetKind::DiamondRod => {
            VolumeExpr::aabb(DVec3::new(-9.0, -9.0, 0.0), DVec3::new(9.0, 9.0, 14.4))
        }
        FactoryTargetKind::SteppedAnvil => {
            let base = VolumeExpr::aabb(DVec3::new(-10.8, -10.8, 0.0), DVec3::new(10.8, 10.8, 7.2));
            let turret = VolumeExpr::aabb(DVec3::new(-7.2, -7.2, 6.8), DVec3::new(7.2, 7.2, 16.0));
            base.union(turret)
        }
    };

    let mut atoms = materialize_crystal(&frame, &vol, 0, 1, budget)?;
    let mut next_sid = u32::try_from(atoms.len()).unwrap_or(0) + 1;
    prune_undercoordinated_stubs(&mut atoms, 0, 2);
    infer_part_bonds(&mut atoms, 0);
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, 0, &pass_opts, &mut next_sid, budget)?;

    asm.parts.push(PartMeta {
        id: 0,
        name: p.kind.display_name().to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;
    asm.next_stable_id = next_sid;

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

/// Attaches a real, downward-facing tapered diamondoid + Germanium (`DCB6Ge`-class)
/// mechanosynthetic tooltip probe to the underside of the 6-DOF Stewart workstation's
/// End-Effector Platform (`Part 1`).
///
/// The probe is appended as a dedicated part (moving rigidly with `Part 1`'s 6-DOF transform)
/// reaching down through the hexapod interior so its sharp apex physically contacts the growing
/// diamondoid workpiece during deposition strokes and the rotary feedstock carousel during recharges.
/// Returns `(probe_part_id, rest_apex_z_angstrom)`.
pub fn attach_factory_downward_tooltip(
    workstation: &mut Assembly,
    budget: &BuildBudget,
) -> Result<(u16, f64), MaterializeError> {
    // Measure the underside of the central End-Effector chuck (ignoring the perimeter
    // spherical socket bosses that hang lower around the ring rim).
    let plat_min_z = workstation
        .atoms
        .iter()
        .filter(|a| a.part_id == 1 && a.pos[0].hypot(a.pos[1]) <= 12.0)
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let top_z = if plat_min_z.is_finite() {
        plat_min_z - 1.2
    } else {
        66.0
    };
    let tip_base_z = (top_z - 32.0).max(32.5);
    let probe_height = (top_z - tip_base_z).max(16.0);

    let probe_part_id = u16::try_from(workstation.parts.len()).unwrap_or(16);
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    // Tapered diamondoid shank hanging downward from the underside of the End-Effector Platform.
    let shank_center_z = 0.5 * (tip_base_z + top_z);
    let shank = VolumeExpr::cone(
        DVec3::new(0.0, 0.0, shank_center_z),
        DVec3::Z,
        2.4,
        5.4,
        0.5 * probe_height,
    );
    // Short lower conical apex narrowing to the active tooltip head.
    let apex_cone =
        VolumeExpr::cylinder(DVec3::new(0.0, 0.0, tip_base_z - 1.2), DVec3::Z, 2.1, 1.6);
    let vol = shank.union(apex_cone);

    let mut probe_atoms = materialize_crystal(
        &frame,
        &vol,
        probe_part_id,
        workstation.next_stable_id,
        budget,
    )?;
    workstation.next_stable_id = workstation
        .next_stable_id
        .wrapping_add(u32::try_from(probe_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut probe_atoms, probe_part_id, 2);
    infer_part_bonds(&mut probe_atoms, probe_part_id);
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let _ = passivate_part(
        &mut probe_atoms,
        probe_part_id,
        &pass_opts,
        &mut workstation.next_stable_id,
        budget,
    )?;

    // Accent the lower active mechanosynthetic tooltip head: gold Sulfur collar + vibrant teal
    // Germanium DCB6Ge cage + sharp glowing active carbon dimer apex so the working tip is
    // unmistakable even in Space-Filling (vdW) mode.
    let min_z_raw = probe_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    // Strip terminal hydrogens from the bare active Ge head so the Ge cage isn't veiled by white H shells.
    probe_atoms.retain(|a| !(a.element == Element::H && a.pos[2] <= min_z_raw + 3.8));
    // Re-infer bonds cleanly after pruning active-head hydrogens.
    for a in &mut probe_atoms {
        a.bonds.clear();
    }
    infer_part_bonds(&mut probe_atoms, probe_part_id);
    for a in &mut probe_atoms {
        if a.element == Element::C {
            if a.pos[2] <= min_z_raw + 4.4 {
                a.element = Element::Ge;
            } else if a.pos[2] <= min_z_raw + 7.8 {
                a.element = Element::S;
            }
        }
    }
    // Add the sharp active C₂ tooltip apex protruding cleanly below the Germanium cage.
    let apex_z = if min_z_raw.is_finite() {
        min_z_raw - 1.9
    } else {
        tip_base_z - 3.5
    };
    let sid_a = workstation.next_stable_id;
    let sid_b = sid_a.wrapping_add(1);
    workstation.next_stable_id = sid_b.wrapping_add(1);
    let mut tip_c1 = Atom::new(
        [-0.65, 0.0, apex_z],
        Element::C,
        Hybridization::Sp,
        probe_part_id,
        sid_a,
    );
    tip_c1.flags = AtomFlags::ACTIVE_SITE;
    let mut tip_c2 = Atom::new(
        [0.65, 0.0, apex_z],
        Element::C,
        Hybridization::Sp,
        probe_part_id,
        sid_b,
    );
    tip_c2.flags = AtomFlags::ACTIVE_SITE;
    let idx_c1 = probe_atoms.len();
    let idx_c2 = idx_c1 + 1;
    if let (Ok(u1), Ok(u2)) = (u32::try_from(idx_c1), u32::try_from(idx_c2)) {
        if let Some(b12) = InlineBond::new(u2, eutactic_core::BondOrder::Triple) {
            tip_c1.bonds.push(b12);
        }
        if let Some(b21) = InlineBond::new(u1, eutactic_core::BondOrder::Triple) {
            tip_c2.bonds.push(b21);
        }
    }
    probe_atoms.push(tip_c1);
    probe_atoms.push(tip_c2);

    let offset = workstation.atoms.len();
    for mut a in probe_atoms {
        a.bonds = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        workstation.atoms.push(a);
    }
    workstation.parts.push(PartMeta {
        id: probe_part_id,
        name: "Mechanosynthetic Tooltip Probe (DCB6Ge)".to_string(),
        material_summary: "Diamondoid shank · Ge/S active C₂ apex".to_string(),
        visible: true,
        frozen: false,
    });

    Ok((probe_part_id, apex_z))
}

/// Compiles `target` into an [`AtomicCamPlan`] and runs it through [`execute_cam_plan_with_cache`]
/// so every novel 2-hop surface motif is verified live in reactive physics (`lmp_serial` / MLIP).
pub fn compile_and_execute_factory(
    target: &Assembly,
    cam_cfg: &CamConfig,
    exec_cfg: &FactoryExecutionConfig,
    cache: &mut MotifCache,
) -> Result<(AtomicCamPlan, FactoryExecutionReport), FactoryBuildError> {
    let plan = compile_atomic_cam(target, cam_cfg)?;
    let report = execute_cam_plan_with_cache(&plan, cache, exec_cfg)?;
    Ok((plan, report))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn factory_targets_exceed_1000_atoms_and_pass_zero_error_drc_and_cam() {
        let budget = BuildBudget::default();
        for kind in FactoryTargetKind::ALL {
            let built = build_factory_target(
                FactoryTargetParams {
                    kind,
                    passivant: Passivant::Hydrogen,
                },
                &budget,
            )
            .expect("build factory target");
            assert!(
                built.assembly.atoms.len() >= 1_000,
                "{:?} expected >= 1,000 atoms, got {}",
                kind,
                built.assembly.atoms.len()
            );
            assert_eq!(
                built.drc.error_count, 0,
                "{:?} must pass 0-error DRC, got {:?}",
                kind, built.drc.findings
            );
            let plan = compile_atomic_cam(
                &built.assembly,
                &CamConfig {
                    check_dfm_reach: false,
                    ..CamConfig::default()
                },
            )
            .expect("compile cam");
            assert!(plan.additive_layer_count >= 10);
            assert!(plan.unique_motif_count >= 3);
        }
    }

    #[test]
    fn downward_factory_tooltip_mounts_beneath_stewart_platform() {
        let budget = BuildBudget::default();
        let mut ws =
            crate::build_stewart_workstation(crate::StewartWorkstationParams::default(), &budget)
                .expect("workstation")
                .assembly;
        let (probe_pid, apex_z) =
            attach_factory_downward_tooltip(&mut ws, &budget).expect("attach tooltip");
        assert_eq!(probe_pid, 16);
        assert!(
            apex_z > 24.0 && apex_z < 42.0,
            "downward tooltip apex should hang cleanly in the build chamber (24..42 Å), got {apex_z:.2}"
        );
        assert!(
            ws.part_atom_count(probe_pid) > 100,
            "expected substantial diamondoid tooltip probe"
        );
    }
}

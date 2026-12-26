//! M12 Additive Nanofactory Diamondoid Target Parts & End-to-End CAM Builders.
//!
//! Provides ready-to-manufacture `>= 1,000`-atom passivated diamondoid parts specifically
//! engineered for layer-by-layer mechanosynthetic growth (`0`-error Atomic DRC on both the
//! starting seed crystal and the final grown target).

use eutactic_core::{
    Assembly, AtomicCamPlan, BuildBudget, CamConfig, CamError, ConcavePolicy, CrystalFrame,
    DrcConfig, Element, MaterializeError, Motif, PartMeta, Passivant, PassivationOptions,
    VolumeExpr, compile_atomic_cam, infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{
    FactoryExecutionConfig, FactoryExecutionReport, MotifCache, MotifCacheError,
    execute_cam_plan_with_cache,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};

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
}

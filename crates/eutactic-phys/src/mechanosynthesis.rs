//! M10 End-to-End Live Mechanosynthesis Driver (`eutactic-phys::mechanosynthesis`).
//!
//! Chains 5-axis Atomic DFM site-approach checking, diamondoid tooltip construction, calibrated
//! workpiece sub-box carving, `6×6` arm-stiffness Boltzmann thermal-jitter coupling, live reactive
//! execution (`lmp_serial` `CH.airebo` or localhost MLIP HTTP), post-retraction BFS topology
//! classification (`TransferSucceeded` / `TransferFailed` / `SideReaction` / `TipDamaged`), and
//! transactional splice-commit back into the parent [`Assembly`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BondOrder, CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, DfmBuildMode,
    DfmConfig, DfmSiteStatus, Element, Hybridization, MechanosynthCoreError,
    MechanosyntheticCommitReport, MechanosyntheticOp, MechanosyntheticOutcome,
    MechanosyntheticSubboxMap, PartMeta, ResolvedSiteTarget, SiteApproachCone, SubboxAtomOrigin,
    SubboxConfig, SubboxRole, SubboxShape, TooltipKind, TooltipRack, carve_reactive_subbox,
    classify_mechanosynthetic_outcome, evaluate_site_approach, infer_dynamic_bonds,
    resolve_mechanosynthetic_target, splice_mechanosynthetic_result,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mlip_client::{MlipClientConfig, MlipEvaluator, MlipHttpClient};
use crate::reactive::{
    BoundarySpringCalibration, ReactiveBackendKind, ReactiveDriveProtocol, ReactiveError,
    ReactiveRunReport, run_lammps_reactive_subbox, run_mlip_reactive_subbox,
    run_neural_reactive_subbox,
};
use crate::stewart_ik::{BOLTZMANN_J_PER_K, StewartGeometry, StewartPose, solve_stewart_mechanics};

/// Configuration for executing a live reactive mechanosynthetic stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MechanosynthConfig {
    /// Macroscopic `6×6` Cartesian manipulator stiffness tensor (SI: `N/m` and `N·m/rad`).
    pub arm_stiffness_6x6: [[f64; 6]; 6],
    /// Multiplicative stiffness scale (`1.0` = nominal arm; `< 0.01` = compliant/degraded arm).
    pub stiffness_scale: f64,
    /// Macroscopic manipulator thermal bath temperature (`K`, default `300.0 K`) governing
    /// equipartition tip jitter `σ_i = sqrt(k_B T / (scale * K_ii))`.
    pub arm_temperature_k: f64,
    /// Inject a physically calibrated Boltzmann arrival offset drawn from `σ_xy` before approach.
    pub enable_thermal_jitter_offset: bool,
    /// Deterministic PRNG seed for Boltzmann arrival offset sampling.
    pub jitter_seed: u64,
    /// Carving radius around the target workpiece site (`Å`, default `7.2 Å`).
    pub subbox_radius_angstrom: f64,
    /// Thickness of the outer boundary anchor shell (`Å`, default `2.4 Å`).
    pub boundary_shell_angstrom: f64,
    /// Reactive backend (`LammpsAirebo`, `MlipHttp`, or `ExportOnly`).
    pub backend: ReactiveBackendKind,
    /// Localhost HTTP endpoint URL used when `backend == ReactiveBackendKind::MlipHttp`.
    pub mlip_endpoint_url: String,
    /// Optional explicit path to local `lmp_serial` / `lmp` executable.
    pub lammps_bin: Option<PathBuf>,
    /// Optional explicit directory containing `CH.airebo`.
    pub potential_dir: Option<String>,
    /// Optional explicit path to a custom `.ereact` / `.json` reactive neural weight pack
    /// (uses the bundled `{C, H, Ge}` pack when `None`).
    #[serde(default)]
    pub reactive_weights_path: Option<PathBuf>,
    /// Use germanium-anchored `DCB6Ge` / `GeH3` tooltips when the backend supports `Ge`
    /// (`NeuralMechanosynth` or `MlipHttp`).
    pub use_heteroatomic_ge_tips: bool,
    /// Base MD/MLIP reactive drive protocol (approach axis and distances are tuned per operation).
    pub protocol: ReactiveDriveProtocol,
}

impl Default for MechanosynthConfig {
    fn default() -> Self {
        let geom = StewartGeometry::symmetric_hexapod(52.0, 36.0, 66.0, 18.0, 10, 5, 16.0);
        let mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
        let default_backend = ReactiveBackendKind::default_for_build();
        Self {
            arm_stiffness_6x6: mech.stiffness_6x6,
            stiffness_scale: 1.0,
            arm_temperature_k: 300.0,
            enable_thermal_jitter_offset: true,
            jitter_seed: 20_261_226,
            subbox_radius_angstrom: 5.8,
            boundary_shell_angstrom: 2.2,
            backend: default_backend,
            mlip_endpoint_url: "http://127.0.0.1:8765/evaluate".to_string(),
            lammps_bin: None,
            potential_dir: None,
            reactive_weights_path: None,
            use_heteroatomic_ge_tips: default_backend.supports_germanium_tips(),
            protocol: ReactiveDriveProtocol {
                temperature_k: 80.0,
                timestep_ps: 0.0005,
                approach_steps: 700,
                dwell_steps: 450,
                retract_steps: 900,
                dump_every: 100,
                enable_airebo_lj: false,
                ..ReactiveDriveProtocol::default()
            },
        }
    }
}

impl MechanosynthConfig {
    /// Returns the effective `6×6` stiffness tensor after applying `stiffness_scale`.
    #[must_use]
    pub fn scaled_stiffness_6x6(&self) -> [[f64; 6]; 6] {
        let s = self.stiffness_scale.clamp(1e-5, 100.0);
        let mut out = self.arm_stiffness_6x6;
        for row in &mut out {
            for val in row.iter_mut() {
                *val *= s;
            }
        }
        out
    }

    /// Computes 3D equipartition RMS thermal jitter `[σ_x, σ_y, σ_z]` in picometers (`pm`)
    /// from the scaled diagonal stiffness `[K_xx, K_yy, K_zz]` at `arm_temperature_k`.
    #[must_use]
    pub fn thermal_sigma_xyz_pm(&self) -> [f64; 3] {
        let k_scaled = self.scaled_stiffness_6x6();
        let kbt_j = BOLTZMANN_J_PER_K * self.arm_temperature_k.max(0.0);
        let mut sigma_pm = [0.0_f64; 3];
        for axis in 0..3 {
            let k_npm = k_scaled[axis][axis].max(1e-6);
            // sqrt(J / (N/m)) = m; 1 m = 1e12 pm.
            sigma_pm[axis] = (kbt_j / k_npm).sqrt() * 1e12;
        }
        sigma_pm
    }
}

/// Prepared reactive sub-box, 5-axis approach cone, and thermal jitter state prior to execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanosynthStepPlan {
    /// Canonicalized target operation and resolved surface geometry.
    pub resolved: ResolvedSiteTarget,
    /// 5-axis Atomic DFM approach cone evaluated at the target site.
    pub approach_cone: SiteApproachCone,
    /// Selected collision-free outward approach unit vector (`workpiece -> tooltip shank`).
    pub approach_dir: DVec3,
    /// Equipartition 3D RMS arm jitter `[σ_x, σ_y, σ_z]` in picometers (`pm`).
    pub thermal_sigma_xyz_pm: [f64; 3],
    /// Lateral Boltzmann arrival offset applied to the tooltip (`Å`).
    pub sampled_offset_angstrom: DVec3,
    /// Unified carved workpiece + oriented diamondoid tooltip sub-box.
    pub subbox: CarvedSubbox,
    /// Exact provenance map linking sub-box atoms back to parent workpiece indices.
    pub subbox_map: MechanosyntheticSubboxMap,
    /// Calibrated harmonic boundary spring tensor for the scaled arm stiffness.
    pub calibration: BoundarySpringCalibration,
    /// Operation-tuned approach/dwell/retract reactive drive protocol.
    pub protocol: ReactiveDriveProtocol,
}

/// Complete output of a live reactive mechanosynthetic stroke (before or after parent commit).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanosynthStrokeReport {
    /// Canonicalized operation that was executed.
    pub op: MechanosyntheticOp,
    /// Prepared sub-box plan, 5-axis cone, and thermal jitter telemetry.
    pub plan: MechanosynthStepPlan,
    /// Full reactive trajectory, dynamic bond events, and peak tip force.
    pub reactive: ReactiveRunReport,
    /// Post-retraction BFS bond-graph classification and splice plan.
    pub outcome: MechanosyntheticOutcome,
    /// Final-frame sub-box atomic coordinates (`Å`).
    pub final_positions: Vec<DVec3>,
}

impl MechanosynthStrokeReport {
    /// Commits a [`eutactic_core::MechanosyntheticVerdict::TransferSucceeded`] stroke transactionally into
    /// `parent`, updates `rack` (`Loaded` → `Spent`), and returns the post-commit DRC report.
    pub fn commit_to_assembly(
        &self,
        parent: &mut Assembly,
        rack: &mut TooltipRack,
    ) -> Result<MechanosyntheticCommitReport, MechanosynthCoreError> {
        let tooltip = self.op.tooltip_kind();
        if !rack.is_loaded(tooltip) {
            return Err(MechanosynthCoreError::TooltipSpent(tooltip.display_name()));
        }
        let report = splice_mechanosynthetic_result(
            parent,
            &self.plan.subbox,
            &self.plan.subbox_map,
            &self.final_positions,
            &self.outcome,
            self.op,
        )?;
        rack.mark_spent(tooltip);
        Ok(report)
    }
}

/// Errors returned while planning or executing a live mechanosynthetic stroke.
#[derive(Debug, Error)]
pub enum MechanosynthPhysError {
    /// Core validation, tooltip-spent, or splice error.
    #[error(transparent)]
    Core(#[from] MechanosynthCoreError),
    /// Reactive backend (LAMMPS / MLIP / I/O) error.
    #[error(transparent)]
    Reactive(#[from] ReactiveError),
    /// Steric 5-axis DFM check found zero collision-free approach directions for this site.
    #[error(
        "Target site is sterically blocked for {tooltip} along every tested 5-axis approach direction."
    )]
    SiteBlocked {
        /// Tooltip display name.
        tooltip: &'static str,
    },
    /// Crystal materialization error while constructing the diamondoid tooltip.
    #[error("Failed to construct mechanosynthetic tooltip geometry: {0}")]
    TooltipBuild(String),
    /// Reactive trajectory contained zero frames.
    #[error("Reactive backend returned an empty trajectory.")]
    EmptyTrajectory,
}

/// Evaluates the 5-axis approach cone, builds the physical diamondoid tooltip, carves the
/// calibrated workpiece sub-box, and injects the Boltzmann arm-stiffness arrival offset.
pub fn prepare_mechanosynthetic_subbox(
    parent: &Assembly,
    op: MechanosyntheticOp,
    config: &MechanosynthConfig,
) -> Result<MechanosynthStepPlan, MechanosynthPhysError> {
    let resolved = resolve_mechanosynthetic_target(parent, op)?;
    let tooltip_kind = resolved.canonical_op.tooltip_kind();

    // 1. Evaluate 5-axis collision-free DFM approach cone on the primary target atom.
    //    Prefer the local surface macro-normal (averaged over host carbons' neighbors, biasing
    //    toward +Z when clear so the stroke stays aligned with the hexapod's stiffest axial axis
    //    instead of canting sideways onto neighboring dimer hydrogens).
    let probe_atom = resolved
        .target_h_atom
        .or_else(|| resolved.host_carbons.first().copied())
        .unwrap_or(0);
    let dfm_cfg = DfmConfig {
        tooltip: tooltip_kind,
        mode: DfmBuildMode::FinalState,
        approach_rays: 26,
        ..DfmConfig::default()
    };
    let approach_cone = evaluate_site_approach(parent, probe_atom, &dfm_cfg)
        .ok_or(MechanosynthCoreError::InvalidAtomIndex(probe_atom))?;
    if approach_cone.status == DfmSiteStatus::Blocked {
        return Err(MechanosynthPhysError::SiteBlocked {
            tooltip: tooltip_kind.display_name(),
        });
    }
    let preferred_axis = macro_surface_normal(parent, &resolved);
    let approach_dir = approach_cone
        .clear_approach_dirs
        .iter()
        .map(|d| DVec3::new(d[0], d[1], d[2]).normalize_or(preferred_axis))
        .max_by(|a, b| a.dot(preferred_axis).total_cmp(&b.dot(preferred_axis)))
        .unwrap_or(preferred_axis);

    // 2. Compute equipartition thermal jitter from the scaled 6x6 stiffness tensor and sample
    //    the quasi-static lateral arrival offset (in the tangent plane perpendicular to approach_dir).
    let thermal_sigma_xyz_pm = config.thermal_sigma_xyz_pm();
    let tangent_u = (resolved.site_tangent
        - approach_dir * resolved.site_tangent.dot(approach_dir))
    .normalize_or(arbitrary_perp(approach_dir));
    let tangent_v = approach_dir.cross(tangent_u).normalize_or(DVec3::Y);

    let sampled_offset_angstrom = if config.enable_thermal_jitter_offset {
        let (gx, gy) = deterministic_unit_offset(config.jitter_seed, probe_atom);
        // Convert pm -> Å (1 pm = 0.01 Å).
        let dx_a = gx * thermal_sigma_xyz_pm[0] * 0.01;
        let dy_a = gy * thermal_sigma_xyz_pm[1] * 0.01;
        tangent_u * dx_a + tangent_v * dy_a
    } else {
        DVec3::ZERO
    };

    // 3. Carve calibrated reactive workpiece sub-box around the target site.
    let wp_part = resolved.workpiece_part_id;
    let carve_cfg = SubboxConfig {
        center: resolved.site_center,
        shape: SubboxShape::Sphere {
            radius_angstrom: config.subbox_radius_angstrom.clamp(5.2, 12.0),
        },
        boundary_shell_angstrom: config.boundary_shell_angstrom.clamp(1.8, 4.0),
        spring_coupled_parts: Vec::new(),
        fixed_substrate_parts: vec![wp_part],
        cap_severed_bonds: true,
    };
    let carved_wp = carve_reactive_subbox(parent, &carve_cfg);

    // Ensure the immediate target site & its host carbons are always Active (never frozen).
    let mut wp_sub_asm = carved_wp.assembly;
    let mut wp_roles = carved_wp.roles;
    let mut wp_origins: Vec<SubboxAtomOrigin> = Vec::with_capacity(wp_sub_asm.atoms.len());
    let mut parent_to_sub: HashMap<usize, usize> = HashMap::new();

    for (sub_i, src_opt) in carved_wp.source_atom_indices.iter().enumerate() {
        match *src_opt {
            Some(parent_i) => {
                wp_origins.push(SubboxAtomOrigin::Workpiece(parent_i));
                parent_to_sub.insert(parent_i, sub_i);
            }
            None => {
                wp_origins.push(SubboxAtomOrigin::BoundaryCapHydrogen);
            }
        }
    }

    let mut target_subbox_indices: Vec<usize> = Vec::new();
    if let Some(h_parent) = resolved.target_h_atom
        && let Some(&h_sub) = parent_to_sub.get(&h_parent)
    {
        target_subbox_indices.push(h_sub);
    }
    for &c_parent in &resolved.host_carbons {
        if let Some(&c_sub) = parent_to_sub.get(&c_parent) {
            target_subbox_indices.push(c_sub);
        }
    }
    if target_subbox_indices.is_empty() {
        return Err(MechanosynthPhysError::Core(
            MechanosynthCoreError::InvalidSiteChemistry(
                "Target surface atom was not captured inside the carved sub-box radius."
                    .to_string(),
            ),
        ));
    }

    // Unfreeze target site atoms and their 1-hop neighbors so surface chemistry relaxes freely,
    // while keeping deep substrate anchors & peripheral shell atoms pinned.
    let mut force_active = vec![false; wp_sub_asm.atoms.len()];
    for &t_sub in &target_subbox_indices {
        if let Some(slot) = force_active.get_mut(t_sub) {
            *slot = true;
        }
        if let Some(atom) = wp_sub_asm.atoms.get(t_sub) {
            for b in &atom.bonds {
                let nb = b.target();
                if let Some(slot) = force_active.get_mut(nb) {
                    *slot = true;
                }
            }
        }
    }
    for (idx, &make_active) in force_active.iter().enumerate() {
        if make_active && wp_origins.get(idx) != Some(&SubboxAtomOrigin::BoundaryCapHydrogen) {
            if let Some(r) = wp_roles.get_mut(idx) {
                *r = SubboxRole::Active;
            }
            if let Some(a) = wp_sub_asm.atoms.get_mut(idx) {
                a.flags = a.flags.without(AtomFlags::FROZEN);
            }
        }
    }

    // 4. Construct and orient the physical diamondoid tooltip along `approach_dir`.
    let use_ge = config.use_heteroatomic_ge_tips && config.backend.supports_germanium_tips();
    let tip_part_id = wp_sub_asm
        .parts
        .iter()
        .map(|p| p.id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let built_tip = build_oriented_tooltip(
        tooltip_kind,
        use_ge,
        tip_part_id,
        &mut wp_sub_asm.next_stable_id,
        resolved.site_center,
        approach_dir,
        tangent_u,
        sampled_offset_angstrom,
    )?;

    // 5. Merge workpiece sub-box + tooltip into a single unified CarvedSubbox.
    let wp_count = wp_sub_asm.atoms.len();
    let mut tip_atoms = built_tip.atoms;
    for atom in &mut tip_atoms {
        let shifted: Vec<(usize, BondOrder)> = atom
            .bonds
            .iter()
            .map(|b| (b.target() + wp_count, b.order()))
            .collect();
        atom.bonds.clear();
        for (nb, ord) in shifted {
            let _ = atom.add_bond(nb, ord);
        }
    }
    wp_sub_asm.atoms.extend(tip_atoms);
    wp_sub_asm.parts.push(PartMeta {
        id: tip_part_id,
        name: tooltip_kind.display_name().to_string(),
        material_summary: built_tip.summary,
        visible: true,
        frozen: false,
    });

    let mut roles = wp_roles;
    roles.extend(built_tip.roles);
    let mut origins = wp_origins;
    origins.extend(built_tip.origins);
    let mut source_atom_indices = carved_wp.source_atom_indices;
    source_atom_indices.resize(wp_sub_asm.atoms.len(), None);

    let payload_subbox_indices: Vec<usize> = built_tip
        .payload_local_indices
        .into_iter()
        .map(|i| wp_count + i)
        .collect();

    let mut active_count = 0usize;
    let mut spring_coupled_count = 0usize;
    let mut boundary_fixed_count = 0usize;
    let mut cap_hydrogen_count = 0usize;
    let mut spring_sum = DVec3::ZERO;
    for (idx, &role) in roles.iter().enumerate() {
        match role {
            SubboxRole::Active => active_count += 1,
            SubboxRole::SpringCoupled => {
                spring_coupled_count += 1;
                if let Some(a) = wp_sub_asm.atoms.get(idx) {
                    spring_sum += a.position();
                }
            }
            SubboxRole::BoundaryFixed => boundary_fixed_count += 1,
            SubboxRole::CapHydrogen => cap_hydrogen_count += 1,
        }
    }
    let tool_tip_reference = if spring_coupled_count > 0 {
        spring_sum / (spring_coupled_count as f64)
    } else {
        resolved.site_center + approach_dir * 4.0
    };

    let unified_subbox = CarvedSubbox {
        assembly: wp_sub_asm,
        roles,
        source_atom_indices,
        severed_bonds_capped: carved_wp.severed_bonds_capped,
        active_count,
        spring_coupled_count,
        boundary_fixed_count,
        cap_hydrogen_count,
        center: resolved.site_center,
        tool_tip_reference,
    };
    let subbox_map = MechanosyntheticSubboxMap {
        origins,
        workpiece_part_id: wp_part,
        target_subbox_indices,
        payload_subbox_indices,
        target_parent_hosts: resolved.host_carbons.clone(),
    };

    let calibration = BoundarySpringCalibration::from_stiffness_6x6(
        &unified_subbox,
        config.scaled_stiffness_6x6(),
    );

    let mut protocol = config.protocol;
    protocol.approach_axis = -approach_dir;
    protocol.approach_distance_angstrom = built_tip.recommended_approach_angstrom;
    protocol.retract_distance_angstrom = built_tip.recommended_retract_angstrom;

    Ok(MechanosynthStepPlan {
        resolved,
        approach_cone,
        approach_dir,
        thermal_sigma_xyz_pm,
        sampled_offset_angstrom,
        subbox: unified_subbox,
        subbox_map,
        calibration,
        protocol,
    })
}

/// Executes a live reactive mechanosynthetic stroke on `parent` using the configured backend
/// (`LAMMPS AIREBO` or localhost `MLIP HTTP`), classifies the physical post-retraction outcome,
/// and returns a [`MechanosynthStrokeReport`] ready for inspection or transactional commit.
pub fn execute_mechanosynthetic_stroke(
    parent: &Assembly,
    op: MechanosyntheticOp,
    config: &MechanosynthConfig,
    work_dir: &Path,
) -> Result<MechanosynthStrokeReport, MechanosynthPhysError> {
    let plan = prepare_mechanosynthetic_subbox(parent, op, config)?;
    let reactive = match config.backend {
        ReactiveBackendKind::NeuralMechanosynth => run_neural_reactive_subbox(
            &plan.subbox,
            &plan.calibration,
            &plan.protocol,
            config.reactive_weights_path.as_deref(),
        )?,
        ReactiveBackendKind::LammpsAirebo => run_lammps_reactive_subbox(
            &plan.subbox,
            &plan.calibration,
            &plan.protocol,
            work_dir,
            config.lammps_bin.as_deref(),
            config.potential_dir.as_deref(),
        )?,
        ReactiveBackendKind::MlipHttp => {
            let client = MlipHttpClient::new(MlipClientConfig {
                endpoint_url: config.mlip_endpoint_url.clone(),
                ..MlipClientConfig::default()
            })
            .map_err(ReactiveError::Mlip)?;
            run_mlip_reactive_subbox(&plan.subbox, &plan.calibration, &plan.protocol, &client)?
        }
        ReactiveBackendKind::ExportOnly => {
            return Err(MechanosynthPhysError::Reactive(
                ReactiveError::LammpsNotFound,
            ));
        }
    };

    finalize_stroke_report(plan, reactive)
}

/// Executes a live mechanosynthetic stroke using any custom [`MlipEvaluator`] (e.g., for in-process
/// tests or embedded reactive models).
pub fn execute_mechanosynthetic_stroke_with_evaluator<E: MlipEvaluator>(
    parent: &Assembly,
    op: MechanosyntheticOp,
    config: &MechanosynthConfig,
    evaluator: &E,
) -> Result<MechanosynthStrokeReport, MechanosynthPhysError> {
    let plan = prepare_mechanosynthetic_subbox(parent, op, config)?;
    let reactive =
        run_mlip_reactive_subbox(&plan.subbox, &plan.calibration, &plan.protocol, evaluator)?;
    finalize_stroke_report(plan, reactive)
}

fn finalize_stroke_report(
    plan: MechanosynthStepPlan,
    reactive: ReactiveRunReport,
) -> Result<MechanosynthStrokeReport, MechanosynthPhysError> {
    let first_frame = reactive
        .trajectory
        .frames
        .first()
        .ok_or(MechanosynthPhysError::EmptyTrajectory)?;
    let last_frame = reactive
        .trajectory
        .frames
        .last()
        .ok_or(MechanosynthPhysError::EmptyTrajectory)?;

    let elements: Vec<Element> = plan
        .subbox
        .assembly
        .atoms
        .iter()
        .map(|a| a.element)
        .collect();
    let initial_bonds = infer_dynamic_bonds(
        &elements,
        &first_frame.positions,
        DEFAULT_DYNAMIC_BOND_SCALE,
    );
    let final_bonds =
        infer_dynamic_bonds(&elements, &last_frame.positions, DEFAULT_DYNAMIC_BOND_SCALE);

    let outcome = classify_mechanosynthetic_outcome(
        plan.resolved.canonical_op,
        &plan.subbox_map,
        &plan.subbox.roles,
        &elements,
        &initial_bonds,
        &final_bonds,
    );
    let final_positions = last_frame.positions.clone();
    let op = plan.resolved.canonical_op;

    Ok(MechanosynthStrokeReport {
        op,
        plan,
        reactive,
        outcome,
        final_positions,
    })
}

struct BuiltTooltip {
    atoms: Vec<Atom>,
    roles: Vec<SubboxRole>,
    origins: Vec<SubboxAtomOrigin>,
    payload_local_indices: Vec<usize>,
    summary: String,
    recommended_approach_angstrom: f64,
    recommended_retract_angstrom: f64,
}

#[allow(clippy::too_many_arguments)]
fn build_oriented_tooltip(
    kind: TooltipKind,
    use_ge: bool,
    part_id: u16,
    next_uid: &mut u32,
    site_center: DVec3,
    approach_dir: DVec3,
    tangent_u: DVec3,
    lateral_offset: DVec3,
) -> Result<BuiltTooltip, MechanosynthPhysError> {
    let mut atoms: Vec<Atom> = Vec::new();
    let mut spring_local_indices: Vec<usize> = Vec::new();
    let mut payload_local_indices: Vec<usize> = Vec::new();

    let push_atom = |atoms: &mut Vec<Atom>,
                     uid: &mut u32,
                     pos: DVec3,
                     element: Element,
                     hyb: Hybridization,
                     flags: AtomFlags|
     -> usize {
        let idx = atoms.len();
        let mut a = Atom::new([pos.x, pos.y, pos.z], element, hyb, part_id, *uid);
        *uid = uid.wrapping_add(1);
        a.flags = flags;
        atoms.push(a);
        idx
    };

    let (standoff, approach_d, retract_d, summary) = match kind {
        TooltipKind::HAbstraction => {
            // Rigid 3D tetrahedral diamondoid anchor + collinear ethynyl radical (-C≡C•):
            // BDE(≡C-H) exceeds diamond C(sp3)-H by ~0.4-1.3 eV and transfers barrierlessly at D=2.4 Å.
            let c_rad = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(0.0, 0.0, 0.0),
                Element::C,
                Hybridization::Sp,
                AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE),
            );
            let c_eth = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(0.0, 0.0, 1.21),
                Element::C,
                Hybridization::Sp,
                AtomFlags::SURFACE,
            );
            let c_anc = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(0.0, 0.0, 2.67),
                Element::C,
                Hybridization::Sp3,
                AtomFlags::SURFACE,
            );
            atoms[c_rad].add_bond(c_eth, BondOrder::Triple);
            atoms[c_eth].add_bond(c_rad, BondOrder::Triple);
            atoms[c_eth].add_bond(c_anc, BondOrder::Single);
            atoms[c_anc].add_bond(c_eth, BondOrder::Single);
            spring_local_indices.push(c_eth);
            spring_local_indices.push(c_anc);

            // 3-fold symmetric tetrahedral back-carbons (all spring-coupled -> zero lateral buckling)
            // capped with outward passivating hydrogens.
            for k in 0..3 {
                let ang = (k as f64) * std::f64::consts::TAU / 3.0;
                let dir_r = DVec3::new(ang.cos(), ang.sin(), 0.0);
                let dir_t = DVec3::new(-ang.sin(), ang.cos(), 0.0);
                let back_p = DVec3::new(0.0, 0.0, 2.67) + dir_r * 1.45 + DVec3::Z * 0.51;
                let b_idx = push_bonded_atom(
                    &mut atoms,
                    c_anc,
                    back_p,
                    Element::C,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                spring_local_indices.push(b_idx);
                for h_off in [
                    dir_r * 0.48 + dir_t * 0.85 + DVec3::Z * 0.45,
                    dir_r * 0.48 - dir_t * 0.85 + DVec3::Z * 0.45,
                    DVec3::Z * 1.09,
                ] {
                    let _ = push_bonded_atom(
                        &mut atoms,
                        b_idx,
                        back_p + h_off,
                        Element::H,
                        Hybridization::Terminal,
                        BondOrder::Single,
                        part_id,
                        next_uid,
                        AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                    );
                }
            }
            (
                2.35,
                1.60,
                3.40,
                "Diamondoid-anchored ethynyl radical tooltip (–C≡C•)".to_string(),
            )
        }
        TooltipKind::Dcb6Ge => {
            // Horizontal C2 dimer aligned along local X (epitaxial pair axis), carried by either
            // a dual-Ge bridge (MLIP) or a rigid ortho-benzyne (C6H4) carrier (REBO-2):
            // workpiece epitaxial bridging (~7 eV) exceeds ortho-benzyne binding (~2.67 eV) cleanly.
            let p1 = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(-0.68, 0.0, 0.0),
                Element::C,
                Hybridization::Sp,
                AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE),
            );
            let p2 = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(0.68, 0.0, 0.0),
                Element::C,
                Hybridization::Sp,
                AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE),
            );
            atoms[p1].add_bond(p2, BondOrder::Double);
            atoms[p2].add_bond(p1, BondOrder::Double);
            payload_local_indices.push(p1);
            payload_local_indices.push(p2);

            let anchor_elem = if use_ge { Element::Ge } else { Element::C };
            let tz = if use_ge { 1.96 } else { 1.60 };
            let c1 = push_bonded_atom(
                &mut atoms,
                p1,
                DVec3::new(-0.70, 0.0, tz),
                anchor_elem,
                Hybridization::Sp2,
                BondOrder::Single,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            let c2 = push_bonded_atom(
                &mut atoms,
                p2,
                DVec3::new(0.70, 0.0, tz),
                anchor_elem,
                Hybridization::Sp2,
                BondOrder::Single,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            atoms[c1].add_bond(c2, BondOrder::Aromatic);
            atoms[c2].add_bond(c1, BondOrder::Aromatic);
            let c6 = push_bonded_atom(
                &mut atoms,
                c1,
                DVec3::new(-1.40, 0.0, tz + 1.21),
                Element::C,
                Hybridization::Sp2,
                BondOrder::Aromatic,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            let c3 = push_bonded_atom(
                &mut atoms,
                c2,
                DVec3::new(1.40, 0.0, tz + 1.21),
                Element::C,
                Hybridization::Sp2,
                BondOrder::Aromatic,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            let c5 = push_bonded_atom(
                &mut atoms,
                c6,
                DVec3::new(-0.70, 0.0, tz + 2.42),
                Element::C,
                Hybridization::Sp2,
                BondOrder::Aromatic,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            let c4 = push_bonded_atom(
                &mut atoms,
                c3,
                DVec3::new(0.70, 0.0, tz + 2.42),
                Element::C,
                Hybridization::Sp2,
                BondOrder::Aromatic,
                part_id,
                next_uid,
                AtomFlags::SURFACE,
            );
            atoms[c5].add_bond(c4, BondOrder::Aromatic);
            atoms[c4].add_bond(c5, BondOrder::Aromatic);
            spring_local_indices.extend_from_slice(&[c1, c2, c6, c3, c5, c4]);

            for (parent_c, h_pos) in [
                (c6, DVec3::new(-2.49, 0.0, tz + 1.21)),
                (c3, DVec3::new(2.49, 0.0, tz + 1.21)),
                (c5, DVec3::new(-1.24, 0.0, tz + 3.36)),
                (c4, DVec3::new(1.24, 0.0, tz + 3.36)),
            ] {
                let _ = push_bonded_atom(
                    &mut atoms,
                    parent_c,
                    h_pos,
                    Element::H,
                    Hybridization::Terminal,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                );
            }

            let desc = if use_ge {
                "DCB6Ge germanium-bridged C2 dimer tooltip".to_string()
            } else {
                "DCB6-class ortho-benzyne C2 dimer placement tooltip".to_string()
            };
            (2.15, 1.25, 5.20, desc)
        }
        TooltipKind::HDonation => {
            // Weak H-donor tooltip: GeH3 for MLIP, or a closed-shell bicyclic C-H-C pincer clamp
            // for REBO-2 where both jaw carbons are saturated sp3 (4 C-C bonds each), cradling H_donor
            // symmetrically at 1.27 Å until a bare surface radical captures it barrierlessly at 1.09 Å.
            let h_donor = push_atom(
                &mut atoms,
                next_uid,
                DVec3::new(0.0, 0.0, 0.0),
                Element::H,
                Hybridization::Terminal,
                AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE),
            );
            payload_local_indices.push(h_donor);

            if use_ge {
                // C3v-symmetric trimethylgermane (H–Ge(CH3)3) H-donation tooltip:
                // Ge at +1.53 Å along +Z bonded to axial H_donor at (0, 0, 0) and three
                // 3-fold symmetric tetrahedral spring-coupled back-carbons at 0°/120°/240°
                // (exact 109.47° tetrahedral angles, matching the Freitas-Merkle Ge-adamantane
                // H-donor motif and preventing lateral propeller torsion during approach).
                let ge_pos = DVec3::new(0.0, 0.0, 1.53);
                let ge = push_bonded_atom(
                    &mut atoms,
                    h_donor,
                    ge_pos,
                    Element::Ge,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                spring_local_indices.push(ge);
                let sin_tet = (8.0_f64).sqrt() / 3.0;
                let cos_tet = 1.0 / 3.0;
                for leg_k in 0..3 {
                    let leg_ang = (leg_k as f64) * std::f64::consts::TAU / 3.0;
                    let u_gec =
                        DVec3::new(sin_tet * leg_ang.cos(), sin_tet * leg_ang.sin(), cos_tet);
                    let anc_pos = ge_pos + u_gec * 1.95;
                    let anc = push_bonded_atom(
                        &mut atoms,
                        ge,
                        anc_pos,
                        Element::C,
                        Hybridization::Sp3,
                        BondOrder::Single,
                        part_id,
                        next_uid,
                        AtomFlags::SURFACE,
                    );
                    spring_local_indices.push(anc);
                    let perp1 =
                        DVec3::new(-cos_tet * leg_ang.cos(), -cos_tet * leg_ang.sin(), sin_tet);
                    let perp2 = DVec3::new(-leg_ang.sin(), leg_ang.cos(), 0.0);
                    for k in 0..3 {
                        let ang =
                            (k as f64) * std::f64::consts::TAU / 3.0 + std::f64::consts::FRAC_PI_3;
                        let u_ch =
                            u_gec * cos_tet + (perp1 * ang.cos() + perp2 * ang.sin()) * sin_tet;
                        let _ = push_bonded_atom(
                            &mut atoms,
                            anc,
                            anc_pos + u_ch * 1.09,
                            Element::H,
                            Hybridization::Terminal,
                            BondOrder::Single,
                            part_id,
                            next_uid,
                            AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                        );
                    }
                }
                (
                    2.30,
                    1.50,
                    3.80,
                    "GeH3 weak hydrogen-donation passivation tooltip".to_string(),
                )
            } else {
                let hx = 0.90_f64;
                let dz = 0.80_f64;
                let p_left = push_bonded_atom(
                    &mut atoms,
                    h_donor,
                    DVec3::new(-hx, 0.0, dz),
                    Element::C,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                let p_right = push_bonded_atom(
                    &mut atoms,
                    h_donor,
                    DVec3::new(hx, 0.0, dz),
                    Element::C,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                let b1 = push_bonded_atom(
                    &mut atoms,
                    p_left,
                    DVec3::new(0.0, 0.88, dz + 0.84),
                    Element::C,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                atoms[b1].add_bond(p_right, BondOrder::Single);
                atoms[p_right].add_bond(b1, BondOrder::Single);
                let b2 = push_bonded_atom(
                    &mut atoms,
                    p_left,
                    DVec3::new(0.0, -0.88, dz + 0.84),
                    Element::C,
                    Hybridization::Sp3,
                    BondOrder::Single,
                    part_id,
                    next_uid,
                    AtomFlags::SURFACE,
                );
                atoms[b2].add_bond(p_right, BondOrder::Single);
                atoms[p_right].add_bond(b2, BondOrder::Single);
                spring_local_indices.extend_from_slice(&[p_left, p_right, b1, b2]);

                for (bridge_c, sign_y) in [(b1, 1.0_f64), (b2, -1.0_f64)] {
                    let _ = push_bonded_atom(
                        &mut atoms,
                        bridge_c,
                        DVec3::new(0.0, sign_y * 1.80, dz + 1.42),
                        Element::H,
                        Hybridization::Terminal,
                        BondOrder::Single,
                        part_id,
                        next_uid,
                        AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                    );
                    let _ = push_bonded_atom(
                        &mut atoms,
                        bridge_c,
                        DVec3::new(0.0, sign_y * 0.88, dz + 1.93),
                        Element::H,
                        Hybridization::Terminal,
                        BondOrder::Single,
                        part_id,
                        next_uid,
                        AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                    );
                }

                for (jaw, sign_x) in [(p_left, -1.0_f64), (p_right, 1.0_f64)] {
                    for sign_y in [-1.0_f64, 1.0_f64] {
                        let leg_pos = DVec3::new(sign_x * (hx + 1.05), sign_y * 0.82, dz + 0.72);
                        let leg = push_bonded_atom(
                            &mut atoms,
                            jaw,
                            leg_pos,
                            Element::C,
                            Hybridization::Sp3,
                            BondOrder::Single,
                            part_id,
                            next_uid,
                            AtomFlags::SURFACE,
                        );
                        spring_local_indices.push(leg);
                        for h_off in [
                            DVec3::new(sign_x * 0.88, sign_y * 0.40, 0.50),
                            DVec3::new(0.0, sign_y * 0.95, 0.50),
                            DVec3::new(0.0, 0.0, 1.09),
                        ] {
                            let _ = push_bonded_atom(
                                &mut atoms,
                                leg,
                                leg_pos + h_off,
                                Element::H,
                                Hybridization::Terminal,
                                BondOrder::Single,
                                part_id,
                                next_uid,
                                AtomFlags::PASSIVANT.with(AtomFlags::SURFACE),
                            );
                        }
                    }
                }
                (
                    1.92,
                    1.05,
                    4.60,
                    "Closed-shell bicyclic H-donation tooltip (REBO-2 compatible)".to_string(),
                )
            }
        }
    };

    // Orient tooltip local frame (X -> tangent_u, Z -> approach_dir) and place at site_center + standoff + lateral_offset.
    let basis_z = approach_dir.normalize_or(DVec3::Z);
    let basis_x =
        (tangent_u - basis_z * tangent_u.dot(basis_z)).normalize_or(arbitrary_perp(basis_z));
    let basis_y = basis_z.cross(basis_x).normalize_or(DVec3::Y);
    let world_origin = site_center + basis_z * standoff + lateral_offset;

    let mut roles = Vec::with_capacity(atoms.len());
    let mut origins = Vec::with_capacity(atoms.len());

    for (idx, atom) in atoms.iter_mut().enumerate() {
        let rel = atom.position();
        let world_p = world_origin + basis_x * rel.x + basis_y * rel.y + basis_z * rel.z;
        atom.pos = [world_p.x, world_p.y, world_p.z];

        if payload_local_indices.contains(&idx) {
            roles.push(SubboxRole::Active);
            origins.push(SubboxAtomOrigin::TooltipPayload);
        } else {
            origins.push(SubboxAtomOrigin::TooltipShank);
            if spring_local_indices.contains(&idx) {
                roles.push(SubboxRole::SpringCoupled);
            } else {
                roles.push(SubboxRole::Active);
            }
        }
    }

    Ok(BuiltTooltip {
        atoms,
        roles,
        origins,
        payload_local_indices,
        summary,
        recommended_approach_angstrom: approach_d,
        recommended_retract_angstrom: retract_d,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_bonded_atom(
    atoms: &mut Vec<Atom>,
    parent: usize,
    pos: DVec3,
    element: Element,
    hybridization: Hybridization,
    order: BondOrder,
    part_id: u16,
    next_uid: &mut u32,
    flags: AtomFlags,
) -> usize {
    let idx = atoms.len();
    let mut atom = Atom::new(
        [pos.x, pos.y, pos.z],
        element,
        hybridization,
        part_id,
        *next_uid,
    );
    *next_uid = next_uid.wrapping_add(1);
    atom.flags = flags;
    atom.add_bond(parent, order);
    atoms.push(atom);
    if let Some(p) = atoms.get_mut(parent) {
        p.add_bond(idx, order);
    }
    idx
}

fn macro_surface_normal(parent: &Assembly, resolved: &ResolvedSiteTarget) -> DVec3 {
    let positions = parent.posed_positions();
    // Estimate the true macroscopic surface normal from the inverse-distance-weighted centroid
    // of surrounding heavy atoms within 5.5 Å, eliminating single-bond or dimer-partner tilt bias.
    let mut avg = DVec3::ZERO;
    for (atom, &pos) in parent.atoms.iter().zip(positions.iter()) {
        if atom.part_id != resolved.workpiece_part_id || atom.element == Element::H {
            continue;
        }
        let d_vec = resolved.site_center - pos;
        let d2 = d_vec.length_squared();
        if d2 > 0.25 && d2 <= 5.5 * 5.5 {
            avg += d_vec / d2;
        }
    }
    let n = avg.normalize_or(resolved.outward_normal);
    // Snap near-cardinal crystal faces cleanly so the hexapod drives along its stiffest axis.
    if n.z > 0.90 {
        DVec3::Z
    } else if n.z < -0.90 {
        -DVec3::Z
    } else if n.x > 0.90 {
        DVec3::X
    } else if n.x < -0.90 {
        -DVec3::X
    } else if n.y > 0.90 {
        DVec3::Y
    } else if n.y < -0.90 {
        -DVec3::Y
    } else {
        n
    }
}

fn arbitrary_perp(axis: DVec3) -> DVec3 {
    let ref_v = if axis.x.abs() < 0.85 {
        DVec3::X
    } else {
        DVec3::Y
    };
    axis.cross(ref_v).normalize_or(DVec3::X)
}

/// Deterministic ~1-sigma Boltzmann Gaussian draw `(gx, gy)` from `(seed, salt)` via SplitMix64 + Box-Muller.
fn deterministic_unit_offset(seed: u64, salt: usize) -> (f64, f64) {
    let mut state = seed ^ (salt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let u1 = next_u01().clamp(1e-9, 1.0 - 1e-9);
    let u2 = next_u01();
    let r = (-2.0 * u1.ln()).sqrt().clamp(0.85, 1.65);
    let theta = std::f64::consts::TAU * u2;
    (r * theta.cos(), r * theta.sin())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use eutactic_core::{
        BuildBudget, ConcavePolicy, CrystalFrame, DrcConfig, MechanosyntheticVerdict, Motif,
        Passivant, PassivationOptions, VolumeExpr, find_diamond_100_dimer_sites, infer_part_bonds,
        materialize_crystal, passivate_part, run_drc,
    };

    fn prune_stubs(atoms: &mut Vec<Atom>, part_id: u16, min_bonds: usize) {
        for _ in 0..4 {
            for a in atoms.iter_mut() {
                a.bonds.clear();
            }
            infer_part_bonds(atoms, part_id);
            let before = atoms.len();
            atoms.retain(|a| a.bond_count() >= min_bonds);
            if atoms.len() == before {
                break;
            }
        }
        for a in atoms.iter_mut() {
            a.bonds.clear();
        }
    }

    fn build_diamond_100_2x1_seed_for_test() -> Assembly {
        let mut asm = Assembly::new("Diamond (100) 2x1 Seed");
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        // 16 x 16 x 7.2 Å slab with clean (100) 2x1 dimer rows on +Z face and pinned base.
        let vol = VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.6), DVec3::new(7.6, 7.6, 3.2));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("crystal");
        let mut next_id = u32::try_from(atoms.len() + 1).expect("id");
        prune_stubs(&mut atoms, 0, 2);
        infer_part_bonds(&mut atoms, 0);
        let pass_opts = PassivationOptions {
            reconstruct_100_dimers: true,
            dimer_axis: DVec3::new(1.0, 1.0, 0.0).normalize(),
            concave_policy: ConcavePolicy::FillWith(Element::C),
            default_passivant: Passivant::Hydrogen,
            ..PassivationOptions::default()
        };
        let _ = passivate_part(&mut atoms, 0, &pass_opts, &mut next_id, &budget).expect("pass");
        let min_z = atoms.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
        for a in &mut atoms {
            if a.pos[2] <= min_z + 2.6 {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
        }
        asm.parts.push(PartMeta {
            id: 0,
            name: "Diamond (100) 2×1 Seed".to_string(),
            material_summary: "H-passivated (100) 2×1 dimer-row crystal".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;
        asm.next_stable_id = next_id;
        // Relax the seed crystal to equilibrium so (100) 2×1 dimers and surface C-H bonds sit at
        // true physical geometry prior to reactive mechanosynthesis strokes.
        let topo = crate::ForceFieldTopology::from_assembly(&asm, &[]);
        let posed = asm.posed_positions();
        let rel = crate::relax_fire_cpu(
            &topo,
            &posed,
            &crate::FireConfig {
                max_steps: 200,
                force_tol_ev_a: 0.02,
                ..crate::FireConfig::default()
            },
        );
        for (a, p) in asm.atoms.iter_mut().zip(rel.positions.iter()) {
            a.pos = [p.x, p.y, p.z];
        }
        asm
    }

    #[test]
    fn diamond_100_seed_has_central_dimer_and_zero_drc_errors() {
        let seed = build_diamond_100_2x1_seed_for_test();
        let drc = run_drc(&seed, &DrcConfig::default());
        assert_eq!(drc.error_count, 0, "seed DRC errors: {:?}", drc.findings);
        let dimers = find_diamond_100_dimer_sites(&seed);
        assert!(
            !dimers.is_empty(),
            "expected reconstructed (100) 2x1 dimers on top surface"
        );
        let central = dimers[0];
        assert!(central.hydrogen_a.is_some() && central.hydrogen_b.is_some());
    }

    #[test]
    fn live_lammps_multi_step_diamond_100_growth_and_stiffness_failure_gate() {
        if crate::discover_local_lammps_binary().is_none()
            || crate::discover_lammps_potential_dir().is_none()
        {
            eprintln!("Skipping live LAMMPS M10 test: lmp_serial or CH.airebo unavailable.");
            return;
        }

        let mut seed = build_diamond_100_2x1_seed_for_test();
        let mut rack = TooltipRack::new_loaded();
        let tmp_root = std::env::temp_dir().join("eutactic_m10_live_test");
        let _ = std::fs::remove_dir_all(&tmp_root);

        let dimers = eutactic_core::find_diamond_100_epitaxial_pairs(&seed);
        assert!(
            !dimers.is_empty(),
            "expected epitaxial adjacent dimer-row growth pairs on diamond (100) 2x1 seed"
        );
        let target_dimer = dimers[0];
        let c_a_stable = seed.atoms[target_dimer.carbon_a].stable_id;
        let c_b_stable = seed.atoms[target_dimer.carbon_b].stable_id;
        let h_a = target_dimer.hydrogen_a.expect("H_a");

        // 0. Degraded-stiffness honesty gate: drop arm stiffness so 300 K jitter exceeds capture funnel!
        let degraded_cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::LammpsAirebo,
            use_heteroatomic_ge_tips: false,
            stiffness_scale: 0.002,
            ..MechanosynthConfig::default()
        };
        let sigmas = degraded_cfg.thermal_sigma_xyz_pm();
        assert!(
            sigmas[0] > 150.0,
            "degraded arm should exhibit >1.5 Å lateral jitter, got {:.1} pm",
            sigmas[0]
        );
        let degraded_run = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &degraded_cfg,
            &tmp_root.join("step0_degraded"),
        )
        .expect("degraded lammps run");
        assert!(
            !degraded_run.outcome.verdict.is_success(),
            "degraded compliant arm (σ_x={:.1} pm, offset={:.2} Å) unexpectedly succeeded: {:?}",
            sigmas[0],
            degraded_run.plan.sampled_offset_angstrom.length(),
            degraded_run.outcome
        );

        let nominal_cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::LammpsAirebo,
            use_heteroatomic_ge_tips: false,
            ..MechanosynthConfig::default()
        };

        // Step 1: H-Abstraction #1 on dimer carbon A
        let step1 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &nominal_cfg,
            &tmp_root.join("step1_h_abs_a"),
        )
        .expect("step1");
        assert_eq!(
            step1.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded,
            "step1 failed: {:?}",
            step1.outcome
        );
        let c1 = step1
            .commit_to_assembly(&mut seed, &mut rack)
            .expect("commit1");
        assert_eq!(c1.atoms_removed, 1);
        assert!(!rack.is_loaded(TooltipKind::HAbstraction));
        rack.recharge(TooltipKind::HAbstraction);

        // Step 2: H-Abstraction #2 on dimer carbon B
        let c_b_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_b_stable)
            .expect("c_b");
        let step2 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen {
                target_atom: c_b_idx,
            },
            &nominal_cfg,
            &tmp_root.join("step2_h_abs_b"),
        )
        .expect("step2");
        assert_eq!(
            step2.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded,
            "step2 failed: {:?}",
            step2.outcome
        );
        let c2 = step2
            .commit_to_assembly(&mut seed, &mut rack)
            .expect("commit2");
        assert_eq!(c2.atoms_removed, 1);
        rack.recharge(TooltipKind::HAbstraction);

        // Step 3: C2 Dimer Deposition across bare diradical dimer (c_a, c_b)
        let c_a_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_a_stable)
            .expect("c_a");
        let c_b_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_b_stable)
            .expect("c_b");
        let pre_dimer_count = seed.atoms.len();
        let step3 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::DepositDimer {
                site_a: c_a_idx,
                site_b: c_b_idx,
            },
            &nominal_cfg,
            &tmp_root.join("step3_c2_deposit"),
        )
        .expect("step3");
        assert_eq!(
            step3.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded,
            "step3 failed: {:?}",
            step3.outcome
        );
        let c3 = step3
            .commit_to_assembly(&mut seed, &mut rack)
            .expect("commit3");
        assert_eq!(c3.atoms_added, 2);
        let new_c1_stable = seed.atoms[pre_dimer_count].stable_id;
        let new_c2_stable = seed.atoms[pre_dimer_count + 1].stable_id;

        // Step 4a & 4b: H-Donation Passivation on both newly deposited dimer carbons
        for (k, &target_sid) in [new_c1_stable, new_c2_stable].iter().enumerate() {
            let target_idx = seed
                .atoms
                .iter()
                .position(|a| a.stable_id == target_sid)
                .expect("new dimer C");
            let step4 = execute_mechanosynthetic_stroke(
                &seed,
                MechanosyntheticOp::DonateHydrogen {
                    target_atom: target_idx,
                },
                &nominal_cfg,
                &tmp_root.join(format!("step4_h_donate_{k}")),
            )
            .expect("step4");
            assert_eq!(
                step4.outcome.verdict,
                MechanosyntheticVerdict::TransferSucceeded,
                "step4.{k} failed: {:?}",
                step4.outcome
            );
            let c4 = step4
                .commit_to_assembly(&mut seed, &mut rack)
                .expect("commit4");
            assert_eq!(c4.atoms_added, 1);
            rack.recharge(TooltipKind::HDonation);
        }

        // Final verification gate: grown diamond (100) layer has 0 DRC errors!
        let final_drc = run_drc(&seed, &DrcConfig::default());
        assert_eq!(
            final_drc.error_count, 0,
            "grown diamond layer has DRC errors: {:?}",
            final_drc.findings
        );
        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[cfg(feature = "bundled-reactive-mechanosynth")]
    #[test]
    fn offline_neural_5_stroke_ge_diamond_100_growth_and_degraded_stiffness_gate() {
        let mut seed = build_diamond_100_2x1_seed_for_test();
        let mut rack = TooltipRack::new_loaded();
        let tmp_root = std::env::temp_dir().join("eutactic_m10_offline_neural_test");

        let dimers = eutactic_core::find_diamond_100_epitaxial_pairs(&seed);
        assert!(!dimers.is_empty());
        let target_dimer = dimers[0];
        let c_a_stable = seed.atoms[target_dimer.carbon_a].stable_id;
        let c_b_stable = seed.atoms[target_dimer.carbon_b].stable_id;
        let h_a = target_dimer.hydrogen_a.expect("H_a");

        // 0. Degraded-stiffness honesty gate: 0.002x arm must honestly fail.
        let degraded_cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::NeuralMechanosynth,
            use_heteroatomic_ge_tips: true,
            stiffness_scale: 0.002,
            ..MechanosynthConfig::default()
        };
        let degraded = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &degraded_cfg,
            &tmp_root,
        )
        .expect("degraded neural run");
        assert!(
            !degraded.outcome.verdict.is_success(),
            "degraded arm unexpectedly succeeded: {:?}",
            degraded.outcome
        );

        let nominal_cfg = MechanosynthConfig {
            backend: ReactiveBackendKind::NeuralMechanosynth,
            use_heteroatomic_ge_tips: true,
            stiffness_scale: 1.0,
            ..MechanosynthConfig::default()
        };

        // Step 1: H-Abstraction A
        let s1 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen { target_atom: h_a },
            &nominal_cfg,
            &tmp_root,
        )
        .expect("step1");
        assert_eq!(
            s1.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded
        );
        s1.commit_to_assembly(&mut seed, &mut rack)
            .expect("commit1");
        rack.recharge(TooltipKind::HAbstraction);

        // Step 2: H-Abstraction B
        let cb_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_b_stable)
            .expect("c_b");
        let s2 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::AbstractHydrogen {
                target_atom: cb_idx,
            },
            &nominal_cfg,
            &tmp_root,
        )
        .expect("step2");
        assert_eq!(
            s2.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded
        );
        s2.commit_to_assembly(&mut seed, &mut rack)
            .expect("commit2");
        rack.recharge(TooltipKind::HAbstraction);

        // Step 3: Real Germanium DCB6Ge C2 dimer deposition
        let ca_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_a_stable)
            .expect("c_a");
        let cb_idx = seed
            .atoms
            .iter()
            .position(|a| a.stable_id == c_b_stable)
            .expect("c_b");
        let pre_n = seed.atoms.len();
        let s3 = execute_mechanosynthetic_stroke(
            &seed,
            MechanosyntheticOp::DepositDimer {
                site_a: ca_idx,
                site_b: cb_idx,
            },
            &nominal_cfg,
            &tmp_root,
        )
        .expect("step3");
        assert_eq!(
            s3.outcome.verdict,
            MechanosyntheticVerdict::TransferSucceeded
        );
        s3.commit_to_assembly(&mut seed, &mut rack)
            .expect("commit3");
        let new_c1 = seed.atoms[pre_n].stable_id;
        let new_c2 = seed.atoms[pre_n + 1].stable_id;

        // Steps 4a & 4b: Real Germanium GeH3 H-donation passivation
        for sid in [new_c1, new_c2] {
            let idx = seed
                .atoms
                .iter()
                .position(|a| a.stable_id == sid)
                .expect("new C");
            let s4 = execute_mechanosynthetic_stroke(
                &seed,
                MechanosyntheticOp::DonateHydrogen { target_atom: idx },
                &nominal_cfg,
                &tmp_root,
            )
            .expect("step4");
            assert_eq!(
                s4.outcome.verdict,
                MechanosyntheticVerdict::TransferSucceeded
            );
            s4.commit_to_assembly(&mut seed, &mut rack)
                .expect("commit4");
            rack.recharge(TooltipKind::HDonation);
        }

        let final_drc = run_drc(&seed, &DrcConfig::default());
        assert_eq!(
            final_drc.error_count, 0,
            "grown diamond layer has DRC errors: {:?}",
            final_drc.findings
        );
    }
}

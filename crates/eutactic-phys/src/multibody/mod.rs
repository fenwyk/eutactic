//! M11 Reduced-Order Coupled BAOAB Multibody Machine Co-Simulator.
//!
//! Integrates arbitrary multi-part nanomechanical assemblies (planetary diamondoid gearboxes,
//! rotary sorting mills, 6-DOF Stewart workstations with feedstock carousels, compliant flexures,
//! and helical/prismatic mechanisms) at real mechanical timescales (`ps–ns`) while maintaining:
//!
//! - Exact atomistic rigid-body inertias (`mass`, center of mass, and `I_axis` computed directly
//!   from real `Assembly` atomic positions & element masses).
//! - Direct parameterization from `eutactic pmf` (corrugation barrier amplitude & harmonics),
//!   `eutactic stiffness` (radial/axial/flexure compliance & 300 K thermal jitter), and
//!   `measure_phonon_drag_ringdown` (viscous phonon drag).
//! - Symmetric **BAOAB** Langevin splitting reducing identically to symplectic velocity-Verlet in
//!   the conservative NVE limit (`T = 0`, zero drag), with exact **First-Law energy accounting**
//!   (`ΔE_mech = W_drive − Q_bath − Q_mesh`, conservative residual `< 1e-3`).
//! - Zero-CPU-vertex-rewrite per-part `Mat4` GPU transforms (`compute_part_transforms_f32`) for
//!   live `>= 60 fps` rendering of `10⁵–10⁶`-atom machines in `eutactic-app`.

use std::f64::consts::TAU;

use eutactic_core::{
    Assembly, DrcConfig, KinematicMate, RigidTransform, SweptDrcReport, SweptPartTransformFrame,
    SweptPoseSource, run_swept_drc,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::atomic_contact::{AtomicContactEngine, AtomicContactPotentialKind, PartSpatialState};
use crate::delta_mlp::TwoScaleDeltaPotential;
use crate::fluid::{FluidEngine, FluidSiteRender, FluidTelemetry};
use crate::stewart_ik::{BOLTZMANN_J_PER_K, StewartPose, solve_stewart_mechanics};
use crate::stiffness::ComplianceCalibrationSource;

mod audit;
mod drives;
mod integrator;
mod joints;
mod spec;
#[cfg(test)]
mod tests;

pub use audit::{
    GEAR_MESH_CONTACT_DIST_A, GearMeshContactAudit, GearMeshContactProfile, GearMeshContactStatus,
    audit_gear_mesh_contacts,
};
pub(crate) use audit::{RevoluteAxisRef, scan_rotational_mesh_contact};
pub use joints::{PartInertia, compute_part_inertias, rigid_to_mat4_f32};
pub use spec::{
    FlexureCalibrationSummary, JointDriveKind, MachineDriveSpec, MachineJointSpec,
    MachinePhysicsMode, MachineSpec, StewartWorkstationBinding, calibrate_machine_compliance,
    enable_modal_elasticity,
};

use joints::{
    DofRuntime, FastRng, FreeBodyState, ModalRuntime, compose_rigid, local_joint_transform,
};

/// Ångström to meter conversion (`1 Å = 10⁻¹⁰ m`).
pub const ANGSTROM_TO_M: f64 = 1.0e-10;

/// Electron-volt to Joule conversion (`1 eV = 1.602176634×10⁻¹⁹ J`).
pub const EV_TO_J: f64 = 1.602_176_634e-19;

/// Milli-electron-volt to Joule conversion (`1 meV = 1.602176634×10⁻²² J`).
pub const MEV_TO_J: f64 = 1.602_176_634e-22;

/// Femtosecond to second conversion (`1 fs = 10⁻¹⁵ s`).
pub const FS_TO_S: f64 = 1.0e-15;

/// Nanonewton-nanometer to SI `N·m` (`1 nN·nm = 10⁻¹⁸ N·m`).
pub const NN_NM_TO_NM: f64 = 1.0e-18;

/// Errors returned while constructing or stepping a [`MultibodySimulation`].
#[derive(Debug, Error)]
pub enum MultibodyError {
    /// A joint referenced a part or parent joint index out of bounds.
    #[error("Invalid multibody topology: {0}")]
    InvalidTopology(String),
    /// A drive or constraint referenced an invalid joint index.
    #[error("Invalid multibody drive or constraint: {0}")]
    InvalidReference(String),
    /// Non-finite state or invalid timestep encountered during integration.
    #[error("Multibody integration error: {0}")]
    Numerical(String),
}

/// Live telemetry snapshot for a single primary machine joint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointTelemetry {
    /// Joint index in [`MachineSpec::joints`].
    pub joint_index: usize,
    /// Plain-language joint name.
    pub name: String,
    /// Controlled part ID.
    pub part_id: u16,
    /// Whether coordinate is angular (`rad`) vs linear (`m`).
    pub is_rotational: bool,
    /// Current generalized position (`rad` or `m`).
    pub position_si: f64,
    /// Current generalized velocity (`rad/s` or `m/s`).
    pub velocity_si: f64,
    /// Rotational speed in `GHz` (`|v| / 2π / 1e9`) for rotational joints, else `0.0`.
    pub speed_ghz: f64,
    /// Current total generalized effort (`N·m` or `N`).
    pub effort_si: f64,
    /// Effective inertia (`kg·m²` or `kg`).
    pub inertia_si: f64,
    /// Equilibrium 300 K thermal compliance jitter in picometers (`pm`), from `sqrt(k_B T / k)`.
    pub equilibrium_jitter_pm: f64,
    /// `true` when this body is integrated as an unconstrained 6-DOF [`MachineJointSpec::FreeRigidBody`].
    #[serde(default)]
    pub is_free_6dof: bool,
    /// Instantaneous perpendicular radial runout (`pm`) from the nominal reference axis (`FreeRigidBody`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial_runout_pm: Option<f64>,
    /// Instantaneous signed axial play (`pm`) along the nominal reference axis (`FreeRigidBody`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axial_play_pm: Option<f64>,
    /// Instantaneous shaft tilt angle (`deg`) between live and rest reference axes (`FreeRigidBody`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shaft_tilt_deg: Option<f64>,
    /// Compliance calibration provenance for [`MachineJointSpec::CompliantFlexure`] joints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compliance_source: Option<ComplianceCalibrationSource>,
    /// `true` when an active drive is pinned/stalled against inter-part atomic Pauli contact.
    #[serde(default)]
    pub is_stalled: bool,
}

/// Live global thermodynamic, First-Law, and mechanical telemetry for a [`MultibodySimulation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultibodyTelemetry {
    /// Total integrated steps.
    pub step_count: u64,
    /// Total elapsed mechanical simulation time in picoseconds (`ps`).
    pub time_ps: f64,
    /// Active bath temperature in Kelvin.
    pub temperature_k: f64,
    /// Total kinetic energy in `eV`.
    pub kinetic_ev: f64,
    /// Total conservative potential energy in `eV` (PMF + gear meshes + flexures + hard stops).
    pub potential_ev: f64,
    /// Total mechanical energy (`K + U`) in `eV`.
    pub total_mechanical_ev: f64,
    /// Cumulative external drive work injected into the machine in `eV`.
    pub drive_work_ev: f64,
    /// Cumulative heat absorbed by the Langevin phonon bath in `eV`.
    pub bath_heat_ev: f64,
    /// Cumulative heat dissipated in viscous gear-mesh damping in `eV`.
    pub mesh_damping_heat_ev: f64,
    /// Normalized First-Law energy conservation residual:
    /// `|(E_mech(t) - E_mech(0)) - (W_drive - Q_bath - Q_mesh)| / E_scale`.
    /// Must stay `< 1e-3` in the conservative limit and well-resolved driven trajectories.
    pub first_law_residual: f64,
    /// Instantaneous equipartition temperature (`2 K / (N_dof k_B)`) in Kelvin.
    pub instantaneous_temp_k: f64,
    /// RMS transverse thermal compliance jitter across active bearings/struts in picometers (`pm`).
    pub rms_thermal_jitter_pm: f64,
    /// Instantaneous Stewart end-effector tip jitter in picometers (`pm`) when bound.
    pub stewart_tip_jitter_pm: Option<f64>,
    /// Active inter-part physics coupling mode (`AtomicContact` vs `IdealizedKinematic`).
    pub physics_mode: MachinePhysicsMode,
    /// `true` when at least one part runs unconstrained via 6-DOF symplectic quaternion BAOAB.
    #[serde(default)]
    pub has_free_6dof: bool,
    /// `true` when at least one part carries covalent modal elasticity (`modal_parts`).
    #[serde(default)]
    pub has_modal_elasticity: bool,
    /// Peak instantaneous covalent modal deflection across all elastic sub-parts (`pm`).
    #[serde(default)]
    pub peak_modal_deflection_pm: f64,
    /// Total instantaneous covalent elastic modal strain energy (`eV`).
    #[serde(default)]
    pub modal_strain_ev: f64,
    /// Number of `CompliantFlexure` joints calibrated from real atomic coordinates.
    #[serde(default)]
    pub calibrated_flexure_count: usize,
    /// Number of `CompliantFlexure` joints still using unverified hand-typed stiffness constants.
    #[serde(default)]
    pub unverified_flexure_count: usize,
    /// Number of active explicit working-fluid / feedstock molecules (`0` if dry machine).
    #[serde(default)]
    pub fluid_molecule_count: usize,
    /// Smoothed live working-fluid chamber virial pressure (`MPa`).
    #[serde(default)]
    pub fluid_pressure_mpa: f64,
    /// Exhaust port molecular throughput (`molecules / ns`).
    #[serde(default)]
    pub fluid_throughput_mol_per_ns: f64,
    /// Net working-fluid molecules transported across declared exhaust ports.
    #[serde(default)]
    pub fluid_ejected_count: i64,
    /// Resolved inter-part pair potential active inside `AtomicContactEngine`
    /// (`AireboChDelta`, `Orb3D3HeteroDelta`, `CustomDelta`, or `UffWolf`).
    pub contact_potential_kind: AtomicContactPotentialKind,
    /// Number of inter-part surface atom pairs currently in active repulsive Pauli contact.
    pub active_contact_pairs: usize,
    /// Closest live inter-part surface atom distance (`Å`), if any pair is within cutoff.
    pub min_contact_dist_a: Option<f64>,
    /// Peak per-part resultant atomic contact force (`nN`).
    pub peak_contact_force_nn: f64,
    /// `true` when the assembly started with severe inter-part atomic interpenetration
    /// (`min_d < 1.60 Å`, closer than a covalent bond — physically welded/seized).
    #[serde(default)]
    pub initial_severe_overlap: bool,
    /// Closest inter-part surface atom distance observed at `t = 0` (`Å`), if within cutoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_min_contact_dist_a: Option<f64>,
    /// Per-joint live telemetry.
    pub joints: Vec<JointTelemetry>,
}

impl MultibodyTelemetry {
    /// Explicit plain-language physics fidelity tier badge string per the `eutactic` Trust Contract.
    #[must_use]
    pub const fn fidelity_tier_label(&self) -> &'static str {
        let has_fluid = self.fluid_molecule_count > 0;
        let has_extra = self.has_modal_elasticity || has_fluid;
        match self.physics_mode {
            MachinePhysicsMode::IdealizedKinematic => "Idealized Kinematic",
            MachinePhysicsMode::AtomicContact => match (
                self.has_free_6dof,
                has_extra,
                self.has_modal_elasticity,
                has_fluid,
                self.contact_potential_kind,
            ) {
                (true, true, true, true, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (6-DOF + Modal/Fluid · AIREBO Δ-NN)"
                }
                (true, true, true, true, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (6-DOF + Modal/Fluid · ORB3-D3 Δ-NN)"
                }
                (true, true, true, true, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (6-DOF + Modal/Fluid · Custom Δ-NN)"
                }
                (true, true, true, true, _) => "Atomic Contact (6-DOF + Modal/Fluid · UFF+Wolf)",
                (true, true, false, true, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (6-DOF + Fluid · AIREBO Δ-NN)"
                }
                (true, true, false, true, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (6-DOF + Fluid · ORB3-D3 Δ-NN)"
                }
                (true, true, false, true, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (6-DOF + Fluid · Custom Δ-NN)"
                }
                (true, true, false, true, _) => "Atomic Contact (6-DOF + Fluid · UFF+Wolf)",
                (false, true, false, true, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (1-DOF + Fluid · AIREBO Δ-NN)"
                }
                (false, true, false, true, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (1-DOF + Fluid · ORB3-D3 Δ-NN)"
                }
                (false, true, false, true, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (1-DOF + Fluid · Custom Δ-NN)"
                }
                (false, true, false, true, _) => "Atomic Contact (1-DOF + Fluid · UFF+Wolf)",
                (false, true, true, true, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (1-DOF + Modal/Fluid · AIREBO Δ-NN)"
                }
                (false, true, true, true, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (1-DOF + Modal/Fluid · ORB3-D3 Δ-NN)"
                }
                (false, true, true, true, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (1-DOF + Modal/Fluid · Custom Δ-NN)"
                }
                (false, true, true, true, _) => "Atomic Contact (1-DOF + Modal/Fluid · UFF+Wolf)",
                (true, true, true, false, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (6-DOF + Modal · AIREBO Δ-NN)"
                }
                (true, true, true, false, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (6-DOF + Modal · ORB3-D3 Δ-NN)"
                }
                (true, true, true, false, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (6-DOF + Modal · Custom Δ-NN)"
                }
                (true, true, true, false, _) => "Atomic Contact (6-DOF + Modal · UFF+Wolf)",
                (false, true, true, false, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (1-DOF + Modal · AIREBO Δ-NN)"
                }
                (false, true, true, false, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (1-DOF + Modal · ORB3-D3 Δ-NN)"
                }
                (false, true, true, false, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (1-DOF + Modal · Custom Δ-NN)"
                }
                (false, true, true, false, _) => "Atomic Contact (1-DOF + Modal · UFF+Wolf)",
                (true, false, _, _, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (Free 6-DOF · AIREBO Δ-NN)"
                }
                (true, false, _, _, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (Free 6-DOF · ORB3-D3 Δ-NN)"
                }
                (true, false, _, _, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (Free 6-DOF · Custom Δ-NN)"
                }
                (true, false, _, _, _) => "Atomic Contact (Free 6-DOF · UFF+Wolf)",
                (false, false, _, _, AtomicContactPotentialKind::AireboChDelta) => {
                    "Atomic Contact (1-DOF · AIREBO Δ-NN)"
                }
                (false, false, _, _, AtomicContactPotentialKind::Orb3D3HeteroDelta) => {
                    "Atomic Contact (1-DOF · ORB3-D3 Δ-NN)"
                }
                (false, false, _, _, AtomicContactPotentialKind::CustomDelta) => {
                    "Atomic Contact (1-DOF · Custom Δ-NN)"
                }
                (false, false, _, _, _) => "Atomic Contact (1-DOF · UFF+Wolf)",
                (_, true, false, false, _) => "Atomic Contact (1-DOF · UFF+Wolf)",
            },
        }
    }
}

/// Stateful coupled BAOAB multibody simulator with exact First-Law energy tracking and
/// zero-CPU-rewrite per-part GPU `Mat4` output.
#[derive(Debug, Clone)]
pub struct MultibodySimulation {
    /// Active machine specification.
    pub spec: MachineSpec,
    /// Exact per-part atomistic inertias computed from the source [`Assembly`].
    pub part_inertias: Vec<PartInertia>,
    /// Number of parts in the source assembly.
    pub num_parts: usize,
    /// Primary 1-DOF metadata.
    dofs: Vec<DofRuntime>,
    /// Map from `spec.joints` index -> index in `dofs` (`None` for constraints or 6-DOF bodies).
    joint_to_dof: Vec<Option<usize>>,
    /// Unconstrained 6-DOF rigid bodies (`MachineJointSpec::FreeRigidBody`).
    free_bodies: Vec<FreeBodyState>,
    /// Map from `spec.joints` index -> index in `free_bodies`.
    joint_to_free: Vec<Option<usize>>,
    /// Map from `part_id` -> index in `free_bodies`.
    part_to_free: Vec<Option<usize>>,
    /// Reduced-order covalent elastic modal oscillators attached to deformable sub-parts.
    modal_parts: Vec<ModalRuntime>,
    /// Map from `part_id` -> index in `modal_parts`.
    part_to_modal: Vec<Option<usize>>,
    /// Current generalized coordinates (`rad` or `m`).
    q: Vec<f64>,
    /// Current generalized momenta (`kg·m²·rad/s` or `kg·m/s`).
    p: Vec<f64>,
    /// Cached conservative generalized forces for joints + short-range shell (`N·m` or `N`).
    f_cons: Vec<f64>,
    /// Cached conservative generalized forces for the r-RESPA long-range shell (`N·m` or `N`).
    f_long: Vec<f64>,
    /// Cached drive generalized forces (`N·m` or `N`).
    f_drive: Vec<f64>,
    /// Cached relative mesh-damping forces (`N·m` or `N`).
    f_mesh_damp: Vec<f64>,
    /// Cached joint + short-range conservative potential energy (`J`).
    u_short_j: f64,
    /// Cached r-RESPA long-range conservative potential energy (`J`).
    u_long_j: f64,
    /// Cached total conservative potential energy (`u_short_j + u_long_j`, `J`).
    potential_j: f64,
    /// Initial total mechanical energy (`J`) at `t = 0`.
    initial_mech_j: f64,
    /// Running maximum energy magnitude (`J`) for stable residual normalization.
    energy_scale_j: f64,
    /// Cumulative drive work injected (`J`).
    drive_work_j: f64,
    /// Cumulative heat transferred to the Langevin bath (`J`).
    bath_heat_j: f64,
    /// Cumulative heat dissipated by viscous mesh damping (`J`).
    mesh_damping_heat_j: f64,
    /// Total integrated steps.
    step_count: u64,
    /// Total elapsed mechanical time (`s`).
    time_s: f64,
    /// Deterministic PRNG.
    rng: FastRng,
    /// Global drive torque / effort multiplier (`1.0` default; live slider in UI).
    pub drive_scale: f64,
    /// Cached live Stewart end-effector pose (when `stewart_binding` is active).
    stewart_pose: StewartPose,
    /// Cached Stewart 300 K tip jitter (`pm`).
    stewart_tip_jitter_pm: Option<f64>,
    /// Precomputed real-time surface-atom contact engine for `MachinePhysicsMode::AtomicContact`.
    atomic_contact: AtomicContactEngine,
    /// Explicit 6-DOF working-fluid & feedstock molecule engine (empty/zero-cost for dry machines).
    fluid: FluidEngine,
    /// Precomputed ancestor DOF chains (`[root_dof, ..., leaf_dof]`) for every part `0..num_parts`.
    part_chain: Vec<Vec<usize>>,
    /// Reusable per-part world spatial states (zero per-step allocations).
    part_states: Vec<PartSpatialState>,
    /// Reusable per-joint parent world transforms.
    joint_parent_tf: Vec<RigidTransform>,
    /// Reusable per-joint composed world transforms.
    joint_world_tf: Vec<Option<RigidTransform>>,
    /// Reusable macro-step long-range DOF force scratch (`F_long(q_0)` for trapezoidal closure).
    f_long_prev: Vec<f64>,
    /// Reusable macro-step long-range 6-DOF wrench scratch (`(F_long, tau_long)` at `q_0`).
    fb_long_prev: Vec<(DVec3, DVec3)>,
    /// Reusable macro-step long-range modal force scratch (`q_long(q_0)`).
    mp_long_prev: Vec<[f64; crate::stiffness::MAX_MODAL_MODES]>,
    /// Deferred force-refresh flag set by `sync_from_assembly_mates` so interactive slider
    /// scrubbing stays `< 5 µs` per tick and flushes cleanly when stepping resumes.
    forces_dirty: bool,
    /// Fixed at construction when the initial assembly starts in severe Pauli overlap
    /// (`min_d < 2.25 Å`), capping micro-substeps to `<= 2.5 fs` without mid-trajectory switching.
    initial_near_overlap: bool,
    /// Fixed at construction when the initial assembly starts deeply interpenetrating
    /// (`min_d < 1.85 Å`, or heavy bulk overlap `>= 500` repulsive pairs with `U >= 50 eV`),
    /// capping micro-substeps to `<= 1.0 fs`.
    initial_severe_overlap: bool,
    /// Closest inter-part surface atom distance at `t = 0` (`Å`) for preflight seizure diagnostics.
    initial_min_contact_dist_a: Option<f64>,
    /// Low-pass signed velocity EMA (`rad/s` or `m/s`) per 1-DOF joint for flicker-free stall
    /// detection (zeroes out symmetric high-frequency micro-vibration inside a jammed pocket).
    dof_vel_ema: Vec<f64>,
    /// Low-pass signed axial velocity EMA per 6-DOF free rigid body.
    free_vel_ema: Vec<f64>,
}

impl MultibodySimulation {
    /// Builds and initializes a coupled multibody simulator directly from an [`Assembly`] and
    /// [`MachineSpec`], validating topology, computing exact atomistic inertias, and
    /// auto-selecting the matching bundled Δ-NN inter-part pair table (`AIREBO C/H` or
    /// `ORB3-D3 Hetero-9 v2`) or `UFF + Wolf/DSF` polar electrostatics.
    pub fn new(assembly: &Assembly, spec: MachineSpec) -> Result<Self, MultibodyError> {
        Self::new_with_delta(assembly, spec, None)
    }

    /// Builds and initializes a coupled multibody simulator with an optional custom loaded
    /// [`TwoScaleDeltaPotential`] whose `inter_pair` radial residual feeds `AtomicContactEngine`.
    pub fn new_with_delta(
        assembly: &Assembly,
        spec: MachineSpec,
        custom_delta: Option<&TwoScaleDeltaPotential>,
    ) -> Result<Self, MultibodyError> {
        Self::new_with_potential(
            assembly,
            spec,
            AtomicContactPotentialKind::AutoDelta,
            custom_delta,
        )
    }

    /// Builds and initializes a coupled multibody simulator with an explicit inter-part
    /// [`AtomicContactPotentialKind`] and optional custom [`TwoScaleDeltaPotential`].
    pub fn new_with_potential(
        assembly: &Assembly,
        spec: MachineSpec,
        requested_potential: AtomicContactPotentialKind,
        custom_delta: Option<&TwoScaleDeltaPotential>,
    ) -> Result<Self, MultibodyError> {
        Self::new_with_options(
            assembly,
            spec,
            requested_potential,
            custom_delta,
            crate::PartialChargeMode::default(),
            None,
        )
    }

    /// Builds and initializes a coupled multibody simulator with explicit inter-part potential
    /// and polar surface charge controls (`Neural`, `Gasteiger`, or `Off`).
    pub fn new_with_options(
        assembly: &Assembly,
        spec: MachineSpec,
        requested_potential: AtomicContactPotentialKind,
        custom_delta: Option<&TwoScaleDeltaPotential>,
        charge_mode: crate::PartialChargeMode,
        custom_polar_model: Option<&crate::PolarChargeModel>,
    ) -> Result<Self, MultibodyError> {
        if !spec.dt_fs.is_finite() || spec.dt_fs <= 0.0 {
            return Err(MultibodyError::Numerical(format!(
                "Timestep dt_fs must be finite and positive, got {}",
                spec.dt_fs
            )));
        }
        if !spec.temperature_k.is_finite() || spec.temperature_k < 0.0 {
            return Err(MultibodyError::Numerical(format!(
                "Temperature must be finite and >= 0 K, got {}",
                spec.temperature_k
            )));
        }

        let part_inertias = compute_part_inertias(assembly);
        let num_parts = part_inertias.len().max(1);

        let mut dofs = Vec::new();
        let mut joint_to_dof = vec![None; spec.joints.len()];
        let mut free_bodies = Vec::new();
        let mut joint_to_free = vec![None; spec.joints.len()];
        let mut part_to_free = vec![None; num_parts];
        let mut q = Vec::new();
        let mut p = Vec::new();

        // Pass 1: register primary 1-DOF joints & 6-DOF free rigid bodies and compute exact inertias.
        for (j_idx, joint) in spec.joints.iter().enumerate() {
            if !joint.is_primary_dof() {
                continue;
            }
            let pid = usize::from(joint.part_id().unwrap_or(0));
            let inertia_rec = part_inertias.get(pid).ok_or_else(|| {
                MultibodyError::InvalidTopology(format!(
                    "Joint '{}' references out-of-range part_id {pid} (assembly has {num_parts} parts)",
                    joint.name()
                ))
            })?;

            if let Some(fb) = FreeBodyState::from_spec(j_idx, joint, inertia_rec) {
                let fb_idx = free_bodies.len();
                joint_to_free[j_idx] = Some(fb_idx);
                part_to_free[pid] = Some(fb_idx);
                free_bodies.push(fb);
                continue;
            }

            let (inertia_si, drag_si, trans_k, q0, v0) = match joint {
                MachineJointSpec::RevoluteBearing {
                    axis_origin_a,
                    axis_dir,
                    radial_stiffness_npm,
                    drag_coeff_nms_rad,
                    q_init_rad,
                    v_init_rad_s,
                    ..
                } => (
                    inertia_rec.moment_about_axis(*axis_origin_a, *axis_dir),
                    drag_coeff_nms_rad.max(0.0),
                    radial_stiffness_npm.max(1.0),
                    *q_init_rad,
                    *v_init_rad_s,
                ),
                MachineJointSpec::PrismaticSlide {
                    lateral_stiffness_npm,
                    drag_coeff_ns_m,
                    q_init_m,
                    v_init_m_s,
                    ..
                } => (
                    inertia_rec.mass_kg,
                    drag_coeff_ns_m.max(0.0),
                    lateral_stiffness_npm.max(1.0),
                    *q_init_m,
                    *v_init_m_s,
                ),
                MachineJointSpec::HelicalScrew {
                    axis_origin_a,
                    axis_dir,
                    pitch_a_per_rev,
                    drag_coeff_nms_rad,
                    q_init_rad,
                    v_init_rad_s,
                    ..
                } => {
                    let i_rot = inertia_rec.moment_about_axis(*axis_origin_a, *axis_dir);
                    let lead_m_per_rad = (*pitch_a_per_rev * ANGSTROM_TO_M) / TAU;
                    let i_eff = i_rot + inertia_rec.mass_kg * lead_m_per_rad * lead_m_per_rad;
                    (
                        i_eff,
                        drag_coeff_nms_rad.max(0.0),
                        250.0,
                        *q_init_rad,
                        *v_init_rad_s,
                    )
                }
                MachineJointSpec::StewartStrut {
                    axial_stiffness_npm,
                    drag_coeff_ns_m,
                    stroke_init_m,
                    ..
                } => (
                    inertia_rec.mass_kg,
                    drag_coeff_ns_m.max(0.0),
                    axial_stiffness_npm.max(1.0),
                    *stroke_init_m,
                    0.0,
                ),
                MachineJointSpec::CompliantFlexure {
                    axis_origin_a,
                    axis_dir,
                    is_rotational,
                    stiffness_si,
                    drag_coeff_si,
                    q_init,
                    v_init,
                    ..
                } => {
                    let m_eff = if *is_rotational {
                        inertia_rec.moment_about_axis(*axis_origin_a, *axis_dir)
                    } else {
                        inertia_rec.mass_kg
                    };
                    let trans_k = if *is_rotational {
                        250.0
                    } else {
                        stiffness_si.max(1.0)
                    };
                    (m_eff, drag_coeff_si.max(0.0), trans_k, *q_init, *v_init)
                }
                MachineJointSpec::GearMesh { .. }
                | MachineJointSpec::HardStop { .. }
                | MachineJointSpec::FreeRigidBody { .. } => {
                    continue;
                }
            };

            let d_idx = dofs.len();
            joint_to_dof[j_idx] = Some(d_idx);
            dofs.push(DofRuntime {
                joint_index: j_idx,
                part_id: joint.part_id().unwrap_or(0),
                is_rotational: joint.is_rotational(),
                inertia_si: inertia_si.max(1.0e-44),
                drag_si,
                transverse_stiffness_npm: trans_k,
            });
            q.push(q0);
            p.push(v0 * inertia_si.max(1.0e-44));
        }

        // Pass 2: validate parent_joint references (and add carried child masses to parent carrier inertia!).
        for (j_idx, joint) in spec.joints.iter().enumerate() {
            if let Some(parent_j) = joint.parent_joint() {
                if parent_j == j_idx || parent_j >= spec.joints.len() {
                    return Err(MultibodyError::InvalidTopology(format!(
                        "Joint '{}' has invalid parent_joint index {parent_j}",
                        joint.name()
                    )));
                }
                let Some(parent_dof) = joint_to_dof[parent_j] else {
                    return Err(MultibodyError::InvalidTopology(format!(
                        "Joint '{}' parent_joint {parent_j} is not a primary DOF joint",
                        joint.name()
                    )));
                };
                // Add carried child part's parallel-axis rotational/translational inertia to its parent
                // (e.g. planetary carrier carries the orbital inertia of all 3 orbiting planet gears!).
                if let Some(child_pid) = joint.part_id()
                    && let Some(child_rec) = part_inertias.get(usize::from(child_pid))
                {
                    match &spec.joints[parent_j] {
                        MachineJointSpec::RevoluteBearing {
                            axis_origin_a,
                            axis_dir,
                            ..
                        } => {
                            let r_a = DVec3::from_array(child_rec.center_of_mass_a)
                                - DVec3::from_array(*axis_origin_a);
                            let dir = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
                            let r_perp_m = (r_a - dir * r_a.dot(dir)).length() * ANGSTROM_TO_M;
                            dofs[parent_dof].inertia_si += child_rec.mass_kg * r_perp_m * r_perp_m;
                        }
                        MachineJointSpec::PrismaticSlide { .. } => {
                            dofs[parent_dof].inertia_si += child_rec.mass_kg;
                        }
                        _ => {}
                    }
                }
            }

            // Validate constraint references.
            match joint {
                MachineJointSpec::GearMesh {
                    name,
                    driving_joint,
                    driven_joint,
                    carrier_joint,
                    ..
                } => {
                    if *driven_joint >= spec.joints.len() || joint_to_dof[*driven_joint].is_none() {
                        return Err(MultibodyError::InvalidReference(format!(
                            "GearMesh '{name}' driven_joint {driven_joint} is not a primary DOF"
                        )));
                    }
                    if let Some(dj) = driving_joint
                        && (*dj >= spec.joints.len() || joint_to_dof[*dj].is_none())
                    {
                        return Err(MultibodyError::InvalidReference(format!(
                            "GearMesh '{name}' driving_joint {dj} is not a primary DOF"
                        )));
                    }
                    if let Some(cj) = carrier_joint
                        && (*cj >= spec.joints.len() || joint_to_dof[*cj].is_none())
                    {
                        return Err(MultibodyError::InvalidReference(format!(
                            "GearMesh '{name}' carrier_joint {cj} is not a primary DOF"
                        )));
                    }
                }
                MachineJointSpec::HardStop {
                    name,
                    target_joint,
                    min_q,
                    max_q,
                    ..
                } => {
                    if *target_joint >= spec.joints.len() || joint_to_dof[*target_joint].is_none() {
                        return Err(MultibodyError::InvalidReference(format!(
                            "HardStop '{name}' target_joint {target_joint} is not a primary DOF"
                        )));
                    }
                    if min_q > max_q {
                        return Err(MultibodyError::InvalidReference(format!(
                            "HardStop '{name}' has min_q ({min_q}) > max_q ({max_q})"
                        )));
                    }
                }
                _ => {}
            }
        }

        for drive in &spec.drives {
            let tj = drive.target_joint();
            if tj >= spec.joints.len()
                || (joint_to_dof[tj].is_none() && joint_to_free[tj].is_none())
            {
                return Err(MultibodyError::InvalidReference(format!(
                    "Drive '{}' target_joint {tj} is not a primary DOF or FreeRigidBody",
                    drive.name()
                )));
            }
        }

        let n_dof = dofs.len();
        let stewart_tip_jitter_pm = spec.stewart_binding.as_ref().map(|b| {
            let rep =
                solve_stewart_mechanics(&b.geometry, StewartPose::default(), spec.temperature_k);
            rep.tip_jitter_3d_nm * 1000.0
        });
        let seed = spec.seed;
        let part_coms_a: Vec<DVec3> = part_inertias
            .iter()
            .map(|rec| DVec3::from_array(rec.center_of_mass_a))
            .collect();

        // Precompute ordered ancestor DOF chain `[root_dof, ..., leaf_dof]` for every assembly part.
        let mut part_chain: Vec<Vec<usize>> = vec![Vec::new(); num_parts];
        for (j_idx, joint) in spec.joints.iter().enumerate() {
            let Some(pid) = joint.part_id() else {
                continue;
            };
            let p_idx = usize::from(pid);
            if p_idx >= num_parts || !joint.is_primary_dof() {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(j_idx);
            let mut guard = 0usize;
            while let Some(cj) = cur {
                if guard > spec.joints.len() {
                    break;
                }
                guard += 1;
                if let Some(d) = joint_to_dof[cj] {
                    chain.push(d);
                }
                cur = spec.joints[cj].parent_joint();
            }
            chain.reverse();
            part_chain[p_idx] = chain;
        }
        let mut movable_parts: Vec<bool> = (0..num_parts)
            .map(|pid| !part_chain[pid].is_empty() || part_to_free[pid].is_some())
            .collect();
        // Parts explicitly posed by closed-loop 6-DOF Stewart IK (`stewart_binding`) move together
        // synchronously and are audited at full atomic resolution by `Swept DRC` rather than
        // colliding against un-posed strut copies inside `AtomicContactEngine`.
        if let Some(ref b) = spec.stewart_binding {
            let p_idx = usize::from(b.platform_part_id);
            if p_idx < movable_parts.len() {
                movable_parts[p_idx] = false;
            }
            for &pid in b
                .outer_strut_part_ids
                .iter()
                .chain(b.inner_strut_part_ids.iter())
            {
                let idx = usize::from(pid);
                if idx < movable_parts.len() {
                    movable_parts[idx] = false;
                }
            }
        }
        let enable_contact_damping = spec.temperature_k > 0.0
            || dofs.iter().any(|d| d.drag_si > 0.0)
            || free_bodies
                .iter()
                .any(|fb| fb.drag_lin_ns_m > 0.0 || fb.drag_rot_nms_rad > 0.0);
        let mut atomic_contact = AtomicContactEngine::from_assembly_with_options(
            assembly,
            num_parts,
            &part_coms_a,
            &movable_parts,
            enable_contact_damping,
            requested_potential,
            custom_delta.map(|d| &d.inter_pair),
            charge_mode,
            custom_polar_model,
        );
        let mut modal_parts = Vec::with_capacity(spec.modal_parts.len());
        let mut part_to_modal = vec![None; num_parts];
        for basis in &spec.modal_parts {
            let pid = usize::from(basis.part_id);
            if pid < num_parts && !basis.modes.is_empty() && part_to_modal[pid].is_none() {
                part_to_modal[pid] = Some(modal_parts.len());
                modal_parts.push(ModalRuntime::from_basis(basis));
                atomic_contact.attach_modal_basis(basis);
            }
        }
        let fluid = FluidEngine::from_assembly_with_charges(
            assembly,
            num_parts,
            &movable_parts,
            &spec.fluid_zones,
            charge_mode,
            custom_polar_model,
        );
        let n_joints = spec.joints.len();
        let n_free = free_bodies.len();
        let n_modal = modal_parts.len();

        let mut sim = Self {
            spec,
            part_inertias,
            num_parts,
            dofs,
            joint_to_dof,
            free_bodies,
            joint_to_free,
            part_to_free,
            modal_parts,
            part_to_modal,
            q,
            p,
            f_cons: vec![0.0; n_dof],
            f_long: vec![0.0; n_dof],
            f_drive: vec![0.0; n_dof],
            f_mesh_damp: vec![0.0; n_dof],
            u_short_j: 0.0,
            u_long_j: 0.0,
            potential_j: 0.0,
            initial_mech_j: 0.0,
            energy_scale_j: EV_TO_J * 1.0e-3,
            drive_work_j: 0.0,
            bath_heat_j: 0.0,
            mesh_damping_heat_j: 0.0,
            step_count: 0,
            time_s: 0.0,
            rng: FastRng::new(seed),
            drive_scale: 1.0,
            stewart_pose: StewartPose::default(),
            stewart_tip_jitter_pm,
            atomic_contact,
            fluid,
            part_chain,
            part_states: vec![PartSpatialState::default(); num_parts],
            joint_parent_tf: vec![RigidTransform::IDENTITY; n_joints],
            joint_world_tf: vec![None; n_joints],
            f_long_prev: vec![0.0; n_dof],
            fb_long_prev: vec![(DVec3::ZERO, DVec3::ZERO); n_free],
            mp_long_prev: vec![[0.0; crate::stiffness::MAX_MODAL_MODES]; n_modal],
            forces_dirty: false,
            initial_near_overlap: false,
            initial_severe_overlap: false,
            initial_min_contact_dist_a: None,
            dof_vel_ema: vec![0.0; n_dof],
            free_vel_ema: vec![0.0; n_free],
        };
        sim.evaluate_forces();
        let ct0 = sim.atomic_contact.last_telemetry();
        let min_d0 = ct0.min_contact_dist_a;
        sim.initial_min_contact_dist_a = min_d0;
        sim.initial_near_overlap = min_d0.is_some_and(|d| d < 2.25);
        sim.initial_severe_overlap = min_d0.is_some_and(|d| d < 1.85)
            || (ct0.active_repulsive_pairs >= 500 && ct0.potential_ev >= 50.0);
        let e0 = sim.kinetic_energy_j() + sim.potential_j;
        sim.initial_mech_j = e0;
        sim.energy_scale_j = e0.abs().max(EV_TO_J * 1.0e-3);
        Ok(sim)
    }

    /// Resets coordinates, velocities, time, and First-Law accumulators back to initial conditions.
    pub fn reset(&mut self) {
        self.rng = FastRng::new(self.spec.seed);
        for d_idx in 0..self.dofs.len() {
            let j_idx = self.dofs[d_idx].joint_index;
            let (q0, v0) = match &self.spec.joints[j_idx] {
                MachineJointSpec::RevoluteBearing {
                    q_init_rad,
                    v_init_rad_s,
                    ..
                }
                | MachineJointSpec::HelicalScrew {
                    q_init_rad,
                    v_init_rad_s,
                    ..
                } => (*q_init_rad, *v_init_rad_s),
                MachineJointSpec::PrismaticSlide {
                    q_init_m,
                    v_init_m_s,
                    ..
                } => (*q_init_m, *v_init_m_s),
                MachineJointSpec::StewartStrut { stroke_init_m, .. } => (*stroke_init_m, 0.0),
                MachineJointSpec::CompliantFlexure { q_init, v_init, .. } => (*q_init, *v_init),
                MachineJointSpec::GearMesh { .. }
                | MachineJointSpec::HardStop { .. }
                | MachineJointSpec::FreeRigidBody { .. } => (0.0, 0.0),
            };
            self.q[d_idx] = q0;
            self.p[d_idx] = v0 * self.dofs[d_idx].inertia_si;
        }
        for fb in &mut self.free_bodies {
            fb.reset();
        }
        for mp in &mut self.modal_parts {
            mp.reset();
            self.atomic_contact
                .set_part_modal_amplitudes_m(usize::from(mp.part_id), &mp.u_m[..mp.n_modes]);
        }
        self.fluid.reset();
        self.forces_dirty = false;
        self.drive_work_j = 0.0;
        self.bath_heat_j = 0.0;
        self.mesh_damping_heat_j = 0.0;
        self.step_count = 0;
        self.time_s = 0.0;
        self.stewart_pose = StewartPose::default();
        self.atomic_contact.invalidate_neighbor_list();
        self.evaluate_forces();
        let ct0 = self.atomic_contact.last_telemetry();
        let min_d0 = ct0.min_contact_dist_a;
        self.initial_min_contact_dist_a = min_d0;
        self.initial_near_overlap = min_d0.is_some_and(|d| d < 2.25);
        self.initial_severe_overlap = min_d0.is_some_and(|d| d < 1.85)
            || (ct0.active_repulsive_pairs >= 500 && ct0.potential_ev >= 50.0);
        self.dof_vel_ema.fill(0.0);
        self.free_vel_ema.fill(0.0);
        let e0 = self.kinetic_energy_j() + self.potential_j;
        self.initial_mech_j = e0;
        self.energy_scale_j = e0.abs().max(EV_TO_J * 1.0e-3);
    }

    /// Updates the bath temperature (`K`) and refreshes analytical Stewart jitter if bound.
    pub fn set_temperature_k(&mut self, temp_k: f64) {
        self.spec.temperature_k = temp_k.max(0.0);
        let enable_damp = self.spec.temperature_k > 0.0
            || self.dofs.iter().any(|d| d.drag_si > 0.0)
            || self
                .free_bodies
                .iter()
                .any(|fb| fb.drag_lin_ns_m > 0.0 || fb.drag_rot_nms_rad > 0.0);
        self.atomic_contact.set_contact_damping_enabled(enable_damp);
        if let Some(ref b) = self.spec.stewart_binding {
            let rep =
                solve_stewart_mechanics(&b.geometry, self.stewart_pose, self.spec.temperature_k);
            self.stewart_tip_jitter_pm = Some(rep.tip_jitter_3d_nm * 1000.0);
        }
    }

    /// Returns the active inter-part physics coupling mode.
    #[must_use]
    pub const fn physics_mode(&self) -> MachinePhysicsMode {
        self.spec.physics_mode
    }

    /// Switches between [`MachinePhysicsMode::AtomicContact`] and
    /// [`MachinePhysicsMode::IdealizedKinematic`] in place, shifting `initial_mech_j` by the
    /// instantaneous potential jump so First-Law energy accounting stays continuous.
    pub fn set_physics_mode(&mut self, mode: MachinePhysicsMode) {
        if self.spec.physics_mode == mode {
            return;
        }
        let old_u = self.potential_j;
        self.spec.physics_mode = mode;
        self.evaluate_forces();
        self.initial_mech_j += self.potential_j - old_u;
    }

    /// Total instantaneous kinetic energy in Joules.
    #[must_use]
    pub fn kinetic_energy_j(&self) -> f64 {
        let mut ke = 0.0;
        for i in 0..self.dofs.len() {
            let pi = self.p[i];
            ke += 0.5 * pi * pi / self.dofs[i].inertia_si;
        }
        for fb in &self.free_bodies {
            ke += fb.kinetic_energy_j();
        }
        for mp in &self.modal_parts {
            ke += mp.kinetic_energy_j();
        }
        ke += self.fluid.kinetic_energy_j();
        ke
    }

    /// Returns live GPU-renderable world-space spheres for every working-fluid molecule site.
    #[must_use]
    pub fn fluid_site_spheres(&self) -> Vec<FluidSiteRender> {
        self.fluid.render_sites()
    }

    /// Returns `(species, com_world_angstrom)` for every active explicit working-fluid molecule.
    #[must_use]
    pub fn fluid_molecule_positions(&self) -> Vec<(crate::fluid::FluidSpecies, [f64; 3])> {
        self.fluid.molecule_positions()
    }

    /// Returns live fluid pressure, gas temperature, and exhaust port throughput telemetry.
    #[must_use]
    pub fn fluid_telemetry(&self) -> FluidTelemetry {
        self.fluid.telemetry()
    }

    /// Returns the instantaneous modal amplitude `u_m` (`m`) for `part_id` and `mode_index`.
    #[must_use]
    pub fn modal_amplitude_m(&self, part_id: u16, mode_index: usize) -> Option<f64> {
        let idx = self
            .part_to_modal
            .get(usize::from(part_id))
            .and_then(|o| *o)?;
        let mp = self.modal_parts.get(idx)?;
        if mode_index < mp.n_modes {
            Some(mp.u_m[mode_index])
        } else {
            None
        }
    }

    /// Returns the instantaneous upper-bound peak covalent elastic deflection (`pm`) for `part_id`.
    #[must_use]
    pub fn modal_part_peak_deflection_pm(&self, part_id: u16) -> f64 {
        let Some(Some(idx)) = self.part_to_modal.get(usize::from(part_id)) else {
            return 0.0;
        };
        self.modal_parts
            .get(*idx)
            .map_or(0.0, ModalRuntime::peak_deflection_pm)
    }

    /// Evaluates exact deformed world-space atomic coordinates (`Å`) combining each part's rigid
    /// transform `T_p(q)` with any attached covalent modal displacements `Σ u_m φ_{m,i}`.
    pub fn deformed_world_positions(&self, assembly: &Assembly, out: &mut Vec<DVec3>) {
        let tfs = self.compute_part_rigid_transforms();
        out.clear();
        out.reserve(assembly.atoms.len());
        let mut local_counters = vec![0usize; self.num_parts];
        for atom in &assembly.atoms {
            let pid = usize::from(atom.part_id);
            let mut local = DVec3::from_array(atom.pos);
            if pid < self.num_parts {
                let l_idx = local_counters[pid];
                local_counters[pid] += 1;
                if let Some(m_idx) = self.part_to_modal[pid] {
                    let mp = &self.modal_parts[m_idx];
                    if let Some(basis) = self
                        .spec
                        .modal_parts
                        .iter()
                        .find(|b| b.part_id == atom.part_id)
                    {
                        for (m, &u_val) in mp.u_m.iter().enumerate().take(mp.n_modes) {
                            let u_a = u_val / ANGSTROM_TO_M;
                            if u_a != 0.0
                                && let Some(phi) =
                                    basis.modes.get(m).and_then(|bm| bm.shape.get(l_idx))
                            {
                                local += DVec3::from_array(*phi) * u_a;
                            }
                        }
                    }
                }
                let tf = tfs.get(pid).copied().unwrap_or(RigidTransform::IDENTITY);
                out.push(tf.transform_point(local));
            } else {
                out.push(local);
            }
        }
    }

    /// Returns the current generalized coordinate `q` (`rad` or `m`) of `joint_index`
    /// (unwrapped twist angle around `reference_axis` for [`MachineJointSpec::FreeRigidBody`]).
    #[must_use]
    pub fn joint_position(&self, joint_index: usize) -> Option<f64> {
        if let Some(d) = self.joint_to_dof.get(joint_index).and_then(|opt| *opt) {
            return self.q.get(d).copied();
        }
        if let Some(fb_idx) = self.joint_to_free.get(joint_index).and_then(|opt| *opt) {
            return self.free_bodies.get(fb_idx).map(|fb| {
                if fb.drive_is_linear {
                    let dx_m = fb.x_m - fb.rest_com_a * ANGSTROM_TO_M;
                    dx_m.dot(fb.ref_axis)
                } else {
                    fb.unwrapped_twist_rad
                }
            });
        }
        None
    }

    /// Returns the live world-space COM (`Å`) for a [`MachineJointSpec::FreeRigidBody`] joint.
    #[must_use]
    pub fn free_body_com_a(&self, joint_index: usize) -> Option<DVec3> {
        let fb_idx = self.joint_to_free.get(joint_index).and_then(|opt| *opt)?;
        self.free_bodies
            .get(fb_idx)
            .map(|fb| fb.x_m / ANGSTROM_TO_M)
    }

    /// Returns the live world-frame angular momentum `R L_b` (`kg·m²·rad/s`) for a
    /// [`MachineJointSpec::FreeRigidBody`] joint.
    #[must_use]
    pub fn free_body_world_ang_mom(&self, joint_index: usize) -> Option<DVec3> {
        let fb_idx = self.joint_to_free.get(joint_index).and_then(|opt| *opt)?;
        self.free_bodies
            .get(fb_idx)
            .map(FreeBodyState::ang_mom_world)
    }

    /// Synchronizes matching primary joint coordinates (`q`) from `assembly.mates` and zeros
    /// their instantaneous momenta so manual kinematic scrubbing updates the simulator without
    /// injecting kinetic spikes, shifting `initial_mech_j` by the exact mechanical energy delta
    /// so First-Law energy accounting stays exact when playback resumes.
    pub fn sync_from_assembly_mates(&mut self, assembly: &Assembly) -> bool {
        let old_ke_j = self.kinetic_energy_j();
        let mut changed = false;
        for mate in &assembly.mates {
            let (part_id, target_q_si) = match *mate {
                KinematicMate::Revolute {
                    part_id, angle_deg, ..
                } => (part_id, angle_deg.to_radians()),
                KinematicMate::Helical { part_id, turns, .. } => (part_id, turns * TAU),
                KinematicMate::Prismatic {
                    part_id,
                    offset_angstrom,
                    ..
                } => (part_id, offset_angstrom * ANGSTROM_TO_M),
                KinematicMate::Fixed { .. } => continue,
            };
            for d_idx in 0..self.dofs.len() {
                let j_idx = self.dofs[d_idx].joint_index;
                if self.spec.joints[j_idx].part_id() == Some(part_id) {
                    self.q[d_idx] = target_q_si;
                    self.p[d_idx] = 0.0;
                    changed = true;
                }
            }
        }
        if changed {
            let new_ke_j = self.kinetic_energy_j();
            self.initial_mech_j += new_ke_j - old_ke_j;
            self.forces_dirty = true;
        }
        changed
    }

    /// Returns the current generalized velocity `v` (`rad/s` or `m/s`) of `joint_index`
    /// (spin rate about `reference_axis` for [`MachineJointSpec::FreeRigidBody`]).
    #[must_use]
    pub fn joint_velocity(&self, joint_index: usize) -> Option<f64> {
        if let Some(d) = self.joint_to_dof.get(joint_index).and_then(|opt| *opt) {
            return self
                .p
                .get(d)
                .zip(self.dofs.get(d))
                .map(|(pi, dof)| *pi / dof.inertia_si);
        }
        if let Some(fb_idx) = self.joint_to_free.get(joint_index).and_then(|opt| *opt) {
            return self.free_bodies.get(fb_idx).map(|fb| {
                if fb.drive_is_linear {
                    (fb.p_lin * fb.inv_mass_kg).dot(fb.ref_axis)
                } else {
                    fb.omega_world().dot(fb.ref_axis)
                }
            });
        }
        None
    }

    /// and optional Stewart 6-DOF IK transforms.
    #[must_use]
    pub fn compute_part_rigid_transforms(&self) -> Vec<RigidTransform> {
        let mut joint_world: Vec<Option<RigidTransform>> = vec![None; self.spec.joints.len()];

        // Resolve local joint transforms & compose hierarchically (up to depth = joints.len()).
        for _pass in 0..self.spec.joints.len().max(1) {
            let mut progress = false;
            for (j_idx, joint) in self.spec.joints.iter().enumerate() {
                if joint_world[j_idx].is_some() || !joint.is_primary_dof() {
                    continue;
                }
                let parent_tf = match joint.parent_joint() {
                    None => RigidTransform::IDENTITY,
                    Some(pj) => match joint_world.get(pj).and_then(|o| *o) {
                        Some(tf) => tf,
                        None => continue,
                    },
                };
                let Some(d_idx) = self.joint_to_dof[j_idx] else {
                    continue;
                };
                let q = self.q[d_idx];
                let local_tf = local_joint_transform(joint, q);
                joint_world[j_idx] = Some(compose_rigid(parent_tf, local_tf));
                progress = true;
            }
            if !progress {
                break;
            }
        }

        let mut part_tfs = vec![RigidTransform::IDENTITY; self.num_parts];
        for (j_idx, joint) in self.spec.joints.iter().enumerate() {
            if let (Some(pid), Some(tf)) = (joint.part_id(), joint_world[j_idx]) {
                let idx = usize::from(pid);
                if idx < part_tfs.len() {
                    part_tfs[idx] = tf;
                }
            }
        }
        for fb in &self.free_bodies {
            let idx = usize::from(fb.part_id);
            if idx < part_tfs.len() {
                part_tfs[idx] = fb.world_transform();
            }
        }

        // Apply live Stewart 6-DOF inverse kinematics to platform + 6 telescoping CNT struts if bound.
        if let Some(ref b) = self.spec.stewart_binding {
            let home_ik = solve_stewart_mechanics(
                &b.geometry,
                StewartPose::default(),
                self.spec.temperature_k,
            );
            let live_ik =
                solve_stewart_mechanics(&b.geometry, self.stewart_pose, self.spec.temperature_k);

            let home_p = DVec3::new(0.0, 0.0, b.geometry.nominal_height_angstrom);
            let live_rot = self.stewart_pose.rotation();
            let live_p = home_p
                + DVec3::new(
                    self.stewart_pose.tx_angstrom,
                    self.stewart_pose.ty_angstrom,
                    self.stewart_pose.tz_angstrom,
                );
            let plat_tf = RigidTransform {
                translation: live_p - live_rot * home_p,
                rotation: live_rot,
            };
            let plat_idx = usize::from(b.platform_part_id);
            if plat_idx < part_tfs.len() {
                part_tfs[plat_idx] = plat_tf;
            }

            // Orient outer CNT sleeves about their base anchors and telescope inner rods along live axes.
            for s in 0..6 {
                let base_a = home_ik.struts[s].base_anchor;
                let dir_home = home_ik.struts[s].axis;
                let dir_live = live_ik.struts[s].axis;
                let rot_strut = DQuat::from_rotation_arc(dir_home, dir_live);
                let outer_tf = RigidTransform {
                    translation: base_a - rot_strut * base_a,
                    rotation: rot_strut,
                };
                let o_idx = usize::from(b.outer_strut_part_ids[s]);
                if o_idx < part_tfs.len() {
                    part_tfs[o_idx] = outer_tf;
                }
                let stroke_a = live_ik.struts[s].stroke_delta_angstrom;
                let inner_tf = RigidTransform {
                    translation: outer_tf.translation + dir_live * stroke_a,
                    rotation: rot_strut,
                };
                let i_idx = usize::from(b.inner_strut_part_ids[s]);
                if i_idx < part_tfs.len() {
                    part_tfs[i_idx] = inner_tf;
                }
            }
        }

        part_tfs
    }

    /// Computes column-major `f32` `4×4` GPU transform matrices (`[[f32; 4]; 4]`) for every part,
    /// ready for zero-copy upload to `impostors.wgsl`'s `part_transforms` storage buffer.
    #[must_use]
    pub fn compute_part_transforms_f32(&self) -> Vec<[[f32; 4]; 4]> {
        self.compute_part_rigid_transforms()
            .into_iter()
            .map(rigid_to_mat4_f32)
            .collect()
    }

    /// Non-destructively rolls out a clone of this multibody machine for `total_steps`, capturing
    /// `sample_count` evenly spaced per-part rigid-transform poses and auditing dynamic inter-part
    /// clearances via [`run_swept_drc`].
    pub fn sample_swept_envelope(
        &self,
        assembly: &Assembly,
        total_steps: usize,
        sample_count: usize,
        config: &DrcConfig,
    ) -> Result<SweptDrcReport, MultibodyError> {
        let samples = sample_count.clamp(2, 64);
        let steps_per_sample = (total_steps / (samples - 1)).max(1);
        let mut sim_clone = self.clone();
        let mut frames = Vec::with_capacity(samples);

        for idx in 0..samples {
            if idx > 0 {
                sim_clone.step_n(steps_per_sample)?;
            }
            let t_ps = sim_clone.time_s * 1.0e12;
            frames.push(SweptPartTransformFrame {
                frame_index: idx,
                pose_label: format!("t = {t_ps:.2} ps ({}/{samples})", idx + 1),
                part_transforms: sim_clone.compute_part_rigid_transforms(),
            });
        }

        let source = SweptPoseSource::PartTransforms {
            source_label: format!(
                "{} motion envelope ({samples} poses across {} steps)",
                self.spec.name,
                steps_per_sample * (samples - 1)
            ),
            frames: &frames,
        };
        Ok(run_swept_drc(assembly, &source, config))
    }

    /// Returns `(short_pairs, long_pairs, short_rebuilds, long_rebuilds)` from `AtomicContactEngine`.
    #[must_use]
    pub fn atomic_contact_shell_stats(&self) -> (usize, usize, usize, usize) {
        self.atomic_contact.shell_pair_counts()
    }

    /// Captures a complete thermodynamic, First-Law, and per-joint telemetry snapshot.
    #[must_use]
    pub fn telemetry(&self) -> MultibodyTelemetry {
        let ke_j = self.kinetic_energy_j();
        let u_j = self.potential_j;
        let e_mech_j = ke_j + u_j;
        let lhs = e_mech_j - self.initial_mech_j;
        let rhs = self.drive_work_j - self.bath_heat_j - self.mesh_damping_heat_j;
        let first_law_residual = (lhs - rhs).abs() / self.energy_scale_j.max(1.0e-24);

        let n_dof = self.dofs.len();
        let n_modal_dofs: usize = self.modal_parts.iter().map(|mp| mp.n_modes).sum();
        let total_dofs =
            n_dof + 6 * self.free_bodies.len() + n_modal_dofs + self.fluid.total_dofs();
        let inst_temp_k = if total_dofs > 0 {
            (2.0 * ke_j) / ((total_dofs as f64) * BOLTZMANN_J_PER_K)
        } else {
            0.0
        };

        let contact_tel = if self.spec.physics_mode == MachinePhysicsMode::AtomicContact {
            self.atomic_contact.last_telemetry()
        } else {
            crate::atomic_contact::AtomicContactTelemetry::default()
        };
        let is_joint_stalled = |joint_index: usize, vel: f64, vel_ema: f64, is_rot: bool| -> bool {
            if self.spec.physics_mode != MachinePhysicsMode::AtomicContact
                || contact_tel.active_repulsive_pairs == 0
                || self.drive_scale == 0.0
                || self.step_count == 0
            {
                return false;
            }
            for drive in &self.spec.drives {
                if drive.target_joint() != joint_index {
                    continue;
                }
                match drive {
                    MachineDriveSpec::VelocityServo {
                        target_vel_si,
                        kp_si,
                        max_effort_si,
                        ..
                    } => {
                        let target_v = *target_vel_si * self.drive_scale;
                        let cap = max_effort_si.abs() * self.drive_scale.abs().max(1.0);
                        if target_v.abs() <= 1.0e-12 || *kp_si <= 0.0 || cap <= 0.0 {
                            continue;
                        }
                        let progress = vel_ema / target_v;
                        let inst_progress = vel / target_v;
                        let effort = self.instantaneous_servo_effort(joint_index, vel).abs();
                        if (self.step_count >= 5 && progress < 0.08 && effort >= 0.80 * cap)
                            || (self.initial_severe_overlap
                                && (progress < 0.15 || inst_progress < 0.15))
                        {
                            return true;
                        }
                    }
                    MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                        if effort_si.abs() <= 0.0 {
                            continue;
                        }
                        let v_thresh = if is_rot { 1.0e7 } else { 0.05 };
                        if self.step_count >= 5 && vel_ema.abs() < v_thresh {
                            return true;
                        }
                    }
                    MachineDriveSpec::HarmonicOscillator { .. } => {}
                }
            }
            false
        };

        let kbt = BOLTZMANN_J_PER_K * self.spec.temperature_k.max(0.0);
        let mut jitter_sq_sum = 0.0;
        let mut jitter_count = 0usize;
        let mut joints_tel = Vec::with_capacity(n_dof + self.free_bodies.len());
        for d_idx in 0..n_dof {
            let dof = &self.dofs[d_idx];
            let j_spec = &self.spec.joints[dof.joint_index];
            let vel = self.p[d_idx] / dof.inertia_si;
            let speed_ghz = if dof.is_rotational {
                vel.abs() / (TAU * 1.0e9)
            } else {
                0.0
            };
            let eq_jitter_pm = (kbt / dof.transverse_stiffness_npm.max(1.0)).sqrt() * 1.0e12;
            jitter_sq_sum += eq_jitter_pm * eq_jitter_pm;
            jitter_count += 1;
            let compliance_source = match j_spec {
                MachineJointSpec::CompliantFlexure {
                    calibration_source, ..
                } => Some(calibration_source.clone()),
                _ => None,
            };
            let vel_ema = self.dof_vel_ema.get(d_idx).copied().unwrap_or(vel);
            let is_stalled = is_joint_stalled(dof.joint_index, vel, vel_ema, dof.is_rotational);
            joints_tel.push(JointTelemetry {
                joint_index: dof.joint_index,
                name: j_spec.name().to_string(),
                part_id: dof.part_id,
                is_rotational: dof.is_rotational,
                position_si: self.q[d_idx],
                velocity_si: vel,
                speed_ghz,
                effort_si: self.f_cons[d_idx]
                    + self.f_long[d_idx]
                    + self.f_drive[d_idx]
                    + self.instantaneous_servo_effort(dof.joint_index, vel)
                    + self.f_mesh_damp[d_idx],
                inertia_si: dof.inertia_si,
                equilibrium_jitter_pm: eq_jitter_pm,
                is_free_6dof: false,
                radial_runout_pm: None,
                axial_play_pm: None,
                shaft_tilt_deg: None,
                compliance_source,
                is_stalled,
            });
        }
        for (fb_idx, fb) in self.free_bodies.iter().enumerate() {
            let j_spec = &self.spec.joints[fb.joint_index];
            let (runout_pm, axial_pm, tilt_deg) = fb.runout_axial_tilt();
            let (is_rot, pos_si, vel_si, speed_ghz, eff_si, iner_si) = if fb.drive_is_linear {
                let v_axis = (fb.p_lin * fb.inv_mass_kg).dot(fb.ref_axis);
                let f_total_axis = (fb.f_short_n + fb.f_long_n + fb.f_drive_n + fb.f_damp_n)
                    .dot(fb.ref_axis)
                    + self.instantaneous_servo_effort(fb.joint_index, v_axis);
                let dx_m = (fb.x_m - fb.rest_com_a * ANGSTROM_TO_M).dot(fb.ref_axis);
                (false, dx_m, v_axis, 0.0, f_total_axis, fb.mass_kg)
            } else {
                let omega_axis = fb.omega_world().dot(fb.ref_axis);
                let tau_total_axis =
                    (fb.tau_short_nm + fb.tau_long_nm + fb.tau_drive_nm + fb.tau_damp_nm)
                        .dot(fb.ref_axis)
                        + self.instantaneous_servo_effort(fb.joint_index, omega_axis);
                let i_axis = self
                    .part_inertias
                    .get(usize::from(fb.part_id))
                    .map_or(fb.i_prin.z, |rec| {
                        rec.moment_about_axis(fb.rest_com_a.to_array(), fb.ref_axis.to_array())
                    });
                (
                    true,
                    fb.unwrapped_twist_rad,
                    omega_axis,
                    omega_axis.abs() / (TAU * 1.0e9),
                    tau_total_axis,
                    i_axis,
                )
            };
            jitter_sq_sum += runout_pm * runout_pm;
            jitter_count += 1;
            let vel_ema = self.free_vel_ema.get(fb_idx).copied().unwrap_or(vel_si);
            let is_stalled = is_joint_stalled(fb.joint_index, vel_si, vel_ema, is_rot);
            joints_tel.push(JointTelemetry {
                joint_index: fb.joint_index,
                name: j_spec.name().to_string(),
                part_id: fb.part_id,
                is_rotational: is_rot,
                position_si: pos_si,
                velocity_si: vel_si,
                speed_ghz,
                effort_si: eff_si,
                inertia_si: iner_si,
                equilibrium_jitter_pm: runout_pm,
                is_free_6dof: true,
                radial_runout_pm: Some(runout_pm),
                axial_play_pm: Some(axial_pm),
                shaft_tilt_deg: Some(tilt_deg),
                compliance_source: None,
                is_stalled,
            });
        }
        joints_tel.sort_by_key(|j| j.joint_index);
        let rms_thermal_jitter_pm = if jitter_count > 0 {
            (jitter_sq_sum / (jitter_count as f64)).sqrt()
        } else {
            0.0
        };

        let peak_modal_deflection_pm = self
            .modal_parts
            .iter()
            .map(ModalRuntime::peak_deflection_pm)
            .fold(0.0_f64, f64::max);
        let modal_strain_ev = self
            .modal_parts
            .iter()
            .map(ModalRuntime::potential_energy_j)
            .sum::<f64>()
            / EV_TO_J;
        let fluid_tel = self.fluid.telemetry();

        MultibodyTelemetry {
            step_count: self.step_count,
            time_ps: self.time_s * 1.0e12,
            temperature_k: self.spec.temperature_k,
            kinetic_ev: ke_j / EV_TO_J,
            potential_ev: u_j / EV_TO_J,
            total_mechanical_ev: e_mech_j / EV_TO_J,
            drive_work_ev: self.drive_work_j / EV_TO_J,
            bath_heat_ev: self.bath_heat_j / EV_TO_J,
            mesh_damping_heat_ev: self.mesh_damping_heat_j / EV_TO_J,
            first_law_residual,
            instantaneous_temp_k: inst_temp_k,
            rms_thermal_jitter_pm,
            stewart_tip_jitter_pm: self.stewart_tip_jitter_pm,
            physics_mode: self.spec.physics_mode,
            has_free_6dof: !self.free_bodies.is_empty(),
            has_modal_elasticity: !self.modal_parts.is_empty(),
            peak_modal_deflection_pm,
            modal_strain_ev,
            calibrated_flexure_count: self.spec.calibrated_flexure_count(),
            unverified_flexure_count: self.spec.unverified_flexure_count(),
            fluid_molecule_count: fluid_tel.molecule_count,
            fluid_pressure_mpa: fluid_tel.pressure_mpa,
            fluid_throughput_mol_per_ns: fluid_tel.throughput_mol_per_ns,
            fluid_ejected_count: fluid_tel.net_ejected_molecules,
            contact_potential_kind: self.atomic_contact.resolved_potential_kind(),
            active_contact_pairs: contact_tel.active_repulsive_pairs,
            min_contact_dist_a: contact_tel.min_contact_dist_a,
            peak_contact_force_nn: contact_tel.peak_part_force_nn,
            initial_severe_overlap: self.initial_severe_overlap,
            initial_min_contact_dist_a: self.initial_min_contact_dist_a,
            joints: joints_tel,
        }
    }
}

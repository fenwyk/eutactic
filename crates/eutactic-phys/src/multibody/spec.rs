//! Machine topology specification, assembly-mate inference, compliance calibration, and modal setup.

use std::f64::consts::TAU;

use eutactic_core::{Assembly, KinematicMate, RigidTransform};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use super::ANGSTROM_TO_M;
use super::audit::{
    GearMeshContactAudit, GearMeshContactProfile, GearMeshContactStatus, audit_gear_mesh_contacts,
    derive_physical_mesh_stiffness_and_damping,
};
use super::joints::compute_part_inertias;
use crate::atomic_contact::{AtomicContactEngine, PartSpatialState};
use crate::delta_mlp::TwoScaleDeltaPotential;
use crate::fluid::FluidZoneSpec;
use crate::stewart_ik::StewartGeometry;
use crate::stiffness::{
    ComplianceCalibrationSource, FlexureProbeConfig, ModalElasticConfig, ModalPartBasis,
    StiffnessProbeError, compute_part_elastic_modes, compute_part_elastic_modes_with_delta,
    probe_flexure_axis_compliance, probe_flexure_axis_compliance_with_delta,
};

///
/// Primary joints (`RevoluteBearing`, `PrismaticSlide`, `HelicalScrew`, `StewartStrut`,
/// `CompliantFlexure`) own a generalized coordinate `q` and drive a physical `part_id` (optionally
/// nested under a `parent_joint`). Coupling constraints (`GearMesh`, `HardStop`) apply exact
/// conservative forces and optional relative viscous damping between primary joints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MachineJointSpec {
    /// Rotational nanobearing joint with periodic PMF corrugation, phonon drag, and radial compliance.
    RevoluteBearing {
        /// Plain-language joint label.
        name: String,
        /// Assembly part controlled by this joint.
        part_id: u16,
        /// Optional parent joint index whose rigid transform carries this joint (e.g. planetary carrier).
        #[serde(default)]
        parent_joint: Option<usize>,
        /// Rotation axis origin in local/parent rest coordinates (Ångströms).
        axis_origin_a: [f64; 3],
        /// Rotation axis direction vector.
        axis_dir: [f64; 3],
        /// Peak-to-peak PMF rotational corrugation barrier in `meV` (from `eutactic pmf`).
        #[serde(default)]
        pmf_amplitude_mev: f64,
        /// Corrugation periodicity per full revolution (e.g. `6` or `12`).
        #[serde(default = "default_pmf_harmonics")]
        pmf_harmonics: u32,
        /// Transverse radial bearing stiffness in `N/m` (from `eutactic stiffness`, used for 300 K jitter).
        #[serde(default = "default_radial_stiffness_npm")]
        radial_stiffness_npm: f64,
        /// Viscous rotational phonon drag coefficient in `N·m·s/rad` (from `measure_phonon_drag_ringdown`).
        #[serde(default)]
        drag_coeff_nms_rad: f64,
        /// Initial angle in radians.
        #[serde(default)]
        q_init_rad: f64,
        /// Initial angular velocity in `rad/s`.
        #[serde(default)]
        v_init_rad_s: f64,
    },
    /// Linear sliding sleeve or rod-logic bearing joint with periodic PMF corrugation and stops.
    PrismaticSlide {
        /// Plain-language joint label.
        name: String,
        /// Assembly part controlled by this joint.
        part_id: u16,
        /// Optional parent joint index.
        #[serde(default)]
        parent_joint: Option<usize>,
        /// Unit sliding axis direction.
        axis_dir: [f64; 3],
        /// Peak-to-peak linear PMF corrugation barrier in `meV`.
        #[serde(default)]
        pmf_amplitude_mev: f64,
        /// Corrugation spatial period in Ångströms (`> 0`).
        #[serde(default = "default_pmf_period_a")]
        pmf_period_a: f64,
        /// Transverse lateral bearing stiffness in `N/m` (for 300 K jitter telemetry).
        #[serde(default = "default_radial_stiffness_npm")]
        lateral_stiffness_npm: f64,
        /// Viscous linear phonon drag coefficient in `N·s/m`.
        #[serde(default)]
        drag_coeff_ns_m: f64,
        /// Initial displacement in meters.
        #[serde(default)]
        q_init_m: f64,
        /// Initial velocity in `m/s`.
        #[serde(default)]
        v_init_m_s: f64,
        /// Optional soft-wall minimum stroke in meters.
        #[serde(default)]
        min_m: Option<f64>,
        /// Optional soft-wall maximum stroke in meters.
        #[serde(default)]
        max_m: Option<f64>,
    },
    /// Coupled rotary-linear helical screw joint (`z = q · pitch / 2π`).
    HelicalScrew {
        /// Plain-language joint label.
        name: String,
        /// Assembly part controlled by this joint.
        part_id: u16,
        /// Optional parent joint index.
        #[serde(default)]
        parent_joint: Option<usize>,
        /// Screw axis origin in Ångströms.
        axis_origin_a: [f64; 3],
        /// Screw axis direction.
        axis_dir: [f64; 3],
        /// Axial advance per full revolution in Ångströms.
        pitch_a_per_rev: f64,
        /// Peak-to-peak PMF corrugation barrier in `meV`.
        #[serde(default)]
        pmf_amplitude_mev: f64,
        /// Corrugation harmonics per revolution.
        #[serde(default = "default_pmf_harmonics")]
        pmf_harmonics: u32,
        /// Viscous generalized phonon drag in `N·m·s/rad`.
        #[serde(default)]
        drag_coeff_nms_rad: f64,
        /// Initial angle in radians.
        #[serde(default)]
        q_init_rad: f64,
        /// Initial angular velocity in `rad/s`.
        #[serde(default)]
        v_init_rad_s: f64,
    },
    /// Compliant elastic gear-tooth mesh coupling two rotational joints (optionally epicyclic over a carrier).
    ///
    /// - Simple external/internal mesh (`carrier_joint = None`, `driving_joint = Some(a)`):
    ///   `δ = q_driven − ratio · q_a − phase_offset_rad`.
    /// - Planetary Sun–Planet mesh (`carrier_joint = Some(c)`, `driving_joint = Some(s)`):
    ///   `δ = q_driven − ratio · (q_s − q_c) − phase_offset_rad`.
    /// - Planetary Fixed-Ring–Planet mesh (`carrier_joint = Some(c)`, `driving_joint = None`):
    ///   `δ = q_driven + ratio · q_c − phase_offset_rad`.
    GearMesh {
        /// Plain-language gear mesh label.
        name: String,
        /// Driving rotational joint index (`None` represents a fixed stationary ring gear).
        #[serde(default)]
        driving_joint: Option<usize>,
        /// Driven rotational joint index.
        driven_joint: usize,
        /// Optional planetary carrier joint index carrying `driven_joint`.
        #[serde(default)]
        carrier_joint: Option<usize>,
        /// Ideal kinematic gear ratio (`Z_driving / Z_driven`, negative for external reversing mesh).
        ratio: f64,
        /// Zero-load tooth phase offset in radians.
        #[serde(default)]
        phase_offset_rad: f64,
        /// Torsional tooth mesh stiffness in `N·m/rad` (referred to `driven_joint`).
        tooth_stiffness_nm_rad: f64,
        /// Full backlash deadband in radians (`0.0` = zero-backlash diamondoid preload).
        #[serde(default)]
        backlash_rad: f64,
        /// Relative mesh damping in `N·m·s/rad` (energy dissipated into `Q_mesh`).
        #[serde(default)]
        mesh_damping_nms_rad: f64,
        /// Optional periodic phase-resolved atomic contact envelope `[\delta_{\min}(\phi), \delta_{\max}(\phi)]`
        /// sampled directly from real atomic coordinates (for non-involute 90° orthogonal, bevel,
        /// crown, or cam gears so teeth stay locked in physical vdW contact at every phase angle).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        contact_profile: Option<GearMeshContactProfile>,
    },
    /// Compliant telescoping CNT Stewart-platform actuator strut.
    StewartStrut {
        /// Plain-language strut label.
        name: String,
        /// Assembly part controlled by this strut.
        part_id: u16,
        /// Base anchor point in Ångströms.
        base_anchor_a: [f64; 3],
        /// Platform anchor point in Ångströms.
        platform_anchor_a: [f64; 3],
        /// Axial spring stiffness in `N/m` (from `StewartGeometry` / `eutactic stiffness`).
        axial_stiffness_npm: f64,
        /// Axial viscous phonon damping in `N·s/m`.
        #[serde(default)]
        drag_coeff_ns_m: f64,
        /// Target equilibrium stroke in meters.
        #[serde(default)]
        stroke_target_m: f64,
        /// Initial stroke in meters.
        #[serde(default)]
        stroke_init_m: f64,
        /// Minimum physical stroke in meters.
        #[serde(default = "default_strut_min_m")]
        min_stroke_m: f64,
        /// Maximum physical stroke in meters.
        #[serde(default = "default_strut_max_m")]
        max_stroke_m: f64,
    },
    /// Monolithic compliant flexure joint (`U = 0.5 k2 q² + 0.25 k4 q⁴`).
    CompliantFlexure {
        /// Plain-language flexure label.
        name: String,
        /// Assembly part controlled by this flexure.
        part_id: u16,
        /// Optional parent joint index.
        #[serde(default)]
        parent_joint: Option<usize>,
        /// Flexure pivot / axis origin in Ångströms.
        axis_origin_a: [f64; 3],
        /// Flexure axis direction (rotation axis if `is_rotational`, else translation axis).
        axis_dir: [f64; 3],
        /// `true` = angular flexure (`rad`, `N·m/rad`), `false` = linear flexure (`m`, `N/m`).
        #[serde(default)]
        is_rotational: bool,
        /// Harmonic restoring stiffness (`N·m/rad` or `N/m`).
        stiffness_si: f64,
        /// Anharmonic quartic stiffening term (`N·m/rad³` or `N/m³`, from `fit_steric_pmf_anharmonic`).
        #[serde(default)]
        cubic_stiffness_si: f64,
        /// Viscous phonon drag (`N·m·s/rad` or `N·s/m`).
        #[serde(default)]
        drag_coeff_si: f64,
        /// Initial deflection (`rad` or `m`).
        #[serde(default)]
        q_init: f64,
        /// Initial velocity (`rad/s` or `m/s`).
        #[serde(default)]
        v_init: f64,
        /// Provenance of `stiffness_si` & `cubic_stiffness_si` (`HandTyped`, `CalibratedUff`, or `CalibratedDeltaNn`).
        #[serde(default)]
        calibration_source: ComplianceCalibrationSource,
    },
    /// Conservative steric hard-stop constraint wall applied to an existing primary joint.
    HardStop {
        /// Plain-language stop label.
        name: String,
        /// Primary joint index bounded by this stop.
        target_joint: usize,
        /// Lower bound (`rad` or `m`).
        min_q: f64,
        /// Upper bound (`rad` or `m`).
        max_q: f64,
        /// Quadratic wall stiffness (`N·m/rad` or `N/m`).
        wall_stiffness_si: f64,
        /// Quartic steric wall stiffening (`N·m/rad³` or `N/m³`).
        #[serde(default)]
        cubic_wall_si: f64,
    },
    /// Unconstrained 6-DOF free rigid body integrated via symplectic quaternion BAOAB
    /// (Dullweber–Leimkuhler–McLachlan) — restrained solely by real inter-part atomic contacts
    /// (e.g. CNT journal axles and hexagonal thrust caps) with zero invisible 1-DOF axis rails.
    FreeRigidBody {
        /// Plain-language body label.
        name: String,
        /// Assembly part controlled freely in 6-DOF space.
        part_id: u16,
        /// Nominal reference origin (`Å`) used for radial runout & axial play telemetry.
        #[serde(default)]
        reference_origin_a: [f64; 3],
        /// Nominal reference spin/drive axis unit vector (pure-axis drives apply torque about
        /// this axis without constraining any of the other 5 DOFs).
        #[serde(default = "default_z_axis")]
        reference_axis: [f64; 3],
        /// Translational Langevin phonon drag (`N·s/m`; `0.0` in pure NVE).
        #[serde(default)]
        drag_linear_ns_m: f64,
        /// Rotational Langevin phonon drag (`N·m·s/rad`; `0.0` in pure NVE).
        #[serde(default)]
        drag_rotational_nms_rad: f64,
        /// Initial COM offset from rest pose (`Å`).
        #[serde(default)]
        pos_init_a: [f64; 3],
        /// Initial linear velocity (`m/s`).
        #[serde(default)]
        vel_init_m_s: [f64; 3],
        /// Initial world-frame angular velocity (`rad/s`).
        #[serde(default)]
        omega_init_rad_s: [f64; 3],
        /// When `true`, external drives on this 6-DOF body apply pure axial **linear force** (`N`)
        /// along `reference_axis` (matching a promoted `PrismaticSlide`); when `false`, drives
        /// apply pure axial **rotational torque** (`N·m`) about `reference_axis`.
        #[serde(default)]
        drive_is_linear: bool,
    },
}

const fn default_z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

const fn default_pmf_harmonics() -> u32 {
    6
}

const fn default_radial_stiffness_npm() -> f64 {
    250.0
}

const fn default_pmf_period_a() -> f64 {
    2.46
}

const fn default_strut_min_m() -> f64 {
    -1.2e-9
}

const fn default_strut_max_m() -> f64 {
    1.2e-9
}

impl MachineJointSpec {
    /// Plain-language name of this joint or constraint.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::RevoluteBearing { name, .. }
            | Self::PrismaticSlide { name, .. }
            | Self::HelicalScrew { name, .. }
            | Self::GearMesh { name, .. }
            | Self::StewartStrut { name, .. }
            | Self::CompliantFlexure { name, .. }
            | Self::HardStop { name, .. }
            | Self::FreeRigidBody { name, .. } => name,
        }
    }

    /// Returns `true` if this specification owns a dynamic generalized coordinate `q` (or 6-DOF body).
    #[must_use]
    pub const fn is_primary_dof(&self) -> bool {
        !matches!(self, Self::GearMesh { .. } | Self::HardStop { .. })
    }

    /// Returns `true` if this joint is an unconstrained 6-DOF [`Self::FreeRigidBody`].
    #[must_use]
    pub const fn is_free_6dof(&self) -> bool {
        matches!(self, Self::FreeRigidBody { .. })
    }

    /// Returns `true` if this primary DOF is angular (`rad`).
    #[must_use]
    pub const fn is_rotational(&self) -> bool {
        match self {
            Self::RevoluteBearing { .. } | Self::HelicalScrew { .. } => true,
            Self::FreeRigidBody {
                drive_is_linear, ..
            } => !*drive_is_linear,
            Self::CompliantFlexure { is_rotational, .. } => *is_rotational,
            Self::PrismaticSlide { .. }
            | Self::StewartStrut { .. }
            | Self::GearMesh { .. }
            | Self::HardStop { .. } => false,
        }
    }

    /// Returns the controlled `part_id` for primary joints, or `None` for coupling constraints.
    #[must_use]
    pub const fn part_id(&self) -> Option<u16> {
        match self {
            Self::RevoluteBearing { part_id, .. }
            | Self::PrismaticSlide { part_id, .. }
            | Self::HelicalScrew { part_id, .. }
            | Self::StewartStrut { part_id, .. }
            | Self::CompliantFlexure { part_id, .. }
            | Self::FreeRigidBody { part_id, .. } => Some(*part_id),
            Self::GearMesh { .. } | Self::HardStop { .. } => None,
        }
    }

    /// Returns the optional parent joint index for hierarchical rigid-body composition.
    #[must_use]
    pub const fn parent_joint(&self) -> Option<usize> {
        match self {
            Self::RevoluteBearing { parent_joint, .. }
            | Self::PrismaticSlide { parent_joint, .. }
            | Self::HelicalScrew { parent_joint, .. }
            | Self::CompliantFlexure { parent_joint, .. } => *parent_joint,
            Self::StewartStrut { .. }
            | Self::GearMesh { .. }
            | Self::HardStop { .. }
            | Self::FreeRigidBody { .. } => None,
        }
    }
}

/// Closed static classification of external drive waveforms on a primary joint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JointDriveKind {
    /// Proportional velocity servo tracking target angular/linear speed.
    VelocityServo,
    /// Constant applied torque (`N·m`) or force (`N`).
    ConstantTorque,
    /// Sinusoidal harmonic excitation (`A · sin(2π f t)`).
    HarmonicOscillator,
}

impl JointDriveKind {
    /// Short plain-language UI label for the drive mode button.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::VelocityServo => "Servo",
            Self::ConstantTorque => "Torque",
            Self::HarmonicOscillator => "Harmonic",
        }
    }

    /// Next waveform in the UI cycling order (`Servo -> Torque -> Harmonic -> Servo`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::VelocityServo => Self::ConstantTorque,
            Self::ConstantTorque => Self::HarmonicOscillator,
            Self::HarmonicOscillator => Self::VelocityServo,
        }
    }
}

/// Closed static specification of external mechanical drives acting on machine joints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MachineDriveSpec {
    /// Constant external torque (`N·m`) or force (`N`) applied to `target_joint`.
    ConstantTorque {
        /// Plain-language drive name.
        name: String,
        /// Index into [`MachineSpec::joints`] (must be a primary DOF joint).
        target_joint: usize,
        /// Applied torque (`N·m`) or force (`N`).
        effort_si: f64,
    },
    /// Proportional velocity servo tracking `target_vel_si` (`rad/s` or `m/s`) up to `max_effort_si`.
    VelocityServo {
        /// Plain-language drive name.
        name: String,
        /// Index into [`MachineSpec::joints`].
        target_joint: usize,
        /// Target angular (`rad/s`) or linear (`m/s`) speed.
        target_vel_si: f64,
        /// Proportional gain (`N·m·s/rad` or `N·s/m`).
        kp_si: f64,
        /// Peak effort clamp (`N·m` or `N`).
        max_effort_si: f64,
    },
    /// Sinusoidal harmonic excitation `A · sin(2π f t + φ)`.
    HarmonicOscillator {
        /// Plain-language drive name.
        name: String,
        /// Index into [`MachineSpec::joints`].
        target_joint: usize,
        /// Effort amplitude (`N·m` or `N`).
        amplitude_si: f64,
        /// Drive frequency in Hertz (`Hz`).
        frequency_hz: f64,
        /// Initial phase in radians.
        #[serde(default)]
        phase_rad: f64,
    },
}

impl MachineDriveSpec {
    /// Plain-language drive label.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::ConstantTorque { name, .. }
            | Self::VelocityServo { name, .. }
            | Self::HarmonicOscillator { name, .. } => name,
        }
    }

    /// Target joint index in [`MachineSpec::joints`].
    #[must_use]
    pub const fn target_joint(&self) -> usize {
        match self {
            Self::ConstantTorque { target_joint, .. }
            | Self::VelocityServo { target_joint, .. }
            | Self::HarmonicOscillator { target_joint, .. } => *target_joint,
        }
    }
}

/// Optional Stewart 6-DOF workstation kinematics binding so the 6-DOF manipulator end-effector
/// and its 6 telescoping CNT inner struts co-simulate smoothly alongside rotary/prismatic joints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StewartWorkstationBinding {
    /// Exact Stewart platform geometry.
    pub geometry: StewartGeometry,
    /// Part ID of the mobile end-effector platform + chuck.
    pub platform_part_id: u16,
    /// Part IDs of the 6 telescoping inner CNT rods (order `0..6`).
    pub inner_strut_part_ids: [u16; 6],
    /// Part IDs of the 6 outer CNT sleeves (order `0..6`).
    pub outer_strut_part_ids: [u16; 6],
    /// Optional primary joint index whose angle/phase drives a smooth pick-and-place slew cycle.
    pub phase_driver_joint: Option<usize>,
    /// Lateral slew radius in Ångströms (`X/Y` oscillation amplitude during workstation operation).
    pub slew_radius_a: f64,
    /// Vertical Z-dip amplitude in Ångströms.
    pub z_stroke_a: f64,
}

/// Inter-part physics coupling mode for [`super::MultibodySimulation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MachinePhysicsMode {
    /// **Real-Time Atomic Contact (Default):** Evaluates true `C¹`-smooth shifted-force
    /// UFF/AIREBO Lennard-Jones & Pauli forces directly between exposed surface atoms of distinct
    /// rigid parts at their live transforms, projecting exact 3D wrenches onto every joint DOF.
    /// Idealized `GearMesh` springs, `HardStop` walls, and synthetic `pmf_amplitude_mev` barriers
    /// are bypassed so parts only transmit force, mesh, or stop when their atoms physically touch.
    #[default]
    AtomicContact,
    /// **Idealized Kinematic Couplings:** Evaluates analytical `GearMesh` (with phase-resolved
    /// `GearMeshContactProfile`), `HardStop`, and parameterized `pmf_amplitude_mev` barriers
    /// without live pairwise inter-part atomic force evaluation.
    IdealizedKinematic,
}

impl MachinePhysicsMode {
    /// Plain-language UI label for this physics mode.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AtomicContact => "Atomic Contact",
            Self::IdealizedKinematic => "Idealized",
        }
    }

    /// Toggles between `AtomicContact` and `IdealizedKinematic`.
    #[must_use]
    pub const fn toggle(self) -> Self {
        match self {
            Self::AtomicContact => Self::IdealizedKinematic,
            Self::IdealizedKinematic => Self::AtomicContact,
        }
    }
}

/// Complete declarative multibody simulation specification for an [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineSpec {
    /// Plain-language machine name.
    pub name: String,
    /// Inter-part physics coupling mode (`AtomicContact` default; `IdealizedKinematic` for analytical couplings).
    #[serde(default)]
    pub physics_mode: MachinePhysicsMode,
    /// Langevin thermal bath temperature in Kelvin (`0.0` = pure NVE conservative limit).
    #[serde(default = "default_temp_k")]
    pub temperature_k: f64,
    /// Integration timestep `Δt` in femtoseconds (default `25.0 fs`).
    #[serde(default = "default_dt_fs")]
    pub dt_fs: f64,
    /// Deterministic PRNG seed for reproducible thermal trajectories.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Ordered list of primary joints and coupling constraints.
    pub joints: Vec<MachineJointSpec>,
    /// External mechanical drives.
    #[serde(default)]
    pub drives: Vec<MachineDriveSpec>,
    /// Optional Stewart 6-DOF workstation binding.
    #[serde(default)]
    pub stewart_binding: Option<StewartWorkstationBinding>,
    /// Optional reduced-order covalent elastic modal bases attached to deformable sub-parts.
    #[serde(default)]
    pub modal_parts: Vec<ModalPartBasis>,
    /// Optional explicit 6-DOF working-fluid & feedstock molecular zones (`Ne`, `CH4`, `H2O`, `C2H2`, ...).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fluid_zones: Vec<FluidZoneSpec>,
}

const fn default_temp_k() -> f64 {
    300.0
}

const fn default_dt_fs() -> f64 {
    25.0
}

const fn default_seed() -> u64 {
    0xE07A_C71C_0011_0001
}

impl MachineSpec {
    /// Auto-synthesizes a ready-to-run [`MachineSpec`] from any [`Assembly`]'s existing
    /// [`KinematicMate`]s and `mate_couplings`, using physically grounded nanomechanical defaults.
    #[must_use]
    pub fn from_assembly_mates(assembly: &Assembly) -> Self {
        let mut joints = Vec::new();
        let mut mate_to_joint: Vec<Option<usize>> = vec![None; assembly.mates.len()];

        for (m_idx, mate) in assembly.mates.iter().enumerate() {
            let j_idx = joints.len();
            match mate {
                KinematicMate::Fixed { .. } => {}
                KinematicMate::Revolute {
                    name,
                    part_id,
                    axis_origin,
                    axis_dir,
                    angle_deg,
                    ..
                } => {
                    joints.push(MachineJointSpec::RevoluteBearing {
                        name: name.clone(),
                        part_id: *part_id,
                        parent_joint: None,
                        axis_origin_a: axis_origin.to_array(),
                        axis_dir: axis_dir.normalize_or(DVec3::Z).to_array(),
                        pmf_amplitude_mev: 14.0,
                        pmf_harmonics: 6,
                        radial_stiffness_npm: 260.0,
                        drag_coeff_nms_rad: 2.0e-31,
                        q_init_rad: angle_deg.to_radians(),
                        v_init_rad_s: 0.0,
                    });
                    mate_to_joint[m_idx] = Some(j_idx);
                }
                KinematicMate::Prismatic {
                    name,
                    part_id,
                    axis_dir,
                    offset_angstrom,
                    min_angstrom,
                    max_angstrom,
                } => {
                    joints.push(MachineJointSpec::PrismaticSlide {
                        name: name.clone(),
                        part_id: *part_id,
                        parent_joint: None,
                        axis_dir: axis_dir.normalize_or(DVec3::Z).to_array(),
                        pmf_amplitude_mev: 18.0,
                        pmf_period_a: 2.46,
                        lateral_stiffness_npm: 320.0,
                        drag_coeff_ns_m: 1.5e-13,
                        q_init_m: offset_angstrom * ANGSTROM_TO_M,
                        v_init_m_s: 0.0,
                        min_m: Some(min_angstrom * ANGSTROM_TO_M),
                        max_m: Some(max_angstrom * ANGSTROM_TO_M),
                    });
                    mate_to_joint[m_idx] = Some(j_idx);
                }
                KinematicMate::Helical {
                    name,
                    part_id,
                    axis_origin,
                    axis_dir,
                    pitch_angstrom,
                    turns,
                    ..
                } => {
                    joints.push(MachineJointSpec::HelicalScrew {
                        name: name.clone(),
                        part_id: *part_id,
                        parent_joint: None,
                        axis_origin_a: axis_origin.to_array(),
                        axis_dir: axis_dir.normalize_or(DVec3::Z).to_array(),
                        pitch_a_per_rev: *pitch_angstrom,
                        pmf_amplitude_mev: 20.0,
                        pmf_harmonics: 6,
                        drag_coeff_nms_rad: 2.5e-31,
                        q_init_rad: turns * TAU,
                        v_init_rad_s: 0.0,
                    });
                    mate_to_joint[m_idx] = Some(j_idx);
                }
            }
        }

        // Convert any Assembly mate_couplings into compliant GearMesh constraints.
        for c in &assembly.mate_couplings {
            if let (Some(Some(driver_j)), Some(Some(driven_j))) = (
                mate_to_joint.get(c.driver_mate_idx),
                mate_to_joint.get(c.follower_mate_idx),
            ) && joints[*driver_j].is_rotational()
                && joints[*driven_j].is_rotational()
            {
                joints.push(MachineJointSpec::GearMesh {
                    name: format!(
                        "Coupled Mesh ({} -> {})",
                        c.driver_mate_idx, c.follower_mate_idx
                    ),
                    driving_joint: Some(*driver_j),
                    driven_joint: *driven_j,
                    carrier_joint: None,
                    ratio: c.ratio,
                    phase_offset_rad: 0.0,
                    tooth_stiffness_nm_rad: 1.2e-17,
                    backlash_rad: 0.0,
                    mesh_damping_nms_rad: 1.0e-31,
                    contact_profile: None,
                });
            }
        }

        // Attach a default velocity servo to the first movable DOF if any exists.
        // For standalone rotational bearings, probe peak rigid-contact corrugation torque across
        // a compact angle grid so tight strained-shell bearings (e.g. S/N/O heteroatomic shells)
        // automatically receive enough rated effort to spin without stalling while keeping `kp_si`
        // strictly bounded by rotational inertia for explicit BAOAB stability.
        let mut drives = Vec::new();
        if let Some((idx, j)) = joints.iter().enumerate().find(|(_, j)| j.is_primary_dof()) {
            if j.is_rotational() {
                let target_vel_si: f64 = 3.0e10; // ~4.8 GHz
                let mut max_effort_si: f64 = 2.0e-18; // 2 nN·nm baseline
                let (origin_a, axis_dir) = match j {
                    MachineJointSpec::RevoluteBearing {
                        axis_origin_a,
                        axis_dir,
                        ..
                    }
                    | MachineJointSpec::HelicalScrew {
                        axis_origin_a,
                        axis_dir,
                        ..
                    } => (*axis_origin_a, *axis_dir),
                    _ => ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                };
                let has_gear_mesh = joints
                    .iter()
                    .any(|jj| matches!(jj, MachineJointSpec::GearMesh { .. }));
                let is_full_turn_bearing = assembly.mates.iter().any(|m| match m {
                    KinematicMate::Revolute {
                        part_id,
                        min_deg,
                        max_deg,
                        ..
                    } => Some(*part_id) == j.part_id() && (*max_deg - *min_deg) >= 359.0,
                    KinematicMate::Helical { part_id, .. } => Some(*part_id) == j.part_id(),
                    _ => false,
                });
                if !has_gear_mesh
                    && is_full_turn_bearing
                    && assembly.parts.len() >= 2
                    && assembly.atoms.len() <= 30_000
                    && let Some(pid) = j.part_id()
                    && let Some(peak_tau) =
                        Self::probe_rotary_corrugation_torque_nm(assembly, pid, origin_a, axis_dir)
                {
                    max_effort_si = max_effort_si.max(2.5 * peak_tau).min(2.5e-16);
                }
                let kp_desired = 1.25 * max_effort_si / target_vel_si;
                // `O_servo` is integrated analytically via `solve_exact_velocity_servo` inside
                // each inner `O` step (zero CFL limit), so even ultra-lightweight rotors receive
                // their full probed rated effort from rest without an explicit-Euler gain cap.
                let kp_si = kp_desired.max(1.0e-31);
                drives.push(MachineDriveSpec::VelocityServo {
                    name: format!("{} Drive", j.name()),
                    target_joint: idx,
                    target_vel_si,
                    kp_si,
                    max_effort_si,
                });
            } else {
                drives.push(MachineDriveSpec::HarmonicOscillator {
                    name: format!("{} Oscillator", j.name()),
                    target_joint: idx,
                    amplitude_si: 0.5e-9, // 0.5 nN
                    frequency_hz: 1.5e10,
                    phase_rad: 0.0,
                });
            }
        }

        let mut spec = Self {
            name: assembly.name.clone(),
            physics_mode: MachinePhysicsMode::AtomicContact,
            temperature_k: 300.0,
            dt_fs: 25.0,
            seed: default_seed(),
            joints,
            drives,
            stewart_binding: None,
            modal_parts: Vec::new(),
            fluid_zones: Vec::new(),
        };
        let _ = spec.calibrate_gear_meshes(assembly);
        spec
    }

    /// Fast 13-angle rigid-contact corrugation torque probe for sizing default rotary servo
    /// `max_effort_si` on arbitrary imported bearings without magic numbers.
    fn probe_rotary_corrugation_torque_nm(
        assembly: &Assembly,
        part_id: u16,
        axis_origin_a: [f64; 3],
        axis_dir: [f64; 3],
    ) -> Option<f64> {
        let n_parts = assembly.parts.len();
        let pid = usize::from(part_id);
        if pid >= n_parts || n_parts < 2 {
            return None;
        }
        let inertias = compute_part_inertias(assembly);
        let coms_a: Vec<DVec3> = (0..n_parts)
            .map(|p| {
                inertias
                    .get(p)
                    .map_or(DVec3::ZERO, |pi| DVec3::from_array(pi.center_of_mass_a))
            })
            .collect();
        let mut movable = vec![false; n_parts];
        movable[pid] = true;
        let mut engine =
            AtomicContactEngine::from_assembly(assembly, n_parts, &coms_a, &movable, false);
        let mut states: Vec<PartSpatialState> = (0..n_parts)
            .map(|p| PartSpatialState {
                transform: RigidTransform::IDENTITY,
                world_com_a: coms_a[p],
                linear_vel_ms: DVec3::ZERO,
                angular_vel_rad_s: DVec3::ZERO,
            })
            .collect();
        let orig = DVec3::from_array(axis_origin_a);
        let u = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
        let rest_com = states[pid].world_com_a;
        let mut peak_tau = 0.0_f64;
        // Prime/irrational-spaced angle grid covering both dense high-symmetry corrugation
        // peaks (up to 36-fold rings) and full-turn eccentricity without stroboscopic aliasing.
        for &deg in &[
            0.5_f64, 1.3, 2.2, 3.5, 5.1, 7.3, 10.2, 13.7, 17.9, 23.4, 31.1, 43.7, 61.3, 83.9,
            109.7, 139.3, 173.1, 227.3,
        ] {
            let rot = DQuat::from_axis_angle(u, deg.to_radians());
            let trans = orig - rot * orig;
            let tf = RigidTransform {
                rotation: rot,
                translation: trans,
            };
            states[pid].transform = tf;
            states[pid].world_com_a = tf.rotation * rest_com + tf.translation;
            let (_, w_short) = engine.evaluate_short_wrenches(&states);
            let t_s = w_short[pid].torque_cons_nm;
            let f_s = w_short[pid].force_cons_n;
            if engine
                .last_telemetry()
                .min_contact_dist_a
                .is_some_and(|d| d < 2.20)
            {
                // Hard steric stop / pawl collision encountered: never size a servo to smash a stop.
                return None;
            }
            let (_, w_long) = engine.evaluate_long_wrenches(&states);
            let t_l = w_long[pid].torque_cons_nm;
            let f_l = w_long[pid].force_cons_n;
            let r_com_m = (states[pid].world_com_a - orig) * ANGSTROM_TO_M;
            let tau_axis = u.dot(t_s + t_l + r_com_m.cross(f_s + f_l));
            peak_tau = peak_tau.max(tau_axis.abs());
        }
        peak_tau.is_finite().then_some(peak_tau)
    }

    /// Derives exact physical van der Waals tooth-contact deadbands (`backlash_rad` and
    /// `phase_offset_rad`) for every [`MachineJointSpec::GearMesh`] directly from the real atomic
    /// coordinates in `assembly`, eliminating hand-tuned magic numbers and phantom torque across
    /// empty air.
    ///
    /// Meshes whose parts are physically in range (`<= 3.5 Å` within a `±45°` tooth sweep) are
    /// updated in place; meshes with no physical overlap are reported as
    /// [`GearMeshContactStatus::NoPhysicalContact`] without inventing fake contact.
    pub fn calibrate_gear_meshes(&mut self, assembly: &Assembly) -> Vec<GearMeshContactAudit> {
        let initial = audit_gear_mesh_contacts(assembly, self);
        let inertias = compute_part_inertias(assembly);
        for rec in &initial {
            if matches!(
                rec.status,
                GearMeshContactStatus::Calibrated
                    | GearMeshContactStatus::PhantomGap { .. }
                    | GearMeshContactStatus::OverlapAtZero { .. }
            ) {
                let (k_phys, c_phys) = derive_physical_mesh_stiffness_and_damping(
                    assembly,
                    self,
                    &inertias,
                    rec.joint_index,
                );
                if let Some(MachineJointSpec::GearMesh {
                    backlash_rad,
                    phase_offset_rad,
                    tooth_stiffness_nm_rad,
                    mesh_damping_nms_rad,
                    contact_profile,
                    ..
                }) = self.joints.get_mut(rec.joint_index)
                {
                    *backlash_rad = rec.calibrated_backlash_rad;
                    *phase_offset_rad = rec.calibrated_phase_offset_rad;
                    *contact_profile = rec.calibrated_profile.clone();
                    if let Some(k) = k_phys
                        && *tooth_stiffness_nm_rad < k
                    {
                        *tooth_stiffness_nm_rad = k;
                    }
                    if let Some(c) = c_phys
                        && *mesh_damping_nms_rad < c
                    {
                        *mesh_damping_nms_rad = c;
                    }
                }
            }
        }
        audit_gear_mesh_contacts(assembly, self)
    }

    /// Returns `true` if any joint in this specification is an unconstrained 6-DOF
    /// [`MachineJointSpec::FreeRigidBody`].
    #[must_use]
    pub fn has_free_6dof(&self) -> bool {
        self.joints.iter().any(MachineJointSpec::is_free_6dof)
    }

    /// Promotes every root/child `RevoluteBearing`, `PrismaticSlide`, and `HelicalScrew` joint into
    /// an unconstrained 6-DOF [`MachineJointSpec::FreeRigidBody`] under
    /// [`MachinePhysicsMode::AtomicContact`], dropping analytical `GearMesh` springs & `HardStop`
    /// walls while preserving nominal reference axes, thermal drag, and pure-axis drives.
    #[must_use]
    pub fn promote_to_free_6dof(&self) -> Self {
        let mut new_joints = Vec::with_capacity(self.joints.len());
        let mut old_to_new: Vec<Option<usize>> = vec![None; self.joints.len()];
        let is_stewart_ik_part = |pid: u16| -> bool {
            self.stewart_binding.as_ref().is_some_and(|b| {
                b.platform_part_id == pid
                    || b.outer_strut_part_ids.contains(&pid)
                    || b.inner_strut_part_ids.contains(&pid)
            })
        };

        for (old_idx, joint) in self.joints.iter().enumerate() {
            if joint.part_id().is_some_and(is_stewart_ik_part) && joint.is_primary_dof() {
                // Parts explicitly posed by closed-loop 6-DOF Stewart IK are restrained by the
                // 6 telescoping struts (and excluded from `AtomicContactEngine`), so keep their
                // phase-driver joint intact instead of releasing an unrestrained floating body.
                old_to_new[old_idx] = Some(new_joints.len());
                new_joints.push(joint.clone());
                continue;
            }
            match joint {
                MachineJointSpec::RevoluteBearing {
                    name,
                    part_id,
                    axis_origin_a,
                    axis_dir,
                    drag_coeff_nms_rad,
                    v_init_rad_s,
                    ..
                } => {
                    let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
                    // Convert rotational drag into physically commensurate translational phonon
                    // drag (`drag_lin ≈ drag_rot / R_gyr²` with typical ~2.2 nm nanogear R_gyr
                    // so translational & rotational relaxation times match: τ_lin ≈ τ_rot ~ 100 ps).
                    let drag_lin = if *drag_coeff_nms_rad > 0.0 {
                        (*drag_coeff_nms_rad / 5.0e-18).clamp(1.0e-14, 5.0e-13)
                    } else {
                        0.0
                    };
                    old_to_new[old_idx] = Some(new_joints.len());
                    new_joints.push(MachineJointSpec::FreeRigidBody {
                        name: name.clone(),
                        part_id: *part_id,
                        reference_origin_a: *axis_origin_a,
                        reference_axis: axis.to_array(),
                        drag_linear_ns_m: drag_lin,
                        drag_rotational_nms_rad: *drag_coeff_nms_rad,
                        pos_init_a: [0.0, 0.0, 0.0],
                        vel_init_m_s: [0.0, 0.0, 0.0],
                        omega_init_rad_s: (axis * *v_init_rad_s).to_array(),
                        drive_is_linear: false,
                    });
                }
                MachineJointSpec::HelicalScrew {
                    name,
                    part_id,
                    axis_origin_a,
                    axis_dir,
                    drag_coeff_nms_rad,
                    v_init_rad_s,
                    ..
                } => {
                    let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
                    let drag_lin = if *drag_coeff_nms_rad > 0.0 {
                        (*drag_coeff_nms_rad / 1.0e-18).clamp(1.0e-14, 1.0e-11)
                    } else {
                        0.0
                    };
                    old_to_new[old_idx] = Some(new_joints.len());
                    new_joints.push(MachineJointSpec::FreeRigidBody {
                        name: name.clone(),
                        part_id: *part_id,
                        reference_origin_a: *axis_origin_a,
                        reference_axis: axis.to_array(),
                        drag_linear_ns_m: drag_lin,
                        drag_rotational_nms_rad: *drag_coeff_nms_rad,
                        pos_init_a: [0.0, 0.0, 0.0],
                        vel_init_m_s: [0.0, 0.0, 0.0],
                        omega_init_rad_s: (axis * *v_init_rad_s).to_array(),
                        drive_is_linear: false,
                    });
                }
                MachineJointSpec::PrismaticSlide {
                    name,
                    part_id,
                    axis_dir,
                    drag_coeff_ns_m,
                    q_init_m,
                    v_init_m_s,
                    ..
                } => {
                    let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
                    let drag_rot = if *drag_coeff_ns_m > 0.0 {
                        (*drag_coeff_ns_m * 1.0e-18).clamp(1.0e-32, 1.0e-29)
                    } else {
                        0.0
                    };
                    let init_pos_a = axis * (*q_init_m / ANGSTROM_TO_M);
                    old_to_new[old_idx] = Some(new_joints.len());
                    new_joints.push(MachineJointSpec::FreeRigidBody {
                        name: name.clone(),
                        part_id: *part_id,
                        reference_origin_a: [0.0, 0.0, 0.0],
                        reference_axis: axis.to_array(),
                        drag_linear_ns_m: *drag_coeff_ns_m,
                        drag_rotational_nms_rad: drag_rot,
                        pos_init_a: init_pos_a.to_array(),
                        vel_init_m_s: (axis * *v_init_m_s).to_array(),
                        omega_init_rad_s: [0.0, 0.0, 0.0],
                        drive_is_linear: true,
                    });
                }
                MachineJointSpec::FreeRigidBody { .. }
                | MachineJointSpec::StewartStrut { .. }
                | MachineJointSpec::CompliantFlexure { .. } => {
                    old_to_new[old_idx] = Some(new_joints.len());
                    let mut cloned = joint.clone();
                    if let MachineJointSpec::CompliantFlexure { parent_joint, .. } = &mut cloned {
                        *parent_joint = parent_joint
                            .and_then(|pj| old_to_new.get(pj).and_then(|o| *o))
                            .filter(|&new_pj| {
                                new_joints
                                    .get(new_pj)
                                    .is_some_and(|j| j.is_primary_dof() && !j.is_free_6dof())
                            });
                    }
                    new_joints.push(cloned);
                }
                // Analytical `GearMesh` springs & `HardStop` walls are dropped in Free 6-DOF mode.
                MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => {}
            }
        }

        let mut new_drives = Vec::with_capacity(self.drives.len());
        for drive in &self.drives {
            if let Some(Some(new_tj)) = old_to_new.get(drive.target_joint()) {
                let mut cloned = drive.clone();
                match &mut cloned {
                    MachineDriveSpec::ConstantTorque { target_joint, .. }
                    | MachineDriveSpec::VelocityServo { target_joint, .. }
                    | MachineDriveSpec::HarmonicOscillator { target_joint, .. } => {
                        *target_joint = *new_tj;
                    }
                }
                new_drives.push(cloned);
            }
        }

        Self {
            name: self.name.clone(),
            physics_mode: MachinePhysicsMode::AtomicContact,
            temperature_k: self.temperature_k,
            dt_fs: self.dt_fs.min(15.0),
            seed: self.seed,
            joints: new_joints,
            drives: new_drives,
            stewart_binding: self.stewart_binding.clone(),
            modal_parts: self.modal_parts.clone(),
            fluid_zones: self.fluid_zones.clone(),
        }
    }

    /// Returns `true` when at least one explicit working-fluid zone is declared.
    #[must_use]
    pub fn has_fluid_zones(&self) -> bool {
        !self.fluid_zones.is_empty()
    }

    /// Returns `true` when at least one part carries covalent modal elasticity (`modal_parts`).
    #[must_use]
    pub fn has_modal_elasticity(&self) -> bool {
        self.modal_parts.iter().any(|m| !m.modes.is_empty())
    }

    /// Counts `CompliantFlexure` joints whose stiffness has been atomistically calibrated.
    #[must_use]
    pub fn calibrated_flexure_count(&self) -> usize {
        self.joints
            .iter()
            .filter(|j| {
                matches!(
                    j,
                    MachineJointSpec::CompliantFlexure {
                        calibration_source,
                        ..
                    } if calibration_source.is_calibrated()
                )
            })
            .count()
    }

    /// Counts `CompliantFlexure` joints still using unverified hand-typed stiffness constants.
    #[must_use]
    pub fn unverified_flexure_count(&self) -> usize {
        self.joints
            .iter()
            .filter(|j| {
                matches!(
                    j,
                    MachineJointSpec::CompliantFlexure {
                        calibration_source,
                        ..
                    } if !calibration_source.is_calibrated()
                )
            })
            .count()
    }
}

/// Summary of one auto-calibrated [`MachineJointSpec::CompliantFlexure`] joint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlexureCalibrationSummary {
    /// Index into `MachineSpec::joints`.
    pub joint_index: usize,
    /// Plain-language joint name.
    pub joint_name: String,
    /// Calibrated harmonic stiffness (`N·m/rad` or `N/m`).
    pub stiffness_si: f64,
    /// Calibrated quartic anharmonic stiffening (`N·m/rad³` or `N/m³`).
    pub cubic_stiffness_si: f64,
    /// Active phonon drag (`N·m·s/rad` or `N·s/m`).
    pub drag_coeff_si: f64,
    /// Natural resonant frequency (`GHz`).
    pub resonant_freq_ghz: f64,
    /// Calibration provenance (`CalibratedUff` or `CalibratedDeltaNn`).
    pub calibration_source: ComplianceCalibrationSource,
}

/// Auto-calibrates every [`MachineJointSpec::CompliantFlexure`] inside `spec` directly from real
/// atomic coordinates via 4-point symmetric constrained FIRE relaxation (`UFF` or `Two-Scale Δ-NN`),
/// replacing hand-typed or omitted `stiffness_si` & `cubic_stiffness_si` values and tagging each
/// joint with its exact [`ComplianceCalibrationSource`].
pub fn calibrate_machine_compliance(
    assembly: &Assembly,
    spec: &mut MachineSpec,
    cfg: &FlexureProbeConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<Vec<FlexureCalibrationSummary>, StiffnessProbeError> {
    let mut summaries = Vec::new();
    let temp_k = spec.temperature_k;
    for (j_idx, joint) in spec.joints.iter_mut().enumerate() {
        let MachineJointSpec::CompliantFlexure {
            name,
            part_id,
            axis_origin_a,
            axis_dir,
            is_rotational,
            stiffness_si,
            cubic_stiffness_si,
            drag_coeff_si,
            calibration_source,
            ..
        } = joint
        else {
            continue;
        };

        let cal = if let Some(d) = delta {
            probe_flexure_axis_compliance_with_delta(
                assembly,
                *part_id,
                *axis_origin_a,
                *axis_dir,
                *is_rotational,
                cfg,
                d,
            )?
        } else {
            probe_flexure_axis_compliance(
                assembly,
                *part_id,
                *axis_origin_a,
                *axis_dir,
                *is_rotational,
                cfg,
            )?
        };

        *stiffness_si = cal.stiffness_si;
        *cubic_stiffness_si = cal.cubic_stiffness_si;
        if *drag_coeff_si <= 0.0 && temp_k > 0.0 {
            *drag_coeff_si = cal.recommended_drag_si;
        }
        *calibration_source = cal.calibration_source.clone();

        summaries.push(FlexureCalibrationSummary {
            joint_index: j_idx,
            joint_name: name.clone(),
            stiffness_si: *stiffness_si,
            cubic_stiffness_si: *cubic_stiffness_si,
            drag_coeff_si: *drag_coeff_si,
            resonant_freq_ghz: cal.resonant_freq_ghz,
            calibration_source: cal.calibration_source,
        });
    }
    Ok(summaries)
}

/// Extracts Craig–Bampton FIRE-relaxed covalent elastic modes for the selected `part_ids` (or all
/// movable non-frozen parts in `spec` if `part_ids` is empty) and attaches them to `spec.modal_parts`.
pub fn enable_modal_elasticity(
    assembly: &Assembly,
    spec: &mut MachineSpec,
    part_ids: &[u16],
    cfg: &ModalElasticConfig,
    delta: Option<&TwoScaleDeltaPotential>,
) -> Result<Vec<ModalPartBasis>, StiffnessProbeError> {
    let targets: Vec<u16> = if part_ids.is_empty() {
        let mut ids = Vec::new();
        for joint in &spec.joints {
            if let Some(pid) = joint.part_id()
                && !ids.contains(&pid)
                && !assembly.parts.iter().any(|p| p.id == pid && p.frozen)
            {
                ids.push(pid);
            }
        }
        ids
    } else {
        part_ids.to_vec()
    };

    let mut bases = Vec::with_capacity(targets.len());
    for pid in targets {
        // Infer natural spin/motion axis from any matching joint so cylindrical modes align cleanly.
        let inferred_axis = spec.joints.iter().find_map(|j| match j {
            MachineJointSpec::RevoluteBearing {
                part_id, axis_dir, ..
            }
            | MachineJointSpec::HelicalScrew {
                part_id, axis_dir, ..
            }
            | MachineJointSpec::CompliantFlexure {
                part_id, axis_dir, ..
            } if *part_id == pid => Some(*axis_dir),
            MachineJointSpec::FreeRigidBody {
                part_id,
                reference_axis,
                ..
            } if *part_id == pid => Some(*reference_axis),
            _ => None,
        });
        let part_cfg = ModalElasticConfig {
            reference_axis: cfg.reference_axis.or(inferred_axis),
            ..*cfg
        };
        let basis = if let Some(d) = delta {
            compute_part_elastic_modes_with_delta(assembly, pid, &part_cfg, d)?
        } else {
            compute_part_elastic_modes(assembly, pid, &part_cfg)?
        };
        if !basis.modes.is_empty() {
            bases.push(basis);
        }
    }
    spec.modal_parts = bases.clone();
    Ok(bases)
}

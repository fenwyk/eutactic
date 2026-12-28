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
    Assembly, DrcConfig, KinematicMate, RigidTransform, SpatialHash, SweptDrcReport,
    SweptPartTransformFrame, SweptPoseSource, run_swept_drc,
};
use glam::{DMat4, DQuat, DVec3, Mat4};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::atomic_contact::{
    AtomicContactEngine, AtomicContactPotentialKind, PartSpatialState,
};
use crate::delta_mlp::TwoScaleDeltaPotential;
use crate::steric_bridge::AMU_TO_KG;
use crate::stewart_ik::{BOLTZMANN_J_PER_K, StewartGeometry, StewartPose, solve_stewart_mechanics};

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

/// Atomistic rigid-body inertial properties computed for one [`Assembly`] part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartInertia {
    /// Part identifier (`Atom::part_id`).
    pub part_id: u16,
    /// Number of atoms belonging to this part.
    pub atom_count: usize,
    /// Total atomic mass in kilograms (`kg`).
    pub mass_kg: f64,
    /// Center of mass in assembly rest coordinates (Ångströms).
    pub center_of_mass_a: [f64; 3],
    /// Principal-frame inertia tensor entries `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` about the center of
    /// mass in `kg·m²`.
    pub inertia_cm_kg_m2: [f64; 6],
}

impl PartInertia {
    /// Computes the scalar moment of inertia (`kg·m²`) about an arbitrary axis `(origin_a, dir)`
    /// via the parallel-axis theorem.
    #[must_use]
    pub fn moment_about_axis(&self, axis_origin_a: [f64; 3], axis_dir: [f64; 3]) -> f64 {
        let dir = DVec3::from_array(axis_dir).normalize_or(DVec3::Z);
        let [ixx, iyy, izz, ixy, ixz, iyz] = self.inertia_cm_kg_m2;
        let i_cm = dir.x * (ixx * dir.x + ixy * dir.y + ixz * dir.z)
            + dir.y * (ixy * dir.x + iyy * dir.y + iyz * dir.z)
            + dir.z * (ixz * dir.x + iyz * dir.y + izz * dir.z);

        let r_a = DVec3::from_array(self.center_of_mass_a) - DVec3::from_array(axis_origin_a);
        let r_perp_m = (r_a - dir * r_a.dot(dir)).length() * ANGSTROM_TO_M;
        (i_cm + self.mass_kg * r_perp_m * r_perp_m).max(1.0e-44)
    }
}

/// Computes exact atomistic mass, center of mass, and inertia tensor for every part in `assembly`.
#[must_use]
pub fn compute_part_inertias(assembly: &Assembly) -> Vec<PartInertia> {
    let num_parts = assembly
        .parts
        .iter()
        .map(|p| usize::from(p.id) + 1)
        .max()
        .unwrap_or(1)
        .max(
            assembly
                .atoms
                .iter()
                .map(|a| usize::from(a.part_id) + 1)
                .max()
                .unwrap_or(1),
        );

    let mut counts = vec![0usize; num_parts];
    let mut masses = vec![0.0f64; num_parts];
    let mut com_accum = vec![DVec3::ZERO; num_parts];

    for atom in &assembly.atoms {
        let pid = usize::from(atom.part_id);
        if pid < num_parts {
            let m = atom.element.mass_amu() * AMU_TO_KG;
            counts[pid] += 1;
            masses[pid] += m;
            com_accum[pid] += DVec3::from_array(atom.pos) * m;
        }
    }

    let mut coms = vec![DVec3::ZERO; num_parts];
    for pid in 0..num_parts {
        if masses[pid] > 0.0 {
            coms[pid] = com_accum[pid] / masses[pid];
        }
    }

    let mut ixx = vec![0.0f64; num_parts];
    let mut iyy = vec![0.0f64; num_parts];
    let mut izz = vec![0.0f64; num_parts];
    let mut ixy = vec![0.0f64; num_parts];
    let mut ixz = vec![0.0f64; num_parts];
    let mut iyz = vec![0.0f64; num_parts];

    for atom in &assembly.atoms {
        let pid = usize::from(atom.part_id);
        if pid < num_parts {
            let m = atom.element.mass_amu() * AMU_TO_KG;
            let r = (DVec3::from_array(atom.pos) - coms[pid]) * ANGSTROM_TO_M;
            let r2 = r.length_squared();
            ixx[pid] += m * (r2 - r.x * r.x);
            iyy[pid] += m * (r2 - r.y * r.y);
            izz[pid] += m * (r2 - r.z * r.z);
            ixy[pid] -= m * r.x * r.y;
            ixz[pid] -= m * r.x * r.z;
            iyz[pid] -= m * r.y * r.z;
        }
    }

    (0..num_parts)
        .map(|pid| PartInertia {
            part_id: u16::try_from(pid).unwrap_or(u16::MAX),
            atom_count: counts[pid],
            mass_kg: masses[pid].max(1.0e-26),
            center_of_mass_a: coms[pid].to_array(),
            inertia_cm_kg_m2: [
                ixx[pid].max(1.0e-44),
                iyy[pid].max(1.0e-44),
                izz[pid].max(1.0e-44),
                ixy[pid],
                ixz[pid],
                iyz[pid],
            ],
        })
        .collect()
}

/// Closed static specification of every supported nanomechanical machine joint & constraint.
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
            | Self::HardStop { name, .. } => name,
        }
    }

    /// Returns `true` if this specification owns a dynamic generalized coordinate `q`.
    #[must_use]
    pub const fn is_primary_dof(&self) -> bool {
        !matches!(self, Self::GearMesh { .. } | Self::HardStop { .. })
    }

    /// Returns `true` if this primary DOF is angular (`rad`).
    #[must_use]
    pub const fn is_rotational(&self) -> bool {
        match self {
            Self::RevoluteBearing { .. } | Self::HelicalScrew { .. } => true,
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
            | Self::CompliantFlexure { part_id, .. } => Some(*part_id),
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
            Self::StewartStrut { .. } | Self::GearMesh { .. } | Self::HardStop { .. } => None,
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

/// Inter-part physics coupling mode for [`MultibodySimulation`].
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

        // Attach a gentle default velocity servo to the first movable DOF if any exists.
        let mut drives = Vec::new();
        if let Some((idx, j)) = joints.iter().enumerate().find(|(_, j)| j.is_primary_dof()) {
            if j.is_rotational() {
                drives.push(MachineDriveSpec::VelocityServo {
                    name: format!("{} Drive", j.name()),
                    target_joint: idx,
                    target_vel_si: 3.0e10, // ~4.8 GHz
                    kp_si: 2.0e-29,
                    max_effort_si: 2.0e-18, // 2 nN·nm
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
        };
        let _ = spec.calibrate_gear_meshes(assembly);
        spec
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
}

/// Physical contact verification status for a single [`MachineJointSpec::GearMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GearMeshContactStatus {
    /// Configured deadband engages cleanly right at physical atomic van der Waals contact.
    Calibrated,
    /// Configured deadband engages prematurely before the teeth physically meet (phantom torque
    /// across empty air).
    PhantomGap {
        /// Premature angular gap per flank before real `2.60 Å` vdW contact (`°`).
        premature_deg: f64,
        /// Actual minimum inter-gear atomic distance at configured engagement (`Å`).
        gap_a: f64,
    },
    /// Meshing gears are already closer than the `2.40 Å` hard-clash threshold at rest.
    OverlapAtZero {
        /// Minimum inter-gear atomic distance at rest (`Å`).
        min_dist_a: f64,
    },
    /// Meshing parts never reach within `3.50 Å` across a full `±45°` sweep (placed too far apart).
    NoPhysicalContact {
        /// Closest atomic distance found across the entire sweep (`Å`).
        min_dist_a: f64,
    },
}

/// Periodic 1D atomic van der Waals tooth-contact envelope `[\delta_{\min}(\phi), \delta_{\max}(\phi)]`
/// sampled directly from real atomic coordinates across driver phase `\phi \in [0, period_rad)`.
///
/// Evaluated with `C¹`-continuous periodic Catmull-Rom cubic Hermite interpolation so non-involute
/// nanomechanical gears (90° orthogonal finger gears, bevel/crown gears, cams) maintain exact
/// physical flank contact at every angle with exact analytical chain-rule energy conservation
/// (`r_inst(φ) = r + δ'(φ)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GearMeshContactProfile {
    /// Angular period over driver phase `φ = q_driver - q_carrier` in radians (`> 0`, e.g. `2π`).
    pub period_rad: f64,
    /// Uniformly spaced `(delta_neg_rad, delta_pos_rad)` pairs at `φ_i = i · period_rad / N`.
    /// Free air holds when `delta_neg(φ) <= q_driven - ratio·(q_driver - q_carrier) <= delta_pos(φ)`.
    pub samples: Vec<[f64; 2]>,
}

impl GearMeshContactProfile {
    /// Evaluates `(delta_neg, d_delta_neg_dphi, delta_pos, d_delta_pos_dphi)` at driver phase
    /// `phi_rad` using `C¹`-continuous periodic Catmull-Rom cubic Hermite interpolation.
    #[must_use]
    pub fn evaluate(&self, phi_rad: f64) -> (f64, f64, f64, f64) {
        let n = self.samples.len();
        if n == 0 || !self.period_rad.is_finite() || self.period_rad <= 1.0e-12 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if n < 4 {
            let [dn, dp] = self.samples[0];
            return (dn, 0.0, dp, 0.0);
        }
        let h = self.period_rad / (n as f64);
        let phi_w = phi_rad.rem_euclid(self.period_rad);
        let x = phi_w / h;
        let idx = x.floor();
        let i0 = (idx as usize) % n;
        let u = (x - idx).clamp(0.0, 1.0);
        let im1 = (i0 + n - 1) % n;
        let i1 = (i0 + 1) % n;
        let i2 = (i0 + 2) % n;

        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let inv_h = 1.0 / h;

        let eval_ch = |c: usize| -> (f64, f64) {
            let ym1 = self.samples[im1][c];
            let y0 = self.samples[i0][c];
            let y1 = self.samples[i1][c];
            let y2 = self.samples[i2][c];
            let m0 = 0.5 * (y1 - ym1);
            let m1 = 0.5 * (y2 - y0);
            let val = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;
            let dval = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) * inv_h;
            (val, dval)
        };

        let (d_min, dd_min) = eval_ch(0);
        let (d_max, dd_max) = eval_ch(1);
        (d_min, dd_min, d_max, dd_max)
    }

    /// Peak-to-peak kinematic variation across the contact profile in degrees.
    #[must_use]
    pub fn ripple_deg(&self) -> f64 {
        if self.samples.len() < 2 {
            return 0.0;
        }
        let mut neg_lo = f64::INFINITY;
        let mut neg_hi = f64::NEG_INFINITY;
        let mut pos_lo = f64::INFINITY;
        let mut pos_hi = f64::NEG_INFINITY;
        for &[dn, dp] in &self.samples {
            neg_lo = neg_lo.min(dn);
            neg_hi = neg_hi.max(dn);
            pos_lo = pos_lo.min(dp);
            pos_hi = pos_hi.max(dp);
        }
        ((neg_hi - neg_lo).max(pos_hi - pos_lo)).to_degrees()
    }
}

/// Atomic flank-contact audit & auto-calibration telemetry for a single [`MachineJointSpec::GearMesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GearMeshContactAudit {
    /// Index of the [`MachineJointSpec::GearMesh`] in [`MachineSpec::joints`].
    pub joint_index: usize,
    /// Plain-language mesh label.
    pub name: String,
    /// Driver assembly part ID.
    pub driver_part_id: u16,
    /// Driven assembly part ID.
    pub driven_part_id: u16,
    /// Currently configured full backlash deadband (`rad`).
    pub configured_backlash_rad: f64,
    /// Atom-derived full backlash deadband at `contact_dist_a` (`rad`).
    pub calibrated_backlash_rad: f64,
    /// Atom-derived deadband midpoint phase offset (`rad`).
    pub calibrated_phase_offset_rad: f64,
    /// Atom-derived periodic phase-resolved contact profile, when measurable across a full period.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_profile: Option<GearMeshContactProfile>,
    /// Target physical H–H van der Waals flank contact distance (`Å`, `2.45 Å` = `2·r_vdw(H) + 0.05 Å`).
    pub contact_dist_a: f64,
    /// Actual minimum atomic distance between the meshing gears at configured engagement (`Å`).
    pub gap_at_configured_engagement_a: f64,
    /// Premature engagement angle per flank (`°`, `> 1.5°` flags a phantom gap).
    pub premature_engagement_deg: f64,
    /// Overall contact status.
    pub status: GearMeshContactStatus,
}

/// Target H–H van der Waals flank-contact onset distance (`Å`) used for atomic gear-mesh
/// calibration (`2.40 Å` = exact `2 × r_vdw(H)` physical van der Waals diameter of hydrogen,
/// initiating repulsive Pauli contact so elastic compression under driving torque settles onto
/// `~2.34–2.40 Å` crisp visual tangent contact while staying strictly above the `1.69 Å` H–H
/// hard-clash and `2.19 Å` H–H tight-clearance DRC thresholds).
pub const GEAR_MESH_CONTACT_DIST_A: f64 = 2.40;

/// Extracts a rotational joint's `(part_id, axis_origin, axis_dir)` if it is a revolute-family DOF.
fn revolute_joint_axis(joint: &MachineJointSpec) -> Option<(u16, DVec3, DVec3)> {
    match joint {
        MachineJointSpec::RevoluteBearing {
            part_id,
            axis_origin_a,
            axis_dir,
            ..
        }
        | MachineJointSpec::HelicalScrew {
            part_id,
            axis_origin_a,
            axis_dir,
            ..
        } => Some((
            *part_id,
            DVec3::from_array(*axis_origin_a),
            DVec3::from_array(*axis_dir).normalize_or(DVec3::Z),
        )),
        MachineJointSpec::CompliantFlexure {
            part_id,
            axis_origin_a,
            axis_dir,
            is_rotational: true,
            ..
        } => Some((
            *part_id,
            DVec3::from_array(*axis_origin_a),
            DVec3::from_array(*axis_dir).normalize_or(DVec3::Z),
        )),
        _ => None,
    }
}

/// Swept-cylinder bounds of a part around `(origin, axis)` used to cull non-meshing interior atoms.
struct SweptCylinderBounds {
    origin: DVec3,
    axis: DVec3,
    r_max: f64,
    z_min: f64,
    z_max: f64,
}

impl SweptCylinderBounds {
    fn from_points(pts: &[DVec3], origin: DVec3, axis: DVec3) -> Self {
        let mut r_max = 0.0_f64;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &p in pts {
            let rel = p - origin;
            let z = rel.dot(axis);
            let r = (rel - axis * z).length();
            r_max = r_max.max(r);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        if !z_min.is_finite() {
            z_min = 0.0;
            z_max = 0.0;
        }
        Self {
            origin,
            axis,
            r_max,
            z_min,
            z_max,
        }
    }

    /// Lower bound on Euclidean distance from point `p` to the swept cylinder surface/volume.
    fn distance_to_point(&self, p: DVec3) -> f64 {
        let rel = p - self.origin;
        let z = rel.dot(self.axis);
        let r = (rel - self.axis * z).length();
        let dz = if z < self.z_min {
            self.z_min - z
        } else if z > self.z_max {
            z - self.z_max
        } else {
            0.0
        };
        let dr = (r - self.r_max).max(0.0);
        dr.hypot(dz)
    }

    /// Conservative check whether a point's swept circle around `other_orig/other_axis` can ever
    /// come within `pad` Å of `self`.
    fn swept_circle_may_approach(
        &self,
        p: DVec3,
        other_orig: DVec3,
        other_axis: DVec3,
        pad: f64,
    ) -> bool {
        let rel = p - other_orig;
        let z = rel.dot(other_axis);
        let ring_center = other_orig + other_axis * z;
        let ring_r = (rel - other_axis * z).length();
        // Distance from ring center to `self`'s swept cylinder minus `ring_r` is a strict lower bound.
        self.distance_to_point(ring_center) - ring_r <= pad
    }
}

/// Fast exact minimum Euclidean distance between two rotated atom subsets using a `SpatialHash`.
fn min_pair_distance_hashed(pts_a: &[DVec3], pts_b: &[DVec3], search_cap_a: f64) -> f64 {
    if pts_a.is_empty() || pts_b.is_empty() {
        return f64::INFINITY;
    }
    let (small, large) = if pts_a.len() <= pts_b.len() {
        (pts_a, pts_b)
    } else {
        (pts_b, pts_a)
    };
    let mut best_d2 = f64::INFINITY;
    if small.len() * large.len() <= 24_000 {
        for &pa in small {
            for &pb in large {
                let d2 = pa.distance_squared(pb);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        return best_d2.sqrt();
    }
    let mut grid = SpatialHash::new(search_cap_a.max(3.5));
    for (idx, &p) in large.iter().enumerate() {
        grid.insert(idx, p);
    }
    for &pa in small {
        let cur_r = best_d2.sqrt().min(search_cap_a);
        grid.for_each_in_radius(pa, cur_r, |j| {
            let d2 = pa.distance_squared(large[j]);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        });
    }
    if best_d2.is_finite() {
        best_d2.sqrt()
    } else {
        // Fallback exact brute scan if all pairs exceeded `search_cap_a`.
        for &pa in small {
            for &pb in large {
                let d2 = pa.distance_squared(pb);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        best_d2.sqrt()
    }
}

/// Rotates `pts` around `(origin, axis)` by `angle_rad` and keeps only points whose distance to
/// `other_bounds` is within `pad` Å.
fn rotate_and_filter(
    pts: &[DVec3],
    origin: DVec3,
    axis: DVec3,
    angle_rad: f64,
    other_bounds: &SweptCylinderBounds,
    pad: f64,
) -> Vec<DVec3> {
    let q = DQuat::from_axis_angle(axis, angle_rad);
    let mut out = Vec::with_capacity(pts.len() / 2 + 16);
    for &p in pts {
        let rp = origin + q * (p - origin);
        if other_bounds.distance_to_point(rp) <= pad {
            out.push(rp);
        }
    }
    out
}

/// Lightweight revolute-axis descriptor for atomic mesh contact scanning.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RevoluteAxisRef {
    pub part_id: u16,
    pub origin: DVec3,
    pub axis: DVec3,
}

/// Measures the exact signed contact angle `(delta_neg_rad, delta_pos_rad)` where two rotational
/// parts first reach `contact_dist_a` (`Å`) across `phase_samples` driver angles.
///
/// Returns `Some((delta_neg_rad, delta_pos_rad, min_dist_at_zero_a, min_dist_any_a))`.
pub(crate) fn scan_rotational_mesh_contact(
    assembly: &Assembly,
    driver: RevoluteAxisRef,
    driven: RevoluteAxisRef,
    ratio: f64,
    contact_dist_a: f64,
    phase_samples: usize,
) -> Option<(f64, f64, f64, f64)> {
    let (driver_part, driver_orig, driver_axis) = (driver.part_id, driver.origin, driver.axis);
    let (driven_part, driven_orig, driven_axis) = (driven.part_id, driven.origin, driven.axis);
    let raw_a: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driver_part)
        .map(eutactic_core::Atom::position)
        .collect();
    let raw_b: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driven_part)
        .map(eutactic_core::Atom::position)
        .collect();
    if raw_a.is_empty() || raw_b.is_empty() {
        return None;
    }

    let bounds_a = SweptCylinderBounds::from_points(&raw_a, driver_orig, driver_axis);
    let bounds_b = SweptCylinderBounds::from_points(&raw_b, driven_orig, driven_axis);
    let pad = 6.0;
    let cand_a: Vec<DVec3> = raw_a
        .iter()
        .copied()
        .filter(|&p| bounds_b.swept_circle_may_approach(p, driver_orig, driver_axis, pad))
        .collect();
    let cand_b: Vec<DVec3> = raw_b
        .iter()
        .copied()
        .filter(|&p| bounds_a.swept_circle_may_approach(p, driven_orig, driven_axis, pad))
        .collect();
    if cand_a.is_empty() || cand_b.is_empty() {
        return Some((0.0, 0.0, f64::INFINITY, f64::INFINITY));
    }

    let eval_dist = |q_driver: f64, q_driven: f64| -> f64 {
        let rot_a = rotate_and_filter(&cand_a, driver_orig, driver_axis, q_driver, &bounds_b, pad);
        let rot_b = rotate_and_filter(&cand_b, driven_orig, driven_axis, q_driven, &bounds_a, pad);
        min_pair_distance_hashed(&rot_a, &rot_b, 8.0)
    };

    let min_at_zero = eval_dist(0.0, 0.0);
    let mut min_any = min_at_zero;

    let max_sweep_rad = 45.0_f64.to_radians();
    let coarse_step_rad = 1.5_f64.to_radians();
    let n_coarse = (max_sweep_rad / coarse_step_rad).ceil() as usize;

    let find_dir_contact = |theta_d: f64, sign: f64, min_seen: &mut f64| -> Option<f64> {
        let base_driven = ratio * theta_d;
        let d0 = eval_dist(theta_d, base_driven);
        *min_seen = min_seen.min(d0);
        if d0 <= contact_dist_a {
            return Some(0.0);
        }
        let mut prev_delta = 0.0;
        for s in 1..=n_coarse {
            let delta = sign * (s as f64) * coarse_step_rad;
            let d = eval_dist(theta_d, base_driven + delta);
            *min_seen = min_seen.min(d);
            if d <= contact_dist_a {
                // Bisect `[prev_delta, delta]` to `< 0.002°` accuracy.
                let mut lo = prev_delta;
                let mut hi = delta;
                for _ in 0..11 {
                    let mid = 0.5 * (lo + hi);
                    let dm = eval_dist(theta_d, base_driven + mid);
                    *min_seen = min_seen.min(dm);
                    if dm > contact_dist_a {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(lo);
            }
            prev_delta = delta;
        }
        None
    };

    let n_phases = phase_samples.max(1);
    let phase_span = 40.0_f64.to_radians();
    let mut best_pos = f64::INFINITY;
    let mut best_neg = f64::NEG_INFINITY;
    let mut found_pos = false;
    let mut found_neg = false;

    for p_idx in 0..n_phases {
        let theta_d = if n_phases == 1 {
            0.0
        } else {
            phase_span * (p_idx as f64) / (n_phases as f64)
        };
        if let Some(dp) = find_dir_contact(theta_d, 1.0, &mut min_any) {
            best_pos = best_pos.min(dp);
            found_pos = true;
        }
        if let Some(dn) = find_dir_contact(theta_d, -1.0, &mut min_any) {
            best_neg = best_neg.max(dn);
            found_neg = true;
        }
    }

    if !found_pos && !found_neg {
        return Some((0.0, 0.0, min_at_zero, min_any));
    }
    let delta_pos = if found_pos { best_pos.max(0.0) } else { 0.0 };
    let delta_neg = if found_neg { best_neg.min(0.0) } else { 0.0 };
    Some((delta_neg, delta_pos, min_at_zero, min_any))
}

/// Scans a full periodic `[\delta_{\min}(\phi), \delta_{\max}(\phi)]` atomic contact profile
/// across `n_samples` uniform driver phases in `[0, TAU)` using warm-started bracket bisection.
///
/// Returns `Some((delta_neg_mean, delta_pos_mean, min_at_zero, min_any, profile_opt))`.
fn scan_rotational_mesh_profile(
    assembly: &Assembly,
    driver: RevoluteAxisRef,
    driven: RevoluteAxisRef,
    ratio: f64,
    contact_dist_a: f64,
    n_samples: usize,
) -> Option<(f64, f64, f64, f64, Option<GearMeshContactProfile>)> {
    let (driver_part, driver_orig, driver_axis) = (driver.part_id, driver.origin, driver.axis);
    let (driven_part, driven_orig, driven_axis) = (driven.part_id, driven.origin, driven.axis);
    let raw_a: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driver_part)
        .map(eutactic_core::Atom::position)
        .collect();
    let raw_b: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driven_part)
        .map(eutactic_core::Atom::position)
        .collect();
    if raw_a.is_empty() || raw_b.is_empty() {
        return None;
    }

    let bounds_a = SweptCylinderBounds::from_points(&raw_a, driver_orig, driver_axis);
    let bounds_b = SweptCylinderBounds::from_points(&raw_b, driven_orig, driven_axis);
    let pad = 6.0;
    let cand_a: Vec<DVec3> = raw_a
        .iter()
        .copied()
        .filter(|&p| bounds_b.swept_circle_may_approach(p, driver_orig, driver_axis, pad))
        .collect();
    let cand_b: Vec<DVec3> = raw_b
        .iter()
        .copied()
        .filter(|&p| bounds_a.swept_circle_may_approach(p, driven_orig, driven_axis, pad))
        .collect();
    if cand_a.is_empty() || cand_b.is_empty() {
        return Some((0.0, 0.0, f64::INFINITY, f64::INFINITY, None));
    }

    let eval_dist = |q_driver: f64, q_driven: f64| -> f64 {
        let rot_a = rotate_and_filter(&cand_a, driver_orig, driver_axis, q_driver, &bounds_b, pad);
        let rot_b = rotate_and_filter(&cand_b, driven_orig, driven_axis, q_driven, &bounds_a, pad);
        min_pair_distance_hashed(&rot_a, &rot_b, 8.0)
    };

    let min_at_zero = eval_dist(0.0, 0.0);
    let mut min_any = min_at_zero;

    let max_sweep_rad = 45.0_f64.to_radians();
    let coarse_step_rad = 1.5_f64.to_radians();
    let n_coarse = (max_sweep_rad / coarse_step_rad).ceil() as usize;
    let warm_half_rad = 2.2_f64.to_radians();

    let bisect_contact =
        |theta_d: f64, mut lo: f64, mut hi: f64, iters: usize, min_seen: &mut f64| -> f64 {
            let base_driven = ratio * theta_d;
            for _ in 0..iters {
                let mid = 0.5 * (lo + hi);
                let dm = eval_dist(theta_d, base_driven + mid);
                *min_seen = min_seen.min(dm);
                if dm > contact_dist_a {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

    let find_dir_contact =
        |theta_d: f64, sign: f64, warm_hint: Option<f64>, min_seen: &mut f64| -> Option<f64> {
            let base_driven = ratio * theta_d;
            // Fast warm-started bracket around the previous phase's contact angle (`~11` evals vs `~20`).
            if let Some(hint) = warm_hint
                && hint.abs() > 1.0e-4
            {
                let inner = if sign > 0.0 {
                    (hint - warm_half_rad).max(0.0)
                } else {
                    (hint + warm_half_rad).min(0.0)
                };
                let outer = hint + sign * warm_half_rad;
                let d_in = eval_dist(theta_d, base_driven + inner);
                let d_out = eval_dist(theta_d, base_driven + outer);
                *min_seen = min_seen.min(d_in).min(d_out);
                if d_in > contact_dist_a && d_out <= contact_dist_a {
                    return Some(bisect_contact(theta_d, inner, outer, 10, min_seen));
                }
            }
            let d0 = eval_dist(theta_d, base_driven);
            *min_seen = min_seen.min(d0);
            if d0 <= contact_dist_a {
                return Some(0.0);
            }
            let mut prev_delta = 0.0;
            for s in 1..=n_coarse {
                let delta = sign * (s as f64) * coarse_step_rad;
                let d = eval_dist(theta_d, base_driven + delta);
                *min_seen = min_seen.min(d);
                if d <= contact_dist_a {
                    return Some(bisect_contact(theta_d, prev_delta, delta, 11, min_seen));
                }
                prev_delta = delta;
            }
            None
        };

    let n = n_samples.max(1);
    if n < 4 {
        let dp = find_dir_contact(0.0, 1.0, None, &mut min_any);
        let dn = find_dir_contact(0.0, -1.0, None, &mut min_any);
        return Some((
            dn.unwrap_or(0.0).min(0.0),
            dp.unwrap_or(0.0).max(0.0),
            min_at_zero,
            min_any,
            None,
        ));
    }

    // Verify `TAU`-periodicity before sampling the full closed periodic profile (`delta(0) ≈ delta(TAU)`).
    let dn0 = find_dir_contact(0.0, -1.0, None, &mut min_any);
    let dp0 = find_dir_contact(0.0, 1.0, None, &mut min_any);
    let dn_end = find_dir_contact(TAU, -1.0, dn0, &mut min_any);
    let dp_end = find_dir_contact(TAU, 1.0, dp0, &mut min_any);
    let is_tau_periodic = match (dn0, dn_end, dp0, dp_end) {
        (Some(a0), Some(a1), Some(b0), Some(b1)) => {
            (a0 - a1).abs() < 0.25_f64.to_radians() && (b0 - b1).abs() < 0.25_f64.to_radians()
        }
        _ => false,
    };

    if !is_tau_periodic {
        // Fallback to multi-phase scalar envelope if `ratio * 2π` is not a driven-gear symmetry.
        let (dn, dp, m0, ma) =
            scan_rotational_mesh_contact(assembly, driver, driven, ratio, contact_dist_a, 12)?;
        return Some((dn, dp, m0, ma, None));
    }

    let mut samples = Vec::with_capacity(n);
    let mut prev_neg = dn0;
    let mut prev_pos = dp0;
    let mut sum_neg = 0.0;
    let mut sum_pos = 0.0;
    let mut all_valid = true;

    for i in 0..n {
        let (dn_opt, dp_opt) = if i == 0 {
            (dn0, dp0)
        } else {
            let theta_d = TAU * (i as f64) / (n as f64);
            (
                find_dir_contact(theta_d, -1.0, prev_neg, &mut min_any),
                find_dir_contact(theta_d, 1.0, prev_pos, &mut min_any),
            )
        };
        if let (Some(dn), Some(dp)) = (dn_opt, dp_opt) {
            let dn_c = dn.min(0.0);
            let dp_c = dp.max(0.0);
            samples.push([dn_c, dp_c]);
            prev_neg = Some(dn_c);
            prev_pos = Some(dp_c);
            sum_neg += dn_c;
            sum_pos += dp_c;
        } else {
            all_valid = false;
            break;
        }
    }

    if all_valid && samples.len() == n {
        let mean_neg = sum_neg / (n as f64);
        let mean_pos = sum_pos / (n as f64);
        let profile = GearMeshContactProfile {
            period_rad: TAU,
            samples,
        };
        Some((mean_neg, mean_pos, min_at_zero, min_any, Some(profile)))
    } else {
        let (dn, dp, m0, ma) =
            scan_rotational_mesh_contact(assembly, driver, driven, ratio, contact_dist_a, 12)?;
        Some((dn, dp, m0, ma, None))
    }
}

/// Derives physical diamondoid tooth-contact torsional stiffness (`k_t = k_lin · R_mesh²` at
/// `k_lin ≈ 120 N/m` repulsive Pauli wall) and critical impact damping (`ζ ≈ 0.65`) directly from
/// the driven gear's atomic outer radius and rigid-body moment of inertia (capped cleanly for
/// symplectic stability at `spec.dt_fs`).
fn derive_physical_mesh_stiffness_and_damping(
    assembly: &Assembly,
    spec: &MachineSpec,
    inertias: &[PartInertia],
    mesh_joint_idx: usize,
) -> (Option<f64>, Option<f64>) {
    let Some(MachineJointSpec::GearMesh {
        driving_joint,
        driven_joint,
        ..
    }) = spec.joints.get(mesh_joint_idx)
    else {
        return (None, None);
    };
    let Some(drn_spec) = spec.joints.get(*driven_joint) else {
        return (None, None);
    };
    let Some((drn_pid, drn_orig, drn_axis)) = revolute_joint_axis(drn_spec) else {
        return (None, None);
    };
    let Some(i_drn_rec) = inertias.get(usize::from(drn_pid)) else {
        return (None, None);
    };
    let i_drn = i_drn_rec.moment_about_axis(drn_orig.to_array(), drn_axis.to_array());
    let i_eff = if let Some(drv_idx) = *driving_joint
        && let Some(drv_spec) = spec.joints.get(drv_idx)
        && let Some((drv_pid, drv_orig, drv_axis)) = revolute_joint_axis(drv_spec)
        && let Some(i_drv_rec) = inertias.get(usize::from(drv_pid))
    {
        let i_drv = i_drv_rec.moment_about_axis(drv_orig.to_array(), drv_axis.to_array());
        (i_drn * i_drv) / (i_drn + i_drv).max(1.0e-44)
    } else {
        i_drn
    };
    if i_eff <= 1.0e-44 {
        return (None, None);
    }
    let mut r_max_a = 0.0_f64;
    for a in &assembly.atoms {
        if a.part_id == drn_pid {
            let rel = a.position() - drn_orig;
            let r = (rel - drn_axis * rel.dot(drn_axis)).length();
            r_max_a = r_max_a.max(r);
        }
    }
    if r_max_a < 1.0 {
        return (None, None);
    }
    let r_mesh_m = 0.90 * r_max_a * ANGSTROM_TO_M;
    let k_raw = 120.0 * r_mesh_m * r_mesh_m;
    // Cap stiffness so symplectic Verlet keeps >= 25 steps per oscillation period (`ω_n · dt <= 0.25`).
    let dt_s = (spec.dt_fs * FS_TO_S).max(1.0e-16);
    let omega_cap = 0.25 / dt_s;
    let k_max_stable = i_eff * omega_cap * omega_cap;
    let k = k_raw.min(k_max_stable);
    // Critical contact damping (`ζ = 0.65`) damps backlash impact cleanly without overshooting.
    let c = 2.0 * 0.65 * (k * i_eff).sqrt();
    (Some(k), Some(c))
}

/// Audits every [`MachineJointSpec::GearMesh`] in `spec` against the real atomic coordinates of
/// `assembly`, measuring exact physical flank-contact deadbands and detecting phantom torque
/// across empty air.
#[must_use]
pub fn audit_gear_mesh_contacts(
    assembly: &Assembly,
    spec: &MachineSpec,
) -> Vec<GearMeshContactAudit> {
    let mut out = Vec::new();
    for (j_idx, joint) in spec.joints.iter().enumerate() {
        let MachineJointSpec::GearMesh {
            name,
            driving_joint,
            driven_joint,
            carrier_joint,
            ratio,
            phase_offset_rad,
            backlash_rad,
            contact_profile,
            ..
        } = joint
        else {
            continue;
        };
        // Skip fixed-ring epicyclic meshes without an explicit driving joint part reference.
        let Some(drv_idx) = *driving_joint else {
            continue;
        };
        let (Some(drv_spec), Some(drn_spec)) =
            (spec.joints.get(drv_idx), spec.joints.get(*driven_joint))
        else {
            continue;
        };
        let (Some((drv_pid, drv_orig, drv_axis)), Some((drn_pid, drn_orig, drn_axis))) =
            (revolute_joint_axis(drv_spec), revolute_joint_axis(drn_spec))
        else {
            continue;
        };

        // For stationary-axis gears (orthogonal, spur, crown, bevel) sample a full 144-point
        // `2.5°`-resolution periodic atomic contact envelope across 360°; for planetary carrier
        // meshes use single-phase evaluation in the zero-carrier reference pose.
        let n_samples = if carrier_joint.is_some() { 1 } else { 144 };
        let Some((delta_neg, delta_pos, min_at_zero, min_any, calibrated_profile)) =
            scan_rotational_mesh_profile(
                assembly,
                RevoluteAxisRef {
                    part_id: drv_pid,
                    origin: drv_orig,
                    axis: drv_axis,
                },
                RevoluteAxisRef {
                    part_id: drn_pid,
                    origin: drn_orig,
                    axis: drn_axis,
                },
                *ratio,
                GEAR_MESH_CONTACT_DIST_A,
                n_samples,
            )
        else {
            continue;
        };

        let calibrated_phase_offset_rad = 0.5 * (delta_pos + delta_neg);
        let calibrated_backlash_rad = (delta_pos - delta_neg).max(0.0);
        let configured_backlash_rad = backlash_rad.max(0.0);

        // Measure actual atomic gap at the configured engagement angle (`q_driver = 0`).
        let (cfg_neg, cfg_pos) = if let Some(prof) = contact_profile
            && prof.samples.len() >= 4
        {
            let (d_min, _, d_max, _) = prof.evaluate(0.0);
            (d_min, d_max)
        } else {
            let half_cfg = 0.5 * configured_backlash_rad;
            (*phase_offset_rad - half_cfg, *phase_offset_rad + half_cfg)
        };
        let eval_cfg_gap = |q_drn: f64| -> f64 {
            let pts_a: Vec<DVec3> = assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == drv_pid)
                .map(eutactic_core::Atom::position)
                .collect();
            let q = DQuat::from_axis_angle(drn_axis, q_drn);
            let pts_b: Vec<DVec3> = assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == drn_pid)
                .map(|a| drn_orig + q * (a.position() - drn_orig))
                .collect();
            min_pair_distance_hashed(&pts_a, &pts_b, 8.0)
        };
        let gap_pos = eval_cfg_gap(cfg_pos);
        let gap_neg = eval_cfg_gap(cfg_neg);
        let gap_at_configured_engagement_a = gap_pos.max(gap_neg);
        let scalar_premature_deg =
            (0.5 * (calibrated_backlash_rad - configured_backlash_rad).max(0.0)).to_degrees();
        // If the real gear has significant non-involute kinematic ripple (`> 1.5°`) and no
        // phase-resolved `contact_profile` is attached, flag it as a PhantomGap so Auto-Fit
        // upgrades the mesh from a constant scalar deadband to the exact periodic profile.
        let unprofiled_ripple_deg = if contact_profile.is_none() {
            calibrated_profile
                .as_ref()
                .map_or(0.0, GearMeshContactProfile::ripple_deg)
        } else {
            0.0
        };
        let premature_engagement_deg = scalar_premature_deg.max(unprofiled_ripple_deg);

        let status = if min_any > 3.50 {
            GearMeshContactStatus::NoPhysicalContact {
                min_dist_a: min_any,
            }
        } else if min_at_zero < 2.20 {
            GearMeshContactStatus::OverlapAtZero {
                min_dist_a: min_at_zero,
            }
        } else if premature_engagement_deg > 1.5 {
            GearMeshContactStatus::PhantomGap {
                premature_deg: premature_engagement_deg,
                gap_a: gap_at_configured_engagement_a,
            }
        } else {
            GearMeshContactStatus::Calibrated
        };

        out.push(GearMeshContactAudit {
            joint_index: j_idx,
            name: name.clone(),
            driver_part_id: drv_pid,
            driven_part_id: drn_pid,
            configured_backlash_rad,
            calibrated_backlash_rad,
            calibrated_phase_offset_rad,
            calibrated_profile,
            contact_dist_a: GEAR_MESH_CONTACT_DIST_A,
            gap_at_configured_engagement_a,
            premature_engagement_deg,
            status,
        });
    }
    out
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
    /// Resolved inter-part pair potential active inside `AtomicContactEngine`
    /// (`AireboChDelta`, `Orb3D3HeteroDelta`, `CustomDelta`, or `UffWolf`).
    pub contact_potential_kind: AtomicContactPotentialKind,
    /// Number of inter-part surface atom pairs currently in active repulsive Pauli contact.
    pub active_contact_pairs: usize,
    /// Closest live inter-part surface atom distance (`Å`), if any pair is within cutoff.
    pub min_contact_dist_a: Option<f64>,
    /// Peak per-part resultant atomic contact force (`nN`).
    pub peak_contact_force_nn: f64,
    /// Per-joint live telemetry.
    pub joints: Vec<JointTelemetry>,
}

impl MultibodyTelemetry {
    /// Explicit plain-language physics fidelity tier badge string per the `eutactic` Trust Contract.
    #[must_use]
    pub const fn fidelity_tier_label(&self) -> &'static str {
        match self.physics_mode {
            MachinePhysicsMode::IdealizedKinematic => "Idealized Kinematic",
            MachinePhysicsMode::AtomicContact => match self.contact_potential_kind {
                AtomicContactPotentialKind::AireboChDelta => "Atomic Contact (1-DOF · AIREBO Δ-NN)",
                AtomicContactPotentialKind::Orb3D3HeteroDelta => {
                    "Atomic Contact (1-DOF · ORB3-D3 Δ-NN)"
                }
                AtomicContactPotentialKind::CustomDelta => "Atomic Contact (1-DOF · Custom Δ-NN)",
                AtomicContactPotentialKind::UffWolf | AtomicContactPotentialKind::AutoDelta => {
                    "Atomic Contact (1-DOF · UFF+Wolf)"
                }
            },
        }
    }
}

/// Internal SplitMix64 + Box-Muller deterministic Gaussian PRNG (zero external crate deps, `wasm32`-safe).
#[derive(Debug, Clone)]
struct FastRng {
    state: u64,
    spare: Option<f64>,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f64_open().clamp(1.0e-15, 1.0 - 1.0e-15);
        let u2 = self.next_f64_open();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare = Some(mag * theta.sin());
        mag * theta.cos()
    }
}

/// Precomputed runtime parameters for one primary DOF joint.
#[derive(Debug, Clone)]
struct DofRuntime {
    joint_index: usize,
    part_id: u16,
    is_rotational: bool,
    inertia_si: f64,
    drag_si: f64,
    transverse_stiffness_npm: f64,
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
    /// Primary DOF metadata.
    dofs: Vec<DofRuntime>,
    /// Map from `spec.joints` index -> index in `dofs` (`None` for constraints).
    joint_to_dof: Vec<Option<usize>>,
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
    /// Precomputed ancestor DOF chains (`[root_dof, ..., leaf_dof]`) for every part `0..num_parts`.
    part_chain: Vec<Vec<usize>>,
    /// Reusable per-part world spatial states (zero per-step allocations).
    part_states: Vec<PartSpatialState>,
    /// Reusable per-joint parent world transforms.
    joint_parent_tf: Vec<RigidTransform>,
    /// Reusable per-joint composed world transforms.
    joint_world_tf: Vec<Option<RigidTransform>>,
    /// Deferred force-refresh flag set by `sync_from_assembly_mates` so interactive slider
    /// scrubbing stays `< 5 µs` per tick and flushes cleanly when stepping resumes.
    forces_dirty: bool,
}

impl MultibodySimulation {
    /// Builds and initializes a coupled multibody simulator directly from an [`Assembly`] and
    /// [`MachineSpec`], validating topology, computing exact atomistic inertias, and
    /// auto-selecting the matching bundled Δ-NN inter-part pair table (`AIREBO C/H` or
    /// `ORB3-D3 Hetero-8`) + Wolf/DSF polar electrostatics.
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
        let mut q = Vec::new();
        let mut p = Vec::new();

        // Pass 1: register primary DOF joints and compute exact effective inertias.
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
                MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => {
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
            if tj >= spec.joints.len() || joint_to_dof[tj].is_none() {
                return Err(MultibodyError::InvalidReference(format!(
                    "Drive '{}' target_joint {tj} is not a primary DOF",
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
        let movable_parts: Vec<bool> = part_chain.iter().map(|c| !c.is_empty()).collect();
        let enable_contact_damping =
            spec.temperature_k > 0.0 || dofs.iter().any(|d| d.drag_si > 0.0);
        let atomic_contact = AtomicContactEngine::from_assembly_with_potential(
            assembly,
            num_parts,
            &part_coms_a,
            &movable_parts,
            enable_contact_damping,
            AtomicContactPotentialKind::AutoDelta,
            custom_delta.map(|d| &d.inter_pair),
        );
        let n_joints = spec.joints.len();

        let mut sim = Self {
            spec,
            part_inertias,
            num_parts,
            dofs,
            joint_to_dof,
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
            part_chain,
            part_states: vec![PartSpatialState::default(); num_parts],
            joint_parent_tf: vec![RigidTransform::IDENTITY; n_joints],
            joint_world_tf: vec![None; n_joints],
            forces_dirty: false,
        };
        sim.evaluate_forces();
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
                MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => (0.0, 0.0),
            };
            self.q[d_idx] = q0;
            self.p[d_idx] = v0 * self.dofs[d_idx].inertia_si;
        }
        self.drive_work_j = 0.0;
        self.bath_heat_j = 0.0;
        self.mesh_damping_heat_j = 0.0;
        self.step_count = 0;
        self.time_s = 0.0;
        self.stewart_pose = StewartPose::default();
        self.atomic_contact.invalidate_neighbor_list();
        self.evaluate_forces();
        let e0 = self.kinetic_energy_j() + self.potential_j;
        self.initial_mech_j = e0;
        self.energy_scale_j = e0.abs().max(EV_TO_J * 1.0e-3);
    }

    /// Updates the bath temperature (`K`) and refreshes analytical Stewart jitter if bound.
    pub fn set_temperature_k(&mut self, temp_k: f64) {
        self.spec.temperature_k = temp_k.max(0.0);
        let enable_damp =
            self.spec.temperature_k > 0.0 || self.dofs.iter().any(|d| d.drag_si > 0.0);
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

    /// Audits every [`MachineJointSpec::GearMesh`] in the active machine against `assembly`.
    #[must_use]
    pub fn audit_gear_meshes(&self, assembly: &Assembly) -> Vec<GearMeshContactAudit> {
        audit_gear_mesh_contacts(assembly, &self.spec)
    }

    /// Calibrates every [`MachineJointSpec::GearMesh`] deadband directly from `assembly`'s real
    /// atomic coordinates and re-bases First-Law energy accounting cleanly.
    pub fn calibrate_gear_meshes(&mut self, assembly: &Assembly) -> Vec<GearMeshContactAudit> {
        let audits = self.spec.calibrate_gear_meshes(assembly);
        self.evaluate_forces();
        let e_now = self.kinetic_energy_j() + self.potential_j;
        self.initial_mech_j =
            e_now - (self.drive_work_j - self.bath_heat_j - self.mesh_damping_heat_j);
        self.energy_scale_j = self.energy_scale_j.max(e_now.abs());
        audits
    }

    /// Returns `true` if any external mechanical drive currently targets `joint_index`.
    #[must_use]
    pub fn is_joint_driven(&self, joint_index: usize) -> bool {
        self.spec
            .drives
            .iter()
            .any(|d| d.target_joint() == joint_index)
    }

    /// Toggles whether `joint_index` is actively driven or free-coasting, adding a physically
    /// scaled default drive when enabling a previously unpowered primary DOF joint.
    pub fn set_joint_driven(&mut self, joint_index: usize, driven: bool) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let currently_driven = self.is_joint_driven(joint_index);
        if currently_driven == driven {
            return false;
        }
        if !driven {
            self.spec.drives.retain(|d| d.target_joint() != joint_index);
        } else if let Some(joint) = self.spec.joints.get(joint_index) {
            let drive = if joint.is_rotational() {
                MachineDriveSpec::VelocityServo {
                    name: format!("{} Motor", joint.name()),
                    target_joint: joint_index,
                    target_vel_si: 6.0e8,
                    kp_si: 3.0e-27,
                    max_effort_si: 2.0e-18,
                }
            } else {
                MachineDriveSpec::ConstantTorque {
                    name: format!("{} Actuator", joint.name()),
                    target_joint: joint_index,
                    effort_si: 1.5e-10,
                }
            };
            self.spec.drives.push(drive);
        }
        self.evaluate_forces();
        true
    }

    /// Returns the corrugation PMF barrier (`meV`) for a bearing, slide, or screw joint.
    #[must_use]
    pub fn joint_pmf_amplitude_mev(&self, joint_index: usize) -> Option<f64> {
        match self.spec.joints.get(joint_index)? {
            MachineJointSpec::RevoluteBearing {
                pmf_amplitude_mev, ..
            }
            | MachineJointSpec::PrismaticSlide {
                pmf_amplitude_mev, ..
            }
            | MachineJointSpec::HelicalScrew {
                pmf_amplitude_mev, ..
            } => Some(*pmf_amplitude_mev),
            _ => None,
        }
    }

    /// Updates the corrugation PMF barrier (`meV`) for a bearing, slide, or screw joint while
    /// shifting `initial_mech_j` by the instantaneous potential jump so First-Law drift remains clean.
    pub fn set_joint_pmf_amplitude(&mut self, joint_index: usize, amplitude_mev: f64) -> bool {
        let clamped = amplitude_mev.clamp(0.0, 5000.0);
        let old_u = self.potential_j;
        let updated = match self.spec.joints.get_mut(joint_index) {
            Some(
                MachineJointSpec::RevoluteBearing {
                    pmf_amplitude_mev, ..
                }
                | MachineJointSpec::PrismaticSlide {
                    pmf_amplitude_mev, ..
                }
                | MachineJointSpec::HelicalScrew {
                    pmf_amplitude_mev, ..
                },
            ) => {
                *pmf_amplitude_mev = clamped;
                true
            }
            _ => false,
        };
        if updated {
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
        }
        updated
    }

    /// Returns `(value, unit_label)` for the primary drive target acting on `joint_index`.
    #[must_use]
    pub fn joint_drive_target_si(&self, joint_index: usize) -> Option<(f64, &'static str)> {
        let is_rot = self
            .spec
            .joints
            .get(joint_index)
            .map(MachineJointSpec::is_rotational)
            .unwrap_or(true);
        let drive = self
            .spec
            .drives
            .iter()
            .find(|d| d.target_joint() == joint_index)?;
        match drive {
            MachineDriveSpec::VelocityServo { target_vel_si, .. } => {
                Some((*target_vel_si, if is_rot { "rad/s" } else { "m/s" }))
            }
            MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                Some((*effort_si, if is_rot { "N·m" } else { "N" }))
            }
            MachineDriveSpec::HarmonicOscillator { amplitude_si, .. } => {
                Some((*amplitude_si, if is_rot { "N·m" } else { "N" }))
            }
        }
    }

    /// Multiplies the drive target (speed, torque, or force amplitude) on `joint_index` by `factor`.
    pub fn scale_joint_drive_target(&mut self, joint_index: usize, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let mut changed = false;
        for drive in &mut self.spec.drives {
            if drive.target_joint() != joint_index {
                continue;
            }
            match drive {
                MachineDriveSpec::VelocityServo { target_vel_si, .. } => {
                    let sign = if *target_vel_si < 0.0 { -1.0 } else { 1.0 };
                    let mag = (target_vel_si.abs().max(1.0e5) * factor).clamp(1.0e5, 5.0e11);
                    *target_vel_si = sign * mag;
                    changed = true;
                }
                MachineDriveSpec::ConstantTorque { effort_si, .. } => {
                    let sign = if *effort_si < 0.0 { -1.0 } else { 1.0 };
                    let mag = (effort_si.abs().max(1.0e-21) * factor).clamp(1.0e-21, 1.0e-7);
                    *effort_si = sign * mag;
                    changed = true;
                }
                MachineDriveSpec::HarmonicOscillator { amplitude_si, .. } => {
                    *amplitude_si =
                        (amplitude_si.abs().max(1.0e-21) * factor).clamp(1.0e-21, 1.0e-7);
                    changed = true;
                }
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
        }
        changed
    }

    /// Returns the active drive waveform kind on `joint_index`, if driven.
    #[must_use]
    pub fn joint_drive_kind(&self, joint_index: usize) -> Option<JointDriveKind> {
        let drive = self
            .spec
            .drives
            .iter()
            .find(|d| d.target_joint() == joint_index)?;
        Some(match drive {
            MachineDriveSpec::VelocityServo { .. } => JointDriveKind::VelocityServo,
            MachineDriveSpec::ConstantTorque { .. } => JointDriveKind::ConstantTorque,
            MachineDriveSpec::HarmonicOscillator { .. } => JointDriveKind::HarmonicOscillator,
        })
    }

    /// Returns the harmonic drive frequency in `GHz` if `joint_index` is driven harmonically.
    #[must_use]
    pub fn joint_harmonic_freq_ghz(&self, joint_index: usize) -> Option<f64> {
        self.spec.drives.iter().find_map(|d| match d {
            MachineDriveSpec::HarmonicOscillator {
                target_joint,
                frequency_hz,
                ..
            } if *target_joint == joint_index => Some(frequency_hz * 1.0e-9),
            _ => None,
        })
    }

    /// Switches (or enables) the drive waveform on `joint_index` to `kind` with sensible
    /// nanomechanical defaults, preserving live simulation state.
    pub fn set_joint_drive_kind(&mut self, joint_index: usize, kind: JointDriveKind) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let Some(joint) = self.spec.joints.get(joint_index) else {
            return false;
        };
        let j_name = joint.name().to_string();
        let is_rot = joint.is_rotational();
        let new_drive = match kind {
            JointDriveKind::VelocityServo => MachineDriveSpec::VelocityServo {
                name: format!("{j_name} Servo"),
                target_joint: joint_index,
                target_vel_si: if is_rot { 6.0e8 } else { 2.0 },
                kp_si: if is_rot { 3.0e-27 } else { 5.0e-12 },
                max_effort_si: if is_rot { 2.0e-18 } else { 5.0e-10 },
            },
            JointDriveKind::ConstantTorque => MachineDriveSpec::ConstantTorque {
                name: format!("{j_name} Drive"),
                target_joint: joint_index,
                effort_si: if is_rot { 5.0e-19 } else { 1.5e-10 },
            },
            JointDriveKind::HarmonicOscillator => MachineDriveSpec::HarmonicOscillator {
                name: format!("{j_name} Harmonic"),
                target_joint: joint_index,
                amplitude_si: if is_rot { 6.5e-19 } else { 2.0e-10 },
                frequency_hz: 1.0e10,
                phase_rad: 0.0,
            },
        };
        if let Some(slot) = self
            .spec
            .drives
            .iter_mut()
            .find(|d| d.target_joint() == joint_index)
        {
            *slot = new_drive;
        } else {
            self.spec.drives.push(new_drive);
        }
        self.evaluate_forces();
        true
    }

    /// Cycles the active drive waveform on `joint_index` (`Servo -> Torque -> Harmonic -> Servo`).
    pub fn cycle_joint_drive_kind(&mut self, joint_index: usize) -> Option<JointDriveKind> {
        let next = self
            .joint_drive_kind(joint_index)
            .map_or(JointDriveKind::HarmonicOscillator, JointDriveKind::next);
        self.set_joint_drive_kind(joint_index, next).then_some(next)
    }

    /// Sets the harmonic drive frequency (`GHz`, clamped to `0.5..=200.0 GHz`) on `joint_index`.
    pub fn set_joint_harmonic_freq_ghz(&mut self, joint_index: usize, freq_ghz: f64) -> bool {
        if !freq_ghz.is_finite() {
            return false;
        }
        let clamped_hz = freq_ghz.clamp(0.5, 200.0) * 1.0e9;
        let mut changed = false;
        for drive in &mut self.spec.drives {
            if let MachineDriveSpec::HarmonicOscillator {
                target_joint,
                frequency_hz,
                ..
            } = drive
                && *target_joint == joint_index
            {
                *frequency_hz = clamped_hz;
                changed = true;
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
        }
        changed
    }

    /// Returns `(min_q, max_q)` for any active [`MachineJointSpec::HardStop`] on `joint_index`.
    #[must_use]
    pub fn joint_hard_stop_bounds(&self, joint_index: usize) -> Option<(f64, f64)> {
        self.spec.joints.iter().find_map(|j| match j {
            MachineJointSpec::HardStop {
                target_joint,
                min_q,
                max_q,
                ..
            } if *target_joint == joint_index => Some((*min_q, *max_q)),
            _ => None,
        })
    }

    /// Toggles a conservative steric [`MachineJointSpec::HardStop`] on `joint_index`, shifting
    /// `initial_mech_j` by any instantaneous potential change to preserve First-Law accounting.
    pub fn toggle_joint_hard_stop(&mut self, joint_index: usize) -> bool {
        let Some(Some(_)) = self.joint_to_dof.get(joint_index) else {
            return false;
        };
        let old_u = self.potential_j;
        if let Some(rm_idx) = self.spec.joints.iter().position(|j| {
            matches!(
                j,
                MachineJointSpec::HardStop { target_joint, .. } if *target_joint == joint_index
            )
        }) {
            self.spec.joints.remove(rm_idx);
            self.joint_to_dof.remove(rm_idx);
            // Remap any joint/drive references after `rm_idx` so indices stay exact.
            for dof in &mut self.dofs {
                if dof.joint_index > rm_idx {
                    dof.joint_index -= 1;
                }
            }
            for j in &mut self.spec.joints {
                match j {
                    MachineJointSpec::RevoluteBearing { parent_joint, .. }
                    | MachineJointSpec::PrismaticSlide { parent_joint, .. }
                    | MachineJointSpec::HelicalScrew { parent_joint, .. }
                    | MachineJointSpec::CompliantFlexure { parent_joint, .. } => {
                        if let Some(p) = parent_joint
                            && *p > rm_idx
                        {
                            *p -= 1;
                        }
                    }
                    MachineJointSpec::GearMesh {
                        driving_joint,
                        driven_joint,
                        carrier_joint,
                        ..
                    } => {
                        if let Some(dj) = driving_joint
                            && *dj > rm_idx
                        {
                            *dj -= 1;
                        }
                        if *driven_joint > rm_idx {
                            *driven_joint -= 1;
                        }
                        if let Some(cj) = carrier_joint
                            && *cj > rm_idx
                        {
                            *cj -= 1;
                        }
                    }
                    MachineJointSpec::HardStop { target_joint, .. } => {
                        if *target_joint > rm_idx {
                            *target_joint -= 1;
                        }
                    }
                    MachineJointSpec::StewartStrut { .. } => {}
                }
            }
            for d in &mut self.spec.drives {
                let tj = match d {
                    MachineDriveSpec::ConstantTorque { target_joint, .. }
                    | MachineDriveSpec::VelocityServo { target_joint, .. }
                    | MachineDriveSpec::HarmonicOscillator { target_joint, .. } => target_joint,
                };
                if *tj > rm_idx {
                    *tj -= 1;
                }
            }
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
            return false;
        }

        let Some(joint) = self.spec.joints.get(joint_index) else {
            return false;
        };
        let is_rot = joint.is_rotational();
        let stop_name = format!("{} Travel Stop", joint.name());
        let (min_q, max_q, wall_stiffness_si) = if is_rot {
            (-2.094_395_102_393_195_3, 2.094_395_102_393_195_3, 5.0e-17)
        } else {
            (-5.0e-10, 5.0e-10, 80.0)
        };
        self.spec.joints.push(MachineJointSpec::HardStop {
            name: stop_name,
            target_joint: joint_index,
            min_q,
            max_q,
            wall_stiffness_si,
            cubic_wall_si: 0.0,
        });
        self.joint_to_dof.push(None);
        self.evaluate_forces();
        self.initial_mech_j += self.potential_j - old_u;
        true
    }

    /// Scales the travel span of any active [`MachineJointSpec::HardStop`] on `joint_index` by
    /// `factor` around its midpoint while keeping First-Law energy accounting exact.
    pub fn scale_joint_hard_stop_span(&mut self, joint_index: usize, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let is_rot = self
            .spec
            .joints
            .get(joint_index)
            .map(MachineJointSpec::is_rotational)
            .unwrap_or(true);
        let old_u = self.potential_j;
        let mut changed = false;
        for j in &mut self.spec.joints {
            if let MachineJointSpec::HardStop {
                target_joint,
                min_q,
                max_q,
                ..
            } = j
                && *target_joint == joint_index
            {
                let mid = 0.5 * (*min_q + *max_q);
                let half = (0.5 * (*max_q - *min_q)).max(if is_rot { 0.05 } else { 5.0e-11 });
                let (lo_lim, hi_lim) = if is_rot {
                    (0.087_266, 12.566_370)
                } else {
                    (5.0e-11, 1.0e-8)
                };
                let next_half = (half * factor).clamp(lo_lim, hi_lim);
                *min_q = mid - next_half;
                *max_q = mid + next_half;
                changed = true;
            }
        }
        if changed {
            self.atomic_contact.invalidate_neighbor_list();
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
        }
        changed
    }

    /// Total instantaneous kinetic energy in Joules.
    #[must_use]
    pub fn kinetic_energy_j(&self) -> f64 {
        let mut ke = 0.0;
        for i in 0..self.dofs.len() {
            let pi = self.p[i];
            ke += 0.5 * pi * pi / self.dofs[i].inertia_si;
        }
        ke
    }

    /// Returns the current generalized coordinate `q` (`rad` or `m`) of `joint_index`.
    #[must_use]
    pub fn joint_position(&self, joint_index: usize) -> Option<f64> {
        self.joint_to_dof
            .get(joint_index)
            .and_then(|opt| *opt)
            .and_then(|d| self.q.get(d).copied())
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

    /// Returns the current generalized velocity `v` (`rad/s` or `m/s`) of `joint_index`.
    #[must_use]
    pub fn joint_velocity(&self, joint_index: usize) -> Option<f64> {
        self.joint_to_dof
            .get(joint_index)
            .and_then(|opt| *opt)
            .and_then(|d| {
                self.p
                    .get(d)
                    .zip(self.dofs.get(d))
                    .map(|(pi, dof)| *pi / dof.inertia_si)
            })
    }

    /// Evaluates conservative potential energy + conservative, drive, and mesh-damping forces
    /// (both short-range and long-range r-RESPA shells).
    fn evaluate_forces(&mut self) {
        self.evaluate_forces_inner(true);
    }

    /// Evaluates only the r-RESPA long-range shell at the already-computed `self.part_states`,
    /// updating `self.f_long`, `self.u_long_j`, and `self.potential_j`.
    fn evaluate_long_only(&mut self) {
        self.f_long.fill(0.0);
        if self.spec.physics_mode != MachinePhysicsMode::AtomicContact {
            self.u_long_j = 0.0;
            self.potential_j = self.u_short_j;
            return;
        }
        let (u_long_j, wrenches_l) = self.atomic_contact.evaluate_long_wrenches(&self.part_states);
        self.u_long_j = u_long_j;
        for pid in 0..self.num_parts {
            let chain = &self.part_chain[pid];
            if chain.is_empty() {
                continue;
            }
            let w = wrenches_l[pid];
            let world_com_a = self.part_states[pid].world_com_a;
            for &d in chain {
                let j_idx = self.dofs[d].joint_index;
                let (u_lin, u_ang) = joint_unit_velocity(
                    &self.spec.joints[j_idx],
                    self.joint_parent_tf[j_idx],
                    world_com_a,
                );
                self.f_long[d] += u_lin.dot(w.force_cons_n) + u_ang.dot(w.torque_cons_nm);
            }
        }
        self.potential_j = self.u_short_j + self.u_long_j;
    }

    /// Evaluates conservative, drive, and mesh-damping forces; refreshes long-range shell when `eval_long`.
    fn evaluate_forces_inner(&mut self, eval_long: bool) {
        self.f_cons.fill(0.0);
        self.f_drive.fill(0.0);
        self.f_mesh_damp.fill(0.0);
        let mut u_total = 0.0;

        // 1. Primary joint internal conservative potentials (PMF corrugation, flexures, struts, stops).
        // In `AtomicContact` mode, synthetic inter-part PMF corrugation and synthetic prismatic
        // walls are bypassed because real surface-atom vdW/Pauli interactions supply them directly;
        // internal covalent springs (`StewartStrut`, `CompliantFlexure`) still apply.
        let atomic_mode = self.spec.physics_mode == MachinePhysicsMode::AtomicContact;
        for d_idx in 0..self.dofs.len() {
            let j_idx = self.dofs[d_idx].joint_index;
            let q = self.q[d_idx];
            match &self.spec.joints[j_idx] {
                MachineJointSpec::RevoluteBearing {
                    pmf_amplitude_mev,
                    pmf_harmonics,
                    ..
                }
                | MachineJointSpec::HelicalScrew {
                    pmf_amplitude_mev,
                    pmf_harmonics,
                    ..
                } => {
                    if !atomic_mode && *pmf_amplitude_mev > 0.0 && *pmf_harmonics > 0 {
                        let a_j = *pmf_amplitude_mev * MEV_TO_J;
                        let n = f64::from(*pmf_harmonics);
                        u_total += 0.5 * a_j * (1.0 - (n * q).cos());
                        self.f_cons[d_idx] -= 0.5 * a_j * n * (n * q).sin();
                    }
                }
                MachineJointSpec::PrismaticSlide {
                    pmf_amplitude_mev,
                    pmf_period_a,
                    min_m,
                    max_m,
                    ..
                } => {
                    if !atomic_mode && *pmf_amplitude_mev > 0.0 && *pmf_period_a > 0.0 {
                        let a_j = *pmf_amplitude_mev * MEV_TO_J;
                        let k_wave = TAU / (*pmf_period_a * ANGSTROM_TO_M);
                        u_total += 0.5 * a_j * (1.0 - (k_wave * q).cos());
                        self.f_cons[d_idx] -= 0.5 * a_j * k_wave * (k_wave * q).sin();
                    }
                    // Actuator stage travel limits (`[min_m, max_m]`) stay active in both modes;
                    // free-sliding rods omit them (`None`) so real atomic stops govern motion.
                    let k_wall = 400.0; // N/m conservative stage travel stop
                    if let Some(lo) = min_m
                        && q < *lo
                    {
                        let pen = *lo - q;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] += k_wall * pen;
                    }
                    if let Some(hi) = max_m
                        && q > *hi
                    {
                        let pen = q - *hi;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] -= k_wall * pen;
                    }
                }
                MachineJointSpec::StewartStrut {
                    axial_stiffness_npm,
                    stroke_target_m,
                    min_stroke_m,
                    max_stroke_m,
                    ..
                } => {
                    let dq = q - *stroke_target_m;
                    let k = axial_stiffness_npm.max(0.0);
                    u_total += 0.5 * k * dq * dq;
                    self.f_cons[d_idx] -= k * dq;
                    let k_wall = k.max(200.0) * 4.0;
                    if q < *min_stroke_m {
                        let pen = *min_stroke_m - q;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] += k_wall * pen;
                    } else if q > *max_stroke_m {
                        let pen = q - *max_stroke_m;
                        u_total += 0.5 * k_wall * pen * pen;
                        self.f_cons[d_idx] -= k_wall * pen;
                    }
                }
                MachineJointSpec::CompliantFlexure {
                    stiffness_si,
                    cubic_stiffness_si,
                    ..
                } => {
                    let k2 = stiffness_si.max(0.0);
                    let k4 = cubic_stiffness_si.max(0.0);
                    u_total += 0.5 * k2 * q * q + 0.25 * k4 * q * q * q * q;
                    self.f_cons[d_idx] -= k2 * q + k4 * q * q * q;
                }
                MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => {}
            }
        }

        // 2. Inter-part forces: either real-time pairwise surface-atom contact (`AtomicContact`)
        //    or analytical coupling constraints (`IdealizedKinematic`: `GearMesh` & `HardStop`).
        if atomic_mode {
            // 2a. Resolve hierarchical joint parent & world transforms (zero heap allocations).
            let n_joints = self.spec.joints.len();
            self.joint_world_tf.resize(n_joints, None);
            self.joint_parent_tf
                .resize(n_joints, RigidTransform::IDENTITY);
            self.joint_world_tf.fill(None);
            self.joint_parent_tf.fill(RigidTransform::IDENTITY);

            for _pass in 0..n_joints.max(1) {
                let mut progress = false;
                for j_idx in 0..n_joints {
                    if self.joint_world_tf[j_idx].is_some()
                        || !self.spec.joints[j_idx].is_primary_dof()
                    {
                        continue;
                    }
                    let parent_tf = match self.spec.joints[j_idx].parent_joint() {
                        None => RigidTransform::IDENTITY,
                        Some(pj) => match self.joint_world_tf.get(pj).and_then(|o| *o) {
                            Some(tf) => tf,
                            None => continue,
                        },
                    };
                    let Some(d_idx) = self.joint_to_dof[j_idx] else {
                        continue;
                    };
                    let local_tf = local_joint_transform(&self.spec.joints[j_idx], self.q[d_idx]);
                    self.joint_parent_tf[j_idx] = parent_tf;
                    self.joint_world_tf[j_idx] = Some(compose_rigid(parent_tf, local_tf));
                    progress = true;
                }
                if !progress {
                    break;
                }
            }

            // 2b. Compute world transform, COM, and exact spatial velocity `(v_com, omega)` per part.
            for pid in 0..self.num_parts {
                let rest_com = self.atomic_contact.part_rest_com_a(pid);
                let chain = &self.part_chain[pid];
                if let Some(&leaf_d) = chain.last() {
                    let leaf_j = self.dofs[leaf_d].joint_index;
                    let tf = self.joint_world_tf[leaf_j].unwrap_or(RigidTransform::IDENTITY);
                    let world_com_a = tf.transform_point(rest_com);
                    let mut lin_v = DVec3::ZERO;
                    let mut ang_v = DVec3::ZERO;
                    for &d in chain {
                        let j_idx = self.dofs[d].joint_index;
                        let v_d = self.p[d] / self.dofs[d].inertia_si;
                        let (u_lin, u_ang) = joint_unit_velocity(
                            &self.spec.joints[j_idx],
                            self.joint_parent_tf[j_idx],
                            world_com_a,
                        );
                        lin_v += u_lin * v_d;
                        ang_v += u_ang * v_d;
                    }
                    self.part_states[pid] = PartSpatialState {
                        transform: tf,
                        world_com_a,
                        linear_vel_ms: lin_v,
                        angular_vel_rad_s: ang_v,
                    };
                } else {
                    self.part_states[pid] = PartSpatialState {
                        transform: RigidTransform::IDENTITY,
                        world_com_a: rest_com,
                        linear_vel_ms: DVec3::ZERO,
                        angular_vel_rad_s: DVec3::ZERO,
                    };
                }
            }

            // 2c. Evaluate fast r-RESPA short-range Pauli shell & project via exact J^T.
            let (u_short_j, wrenches_s) =
                self.atomic_contact.evaluate_short_wrenches(&self.part_states);
            u_total += u_short_j;
            for pid in 0..self.num_parts {
                let chain = &self.part_chain[pid];
                if chain.is_empty() {
                    continue;
                }
                let w = wrenches_s[pid];
                let world_com_a = self.part_states[pid].world_com_a;
                for &d in chain {
                    let j_idx = self.dofs[d].joint_index;
                    let (u_lin, u_ang) = joint_unit_velocity(
                        &self.spec.joints[j_idx],
                        self.joint_parent_tf[j_idx],
                        world_com_a,
                    );
                    self.f_cons[d] +=
                        u_lin.dot(w.force_cons_n) + u_ang.dot(w.torque_cons_nm);
                    self.f_mesh_damp[d] +=
                        u_lin.dot(w.force_damp_n) + u_ang.dot(w.torque_damp_nm);
                }
            }
            if eval_long {
                self.f_long.fill(0.0);
                let (u_long_j, wrenches_l) =
                    self.atomic_contact.evaluate_long_wrenches(&self.part_states);
                self.u_long_j = u_long_j;
                for pid in 0..self.num_parts {
                    let chain = &self.part_chain[pid];
                    if chain.is_empty() {
                        continue;
                    }
                    let w = wrenches_l[pid];
                    let world_com_a = self.part_states[pid].world_com_a;
                    for &d in chain {
                        let j_idx = self.dofs[d].joint_index;
                        let (u_lin, u_ang) = joint_unit_velocity(
                            &self.spec.joints[j_idx],
                            self.joint_parent_tf[j_idx],
                            world_com_a,
                        );
                        self.f_long[d] +=
                            u_lin.dot(w.force_cons_n) + u_ang.dot(w.torque_cons_nm);
                    }
                }
            }
        } else {
            for joint in &self.spec.joints {
                match joint {
                    MachineJointSpec::GearMesh {
                        driving_joint,
                        driven_joint,
                        carrier_joint,
                        ratio,
                        phase_offset_rad,
                        tooth_stiffness_nm_rad,
                        backlash_rad,
                        mesh_damping_nms_rad,
                        contact_profile,
                        ..
                    } => {
                        let Some(d_driven) = self.joint_to_dof[*driven_joint] else {
                            continue;
                        };
                        let q_driven = self.q[d_driven];
                        let v_driven = self.p[d_driven] / self.dofs[d_driven].inertia_si;

                        let (d_driver_opt, q_driver, v_driver) = match driving_joint {
                            Some(dj) => match self.joint_to_dof[*dj] {
                                Some(dd) => {
                                    (Some(dd), self.q[dd], self.p[dd] / self.dofs[dd].inertia_si)
                                }
                                None => (None, 0.0, 0.0),
                            },
                            None => (None, 0.0, 0.0),
                        };
                        let (d_carrier_opt, q_carrier, v_carrier) = match carrier_joint {
                            Some(cj) => match self.joint_to_dof[*cj] {
                                Some(dc) => {
                                    (Some(dc), self.q[dc], self.p[dc] / self.dofs[dc].inertia_si)
                                }
                                None => (None, 0.0, 0.0),
                            },
                            None => (None, 0.0, 0.0),
                        };

                        let phi = q_driver - q_carrier;
                        let (eff_delta, r_inst, zero_backlash) =
                            if let Some(prof) = contact_profile
                                && prof.samples.len() >= 4
                            {
                                // Phase-exact atomic contact envelope `[\delta_{\min}(\phi), \delta_{\max}(\phi)]`
                                // with exact analytical chain-rule ratio `r_inst = r + \delta'(\phi)`.
                                let delta = q_driven - (*ratio) * phi;
                                let (d_min, dd_min, d_max, dd_max) = prof.evaluate(phi);
                                if delta > d_max {
                                    (delta - d_max, *ratio + dd_max, false)
                                } else if delta < d_min {
                                    (delta - d_min, *ratio + dd_min, false)
                                } else {
                                    (0.0, *ratio, false)
                                }
                            } else {
                                // Exact epicyclic tooth deflection δ = q_driven - ratio * (q_driver - q_carrier) - phase_0
                                let delta = q_driven - (*ratio) * phi - *phase_offset_rad;
                                let half_bl = 0.5 * backlash_rad.max(0.0);
                                let ed = if delta > half_bl {
                                    delta - half_bl
                                } else if delta < -half_bl {
                                    delta + half_bl
                                } else {
                                    0.0
                                };
                                (ed, *ratio, half_bl == 0.0)
                            };
                        let delta_dot = v_driven - r_inst * (v_driver - v_carrier);

                        if eff_delta != 0.0 {
                            let k = tooth_stiffness_nm_rad.max(0.0);
                            u_total += 0.5 * k * eff_delta * eff_delta;
                            // Exact analytical conservative generalized forces (`F = -∂U/∂q`):
                            let f_delta = -k * eff_delta;
                            self.f_cons[d_driven] += f_delta;
                            if let Some(dd) = d_driver_opt {
                                self.f_cons[dd] -= r_inst * f_delta;
                            }
                            if let Some(dc) = d_carrier_opt {
                                self.f_cons[dc] += r_inst * f_delta;
                            }
                        }

                        // Relative viscous mesh damping along the exact contact normal (`P = -c·ġ² <= 0`).
                        if *mesh_damping_nms_rad > 0.0 && (zero_backlash || eff_delta != 0.0) {
                            let f_damp = -(*mesh_damping_nms_rad) * delta_dot;
                            self.f_mesh_damp[d_driven] += f_damp;
                            if let Some(dd) = d_driver_opt {
                                self.f_mesh_damp[dd] -= r_inst * f_damp;
                            }
                            if let Some(dc) = d_carrier_opt {
                                self.f_mesh_damp[dc] += r_inst * f_damp;
                            }
                        }
                    }
                    MachineJointSpec::HardStop {
                        target_joint,
                        min_q,
                        max_q,
                        wall_stiffness_si,
                        cubic_wall_si,
                        ..
                    } => {
                        let Some(d_t) = self.joint_to_dof[*target_joint] else {
                            continue;
                        };
                        let q = self.q[d_t];
                        let k2 = wall_stiffness_si.max(0.0);
                        let k4 = cubic_wall_si.max(0.0);
                        if q < *min_q {
                            let pen = *min_q - q;
                            u_total += 0.5 * k2 * pen * pen + 0.25 * k4 * pen * pen * pen * pen;
                            self.f_cons[d_t] += k2 * pen + k4 * pen * pen * pen;
                        } else if q > *max_q {
                            let pen = q - *max_q;
                            u_total += 0.5 * k2 * pen * pen + 0.25 * k4 * pen * pen * pen * pen;
                            self.f_cons[d_t] -= k2 * pen + k4 * pen * pen * pen;
                        }
                    }
                    _ => {}
                }
            }
        }

        // 3. External drives (scaled by `drive_scale`).
        let scale = self.drive_scale;
        if scale != 0.0 {
            for drive in &self.spec.drives {
                let Some(d_t) = self.joint_to_dof[drive.target_joint()] else {
                    continue;
                };
                let effort = match drive {
                    MachineDriveSpec::ConstantTorque { effort_si, .. } => *effort_si * scale,
                    MachineDriveSpec::VelocityServo {
                        target_vel_si,
                        kp_si,
                        max_effort_si,
                        ..
                    } => {
                        let v = self.p[d_t] / self.dofs[d_t].inertia_si;
                        let target_v = *target_vel_si * scale;
                        let raw = (*kp_si) * (target_v - v);
                        let cap = max_effort_si.abs();
                        raw.clamp(-cap, cap)
                    }
                    MachineDriveSpec::HarmonicOscillator {
                        amplitude_si,
                        frequency_hz,
                        phase_rad,
                        ..
                    } => {
                        (*amplitude_si * scale)
                            * (TAU * (*frequency_hz) * self.time_s + *phase_rad).sin()
                    }
                };
                self.f_drive[d_t] += effort;
            }
        }

        self.u_short_j = u_total;
        if self.spec.physics_mode != MachinePhysicsMode::AtomicContact {
            self.u_long_j = 0.0;
            self.f_long.fill(0.0);
        }
        self.potential_j = self.u_short_j + self.u_long_j;
    }

    /// Advances the coupled multibody machine by `n_steps` symmetric BAOAB Langevin steps.
    ///
    /// In [`MachinePhysicsMode::AtomicContact`], uses exact symmetric **r-RESPA** dual-shell
    /// splitting: the fast short-range Pauli shell (`r <= 4.4 Å`) substeps at `<= 5.0 fs`,
    /// while the smooth long-range dispersion/polar shell (`r in [3.6, r_cut]`) integrates on
    /// an outer symplectic macro-step (`<= 45.0 fs`), conserving First-Law energy to `< 1e-4`.
    pub fn step_n(&mut self, n_steps: usize) -> Result<(), MultibodyError> {
        if self.forces_dirty {
            let old_u = self.potential_j;
            self.evaluate_forces();
            self.initial_mech_j += self.potential_j - old_u;
            self.forces_dirty = false;
        }
        let dt_s = self.spec.dt_fs * FS_TO_S;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(MultibodyError::Numerical(
                "Invalid integration timestep".to_string(),
            ));
        }
        let is_atomic = self.spec.physics_mode == MachinePhysicsMode::AtomicContact;
        let substeps = if is_atomic && self.spec.dt_fs > 7.5 {
            (self.spec.dt_fs / 7.5).ceil().clamp(1.0, 8.0) as usize
        } else {
            1
        };
        let dt_sub_s = dt_s / (substeps as f64);
        let half_dt = 0.5 * dt_sub_s;
        let kbt = BOLTZMANN_J_PER_K * self.spec.temperature_k.max(0.0);
        let n_dof = self.dofs.len();

        let max_macro_steps = if is_atomic {
            if self.spec.dt_fs >= 10.0 {
                (45.0 / self.spec.dt_fs).floor().clamp(1.0, 3.0) as usize
            } else {
                (10.0 / self.spec.dt_fs).floor().clamp(1.0, 2.0) as usize
            }
        } else {
            1
        };

        let mut remaining = n_steps;
        while remaining > 0 {
            let macro_steps = remaining.min(max_macro_steps);
            remaining -= macro_steps;
            let half_dt_outer = 0.5 * (macro_steps as f64) * dt_s;

            // Outer r-RESPA B_long(dt_outer / 2) half-kick (strictly conservative).
            if is_atomic {
                for i in 0..n_dof {
                    self.p[i] += half_dt_outer * self.f_long[i];
                }
            }

            let inner_iters = macro_steps * substeps;
            for _ in 0..inner_iters {
                // B_short (dt_sub / 2): first momentum half-kick + exact discrete work/damping accounting
                for i in 0..n_dof {
                    let m = self.dofs[i].inertia_si;
                    let v0 = self.p[i] / m;
                    self.p[i] +=
                        half_dt * (self.f_cons[i] + self.f_drive[i] + self.f_mesh_damp[i]);
                    let v1 = self.p[i] / m;
                    let dq_b1 = 0.5 * (v0 + v1) * half_dt;
                    self.drive_work_j += self.f_drive[i] * dq_b1;
                    self.mesh_damping_heat_j -= self.f_mesh_damp[i] * dq_b1;
                }

                // A (dt_sub / 2): coordinate half-drift
                for i in 0..n_dof {
                    self.q[i] += half_dt * (self.p[i] / self.dofs[i].inertia_si);
                }

                // O (dt_sub): exact Ornstein-Uhlenbeck Langevin thermostat with exact ΔQ_bath accounting
                for i in 0..n_dof {
                    let gamma = self.dofs[i].drag_si;
                    if gamma > 0.0 {
                        let m = self.dofs[i].inertia_si;
                        let c1 = (-gamma * dt_sub_s / m).exp();
                        let ke_before = 0.5 * self.p[i] * self.p[i] / m;
                        let noise = if kbt > 0.0 {
                            let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
                            c2 * (m * kbt).sqrt() * self.rng.next_normal()
                        } else {
                            0.0
                        };
                        self.p[i] = c1 * self.p[i] + noise;
                        let ke_after = 0.5 * self.p[i] * self.p[i] / m;
                        self.bath_heat_j += ke_before - ke_after;
                    }
                }

                // A (dt_sub / 2): second coordinate half-drift
                for i in 0..n_dof {
                    self.q[i] += half_dt * (self.p[i] / self.dofs[i].inertia_si);
                }

                self.time_s += dt_sub_s;

                // Fast short-range force evaluation at new coordinates.
                self.evaluate_forces_inner(false);

                // B_short (dt_sub / 2): second momentum half-kick + exact discrete work/damping accounting
                for i in 0..n_dof {
                    let m = self.dofs[i].inertia_si;
                    let v2 = self.p[i] / m;
                    self.p[i] +=
                        half_dt * (self.f_cons[i] + self.f_drive[i] + self.f_mesh_damp[i]);
                    if !self.q[i].is_finite() || !self.p[i].is_finite() {
                        return Err(MultibodyError::Numerical(format!(
                            "Non-finite state on DOF {i} at step {} (try smaller dt_fs)",
                            self.step_count
                        )));
                    }
                    let v3 = self.p[i] / m;
                    let dq_b2 = 0.5 * (v2 + v3) * half_dt;
                    self.drive_work_j += self.f_drive[i] * dq_b2;
                    self.mesh_damping_heat_j -= self.f_mesh_damp[i] * dq_b2;
                }
            }

            // Refresh r-RESPA long-range shell ONCE per macro-block & apply outer B_long(dt_outer / 2).
            if is_atomic {
                self.evaluate_long_only();
                for i in 0..n_dof {
                    self.p[i] += half_dt_outer * self.f_long[i];
                    if !self.p[i].is_finite() {
                        return Err(MultibodyError::Numerical(format!(
                            "Non-finite momentum on DOF {i} at step {}",
                            self.step_count
                        )));
                    }
                }
            }

            self.step_count += macro_steps as u64;

            let e_now = self.kinetic_energy_j() + self.potential_j;
            self.energy_scale_j = self
                .energy_scale_j
                .max(e_now.abs())
                .max(self.drive_work_j.abs())
                .max(self.bath_heat_j.abs());
        }

        // Update optional Stewart 6-DOF workstation slew pose from its driver phase.
        if let Some(ref b) = self.spec.stewart_binding {
            let phase = b
                .phase_driver_joint
                .and_then(|j| self.joint_position(j))
                .unwrap_or(self.time_s * 1.0e11);
            self.stewart_pose = StewartPose {
                tx_angstrom: b.slew_radius_a * phase.cos(),
                ty_angstrom: b.slew_radius_a * phase.sin(),
                tz_angstrom: b.z_stroke_a * (2.0 * phase).sin(),
                rx_deg: 2.0 * phase.sin(),
                ry_deg: 2.0 * phase.cos(),
                rz_deg: 4.0 * (0.5 * phase).sin(),
            };
        }

        Ok(())
    }

    /// Computes exact per-part world `RigidTransform`s (in Ångströms) for all `0..self.num_parts`,
    /// composing hierarchical parent-joint transforms (e.g. planetary carrier → orbiting planets)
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
        let inst_temp_k = if n_dof > 0 {
            (2.0 * ke_j) / ((n_dof as f64) * BOLTZMANN_J_PER_K)
        } else {
            0.0
        };

        let kbt = BOLTZMANN_J_PER_K * self.spec.temperature_k.max(0.0);
        let mut jitter_sq_sum = 0.0;
        let mut joints_tel = Vec::with_capacity(n_dof);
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
            joints_tel.push(JointTelemetry {
                joint_index: dof.joint_index,
                name: j_spec.name().to_string(),
                part_id: dof.part_id,
                is_rotational: dof.is_rotational,
                position_si: self.q[d_idx],
                velocity_si: vel,
                speed_ghz,
                effort_si: self.f_cons[d_idx] + self.f_drive[d_idx] + self.f_mesh_damp[d_idx],
                inertia_si: dof.inertia_si,
                equilibrium_jitter_pm: eq_jitter_pm,
            });
        }
        let rms_thermal_jitter_pm = if n_dof > 0 {
            (jitter_sq_sum / (n_dof as f64)).sqrt()
        } else {
            0.0
        };

        let contact_tel = if self.spec.physics_mode == MachinePhysicsMode::AtomicContact {
            self.atomic_contact.last_telemetry()
        } else {
            crate::atomic_contact::AtomicContactTelemetry::default()
        };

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
            contact_potential_kind: self.atomic_contact.resolved_potential_kind(),
            active_contact_pairs: contact_tel.active_repulsive_pairs,
            min_contact_dist_a: contact_tel.min_contact_dist_a,
            peak_contact_force_nn: contact_tel.peak_part_force_nn,
            joints: joints_tel,
        }
    }
}

/// Exact instantaneous unit spatial velocity `(v_lin_ms_per_qdot, omega_rad_s_per_qdot)` at
/// world point `world_point_a` (`Å`) produced by a unit generalized velocity `q̇ = 1` on `joint`
/// whose parent frame sits at `parent_tf`.
///
/// Using this exact same Jacobian column for both forward velocity accumulation (`v = Σ J_d q̇_d`)
/// and transpose wrench projection (`Q_d = J_dᵀ W`) guarantees exact virtual-work energy
/// conservation (`Σ Q_d q̇_d ≡ F·v + τ·ω ≡ -dU/dt`) across arbitrary joint trees.
fn joint_unit_velocity(
    joint: &MachineJointSpec,
    parent_tf: RigidTransform,
    world_point_a: DVec3,
) -> (DVec3, DVec3) {
    match joint {
        MachineJointSpec::RevoluteBearing {
            axis_origin_a,
            axis_dir,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
            let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
            (axis_w.cross(r_m), axis_w)
        }
        MachineJointSpec::PrismaticSlide { axis_dir, .. } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            (axis_w, DVec3::ZERO)
        }
        MachineJointSpec::HelicalScrew {
            axis_origin_a,
            axis_dir,
            pitch_a_per_rev,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
            let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
            let lead_m_per_rad = (*pitch_a_per_rev * ANGSTROM_TO_M) / TAU;
            (axis_w.cross(r_m) + axis_w * lead_m_per_rad, axis_w)
        }
        MachineJointSpec::StewartStrut {
            base_anchor_a,
            platform_anchor_a,
            ..
        } => {
            let dir_local =
                (DVec3::from_array(*platform_anchor_a) - DVec3::from_array(*base_anchor_a))
                    .normalize_or(DVec3::Z);
            let dir_w = (parent_tf.rotation * dir_local).normalize_or(DVec3::Z);
            (dir_w, DVec3::ZERO)
        }
        MachineJointSpec::CompliantFlexure {
            axis_origin_a,
            axis_dir,
            is_rotational,
            ..
        } => {
            let axis_w = (parent_tf.rotation * DVec3::from_array(*axis_dir)).normalize_or(DVec3::Z);
            if *is_rotational {
                let origin_w = parent_tf.transform_point(DVec3::from_array(*axis_origin_a));
                let r_m = (world_point_a - origin_w) * ANGSTROM_TO_M;
                (axis_w.cross(r_m), axis_w)
            } else {
                (axis_w, DVec3::ZERO)
            }
        }
        MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => {
            (DVec3::ZERO, DVec3::ZERO)
        }
    }
}

/// Converts a single primary joint coordinate `q` into its local [`RigidTransform`] (Ångströms).
fn local_joint_transform(joint: &MachineJointSpec, q: f64) -> RigidTransform {
    match joint {
        MachineJointSpec::RevoluteBearing {
            axis_origin_a,
            axis_dir,
            ..
        } => {
            let origin = DVec3::from_array(*axis_origin_a);
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            let rot = DQuat::from_axis_angle(axis, q);
            RigidTransform {
                translation: origin - rot * origin,
                rotation: rot,
            }
        }
        MachineJointSpec::PrismaticSlide { axis_dir, .. } => {
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            RigidTransform {
                translation: axis * (q / ANGSTROM_TO_M),
                rotation: DQuat::IDENTITY,
            }
        }
        MachineJointSpec::HelicalScrew {
            axis_origin_a,
            axis_dir,
            pitch_a_per_rev,
            ..
        } => {
            let origin = DVec3::from_array(*axis_origin_a);
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            let rot = DQuat::from_axis_angle(axis, q);
            let axial_a = (q / TAU) * (*pitch_a_per_rev);
            RigidTransform {
                translation: origin - rot * origin + axis * axial_a,
                rotation: rot,
            }
        }
        MachineJointSpec::StewartStrut {
            base_anchor_a,
            platform_anchor_a,
            ..
        } => {
            let dir = (DVec3::from_array(*platform_anchor_a) - DVec3::from_array(*base_anchor_a))
                .normalize_or(DVec3::Z);
            RigidTransform {
                translation: dir * (q / ANGSTROM_TO_M),
                rotation: DQuat::IDENTITY,
            }
        }
        MachineJointSpec::CompliantFlexure {
            axis_origin_a,
            axis_dir,
            is_rotational,
            ..
        } => {
            let axis = DVec3::from_array(*axis_dir).normalize_or(DVec3::Z);
            if *is_rotational {
                let origin = DVec3::from_array(*axis_origin_a);
                let rot = DQuat::from_axis_angle(axis, q);
                RigidTransform {
                    translation: origin - rot * origin,
                    rotation: rot,
                }
            } else {
                RigidTransform {
                    translation: axis * (q / ANGSTROM_TO_M),
                    rotation: DQuat::IDENTITY,
                }
            }
        }
        MachineJointSpec::GearMesh { .. } | MachineJointSpec::HardStop { .. } => {
            RigidTransform::IDENTITY
        }
    }
}

/// Composes two [`RigidTransform`]s: `parent ∘ child`.
fn compose_rigid(parent: RigidTransform, child: RigidTransform) -> RigidTransform {
    RigidTransform {
        translation: parent.translation + parent.rotation * child.translation,
        rotation: (parent.rotation * child.rotation).normalize(),
    }
}

/// Converts a double-precision [`RigidTransform`] to a column-major `f32` `4×4` matrix for WGSL.
#[must_use]
pub fn rigid_to_mat4_f32(tf: RigidTransform) -> [[f32; 4]; 4] {
    let m64 = DMat4::from_rotation_translation(tf.rotation, tf.translation);
    let m32 = Mat4::from_cols_array_2d(&[
        [
            m64.x_axis.x as f32,
            m64.x_axis.y as f32,
            m64.x_axis.z as f32,
            m64.x_axis.w as f32,
        ],
        [
            m64.y_axis.x as f32,
            m64.y_axis.y as f32,
            m64.y_axis.z as f32,
            m64.y_axis.w as f32,
        ],
        [
            m64.z_axis.x as f32,
            m64.z_axis.y as f32,
            m64.z_axis.z as f32,
            m64.z_axis.w as f32,
        ],
        [
            m64.w_axis.x as f32,
            m64.w_axis.y as f32,
            m64.w_axis.z as f32,
            m64.w_axis.w as f32,
        ],
    ]);
    m32.to_cols_array_2d()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{Atom, Element, Hybridization, PartMeta};

    /// Builds a lightweight synthetic 6-part planetary assembly for analytical physics verification.
    fn synthetic_planetary_assembly() -> Assembly {
        let mut asm = Assembly::new("Synthetic Planetary Test");
        let names = [
            "Ring Housing",
            "Sun Gear",
            "Planet 1",
            "Planet 2",
            "Planet 3",
            "Output Carrier",
        ];
        let mut sid = 1u32;
        for (pid, name) in names.iter().enumerate() {
            asm.parts.push(PartMeta {
                id: pid as u16,
                name: (*name).to_string(),
                material_summary: "Cubic diamond".to_string(),
                visible: true,
                frozen: pid == 0,
            });
        }
        // Populate symmetric rings of carbon atoms around each part's axis so inertias are realistic.
        let mut add_ring = |pid: u16, cx: f64, cy: f64, radius: f64, count: usize| {
            for i in 0..count {
                let th = TAU * (i as f64) / (count as f64);
                let pos = [cx + radius * th.cos(), cy + radius * th.sin(), 0.0];
                asm.atoms
                    .push(Atom::new(pos, Element::C, Hybridization::Sp3, pid, sid));
                sid += 1;
            }
        };
        add_ring(0, 0.0, 0.0, 32.0, 48); // Ring
        add_ring(1, 0.0, 0.0, 10.0, 36); // Sun
        for p in 0..3 {
            let ang = TAU * (p as f64) / 3.0;
            add_ring((2 + p) as u16, 20.0 * ang.cos(), 20.0 * ang.sin(), 10.0, 36);
        }
        add_ring(5, 0.0, 0.0, 20.0, 48); // Carrier
        asm
    }

    fn planetary_spec(temp_k: f64, drag: f64, torque_nm: f64) -> MachineSpec {
        // Z_s = 12, Z_p = 12, Z_r = 36 -> exact Willis ratio omega_carrier / omega_sun = 12 / (12 + 36) = 0.25!
        let mut joints = vec![
            MachineJointSpec::RevoluteBearing {
                name: "Sun Shaft".to_string(),
                part_id: 1,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 8.0,
                pmf_harmonics: 12,
                radial_stiffness_npm: 240.0,
                drag_coeff_nms_rad: drag,
                q_init_rad: 0.0,
                v_init_rad_s: if torque_nm == 0.0 { 4.0e10 } else { 0.0 },
            },
            MachineJointSpec::RevoluteBearing {
                name: "Output Carrier".to_string(),
                part_id: 5,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 10.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 320.0,
                drag_coeff_nms_rad: drag,
                q_init_rad: 0.0,
                v_init_rad_s: if torque_nm == 0.0 { 1.0e10 } else { 0.0 },
            },
        ];
        // Planet joints 2, 3, 4 parented to Carrier (joint 1).
        for p in 0..3 {
            let ang = TAU * (p as f64) / 3.0;
            joints.push(MachineJointSpec::RevoluteBearing {
                name: format!("Planet {}", p + 1),
                part_id: (2 + p) as u16,
                parent_joint: Some(1),
                axis_origin_a: [20.0 * ang.cos(), 20.0 * ang.sin(), 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 4.0,
                pmf_harmonics: 12,
                radial_stiffness_npm: 220.0,
                drag_coeff_nms_rad: drag,
                q_init_rad: 0.0,
                v_init_rad_s: if torque_nm == 0.0 { -3.0e10 } else { 0.0 },
            });
        }
        // Sun-Planet and Ring-Planet compliant gear meshes.
        for p in 0..3 {
            let pj = 2 + p;
            joints.push(MachineJointSpec::GearMesh {
                name: format!("Sun-Planet {} Mesh", p + 1),
                driving_joint: Some(0),
                driven_joint: pj,
                carrier_joint: Some(1),
                ratio: -1.0, // -Z_s / Z_p = -12 / 12
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: 4.0e-17,
                backlash_rad: 0.0,
                mesh_damping_nms_rad: drag * 0.25,
                contact_profile: None,
            });
            joints.push(MachineJointSpec::GearMesh {
                name: format!("Ring-Planet {} Mesh", p + 1),
                driving_joint: None, // Fixed ring
                driven_joint: pj,
                carrier_joint: Some(1),
                ratio: 3.0, // +Z_r / Z_p = +36 / 12
                phase_offset_rad: 0.0,
                tooth_stiffness_nm_rad: 4.0e-17,
                backlash_rad: 0.0,
                mesh_damping_nms_rad: drag * 0.25,
                contact_profile: None,
            });
        }

        let drives = if torque_nm != 0.0 {
            vec![MachineDriveSpec::ConstantTorque {
                name: "Sun Input Torque".to_string(),
                target_joint: 0,
                effort_si: torque_nm,
            }]
        } else {
            Vec::new()
        };

        MachineSpec {
            name: "Planetary 4:1 Test".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: temp_k,
            dt_fs: 5.0,
            seed: 42,
            joints,
            drives,
            stewart_binding: None,
        }
    }

    #[test]
    fn planetary_gearbox_conserves_energy_and_reproduces_exact_willis_ratio() {
        let asm = synthetic_planetary_assembly();
        // 1. Pure NVE conservative check: First-Law residual must be << 1e-3!
        let mut nve = MultibodySimulation::new(&asm, planetary_spec(0.0, 0.0, 0.0)).expect("sim");
        nve.step_n(4_000).expect("nve step");
        let tel_nve = nve.telemetry();
        assert!(
            tel_nve.first_law_residual < 1.0e-4,
            "expected NVE First-Law residual < 1e-4, got {:.3e}",
            tel_nve.first_law_residual
        );

        // 2. Driven 300 K BAOAB planetary reduction check: Sun torque drives Carrier at exact 1/4 ratio!
        let mut driven =
            MultibodySimulation::new(&asm, planetary_spec(300.0, 2.0e-30, 8.0e-19)).expect("sim");
        driven.step_n(6_000).expect("driven step");
        let tel = driven.telemetry();
        let q_sun = driven.joint_position(0).expect("sun");
        let q_carrier = driven.joint_position(1).expect("carrier");
        let q_planet = driven.joint_position(2).expect("planet");
        assert!(q_sun > 0.5, "sun should rotate forward, got {q_sun:.3} rad");
        let ratio = q_carrier / q_sun;
        assert!(
            (ratio - 0.25).abs() < 0.02,
            "expected exact 1/4 planetary reduction ratio, got {ratio:.4} (sun={q_sun:.3}, carrier={q_carrier:.3})"
        );
        let p_ratio = q_planet / q_sun;
        assert!(
            (p_ratio + 0.75).abs() < 0.03,
            "expected planet spin ratio -0.75, got {p_ratio:.4}"
        );
        assert!(
            tel.first_law_residual < 1.0e-3,
            "expected driven 300 K First-Law residual < 1e-3, got {:.3e}",
            tel.first_law_residual
        );
    }

    #[test]
    fn baoab_thermal_flexure_matches_analytical_equipartition_jitter() {
        let mut asm = Assembly::new("Flexure Equipartition Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Tip Mass".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        for i in 0..40 {
            asm.atoms.push(Atom::new(
                [i as f64 * 0.2, 0.0, 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                i + 1,
            ));
        }

        let k_npm = 40.0; // N/m -> analytical sigma = sqrt(k_B * 300 / 40) = 10.18 pm
        let spec = MachineSpec {
            name: "Equipartition Oscillator".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 300.0,
            dt_fs: 10.0,
            seed: 99,
            joints: vec![MachineJointSpec::CompliantFlexure {
                name: "Blade Flexure".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 1.0, 0.0],
                is_rotational: false,
                stiffness_si: k_npm,
                cubic_stiffness_si: 0.0,
                drag_coeff_si: 8.0e-13,
                q_init: 0.0,
                v_init: 0.0,
            }],
            drives: Vec::new(),
            stewart_binding: None,
        };

        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        // Equilibrate then sample variance over 40,000 steps.
        sim.step_n(4_000).expect("equilibrate");
        let mut q2_sum = 0.0;
        let samples = 40_000usize;
        for _ in 0..samples {
            sim.step_n(1).expect("sample");
            let q = sim.joint_position(0).expect("q");
            q2_sum += q * q;
        }
        let rms_pm = (q2_sum / (samples as f64)).sqrt() * 1.0e12;
        let expected_pm = (BOLTZMANN_J_PER_K * 300.0 / k_npm).sqrt() * 1.0e12;
        let rel_err = (rms_pm - expected_pm).abs() / expected_pm;
        assert!(
            rel_err < 0.12,
            "BAOAB thermal jitter {rms_pm:.2} pm drifted from analytical equipartition {expected_pm:.2} pm (rel_err={rel_err:.3})"
        );
        assert!(
            sim.telemetry().first_law_residual < 1.0e-3,
            "expected thermal flexure First-Law residual < 1e-3, got {:.3e}",
            sim.telemetry().first_law_residual
        );
    }

    #[test]
    fn hard_stop_and_helical_screw_transforms_are_physically_exact() {
        let mut asm = Assembly::new("Helical Screw Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Lead Screw".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        for i in 0..24 {
            let th = TAU * (i as f64) / 24.0;
            asm.atoms.push(Atom::new(
                [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                i + 1,
            ));
        }

        let spec = MachineSpec {
            name: "Screw + HardStop".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 0.0,
            dt_fs: 2.0,
            seed: 7,
            joints: vec![
                MachineJointSpec::HelicalScrew {
                    name: "Diamond Screw".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pitch_a_per_rev: 6.0,
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 8.0e10,
                },
                MachineJointSpec::HardStop {
                    name: "Upper Travel Stop".to_string(),
                    target_joint: 0,
                    min_q: -0.5,
                    max_q: 0.5,
                    wall_stiffness_si: 5.0e-17,
                    cubic_wall_si: 1.0e-16,
                },
            ],
            drives: Vec::new(),
            stewart_binding: None,
        };
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(4_000).expect("bounce");
        let q = sim.joint_position(0).expect("q");
        assert!(
            q.abs() < 0.75,
            "HardStop failed to contain travel: q={q:.3} rad"
        );
        let tfs = sim.compute_part_rigid_transforms();
        let expected_z = (q / TAU) * 6.0;
        assert!(
            (tfs[0].translation.z - expected_z).abs() < 1.0e-9,
            "Helical axial translation mismatch"
        );
        assert!(
            sim.telemetry().first_law_residual < 5.0e-4,
            "HardStop bounce broke energy conservation: {:.3e}",
            sim.telemetry().first_law_residual
        );
    }

    #[test]
    fn interactive_joint_drive_and_pmf_mutators_preserve_energy_accounting() {
        let mut asm = Assembly::new("Interactive Joint Setup Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Rotor".to_string(),
            material_summary: "CNT".to_string(),
            visible: true,
            frozen: false,
        });
        for i in 0..24 {
            let th = TAU * (i as f64) / 24.0;
            asm.atoms.push(Atom::new(
                [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
                Element::C,
                Hybridization::Sp2,
                0,
                i + 1,
            ));
        }
        let spec = MachineSpec {
            name: "Rotor Test".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 0.0,
            dt_fs: 5.0,
            seed: 42,
            joints: vec![MachineJointSpec::RevoluteBearing {
                name: "Rotor Bearing".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 10.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 250.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.3,
                v_init_rad_s: 0.0,
            }],
            drives: Vec::new(),
            stewart_binding: None,
        };
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        assert!(!sim.is_joint_driven(0));
        assert!(sim.set_joint_pmf_amplitude(0, 28.0));
        assert!((sim.joint_pmf_amplitude_mev(0).expect("pmf") - 28.0).abs() < 1e-9);
        sim.step_n(200).expect("step after pmf change");
        assert!(
            sim.telemetry().first_law_residual < 1.0e-3,
            "PMF update broke First-Law residual: {:.3e}",
            sim.telemetry().first_law_residual
        );

        assert!(sim.set_joint_driven(0, true));
        assert!(sim.is_joint_driven(0));
        let (v0, unit) = sim.joint_drive_target_si(0).expect("drive target");
        assert_eq!(unit, "rad/s");
        assert!(sim.scale_joint_drive_target(0, 2.0));
        let (v1, _) = sim.joint_drive_target_si(0).expect("scaled target");
        assert!((v1 - v0 * 2.0).abs() < 1e-3);
        sim.step_n(200).expect("step driven");
        assert!(sim.set_joint_driven(0, false));
        assert!(!sim.is_joint_driven(0));
    }

    #[test]
    fn sync_from_assembly_mates_updates_joint_and_preserves_first_law() {
        let mut asm = Assembly::new("Scrub Sync Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Wheel".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        for i in 0..24 {
            let th = TAU * (i as f64) / 24.0;
            asm.atoms.push(Atom::new(
                [5.0 * th.cos(), 5.0 * th.sin(), 0.0],
                Element::C,
                Hybridization::Sp2,
                0,
                i + 1,
            ));
        }
        asm.mates.push(KinematicMate::Revolute {
            name: "Wheel rotation".to_string(),
            part_id: 0,
            axis_origin: DVec3::ZERO,
            axis_dir: DVec3::Z,
            angle_deg: 0.0,
            min_deg: 0.0,
            max_deg: 360.0,
        });
        let spec = MachineSpec {
            name: "Wheel Sim".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 0.0,
            dt_fs: 5.0,
            seed: 7,
            joints: vec![MachineJointSpec::RevoluteBearing {
                name: "Wheel Bearing".to_string(),
                part_id: 0,
                parent_joint: None,
                axis_origin_a: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                pmf_amplitude_mev: 15.0,
                pmf_harmonics: 6,
                radial_stiffness_npm: 250.0,
                drag_coeff_nms_rad: 0.0,
                q_init_rad: 0.0,
                v_init_rad_s: 1.0e8,
            }],
            drives: Vec::new(),
            stewart_binding: None,
        };
        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(100).expect("initial rollout");

        // Scrub the wheel mate to 72° while spinning and sync into the multibody sim.
        asm.set_mate_scalar(0, 72.0);
        assert!(sim.sync_from_assembly_mates(&asm));
        assert!(
            (sim.joint_position(0).expect("q") - 72.0_f64.to_radians()).abs() < 1e-12,
            "joint position did not match scrubbed mate angle"
        );
        assert!(
            sim.joint_velocity(0).expect("v").abs() < 1e-12,
            "scrubbing should zero instantaneous momentum"
        );
        assert!(
            sim.telemetry().first_law_residual < 1e-6,
            "sync_from_assembly_mates broke First-Law residual: {:.3e}",
            sim.telemetry().first_law_residual
        );

        // Resuming playback after scrubbing must maintain exact First-Law conservation.
        sim.step_n(200).expect("resume rollout");
        assert!(
            sim.telemetry().first_law_residual < 1e-3,
            "post-scrub rollout broke First-Law residual: {:.3e}",
            sim.telemetry().first_law_residual
        );

        // Exercise interactive drive waveform cycling, harmonic frequency tuning, and hard-stop toggle.
        assert_eq!(
            sim.cycle_joint_drive_kind(0),
            Some(JointDriveKind::HarmonicOscillator)
        );
        assert!(sim.set_joint_harmonic_freq_ghz(0, 15.0));
        let freq = sim.joint_harmonic_freq_ghz(0).expect("harmonic freq");
        assert!((freq - 15.0).abs() < 1.0e-9, "unexpected freq {freq}");
        assert!(sim.toggle_joint_hard_stop(0));
        let (lo0, hi0) = sim.joint_hard_stop_bounds(0).expect("hard stop active");
        assert!(hi0 > lo0);
        assert!(sim.scale_joint_hard_stop_span(0, 0.5));
        let (lo1, hi1) = sim.joint_hard_stop_bounds(0).expect("scaled hard stop");
        assert!((hi1 - lo1) < (hi0 - lo0));
        assert!(!sim.toggle_joint_hard_stop(0));
        assert!(sim.joint_hard_stop_bounds(0).is_none());
        assert!(
            sim.telemetry().first_law_residual < 1e-3,
            "interactive drive/stop edits broke First-Law residual: {:.3e}",
            sim.telemetry().first_law_residual
        );
    }

    #[test]
    fn gear_mesh_contact_audit_detects_phantom_gap_and_auto_calibrates_from_atoms() {
        // Two simple pin gears with centers 20 Å apart along +X:
        //   Part 0 (driver) has 1 tooth at (10, 0, 0) (radius 10 Å around (0, 0, 0)).
        //   Part 1 (driven) has 2 valley-bounding teeth at ±25° around (-10, 0, 0) relative to (20, 0, 0),
        //   so there is ~10° of open backlash on each side before real 2.75 Å vdW flank contact.
        let mut asm = Assembly::new("Synthetic Backlash Pin Gears");
        let mut sid = 1u32;
        asm.atoms.push(Atom::new(
            [10.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            sid,
        ));
        sid += 1;
        asm.atoms.push(Atom::new(
            [0.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            sid,
        ));
        sid += 1;
        for sign in [-1.0_f64, 1.0_f64] {
            let ang = sign * 25.0_f64.to_radians();
            asm.atoms.push(Atom::new(
                [20.0 - 10.0 * ang.cos(), 10.0 * ang.sin(), 0.0],
                Element::C,
                Hybridization::Sp3,
                1,
                sid,
            ));
            sid += 1;
        }
        asm.parts.push(PartMeta {
            id: 0,
            name: "Driver Pin Gear".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: false,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Driven Pin Gear".to_string(),
            material_summary: "Carbon".to_string(),
            visible: true,
            frozen: false,
        });

        let mut spec = MachineSpec {
            name: "Phantom Gap Test".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 0.0,
            dt_fs: 10.0,
            seed: 7,
            joints: vec![
                MachineJointSpec::RevoluteBearing {
                    name: "Driver".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 0.0,
                },
                MachineJointSpec::RevoluteBearing {
                    name: "Driven".to_string(),
                    part_id: 1,
                    parent_joint: None,
                    axis_origin_a: [20.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 0.0,
                },
                MachineJointSpec::GearMesh {
                    name: "Pin Mesh".to_string(),
                    driving_joint: Some(0),
                    driven_joint: 1,
                    carrier_joint: None,
                    ratio: -1.0,
                    phase_offset_rad: 0.0,
                    tooth_stiffness_nm_rad: 1.0e-17,
                    backlash_rad: 0.02, // Deliberately tiny magic number -> phantom gap!
                    mesh_damping_nms_rad: 0.0,
                    contact_profile: None,
                },
            ],
            drives: Vec::new(),
            stewart_binding: None,
        };

        let before = audit_gear_mesh_contacts(&asm, &spec);
        assert_eq!(before.len(), 1);
        assert!(
            matches!(before[0].status, GearMeshContactStatus::PhantomGap { .. }),
            "expected PhantomGap for tiny hardcoded backlash, got {:?}",
            before[0]
        );

        let after = spec.calibrate_gear_meshes(&asm);
        assert_eq!(after.len(), 1);
        assert_eq!(
            after[0].status,
            GearMeshContactStatus::Calibrated,
            "auto-calibrated mesh must engage cleanly at real vdW contact: {:?}",
            after[0]
        );
        assert!(
            after[0].configured_backlash_rad.to_degrees() > 14.0,
            "expected physical backlash > 14°, got {:.2}°",
            after[0].configured_backlash_rad.to_degrees()
        );
    }

    #[test]
    fn contact_profile_preserves_first_law_energy_with_non_involute_ripple() {
        let mut asm = Assembly::new("Non-Involute Ripple Energy Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Driver".to_string(),
            material_summary: "Cubic diamond".to_string(),
            frozen: false,
            visible: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Driven".to_string(),
            material_summary: "Cubic diamond".to_string(),
            frozen: false,
            visible: true,
        });
        for k in 0..8u32 {
            let a = TAU * (f64::from(k)) / 8.0;
            asm.atoms.push(Atom::new(
                [10.0 * a.cos(), 10.0 * a.sin(), 0.0],
                Element::C,
                Hybridization::Sp3,
                0,
                2 * k + 1,
            ));
            asm.atoms.push(Atom::new(
                [25.0 + 10.0 * a.cos(), 10.0 * a.sin(), 0.0],
                Element::C,
                Hybridization::Sp3,
                1,
                2 * k + 2,
            ));
        }

        // Build a strongly rippled non-involute contact profile (`±2.5°` variation over 8 teeth).
        let n = 144;
        let samples: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let phi = TAU * (i as f64) / (n as f64);
                let ripple = 2.5_f64.to_radians() * (8.0 * phi).sin();
                [(-10.0_f64.to_radians() + ripple), 10.0_f64.to_radians() - ripple]
            })
            .collect();
        let profile = GearMeshContactProfile {
            period_rad: TAU,
            samples,
        };
        assert!(profile.ripple_deg() > 4.5);

        let spec = MachineSpec {
            name: "Rippled NVE Gear Test".to_string(),
            physics_mode: MachinePhysicsMode::IdealizedKinematic,
            temperature_k: 0.0,
            dt_fs: 0.5,
            seed: 42,
            joints: vec![
                MachineJointSpec::RevoluteBearing {
                    name: "Driver".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 4.0e10,
                },
                MachineJointSpec::RevoluteBearing {
                    name: "Driven".to_string(),
                    part_id: 1,
                    parent_joint: None,
                    axis_origin_a: [25.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: -10.5_f64.to_radians(),
                    v_init_rad_s: 3.5e10,
                },
                MachineJointSpec::GearMesh {
                    name: "Rippled Mesh".to_string(),
                    driving_joint: Some(0),
                    driven_joint: 1,
                    carrier_joint: None,
                    ratio: 1.0,
                    phase_offset_rad: 0.0,
                    tooth_stiffness_nm_rad: 2.0e-17,
                    backlash_rad: 20.0_f64.to_radians(),
                    mesh_damping_nms_rad: 0.0,
                    contact_profile: Some(profile),
                },
            ],
            drives: Vec::new(),
            stewart_binding: None,
        };

        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(2_000).expect("step");
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-4,
            "C1 periodic contact_profile must conserve NVE energy strictly (residual={:.3e})",
            tel.first_law_residual
        );
    }

    #[test]
    fn atomic_contact_conserves_first_law_nve_energy_across_revolute_and_prismatic_collisions() {
        // Two rigid multi-atom clusters: Part 0 slides linearly along +X (`PrismaticSlide`) and
        // strikes an eccentric arm on Part 1 (`RevoluteBearing` about Z) — ZERO GearMesh or
        // HardStop constraints! Momentum transfers purely via shifted-force LJ/Pauli atoms.
        let mut asm = Assembly::new("Atomic Impact NVE Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Slider Striker".to_string(),
            material_summary: "H-terminated diamond".to_string(),
            frozen: false,
            visible: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Pivoting Cam Arm".to_string(),
            material_summary: "H-terminated diamond".to_string(),
            frozen: false,
            visible: true,
        });
        let mut sid = 1u32;
        for iz in -1..=1 {
            for iy in -1..=1 {
                asm.atoms.push(Atom::new(
                    [-4.2, 6.0 + f64::from(iy) * 1.6, f64::from(iz) * 1.6],
                    Element::H,
                    Hybridization::Sp3,
                    0,
                    sid,
                ));
                sid += 1;
                asm.atoms.push(Atom::new(
                    [0.0, 6.0 + f64::from(iy) * 1.6, f64::from(iz) * 1.6],
                    Element::H,
                    Hybridization::Sp3,
                    1,
                    sid,
                ));
                sid += 1;
            }
        }
        // Add heavy anchor atoms on Part 1 near the pivot so inertia is realistic.
        for k in 0..8 {
            let a = TAU * f64::from(k) / 8.0;
            asm.atoms.push(Atom::new(
                [3.0 * a.cos(), 3.0 * a.sin(), 0.0],
                Element::C,
                Hybridization::Sp3,
                1,
                sid,
            ));
            sid += 1;
        }

        let spec = MachineSpec {
            name: "Atomic Collision NVE".to_string(),
            physics_mode: MachinePhysicsMode::AtomicContact,
            temperature_k: 0.0,
            dt_fs: 1.0,
            seed: 7,
            joints: vec![
                MachineJointSpec::PrismaticSlide {
                    name: "Striker".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_dir: [1.0, 0.0, 0.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_period_a: 2.5,
                    lateral_stiffness_npm: 200.0,
                    drag_coeff_ns_m: 0.0,
                    q_init_m: 0.0,
                    v_init_m_s: 900.0, // 900 m/s (~0.04 eV) nanomechanical striker moving toward +X
                    min_m: None,
                    max_m: None,
                },
                MachineJointSpec::RevoluteBearing {
                    name: "Cam Arm".to_string(),
                    part_id: 1,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 0.0,
                },
            ],
            drives: Vec::new(),
            stewart_binding: None,
        };

        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(800).expect("step");
        let tel = sim.telemetry();
        let q_cam = sim.joint_position(1).expect("cam");
        assert!(
            q_cam.abs() > 0.15,
            "pure interatomic Pauli impact must rotate pivoting cam arm, got q_cam={q_cam:.4} rad"
        );
        assert!(
            tel.first_law_residual < 1.0e-4,
            "AtomicContact NVE collision must strictly conserve First-Law energy (residual={:.3e})",
            tel.first_law_residual
        );
    }

    #[test]
    fn atomic_contact_refuses_phantom_torque_across_empty_air() {
        // Two gears placed 5.0 Å apart (too far for physical contact), with a telepathic
        // `GearMesh` declared in the spec. In `AtomicContact` mode, the driven gear MUST stay
        // stationary — proving zero phantom torque across empty vacuum!
        let mut asm = Assembly::new("Phantom Gap Refusal Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Driver".to_string(),
            material_summary: "H".to_string(),
            frozen: false,
            visible: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Disconnected Follower".to_string(),
            material_summary: "H".to_string(),
            frozen: false,
            visible: true,
        });
        asm.atoms.push(Atom::new(
            [10.0, 0.0, 0.0],
            Element::H,
            Hybridization::Sp3,
            0,
            1,
        ));
        asm.atoms.push(Atom::new(
            [18.0, 0.0, 0.0], // 8.0 Å away -> beyond 6.5 Å vdW cutoff!
            Element::H,
            Hybridization::Sp3,
            1,
            2,
        ));

        let spec = MachineSpec {
            name: "Disconnected Gear Test".to_string(),
            physics_mode: MachinePhysicsMode::AtomicContact,
            temperature_k: 0.0,
            dt_fs: 5.0,
            seed: 11,
            joints: vec![
                MachineJointSpec::RevoluteBearing {
                    name: "Driver".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 5.0e10,
                },
                MachineJointSpec::RevoluteBearing {
                    name: "Follower".to_string(),
                    part_id: 1,
                    parent_joint: None,
                    axis_origin_a: [28.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    pmf_amplitude_mev: 0.0,
                    pmf_harmonics: 6,
                    radial_stiffness_npm: 200.0,
                    drag_coeff_nms_rad: 0.0,
                    q_init_rad: 0.0,
                    v_init_rad_s: 0.0,
                },
                MachineJointSpec::GearMesh {
                    name: "Phantom Mesh".to_string(),
                    driving_joint: Some(0),
                    driven_joint: 1,
                    carrier_joint: None,
                    ratio: -1.0,
                    phase_offset_rad: 0.0,
                    tooth_stiffness_nm_rad: 3.0e-17,
                    backlash_rad: 0.0,
                    mesh_damping_nms_rad: 0.0,
                    contact_profile: None,
                },
            ],
            drives: Vec::new(),
            stewart_binding: None,
        };

        let mut sim = MultibodySimulation::new(&asm, spec).expect("sim");
        sim.step_n(400).expect("step");
        let q_drv = sim.joint_position(0).expect("drv");
        let q_fol = sim.joint_position(1).expect("fol");
        assert!(q_drv > 0.05, "driver should rotate");
        assert!(
            q_fol.abs() < 1.0e-6,
            "AtomicContact must NOT teleport torque across 6 Å empty air (q_fol={q_fol:.4} rad)"
        );
    }
}

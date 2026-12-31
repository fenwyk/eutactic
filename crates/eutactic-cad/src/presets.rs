//! Built-in parametric nanomechanical assembly presets for `eutactic`.

use eutactic_core::{
    Assembly, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig, DrcReport,
    Element, KinematicMate, MaterializeError, Motif, PartMeta, Passivant, PassivationOptions,
    PassivationStats, VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal,
    passivate_part, run_drc,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::heteroatomic::{HeteroatomicBearingParams, build_heteroatomic_bearing};
use crate::machine_presets::{
    PlanetaryReducerParams, StewartWorkstationParams, build_planetary_reducer,
    build_stewart_workstation, planetary_reducer_machine_spec, stewart_workstation_machine_spec,
};
use crate::orthogonal_gears::{
    OrthogonalGearsParams, build_orthogonal_gears, orthogonal_gears_machine_spec,
};
use crate::reactive_subbox::{ReactiveSubboxParams, build_reactive_subbox};
use crate::standard_parts::{
    FlexureHingeParams, InvoluteGearParams, Pdk0InterlockParams, Pdk1RotaryParams,
    build_flexure_hinge, build_involute_gear_pair, build_pdk0_interlock, build_pdk1_rotary,
};
use crate::stewart_platform::{StewartPlatformParams, build_stewart_platform};

/// Built-in parametric assembly preset selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetKind {
    /// M1 Hero assembly: H-passivated cubic-diamond housing + concentric CNT shaft (~10k atoms).
    SleeveBearing,
    /// M4.5 Heteroatomic strained-shell bearing (`C, Si, O, S, N, F, H` striped housing & sulfur race).
    HeteroatomicBearing,
    /// Concentric double-walled CNT linear actuator with prismatic stroke mate.
    TelescopingStrut,
    /// M4 Showcase: 6-DOF Diamondoid/CNT Stewart Platform (Hexapod) mechanical arm.
    StewartArm,
    /// M5b Multiscale Reactive Tool-Tip + Diamond Workpiece Sub-Box (~500 atoms).
    ReactiveSubbox,
    /// M10 Relaxed diamond `(100) 2×1` dimer-row seed crystal for live mechanosynthetic growth.
    Diamond100Seed,
    /// M11 6-part Planetary Diamondoid Gear Reducer (`4:1` Willis epicyclic, interactive & `>= 100k`).
    PlanetaryReducer,
    /// M11 20 nm 6-DOF Stewart Workstation + Rotary Feedstock Carousel (`>= 100k` at full scale).
    StewartWorkstation,
    /// M3 Physical `PDK-0` diamondoid sliding-rod + beveled steric lock knob cell (`steric` bridge).
    Pdk0Interlock,
    /// M3 Physical `PDK-1` Merkle rotary lock-and-balance pivot cell (`steric` bridge).
    Pdk1Rotary,
    /// M3 Monolithic cubic-diamond compliant leaf-spring flexure hinge.
    FlexureHinge,
    /// M3 Meshing diamondoid sun-and-planet involute-quantized gear pair.
    InvoluteGear,
    /// 90° Orthogonal diamondoid right-angle gear pair with concentric CNT bearings & `(111)` thrust caps.
    OrthogonalGears,
    /// L-shaped cubic diamond channel exercising `(100) 2×1` dimers & concave-corner passivation.
    ConcaveChannel,
    /// ~1,000,000-atom cubic-diamond benchmark block for 60 fps viewport testing.
    MillionAtomBenchmark,
}

impl PresetKind {
    /// Ordered list of all built-in presets.
    pub const ALL: [Self; 15] = [
        Self::HeteroatomicBearing,
        Self::SleeveBearing,
        Self::TelescopingStrut,
        Self::StewartArm,
        Self::PlanetaryReducer,
        Self::OrthogonalGears,
        Self::StewartWorkstation,
        Self::ReactiveSubbox,
        Self::Diamond100Seed,
        Self::Pdk0Interlock,
        Self::Pdk1Rotary,
        Self::FlexureHinge,
        Self::InvoluteGear,
        Self::ConcaveChannel,
        Self::MillionAtomBenchmark,
    ];

    /// Plain-language display title for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::HeteroatomicBearing => "Heteroatomic Bearing",
            Self::SleeveBearing => "Diamondoid Sleeve Bearing",
            Self::TelescopingStrut => "Telescoping Nanotube Strut",
            Self::StewartArm => "6-DOF Mechanical Arm (Hexapod)",
            Self::PlanetaryReducer => "Planetary Diamondoid Reducer",
            Self::OrthogonalGears => "90° Orthogonal Gear Pair",
            Self::StewartWorkstation => "Stewart Workstation + Carousel",
            Self::ReactiveSubbox => "Reactive Tool-Tip Sub-Box",
            Self::Diamond100Seed => "Diamond (100) 2×1 Seed",
            Self::Pdk0Interlock => "PDK-0 Steric Interlock",
            Self::Pdk1Rotary => "PDK-1 Rotary Linkage",
            Self::FlexureHinge => "Diamondoid Flexure Hinge",
            Self::InvoluteGear => "Diamondoid Planetary Gear",
            Self::ConcaveChannel => "Concave Diamond Channel",
            Self::MillionAtomBenchmark => "One-Million-Atom Benchmark",
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::HeteroatomicBearing => "heteroatomic-bearing",
            Self::SleeveBearing => "sleeve-bearing",
            Self::TelescopingStrut => "telescoping-strut",
            Self::StewartArm => "stewart-arm",
            Self::PlanetaryReducer => "planetary-reducer",
            Self::OrthogonalGears => "orthogonal-gears",
            Self::StewartWorkstation => "stewart-workstation",
            Self::ReactiveSubbox => "reactive-subbox",
            Self::Diamond100Seed => "diamond-100-seed",
            Self::Pdk0Interlock => "pdk0-interlock",
            Self::Pdk1Rotary => "pdk1-rotary",
            Self::FlexureHinge => "flexure-hinge",
            Self::InvoluteGear => "involute-gear",
            Self::ConcaveChannel => "concave-channel",
            Self::MillionAtomBenchmark => "million-atom",
        }
    }

    /// Parses a CLI slug into a [`PresetKind`].
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "heteroatomic-bearing" => Some(Self::HeteroatomicBearing),
            "sleeve-bearing" => Some(Self::SleeveBearing),
            "telescoping-strut" => Some(Self::TelescopingStrut),
            "stewart-arm" => Some(Self::StewartArm),
            "planetary-reducer" => Some(Self::PlanetaryReducer),
            "orthogonal-gears" => Some(Self::OrthogonalGears),
            "stewart-workstation" => Some(Self::StewartWorkstation),
            "reactive-subbox" => Some(Self::ReactiveSubbox),
            "diamond-100-seed" => Some(Self::Diamond100Seed),
            "pdk0-interlock" => Some(Self::Pdk0Interlock),
            "pdk1-rotary" => Some(Self::Pdk1Rotary),
            "flexure-hinge" => Some(Self::FlexureHinge),
            "involute-gear" => Some(Self::InvoluteGear),
            "concave-channel" => Some(Self::ConcaveChannel),
            "million-atom" => Some(Self::MillionAtomBenchmark),
            _ => None,
        }
    }
}

/// Parametric controls for the M1 Hero diamondoid/CNT sleeve bearing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleeveBearingParams {
    /// Housing outer radius in Ångströms (`15.0..=30.0`).
    pub outer_radius_angstrom: f64,
    /// Housing inner bore radius in Ångströms (`9.0..=20.0`).
    pub bore_radius_angstrom: f64,
    /// Housing axial length in Ångströms (`14.0..=60.0`).
    pub housing_length_angstrom: f64,
    /// Extra shaft overhang beyond each housing face in Ångströms.
    pub shaft_overhang_angstrom: f64,
    /// Armchair CNT shaft chiral index `n` (generates `(n, n)`).
    pub shaft_cnt_n: u32,
    /// Enable `(100) 2×1` dimer-row reconstruction on the diamond housing.
    pub reconstruct_100_dimers: bool,
    /// Surface passivation species for exposed diamond and CNT rims.
    pub passivant: Passivant,
}

impl Default for SleeveBearingParams {
    fn default() -> Self {
        Self {
            outer_radius_angstrom: 21.0,
            bore_radius_angstrom: 11.9,
            housing_length_angstrom: 36.0,
            shaft_overhang_angstrom: 10.0,
            shaft_cnt_n: 10,
            reconstruct_100_dimers: false,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the concentric double-walled CNT telescoping strut.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TelescopingStrutParams {
    /// Outer armchair CNT chiral index `n` (default `10`, radius `6.79 Å`).
    pub outer_cnt_n: u32,
    /// Inner armchair CNT chiral index `n` (default `5`, radius `3.39 Å`, gap `0.34 nm`).
    pub inner_cnt_n: u32,
    /// Outer sleeve length in Ångströms.
    pub sleeve_length_angstrom: f64,
    /// Inner piston length in Ångströms.
    pub piston_length_angstrom: f64,
    /// Surface passivation species on open nanotube rims.
    pub passivant: Passivant,
}

impl Default for TelescopingStrutParams {
    fn default() -> Self {
        Self {
            outer_cnt_n: 10,
            inner_cnt_n: 5,
            sleeve_length_angstrom: 36.0,
            // Inner piston overhangs both ends of the outer sleeve (`+12 Å` each side) so 100% of
            // the sleeve stays overlapped across the full ±6 Å stroke (canceling Cumings–Zettl
            // end-retraction bias) while welded diamondoid end-stop caps prevent 6-DOF escape.
            piston_length_angstrom: 60.0,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the concave L-shaped diamond channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConcaveChannelParams {
    /// Outer block width and height in Ångströms.
    pub span_angstrom: f64,
    /// Depth along Z in Ångströms.
    pub depth_angstrom: f64,
    /// Enable `(100) 2×1` diamond dimer reconstruction.
    pub reconstruct_100_dimers: bool,
    /// Concave-corner clash resolution policy.
    pub bridge_concave_corners: bool,
    /// Surface passivation species.
    pub passivant: Passivant,
}

impl Default for ConcaveChannelParams {
    fn default() -> Self {
        Self {
            span_angstrom: 18.0,
            depth_angstrom: 14.4,
            reconstruct_100_dimers: true,
            bridge_concave_corners: true,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Parametric controls for the M10 Diamond `(100) 2×1` mechanosynthesis seed crystal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Diamond100SeedParams {
    /// Lateral width in X and Y (`Å`, default `15.2 Å`).
    pub width_angstrom: f64,
    /// Slab thickness along Z (`Å`, default `7.8 Å`).
    pub thickness_angstrom: f64,
    /// Surface passivation species (default `Hydrogen`).
    pub passivant: Passivant,
}

impl Default for Diamond100SeedParams {
    fn default() -> Self {
        Self {
            width_angstrom: 15.2,
            thickness_angstrom: 7.8,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Tagged parameter bundle for any built-in preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PresetParams {
    /// Heteroatomic strained-shell bearing (`C/Si/O/S/N/F/H`).
    HeteroatomicBearing(HeteroatomicBearingParams),
    /// Diamondoid/CNT sleeve bearing.
    SleeveBearing(SleeveBearingParams),
    /// Double-walled CNT telescoping strut.
    TelescopingStrut(TelescopingStrutParams),
    /// 6-DOF Diamondoid/CNT Stewart Platform mechanical arm.
    StewartArm(StewartPlatformParams),
    /// M5b Multiscale Reactive Tool-Tip + Workpiece Sub-Box.
    ReactiveSubbox(ReactiveSubboxParams),
    /// M10 Relaxed Diamond `(100) 2×1` mechanosynthesis seed crystal.
    Diamond100Seed(Diamond100SeedParams),
    /// M11 6-part Planetary Diamondoid Gear Reducer (`4:1` Willis epicyclic).
    PlanetaryReducer(PlanetaryReducerParams),
    /// M11 20 nm 6-DOF Stewart Workstation + Rotary Feedstock Carousel.
    StewartWorkstation(StewartWorkstationParams),
    /// Physical `PDK-0` diamondoid sliding-rod steric interlock cell.
    Pdk0Interlock(Pdk0InterlockParams),
    /// Physical `PDK-1` Merkle rotary lock-and-balance cell.
    Pdk1Rotary(Pdk1RotaryParams),
    /// Monolithic cubic-diamond compliant flexure hinge.
    FlexureHinge(FlexureHingeParams),
    /// Meshing diamondoid involute gear pair.
    InvoluteGear(InvoluteGearParams),
    /// 90° Orthogonal diamondoid right-angle gear pair with CNT bearings & `(111)` thrust caps.
    OrthogonalGears(OrthogonalGearsParams),
    /// Concave diamond channel.
    ConcaveChannel(ConcaveChannelParams),
    /// ~1,000,000-atom diamond cube benchmark.
    MillionAtomBenchmark,
}

impl PresetParams {
    /// Returns the default parameter set for `kind`.
    #[must_use]
    pub fn default_for(kind: PresetKind) -> Self {
        match kind {
            PresetKind::HeteroatomicBearing => {
                Self::HeteroatomicBearing(HeteroatomicBearingParams::default())
            }
            PresetKind::SleeveBearing => Self::SleeveBearing(SleeveBearingParams::default()),
            PresetKind::TelescopingStrut => {
                Self::TelescopingStrut(TelescopingStrutParams::default())
            }
            PresetKind::StewartArm => Self::StewartArm(StewartPlatformParams::default()),
            PresetKind::ReactiveSubbox => Self::ReactiveSubbox(ReactiveSubboxParams::default()),
            PresetKind::Diamond100Seed => Self::Diamond100Seed(Diamond100SeedParams::default()),
            PresetKind::PlanetaryReducer => {
                Self::PlanetaryReducer(PlanetaryReducerParams::default())
            }
            PresetKind::StewartWorkstation => {
                Self::StewartWorkstation(StewartWorkstationParams::default())
            }
            PresetKind::Pdk0Interlock => Self::Pdk0Interlock(Pdk0InterlockParams::default()),
            PresetKind::Pdk1Rotary => Self::Pdk1Rotary(Pdk1RotaryParams::default()),
            PresetKind::FlexureHinge => Self::FlexureHinge(FlexureHingeParams::default()),
            PresetKind::InvoluteGear => Self::InvoluteGear(InvoluteGearParams::default()),
            PresetKind::OrthogonalGears => Self::OrthogonalGears(OrthogonalGearsParams::default()),
            PresetKind::ConcaveChannel => Self::ConcaveChannel(ConcaveChannelParams::default()),
            PresetKind::MillionAtomBenchmark => Self::MillionAtomBenchmark,
        }
    }

    /// Returns the matching [`PresetKind`].
    #[must_use]
    pub const fn kind(&self) -> PresetKind {
        match self {
            Self::HeteroatomicBearing(_) => PresetKind::HeteroatomicBearing,
            Self::SleeveBearing(_) => PresetKind::SleeveBearing,
            Self::TelescopingStrut(_) => PresetKind::TelescopingStrut,
            Self::StewartArm(_) => PresetKind::StewartArm,
            Self::ReactiveSubbox(_) => PresetKind::ReactiveSubbox,
            Self::Diamond100Seed(_) => PresetKind::Diamond100Seed,
            Self::PlanetaryReducer(_) => PresetKind::PlanetaryReducer,
            Self::StewartWorkstation(_) => PresetKind::StewartWorkstation,
            Self::Pdk0Interlock(_) => PresetKind::Pdk0Interlock,
            Self::Pdk1Rotary(_) => PresetKind::Pdk1Rotary,
            Self::FlexureHinge(_) => PresetKind::FlexureHinge,
            Self::InvoluteGear(_) => PresetKind::InvoluteGear,
            Self::OrthogonalGears(_) => PresetKind::OrthogonalGears,
            Self::ConcaveChannel(_) => PresetKind::ConcaveChannel,
            Self::MillionAtomBenchmark => PresetKind::MillionAtomBenchmark,
        }
    }
}

/// Complete output of a parametric build + Atomic DRC pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildOutput {
    /// Materialized and passivated assembly.
    pub assembly: Assembly,
    /// Atomic DRC audit report.
    pub drc: DrcReport,
    /// Combined passivation telemetry across all parts.
    pub passivation: PassivationStats,
}

/// Builds the requested preset and runs Atomic DRC (skipped on the 1M-atom render benchmark
/// so the viewport stress scene builds in under a second).
pub fn build_preset(
    params: &PresetParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    match *params {
        PresetParams::HeteroatomicBearing(p) => build_heteroatomic_bearing(p, budget),
        PresetParams::SleeveBearing(p) => build_sleeve_bearing(p, budget),
        PresetParams::TelescopingStrut(p) => build_telescoping_strut(p, budget),
        PresetParams::StewartArm(p) => build_stewart_platform(p, budget),
        PresetParams::ReactiveSubbox(p) => build_reactive_subbox(p, budget),
        PresetParams::Diamond100Seed(p) => build_diamond_100_seed(p, budget),
        PresetParams::PlanetaryReducer(p) => build_planetary_reducer(p, budget),
        PresetParams::StewartWorkstation(p) => build_stewart_workstation(p, budget),
        PresetParams::Pdk0Interlock(p) => build_pdk0_interlock(p, budget),
        PresetParams::Pdk1Rotary(p) => build_pdk1_rotary(p, budget),
        PresetParams::FlexureHinge(p) => build_flexure_hinge(p, budget),
        PresetParams::InvoluteGear(p) => build_involute_gear_pair(p, budget),
        PresetParams::OrthogonalGears(p) => build_orthogonal_gears(p, budget),
        PresetParams::ConcaveChannel(p) => build_concave_channel(p, budget),
        PresetParams::MillionAtomBenchmark => build_million_atom_benchmark(budget),
    }
}

/// Returns the calibrated [`eutactic_phys::MachineSpec`] for any built-in [`PresetParams`]
/// (falling back to [`eutactic_phys::MachineSpec::from_assembly_mates`] for general presets).
#[must_use]
pub fn default_machine_spec_for_preset(
    params: &PresetParams,
    assembly: &Assembly,
) -> eutactic_phys::MachineSpec {
    match *params {
        PresetParams::PlanetaryReducer(p) => planetary_reducer_machine_spec(p),
        PresetParams::OrthogonalGears(p) => {
            let mut spec = orthogonal_gears_machine_spec(p);
            let _ = spec.calibrate_gear_meshes(assembly);
            spec
        }
        PresetParams::StewartArm(p) => crate::machine_presets::stewart_arm_machine_spec(p),
        PresetParams::StewartWorkstation(p) => stewart_workstation_machine_spec(p),
        PresetParams::TelescopingStrut(_) => {
            let mut spec = eutactic_phys::MachineSpec::from_assembly_mates(assembly);
            spec.dt_fs = 15.0;
            if let Some(eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                amplitude_si,
                frequency_hz,
                ..
            }) = spec.drives.first_mut()
            {
                // Sized to drive a smooth ±5 Å stroke inside the ±9 Å clear travel envelope without
                // ever sticking or hitting end-stops at 1× drive (while welded caps bound 6-DOF).
                *amplitude_si = 0.22e-9;
                *frequency_hz = 1.2e10;
            }
            spec
        }
        PresetParams::Pdk0Interlock(_) => {
            let mut spec = eutactic_phys::MachineSpec::from_assembly_mates(assembly);
            // Physical repulsive steric barrier of Rod A's knob stops Rod B before interpenetration.
            if let Some(eutactic_phys::MachineJointSpec::PrismaticSlide { min_m, max_m, .. }) =
                spec.joints.first_mut()
            {
                *min_m = Some(0.0);
                *max_m = Some(0.75 * eutactic_phys::ANGSTROM_TO_M);
            }
            if let Some(eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                amplitude_si, ..
            }) = spec.drives.first_mut()
            {
                *amplitude_si = 0.15e-9;
            }
            spec.joints.push(eutactic_phys::MachineJointSpec::HardStop {
                name: "Rod A steric interlock stop".to_string(),
                target_joint: 0,
                min_q: 0.0,
                max_q: 0.75 * eutactic_phys::ANGSTROM_TO_M,
                wall_stiffness_si: 420.0,
                cubic_wall_si: 2.0e22,
            });
            spec
        }
        PresetParams::ReactiveSubbox(_) => {
            // Models the carved tooltip suspended by the M4 Stewart arm's calibrated axial
            // stiffness (`~45 N/m`), oscillating cleanly in the safe pre-capture standoff band
            // above the 4.5 Å radical cold-weld horizon (Place / Reactive MD drives capture).
            eutactic_phys::MachineSpec {
                name: assembly.name.clone(),
                physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
                temperature_k: 300.0,
                dt_fs: 5.0,
                seed: 0xE07A_C71C_0011_0005,
                joints: vec![eutactic_phys::MachineJointSpec::CompliantFlexure {
                    name: "Tooltip Arm Suspension (Z)".to_string(),
                    part_id: 1,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 0.0, 1.0],
                    is_rotational: false,
                    stiffness_si: 45.0,
                    cubic_stiffness_si: 5.0e20,
                    drag_coeff_si: 1.5e-13,
                    q_init: 0.0,
                    v_init: 0.0,
                    calibration_source: eutactic_phys::ComplianceCalibrationSource::HandTyped,
                }],
                drives: vec![eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                    name: "Approach Probe Oscillation".to_string(),
                    target_joint: 0,
                    amplitude_si: 2.5e-9,
                    frequency_hz: 1.5e10,
                    phase_rad: 0.0,
                }],
                stewart_binding: None,
                modal_parts: Vec::new(),
                fluid_zones: Vec::new(),
            }
        }
        PresetParams::FlexureHinge(_) => {
            let mut spec = eutactic_phys::MachineSpec {
                name: assembly.name.clone(),
                physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
                temperature_k: 300.0,
                dt_fs: 15.0,
                seed: 0xE07A_C71C_0011_0001,
                joints: vec![eutactic_phys::MachineJointSpec::CompliantFlexure {
                    name: "Diamond Leaf Flexure (Y)".to_string(),
                    part_id: 0,
                    parent_joint: None,
                    axis_origin_a: [0.0, 0.0, 0.0],
                    axis_dir: [0.0, 1.0, 0.0],
                    is_rotational: false,
                    stiffness_si: 0.0,
                    cubic_stiffness_si: 0.0,
                    drag_coeff_si: 0.0,
                    q_init: 0.0,
                    v_init: 0.0,
                    calibration_source: eutactic_phys::ComplianceCalibrationSource::HandTyped,
                }],
                drives: vec![eutactic_phys::MachineDriveSpec::HarmonicOscillator {
                    name: "Tip Actuation".to_string(),
                    target_joint: 0,
                    amplitude_si: 2.0e-9,
                    frequency_hz: 1.5e10,
                    phase_rad: 0.0,
                }],
                stewart_binding: None,
                modal_parts: Vec::new(),
                fluid_zones: Vec::new(),
            };
            let delta = eutactic_phys::select_bundled_delta_for_assembly(assembly);
            let cfg = eutactic_phys::FlexureProbeConfig {
                relax_steps: 60,
                ..eutactic_phys::FlexureProbeConfig::default()
            };
            let _ = eutactic_phys::calibrate_machine_compliance(
                assembly,
                &mut spec,
                &cfg,
                delta.as_ref(),
            );
            spec
        }
        _ => eutactic_phys::MachineSpec::from_assembly_mates(assembly),
    }
}

fn build_sleeve_bearing(
    p: SleeveBearingParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    if p.outer_radius_angstrom <= p.bore_radius_angstrom + 2.5 {
        return Err(MaterializeError::InvalidParameters(
            "Housing outer radius must exceed bore radius by at least 2.5 Å.".to_string(),
        ));
    }

    let mut asm = Assembly::new("Diamondoid Sleeve Bearing");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let housing_vol = VolumeExpr::tube(
        DVec3::ZERO,
        DVec3::Z,
        p.bore_radius_angstrom,
        p.outer_radius_angstrom,
        p.housing_length_angstrom * 0.5,
    );

    let mut housing_atoms =
        materialize_crystal(&frame, &housing_vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(housing_atoms.len()).unwrap_or(0));

    // Prune isolated 0- or 1-bonded protruding edge carbons produced by curved cylindrical cuts
    // so the bore wall is structurally clean before passivation.
    prune_undercoordinated_stubs(&mut housing_atoms, 0, 2);

    // Freeze the outer rim of the housing so MD simulations anchor the bearing shell cleanly.
    let freeze_r = p.outer_radius_angstrom - 2.2;
    for a in &mut housing_atoms {
        if a.pos[0].hypot(a.pos[1]) >= freeze_r {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }

    infer_part_bonds(&mut housing_atoms, 0);
    let opts = PassivationOptions {
        reconstruct_100_dimers: p.reconstruct_100_dimers,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let mut total_stats = passivate_part(
        &mut housing_atoms,
        0,
        &opts,
        &mut asm.next_stable_id,
        budget,
    )?;

    let shaft_len = p.housing_length_angstrom + 2.0 * p.shaft_overhang_angstrom;
    let cnt_spec = CntSpec::carbon(p.shaft_cnt_n, p.shaft_cnt_n, shaft_len);
    let mut shaft_atoms = generate_cnt(&cnt_spec, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(shaft_atoms.len()).unwrap_or(0));

    // Covalently weld compact `[111]` diamondoid axial thrust collars onto the overhanging CNT
    // shaft ends at `~4.9 Å` outside both housing end-faces so the collar clears the radial
    // bore equilibrium gap during normal spin while physically retaining the shaft axially in 6-DOF.
    let housing_z_max = housing_atoms
        .iter()
        .map(|a| a.pos[2].abs())
        .fold(p.housing_length_angstrom * 0.5, f64::max);
    let collar_inner_z = housing_z_max + 4.9;
    let collar_thick = 3.6;
    let collar_r = (p.bore_radius_angstrom + 2.0).min(p.outer_radius_angstrom - 1.5);
    let z_shaft_max = shaft_atoms
        .iter()
        .map(|a| a.pos[2].abs())
        .fold(0.0_f64, f64::max);
    if z_shaft_max >= collar_inner_z + 1.0 && collar_r > cnt_spec.radius_angstrom() + 2.4 {
        let q_111 = glam::DQuat::from_rotation_arc(DVec3::ONE.normalize(), DVec3::Z);
        let collar_frame = CrystalFrame {
            motif: Motif::cubic_diamond(3.567),
            transform: eutactic_core::RigidTransform {
                translation: DVec3::ZERO,
                rotation: q_111,
            },
        };
        let top_collar = VolumeExpr::tube(
            DVec3::new(0.0, 0.0, collar_inner_z + collar_thick * 0.5),
            DVec3::Z,
            (cnt_spec.radius_angstrom() - 1.2).max(2.0),
            collar_r,
            collar_thick * 0.5,
        );
        let bot_collar = VolumeExpr::tube(
            DVec3::new(0.0, 0.0, -(collar_inner_z + collar_thick * 0.5)),
            DVec3::Z,
            (cnt_spec.radius_angstrom() - 1.2).max(2.0),
            collar_r,
            collar_thick * 0.5,
        );
        let mut collars =
            materialize_crystal(&collar_frame, &top_collar, 1, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(collars.len()).unwrap_or(0));
        let mut bot_c =
            materialize_crystal(&collar_frame, &bot_collar, 1, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(bot_c.len()).unwrap_or(0));
        collars.append(&mut bot_c);
        prune_undercoordinated_stubs(&mut collars, 1, 2);
        crate::recipe::weld_atoms_covalently(&mut collars, shaft_atoms, 1);
        shaft_atoms = collars;
    } else {
        infer_part_bonds(&mut shaft_atoms, 1);
    }

    let shaft_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let s_stats = passivate_part(
        &mut shaft_atoms,
        1,
        &shaft_opts,
        &mut asm.next_stable_id,
        budget,
    )?;
    total_stats.passivants_added += s_stats.passivants_added;
    total_stats.concave_bridges_inserted += s_stats.concave_bridges_inserted;

    // Offset shaft bond targets before concatenating into `asm.atoms`.
    let offset = housing_atoms.len();
    for a in &mut shaft_atoms {
        let remapped: Vec<_> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond Housing".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: format!(
            "Carbon Nanotube Shaft ({},{})",
            p.shaft_cnt_n, p.shaft_cnt_n
        ),
        material_summary: format!(
            "Armchair CNT, radius {:.2} nm",
            cnt_spec.radius_angstrom() * 0.1
        ),
        visible: true,
        frozen: false,
    });

    asm.mates.push(KinematicMate::Revolute {
        name: "Shaft rotation".to_string(),
        part_id: 1,
        axis_origin: DVec3::ZERO,
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: 0.0,
        max_deg: 360.0,
    });

    asm.atoms = housing_atoms;
    asm.atoms.extend(shaft_atoms);

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: total_stats,
    })
}

fn build_telescoping_strut(
    p: TelescopingStrutParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    if p.outer_cnt_n <= p.inner_cnt_n + 1 {
        return Err(MaterializeError::InvalidParameters(
            "Outer nanotube index must exceed inner nanotube index by at least 2.".to_string(),
        ));
    }
    let mut asm = Assembly::new("Telescoping Nanotube Strut");
    let outer_spec = CntSpec::carbon(p.outer_cnt_n, p.outer_cnt_n, p.sleeve_length_angstrom);
    let inner_spec = CntSpec::carbon(p.inner_cnt_n, p.inner_cnt_n, p.piston_length_angstrom);

    let mut outer = generate_cnt(&outer_spec, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(outer.len()).unwrap_or(0));
    for a in &mut outer {
        if a.pos[2] < -p.sleeve_length_angstrom * 0.35 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    infer_part_bonds(&mut outer, 0);
    let opts = PassivationOptions {
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FlagOnly,
        ..PassivationOptions::default()
    };
    let mut stats = passivate_part(&mut outer, 0, &opts, &mut asm.next_stable_id, budget)?;

    let mut inner = generate_cnt(&inner_spec, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(inner.len()).unwrap_or(0));

    // When the inner piston overhangs the outer sleeve (`>= 10 Å` total overhang), covalently weld
    // compact `[111]` diamondoid end-stop bumper caps onto both ends of the inner CNT so the
    // actuator has real atomic travel limits and can never shoot out of its sleeve in Free 6-DOF.
    let z_inner_min = inner.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
    let z_inner_max = inner
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let z_outer_max = outer.iter().map(|a| a.pos[2].abs()).fold(0.0_f64, f64::max);
    if z_inner_max - z_outer_max >= 5.5 {
        let cap_r = (outer_spec.radius_angstrom() + 1.5).max(inner_spec.radius_angstrom() + 3.2);
        let cap_thick = 3.2;
        let q_111 = glam::DQuat::from_rotation_arc(DVec3::ONE.normalize(), DVec3::Z);
        let cap_frame = CrystalFrame {
            motif: Motif::cubic_diamond(3.567),
            transform: eutactic_core::RigidTransform {
                translation: DVec3::ZERO,
                rotation: q_111,
            },
        };
        let top_cap_vol = VolumeExpr::cylinder(
            DVec3::new(0.0, 0.0, z_inner_max + 1.45 + cap_thick * 0.5),
            DVec3::Z,
            cap_r,
            cap_thick * 0.5,
        );
        let bot_cap_vol = VolumeExpr::cylinder(
            DVec3::new(0.0, 0.0, z_inner_min - 1.45 - cap_thick * 0.5),
            DVec3::Z,
            cap_r,
            cap_thick * 0.5,
        );
        let mut caps =
            materialize_crystal(&cap_frame, &top_cap_vol, 1, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(caps.len()).unwrap_or(0));
        let mut bot_caps =
            materialize_crystal(&cap_frame, &bot_cap_vol, 1, asm.next_stable_id, budget)?;
        asm.next_stable_id = asm
            .next_stable_id
            .wrapping_add(u32::try_from(bot_caps.len()).unwrap_or(0));
        caps.append(&mut bot_caps);
        prune_undercoordinated_stubs(&mut caps, 1, 2);
        crate::recipe::weld_atoms_covalently(&mut caps, inner, 1);
        inner = caps;
    } else {
        infer_part_bonds(&mut inner, 1);
    }

    let inner_pass_opts = PassivationOptions {
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let s2 = passivate_part(
        &mut inner,
        1,
        &inner_pass_opts,
        &mut asm.next_stable_id,
        budget,
    )?;
    stats.passivants_added += s2.passivants_added;
    stats.concave_bridges_inserted += s2.concave_bridges_inserted;

    let offset = outer.len();
    for a in &mut inner {
        let remapped: Vec<_> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| eutactic_core::InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }

    asm.parts.push(PartMeta {
        id: 0,
        name: format!("Outer Sleeve ({},{})", p.outer_cnt_n, p.outer_cnt_n),
        material_summary: format!("Radius {:.2} nm", outer_spec.radius_angstrom() * 0.1),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: format!("Inner Piston ({},{})", p.inner_cnt_n, p.inner_cnt_n),
        material_summary: format!("Radius {:.2} nm", inner_spec.radius_angstrom() * 0.1),
        visible: true,
        frozen: false,
    });

    // Keep operating stroke inside the symmetric full-overlap zone when the inner piston overhangs
    // the outer sleeve so net axial vdW edge-retraction forces cancel to ~0 across the stroke.
    let overhang_stroke = (p.piston_length_angstrom - p.sleeve_length_angstrom) * 0.5;
    let max_stroke = if overhang_stroke >= 4.0 {
        overhang_stroke
    } else {
        (p.sleeve_length_angstrom * 0.4).max(4.0)
    };
    asm.mates.push(KinematicMate::Prismatic {
        name: "Telescoping stroke".to_string(),
        part_id: 1,
        axis_dir: DVec3::Z,
        offset_angstrom: 0.0,
        min_angstrom: -max_stroke,
        max_angstrom: max_stroke,
    });

    asm.atoms = outer;
    asm.atoms.extend(inner);
    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

fn build_concave_channel(
    p: ConcaveChannelParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("Concave Diamond Channel");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let half = p.span_angstrom * 0.5;
    let half_z = p.depth_angstrom * 0.5;
    let full = VolumeExpr::aabb(
        DVec3::new(-half, -half, -half_z),
        DVec3::new(half, half, half_z),
    );
    let notch = VolumeExpr::aabb(
        DVec3::new(0.0, 0.0, -half_z - 1.0),
        DVec3::new(half + 1.0, half + 1.0, half_z + 1.0),
    );
    let vol = full.difference(notch);

    let mut atoms = materialize_crystal(&frame, &vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, 0, 2);
    infer_part_bonds(&mut atoms, 0);

    let opts = PassivationOptions {
        reconstruct_100_dimers: p.reconstruct_100_dimers,
        concave_policy: if p.bridge_concave_corners {
            ConcavePolicy::FillWith(Element::C)
        } else {
            ConcavePolicy::FlagOnly
        },
        default_passivant: p.passivant,
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, 0, &opts, &mut asm.next_stable_id, budget)?;

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond L-Channel".to_string(),
        material_summary: format!("Cubic diamond ({})", p.passivant.display_name()),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

fn build_diamond_100_seed(
    p: Diamond100SeedParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("Diamond (100) 2×1 Seed");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    let half_xy = (p.width_angstrom.clamp(10.0, 36.0)) * 0.5;
    let thickness = p.thickness_angstrom.clamp(5.0, 18.0);
    let z_max = 3.2;
    let z_min = z_max - thickness;
    let vol = VolumeExpr::aabb(
        DVec3::new(-half_xy, -half_xy, z_min),
        DVec3::new(half_xy, half_xy, z_max),
    );

    let mut atoms = materialize_crystal(&frame, &vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, 0, 2);
    infer_part_bonds(&mut atoms, 0);

    let opts = PassivationOptions {
        reconstruct_100_dimers: true,
        dimer_axis: DVec3::new(1.0, 1.0, 0.0).normalize(),
        concave_policy: ConcavePolicy::FillWith(Element::C),
        default_passivant: p.passivant,
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, 0, &opts, &mut asm.next_stable_id, budget)?;

    let min_z = atoms.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
    for a in &mut atoms {
        if a.pos[2] <= min_z + 2.6 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond (100) 2×1 Seed".to_string(),
        material_summary: format!(
            "Cubic diamond (100) 2×1 dimer-row seed ({}, {} dimers)",
            p.passivant.display_name(),
            stats.dimers_formed
        ),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;

    // Pre-relax small/interactive seeds to equilibrium so surface dimers and C–H bonds sit at
    // true physical geometry ready for live mechanosynthetic strokes.
    if asm.atoms.len() <= 2_500 {
        let topo = eutactic_phys::ForceFieldTopology::from_assembly(&asm, &[]);
        let posed = asm.posed_positions();
        let relaxed = eutactic_phys::relax_fire_cpu(
            &topo,
            &posed,
            &eutactic_phys::FireConfig {
                max_steps: 200,
                force_tol_ev_a: 0.02,
                ..eutactic_phys::FireConfig::default()
            },
        );
        for (a, pos) in asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
            a.pos = [pos.x, pos.y, pos.z];
        }
    }

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: stats,
    })
}

fn build_million_atom_benchmark(budget: &BuildBudget) -> Result<BuildOutput, MaterializeError> {
    let mut asm = Assembly::new("One-Million-Atom Diamond Benchmark");
    let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
    // 178.5 Å cube in cubic diamond (176 atoms/nm³) yields ~1,001,000 atoms.
    let half = 89.25;
    let vol = VolumeExpr::aabb(DVec3::splat(-half), DVec3::splat(half));
    let atoms = materialize_crystal(&frame, &vol, 0, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));

    let count = atoms.len();
    asm.parts.push(PartMeta {
        id: 0,
        name: "Bulk Diamond Cube".to_string(),
        material_summary: format!("Cubic diamond benchmark ({count} atoms)"),
        visible: true,
        frozen: false,
    });
    asm.atoms = atoms;

    let drc = DrcReport {
        findings: Vec::new(),
        error_count: 0,
        warning_count: 0,
        advisory_count: 0,
        min_inter_part_clearance_angstrom: None,
        per_atom_clearance_angstrom: vec![f32::INFINITY; count],
    };

    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: PassivationStats::default(),
    })
}

/// Iteratively removes isolated 0- or 1-bonded edge stubs left by curved CSG cuts.
pub(crate) fn prune_undercoordinated_stubs(
    atoms: &mut Vec<eutactic_core::Atom>,
    part_id: u16,
    min_bonds: usize,
) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleeve_bearing_preset_is_drc_clean_across_full_rotation() {
        let out = build_preset(
            &PresetParams::SleeveBearing(SleeveBearingParams::default()),
            &BuildBudget::default(),
        )
        .unwrap();
        assert!(
            out.assembly.atoms.len() >= 5_000,
            "expected substantial bearing, got {}",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "unexpected DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        let gap = out.drc.min_inter_part_clearance_angstrom.unwrap();
        assert!(
            (3.0..=4.2).contains(&gap),
            "expected ~3.3-3.8 Å clearance, got {gap:.3} Å"
        );

        // Verify clearance remains clean across a full 360° mate sweep.
        let mut asm = out.assembly;
        for deg in [0.0, 45.0, 90.0, 180.0, 270.0] {
            asm.mates[0].set_scalar(deg);
            let r = run_drc(&asm, &DrcConfig::default());
            assert_eq!(
                r.error_count,
                0,
                "clash at {deg}°: {:?}",
                r.findings.first()
            );
        }
    }

    #[test]
    fn telescoping_strut_has_clean_034nm_vdw_clearance() {
        let out = build_preset(
            &PresetParams::TelescopingStrut(TelescopingStrutParams::default()),
            &BuildBudget::default(),
        )
        .unwrap();
        assert_eq!(out.drc.error_count, 0, "{:?}", out.drc.findings);
        let gap = out.drc.min_inter_part_clearance_angstrom.unwrap();
        assert!((3.1..=3.8).contains(&gap), "got {gap:.3} Å");
    }

    #[test]
    fn million_atom_benchmark_exceeds_one_million_atoms() {
        let out =
            build_preset(&PresetParams::MillionAtomBenchmark, &BuildBudget::default()).unwrap();
        assert!(
            out.assembly.atoms.len() >= 1_000_000,
            "got {} atoms",
            out.assembly.atoms.len()
        );
    }

    #[test]
    fn fire_relaxation_reduces_strut_strain_and_pmf_measures_barrier() {
        let out = build_preset(
            &PresetParams::TelescopingStrut(TelescopingStrutParams::default()),
            &BuildBudget::default(),
        )
        .unwrap();
        let topo = eutactic_phys::ForceFieldTopology::from_assembly(&out.assembly, &[]);
        let relaxed = eutactic_phys::relax_fire_cpu(
            &topo,
            &out.assembly.posed_positions(),
            &eutactic_phys::FireConfig {
                max_steps: 120,
                force_tol_ev_a: 0.05,
                ..eutactic_phys::FireConfig::default()
            },
        );
        assert!(
            relaxed.final_energy.total_ev <= relaxed.initial_energy.total_ev,
            "energy did not decrease: {:?} -> {:?}",
            relaxed.initial_energy,
            relaxed.final_energy
        );
        assert!(
            relaxed.final_energy.max_force_ev_a < relaxed.initial_energy.max_force_ev_a,
            "max force did not drop"
        );

        let pmf = eutactic_phys::compute_mate_pmf(&out.assembly, 0, 13, 0).unwrap();
        assert_eq!(pmf.samples.len(), 13);
        assert!(pmf.barrier_ev.is_finite() && pmf.barrier_ev >= 0.0);
    }
}

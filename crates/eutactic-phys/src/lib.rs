//! UFF/MM3 covalent typing, CPU `f64` & WGSL GPU FIRE minimizer, kinematic PMF sweeps,
//! `steric-sim` PDK calibration bridge, trajectory/RMSD analysis, and LAMMPS / Extended XYZ bridges.

pub mod delta_mlp;
pub mod dynamics;
pub mod extxyz;
pub mod fire;
pub mod forcefield;
#[cfg(feature = "gpu")]
pub mod gpu_fire;
pub mod lammps;
pub mod mlip_client;
pub mod reactive;
pub mod steric_bridge;
pub mod stewart_ik;
pub mod stiffness;
pub mod trajectory;

pub use delta_mlp::{
    BUNDLED_TWOSCALE_AIREBO_CH_V1_JSON, DELTA_POTENTIAL_SCHEMA_VERSION, DeltaAceMlpPotential,
    DeltaEvaluation, DeltaPotentialError, DeltaPotentialMetadata, InterPartPairPotential,
    NeighborScope, SpeciesMlp, TwoScaleDeltaEvaluation, TwoScaleDeltaPotential,
    evaluate_forces_with_delta, evaluate_forces_with_two_scale_delta,
};
pub use dynamics::{
    ACCEL_CONV_A_FS2, BOLTZMANN_EV_PER_K, KE_CONV_EV, LangevinConfig, LangevinResult, MdStepSample,
    kinetic_energy_and_temp, run_langevin_md_cpu, run_langevin_md_cpu_with_delta,
    run_langevin_md_generic, sample_maxwell_boltzmann_velocities,
};

pub use extxyz::export_extxyz;
pub use fire::{
    EnergyBreakdown, FireConfig, ForceEvaluation, PmfCurve, PmfSample, RelaxationResult,
    compute_mate_pmf, compute_mate_pmf_with_delta, evaluate_forces, relax_fire_cpu,
    relax_fire_cpu_recorded, relax_fire_cpu_recorded_with_delta, relax_fire_cpu_with_delta,
    shifted_force_lj,
};
pub use forcefield::{
    AngleRole, AngleTerm, BondTerm, CsrAngleEntry, CsrBondEntry, ForceFieldTopology,
    LJ_CUTOFF_ANGSTROM, angle_params, bond_params, lj_params_for_element,
};
#[cfg(feature = "gpu")]
pub use gpu_fire::GpuFireSolver;
pub use lammps::{
    LammpsDeck, LammpsExportOptions, LammpsPotential, PhysError, ThermoSample, export_lammps_deck,
    parse_thermo_log, write_lammps_deck,
};
pub use mlip_client::{
    MlipClientConfig, MlipError, MlipEvaluateRequest, MlipEvaluateResponse, MlipEvaluator,
    MlipHealthResponse, MlipHttpClient,
};
pub use reactive::{
    BoundarySpringCalibration, EV_PER_A_TO_NN, NM_PER_RAD_TO_EV_PER_RAD2, NPM_TO_EV_PER_A2,
    ReactiveBackendKind, ReactiveDriveProtocol, ReactiveError, ReactiveLammpsDeck,
    ReactiveRunReport, analyze_trajectory_bond_evolution, export_reactive_subbox_lammps_deck,
    run_lammps_reactive_subbox, run_mlip_reactive_subbox, write_reactive_lammps_deck,
};
#[cfg(not(target_arch = "wasm32"))]
pub use reactive::{discover_lammps_potential_dir, discover_local_lammps_binary};
pub use steric_bridge::{
    AMU_TO_KG, EV_PER_ANGSTROM_TO_NEWTON, MacroFrictionFit, PhononDragFit,
    StericCalibratedMaterial, StericCalibrationConfig, StericCalibrationError,
    StericCalibrationReport, StericPmfFit, StericRegime, StericUnitScale, calibrate_steric_cell,
    calibrate_steric_cell_with_delta, fit_steric_pmf, measure_phonon_drag_ringdown,
};
pub use stewart_ik::{
    BOLTZMANN_J_PER_K, StewartGeometry, StewartMechanicsReport, StewartPose, StrutIkSolution,
    solve_stewart_mechanics,
};
pub use stiffness::{
    PartStiffnessReport, StiffnessProbeConfig, StiffnessProbeError, compute_part_stiffness_6x6,
    compute_part_stiffness_6x6_with_delta,
};
pub use trajectory::{
    Trajectory, TrajectoryError, TrajectoryFrame, TrajectorySummary, parse_extxyz_trajectory,
    parse_lammps_dump, parse_trajectory_auto,
};

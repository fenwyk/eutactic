//! UFF/MM3 covalent typing, CPU `f64` & WGSL GPU FIRE minimizer, kinematic PMF sweeps,
//! `steric-sim` PDK calibration bridge, trajectory/RMSD analysis, and LAMMPS / Extended XYZ bridges.

pub mod delta_mlp;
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
pub mod trajectory;

pub use delta_mlp::{
    BUNDLED_TWOSCALE_AIREBO_CH_V1_JSON, DELTA_POTENTIAL_SCHEMA_VERSION, DeltaAceMlpPotential,
    DeltaEvaluation, DeltaPotentialError, DeltaPotentialMetadata, InterPartPairPotential,
    NeighborScope, SpeciesMlp, TwoScaleDeltaEvaluation, TwoScaleDeltaPotential,
    evaluate_forces_with_delta, evaluate_forces_with_two_scale_delta,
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
    calibrate_steric_cell_with_delta, fit_steric_pmf,
};
pub use stewart_ik::{
    BOLTZMANN_J_PER_K, StewartGeometry, StewartMechanicsReport, StewartPose, StrutIkSolution,
    solve_stewart_mechanics,
};
pub use trajectory::{
    Trajectory, TrajectoryError, TrajectoryFrame, TrajectorySummary, parse_extxyz_trajectory,
    parse_lammps_dump, parse_trajectory_auto,
};

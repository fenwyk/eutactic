//! UFF/MM3 covalent typing, CPU `f64` & WGSL GPU FIRE minimizer, kinematic PMF sweeps,
//! `steric-sim` PDK calibration bridge, trajectory/RMSD analysis, and LAMMPS / Extended XYZ bridges.

pub mod extxyz;
pub mod fire;
pub mod forcefield;
#[cfg(feature = "gpu")]
pub mod gpu_fire;
pub mod lammps;
pub mod steric_bridge;
pub mod stewart_ik;
pub mod trajectory;

pub use extxyz::export_extxyz;
pub use fire::{
    EnergyBreakdown, FireConfig, ForceEvaluation, PmfCurve, PmfSample, RelaxationResult,
    compute_mate_pmf, evaluate_forces, relax_fire_cpu, relax_fire_cpu_recorded, shifted_force_lj,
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
pub use steric_bridge::{
    AMU_TO_KG, EV_PER_ANGSTROM_TO_NEWTON, MacroFrictionFit, PhononDragFit,
    StericCalibratedMaterial, StericCalibrationConfig, StericCalibrationError,
    StericCalibrationReport, StericPmfFit, StericRegime, StericUnitScale, calibrate_steric_cell,
    fit_steric_pmf,
};
pub use stewart_ik::{
    BOLTZMANN_J_PER_K, StewartGeometry, StewartMechanicsReport, StewartPose, StrutIkSolution,
    solve_stewart_mechanics,
};
pub use trajectory::{
    Trajectory, TrajectoryError, TrajectoryFrame, TrajectorySummary, parse_extxyz_trajectory,
    parse_lammps_dump, parse_trajectory_auto,
};

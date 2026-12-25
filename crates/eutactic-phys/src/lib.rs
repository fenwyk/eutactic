//! UFF/MM3 covalent typing, CPU `f64` & WGSL GPU FIRE minimizer, kinematic PMF sweeps,
//! and ground-truth LAMMPS / Extended XYZ bridges for `eutactic`.

pub mod extxyz;
pub mod fire;
pub mod forcefield;
#[cfg(feature = "gpu")]
pub mod gpu_fire;
pub mod lammps;

pub use extxyz::export_extxyz;
pub use fire::{
    EnergyBreakdown, FireConfig, ForceEvaluation, PmfCurve, PmfSample, RelaxationResult,
    compute_mate_pmf, evaluate_forces, relax_fire_cpu, shifted_force_lj,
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

//! Ground-truth LAMMPS and Extended XYZ bridges for `eutactic` (with WGSL FIRE solver in M2).

pub mod extxyz;
pub mod lammps;

pub use extxyz::export_extxyz;
pub use lammps::{
    LammpsDeck, LammpsExportOptions, LammpsPotential, PhysError, ThermoSample, export_lammps_deck,
    parse_thermo_log, write_lammps_deck,
};

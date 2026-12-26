//! Pure-Rust crystallographic IR, analytic crystal clipping, virtual-carbon passivation,
//! kinematic subassemblies, and Atomic DRC for `eutactic`.

pub mod assembly;
pub mod dfm;
pub mod drc;
pub mod edit;
pub mod element;
pub mod import;
pub mod lattice;
pub mod passivation;
pub mod spatial;
pub mod subbox;
pub mod volume;

pub use assembly::{Assembly, KinematicMate, MateCoupling, PartMeta};
pub use dfm::{
    DfmBuildMode, DfmConfig, DfmFinding, DfmReport, DfmSiteStatus, TooltipEnvelope, TooltipKind,
    run_atomic_dfm,
};
pub use drc::{DrcConfig, DrcFinding, DrcReport, DrcRule, DrcSeverity, run_drc};
pub use edit::{
    AtomicEditOp, AtomicEditSummary, CaliperMeasurement, FunctionalGroup, apply_atomic_edit,
    measure_caliper,
};
pub use element::{Atom, AtomFlags, BondOrder, Element, Hybridization, InlineBond, MAX_ATOM_INDEX};
pub use import::{
    ImportError, ImportOptions, ImportSummary, StructureFormat, format_pdb_hybrid36,
    import_structure_str,
};
pub use lattice::{
    BuildBudget, CntSpec, CrystalFrame, MillerPlane, Motif, MotifSite, RigidTransform, UnitCell,
    generate_cnt, materialize_crystal,
};
pub use passivation::{
    ConcavePolicy, Passivant, PassivationOptions, PassivationRegion, PassivationStats,
    infer_part_bonds, passivate_part, reconstruct_diamond_100_dimers,
};
pub use spatial::SpatialHash;
pub use subbox::{
    BondDiff, CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, DynamicBond, SubboxConfig, SubboxRole,
    SubboxShape, apply_dynamic_bonds, carve_reactive_subbox, diff_dynamic_bonds,
    infer_dynamic_bonds, suggested_subbox_center,
};
pub use volume::{Aabb, MaterializeError, VolumeExpr};

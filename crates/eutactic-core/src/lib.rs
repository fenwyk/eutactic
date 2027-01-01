//! Pure-Rust crystallographic IR, analytic crystal clipping, virtual-carbon passivation,
//! kinematic subassemblies, and Atomic DRC for `eutactic`.

pub mod assembly;
pub mod binary_codec;
pub mod cam;
pub mod dfm;
pub mod drc;
pub mod edit;
pub mod element;
pub mod import;
pub mod lattice;
pub mod mechanosynthesis;
pub mod motifs;
pub mod passivation;
pub mod selection;
pub mod spatial;
pub mod subbox;
pub mod volume;
pub mod yield_predictor;

pub use assembly::{Assembly, KinematicMate, MateCoupling, PartMeta};
pub use cam::{
    AtomicCamPlan, CAM_SCHEMA_VERSION, CamAddedAtom, CamConfig, CamError, CamGeometryDelta,
    CamPreflightReport, CamStep, CamStepOp, ComplianceClass, MotifSignature, SurfaceMotifClass,
    apply_cam_step, auto_align_assembly_to_build_plate, compile_atomic_cam,
    compile_atomic_cam_with_predictor, compute_motif_signature, preflight_cam_target,
};
pub use dfm::{
    DfmBuildMode, DfmChemicalRiskSummary, DfmConfig, DfmFinding, DfmReport, DfmSiteStatus,
    SiteApproachCone, TooltipEnvelope, TooltipKind, evaluate_site_approach, run_atomic_dfm,
    run_atomic_dfm_with_predictor,
};
pub use drc::{
    DrcConfig, DrcFinding, DrcReport, DrcRule, DrcSeverity, PartPairClearance, SweptDrcFinding,
    SweptDrcReport, SweptPartTransformFrame, SweptPoseSource, SweptPositionFrame, run_drc,
    run_swept_drc,
};
pub use edit::{
    AtomicEditOp, AtomicEditSummary, CaliperMeasurement, FunctionalGroup, GhostValenceSite,
    apply_atomic_edit, connected_component_atoms, ideal_bond_length_angstrom, measure_caliper,
    nominal_bond_capacity, predict_ghost_sites, predict_open_valence_directions,
};
pub use element::{
    Atom, AtomFlags, BondOrder, Element, ElementPalette, Hybridization, InlineBond, MAX_ATOM_INDEX,
};
pub use import::{
    CifMotifInfo, ImportError, ImportOptions, ImportSummary, StructureFormat, format_pdb_hybrid36,
    import_cif_motif, import_structure_str,
};
pub use lattice::{
    BuildBudget, CntSpec, CrystalFrame, MillerPlane, Motif, MotifSite, RigidTransform, UnitCell,
    generate_cnt, materialize_crystal,
};
pub use mechanosynthesis::{
    MechanosynthCoreError, MechanosyntheticCommitReport, MechanosyntheticOp,
    MechanosyntheticOutcome, MechanosyntheticSubboxMap, MechanosyntheticVerdict,
    ResolvedSiteTarget, SubboxAtomOrigin, SurfaceDimerPair, TooltipChargeState, TooltipRack,
    classify_mechanosynthetic_outcome, find_diamond_100_dimer_sites,
    find_diamond_100_epitaxial_pairs, resolve_dimer_partner, resolve_mechanosynthetic_target,
    splice_mechanosynthetic_result,
};
pub use motifs::{
    MotifGraftOptions, MotifGraftResult, NanomechMotif, extract_part_assembly, graft_nanomech_motif,
};
pub use passivation::{
    ConcavePolicy, Passivant, PassivationOptions, PassivationRegion, PassivationStats,
    infer_part_bonds, passivate_part, reconstruct_diamond_100_dimers,
};
pub use selection::{
    AtomRolePredicate, CompareOp, DrcQueryKind, NamedSelectionSet, ScalarMetric,
    SelectionCombineMode, SelectionContext, SelectionError, SelectionExpr, SelectionSummary,
    combine_selections, evaluate_selection, evaluate_selection_query,
    expand_selection_to_molecules, grow_selection_by_bonds, invert_selection,
    sanitize_selection_name, summarize_selection,
};
pub use spatial::SpatialHash;
pub use subbox::{
    BondDiff, CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, DynamicBond, SubboxConfig, SubboxRole,
    SubboxShape, apply_dynamic_bonds, carve_reactive_subbox, diff_dynamic_bonds,
    infer_dynamic_bonds, suggested_subbox_center,
};
pub use volume::{Aabb, MaterializeError, VolumeExpr};
pub use yield_predictor::{
    ChemicalRiskLevel, ChemicalYieldMode, ChemicalYieldPredictor, EYIELD_MAGIC,
    EYIELD_SCHEMA_VERSION, OOD_TRUST_WARNING_TEXT, OodStatus, SiteYieldPrediction,
    YIELD_FEATURE_DIM, YIELD_OUTPUT_DIM, YIELD_PREDICTOR_UI_EXPLANATION, YieldModelMetadata,
    YieldOodGuard, YieldOodHeader, YieldPredictorError, extract_site_features,
    extract_site_features_with_grid, resolve_dfm_yield_targets,
};

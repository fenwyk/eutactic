//! UFF/MM3 covalent typing, CPU `f64` & WGSL GPU FIRE minimizer, kinematic PMF sweeps,
//! `steric-sim` PDK calibration bridge, trajectory/RMSD analysis, and LAMMPS / Extended XYZ bridges.

pub mod atomic_contact;
pub mod delta_mlp;
pub mod dynamics;
pub mod extxyz;
pub mod fire;
pub mod fire_warmstart;
pub mod fluid;
pub mod forcefield;
#[cfg(feature = "gpu")]
pub mod gpu_fire;
pub mod lammps;
pub mod mechanosynthesis;
pub mod mlip_client;
pub mod motif_cache;
pub mod multibody;
pub mod polar_charges;
pub mod reactive;
pub mod reactive_nn;
pub mod roundtrip;
pub mod samson_export;
pub mod sculpt;
pub mod steric_bridge;
pub mod stewart_ik;
pub mod stiffness;
pub mod topology_export;
pub mod trajectory;

#[cfg(feature = "bundled-airebo")]
pub use delta_mlp::BUNDLED_TWOSCALE_AIREBO_CH_V1_JSON;
#[cfg(feature = "bundled-dft-hetero")]
pub use delta_mlp::{
    BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V1_EDELTA, BUNDLED_TWOSCALE_ORB3_D3_HETERO9_V2_EDELTA,
};
pub use delta_mlp::{
    DELTA_POTENTIAL_SCHEMA_VERSION, DeltaAceMlpPotential, DeltaEvaluation, DeltaPotentialError,
    DeltaPotentialMetadata, EDELTA_MAGIC, InterPartPairPotential, NeighborScope, SpeciesMlp,
    TwoScaleDeltaEvaluation, TwoScaleDeltaPotential, evaluate_forces_with_delta,
    evaluate_forces_with_two_scale_delta,
};
pub use dynamics::{
    ACCEL_CONV_A_FS2, BOLTZMANN_EV_PER_K, KE_CONV_EV, LangevinConfig, LangevinResult, MdDrive,
    MdDriveKind, MdStepSample, compute_coupled_mate_contact_lead_deg,
    compute_elastic_drive_hub_radius_a, kinetic_energy_and_temp, md_drives_from_assembly_mates,
    md_drives_from_assembly_mates_with_options, measure_frame_min_inter_part_gap_a,
    measure_part_com_drift_a, measure_part_rotation_deg, run_langevin_md_cpu,
    run_langevin_md_cpu_with_delta, run_langevin_md_generic, run_langevin_md_generic_async,
    sample_maxwell_boltzmann_velocities,
};

pub use atomic_contact::{
    ATOMIC_CONTACT_CUTOFF_A, AtomicContactEngine, AtomicContactPotentialKind,
    AtomicContactTelemetry, PairForceTable, PartSpatialState, PartWrench, Spline1D,
    compute_contact_wolf_charges, compute_contact_wolf_charges_with_mode,
    compute_gasteiger_charges, evaluate_inter_part_wolf_dsf,
};
pub use eutactic_core::{OOD_TRUST_WARNING_TEXT, OodStatus};
pub use extxyz::export_extxyz;
pub use fire::{
    EnergyBreakdown, FireConfig, ForceEvaluation, PmfCurve, PmfSample, RelaxationResult,
    compute_mate_pmf, compute_mate_pmf_with_delta, evaluate_forces, relax_fire_cpu,
    relax_fire_cpu_recorded, relax_fire_cpu_recorded_with_delta, relax_fire_cpu_with_delta,
    relax_fire_cpu_with_delta_and_warmstart, relax_fire_cpu_with_warmstart, shifted_force_lj,
};
#[cfg(feature = "bundled-fire-warmstart")]
pub use fire_warmstart::BUNDLED_FIRE_WARMSTART_V1_EFIRE;
pub use fire_warmstart::{
    EDGE_FEATURE_DIM, EDGE_OUTPUT_DIM, EFIRE_MAGIC, FIRE_WARMSTART_SCHEMA_VERSION,
    FireGraphFeatures, FirePreconditionerOperator, FireWarmStartError, FireWarmStartMetadata,
    FireWarmStartModel, Mlp2Layer, NB_CLOSE_CUTOFF_A, NB_CUTOFF_A, NODE_FEATURE_DIM,
    NODE_OUTPUT_DIM, PcgScratch, SymMat3, extract_fire_graph_features, relax_pfire_cpu_generic,
};
pub use fluid::{
    FLUID_CUTOFF_A, FluidEngine, FluidPortPlane, FluidSiteRender, FluidSpecies, FluidTelemetry,
    FluidVolumeSpec, FluidZoneSpec,
};
pub use forcefield::{
    AngleRole, AngleTerm, BondTerm, CsrAngleEntry, CsrBondEntry, DihedralTerm, ForceFieldTopology,
    LJ_CUTOFF_ANGSTROM, TopologyCounts, angle_params, bond_params, count_topology_terms,
    dihedral_params, extract_dihedrals, for_each_angle, for_each_bond, for_each_dihedral,
    lj_params_for_element,
};
#[cfg(feature = "gpu")]
pub use gpu_fire::GpuFireSolver;
pub use lammps::{
    LammpsDeck, LammpsExportOptions, LammpsPotential, LammpsWriteReport, PhysError, ThermoSample,
    export_lammps_deck, parse_thermo_log, write_lammps_deck, write_lammps_deck_streaming,
};
pub use mechanosynthesis::{
    MechanosynthConfig, MechanosynthPhysError, MechanosynthStepPlan, MechanosynthStrokeReport,
    execute_mechanosynthetic_stroke, execute_mechanosynthetic_stroke_with_evaluator,
    prepare_mechanosynthetic_subbox,
};
pub use mlip_client::{
    MlipClientConfig, MlipError, MlipEvaluateRequest, MlipEvaluateResponse, MlipEvaluator,
    MlipHealthResponse, MlipHttpClient, ReactiveOodSummary,
};
pub use motif_cache::{
    ExecutionProvenance, FactoryExecutionConfig, FactoryExecutionReport, MotifCache,
    MotifCacheError, StepExecutionRecord, VerifiedMotifEntry, estimate_freitas_merkle_reliability,
    execute_cam_plan_with_cache,
};
pub use multibody::{
    ANGSTROM_TO_M, EV_TO_J, FS_TO_S, FlexureCalibrationSummary, GEAR_MESH_CONTACT_DIST_A,
    GearMeshContactAudit, GearMeshContactProfile, GearMeshContactStatus, JointDriveKind,
    JointTelemetry, MEV_TO_J, MachineDriveSpec, MachineJointSpec, MachinePhysicsMode, MachineSpec,
    MultibodyError, MultibodySimulation, MultibodyTelemetry, NN_NM_TO_NM, PartInertia,
    StewartWorkstationBinding, audit_gear_mesh_contacts, calibrate_machine_compliance,
    compute_part_inertias, enable_modal_elasticity, rigid_to_mat4_f32,
};
#[cfg(feature = "bundled-polar-charges")]
pub use polar_charges::BUNDLED_POLAR_CHARGES_V1_EPOLR;
pub use polar_charges::{
    EPOLR_MAGIC, POLAR_CHARGE_SCHEMA_VERSION, POLAR_CHARGES_UI_EXPLANATION, POLAR_EDGE_DIM,
    POLAR_HEAD_HIDDEN_DIM, POLAR_HIDDEN_DIM, POLAR_MP_ROUNDS, POLAR_NB_CUTOFF_A, POLAR_NODE_DIM,
    POLAR_TRANSFER_CAP_E, PartialChargeMode, PolarChargeError, PolarChargeMetadata,
    PolarChargeModel, PolarGraphFeatures, PolarMpLayer, compute_partial_charges,
    element_polar_constants, extract_polar_graph_features,
};
pub use reactive::{
    BoundarySpringCalibration, EV_PER_A_TO_NN, NM_PER_RAD_TO_EV_PER_RAD2, NPM_TO_EV_PER_A2,
    ReactiveBackendKind, ReactiveDriveProtocol, ReactiveError, ReactiveLammpsDeck,
    ReactiveRunReport, analyze_trajectory_bond_evolution, export_reactive_subbox_lammps_deck,
    run_lammps_reactive_subbox, run_mlip_reactive_subbox, run_neural_reactive_subbox,
    write_reactive_lammps_deck,
};
#[cfg(not(target_arch = "wasm32"))]
pub use reactive::{discover_lammps_potential_dir, discover_local_lammps_binary};
#[cfg(feature = "bundled-reactive-mechanosynth")]
pub use reactive_nn::{
    BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V1_EREACT, BUNDLED_REACTIVE_MECHANOSYNTH_CHGE_V2_EREACT,
};
pub use reactive_nn::{
    EREACT_MAGIC, EnvEncoderMlp, REACTIVE_NN_SCHEMA_VERSION, REACTIVE_NN_UI_EXPLANATION,
    ReactiveAcePotential, ReactiveEnergyMlp, ReactiveEvaluation, ReactiveOodGuard,
    ReactiveOodHeader, ReactivePotentialError, ReactivePotentialMetadata, SpeciesOodStats,
    evaluate_zbl_pair,
};
pub use roundtrip::{
    PartDriftRow, RelaxedComparisonReport, RoundTripVerdict, apply_relaxed_positions,
    compare_relaxed_structure,
};
pub use samson_export::{
    SamsonExportReport, export_mol2_string, generate_samson_setup_script, sybyl_atom_type,
    write_mol2_file, write_mol2_to, write_samson_bundle,
};
pub use sculpt::{
    DisplacerStepReport, LocalPatchConfig, LocalPatchDisplacer, LocalSettleReport,
    settle_local_patch, settle_local_patch_with_warmstart,
};
pub use steric_bridge::{
    AMU_TO_KG, AnharmonicPmfFit, EV_PER_ANGSTROM_TO_NEWTON, InclineFrictionFit, MacroFrictionFit,
    PhononDragFit, StericCalibratedMaterial, StericCalibrationConfig, StericCalibrationError,
    StericCalibrationReport, StericPmfFit, StericRegime, StericUnitScale, calibrate_steric_cell,
    calibrate_steric_cell_with_delta, fit_steric_pmf, fit_steric_pmf_anharmonic,
    measure_phonon_drag_ringdown,
};
pub use stewart_ik::{
    BOLTZMANN_J_PER_K, StewartGeometry, StewartMechanicsReport, StewartPose, StrutIkSolution,
    solve_stewart_mechanics,
};
pub use stiffness::{
    ComplianceCalibrationSource, ElasticMode, FlexureAxisCalibration, FlexureProbeConfig,
    MAX_MODAL_MODES, ModalElasticConfig, ModalPartBasis, PartStiffnessReport, StiffnessProbeConfig,
    StiffnessProbeError, compute_part_elastic_modes, compute_part_elastic_modes_with_delta,
    compute_part_stiffness_6x6, compute_part_stiffness_6x6_with_delta,
    probe_flexure_axis_compliance, probe_flexure_axis_compliance_with_delta,
    select_bundled_delta_for_assembly,
};
pub use topology_export::{
    EV_TO_KJ_MOL, TopologyExportReport, export_gromacs_strings, export_mmp_string,
    export_pdb_string, export_psf_pdb_strings, write_gro_to, write_gromacs_streaming,
    write_mmp_file, write_mmp_to, write_pdb_file, write_pdb_to, write_pdb_with_conect_to,
    write_psf_pdb_streaming, write_psf_to, write_top_to,
};
pub use trajectory::{
    Trajectory, TrajectoryError, TrajectoryFrame, TrajectorySummary, parse_dcd_bytes,
    parse_extxyz_trajectory, parse_gro_trajectory, parse_lammps_dump, parse_trajectory_auto,
    parse_trajectory_bytes_auto,
};

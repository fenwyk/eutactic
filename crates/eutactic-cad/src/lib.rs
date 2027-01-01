//! Code-first parametric nanomechanical assembly builders and standard parts for `eutactic`.

pub mod factory;
pub mod heteroatomic;
pub mod machine_presets;
pub mod orthogonal_gears;
pub mod presets;
pub mod project;
pub mod reactive_subbox;
pub mod recipe;
pub mod recipe_builder;
pub mod recipe_expr;
pub mod report;
pub mod standard_parts;
pub mod stewart_platform;
pub mod surrogate;

pub use factory::{
    FactoryBuildError, FactoryTarget, FactoryTargetKind, FactoryTargetParams,
    attach_factory_downward_tooltip, build_factory_target, compile_and_execute_factory,
};
pub use heteroatomic::{HeteroatomicBearingParams, build_heteroatomic_bearing};
pub use machine_presets::{
    PlanetaryReducerParams, StewartWorkstationParams, build_planetary_reducer,
    build_stewart_workstation, planetary_reducer_machine_spec, stewart_workstation_machine_spec,
};
pub use orthogonal_gears::{
    OrthogonalGearsDims, OrthogonalGearsParams, build_orthogonal_gears,
    orthogonal_gears_machine_spec,
};
pub use presets::{
    BuildOutput, ConcaveChannelParams, Diamond100SeedParams, PresetKind, PresetParams,
    SleeveBearingParams, TelescopingStrutParams, build_preset, default_machine_spec_for_preset,
};
pub use project::{
    CameraBookmark, CameraKeyframe, CameraRail, CameraRailInterpolation, PROJECT_SCHEMA_VERSION,
    ProjectBundle, ProjectEdits, ProjectError, ProjectViewState,
};
pub use reactive_subbox::{
    ReactiveArmScale, ReactiveScenario, ReactiveSubboxBuild, ReactiveSubboxParams,
    build_reactive_subbox, build_reactive_subbox_full,
};
pub use recipe::{
    AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeCamera, RecipeConcavePolicy, RecipeError,
    RecipeFormat, RecipeFreezeRegion, RecipeGeometry, RecipeMachine, RecipeMachineDrive,
    RecipeMachineJoint, RecipeMate, RecipeMotif, RecipeMotifSite, RecipeParam, RecipePart,
    RecipePassivantKind, RecipePassivation, RecipePassivationRegion, RecipeRepeat,
    RecipeSubstitution, RecipeTemplate, RecipeVolume, build_recipe, compile_recipe_machine,
    compile_recipe_machine_for_assembly, recipe_machine_from_spec, recipe_machine_to_toml_snippet,
};
pub use recipe_builder::{
    CoaxialAlignResult, CsgFeatureItem, EditablePartGeometry, NewMachineTemplate,
    PartInspectorSnapshot, ShapeFillKind, ShapeFillMode, ShapeFillSpec, SurfaceRuleItem,
    VisualBooleanOp, VisualDopingPreset, VisualMateKind, VisualMateOptions, VisualPartTemplate,
    VisualSurfaceZone, assembly_to_editable_recipe, build_new_machine_recipe,
    compute_coaxial_auto_align, compute_coaxial_auto_align_with_options,
    materialize_shape_fill_standalone, preset_has_exact_recipe, preset_to_editable_recipe,
    preset_to_editable_recipe_with_assembly, recipe_add_imported_part,
    recipe_add_imported_part_with_content, recipe_add_mate, recipe_add_mate_with_options,
    recipe_add_part, recipe_add_part_with_reference, recipe_add_passivation_region,
    recipe_add_shape_fill_part, recipe_add_substitution, recipe_apply_boolean,
    recipe_carve_shape_from_part, recipe_delete_part, recipe_duplicate_part, recipe_inspect_part,
    recipe_link_concentric_clearance, recipe_remove_csg_feature, recipe_remove_mate,
    recipe_remove_passivation_region, recipe_remove_substitution, recipe_rotate_part,
    recipe_scale_assembly, recipe_set_part_miller_align, recipe_set_part_polar_array,
    recipe_set_part_transform, recipe_subtract_crystal_parts, recipe_translate_part,
    recipe_update_part_geometry, recipe_update_part_material, recipe_weld_crystal_parts,
};
pub use recipe_expr::{ExprError, ScalarExpr, Vec3Expr, eval_expr_str, eval_locals, eval_vec3};
pub use report::{
    EngineeringPackageSummary, EngineeringReport, EngineeringReportConfig, PresetAuditEntry,
    ReportDfmSummary, ReportMachineSummary, ReportPartRow, audit_all_builtin_presets,
    generate_engineering_report, write_engineering_package,
};
pub use standard_parts::{
    FlexureHingeParams, InvoluteGearParams, Pdk0InterlockParams, Pdk1RotaryParams,
    select_concentric_cnt_pair,
};
pub use stewart_platform::{
    StewartPlatformParams, build_stewart_platform, generate_stewart_pick_and_place_trajectory,
};
pub use surrogate::{
    BayesianSuggestion, Curve1DPoint, DEFAULT_TARGET_CLEARANCE_A,
    DESIGN_SWEEP_SURROGATE_UI_EXPLANATION, DesignAxis, DesignEvalPoint, DesignObjective,
    DesignPrediction, DesignSweepConfig, DesignSweepMode, DesignSweepReport, DesignSweepSurrogate,
    GaussianProcess, GpConfig, GpPrediction, LooValidation, SampleProvenance, SurrogateError,
    SurrogateKernel, TradeSpaceGrid2D, append_design_sweep_point, compute_objective_score,
    evaluate_recipe_design_point, expected_improvement, generate_halton_unit_points,
    generate_initial_space_filling_points, generate_uniform_grid_unit_points, normal_cdf,
    normal_pdf, rank_best_exact_point, run_design_sweep_session,
};

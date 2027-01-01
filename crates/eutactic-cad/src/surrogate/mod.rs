//! On-the-fly Design-Sweep Gaussian Process Surrogate & Bayesian Optimizer.
//!
//! Fits multi-output `ARD Matérn-5/2` / `RBF` Gaussian Processes online in `< 5 ms`
//! (`0 KB` bundled weights, pure safe Rust, `wasm32`-clean) from exact recipe evaluations
//! (`min_clearance`, `PMF_barrier`, `peak_strain`, `300 K thermal_jitter`, `energy/atom`,
//! and `DRC-clean` probability) to power instant `< 0.1 ms` slider/2D trade-space previews
//! and Constrained Expected Improvement recommendations.

mod gp;
mod optimizer;

pub use gp::{
    GaussianProcess, GpConfig, GpPrediction, LooValidation, SurrogateError, SurrogateKernel,
    expected_improvement, normal_cdf, normal_pdf,
};
pub use optimizer::{
    BayesianSuggestion, Curve1DPoint, DEFAULT_TARGET_CLEARANCE_A,
    DESIGN_SWEEP_SURROGATE_UI_EXPLANATION, DesignAxis, DesignEvalPoint, DesignObjective,
    DesignPrediction, DesignSweepConfig, DesignSweepMode, DesignSweepReport, DesignSweepSurrogate,
    SampleProvenance, TradeSpaceGrid2D, append_design_sweep_point, compute_objective_score,
    evaluate_recipe_design_point, generate_halton_unit_points,
    generate_initial_space_filling_points, generate_uniform_grid_unit_points,
    rank_best_exact_point, run_design_sweep_session,
};

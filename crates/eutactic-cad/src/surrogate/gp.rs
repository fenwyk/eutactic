//! Exact pure-Rust multi-dimensional Gaussian Process (`ARD Matérn-5/2` & `RBF`) with
//! profiled Log Marginal Likelihood (LML) hyperparameter tuning, closed-form Leave-One-Out
//! cross-validation, and Expected Improvement acquisition functions.
//!
//! Zero external linear-algebra dependencies, `unsafe_code = "forbid"`, and `wasm32`-clean.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned when fitting a Gaussian Process surrogate.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SurrogateError {
    /// No observations were provided.
    #[error("Cannot fit a surrogate model with zero observations.")]
    EmptyDataset,
    /// Input vectors had zero or mismatched dimensionality.
    #[error("Input observations must share a consistent positive parameter dimension.")]
    DimensionMismatch,
    /// Input and output array lengths differed.
    #[error("Number of parameter vectors ({inputs}) does not match targets ({targets}).")]
    LengthMismatch {
        /// Number of parameter vectors.
        inputs: usize,
        /// Number of scalar targets.
        targets: usize,
    },
    /// Non-finite floating-point value encountered in inputs or outputs.
    #[error("Non-finite value encountered while fitting the surrogate model.")]
    NonFiniteValue,
    /// Parameter axis bounds are degenerate or invalid.
    #[error("Parameter '{name}' has invalid sweep bounds [{min}, {max}].")]
    InvalidBounds {
        /// Parameter key.
        name: String,
        /// Lower bound stringified.
        min: String,
        /// Upper bound stringified.
        max: String,
    },
}

/// Covariance kernel used by the on-the-fly [`GaussianProcess`] surrogate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurrogateKernel {
    /// Automatic Relevance Determination (ARD) Matérn-5/2 kernel (default).
    ///
    /// Twice mean-square differentiable — captures smooth physical trade spaces while
    /// handling discrete crystal-lattice steps far more gracefully than an infinitely
    /// smooth RBF kernel.
    #[default]
    Matern52,
    /// ARD Squared-Exponential (RBF) kernel.
    Rbf,
}

impl SurrogateKernel {
    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Matern52 => "Matérn-5/2 (ARD)",
            Self::Rbf => "RBF / Squared Exponential (ARD)",
        }
    }
}

/// Hyperparameter fitting configuration for [`GaussianProcess`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpConfig {
    /// Covariance kernel family (default: [`SurrogateKernel::Matern52`]).
    pub kernel: SurrogateKernel,
    /// Lower bound on normalized ARD lengthscales (`[0, 1]` cube; default `0.08`).
    pub min_lengthscale: f64,
    /// Upper bound on normalized ARD lengthscales (default `4.0`).
    pub max_lengthscale: f64,
    /// Lower bound on observation-noise-to-signal ratio `η = σ_n² / σ_f²` (default `1e-4`).
    pub min_noise_ratio: f64,
    /// Upper bound on observation-noise-to-signal ratio `η` (default `0.50`).
    pub max_noise_ratio: f64,
    /// Whether to tune lengthscales and noise via MAP-regularized LML search (default `true`).
    pub tune_hyperparameters: bool,
}

impl Default for GpConfig {
    fn default() -> Self {
        Self {
            kernel: SurrogateKernel::Matern52,
            min_lengthscale: 0.08,
            max_lengthscale: 4.0,
            min_noise_ratio: 1.0e-4,
            max_noise_ratio: 0.50,
            tune_hyperparameters: true,
        }
    }
}

/// Posterior predictive mean and `1σ` uncertainty returned by [`GaussianProcess::predict`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GpPrediction {
    /// Posterior mean prediction in physical output units.
    pub mean: f64,
    /// Posterior standard deviation (`>= 0.0`) in physical output units.
    pub std_dev: f64,
}

/// Exact closed-form Leave-One-Out Cross-Validation (LOO-CV) diagnostics for a fitted GP.
///
/// Computed in `O(N³)` directly from `K⁻¹ = L⁻ᵀ L⁻¹` via Rasmussen & Williams eq. (5.12),
/// giving honest accuracy and uncertainty calibration metrics without extra refits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LooValidation {
    /// Number of exact training observations evaluated.
    pub n: usize,
    /// Leave-one-out root-mean-square error in physical output units.
    pub rmse: f64,
    /// Leave-one-out mean absolute error in physical output units.
    pub mae: f64,
    /// Leave-one-out coefficient of determination `R²` (`1.0` = exact, `<= 0` = worse than mean).
    pub r2: f64,
    /// Mean standardized residual `|y_i - μ_{-i}| / σ_{-i}` (well-calibrated ≈ `0.6–1.1`).
    pub mean_abs_z: f64,
    /// Fraction of held-out points falling within the `±1.96σ` (`95%`) predictive interval.
    pub coverage_95: f64,
}

/// Compact, serializable exact Gaussian Process trained on normalized `[0, 1]^d` inputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianProcess {
    /// Input dimensionality `d`.
    dim: usize,
    /// Normalized training inputs in `[0, 1]^d`.
    x_norm: Vec<Vec<f64>>,
    /// Empirical target mean `ȳ`.
    y_mean: f64,
    /// Empirical target scale `s_y` (`0.0` for constant targets).
    y_scale: f64,
    /// Covariance kernel family.
    kernel: SurrogateKernel,
    /// Fitted ARD lengthscales (length `dim`).
    lengthscales: Vec<f64>,
    /// Fitted noise-to-signal ratio `η = σ_n² / σ_f²`.
    noise_ratio: f64,
    /// Profiled signal variance `σ_f²` in standardized output units.
    signal_var: f64,
    /// Row-major `N × N` lower-triangular Cholesky factor `L_0` of `C = K_0 + (η + jitter) I`.
    chol_l: Vec<f64>,
    /// Dual weights `α = C⁻¹ ỹ` in standardized units.
    alpha: Vec<f64>,
    /// Profiled log marginal likelihood at the fitted hyperparameters.
    log_marginal_likelihood: f64,
    /// Exact closed-form LOO-CV summary (when `N >= 3`).
    loo: Option<LooValidation>,
}

impl GaussianProcess {
    /// Fits an exact Gaussian Process to unit-normalized inputs `x_norm` (`N × d`) and scalar
    /// targets `y` (`N`).
    pub fn fit(x_norm: &[Vec<f64>], y: &[f64], config: &GpConfig) -> Result<Self, SurrogateError> {
        let n = x_norm.len();
        if n == 0 {
            return Err(SurrogateError::EmptyDataset);
        }
        if y.len() != n {
            return Err(SurrogateError::LengthMismatch {
                inputs: n,
                targets: y.len(),
            });
        }
        let dim = x_norm[0].len();
        if dim == 0 || x_norm.iter().any(|row| row.len() != dim) {
            return Err(SurrogateError::DimensionMismatch);
        }
        if x_norm
            .iter()
            .flat_map(|r| r.iter())
            .chain(y.iter())
            .any(|v| !v.is_finite())
        {
            return Err(SurrogateError::NonFiniteValue);
        }

        let y_mean = y.iter().sum::<f64>() / (n as f64);
        let y_var = y
            .iter()
            .map(|&v| {
                let d = v - y_mean;
                d * d
            })
            .sum::<f64>()
            / (n as f64);
        let y_scale = y_var.sqrt();

        // Constant target (zero variance): return an exact zero-variance constant predictor.
        if y_scale < 1.0e-12 || n == 1 {
            let loo = if n >= 3 {
                Some(LooValidation {
                    n,
                    rmse: 0.0,
                    mae: 0.0,
                    r2: 1.0,
                    mean_abs_z: 0.0,
                    coverage_95: 1.0,
                })
            } else {
                None
            };
            return Ok(Self {
                dim,
                x_norm: x_norm.to_vec(),
                y_mean,
                y_scale: 0.0,
                kernel: config.kernel,
                lengthscales: vec![0.5; dim],
                noise_ratio: config.min_noise_ratio,
                signal_var: 0.0,
                chol_l: vec![1.0; n * n],
                alpha: vec![0.0; n],
                log_marginal_likelihood: 0.0,
                loo,
            });
        }

        let y_std: Vec<f64> = y.iter().map(|&v| (v - y_mean) / y_scale).collect();
        let min_ls = config.min_lengthscale.clamp(1.0e-3, 10.0);
        let max_ls = config.max_lengthscale.max(min_ls * 1.5);
        let min_eta = config.min_noise_ratio.clamp(1.0e-7, 0.5);
        let max_eta = config.max_noise_ratio.max(min_eta * 2.0);

        let mut best_ls = vec![0.5_f64.clamp(min_ls, max_ls); dim];
        let mut best_eta = 0.01_f64.clamp(min_eta, max_eta);
        let mut best_obj = f64::NEG_INFINITY;

        if config.tune_hyperparameters && n >= 3 {
            // Stage 1: coarse isotropic grid search (20 evals, < 0.2 ms for typical N).
            let ls_grid: [f64; 5] = [0.16, 0.32, 0.60, 1.15, 2.20];
            let eta_grid: [f64; 4] = [4.0e-4, 4.0e-3, 2.5e-2, 1.5e-1];
            let mut trial_ls = vec![0.5; dim];
            for &ls in &ls_grid {
                let ls_c = ls.clamp(min_ls, max_ls);
                trial_ls.fill(ls_c);
                for &eta in &eta_grid {
                    let eta_c = eta.clamp(min_eta, max_eta);
                    if let Some((lml, _)) =
                        eval_profiled_lml(x_norm, &y_std, config.kernel, &trial_ls, eta_c)
                    {
                        let obj = lml + hyperparam_log_prior(&trial_ls, eta_c);
                        if obj > best_obj {
                            best_obj = obj;
                            best_ls.copy_from_slice(&trial_ls);
                            best_eta = eta_c;
                        }
                    }
                }
            }

            // Stage 2: ARD coordinate pattern search in log-space across each lengthscale & noise.
            for &step in &[0.55_f64, 0.28, 0.14, 0.07] {
                for j in 0..dim {
                    let base = best_ls[j];
                    for dir in [-1.0_f64, 1.0_f64] {
                        let cand = (base * (dir * step).exp()).clamp(min_ls, max_ls);
                        if (cand - base).abs() < 1.0e-9 {
                            continue;
                        }
                        let mut ls_try = best_ls.clone();
                        ls_try[j] = cand;
                        if let Some((lml, _)) =
                            eval_profiled_lml(x_norm, &y_std, config.kernel, &ls_try, best_eta)
                        {
                            let obj = lml + hyperparam_log_prior(&ls_try, best_eta);
                            if obj > best_obj {
                                best_obj = obj;
                                best_ls = ls_try;
                            }
                        }
                    }
                }

                let base_eta = best_eta;
                for dir in [-1.0_f64, 1.0_f64] {
                    let cand_eta = (base_eta * (dir * step * 1.4).exp()).clamp(min_eta, max_eta);
                    if (cand_eta - base_eta).abs() < 1.0e-12 {
                        continue;
                    }
                    if let Some((lml, _)) =
                        eval_profiled_lml(x_norm, &y_std, config.kernel, &best_ls, cand_eta)
                    {
                        let obj = lml + hyperparam_log_prior(&best_ls, cand_eta);
                        if obj > best_obj {
                            best_obj = obj;
                            best_eta = cand_eta;
                        }
                    }
                }
            }
        }

        let (chol_l, signal_var, alpha, lml) =
            factorize_and_solve(x_norm, &y_std, config.kernel, &best_ls, best_eta);

        let loo = if n >= 3 {
            Some(compute_exact_loo(
                n, &chol_l, &alpha, &y_std, signal_var, y_scale,
            ))
        } else {
            None
        };

        Ok(Self {
            dim,
            x_norm: x_norm.to_vec(),
            y_mean,
            y_scale,
            kernel: config.kernel,
            lengthscales: best_ls,
            noise_ratio: best_eta,
            signal_var,
            chol_l,
            alpha,
            log_marginal_likelihood: lml,
            loo,
        })
    }

    /// Predicts the posterior mean and `1σ` standard deviation at normalized coordinates `x`
    /// (`[0, 1]^d`) in `< 10 µs`.
    #[must_use]
    pub fn predict(&self, x: &[f64]) -> GpPrediction {
        let n = self.x_norm.len();
        if n == 0 || self.y_scale <= 0.0 || x.len() != self.dim {
            return GpPrediction {
                mean: self.y_mean,
                std_dev: 0.0,
            };
        }

        let mut k_star = vec![0.0_f64; n];
        for (i, xi) in self.x_norm.iter().enumerate() {
            k_star[i] = eval_kernel(self.kernel, x, xi, &self.lengthscales);
        }

        let mean_std: f64 = k_star
            .iter()
            .zip(self.alpha.iter())
            .map(|(&k, &a)| k * a)
            .sum();
        let mean = self.y_mean + self.y_scale * mean_std;

        // v = L_0⁻¹ k_*
        let v = solve_lower(&self.chol_l, n, &k_star);
        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        // Latent (noise-free) posterior variance: σ_f² * max(0, 1 - ||v||²).
        let var_std = self.signal_var * (1.0 - v_norm_sq).max(0.0);
        let std_dev = self.y_scale * var_std.sqrt();

        GpPrediction { mean, std_dev }
    }

    /// Number of training observations.
    #[must_use]
    pub fn observation_count(&self) -> usize {
        self.x_norm.len()
    }

    /// Input parameter dimensionality.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Fitted ARD lengthscales in unit-normalized coordinates.
    #[must_use]
    pub fn lengthscales(&self) -> &[f64] {
        &self.lengthscales
    }

    /// Fitted observation noise-to-signal ratio `η = σ_n² / σ_f²`.
    #[must_use]
    pub fn noise_ratio(&self) -> f64 {
        self.noise_ratio
    }

    /// Profiled log marginal likelihood at the fitted hyperparameters.
    #[must_use]
    pub fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Exact closed-form Leave-One-Out Cross-Validation summary (available when `N >= 3`).
    #[must_use]
    pub fn loo_validation(&self) -> Option<LooValidation> {
        self.loo
    }
}

/// Evaluates the unit-variance correlation kernel `k_0(a, b; ℓ)`.
#[inline]
fn eval_kernel(kernel: SurrogateKernel, a: &[f64], b: &[f64], lengthscales: &[f64]) -> f64 {
    let mut r2 = 0.0_f64;
    for ((&ai, &bi), &ls) in a.iter().zip(b.iter()).zip(lengthscales.iter()) {
        let d = (ai - bi) / ls.max(1.0e-6);
        r2 += d * d;
    }
    match kernel {
        SurrogateKernel::Matern52 => {
            let s5r = (5.0 * r2).sqrt();
            (1.0 + s5r + (5.0 / 3.0) * r2) * (-s5r).exp()
        }
        SurrogateKernel::Rbf => (-0.5 * r2).exp(),
    }
}

/// Weakly informative log-normal MAP hyperprior preventing overfitting at small `N = 3..10`.
fn hyperparam_log_prior(lengthscales: &[f64], eta: f64) -> f64 {
    let mut lp = 0.0_f64;
    // Prior: ln(ℓ) ~ N(ln(0.55), 1.15²)
    let mu_ls = 0.55_f64.ln();
    let inv_2s2_ls = 0.5 / (1.15 * 1.15);
    for &ls in lengthscales {
        let d = ls.ln() - mu_ls;
        lp -= d * d * inv_2s2_ls;
    }
    // Prior: ln(η) ~ N(ln(0.01), 2.0²)
    let d_eta = eta.ln() - 0.01_f64.ln();
    lp -= d_eta * d_eta * (0.5 / 4.0);
    lp
}

fn build_corr_matrix(
    x_norm: &[Vec<f64>],
    kernel: SurrogateKernel,
    lengthscales: &[f64],
    eta: f64,
    jitter: f64,
) -> Vec<f64> {
    let n = x_norm.len();
    let mut mat = vec![0.0_f64; n * n];
    for i in 0..n {
        mat[i * n + i] = 1.0 + eta + jitter;
        for j in (i + 1)..n {
            let k = eval_kernel(kernel, &x_norm[i], &x_norm[j], lengthscales);
            mat[i * n + j] = k;
            mat[j * n + i] = k;
        }
    }
    mat
}

fn cholesky_lower(mat: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mat[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-14 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn solve_lower(l: &[f64], n: usize, rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * n + k] * x[k];
        }
        let diag = l[i * n + i];
        x[i] = if diag.abs() > 1.0e-15 {
            sum / diag
        } else {
            0.0
        };
    }
    x
}

fn solve_upper_transpose(l: &[f64], n: usize, rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let diag = l[i * n + i];
        x[i] = if diag.abs() > 1.0e-15 {
            sum / diag
        } else {
            0.0
        };
    }
    x
}

fn eval_profiled_lml(
    x_norm: &[Vec<f64>],
    y_std: &[f64],
    kernel: SurrogateKernel,
    lengthscales: &[f64],
    eta: f64,
) -> Option<(f64, f64)> {
    let n = x_norm.len();
    let mat = build_corr_matrix(x_norm, kernel, lengthscales, eta, 1.0e-8);
    let l = cholesky_lower(&mat, n)?;
    let v = solve_lower(&l, n, y_std);
    let quad: f64 = v.iter().map(|&vi| vi * vi).sum();
    let sigma_f2 = (quad / (n as f64)).max(1.0e-6);
    let mut log_det_half = 0.0_f64;
    for i in 0..n {
        log_det_half += l[i * n + i].ln();
    }
    let nf = n as f64;
    let lml = -0.5 * nf * (2.0 * std::f64::consts::PI * sigma_f2).ln() - log_det_half - 0.5 * nf;
    if lml.is_finite() {
        Some((lml, sigma_f2))
    } else {
        None
    }
}

fn factorize_and_solve(
    x_norm: &[Vec<f64>],
    y_std: &[f64],
    kernel: SurrogateKernel,
    lengthscales: &[f64],
    eta: f64,
) -> (Vec<f64>, f64, Vec<f64>, f64) {
    let n = x_norm.len();
    for &jitter in &[1.0e-8_f64, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1] {
        let mat = build_corr_matrix(x_norm, kernel, lengthscales, eta, jitter);
        if let Some(l) = cholesky_lower(&mat, n) {
            let v = solve_lower(&l, n, y_std);
            let alpha = solve_upper_transpose(&l, n, &v);
            let quad: f64 = v.iter().map(|&vi| vi * vi).sum();
            let sigma_f2 = (quad / (n as f64)).max(1.0e-6);
            let mut log_det_half = 0.0_f64;
            for i in 0..n {
                log_det_half += l[i * n + i].ln();
            }
            let nf = n as f64;
            let lml =
                -0.5 * nf * (2.0 * std::f64::consts::PI * sigma_f2).ln() - log_det_half - 0.5 * nf;
            return (l, sigma_f2, alpha, lml);
        }
    }
    // Ultimate fallback: diagonal identity (never panics).
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        l[i * n + i] = 1.0;
    }
    (l, 1.0, y_std.to_vec(), 0.0)
}

/// Computes exact LOO-CV diagnostics from `L_0` (`C = L_0 L_0^T`) and `α = C⁻¹ ỹ`.
fn compute_exact_loo(
    n: usize,
    chol_l: &[f64],
    alpha: &[f64],
    y_std: &[f64],
    signal_var: f64,
    y_scale: f64,
) -> LooValidation {
    // Compute diagonal of C⁻¹ = L_0⁻ᵀ L_0⁻¹: column `i` of L_0⁻¹ solves L_0 u = e_i.
    let mut c_inv_diag = vec![0.0_f64; n];
    let mut rhs = vec![0.0_f64; n];
    for i in 0..n {
        rhs.fill(0.0);
        rhs[i] = 1.0;
        let u = solve_lower(chol_l, n, &rhs);
        let diag_sum: f64 = u.iter().skip(i).map(|&ui| ui * ui).sum();
        c_inv_diag[i] = diag_sum.max(1.0e-12);
    }

    let mut sum_sq_err = 0.0_f64;
    let mut sum_abs_err = 0.0_f64;
    let mut sum_tot_sq = 0.0_f64;
    let mut sum_abs_z = 0.0_f64;
    let mut covered_95 = 0_usize;

    for i in 0..n {
        // Exact LOO residual in standardized units: y_i - μ_{-i} = α_i / [C⁻¹]_ii
        let err_std = alpha[i] / c_inv_diag[i];
        let sigma_std = (signal_var / c_inv_diag[i]).max(1.0e-12).sqrt();
        let z_abs = (err_std / sigma_std).abs();

        let err_phys = err_std * y_scale;
        sum_sq_err += err_phys * err_phys;
        sum_abs_err += err_phys.abs();
        // Since y_std has mean 0, (y_i - ȳ) = y_std[i] * y_scale.
        let dy = y_std[i] * y_scale;
        sum_tot_sq += dy * dy;
        sum_abs_z += z_abs;
        if z_abs <= 1.96 {
            covered_95 += 1;
        }
    }

    let nf = n as f64;
    let rmse = (sum_sq_err / nf).sqrt();
    let mae = sum_abs_err / nf;
    let r2 = if sum_tot_sq > 1.0e-18 {
        1.0 - sum_sq_err / sum_tot_sq
    } else {
        1.0
    };
    LooValidation {
        n,
        rmse,
        mae,
        r2,
        mean_abs_z: sum_abs_z / nf,
        coverage_95: (covered_95 as f64) / nf,
    }
}

/// Standard normal probability density function `φ(z) = exp(-z²/2) / sqrt(2π)`.
#[inline]
#[must_use]
pub fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// High-precision complementary error function `erfc(x)` (Numerical Recipes Chebyshev fit,
/// max relative error `< 1.2e-7` across all finite `x`, exact monotonicity).
#[inline]
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { poly } else { 2.0 - poly }
}

/// Standard normal cumulative distribution function `Φ(z) = 0.5 * erfc(-z / sqrt(2))`.
#[inline]
#[must_use]
pub fn normal_cdf(z: f64) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * erfc_approx(-z * INV_SQRT_2)).clamp(0.0, 1.0)
}

/// Expected Improvement (`EI`) acquisition function for **minimization** of an unknown scalar
/// objective `f(x)` with GP posterior `(mean, std_dev)` relative to incumbent `best_y`.
///
/// `xi >= 0.0` sets the exploration jitter (typically `0.01 * score_scale`).
#[must_use]
pub fn expected_improvement(mean: f64, std_dev: f64, best_y: f64, xi: f64) -> f64 {
    let imp = best_y - mean - xi;
    if !std_dev.is_finite() || std_dev <= 1.0e-12 {
        return imp.max(0.0);
    }
    let z = imp / std_dev;
    if z < -12.0 {
        return 0.0;
    }
    (imp * normal_cdf(z) + std_dev * normal_pdf(z)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_cdf_and_pdf_match_reference_quantiles() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1.0e-7);
        assert!((normal_cdf(1.0) - 0.841_344_7).abs() < 1.0e-6);
        assert!((normal_cdf(-1.0) - 0.158_655_3).abs() < 1.0e-6);
        assert!((normal_cdf(1.959_964) - 0.975).abs() < 1.0e-6);
        assert!((normal_cdf(-3.0) - 0.001_349_9).abs() < 1.0e-6);
        assert!((normal_pdf(0.0) - 0.398_942_3).abs() < 1.0e-7);
    }

    #[test]
    fn gp_interpolates_smooth_2d_surface_with_high_loo_r2() {
        // Synthetic 2D nanomechanical bowl f(x, y) = (x - 0.42)^2 + 1.5*(y - 0.65)^2 + 0.05*sin(6x)
        let f =
            |x: f64, y: f64| (x - 0.42).powi(2) + 1.5 * (y - 0.65).powi(2) + 0.05 * (6.0 * x).sin();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                let x = (i as f64 + 0.5) / 4.0;
                let y = (j as f64 + 0.5) / 4.0;
                xs.push(vec![x, y]);
                ys.push(f(x, y));
            }
        }

        let gp = GaussianProcess::fit(&xs, &ys, &GpConfig::default()).expect("fit 2D GP");
        let loo = gp.loo_validation().expect("LOO diagnostics");
        assert!(
            loo.r2 > 0.96,
            "expected high LOO R² on smooth 2D bowl, got {:.4}",
            loo.r2
        );
        assert!(
            loo.rmse < 0.06,
            "expected low LOO RMSE, got {:.4}",
            loo.rmse
        );

        let pred = gp.predict(&[0.42, 0.65]);
        let truth = f(0.42, 0.65);
        assert!(
            (pred.mean - truth).abs() < 0.03,
            "prediction {:.4} too far from truth {:.4}",
            pred.mean,
            truth
        );
        assert!(pred.std_dev >= 0.0);
    }

    #[test]
    fn closed_form_loo_matches_explicit_refit_to_machine_precision() {
        let xs = vec![
            vec![0.05],
            vec![0.22],
            vec![0.41],
            vec![0.63],
            vec![0.81],
            vec![0.96],
        ];
        let ys: Vec<f64> = xs
            .iter()
            .map(|p| (2.5_f64 * p[0]).sin() + 0.3 * p[0] * p[0])
            .collect();
        // Hold hyperparameters fixed to compare exact analytical LOO vs. refit-without-i.
        let cfg = GpConfig {
            tune_hyperparameters: false,
            ..GpConfig::default()
        };
        let gp = GaussianProcess::fit(&xs, &ys, &cfg).expect("fit GP");
        let loo = gp.loo_validation().expect("closed-form LOO");

        // Recompute explicit leave-one-out errors at the exact same kernel & noise ratio.
        let y_mean = gp.y_mean;
        let y_scale = gp.y_scale;
        let y_std: Vec<f64> = ys.iter().map(|&v| (v - y_mean) / y_scale).collect();
        let mut sq_err = 0.0_f64;
        for leave_out in 0..xs.len() {
            let sub_x: Vec<Vec<f64>> = xs
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != leave_out)
                .map(|(_, v)| v.clone())
                .collect();
            let sub_y: Vec<f64> = y_std
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != leave_out)
                .map(|(_, &v)| v)
                .collect();
            let (_, _, sub_alpha, _) =
                factorize_and_solve(&sub_x, &sub_y, gp.kernel, &gp.lengthscales, gp.noise_ratio);
            let pred_std: f64 = sub_x
                .iter()
                .zip(sub_alpha.iter())
                .map(|(xi, &a)| eval_kernel(gp.kernel, &xs[leave_out], xi, &gp.lengthscales) * a)
                .sum();
            let pred_phys = y_mean + y_scale * pred_std;
            let err = ys[leave_out] - pred_phys;
            sq_err += err * err;
        }
        let explicit_rmse = (sq_err / (xs.len() as f64)).sqrt();
        assert!(
            (loo.rmse - explicit_rmse).abs() < 1.0e-8,
            "closed-form LOO RMSE {:.10} != explicit refit RMSE {:.10}",
            loo.rmse,
            explicit_rmse
        );
    }

    #[test]
    fn gp_handles_constant_and_duplicate_observations_without_nans() {
        let xs = vec![vec![0.2, 0.3], vec![0.2, 0.3], vec![0.8, 0.7]];
        let ys_const = vec![3.45, 3.45, 3.45];
        let gp_c = GaussianProcess::fit(&xs, &ys_const, &GpConfig::default()).expect("const GP");
        let p = gp_c.predict(&[0.5, 0.5]);
        assert!((p.mean - 3.45).abs() < 1.0e-12);
        assert_eq!(p.std_dev, 0.0);

        let ys_dup = vec![1.0, 1.02, 2.5];
        let gp_d = GaussianProcess::fit(&xs, &ys_dup, &GpConfig::default()).expect("dup GP");
        let pd = gp_d.predict(&[0.5, 0.5]);
        assert!(pd.mean.is_finite() && pd.std_dev.is_finite() && pd.std_dev >= 0.0);
    }

    #[test]
    fn expected_improvement_prefers_promising_uncertain_candidates() {
        let best = 1.0;
        let ei_better = expected_improvement(0.85, 0.15, best, 0.01);
        let ei_worse_certain = expected_improvement(1.4, 0.01, best, 0.01);
        let ei_uncertain = expected_improvement(1.05, 0.45, best, 0.01);
        assert!(ei_better > ei_worse_certain);
        assert!(ei_uncertain > ei_worse_certain);
        assert!(ei_worse_certain >= 0.0);
    }
}

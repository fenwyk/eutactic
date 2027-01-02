# On-the-Fly Design-Sweep GP Surrogate & Bayesian Optimizer

`eutactic` includes an on-the-fly, pure-Rust multi-output **Gaussian Process (GP) Surrogate & Constrained Bayesian Optimizer** (`crates/eutactic-cad/src/surrogate/`, `unsafe_code = "forbid"`, `wasm32`-clean, **`0 KB` bundled weights**, zero external linear-algebra or Python dependencies) powering 1D–4D parametric recipe optimization in the interactive Workbench, browser WebGPU build, and headless `eutactic sweep` CLI.

> **Opening Design Sweep in the Workbench:** In `Design` mode, click **`Design Sweep`** in the right-hand Inspector **`PARAMETERS`** header (for both built-in presets and declarative recipes), choose **`Physics → Design Sweep & Optimizer…`**, click **`Drawer`** in the bottom status bar (or press `D`) and select the **`Design Sweep`** tab, or run **`⌘K` → Design Sweep**.

> **Explicit Opt-Out:** Turn off the GP surrogate at any time to run purely deterministic uniform grid sweeps via the **GP Surrogate** toggle inside the **Design Sweep** drawer tab, **Preferences (`⌘,`) → Neural Models → On-the-fly Design-Sweep GP surrogate & Bayesian optimizer**, CLI `--no-surrogate` / `--mode grid`, or Rust API `DesignSweepMode::UniformGridOnly`. Every applied or exported design is always gated by exact deterministic crystal build, Atomic DRC, and force evaluations.

---

## 1. Why an Online GP Surrogate for Atomic CAD?

Evaluating a full 3D diamondoid or CNT assembly (`3,000–25,000` atoms) across a 2D parameter grid (e.g., `bore_radius × outer_radius` or `beam_length × beam_height`) with Atomic DRC, force/strain evaluation, rigid kinematic PMF barriers, and 300 K `6×6` stiffness/jitter probes takes `~0.1–2.0 s` per exact evaluation. A naive `10 × 10` 2D grid burns `100` full evaluations (`10–200 s`), most of them wasted inside clashing or sub-optimal regions.

Instead, `eutactic` seeds `6–10` low-discrepancy space-filling exact evaluations (deterministic **Halton** sequence in `2D–4D`, endpoint-anchored spacing in `1D`), fits an exact multi-output **ARD Matérn-5/2 Gaussian Process** in **`< 5 ms`**, and unlocks two immediate workflows:

1. **Instant (`< 0.1 ms`) Trade-Space Previews:**
   - Interactive `12×12` **2D Trade-Space Heatmap** inside the **Design Sweep** drawer tab (click any cell to run an exact evaluation and refit the GP online).
   - Live **GP Preview** card inside the right-hand **Recipe Parameters** Inspector showing predicted `min clearance ± 1σ`, `PMF barrier ± 1σ`, `peak strain ± 1σ`, `300 K thermal jitter ± 1σ`, and `DRC-clean` probability while editing parameters.
2. **Constrained Expected Improvement (`EI_c`) Bayesian Optimization:**
   - Focuses new exact evaluations inside the `0`-DRC-error feasible pocket and along its boundary instead of uniformly scanning clashing parameter combinations.
   - Supports closed-loop multi-step runs (`--bo-steps 4`) and interactive **`+1 Bayes Step`** refinement without discarding prior exact evaluations.

---

## 2. Mathematical Formulation

### Multi-Output Exact Gaussian Process (`surrogate/gp.rs`)

Given $N$ exact evaluations at unit-normalized recipe coordinates $\mathbf{u}_i \in [0, 1]^d$ ($d \in \{1, \dots, 4\}$), each physical channel fits an exact Gaussian Process with Automatic Relevance Determination (ARD) **Matérn-5/2** covariance (default; `SurrogateKernel::Rbf` is also supported):

$$k_0(\mathbf{u}, \mathbf{u}'; \boldsymbol{\ell}) = \left(1 + \sqrt{5}\, r + \frac{5}{3}\, r^2\right) \exp(-\sqrt{5}\, r), \qquad r = \sqrt{\sum_{j=1}^d \frac{(u_j - u'_j)^2}{\ell_j^2}}$$

Why Matérn-5/2 + fitted observation noise $\sigma_n^2 = \eta\,\sigma_f^2$?
- **Crystal-lattice discretization honesty:** Sweeping a continuous radius across a cubic diamond lattice causes discrete atom-count jumps whenever crystal sites cross the CSG boundary. Fitting the noise-to-signal ratio $\eta \in [10^{-4}, 0.5]$ via **MAP-regularized profiled Log Marginal Likelihood (LML)** prevents Runge-style oscillation between lattice steps and automatically widens posterior uncertainty $\sigma(\mathbf{u})$ wherever lattice discretization introduces roughness.
- **Profiled LML + Closed-Form LOO-CV:** For correlation matrix $C = K_0 + (\eta + \epsilon) I = L_0 L_0^T$ in standardized target space $\tilde{\mathbf{y}} = (\mathbf{y} - \bar{y}) / s_y$:
  $$\hat{\sigma}_f^2 = \frac{1}{N} \|L_0^{-1} \tilde{\mathbf{y}}\|_2^2, \qquad \log p(\tilde{\mathbf{y}} \mid X, \boldsymbol{\ell}, \eta) = -\frac{N}{2}\ln(2\pi \hat{\sigma}_f^2) - \sum_{i=1}^N \ln (L_0)_{ii} - \frac{N}{2}$$
  Once $L_0$ is factorized, exact **Leave-One-Out Cross-Validation** (Rasmussen & Williams eq. 5.12) is computed directly from $C^{-1} = L_0^{-T} L_0^{-1}$ with zero extra refits:
  $$\tilde{y}_i - \tilde{\mu}_{-i} = \frac{\alpha_i}{[C^{-1}]_{ii}}, \qquad \tilde{\sigma}_{-i}^2 = \frac{\hat{\sigma}_f^2}{[C^{-1}]_{ii}}$$
  reporting honest LOO `R²`, `RMSE`, `MAE`, and `95%` credible-interval coverage directly in the UI and CLI.

### Modeled Physical Channels & Clash Isolation (`surrogate/optimizer.rs`)

| Output Channel | Physical Units | Transform & Clash Guard |
| :--- | :--- | :--- |
| **`objective_score`** | Composite scalar (lower = better) | Fitted strictly on `0`-DRC-error points once `>= 3` clean points exist (prevents `+100 eV` `1/r¹²` overlap spikes from distorting the feasible pocket) |
| **`p_drc_clean`** | Probability (`0..1`) | Smooth feasibility target (`1.0` if `drc_errors == 0`, else `0.45 / (1 + ln(1 + drc_errors))`) mapped through normal tail probability |
| **`min_clearance_a`** | `Å` (displayed in `nm` or `Å`) | Linear GP across multi-part exact samples |
| **`pmf_barrier_mev`** | `meV` (optional fast rigid PMF) | `ln(1 + x)` compressed with delta-method uncertainty propagation |
| **`peak_strain_ev`** | `eV / atom` (max per-atom strain) | `ln(1 + x)` compressed for positivity and clash robustness |
| **`thermal_jitter_pm`** | `pm` (optional rigid 300 K `6×6` probe) | `ln(1 + x)` compressed; honestly omitted (`None`) on unconstrained/saddle DOFs |
| **`energy_per_atom_ev`** | `eV / atom` | Winsorized to `[-25, +25] eV/atom` |

### Constrained Expected Improvement (`EI_c`)

For minimization relative to the best exact `0`-DRC-error score $f_{\text{best}}$:

$$\text{EI}_c(\mathbf{u}) = \Big[(f_{\text{best}} - \mu(\mathbf{u}) - \xi)\,\Phi(Z) + \sigma(\mathbf{u})\,\phi(Z)\Big] \cdot P(\text{DRC} = 0 \mid \mathbf{u})$$

Candidates are maximized over a deterministic low-discrepancy Halton pool (`256–640` points) followed by multi-start local coordinate refinement on the top `10` peaks, enforcing minimum normalized separation from all prior exact evaluations and across returned batch suggestions. When `0` DRC-clean points have been found yet, acquisition switches seamlessly to feasibility UCB (`P(DRC = 0) + 0.35 σ_feas`) to locate the feasible region first.

---

## 3. CLI Usage (`eutactic sweep`)

```bash
# 2D Bayesian optimization of a diamondoid/CNT sleeve bearing (exact DRC + PMF + 300 K jitter)
eutactic sweep \
  --recipe examples/recipes/sleeve_bearing.eutactic.toml \
  --param bore_radius=11.0:13.2 \
  --param outer_radius=19.0:24.0 \
  --objective balanced \
  --init-samples 6 --bo-steps 4 \
  --pmf --jitter \
  --out-recipe /tmp/optimized_bearing.eutactic.toml

# Minimize kinematic PMF barrier using the bundled AIREBO Δ-NN potential
eutactic sweep \
  --recipe examples/recipes/sleeve_bearing.eutactic.toml \
  --param bore_radius=11.0:13.0 \
  --objective pmf --pmf --delta-potential bundled

# Explicit opt-out: deterministic uniform grid sweep without GP surrogate or Bayesian EI
eutactic sweep \
  --recipe examples/recipes/sic_flexure.eutactic.toml \
  --param beam_height=4.8:8.0 \
  --no-surrogate --init-samples 7 --json
```

Supported objectives (`--objective`):
- `balanced` (default): `0` DRC errors, optimal vdW clearance (`~3.45 Å`), low PMF barrier, low peak strain, low 300 K jitter, and low energy/atom.
- `clearance` (`--target-clearance <Å>`, default `3.45`): hit a target inter-part clearance with `0` DRC errors.
- `pmf`: minimize rigid kinematic mate PMF barrier (`meV`).
- `strain`: minimize peak per-atom covalent/steric strain (`eV/atom`).
- `jitter`: minimize 300 K equipartition positional RMS jitter (`pm`).
- `energy`: minimize total potential energy per atom (`eV/atom`).

---

## 4. Verified Benchmark & Accuracy Gates

Verified on `examples/recipes/sleeve_bearing.eutactic.toml` (`~8,000–11,400` atoms, 2D `bore_radius × outer_radius`, exact UFF + Atomic DRC + 9-sample rigid PMF + 12-eval rigid 300 K `6×6` stiffness):

- **Online GP fit latency:** **`1.48 ms`** (all 6 GP channels + ARD LML tuning + exact LOO-CV, `0 KB` bundled weights).
- **Bayesian discovery vs. space-filling init:** On step #1 (`#7` overall), Constrained EI found `bore_radius = 11.69 Å, outer_radius = 19.19 Å` (`0` DRC errors, **`8.20 meV`** PMF barrier, `2.660 Å` min gap), improving immediately over the best of the `6` initial space-filling designs (`8.89 meV`).
- **Exact LOO-CV verification:** Closed-form `O(N³)` LOO matches explicit leave-one-out refits to **`< 1e-8`** (`closed_form_loo_matches_explicit_refit_to_machine_precision`), achieves **`R² > 0.96`** on smooth 2D benchmark bowls, and maintains calibrated `95%` credible-interval coverage on real discrete crystal sweeps.
- **Native & `wasm32` parity:** Full `DesignSweepReport` and fitted `DesignSweepSurrogate` serialize cleanly across the Web Worker boundary (`wasm_worker_protocol_roundtrips_build_sweep_and_machine_envelope`) with `unsafe_code = "forbid"` and zero external linear-algebra crates.

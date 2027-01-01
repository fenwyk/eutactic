# Equivariant Neural FIRE Warm-Starter & Preconditioner — Architecture & Training Guide

`eutactic` embeds a compact (`13.55 KB` mixed `f16`/`f32`, `6,342` parameters), strictly local, $O(3)$-equivariant **SPD Hessian-Laplacian neural preconditioner** (`crates/eutactic-phys/src/fire_warmstart.rs`) directly in pure safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, zero Python/PyTorch/MLX/CUDA runtime dependencies).

Unlike the conservative force-field Δ-potentials documented in [`NEURAL_SOLVERS.md`](NEURAL_SOLVERS.md), the FIRE warm-starter **never alters the potential energy surface**: it accelerates energy minimization (`Relax`, `6×6` stiffness probes, `Sculpt (S)` live elastic drag, and 1-click `Settle Local`) while the exact active conservative force model (`UFF Baseline`, `AIREBO Δ-NN`, or `ORB3-D3 Δ-NN`) still gates every step and stopping tolerance.

---

## 1. How to Turn It Off (Full Opt-Out Control)

Every neural solver in `eutactic` can be disabled cleanly by the user:

| Surface | How to Disable | Behavior When Off |
| :--- | :--- | :--- |
| **Workbench Inspector** | Toggle **Neural FIRE warm-start** off under `ENERGETICS` | Runs plain unpreconditioned FIRE directly on the active force model (`Relax`, `Sculpt`, `Settle Local`, and `Draw` auto-relax) |
| **Preferences (`⌘,`)** | Under the **Neural Models** tab (`PHYSICS & CHEMISTRY SOLVERS`), uncheck **Neural FIRE warm-start & preconditioner** (or click **Turn All Off**) | Persisted across sessions in `preferences.json` |
| **CLI (`eutactic relax`)** | Pass `--no-warmstart` or `--warmstart off` | Runs plain unpreconditioned FIRE; `--warmstart <path.efire>` loads a custom pack |
| **Rust API** | Set `FireConfig { use_neural_warmstart: false, .. }` or `LocalPatchConfig { use_neural_warmstart: false, .. }` | Dispatches directly to the classic FIRE loop |
| **Cargo Build** | `--no-default-features` (omit `bundled-fire-warmstart`) | Compiles out embedded `.efire` bytes and defaults `use_neural_warmstart` to `false` |

*(To disable the force-field neural Δ-solvers as well, select **UFF Baseline** in the Inspector/Preferences **Force model** picker or omit `--delta-potential` on the CLI.)*

---

## 2. Why an $O(3)$-Equivariant SPD Hessian-Laplacian Preconditioner?

Standard FIRE uses physical atomic masses (`inv_mass = 1 / m`, a `72×` disparity between `H` and `Ge`) alongside a `50–300×` Hessian stiffness spread between diamond `C–C`/`C–H` stretches (`34–45 eV/Å²`), angle bends (`2–5 eV/Å²`), and long-wavelength flexure or sliding modes (`0.1–1 eV/Å²`). That forces tiny stable timesteps and `90–250+` steps to converge.

Directly regressing relaxed coordinates $\Delta \mathbf{r}_i$ from geometry alone is brittle because it memorizes one force field's bond lengths and breaks when switching between `UFF`, `AIREBO`, and `ORB3-D3`. Instead, `FireWarmStartModel` predicts a **strictly symmetric positive-definite (SPD), $O(3)$-equivariant effective stiffness operator** $H_{\text{eff}}(\theta)$ over the covalent bond graph:

$$\mathbf{x}^T H_{\text{eff}}(\theta)\, \mathbf{x} = \sum_{i \in \text{mobile}} \mathbf{x}_i^T D_{\text{anchor}, i}(\theta)\, \mathbf{x}_i + \sum_{(i, j) \in \text{bonds}} (\mathbf{x}_i - \mathbf{x}_j)^T W_{ij}(\theta)\, (\mathbf{x}_i - \mathbf{x}_j)$$

where:
- **Node MLP (`16 → 48 → 48 → 4`, `3,364` params)** maps 16 $O(3)$-invariant continuous physical and geometric descriptors (`log(m)`, `σ`, `log(1000 ε + 1)`, degree, frozen-neighbor degree, `log(1 + Σ k_b)`, vertex/end angle stiffnesses, bond strain RMS, covalent surface-normal norm, traceless quadrupole anisotropy, near/close/frozen non-bonded densities, terminal-H indicator — covering all 12 elements continuously without species-table blowup) to strictly positive bounded anchor weights:
  $$D_{\text{anchor}, i} = \bigl(0.02 + 0.45\,\sigma(y_0)\bigr) I + 0.40\,\sigma(y_1)\,\mathbf{B}_i + 1.50\,\sigma(y_2)\,\hat{\mathbf{u}}_i\hat{\mathbf{u}}_i^T + 4.0\,\operatorname{softplus}(y_3)\,\mathbf{Q}_{\text{nb,frozen}, i}$$
- **Edge MLP (`10 → 48 → 48 → 2`, `2,978` params)** maps 10 strictly permutation-invariant bond descriptors (`log(1 + k_b)`, `r`, `r − r_0`, `min/max log(m)`, degree sum/diff, shared angle stiffness `log(1 + Σ k_θ)`, frozen endpoint flag, mean non-bonded crowding) to axial and transverse bond spring stiffnesses:
  $$W_{ij} = w_{\parallel, ij}\,\hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}^T + w_{\perp, ij}\,\bigl(I - \hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}^T\bigr)$$
  with $w_{\parallel, ij} = k_b \cdot \operatorname{clamp}(\operatorname{softplus}(z_0), 0.15, 6.0)$ and $w_{\perp, ij} = k_{\text{bend}} \cdot \operatorname{clamp}(\operatorname{softplus}(z_1), 0.02, 4.0)$.

### Core Mathematical Invariants
1. **Exact $O(3)$ equivariance (`< 1e-11`):** Rotations, reflections ($\det Q = -1$), and translations commute identically with $H_{\text{eff}}$ and its inverse action.
2. **Provably SPD for every possible weight and molecule:** Every diagonal and edge block is a sum of strictly positive-definite quadratic forms ($d_{\text{iso}} \ge 0.02\text{ eV/Å}^2$), guaranteeing strict downhill descent $\mathbf{F} \cdot \mathbf{p} > 0$.
3. **Exact fixed-point invariance across all force fields (`UFF`, `AIREBO`, `ORB3-D3`, `Sculpt` springs):** Because $\mathbf{p} = P_K(H_{\text{eff}}) \mathbf{F}$ is strictly linear in $\mathbf{F}$, any true equilibrium ($\mathbf{F} \equiv \mathbf{0}$) produces $\mathbf{p} \equiv \mathbf{0}$ identically.
4. **Translational & rotational invariance on free parts:** $\mathbf{Q}_{\text{nb,frozen}, i}$ accumulates *only* frozen non-bonded neighbors so unconstrained rotors and flexure blades are never artificially welded to world space, and on unconstrained assemblies (`0` frozen atoms) exact 6-DOF rigid translation and rotation are projected out of every search direction so standalone gears and rotors preserve exact coaxial alignment.
5. **Exact linear, permutation-invariant Chebyshev Block-Jacobi preconditioning inside L-BFGS (`P-LBFGS`):** For any SPD bond-Laplacian graph, $\mathbf{x}^T H_{\text{eff}} \mathbf{x} \le 2\,\mathbf{x}^T D \mathbf{x}$, so every eigenvalue of $D^{-1/2} H_{\text{eff}} D^{-1/2}$ lies strictly in $(0, 2]$. Fixed-degree Chebyshev-accelerated Block-Jacobi on $[0.04, 2.0]$ (`K = 8` iterations) yields the exact closed-form polynomial SPD operator $P_K = (I - R_K(D^{-1}H_{\text{eff}})) H_{\text{eff}}^{-1} \succ 0$ (cutting the `[0.04, 2.0]` condition number from `50` to `~1.5`) that is **strictly linear, provably SPD, $O(3)$-equivariant, and 100% atom-index permutation-invariant** (preserving exact crystallographic mirror symmetry on `(100) 2×1` surfaces), paired with `m = 16` L-BFGS, exact $P_K$-matched Barzilai–Borwein scaling $\gamma = (\mathbf{s} \cdot \mathbf{y}) / (\mathbf{y}^T P_K \mathbf{y})$, Armijo sufficient-decrease backtracking (`c_1 = 10^{-4}`), a Stage-A anharmonic quench guard (`max |F| > 8 eV/Å`), and a seamless classic-FIRE fallback.
6. **Instant elastic propagation in `Sculpt (S)`:** `LocalPatchDisplacer` folds the cursor spring $+k_{\text{spring}} I$ directly into the grabbed anchor atoms' diagonal blocks of $H_{\text{eff}}$ so cursor pulls propagate cleanly across the entire local patch via permutation-invariant Damped Block-Jacobi before exact conservative FIRE micro-steps finish each frame.

---

## 3. Compact `EFIRE001` Binary Format

`FireWarmStartModel::{from_file, from_bytes, from_efire_bytes, to_efire_bytes}` implements a zero-dependency binary container (`8`-byte `EFIRE001` magic + `u32` little-endian JSON header length + JSON model card/hyperparameters + little-endian tensor payload):

- Weight matrices (`w1`, `w2`, `w_out`) store in IEEE-754 `f16`; feature means, inverse standard deviations, and biases stay in `f32`.
- Bundled pack: `training/models/fire_warmstart_v1.efire` (**`13.55 KB`** raw, `6,342` params, `MIT OR Apache-2.0`, `< 1e-3` quantization delta vs. `f32`).

---

## 4. Reproducing `fire_warmstart_v1.efire` (Self-Supervised, Apple Silicon MLX)

Zero external teachers or labeled datasets are required — ground-truth central-difference Hessian-vector action pairs $(\delta \mathbf{r}, \delta \mathbf{F} = \frac{1}{2}(\mathbf{F}(\mathbf{r} - \delta \mathbf{r}) - \mathbf{F}(\mathbf{r} + \delta \mathbf{r})))$ are generated directly from `eutactic`'s own `UFF`, `AIREBO Δ-NN`, and `ORB3-D3 Δ-NN` evaluators across 14 training + 4 strictly held-out validation templates spanning all 12 elements and 6 physical frequency bands (optical rattle, long-wavelength bending, torsion, surface canting, and localized 2-hop plucks).

```bash
# 1. Generate 432 train + 132 held-out validation exact Hessian-action graphs (~3 min)
cargo run --release -p eutactic-cad --example fire_warmstart_lab -- \
  generate training/data_fire

# 2. Train on Apple Silicon MLX with vectorized disjoint super-graph batching (~3 min on M4)
python3 training/train_fire_warmstart.py \
  --data training/data_fire/dataset.json \
  --out training/models/fire_warmstart_v1.efire \
  --hidden 48 --pcg-iters 10 --epochs 200 --batch-size 36 --lr 4e-3

# 3. Run head-to-head benchmark across unseen built-in presets
cargo run --release -p eutactic-cad --example fire_warmstart_lab -- \
  benchmark training/models/fire_warmstart_v1.efire
```

---

## 5. Key Engineering Lessons Discovered During Development

1. **Non-bonded diagonal grounding breaks free flexures (`v1 → v2`):** Including mobile-to-mobile bulk neighbors inside the diagonal anchor `Q_nb` let the node MLP infer world-space grounding (`5–20 eV/Å²`) from pinned training slabs, pinning unconstrained flexure blades and rotors in production. Restricting `Q_nb` strictly to **frozen** neighbors and capping `d_iso <= 0.47 eV/Å²` restored exact translational invariance on mobile subassemblies.
2. **Symplectic Euler FIRE cliff vs. Preconditioned L-BFGS:** Feeding an SPD preconditioner into semi-implicit Euler P-FIRE hits a hard stability ceiling $\Delta t \sqrt{\lambda_{\max}(\tilde{H})} < 2$, causing global velocity-reset chattering whenever any atom in a large heteroatomic assembly exceeds the local stiffness estimate. Using $H_{\text{eff}}(\theta)$ as the initial inverse Hessian inside **Preconditioned L-BFGS** absorbs anharmonic walls and `UFF`/`AIREBO`/`ORB3-D3` curvature differences automatically.
3. **Truncated CG breaks L-BFGS conjugacy, SSOR breaks `(100) 2×1` mirror symmetry, and Chebyshev Block-Jacobi solves both with quadratic long-wavelength acceleration:** Stopping Block-Jacobi PCG early (`10` iters) makes the preconditioner nonlinear and poisons L-BFGS secant pairs; sequential `0..N-1` SSOR sweeps are linear and SPD but break exact crystallographic mirror symmetry on `(100) 2×1` passivated surfaces; plain damped Jacobi (`ω = 0.5`, `K = 5`) restores permutation invariance but under-propagates across `11,000+`-atom assemblies. Degree-`8` Chebyshev-accelerated Block-Jacobi on `[0.04, 2.0]` is simultaneously **strictly linear, provably SPD, $O(3)$-equivariant, 100% atom-index permutation-invariant, and quadratically faster on long-wavelength modes**, passing both live LAMMPS 5-stroke `(100) 2×1` growth and the `1,000+`-atom additive factory with `0` defects while converging `8/8` unseen preset benchmarks.
4. **Rigid-mode projection & anharmonic quench guard:** Projecting out exact 6-DOF rigid translation/rotation on unconstrained standalone parts (`0` frozen atoms) keeps gears and rotors coaxially aligned, while quenching severe initial mismatches (`max |F| > 8 eV/Å`) before building L-BFGS history prevents `60+ eV/Å` anharmonic spikes from corrupting secant curvature.

---

## 6. Verification & Benchmark Scorecard

```bash
# Exact O(3) equivariance (<1e-11), SPD positivity, zero fixed-point, EFIRE001 f16 codec, & convergence
cargo test -p eutactic-phys fire_warmstart -- --nocapture

# Feature-gate hygiene without bundled weights
cargo test -p eutactic-phys --no-default-features --lib fire_warmstart

# CLI opt-out check
cargo run --release -p eutactic-cad --bin eutactic -- relax --preset telescoping-strut --no-warmstart
cargo run --release -p eutactic-cad --bin eutactic -- relax --preset telescoping-strut --warmstart bundled
```

Head-to-head step count (`250`-step budget, exact force evaluation count 1-for-1, rattled unseen built-in presets, `✓` = converged to target `force_tol_ev_a`, `·` = hit 250-step cap):

| Unseen Preset Benchmark | Atoms | Standard FIRE | Analytical Baseline | **Trained Neural (`13.55 KB`)** | Step Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `telescoping-strut` (`AIREBO Δ`) | `930` | `250·` (`5,596 ms`) | `36✓` (`522 ms`) | **`23✓` (`347 ms`)** | **`>10.87×`** (`16.1×` wall) |
| `diamond-100-seed` (`UFF`) | `540` | `87✓` (`59 ms`) | `21✓` (`17 ms`) | **`24✓` (`20 ms`)** | **`3.62×`** (`2.9×` wall) |
| `telescoping-strut` (`UFF`) | `930` | `108✓` (`110 ms`) | `35✓` (`43 ms`) | **`33✓` (`47 ms`)** | **`3.27×`** (`2.3×` wall) |
| `diamond-100-seed` (`ORB3 Δ`) | `540` | `250·` (`3,642 ms`) | `250·` (`3,674 ms`) | **`106✓` (`1,592 ms`)** | **`>2.36×`** (`2.3×` wall) |
| `concave-channel` (`UFF`) | `1,111` | `128✓` (`248 ms`) | `68✓` (`147 ms`) | **`100✓` (`239 ms`)** | **`1.28×`** (`1.04×` wall) |
| `pdk0-interlock` (`UFF`) | `2,215` | `171✓` | `169✓` | **`161✓`** | **`1.06×`** |
| `heteroatomic-bearing` (`UFF`) | `11,138` | `179✓` | `250·` (failed) | **`176✓`** | **`1.02×`** |
| `flexure-hinge` (`UFF`) | `1,579` | `250·` (failed) | `250·` (failed) | **`249✓`** (converged) | **Converged** |
| **8-Preset Total** | — | `1,423` (`5/8✓`) | `1,079` (`5/8✓`) | **`872` (`8/8✓`)** | **`1.63×` steps** (`1.74×` wall) |

Held-out validation metrics (`132` unseen Hessian-action graphs across all 12 elements & `UFF`/`AIREBO`/`ORB3-D3`): `rel_mse 142.16 → 1.10`, directional cosine alignment `0.522 → 0.702`.

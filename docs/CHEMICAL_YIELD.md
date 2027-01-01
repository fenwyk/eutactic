# Chemical Yield & Side-Reaction Risk Predictor (`EYIELD01`) — Architecture & Training Guide

`eutactic` embeds a compact (**`36.06 KB`** `EYIELD01` mixed `f16`/`f32`, `16,262` parameters + embedded Spectral Mahalanobis OOD guard), pure-safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, zero Python/PyTorch/CUDA runtime deps) **Chemical Yield & Side-Reaction Risk Predictor** (`crates/eutactic-core/src/yield_predictor.rs`) trained directly on live **open-shell hybrid-DFT (`UKS ωB97M-D3(BJ)/def2-SVP` + Δ-distilled `ORB-v3`)** reactive mechanosynthesis trajectory outcomes (`MIT OR Apache-2.0`).

Upgrading the **Atomic DFM** lens beyond pure 5-axis geometric cone reachability, `ChemicalYieldPredictor` estimates calibrated per-site reaction yield (`P(success)`), benign non-transfer (`P(failed)`), unwanted side-reaction/tip-damage risk (`P(side)`), effective forward activation barrier (`ΔE‡` in eV), peak tool-tip force (`F_peak` in nN), and Freitas–Merkle per-step defect probability (`p_err`) at **`~5.9 µs/site`**. In **Atomic CAM** (`crates/eutactic-core/src/cam.rs`), it greedily ranks deposition order within each additive layer to minimize cumulative defect probability while logging a transparent advisory A/B comparison against naive Y–X raster order.

> **Strict Advisory Boundary:** Predictions are strictly advisory design/CAM guidance (`is_advisory == true`). They **never** mutate physics, **never** override deterministic 5-axis geometric DFM collisions (`Blocked` sites always force `P(success) = 0.0`, `p_err = 1.0`), and **never** replace `ExecutionProvenance::LiveReactive` motif verification in the M12 Additive Factory.

---

## 1. How to Turn It Off (Full Opt-Out Control)

Every neural model in `eutactic` can be disabled or swapped across every user surface:

| Surface | How to Disable or Switch | Behavior When Off |
| :--- | :--- | :--- |
| **Preferences (`⌘,`)** | Under the **Neural Models** tab (`PHYSICS & CHEMISTRY SOLVERS`), set **Chemical yield & risk (DFM/CAM)** to **Off (Geometry Only)** (or click **Turn All Off**) | Persisted across sessions in `preferences.json` / browser `localStorage` |
| **Atomic DFM Drawer** | Toggle the **Yield Risk** segmented control to **Off** (or switch **Color** between **Chem Risk** and **5-Axis**) | Runs strictly deterministic 5-axis geometric reachability (`Clear / Tight / Blocked`) |
| **Menu Bar (`View`)** | `View → Chemical Yield & Risk (DFM/CAM) → Off (Geometry Only)` | Immediate live switch |
| **Command Palette (`⌘K`)** | Run **Toggle Chemical Yield & Side-Reaction Risk Predictor (Neural / Off)** | Instant 1-keypress toggle |
| **CLI (`eutactic dfm`)** | Pass `--yield-risk off`, `--no-yield-risk`, or `--yield-weights <path.eyield>` (with `--compliance 12nm|20nm|degraded`) | Omits advisory chemical risk scores and emits strictly geometric DFM |
| **CLI (`eutactic cam` / `factory`)** | Pass `--no-yield-rank`, `--yield-risk off`, or `--yield-weights <path.eyield>` | Compiles strictly deterministic Y–X raster layer order |
| **Rust API** | Set `DfmConfig::yield_mode = ChemicalYieldMode::Off` or `CamConfig { yield_mode: ChemicalYieldMode::Off, rank_by_yield_risk: false, .. }` or pass `None` to `run_atomic_dfm_with_predictor` / `compile_atomic_cam_with_predictor` | Explicit per-call control |
| **Cargo Build** | `--no-default-features` on `eutactic-core` (omits `bundled-yield-predictor`) | Excludes embedded `.eyield` bytes; `ChemicalYieldPredictor::bundled()` returns `BundledDisabled` and defaults cleanly to `Off` |

---

## 2. Physics Architecture & Exact Symmetry Invariants

Every target site (single atom for `H-Abstraction`/`H-Donation`, or 2-atom epitaxial dimer pair for `DCB6Ge`) is encoded into an **80-dimensional strictly $O(3)$- and permutation-invariant descriptor** (`extract_site_features_with_grid`), evaluated by a compact `80 → 96 → 64 → 32 → 6` `SiLU` MLP (`16,262` parameters):

### 80-D Site Feature Vector (`YIELD_FEATURE_DIM = 80`)
1. **Block A (`0..12`) — Reaction & Manipulator Context:** Tooltip one-hot (`DCB6Ge`, `H-Abstraction`, `H-Donation`), `ComplianceClass` one-hot (`12 nm` stiff hexapod, `20 nm` full-scale, `Degraded` soft arm), $\log_{10}(\text{stiffness\_scale})$, 300 K equipartition RMS lateral jitter $\sigma_{xy} = \sqrt{k_B T / (k_{\text{scale}} K_{xy})}$, 5-axis approach-cone accessibility fraction, approach-vs-normal alignment $\hat{\mathbf{n}} \cdot \hat{\mathbf{u}}_{\text{out}}$, pair flag, and normalized epitaxial pair spacing $(d_{ab} - 2.52)/0.50$.
2. **Block B (`12..36`) — Target Site & 2-Hop Covalent Graph Topology:** Target element fractions (`H`, `C`, `Si/Ge`, heteroatom), host hybridization (`sp³`/`sp²`/`sp`), valence deficit, `SurfaceMotifClass` one-hot (`Terrace`, `StepEdge`, `Corner`, `EpitaxialBridge`), 1-hop & 2-hop heavy/H coordination counts, **adjacent open radical count** (1–2 covalent hops) + **through-space 3D radical density** (`r < 5.5 Å`, detecting crowding that triggers `SideReaction` and `TipDamaged` even on geometrically `Clear` terraces), mean absolute & signed covalent bond strain, host bond-angle RMS distortion, 2-hop heteroatom fraction & max Pauling electronegativity contrast, and cross-part wall proximity.
3. **Block C (`36..60`) — Local $O(3)$-Invariant Cartesian ACE (`r < 5.5 Å`):** $L = 0$ scalar Gaussian density across 3 chemical channels (`H` / `{C, Si, Ge, B, Al}` / `{N, O, F, S, P, Cl}`) × 4 radial knots (`1.6, 2.5, 3.6, 4.7 Å`), $L = 1$ vector norms plus covariant axial/lateral projections onto $\hat{\mathbf{n}}$ (`2.2, 3.8 Å`), and $L = 2$ traceless symmetric quadrupole invariants ($\|Q\|_F$, $\hat{\mathbf{n}}^\top Q \hat{\mathbf{n}}$, and 4-body $(\mathbf{v}^\top Q \mathbf{v})^{1/3}$ at `2.4, 4.0 Å`).
4. **Block D (`60..80`) — Covariant Cylindrical Approach Corridor (`r < 7.5 Å`):** `3×3` axial/radial `(t, ρ)` steric occupancy grid above the reaction plane, minimum apex (`t ∈ [0.3, 3.8] Å`) and neck (`t ∈ [3.8, 7.5] Å`) clearance margins relative to the physical tooltip envelope, closest apex obstacle height, apex chemical composition, subsurface mechanical backing (`t < -0.5 Å`), frozen-base proximity, and local surface concavity/mean-curvature proxies.

### Multi-Task Calibrated Output Heads (`YIELD_OUTPUT_DIM = 6`)
- **3-Class Outcome Softmax (Temperature-Scaled, `T = 3.349`):** Calibrated probabilities `[P(success), P(failed), P(side_reaction)]` over `TransferSucceeded`, `TransferFailed`, and `SideReaction | TipDamaged`.
- **Activation Barrier `ΔE‡` (`eV`):** `softplus(out[3])`, clamped to `[0, 15] eV`.
- **Peak Tip Force `F_peak` (`nN`):** `softplus(out[4]) * 10.0`, clamped to `[0, 400] nN`.
- **Freitas–Merkle Per-Step Defect Probability `p_err`:** `10^(clamp(out[5], -15, 0))`, preserving clean Boltzmann thermal rates (`1e-15..1e-6`) on predicted succeeding strokes while enforcing `p_err >= 0.5 * (1 - P(success))` whenever `P(success) < 0.50` and hard-clamping geometrically `Blocked` sites to `P(success) = 0.0, p_err = 1.0`.

### Exact Mathematical Invariants (Verified in Unit Tests & Live Benchmarks)
1. **Exact $O(3)$ rotation + reflection invariance:** Improper orthogonal transforms ($\det Q = -1$) + arbitrary translations produce **`< 1e-11`** feature delta (`0.00e0` prediction delta on live `SteppedAnvil`).
2. **Exact atom-index permutation invariance:** Arbitrary atom/bond index permutations produce **`< 1e-11`** feature delta.
3. **Deterministic geometry supremacy:** `is_geometrically_blocked == true` unconditionally sets `ChemicalRiskLevel::Blocked`, `p_success = 0.0`, `per_step_error_prob = 1.0`.
4. **Honest compliance sensitivity:** Verified in unit tests that `StiffHexapod12nm` predicts strictly higher mean `P(success)` (`+0.15+`) and higher peak tip force than `DegradedArm`.

---

## 3. Compact `EYIELD01` Binary Format (`.eyield`)

`ChemicalYieldPredictor::{from_file, from_bytes, to_bytes}` uses `eutactic-core`'s shared zero-`unsafe` `binary_codec` envelope (`8`-byte `EYIELD01` magic + `u32` little-endian JSON header length + JSON metadata + `f32` standardization stats & layer biases + IEEE-754 `f16` weight matrices + optional trailing `YieldOodGuard` suffix):
- **Bundled pack:** `training/models/chemical_yield_v2.eyield` — **`36,928` bytes (`36.06 KB`)** (`16,262` params + `+2.97 KB` rank-16 Spectral Mahalanobis OOD guard, `MIT OR Apache-2.0`, 100% backward compatible with schema v1).
- **Embedded Epistemic OOD Uncertainty Guard (`YieldOodGuard`):** Strictly $O(3)$- and permutation-invariant rank-16 Spectral Mahalanobis distance on the standardized 80-D site descriptor (`ε = 0.50`, `warn = 1.65`, `ood = 2.25`) producing `0` false OOD alarms across all `39` unseen validation sites (`val max = 1.464`), `diamond-100-seed`, `concave-channel`, `stepped-anvil`, and `diamond-rod`, while flagging adversarial strained/exotic/radical-swarm inputs (`2.6–4.8`) with the Trust Contract warning (*"Outside trained motif manifold — verify with external MLIP or DFT."*) across `DfmChemicalRiskSummary`, `AtomicCamPlan`, CLI (`eutactic dfm` / `cam`), and Workbench UI. Refit/embed anytime via `training/fit_ood_guards.py`.
- **Clean license provenance:** Trained exclusively on live `orb-v3-conservative-inf-omat + PBE-D3(BJ) + Δ(UKS ωB97M-D3(BJ)/def2-SVP)` (`Apache-2.0` + self-generated `GPU4PySCF` hybrid DFT) reactive mechanosynthesis strokes recorded by `yield_dataset_lab.rs`—zero ASL/FAIR or proprietary teacher data.

---

## 4. Reproducing `chemical_yield_v2.eyield` (RTX 5090 CUDA)

Everything runs end-to-end against `training/serve_mlip.py --hybrid-delta` (`~11–17 min` for all `210` live hybrid-DFT reactive trajectories + `~24 s` for 12-seed CUDA `f16` QAT training on RTX 5090):

```bash
# 1. Start the local hybrid-DFT teacher server (ORB-v3 + PBE-D3(BJ) + Δ(UKS wB97M-D3(BJ)))
training/.venv/bin/python training/serve_mlip.py \
  --hybrid-delta training/data_hybrid_dft/delta_hyb_teacher.ereact --port 8765 --quiet

# 2. Record 171 training strokes (14 diverse templates: terraces, edges, corners,
#    stepped risers, narrow trenches/slots, tensile/compressive strain, adjacent
#    radical crowding, (111) facets, F/Cl/O/N/S/Si/Ge surfaces) + 39 strictly unseen
#    validation strokes (SteppedAnvil, ConcaveChannel, Cl/F/Si-doped slab)
cargo run --release -p eutactic-cad --example yield_dataset_lab -- \
  record-teacher training/data_yield_v2_thyb --mlip-url http://127.0.0.1:8765/evaluate --resume

# 3. Self-test packer & train 12-seed f16 QAT EYIELD01 v2 model with validation temperature scaling
training/.venv/bin/python training/train_chemical_yield_cuda.py --self-test
training/.venv/bin/python training/train_chemical_yield_cuda.py \
  --data training/data_yield_v2_thyb \
  --out training/models/chemical_yield_v2.eyield --version-tag v2 \
  --dropout 0.20 --weight-decay 8e-3 --feat-noise 0.035 --epochs 300 --lr 2.2e-3 --seeds 12

# 4. Benchmark in pure safe Rust f64 & verify live O(3) invariance on SteppedAnvil
cargo run --release -p eutactic-cad --example yield_dataset_lab -- \
  benchmark training/models/chemical_yield_v2.eyield training/data_yield_v2_thyb
```

---

## 5. Verified Strictly Held-Out Unseen Scorecard (`v2`, Hybrid-DFT Teacher)

Evaluated in pure-safe Rust `f64` (`yield_dataset_lab benchmark`) across **39 strictly held-out unseen `UKS ωB97M-D3(BJ) + ORB-v3` strokes** spanning 3 never-seen assemblies (`SteppedAnvil`, `ConcaveChannel`, and an unseen `Cl/F/Si`-decorated diamond slab) vs. the `171` training strokes:

| Metric (Hybrid-DFT `T_hyb` Live Reactive Ground Truth) | Training (`N = 171`, 14 templates) | **Strictly Held-Out Unseen Val (`N = 39`, 3 assemblies)** |
| :--- | :---: | :---: |
| **3-Class Outcome Accuracy** (`Succeeded / Failed / Side+TipDmg`) | `98.2%` | **`71.8%`** |
| **Clean Yield `P(success)` AUROC** | `0.999` | **`0.871`** |
| **Side-Reaction / Tip-Damage `P(side)` AUROC** | `0.999` | **`0.737`** |
| **Brier Score (`P(success)`) / 5-Bin ECE** | `0.0620` / `0.2027` | **`0.1295` / `0.1606`** |
| **Forward Activation Barrier `ΔE‡` MAE (`r`)** | `0.326 eV` (`r = 0.588`) | **`0.256 eV` (`r = 0.336`)** |
| **Peak Tool-Tip Force `F_peak` MAE (`r`)** | `1.65 nN` (`r = 0.998`) | **`7.02 nN` (`r = 0.940`)** |
| **Defect Rate `log10(p_err)` MAE (`r`)** | `1.18` (`r = 0.938`) | **`2.95` (`r = 0.515`)** |
| **Single-Threaded Pure-Rust `f64` Throughput** | `5.91 µs/site` | **`5.91 µs/site`** (`~169k sites/s`) |
| **Live $O(3)$ Reflection + Rotation Parity (`SteppedAnvil`)** | — | **`0.00e0`** (exact) |
| **Live `concave-channel` Compliance Shift (`12 nm` vs. `Degraded`)** | — | **`69.2% → 7.0%` mean `P(ok)`** (`79.4 → 0.5 nN`) |
| **Live `SteppedAnvil` CAM Advisory Yield Lift (vs. Y–X Raster)** | — | **`59.06%` vs. `30.38%`** (`+28.7 pp`, `143.7 ms`) |

### Verification Commands
```bash
# 1. Exact O(3), permutation, codec, bundled pack, compliance sensitivity & Off opt-out tests
cargo test -p eutactic-core --lib yield_predictor

# 2. Opt-out feature hygiene (--no-default-features excludes embedded .eyield bytes)
cargo test -p eutactic-core --no-default-features

# 3. Live CLI advisory DFM & CAM risk ranking + explicit opt-out
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset concave-channel --tooltip h-abstraction
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset concave-channel --tooltip h-abstraction --no-yield-risk
cargo run --release -p eutactic-cad --bin eutactic -- cam --target stepped-anvil
cargo run --release -p eutactic-cad --bin eutactic -- cam --target stepped-anvil --no-yield-rank
```

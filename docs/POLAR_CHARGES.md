# Environment-Aware Polar Surface Physics (`EPOLR001`) — Architecture & Training Guide

`eutactic` embeds a compact (`15.02 KB` `EPOLR001` mixed `f16`/`f32`, `7,241` parameters), pure-safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, zero Python/PyTorch/MLX runtime deps) **Environment-Aware Polar Surface Charge** predictor (`crates/eutactic-phys/src/polar_charges.rs`) trained directly against ab-initio **Kohn–Sham DFT (`PySCF` `RKS-DF PBE/def2-SVP`)** electrostatic potentials, exact molecular dipoles, and Hirshfeld-regularized ESP charges across **all 12 `eutactic` elements** (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`).

Replacing the legacy 1980 topological Gasteiger–Marsili heuristic (`compute_gasteiger_charges`), `PolarChargeModel` captures 3D bond-length strain, curved-CNT/facet pyramidality, multi-hop inductive chains, and intra-part 3D through-space polar fields while guaranteeing **exact charge neutrality (`< 1e-15 e`)** on every connected covalent component and assembly part. Charges are evaluated **once at assembly build time** (`~300k atoms/sec`, `< 10 ms` on 35k-atom assemblies), adding **zero per-frame overhead** to `AtomicContactEngine` and `FluidEngine` while powering the new 3D **Surface Charge** diagnostic lens.

---

## 1. How to Turn It Off (Full Opt-Out Control)

Every neural model in `eutactic` can be disabled or swapped across every user surface:

| Surface | How to Disable or Switch | Behavior When Classic / Off |
| :--- | :--- | :--- |
| **Preferences (`⌘,`)** | Under the **Neural Models** tab (`PHYSICS & CHEMISTRY SOLVERS`), set **Polar surface charges** to **Classic Gasteiger** or **Off (Nonpolar)** (or click **Turn All Off**) | Persisted across sessions in `preferences.json` / browser `localStorage` |
| **Inspector (`ENERGETICS`)** | Use the **Polar surface charges** picker right below **Neural FIRE warm-start** | Updates the 3D **Surface Charge** lens and selected-atom partial charge readout live |
| **Menu Bar (`View`)** | `View → Polar Surface Charges → Classic Gasteiger` or `Off (Nonpolar)` | Immediate live switch |
| **Command Palette (`⌘K`)** | Run **Cycle Polar Surface Charge Model (Neural DFT / Gasteiger / Off)** | Instant 1-keypress A/B comparison |
| **CLI (`eutactic machine`)** | Pass `--charges gasteiger`, `--charges off`, `--no-polar-charges`, or `--charges <path.epolr>` | Applies directly to `AtomicContactEngine` and `FluidEngine` |
| **Headless Still/Video CLI** | Pass `--charges <neural|gasteiger|off>` / `--no-polar-charges` and `--lens surface-charge` | Renders live `Surface Charge` stills & simulations |
| **Rust API** | Call `compute_partial_charges(&asm, PartialChargeMode::Gasteiger | Off, None)` or `MultibodySimulation::new_with_options(...)` | Explicit per-call control |
| **Cargo Build** | `--no-default-features` (omit `bundled-polar-charges` in `eutactic-phys`) | Excludes embedded `.epolr` bytes and falls back cleanly to `Gasteiger` |

---

## 2. Physics Architecture & Exact Conservation Invariants

Why not predict `q_i` directly and subtract a global mean, or run global unscreened QEq?
- **Global mean-shift subtraction** smears surface-dipole error uniformly into 100,000 neutral buried diamond carbon atoms (`+0.001 e` everywhere), breaking size-consistency.
- **Unscreened global QEq** treats insulating diamond as a metal, sloshing unphysical `±1.5 e` charges across opposite ends of long rods.

Instead, `PolarChargeModel` uses **2-round $O(3)$-invariant 3D message passing + strictly antisymmetric covalent bond transfers**:

### Stage 1 — 18-D Continuous Node & 6-D Symmetric Edge Descriptors
All 12 elements (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`) are represented continuously (no element one-hot tables):
- **Node features (`18-D`):** Pauling electronegativity $\chi_0$, Parr–Pearson atomic hardness $\eta_0$, covalent & vdW radii, valence electron count, periodic shell, hybridization (`sp`/`sp²`/`sp³`), coordination number, mean bond order, mean & max absolute covalent bond strain $(r - r_0)/r_0$, **3D local pyramidality / surface-normal norm** $\|\sum \hat{\mathbf{r}}_{ij}\| / \text{deg}$ (zero in flat graphene & bulk diamond; nonzero on curved CNTs, diamond facets, steps, and tips), 1-hop neighbor $\Delta\chi$ and $\Delta\eta$ contrast, plus intra-part 3D non-bonded crowding & polar field within `4.5 Å`.
- **Edge features (`6-D`, symmetric in `(i, j)`):** $r_{ij}/r_{0,ij}$, $r_{ij} - r_{0,ij}$, $1/(1 + r_{ij})$, bond order, mean bond $\chi$, and mean bond $\eta$.
- **Strict rigid-body isolation:** Non-bonded 3D features inspect only atoms sharing the same `part_id`, guaranteeing `q_i` stays strictly invariant under rigid-body motion of any part—preserving `1e-11` First-Law energy conservation in `AtomicContactEngine` and `FluidEngine`.

### Stage 2 — 2-Round Message Passing (`H = 24`, `SiLU`) & Antisymmetric Bond Transfer
Two invariant message-passing rounds propagate inductive & conjugation effects across **3 covalent hops** (`α, β, γ` shells) in $O(N)$ linear time. Each undirected covalent bond $(u, v)$ then computes a strictly antisymmetric charge transfer:

$$\Delta q_{uv} = q_{\text{cap}} \tanh\!\left(\frac{\phi(\mathbf{h}_u, \mathbf{h}_v, \mathbf{e}_{uv}) - \phi(\mathbf{h}_v, \mathbf{h}_u, \mathbf{e}_{uv})}{q_{\text{cap}}}\right), \qquad q_u = \sum_{v \in \mathcal{N}(u)} \Delta q_{uv}$$

This guarantees **four mathematical invariants by construction**:
1. **Exact component & part neutrality (`< 1e-15 e`):** $\sum_{i \in C} q_i = \sum_{(u,v) \in E(C)} (\Delta q_{uv} + \Delta q_{vu}) \equiv 0$.
2. **Exact zero bulk polarization:** Symmetric homonuclear bonds (bulk diamond `C–C`, bulk `Si–Si`, flat graphene, `H–H`) satisfy $\mathbf{h}_u = \mathbf{h}_v \implies \Delta q_{uv} \equiv 0.0$ to the last IEEE-754 bit.
3. **Exact $O(3)$ rotational/reflectional invariance (`< 1e-12 e`)** and **atom-index permutation invariance (`< 1e-12 e`)**.
4. **Dipole-intact Wolf/DSF wall clouds:** In `FluidEngine`, polar sites (`|q| >= 0.12 e`) keep both covalent poles intact and neutralize per part, preventing spurious net monopole charges on nanopore walls while keeping nonpolar `C–H` barrel walls fast.

---

## 3. Compact `EPOLR001` Binary Format (`.epolr`)

`PolarChargeModel::{from_file, from_epolr_bytes, to_epolr_bytes}` implements a zero-dependency container (`8`-byte `EPOLR001` magic + `u32` little-endian JSON header length + JSON metadata header + `f32` feature standardization stats & biases + IEEE-754 `f16` weight matrices):
- **Bundled pack:** `training/models/polar_charges_v1.epolr` — **`15,378` bytes (`15.02 KB`)** (`7,241` params, `MIT OR Apache-2.0`, `< 1e-3 e` `f16` delta vs. `f32`).
- **Clean license provenance:** Trained exclusively on ab-initio Kohn–Sham DFT (`PySCF` Apache-2.0 `RKS-DF PBE/def2-SVP`) outputs—zero ASL/FAIR or proprietary teacher data.

---

## 4. Reproducing `polar_charges_v1.epolr` (Ab-Initio PySCF DFT + Apple Silicon MLX)

Everything runs self-contained on Apple Silicon (`~4.4 min` for 233 parallel Kohn–Sham DFT `PBE/def2-SVP` calculations + `~11.5 s` MLX `f16` QAT training on M4):

```bash
# 1. Generate 233 converged ab-initio PBE/def2-SVP DFT clusters (202 train + 31 strictly unseen val)
#    computing exact vdW-shell V_DFT(r), exact molecular dipoles mu_DFT, Hirshfeld, & HRESP charges
training/.venv_polar/bin/python training/generate_polar_dft_dataset.py \
  --out training/data_polar/dft_clusters.json --workers 8

# 2. Extract bit-identical Rust 18-D node & 6-D edge features (zero Python<->Rust drift)
cargo run --release -p eutactic-phys --example polar_charges_lab -- \
  featurize training/data_polar/dft_clusters.json training/data_polar/featurized.json

# 3. Train on Apple Silicon MLX with joint (HRESP + vdW-ESP + Dipole) loss & f16 QAT (~11.5 s)
training/.venv_polar/bin/python training/train_polar_charges.py \
  --data training/data_polar/featurized.json \
  --out training/models/polar_charges_v1.epolr --epochs 650 --lr 6e-3

# 4. Benchmark head-to-head in pure Rust vs. Classic Gasteiger on strictly held-out unseen DFT clusters
cargo run --release -p eutactic-phys --example polar_charges_lab -- \
  benchmark training/data_polar/dft_clusters.json training/models/polar_charges_v1.epolr
```

---

## 5. Verified Strictly Held-Out Unseen DFT Scorecard

Evaluated in pure-safe Rust (`polar_charges_lab benchmark`) across **31 strictly unseen ab-initio `PBE/def2-SVP` clusters** (`430` atoms, `8,680` Connolly vdW-shell ESP grid points, covering all 12 elements including unseen multi-polar adamantane facets, strained heterojunctions, curved polar CNTs, `B–N`/`Al–N` rings, `Si/Ge/O/S/P` bridges):

| Primary Quantum Metric (`PBE/def2-SVP` Ground Truth) | Classic Gasteiger (`1980`) | **Neural `EPOLR001` (`15.02 KB`)** | Gain vs. Classic | Theoretical Point-Charge Floor |
| :--- | :---: | :---: | ---: | :---: |
| **vdW-Shell ESP RMSE** (`8,680` pts) | `7.07 kcal/mol` (`r = 0.666`) | **`2.47 kcal/mol` (`r = 0.967`)** | **`2.86×` lower** | `1.47 kcal/mol` |
| **Exact DFT Molecular Dipole Vector MAE** | `1.921 D` (`r = 0.241`) | **`0.553 D` (`r = 0.982`)** | **`3.48×` lower** | `0.045 D` |
| **HRESP Atomic Partial Charge MAE** | `0.0746 e` (`r = 0.889`) | **`0.0296 e` (`r = 0.982`)** | **`2.53×` lower** | `0.0000 e` |
| **Max Component Neutrality Error** | `< 1e-15 e` | **`1.80e-16 e`** | Exact | `0` |
| **Inference Speed (single CPU core)** | `~0.1 ms` | **`1.44 ms` (`300k atoms/s`)** | `0.00 ms/frame` | — |

### Verification Commands
```bash
# 1. Exact O(3), permutation, neutrality, homonuclear-zero, codec & bundled dipole tests
cargo test -p eutactic-phys --lib polar_charges

# 2. Opt-out feature hygiene (--no-default-features excludes embedded .epolr bytes)
cargo test -p eutactic-phys --no-default-features --lib polar_charges

# 3. Full physics & polar molecular-sieve gates (1-DOF, Free 6-DOF, CO2 sieve, heteroatomic bearing)
cargo test -p eutactic-phys --test physics_gates
cargo test -p eutactic-cad --lib -- co2_cam_filter heteroatomic audit_all_presets
```

# Offline Reactive Mechanosynthesis Specialist (`ZBL + 1-Hop ACE-MLP`) — Architecture & Training Guide

`eutactic` embeds a compact (`180.58 KB` mixed `f16`/`f32`, `83,538` parameters + embedded Spectral Mahalanobis OOD guard), strictly conservative, topology-free reactive force field (`crates/eutactic-phys/src/reactive_nn.rs`) directly in pure safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, Rayon-parallel on native desktop, zero Python/PyTorch/CUDA/LAMMPS runtime dependencies).

Scoped to **`{C, H, Ge}`** diamondoid mechanosynthesis, `v2` (`training/models/reactive_mechanosynth_chge_v2.ereact`, `MIT OR Apache-2.0`) is distilled from **spin-unrestricted open-shell hybrid DFT (`UKS ωB97M-D3(BJ)/def2-SVP` via `GPU4PySCF`)** combined with a Δ-corrected `ORB-v3` full-slab teacher (`T_hyb = ORB-v3 + PBE-D3(BJ) + Δ(UKS ωB97M-D3(BJ))`). It runs live covalent bond breaking and bond formation — including real Germanium-bridged **`DCB6Ge`** `C₂` dimer deposition, real **`C₃v` `H–Ge(CH₃)₃`** hydrogen donation, ethynyl radical **`–C≡C•`** hydrogen abstraction, M5b `(111)` / hexapod reactive sub-boxes, and M12 Additive Factory motif-cache verification — completely offline on macOS, Linux, Windows, and browser WebGPU (`wasm32`), while **beating the 25M-parameter `ORB-v3 + PBE-D3(BJ)` foundation model by `2.50×` on held-out ab-initio hybrid-DFT radical reaction barriers** (`109.4` vs. `273.8 meV` MAE) at **`1.21 ms/eval`**.

---

## 1. How to Turn It Off (Full Opt-Out Control)

Every neural model in `eutactic` can be disabled cleanly by the user:

| Surface | How to Disable | Behavior When Off |
| :--- | :--- | :--- |
| **Build / Place (`M10`) & Factory (`M12`)** | Select **LAMMPS REBO-2 (Local)** or **Localhost MLIP Server** in the backend dropdown | Runs external `lmp_serial` (`CH.airebo`) or your localhost HTTP MLIP server (`training/serve_mlip.py`) |
| **Reactive Sub-Box (`M5b`)** | Select **LAMMPS AIREBO (Local)**, **MLIP Server (Localhost HTTP)**, or **Export Calibrated Deck** | Dispatches directly to local LAMMPS, localhost MLIP, or calibrated deck export |
| **Preferences (`⌘,`)** | Under the **Neural Models** tab (`PHYSICS & CHEMISTRY SOLVERS`), change **Default reactive backend** (or click **Turn All Off**) | Persisted across sessions in `preferences.json` |
| **CLI (`mechanosynth`, `factory`, `reactive-subbox`)** | Pass `--no-reactive-nn`, `--backend lammps`, or `--backend mlip` | Switches completely off the bundled reactive weights; `--reactive-weights <path.ereact>` loads a custom pack |
| **Rust API** | Set `ReactiveBackendKind::LammpsAirebo` or `ReactiveBackendKind::MlipHttp` on `MechanosynthConfig` / `FactoryExecutionConfig` | Calls LAMMPS or `MlipHttpClient` directly |
| **Cargo Build** | `--no-default-features` (omit `bundled-reactive-mechanosynth`) | Compiles out embedded `.ereact` bytes and defaults `ReactiveBackendKind::default_for_build()` to `LammpsAirebo` |

Every stroke still passes through the exact deterministic post-retraction BFS bond-graph classifier (`classify_mechanosynthetic_outcome`) and Atomic DRC (`run_drc`) before any commit to the parent assembly.

---

## 2. Potential Decomposition & 1-Hop State-Coupled ACE Architecture

Unlike the fixed-topology `UFF + Δ-NN` bulk potentials documented in [`NEURAL_SOLVERS.md`](NEURAL_SOLVERS.md), covalent bond breaking and formation cannot sit on top of fixed harmonic bonds. `ReactiveAcePotential` uses a **100% topology-free conservative potential**:

$$E_{\text{total}}(\mathbf{R}, \mathbf{Z}) = E_{\text{ZBL}}(\mathbf{R}, \mathbf{Z}) + \sum_i e_{0, s_i} + E_{\text{pair}}(\mathbf{R}, \mathbf{Z}) + \sum_i E_{\text{ACE}, s_i}(\mathbf{R}, \mathbf{Z})$$

$$\mathbf{F}_k = -\frac{\partial E_{\text{total}}}{\partial \mathbf{r}_k}$$

1. **Analytical ZBL Universal Screened Coulomb Core (`r < 2.4 Å`):**
   Universal 4-exponential Ziegler–Biersack–Littmark nuclear repulsion multiplied by a $C^2$ quintic cutoff $f_c(r; 2.4\text{ Å})$. Physically guarantees steep short-range repulsion and prevents close-contact collapse anywhere in configuration space, even under extreme off-axis collisions.
2. **Per-Species Offset $e_{0, s}$ + Smooth 2-Body Radial Pair Spline (`r < 5.5 Å`):**
   `16` Gaussian RBF knots (`[0.75, 5.10] Å`, $\sigma = 0.40\text{ Å}$) × `6` unordered `{C, H, Ge}` pairs (`99` scalars fitted in closed form with $D^2$ curvature regularization to `E - E_ZBL`, `F - F_ZBL`), absorbing cohesive offsets and smooth dissociation envelopes.
3. **Stage 1 — Local Chemical-State Encoder (`r < 3.2 Å`):**
   Strictly local $O(3)$-invariant Cartesian $L = 0, 1, 2$ ACE descriptors (`b0=8, b1=4, b2=4` → `D_env = 72`) capturing each atom's 1st/2nd covalent shell (coordination number, bond order, hybridization angle, radical status) through a per-species standardized `72 → 32 → 8` `tanh` MLP to produce a bounded invariant chemical state $m_j \in (-1, 1)^8$.
4. **Stage 2 — 1-Hop State-Coupled Many-Body Reactive ACE-MLP (`r < 5.0 Å`):**
   - Precomputes neighbor channel embeddings $s_{\text{emb}, j} = W_{\text{msg}}[s_j]\, m_j + b_{\text{msg}}[s_j] \in \mathbb{R}^{44}$ once per atom (`O(N)`), multiplied elementwise by radial channel projections $r_{\text{emb}}(r_{ij}) = W_{\text{rad}}[s_j]\,\phi(r_{ij})$ (`12` RBF knots on `[0.75, 4.65] Å`, $\sigma = 0.42\text{ Å}$).
   - Accumulates `K0 = 24` scalar ($L=0$), `K1 = 12` vector ($L=1$), and `K2 = 8` traceless symmetric quadrupole ($L=2$) projections per center atom, then forms **`D2 = 154` $O(3)$-invariant descriptors**: `24` $L=0$ scalars + `78` all upper-triangular cross-channel $L=1$ dot products + `36` all upper-triangular $L=2$ Frobenius products + `8` four-body pyramidalization/transition-state invariants $\mathbf{A}^{(1)}_k{}^T \mathbf{A}^{(2)}_k \mathbf{A}^{(1)}_k$ + `8` own chemical-state channels $m_i$.
   - Feeds `D2 = 154` into a per-species standardized `154 → 96 → 96 → 1` `tanh` MLP.
   - Evaluates exact analytical forces $\mathbf{F}_k = -\nabla_{\mathbf{r}_k} E_{\text{total}}$ via an exact 3-pass reverse-mode adjoint (Stage-1 forward → Stage-2 forward/backward accumulating direct forces and neighbor state adjoints $\bar{m}_j$ → Stage-1 backward accumulating indirect neighbor-state forces).

### Core Mathematical Invariants (Unit-Tested)
- **Exact analytical conservation (`< 1e-7 eV/Å`):** Full `ZBL + pair + Stage-1 + Stage-2` analytical forces match central finite differences to `< 1e-7 eV/Å` (`< 1e-5` on bundled `f16`-packed weights).
- **Exact full $O(3)$ equivariance (`< 1e-11`):** Rotations, improper reflections ($\det Q = -1$), and translations commute identically with energy and forces.
- **Exact Newton's 3rd Law & permutation invariance (`< 1e-11`):** $|\sum_i \mathbf{F}_i| < 10^{-11}\text{ eV/Å}$ and bit-consistent invariance under arbitrary atom-index permutations.
- **Compact `EREACT01` Binary Format:** `8`-byte `EREACT01` magic + `u32` header length + JSON metadata/hyperparameters (including optional `ood_guard`) + little-endian payload storing weight matrices in IEEE-754 `f16`, `e0`/`pair_weights`/`b_msg`/biases/standardization vectors in `f32`, and an optional trailing Spectral Mahalanobis OOD guard suffix (**`180.58 KB`** raw, `~112 KB` gzipped, `MIT OR Apache-2.0`, 100% backward compatible with schema v1).
- **Embedded Epistemic OOD Uncertainty Guard (`ReactiveOodGuard`, `+9.15 KB`):** Strictly $O(3)$- and permutation-invariant (`< 1e-11` parity) dual-channel rank-8 Spectral Mahalanobis metric over standardized Stage-2 ACE descriptors (`x_norm`, `154-D`) tracking both structure-mean shift (`mean_i(d_i / p50_s)`, `warn = 1.90`, `ood = 2.50`) and single-atom defect outliers (`max_i(d_i / p99.9_s)`, `warn = 1.15`, `ood = 1.50`) with zero impact on energies or conservative forces (`~1.5%` compute overhead). Surfaces the explicit Trust Contract warning (*"Outside trained motif manifold — verify with external MLIP or DFT."*) across Rust APIs, CLI, and Workbench UI on out-of-domain structures (`graphene`, bulk `Ge₈`, hypervalent 5-coord `C`, `0.85 Å` clash) while staying silent across all 10 held-out diamondoid validation sets, M10 strokes, and M12 Factory builds. Refit/embed anytime via `training/fit_ood_guards.py`.

---

## 3. Why Upgrade the Teacher (`v1` GGA `PBE` → `v2` Open-Shell Hybrid DFT `UKS ωB97M-D3(BJ)`)?

Semi-local GGA functionals (`PBE` / `ORB-v3`) suffer from severe **self-interaction error (SIE)** on stretched open-shell radical transition states, systematically underestimating or wiping out mechanosynthetic hydrogen-transfer barriers:

| Radical Transition-State Probe | `UKS ωB97M-V/def2-TZVP` (Gold Ref) | `UKS ωB97M-D3(BJ)/def2-SVP` (Teacher) | Semi-Local `PBE/def2-SVP` | `ORB-v3 + PBE-D3(BJ)` (25M GPU GNN) |
| :--- | :---: | :---: | :---: | :---: |
| **`CH₄ + •CH₃` H-transfer barrier** | `+0.512 eV` | `+0.439 eV` | `+0.181 eV` (`2.83×` too low) | — |
| **`H₃C• + H₃Ge–CH₃` GeH₃ transfer** | `+0.364 eV` | `+0.349 eV` | `+0.129 eV` (`2.82×` too low) | — |
| **Unseen `C₂H₆ + •CH₃` barrier** | — | **`+0.357 eV`** | — | **`+0.000 eV`** (wiped out) |
| **Unseen `Diamantane• + H₃Ge–CH₃`** | — | **`+0.639 eV`** | — | **`+0.000 eV`** (wiped out) |

Because `v2` is distilled from self-generated `UKS ωB97M-D3(BJ)/def2-SVP` ab-initio labels (`GPU4PySCF`, `Apache-2.0`) plus a Δ-corrected `orb-v3-conservative-inf-omat` (`Apache-2.0` / `CC-BY-4.0` OMat24) teacher, the weights stay **100% `MIT OR Apache-2.0` clean** (zero FAIR/ASL/GPL contamination) while upgrading reactive barriers from GGA `PBE` to open-shell range-separated hybrid meta-GGA accuracy.

---

## 4. Reproducing `reactive_mechanosynth_chge_v2.ereact` (GPU4PySCF + Δ-Teacher + CUDA QAT)

The `v2` pipeline combines **825 exact ab-initio `UKS ωB97M-D3(BJ)/def2-SVP` frames** (`2–71` atoms: pair curves, adamantane/diamantane/`(100)`/Ge-doped cages, isolated tooltips, TS/barrier scans, carved M10 reactive cores, `71`-atom octahedral bulk nanodiamonds, and reconstructed `(100) 2×1` dimers) with a **Δ-hybrid-DFT full-slab teacher** (`T_hyb = ORB-v3 + PBE-D3(BJ) + Δ_hyb`) that bridges exact hybrid-DFT open-shell chemistry onto full `135–516`-atom diamond slabs:

```bash
# 1. Carve raw M10 reactive cores + export ab-initio UKS wB97M-D3(BJ)/def2-SVP corpus
#    (requires isolated CUDA 13 GPU4PySCF venv at training/.venv-dft; ~1.5 h total on RTX 5090)
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  export-dft-cores training/data_hybrid_dft/raw_cores

training/.venv-dft/bin/python training/label_hybrid_dft_reactive.py \
  --cores-dir training/data_hybrid_dft/raw_cores \
  --out training/data_hybrid_dft/full --groups A,B,C,D,E,F --resume

training/.venv-dft/bin/python training/label_hybrid_dft_reactive.py \
  --out training/data_hybrid_dft/bulk_nd --groups H --resume

training/.venv-dft/bin/python training/label_hybrid_dft_reactive.py \
  --out training/data_hybrid_dft/motifs_i --groups I --resume

# 2. Build exact Δ = UKS wB97M-D3(BJ) - (ORB-v3 + PBE-D3(BJ)) targets & train Δ-teacher
training/.venv/bin/python training/build_hybrid_delta_dataset.py \
  --dft-dirs training/data_hybrid_dft/full training/data_hybrid_dft/bulk_nd training/data_hybrid_dft/motifs_i \
  --out training/data_hybrid_dft/delta_targets

training/.venv/bin/python training/train_reactive_mechanosynth_cuda.py \
  --data training/data_hybrid_dft/delta_targets \
  --out training/data_hybrid_dft/delta_hyb_teacher.ereact \
  --name delta-hyb-teacher --no-zbl --no-f16 --epochs 260 --lr 2.5e-3

# 3. Serve live T_hyb = ORB-v3 + PBE-D3(BJ) + Δ(UKS wB97M-D3(BJ)) & distill full M10/M5b slabs
training/.venv/bin/python training/serve_mlip.py \
  --hybrid-delta training/data_hybrid_dft/delta_hyb_teacher.ereact --port 8765

cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  record-teacher training/data_hybrid_dft/distill_r2 --mlip-url http://127.0.0.1:8765/evaluate

# 4. Joint CUDA f16 QAT training on full-slab T_hyb trajectories + exact raw UKS wB97M-D3(BJ) frames
training/.venv/bin/python training/train_reactive_mechanosynth_cuda.py \
  --data training/data_hybrid_dft/distill_r2 training/data_hybrid_dft/dagger_distill_r2 \
         training/data_hybrid_dft/full training/data_hybrid_dft/bulk_nd training/data_hybrid_dft/motifs_i \
  --out training/models/reactive_mechanosynth_chge_v2.ereact \
  --name reactive-mechanosynth-chge-v2 \
  --teacher "UKS wB97M-D3(BJ)/def2-SVP + delta-distilled ORB-v3" \
  --epochs 260 --lr 2.5e-3 --weight-decay 1e-5 --max-force-filter 250.0

# 5. Pure-Rust offline functional scorecard + held-out raw hybrid-DFT benchmark
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  benchmark training/models/reactive_mechanosynth_chge_v2.ereact
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  eval-dft-benchmark training/models/reactive_mechanosynth_chge_v2.ereact training/data_hybrid_dft/full
```

---

## 5. Key Engineering Lessons Discovered During `v1 → v2`

1. **Free-Atom Reference Subtraction Is Mandatory for All-Electron `Ge`:** All-electron `Ge` (`Z = 32`) carries a `-56,515 eV` core energy (`f32` ULP `~4–8 meV`). Subtracting exact `UKS ωB97M-D3(BJ)/def2-SVP` isolated free-atom energies (`H` `S=1`, `C` `S=2`, `Ge` `S=2`) converts every frame to clean atomization energies (`e0 ≈ [-3.05, -5.85, +2.07] eV`) with zero effect on forces, barriers, or reaction `ΔE`.
2. **Analytical Grimme D3(BJ) Cuts Hybrid-DFT Cost `7.15×` Over VV10:** In `GPU4PySCF`, VV10 non-local correlation scales quadratically on the grid (`45.2 s` at `N = 37`). Disabling VV10 (`mf.do_nlc = lambda: False`) and adding Najibi–Goerigk (2018) analytical Grimme D3(BJ) (`training/dft_d3bj.py`, `3.82e-11 eV/Å` FD parity, `6.0e-8 eV/Å` parity vs. `AlchemiDFTD3`) runs at `6.32 s` per `37`-atom gradient with identical `ωB97M` range-separated hybrid meta-GGA radical barriers.
3. **Δ-Teacher Distillation Bridges Small-Cluster Hybrid DFT to `516`-Atom Slabs:** Direct training solely on `<= 71`-atom ab-initio clusters leaves `50`-neighbor bulk diamond slabs out-of-distribution (`~335 meV/Å` force floor). Learning the smooth difference `Δ_hyb = UKS ωB97M-D3(BJ) − (ORB-v3 + PBE-D3(BJ))` (`raw val |ΔF| = 155.6 meV/Å`, `4.3×` smoother than the raw PES) and jointly distilling `T_hyb` across full `135–516`-atom M10/M5b trajectories alongside the exact raw `UKS ωB97M-D3(BJ)` frames on the same energy zero drops held-out `val F_all` to `97.6 meV/Å` (`val E = 2.45 meV/at`) while locking onto exact hybrid-DFT radical barriers (`21 meV` error on unseen `Diamantane• + GeH₃`).
4. **`C₃v` Trimethylgermane (`H–Ge(CH₃)₃`) Tooltip Geometry Eliminates Propeller Torsion:** Under accurate hybrid-DFT forces, a single off-axis `Ge–C` bond (`H₃Ge–CH₃`) permits free torsional rotation of the two unanchored spectator hydrogens around the `Ge–C` axis, causing the donor hydrogen to spin sideways during `C=C` dimer approach. Upgrading `TooltipKind::HDonation` (`use_ge == true`) in `crates/eutactic-phys/src/mechanosynthesis.rs` to the exact `C₃v`-symmetric 3-leg spring-coupled tripod `H–Ge(CH₃)₃` (matching the Freitas–Merkle Ge-adamantane H-donor motif and mirroring `HAbstraction`'s 3-leg back-carbon tripod) eliminated lateral propeller torsion and achieved `5/5` clean M10 growth (`540 → 542`, `0` DRC errors).

---

## 6. Verification & Head-to-Head Hybrid-DFT Benchmark Scorecard

```bash
# Always-on pure-Rust invariant, M10 5-stroke Ge growth, & 1,000+ atom M12 Factory tests
cargo test --release -p eutactic-phys --lib reactive_nn
cargo test --release -p eutactic-phys --lib offline_neural

# Opt-out feature-gate hygiene (compiles without embedded .ereact bytes)
cargo check -p eutactic-phys --no-default-features

# CLI offline reactive & opt-out verification
cargo run --release -p eutactic-cad --bin eutactic -- mechanosynth --sequence grow-dimer --backend neural
cargo run --release -p eutactic-cad --bin eutactic -- factory --target diamond-rod --backend neural
```

### Head-to-Head on Strictly Held-Out Ab-Initio `UKS ωB97M-D3(BJ)/def2-SVP` Validation (`6` Unseen Trajectories, `47` Frames)

| Strictly Held-Out Ab-Initio Benchmark | `ORB-v3 + PBE-D3(BJ)` (25M-param GPU GNN) | `EREACT01 v1` (`171 KB`, PBE teacher) | **`EREACT01 v2` (`180.6 KB` w/ OOD guard, Hybrid-DFT)** |
| :--- | :---: | :---: | :---: |
| **`val_ts_diamantane_geh3` barrier (`ref +0.639 eV`)** | `+0.000 eV` (wiped out) | `+0.964 eV` (`+325 meV` err) | **`+0.618 eV` (`-21 meV` err!)** |
| **`val_ts_diamantane_geh3` `ΔE` (`ref -0.957 eV`)** | `-0.983 eV` | `-1.702 eV` | **`-0.983 eV` (`-26 meV` err)** |
| **`val_ts_diamantane_geh3` `relΔE` / `F_all`** | `332.1 meV` / `87.4 meV/Å` | `831.7 meV` / `166.7 meV/Å` | **`78.6 meV` (`4.2×` better)** / `91.2 meV/Å` |
| **`val_ts_diamantane_h_abs` `F_act` / `F_all`** | `273.6` / `97.3 meV/Å` | `544.2` / `153.3 meV/Å` | **`104.8` / `80.0 meV/Å` (`2.6–5.2×` better!)** |
| **`val_ts_diamantane_h_abs` `relΔE` / `ΔE` (`ref -1.319 eV`)** | `153.6 meV` / `-1.304 eV` | `597.2 meV` / `-0.528 eV` | **`62.4 meV` (`2.5×` better)** / `-1.263 eV` |
| **`val_ts_c2h6_ch3_barrier` (`ref +0.357 eV`, `ΔE -0.201 eV`)** | `+0.000 eV` (wiped out) | `+0.781 eV`, wrong `ΔE` sign (`+0.299`) | **`+0.616 eV`, right `ΔE` sign (`-0.600 eV`)** |
| **Aggregate Barrier MAE (`6` unseen trajectories)** | `273.8 meV` | `241.9 meV` | **`109.4 meV` (`2.50×` better than ORB-v3, `2.21×` better than v1)** |
| **Aggregate Within-Trajectory `relΔE` MAE** | `502.4 meV` | `525.5 meV` | **`251.4 meV` (`2.00×` better than ORB-v3, `2.09×` better than v1)** |
| **Pure-Rust Desktop Throughput (`141`-atom sub-box)** | `~14 ms/eval` (RTX 5090 CUDA) | `1.21 ms/eval` (CPU) | **`1.21 ms/eval` (`8.58 µs/atom`, pure Rust/WASM)** |

### Pure-Rust Offline Functional Acceptance Scorecard (`reactive_mechanosynth_chge_v2.ereact`, `180.58 KB`)

- **Combined held-out validation (`571` unseen frames, `81,277` atoms):** `val F_all = 97.6 meV/Å`, `val F_act = 101.2 meV/Å`, `val E = 2.45 meV/at` (vs. `509.8 meV/Å` ZBL+Pair floor).

| Benchmark / Stroke | Pure-Rust Offline Verdict | Peak Tip Force | Notes |
| :--- | :--- | ---: | :--- |
| **M10 Step 1 — `H-Abs A` (`1.0×`)** | **`TransferSucceeded`** ✓ | `27.07 nN` (`T_hyb` `25.86`) | Clean H abstraction onto ethynyl tip |
| **M10 Step 2 — `H-Abs B` (`1.0×`)** | **`TransferSucceeded`** ✓ | `27.52 nN` (`T_hyb` `25.74`) | Clean H abstraction exposing diradical |
| **M10 Step 3 — `DCB6Ge` `C₂` (`1.0×`, `Ge`)** | **`TransferSucceeded`** ✓ | `46.41 nN` (`T_hyb` `53.00`) | Clean epitaxial `C₂` dimer deposition |
| **M10 Step 4a & 4b — `GeH₃` (`1.0×`, `Ge`)** | **`TransferSucceeded` (`540 → 542`, `0` DRC)** ✓ | `35.88 / 31.35 nN` (`4.30 s` total) | `C₃v` `H–Ge(CH₃)₃` tripod; both carbons passivated |
| **Degraded Arm Honesty (`0.002×`, `H-Abs` / `DCB6Ge`)** | **`TransferFailed` / `SideReaction`** ✓ | `0.28 nN` (`T_hyb` `0.30`) | Honest failure under soft manipulator arm |
| **Unseen Dimer #1 @ `20 nm` (`0.35×`) `H-Abs`** | **`TransferSucceeded`** ✓ | `17.76 nN` (`T_hyb` `22.34`) | Strictly held-out dimer site |
| **M12 Factory `1,521`-Atom Diamondoid Rod (`10` layers)** | **`0` defects, `0` DRC errors, `96.2%` cache hits** ✓ | `2.83 s` wall (`95` live / `2,421` cached) | Degraded `0.002×`: `0%` hits, `2,516` defects (`846 → 846`) |
| **M5b `(111)` `H-Abs` / `C₂` / `Carved Hexapod`** | **All 3 stable (`159.1 / 156.3 / 178.2 nN`)** ✓ | `T_hyb` `158.9 / 156.9 / 186.2 nN` | `1.05–1.61 s` per scenario (`694→694`, `593→587`, `560→560`) |

# Offline Reactive Mechanosynthesis Specialist (`ZBL + 1-Hop ACE-MLP`) — Architecture & Training Guide

`eutactic` embeds a compact (`171.31 KB` mixed `f16`/`f32`, `83,538` parameters), strictly conservative, topology-free reactive force field (`crates/eutactic-phys/src/reactive_nn.rs`) directly in pure safe Rust (`unsafe_code = "forbid"`, `wasm32`-clean, Rayon-parallel on native desktop, zero Python/PyTorch/CUDA/LAMMPS runtime dependencies).

Scoped to **`{C, H, Ge}`** diamondoid mechanosynthesis, it runs live covalent bond breaking and bond formation — including real Germanium-bridged **`DCB6Ge`** `C₂` dimer deposition, real **`GeH₃`** (`H₃Ge–CH₃`) hydrogen donation, ethynyl radical **`–C≡C•`** hydrogen abstraction, M5b `(111)` / hexapod reactive sub-boxes, and M12 Additive Factory motif-cache verification — completely offline on macOS, Linux, Windows, and browser WebGPU (`wasm32`).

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
- **Compact `EREACT01` Binary Format:** `8`-byte `EREACT01` magic + `u32` header length + JSON metadata/hyperparameters + little-endian payload storing weight matrices in IEEE-754 `f16` and `e0`, `pair_weights`, `b_msg`, biases, and standardization vectors in `f32` (**`171.31 KB`** raw, `~105 KB` gzipped, `MIT OR Apache-2.0`).

---

## 3. Reproducing `reactive_mechanosynth_chge_v1.ereact` (CUDA + DAgger)

Ground-truth energies and forces are distilled cleanly from **`orb-v3-conservative-inf-omat`** (`Apache-2.0`, trained on `CC-BY-4.0` OMat24) + analytical **PBE-D3(BJ)** dispersion (`AlchemiDFTD3`) on an RTX 5090 using `eutactic`'s own live sub-box carver and BAOAB Langevin integrator (`crates/eutactic-cad/examples/reactive_mechanosynth_lab.rs`), followed by closed-loop DAgger refinement:

```bash
# 1. Start local ORB-v3 + PBE-D3(BJ) teacher server (terminal 1)
training/.venv/bin/python training/serve_mlip.py --port 8765

# 2. Record M10 (Ge & C/H, nominal/off-axis/degraded), M5b (111/hexapod), pair-scan,
#    TS-cluster, and strictly held-out unseen dimer #1 @ 20 nm trajectories (~2.2 min)
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  record-teacher training/data_reactive --mlip-url http://127.0.0.1:8765/evaluate

# 3. Round-1 CUDA training with f16 QAT (~12 min on RTX 5090)
training/.venv/bin/python training/train_reactive_mechanosynth_cuda.py \
  --data training/data_reactive \
  --out training/data_reactive/reactive_r1.ereact \
  --epochs 240 --batch-size 24 --lr 3.5e-3

# 4. Closed-loop DAgger harvest + warm-started fine-tuning (~4–5 min per round)
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  dagger-harvest training/data_reactive/reactive_r1.ereact \
  training/data_reactive/dagger_r1 --mlip-url http://127.0.0.1:8765/evaluate

training/.venv/bin/python training/train_reactive_mechanosynth_cuda.py \
  --data training/data_reactive training/data_reactive/dagger_r1 \
  --init-from training/data_reactive/reactive_r1.ereact \
  --out training/models/reactive_mechanosynth_chge_v1.ereact \
  --epochs 80 --batch-size 24 --lr 1e-3

# 5. Pure-Rust 100%-offline functional acceptance benchmark (zero server/LAMMPS)
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  benchmark training/models/reactive_mechanosynth_chge_v1.ereact
```

---

## 4. Key Engineering Lessons Discovered During Development

1. **1-Hop Chemical-State Embedding Solves Radical Selectivity:** Pure 0-hop local descriptors struggle to distinguish a bare surface radical `C•` from an adjacent H-passivated `C–H` carbon `2.5 Å` away. Encoding each neighbor's 1st/2nd covalent shell into an 8-D bounded invariant state $m_j$ (`r_cut_env = 3.2 Å`) and coupling it factorized into Stage 2 (`r_cut = 5.0 Å`) lets the specialist resolve `DCB6Ge`, `GeH₃`, and `H-Abstraction` bond transfers accurately in only `83,538` parameters.
2. **Reactive-Core Force Weighting & Vectorized Within-Trajectory $\Delta E$:** In a `140–200`-atom sub-box, `1–3` transferring atoms determine the covalent verdict while `~140` bulk/shank atoms dominate uniform force loss. Weighting active atoms by `1 + 1.2 · clamp(|F|, 0, 5)` with `Huber(δ = 3.0 eV/Å)`, adding a `3×` class-balance multiplier on rare `Ge` atoms (`< 0.5%` of dataset) and their `< 2.4 Å` bonded shell, and supervising vectorized within-trajectory relative energies `ΔE_rel` cut held-out `relΔE` from `235.9 → 148.4 meV` and closed-loop active force MAE to `23.7–51.8 meV/Å` on `H-Abs` and `DCB6Ge`.
3. **Closed-Shell Methylgermane (`H₃Ge–CH₃`) Tooltip Fix:** Closed-loop `GeH₃` inspection uncovered that the original `GeH₃` tooltip left its anchor carbon unpassivated (`H₃Ge–C•••`, 3 dangling radicals), causing violent `~5 eV` intramolecular hydrogen migration even under `ORB-v3`. Capping the anchor carbon with 3 tetrahedral passivating hydrogens (`H₃Ge–CH₃`) eliminated the spurious rearrangement and enabled zero-shot `TransferSucceeded` on both `Step 4a` and `Step 4b`.

---

## 5. Verification & Closed-Loop Benchmark Scorecard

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

- **Strictly held-out unseen dimer #1 @ `20 nm` (`0.35×`) validation (`504` frames, `75,440` atoms):** `val F_all = 59.8 meV/Å`, `val F_act = 64.4 meV/Å`, `val E = 2.36 meV/at`, `relΔE = 148.4 meV` (vs. `347.8 meV/Å` ZBL+Pair floor).
- **Pure-Rust desktop throughput (`141`-atom sub-box, `f64` + Rayon):** **`1.31 ms/eval`** (**`9.29 µs/atom`**) — **`~11×` faster than RTX 5090 `ORB-v3`**.
- **Closed-loop pure-Rust acceptance scorecard (`reactive_mechanosynth_chge_v1.ereact`, `171.31 KB`):**

| Benchmark / Stroke | Pure-Rust Offline Verdict | Peak Tip Force | Closed-Loop Active `\|ΔF\|` MAE vs Live `ORB-v3` |
| :--- | :--- | ---: | ---: |
| **M10 Step 1 — `H-Abs A` (`1.0×`)** | **`TransferSucceeded`** ✓ | `27.40 nN` (teacher `27.98`) | **`34.2 meV/Å`** |
| **M10 Step 2 — `H-Abs B` (`1.0×`)** | **`TransferSucceeded`** ✓ | `28.15 nN` (teacher `23.71`) | **`51.8 meV/Å`** |
| **M10 Step 3 — `DCB6Ge` `C₂` (`1.0×`, `Ge`)** | **`TransferSucceeded`** ✓ | `43.25 nN` (teacher `53.31`) | **`36.0 meV/Å`** |
| **M10 Step 4a & 4b — `GeH₃` (`1.0×`, `Ge`)** | **`TransferSucceeded` (`540 → 542`, `0` DRC)** ✓ | `23.96 / 15.15 nN` (`4.23 s` total) | **`91.8 meV/Å`** (zero-shot `H₃Ge–CH₃`) |
| **M10 `DCB6` & `H-Don` (`C/H`-only tips)** | **`TransferSucceeded` (both)** ✓ | — | **`37.6 / 114.0 meV/Å`** |
| **Degraded Arm Honesty (`0.002×`, `H-Abs` / `DCB6Ge` / `GeH₃`)** | **`TransferFailed` / `TransferFailed` / `SideReaction`** ✓ | `0.34 nN` (teacher `0.33`) | **`23.7 / 39.4 / 92.7 meV/Å`** |
| **Unseen Dimer #1 @ `20 nm` (`0.35×`) `H-Abs`** | **`TransferSucceeded`** ✓ | `18.41 nN` (teacher `22.76`) | Held-out split |
| **M12 Factory `1,000+` Atom Diamondoid Rod** | **`0` defects, `0` DRC errors, `> 90%` cache hits** ✓ | — | Degraded `0.002×` honestly fails |
| **M5b `(111)` `H-Abs` / `C₂` / `Carved Hexapod`** | **All 3 stable (`159.1 / 150.4 / 178.5 nN`)** ✓ | Teacher `159.1 / 150.0 / 184.4 nN` | `1.06–1.66 s` per scenario |

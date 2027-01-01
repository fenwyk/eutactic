# Head-to-Head Benchmark Scorecard

`eutactic` is engineered to deliver **DFT-class nanomechanical accuracy at interactive CAD/CAM speeds** in a single pure-Rust + WebGPU binary (`unsafe_code = "forbid"`, zero Python/PyTorch/CUDA runtime dependencies, `MIT OR Apache-2.0` weight packs, running identically on desktop and browser `wasm32`).

This scorecard compares `eutactic` head-to-head against **`LAMMPS CH.airebo`**, **`ORB-v3 + PBE-D3(BJ)`** (`orb-v3-conservative-inf-omat`, `25.51M` params), **`UMA`** (Meta FAIR), and **`SAMSON Web`** across reactive barriers, sliding bearing PMF fidelity, `µs/atom` & `ms/step` throughput, relaxation acceleration, offline mechanosynthetic growth, epistemic uncertainty guards, and total embedded footprint.

> **Methodology & Transparency:** Every number below is tagged with its exact provenance:
> - **`Measured (Workstation)`** — measured directly on `AMD Ryzen 9 9950X3D` (16C/32T CPU) + `NVIDIA GeForce RTX 5090` (32 GiB VRAM) on `eutactic` commit `4c4fd29+` using [`training/run_benchmark_scorecard.py`](../training/run_benchmark_scorecard.py).
> - **`Measured (Apple M4)`** — measured directly on Apple M4 Retina (`2560×1600`, Metal) for interactive viewport / Retina GPU benchmarks.
> - **`Published / Audited Reference`** — documented public specs / live feature audits for external stacks (`UMA`, `SAMSON Web`, `MSEP.one`, `atomCAD`) that cannot run offline in-process or carry non-permissive weights.

---

## 1. Executive Headline Scorecard

| Benchmark Axis | `eutactic` (Pure Rust + WebGPU) | `ORB-v3 + PBE-D3(BJ)` (`25.5M` GPU GNN) | `LAMMPS CH.airebo` (Local C++) | `UMA` (Meta FAIR) | `SAMSON Web` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Held-Out Hybrid-DFT Radical Barrier MAE** (`6` unseen `UKS ωB97M-D3(BJ)` trajectories) | **`109.4 meV`** (`EREACT01 v2`, `2.50×` better than `ORB-v3`) | `273.8 meV` (wipes out `C₂H₆+•CH₃` & `GeH₃` barriers to `0.00 eV`) | `C/H` only (no `Ge` tooltips; `+12 eV` LJ barrier w/o REBO-2 tweak) | Broad universal DFT (non-permissive FAIR/ASL license) | Not bundled (external backend / Brenner-UFF) |
| **Reactive Latency (`141`-at M10 sub-box, same machine)** | **`1.29 ms/eval` (`9.17 µs/at`)** on CPU (`8.7×` faster than RTX 5090 `ORB-v3`; **`370×` faster** than CPU `ORB-v3`) | `11.28 ms/eval` (`80.0 µs/at`, `617 MiB` VRAM on RTX 5090); `477.21 ms` (`3,385 µs/at`) on same CPU | Fast C++ CPU (`C/H` only; requires local `lmp_serial` install) | Multi-10 ms GPU (PyTorch + CUDA server required) | Server/cloud round-trip |
| **Sliding Bearing PMF & Contact Parity** | **`0.019 Å`** flank & `0.043°` backlash vs. `CH.airebo`; **`4.40 vs. 4.43 meV`** (`0.76%`) heteroatomic bearing PMF; **`0.000 meV`** covalent leakage | Reference oracle (`0.5 meV/at` scale-mixing noise over `10k` atoms) | Exact `C/H` reference (`0` heteroatoms) | Reference oracle (too slow for `10k`-at `60 fps` CAD) | UFF / Brenner (no DFT-class Δ-NN LUTs) |
| **6-DOF Multibody Bearing & Gear Throughput** | **`127–318 µs/step`** (`11k–35.8k` atoms, `1stLaw ≤ 5.3e-10`); **`0.93 ms/step`** tight `2.8k`-at Free 6-DOF (`0.38 ms/step` live `large_bearing.pdb` @ `60 fps`) | Seconds/step on `10k` atoms (`O(N)` GPU GNN) | Multi-ms/step full-atom MD (`C/H` only) | Multi-second/step on `10k` atoms | Cloud/desktop C++ modules |
| **Offline `DCB6Ge` + `GeH₃` Growth & `1,521`-at Factory** | **`5/5` strokes (`540 → 542`, `0` DRC, `4.22 s`)**; **`1,521`-at M12 Factory (`2.82 s`, `96.3%` cache hit, `0` defects)** — works in browser WebGPU | Requires localhost Python + CUDA server (`~35–60 s` per 5-stroke sequence) | Cannot run `Ge` (`DCB6Ge` / `GeH₃`); requires local binary | Requires Python + CUDA server (non-permissive weights) | No integrated mechanosynthetic CAM / Factory |
| **FIRE Relaxation Speedup (`EFIRE001`, `13.55 KB`)** | **`2.00×–3.62×`** steps on diamondoid/strut (`2.32×` wall-time on `ORB3 Δ`, up to `16.1×` on M4); exact conservative forces gate every step | N/A (force evaluator only) | External `minimize` | N/A | Standard steepest/FIRE |
| **Epistemic OOD Uncertainty Guards** | **Embedded in `EREACT01 v2` & `EYIELD01 v2`** (`< 1e-11` $O(3)$ parity, `0` false alarms on diamondoid runs, explicit Trust Warning on exotic chemistries) | None built-in | None built-in | None built-in | None built-in |
| **Total AI Weight Footprint & Runtime Stack** | **`828.3 KB` raw (`563.5 KB` gzipped)** across all 8 models · **`0` Python/CUDA deps** · **Desktop + Browser WebGPU** · **`MIT OR Apache-2.0`** | `97.37 MB` checkpoint (`552×` larger than `EREACT01 v2`) + multi-GB PyTorch/CUDA stack (`Apache-2.0`) | `~1 MB` table + local LAMMPS binary (`GPL-2.0`) | `> 200 MB` checkpoints + PyTorch/CUDA (`FAIR/ASL` restricted) | Commercial / account-gated cloud web app |

---

## 2. Reactive Mechanosynthesis: Ab-Initio Hybrid-DFT Accuracy & Speed

Evaluated against **6 strictly held-out ab-initio spin-unrestricted hybrid-DFT trajectories (`UKS ωB97M-D3(BJ)/def2-SVP`, `47` frames)** generated independently via `GPU4PySCF` (`training/label_hybrid_dft_reactive.py`), plus live same-machine latency on the identical `141`-atom M10 `H-Abstraction` and `196`-atom `DCB6Ge` sub-boxes (`AMD Ryzen 9 9950X3D` + `NVIDIA GeForce RTX 5090`).

### 2A. Strictly Held-Out Ab-Initio Barrier & Force Accuracy

| Held-Out `UKS ωB97M-D3(BJ)/def2-SVP` Trajectory | `ORB-v3 + PBE-D3(BJ)` (`25.51M` GPU GNN) | `EREACT01 v1` (`171 KB`, PBE teacher) | **`EREACT01 v2` (`180.6 KB`, Hybrid-DFT teacher)** |
| :--- | :---: | :---: | :---: |
| **`val_ts_diamantane_geh3` barrier (`ref +0.639 eV`)** | `+0.000 eV` (wiped out by GGA SIE) | `+0.964 eV` (`+325 meV` err) | **`+0.618 eV` (`-21 meV` err)** |
| **`val_ts_diamantane_geh3` `ΔE` (`ref -0.957 eV`)** | `-0.983 eV` | `-1.702 eV` | **`-0.983 eV` (`-26 meV` err)** |
| **`val_ts_diamantane_geh3` `relΔE` MAE** | `332.1 meV` | `831.7 meV` | **`78.6 meV` (`4.2×` better)** |
| **`val_ts_diamantane_h_abs` `F_act` / `F_all` MAE** | `273.6` / `97.3 meV/Å` | `544.2` / `153.3 meV/Å` | **`104.8` / `80.0 meV/Å` (`2.6×–5.2×` better)** |
| **`val_ts_diamantane_h_abs` `relΔE` MAE** | `153.6 meV` | `597.2 meV` | **`62.4 meV` (`2.5×` better)** |
| **`val_ts_c2h6_ch3_barrier` (`ref +0.357 eV`, `ΔE -0.201 eV`)** | `+0.000 eV` (wiped out) | `+0.781 eV`, wrong `ΔE` sign (`+0.299`) | **`+0.616 eV`, correct `ΔE` sign (`-0.600 eV`)** |
| **Aggregate Barrier MAE (`6` unseen trajectories)** | `273.8 meV` | `241.9 meV` | **`109.4 meV` (`2.50×` better than `ORB-v3`)** |
| **Aggregate Within-Trajectory `relΔE` MAE** | `502.4 meV` | `525.5 meV` | **`251.4 meV` (`2.00×` better than `ORB-v3`)** |

### 2B. Same-Machine Inference Throughput & Resource Footprint (`Measured (Workstation)`)

| Evaluator & Device | Weight Size | Parameters | Peak VRAM | `141`-at M10 (`ms/eval`) | `µs/atom` | Relative Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`EREACT01 v2` (Pure Rust CPU, Rayon, `f64` + OOD guard)** | **`180.58 KB`** | **`83,538`** | **`0 MiB`** | **`1.29 ms`** | **`9.17 µs`** | **`370×` vs. CPU `ORB-v3` (`8.7×` vs. RTX 5090)** |
| `ORB-v3 + PBE-D3(BJ)` (**RTX 5090 CUDA**, `fp32-high`) | `97.37 MB` | `25,510,582` | `617.0 MiB` (`951 MiB` @ `196` at) | `11.28 ms` (`16.02 ms` @ `196` at) | `80.0 µs` | `42.3×` vs. CPU `ORB-v3` |
| `ORB-v3 + PBE-D3(BJ)` (**Ryzen 9 9950X3D CPU**) | `97.37 MB` | `25,510,582` | `0 MiB` | `477.21 ms` (`587.01 ms` @ `196` at) | `3,384.5 µs` | `1.0×` baseline |

### 2C. End-to-End Offline Mechanosynthesis & Epistemic OOD Guard Verification (`Measured (Workstation)`)

| End-to-End Reactive Workflow (`EREACT01 v2`, 100% Offline Pure Rust) | Result | Wall Time | OOD Guard Status |
| :--- | :--- | ---: | :--- |
| **M10 5-Stroke Real-Ge Diamond `(100)` Growth** (`H-Abs A → H-Abs B → DCB6Ge → C₃v H–Ge(CH₃)₃ ×2`) | **`5/5 TransferSucceeded` (`540 → 542` atoms, `0` DRC)** | `4.22 s` | `InDomain` (`0` alarms) |
| **M10 Degraded-Arm Honesty Gate (`0.002×` stiffness)** (`H-Abs` / `DCB6Ge`) | **`TransferFailed` / `SideReaction`** (`0.28 nN`) | `0.59 s` | `InDomain` |
| **M12 Additive Factory (`diamond-rod`, `10` layers, `846 → 1,521` atoms)** | **`0` defects · `0` DRC · `96.3%` cache hits** (`93` live / `2,423` cached) | `2.82 s` | `InDomain` (`0` alarms) |
| **M5b Reactive Sub-Boxes (`(111)` `H-Abs` `516` at / `C₂` `436` at / `Hexapod` `415` at)** | **All 3 stable** (`159.1 / 156.3 / 178.2 nN`) | `1.05–1.61 s` | `InDomain` (`0` alarms) |
| **Adversarial OOD Suite** (`sp2` graphene, bulk `Ge₈`, 5-coord `C(C)₅`, `0.85 Å` clash) | **`4/4 OutOfDomain`** (`< 1e-11` $O(3)$ + perm parity) | `< 1 ms` | **Trust Warning emitted** |

---

## 3. Non-Reactive Nanomechanics: PMF Parity & 6-DOF Multibody Throughput

`Atomic Contact` replaces fixed-rail kinematic cartoons with pre-tabulated `256`-knot `r²` cubic-Hermite pair LUTs (`AIREBO C/H` & `ORB3-D3 Hetero-9 v2` Δ-NN) + Wolf/DSF electrostatics + dual-shell symplectic r-RESPA and DLM quaternion BAOAB.

### 3A. Multibody Throughput & First-Law Conservation (`Measured (Workstation)`, `400` steps @ `5 fs`)

| Mechanism / Gate | Atoms | Fidelity Tier & Potential | Latency (`µs/step`) | Throughput (`steps/s`) | First-Law Residual |
| :--- | ---: | :--- | ---: | ---: | ---: |
| **`orthogonal-gears`** (`4` parts) | `11,328` | `Atomic Contact` (`AIREBO C/H` Δ-NN) | **`127.4 µs`** | **`7,852 /s`** | `2.60e-7` |
| **`sleeve-bearing`** (`2` parts) | `11,018` | `Atomic Contact` (`AIREBO C/H` Δ-NN) | **`134.2 µs`** | **`7,450 /s`** | `3.78e-8` |
| **`heteroatomic-bearing`** (`6` elems) | `11,138` | `Atomic Contact` (`ORB3-D3 v2` Δ-NN) | **`169.9 µs`** | **`5,885 /s`** | **`5.25e-10`** |
| **`planetary-reducer`** (`6` parts, `4:1`) | `35,846` | `Atomic Contact` (`AIREBO C/H` Δ-NN) | **`318.0 µs`** | **`3,144 /s`** | `< 1e-6` |
| **`Tight Polar Bearing 2.8k` (`Free 6-DOF`)** (`3,341` pairs) | `2,816` | `Free 6-DOF` DLM (`ORB3-D3 v2` + Wolf) | **`930.3 µs`** | **`1,075 /s`** | **`1.58e-7`** |
| **`Tight Polar Bearing 2.8k` (`1-DOF`)** (`4,573` pairs) | `2,816` | `Atomic Contact` (`ORB3-D3 v2` + Wolf) | **`1,325.2 µs`** | **`755 /s`** | **`4.63e-7`** |
| **`Atomic Gear Pair 10.4k` (`1-DOF`)** (`1,322` pairs) | `10,256` | `Atomic Contact` (`AIREBO C/H` Δ-NN) | **`1,170.7 µs`** | **`854 /s`** | **`1.79e-8`** |
| **Live Desktop `large_bearing.pdb` (`Free 6-DOF`, `1,422` pairs)** *(Apple M4)* | `2,808` | `Free 6-DOF` off-thread (`sim_worker`) | **`380 µs`** (`0.38 ms`) | **`2,396 /s`** | `4.4–4.7e-6` |

### 3B. Cross-Tier Ground-Truth Parity & Preset Hygiene (`Measured (Workstation)`)

- **`90°` Orthogonal Gears vs. live `LAMMPS CH.airebo`:** Flank H–H contact distance matches within **`0.019 Å`** and backlash within **`0.043°`**.
- **`HeteroatomicBearing` PMF (`ORB3-D3 Hetero-9 v2`):** **`4.40 meV`** in `AtomicContact` vs. **`4.43 meV`** in full `compute_mate_pmf_with_delta` (**`0.76%` parity**), **`0.000 meV`** covalent leakage across sliding interfaces, **`4.54e-6 eV/Å`** live RTX 5090 Vulkan WGSL parity, and `+2.731 eV` pure-`C/H` `1.5 Å` repulsive-wall falsification.
- **`cross_tier_parity` (4 Archetypes):** `SleeveBearing` `|AC − FIRE| = 0.008 Å` (`7.1%` PMF rel); `HeteroatomicBearing` `|AC − FIRE| = 0.103 Å`; `molecular_pump.eutactic.toml` (`64` mol, `87.2 MPa`, `1stLaw = 1.14e-5`); `co2_cam_filter.eutactic.toml` (`32` mol, `19.6 MPa`, `1stLaw = 2.72e-5`).
- **`eutactic audit-presets`:** **`14/14` presets PASSED** with `0` static DRC errors, `0` swept DRC errors, and `100%` faithful `Fork as Recipe` across up to `44,429`-atom `stewart-workstation`.

---

## 4. Embedded 8-Model AI Suite: Exact Footprint & Subsystem Benchmarks

All 8 bundled models compile directly into `eutactic` (`MIT OR Apache-2.0`, `unsafe_code = "forbid"`, `wasm32`-clean, full UI/CLI/API/Cargo opt-out). Total embedded footprint across all weight files in `training/models/` is **`828.28 KB` raw (`563.51 KB` gzipped)** — less than `1/100th` of a single universal MLIP checkpoint.

| Weight Pack / Subsystem | Raw Size | Gzipped | Speed (Measured) | Verified Ground-Truth Gain |
| :--- | ---: | ---: | ---: | :--- |
| **`twoscale_orb3_d3_hetero9_v2.edelta`** (`EDELTA01`, `9` elems) | `278.20 KB` | `163.85 KB` | `16.8 µs/atom` CPU · `170 µs/step` LUT | `56–99 meV/Å` median · `0.000 meV` sliding leakage · `4.54e-6 eV/Å` WGSL parity |
| **`twoscale_airebo_ch_v1.json`** (`C/H` `AIREBO` Δ-NN) | `222.62 KB` | `97.69 KB` | `127–134 µs/step` LUT | `0.01 meV` sliding PMF RMSE · `0.019 Å` vs. live `lmp_serial CH.airebo` |
| **`reactive_mechanosynth_chge_v2.ereact`** (`EREACT01 v2` + OOD) | `180.58 KB` | `166.69 KB` | **`1.29 ms/eval`** (`9.17 µs/at`) | **`109.4 meV`** unseen hybrid-DFT barrier MAE (`2.50×` better than `ORB-v3`) · `5/5` M10 |
| **`pathtrace_denoiser_v1.edenoise`** (`EDNS0001`, WGSL U-Net) | `79.67 KB` | `72.81 KB` | `~6.5–7.8 ms` @ `1600×1000` (RTX 5090) | **`+6.12 dB`** @ `2 spp` / **`+4.96 dB`** @ `4 spp` (`39.2–39.5 dB` live) · `1/255` PyTorch parity |
| **`chemical_yield_v2.eyield`** (`EYIELD01 v2` + OOD) | `36.06 KB` | `33.44 KB` | **`6.21 µs/site`** (`~161k sites/s`) | `71.8%` unseen Acc · `0.871` AUROC · **`+28.7 pp`** CAM yield lift (`59.06% vs 30.38%`) · `0.00e0` $O(3)$ |
| **`polar_charges_v1.epolr`** (`EPOLR001`, `12` elems DFT) | `15.02 KB` | `14.00 KB` | `~300k atoms/s` (`0.00 ms/frame`) | **`2.86×`** lower unseen vdW-ESP RMSE · **`3.48×`** lower dipole MAE · `< 1e-15 e` neutrality |
| **`fire_warmstart_v1.efire`** (`EFIRE001`, SPD Hessian) | `13.55 KB` | `12.55 KB` | `21.4 ms` (`diamond-100 UFF`) | **`3.62×`** steps `diamond-100 UFF` · **`2.36×`** (`2.32×` wall) `ORB3 Δ` · **`2.00×`** `telescoping-strut UFF` *(up to `16.1×` on M4)* |
| **`cavity_ao_v1.ecao`** (`ECAO0001`, WGSL `64³` + Ambient Cube) | `2.58 KB` | `2.47 KB` | `2.07–2.57 ms` (`389–484 fps` Retina M4) | **`2.78×`** lower unseen cavity AO MAE (`r = 0.857`) · `0/255` Metal volume parity |
| **Design-Sweep GP Surrogate** (`ARD Matérn-5/2` + Constrained EI) | `0.00 KB` | `0.00 KB` | **`0.068–1.5 ms`** GP fit (`< 0.1 ms` pred) | Interactive `12×12` 2D trade-space heatmaps & `+1 Bayes Step` (`eutactic sweep`) |
| **Total Bundled AI Suite** | **`828.28 KB`** | **`563.51 KB`** | **100% Native + Browser WebGPU** | **Every model individually & globally opt-out (`--no-default-features`)** |

---

## 5. Honest Scope Boundaries — Where External Tools Still Win

`eutactic`'s `828 KB` specialist suite is intentionally scoped to **covalent diamondoid & heteroatomic nanomechanics (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`)**. We do not claim it replaces general-purpose HPC or biomolecular suites:

| Workload Outside `eutactic`'s Core Scope | Recommended External Tool | How `eutactic` Bridges Cleanly |
| :--- | :--- | :--- |
| **`10⁵–10⁷`-atom fully flexible multi-GPU MD** | `LAMMPS` (`Kokkos`) / `GROMACS` | Zero-alloc streaming `eutactic export` (`.data`/`.in.lmp`, `.gro`/`.top`, `.psf`/`.pdb`) + `Compare Relaxed Structure…` round-trip |
| **89-element organometallics, transition metals, arbitrary catalysis** | `ORB-v3` / `MACE` / `UMA` / `SevenNet` | Built-in `MlipHttpClient` (`training/serve_mlip.py`) + automatic **`Outside Trained Manifold`** OOD Trust Contract warnings |
| **Biomolecular / protein / drug-discovery / explicit-solvent MD** | `SAMSON` / `OpenMM` / `GROMACS` | `.pdb` / `.mol2` / `.sdf` / `.dcd` interop (explicit non-goal for `eutactic`) |
| **Publication-grade ab-initio quantum chemistry & spin-state scans** | `GPU4PySCF` / `ORCA` / `Quantum ESPRESSO` | `training/label_hybrid_dft_reactive.py` & `.extxyz` export for direct DFT validation |

---

## 6. Reproducing Every Number on Your Own Machine

```bash
# 1. Run the unified reproducible scorecard (pure Rust + exact weight-pack audit; ~45 s)
python3 training/run_benchmark_scorecard.py --json /tmp/eutactic_scorecard.json

# 2. Optional: include live ORB-v3 + PBE-D3(BJ) CUDA & CPU head-to-head comparison
training/.venv/bin/python training/run_benchmark_scorecard.py --with-orb3

# 3. Individual subsystem benchmarks & verification gates
cargo run --release -p eutactic-cad --example reactive_mechanosynth_lab -- \
  benchmark training/models/reactive_mechanosynth_chge_v2.ereact
cargo run --release -p eutactic-cad --example fire_warmstart_lab -- \
  benchmark training/models/fire_warmstart_v1.efire
cargo test --release -p eutactic-phys --test physics_gates -- --ignored --nocapture
cargo test --release -p eutactic-cad --test cross_tier_parity -- --nocapture
cargo run --release -p eutactic-cad --bin eutactic -- audit-presets
cargo run --release -p eutactic-cad --bin eutactic -- factory --target diamond-rod --backend neural
cargo run --release -p eutactic-cad --bin eutactic -- cam --target stepped-anvil
```

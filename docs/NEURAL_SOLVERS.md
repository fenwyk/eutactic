# Two-Scale Conservative Neural Δ-Solvers — Architecture & Training Guide

`eutactic` embeds compact, strictly local, conservative neural Δ-potentials directly in pure safe Rust (`unsafe_code = "forbid"`) and WebGPU compute shaders (`delta_compute.wgsl`), requiring **zero Python, PyTorch, MLX, or CUDA dependencies at runtime**.

This guide documents the mathematical architecture, teacher provenance and license hygiene, dataset generation, constrained fitting methodology, hard-won `v1 → v2` physics design lessons, and exact end-to-end commands so anyone can reproduce, audit, or train custom `.edelta` / `.json` weight packs for their own element palettes or DFT functionals.

> **Companion neural models (all opt-out):**
> - **Offline Reactive Mechanosynthesis Specialist** (`reactive_mechanosynth_chge_v2.ereact`, `180.58 KB` incl. embedded Spectral Mahalanobis OOD guard, topology-free `ZBL + 1-hop ACE-MLP` on `{C, H, Ge}` distilled from open-shell hybrid DFT `UKS ωB97M-D3(BJ)/def2-SVP` + Δ-distilled `ORB-v3` for offline & browser WebGPU `DCB6Ge`/`GeH₃`/`H-Abstraction` & M12 Factory): **[`REACTIVE_MECHANOSYNTH.md`](REACTIVE_MECHANOSYNTH.md)**.
> - **Environment-Aware Polar Surface Physics** (`polar_charges_v1.epolr`, `15.02 KB`, `PBE/def2-SVP` DFT-trained $O(3)$-invariant partial charges & 3D Surface Charge lens): **[`POLAR_CHARGES.md`](POLAR_CHARGES.md)**.
> - **Chemical Yield & Side-Reaction Risk Predictor** (`chemical_yield_v2.eyield`, `36.06 KB` incl. embedded Spectral Mahalanobis OOD guard, open-shell hybrid-DFT `UKS ωB97M-D3(BJ)` + `ORB-v3` advisory Atomic DFM chemical heatmaps & CAM build-order ranking): **[`CHEMICAL_YIELD.md`](CHEMICAL_YIELD.md)**.
> - **Neural FIRE Warm-Starter & Preconditioner** (`fire_warmstart_v1.efire`, `13.55 KB`, accelerating relaxation & sculpting without altering the conservative energy surface): **[`FIRE_WARMSTART.md`](FIRE_WARMSTART.md)**.
> - **WGSL Studio Path-Tracer Denoiser** (`pathtrace_denoiser_v1.edenoise`, `79.7 KB`, cleaning 4–16 spp GI stills & live path-traced viewport): **[`DENOISER.md`](DENOISER.md)**.
> - **Learned Multi-Bounce Cavity AO** (`cavity_ao_v1.ecao`, `2.58 KB`, live GPU `64³` crevice & contact shadows across `Simulate`/`Sculpt`/`MD`/`177k+` scenes): **[`CAVITY_AO.md`](CAVITY_AO.md)**.
> - **On-the-Fly Design-Sweep GP Surrogate & Bayesian Optimizer** (`0 KB` bundled, `< 5 ms` pure-Rust ARD Matérn-5/2 GP fit, instant `< 0.1 ms` 2D trade-space previews & Constrained Expected Improvement): **[`DESIGN_SWEEP_SURROGATE.md`](DESIGN_SWEEP_SURROGATE.md)**.
>
> **Turning off neural force-field weights:** Select **UFF Baseline** in the Workbench Inspector or under **Preferences (`⌘,`) → Neural Models**, omit `--delta-potential` on the CLI, or build `eutactic-phys` with `--no-default-features`.

---

## 1. Why Two-Scale Conservative Δ-Learning?

Classical nanomechanics CAD force fields (`UFF`, `MM3`) run interactively on `10,000+` atoms but miss covalent bond-order coupling by `700–2,600 meV/Å` and mispredict sliding barriers by `2–5×`. Conversely, universal foundation MLIPs (`MACE`, `ORB`, `UMA`) achieve DFT accuracy but require multi-GB GPU stacks and suffer from **scale-mixing noise**: even a `0.5 meV/atom` covalent error across a `10,000`-atom bearing creates `5,000 meV` of total energy noise, completely drowning out a `4–15 meV` superlubric sliding barrier.

`eutactic` resolves this with a **two-scale conservative Δ-potential** (`crates/eutactic-phys/src/delta_mlp.rs`) layered on top of an analytical `UFF` baseline:

$$E_{\text{total}} = E_{\text{UFF}} + \Delta E_{\text{intra}}(\mathbf{r};\, \text{part}_i = \text{part}_j) + \Delta E_{\text{inter\_pair}}(\mathbf{r};\, \text{part}_i \neq \text{part}_j) \;\big[+\; \Delta E_{\text{inter\_mb}}\big]$$

$$\mathbf{F}_k = -\frac{\partial E_{\text{total}}}{\partial \mathbf{r}_k}$$

### Core Invariants
1. **Strictly conservative forces ($\mathbf{F} = -\nabla E$):** Analytical forces match central finite differences to `< 1e-7 eV/Å` in Rust `f64` and preserve $E(3)$ invariance/equivariance and Newton's 3rd Law to `< 1e-12`, ensuring NVE energy conservation, path-independent PMF barriers, and reliable FIRE minimization.
2. **Exact `0.000 meV` covalent leakage across sliding interfaces:** The intra-part covalent ACE-MLP filters neighbors strictly to `part_id[j] == part_id[i]`, so rigid part motion contributes identically `0.000000 meV` covalent noise while the dedicated inter-part channel resolves `meV`-scale sliding barriers cleanly.
3. **Cross-tier Hamiltonian parity:** The same `inter_pair` table powers `AtomicContactEngine` (`r²`-indexed cubic-Hermite LUTs at `60–120 fps`), full-atom CPU `compute_mate_pmf_with_delta` / `evaluate_forces_with_two_scale_delta`, and the WebGPU `delta_compute.wgsl` compute shader (`<= 6` storage buffers, fitting inside WebGPU's default `8`-buffer limit).

---

## 2. Model Architecture & Runtime Format

### Stage A — Inter-Part Radial Pair Residual (`InterPartPairPotential`)
Evaluated strictly across distinct rigid subassemblies (`part_id[i] != part_id[j]`):

$$\Delta E_{\text{inter\_pair}} = \sum_{\substack{i < j \\ \text{part}_i \neq \text{part}_j}} \sum_{k=0}^{K-1} w_{p(s_i, s_j),\, k}\, \exp\!\left(-\frac{(r_{ij} - \mu_k)^2}{\sigma^2}\right) f_c(r_{ij};\, r_{\text{cut}})$$

where $f_c(r; r_{\text{cut}}) = 1 - 10x^3 + 15x^4 - 6x^5$ ($x = r / r_{\text{cut}}$) is a $C^2$-smooth quintic cutoff envelope and $p(s_i, s_j)$ indexes the $P = S(S+1)/2$ unordered species pairs.

### Stage B — Intra-Part Covalent Cartesian ACE-MLP (`DeltaAceMlpPotential`)
Evaluated strictly within each part (`part_id[j] == part_id[i]`) using strictly local $E(3)$-invariant $L = 0, 1, 2$ Cartesian atomic-density projections (scalar density $A^{(0)}$, vector density $A^{(1)}$, and traceless symmetric quadrupole density $A^{(2)}$):

- Descriptor dimension: $D = S\, b_0 + P\, b_1 + P\, b_2$ (must satisfy $D \le \text{MAX\_DESC} = 384$ and $S\, b_{1,2} \le 48$ in `delta_compute.wgsl`).
- Per-species standardization (`(G - mean) * inv_std`, with `std >= 0.05` floor and zeroed inactive columns so unseen species pairs never excite untrained weights) feeding a per-species 2-hidden-layer `tanh` MLP (`D → H → H → 1`).
- Trained via **exact two-stage adjoint contraction** (`38×` lower VRAM than dense edge Jacobians), matching `delta_mlp.rs` and `delta_compute.wgsl` to `< 1e-5 eV/Å`.

### Stage C — Optional Zero-Anchored Inter-Part Many-Body ACE-MLP
`TwoScaleDeltaPotential` also supports `inter_manybody: Option<DeltaAceMlpPotential>` evaluated with `MLP(G) - MLP(0)` across `part_id[j] != part_id[i]` so separated parts contribute identically `0.0 eV`. Both training scripts evaluate Stage C automatically and only keep it when it genuinely improves **both** validation force and interaction energy on clean non-singular frames; on both bundled packs, clean Stage-A `inter_pair` generalized better and stayed faster (`inter_manybody = None`).

### Compact `EDELTA01` Binary Weight Format (`.edelta`)
`TwoScaleDeltaPotential::{from_file, from_bytes, from_edelta_bytes, to_edelta_bytes}` supports both UTF-8 JSON and a zero-dependency binary `EDELTA01` container (`8`-byte magic + `u32` JSON header length + compact header + little-endian tensor payload). Storing MLP weight matrices (`w1`, `w2`, `w_out`) in IEEE-754 `f16` while keeping biases, feature standardization, and `inter_pair` weights in `f32` shrinks 9-element packs **`~11×`** (`2.3 MB` JSON → **`278.2 KB`** `.edelta`, `~145 KB` gzipped) with `< 0.1 meV/Å` accuracy delta.

---

## 3. Bundled Weight Packs & Teacher License Hygiene

| Pack | File | Species ($S$) | Layout & Size | Teacher & Provenance | Default Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`AIREBO C/H v1`** | `training/models/twoscale_airebo_ch_v1.json` | `C, H` (`2`) | `intra` `r_cut=3.2 Å, D=56, H=48` + `inter_pair` `r_cut=10.5 Å, K=24` (`10,346` params, `40.4 KB f32` / `222 KB` JSON) | Live `LAMMPS` `CH.airebo` minus `eutactic` `UFF` (`MIT OR Apache-2.0` freshly trained weights; `CH.airebo` is not redistributed) | `AutoDelta` for pure `C/H` assemblies; `--delta-potential bundled` |
| **`ORB3-D3 Hetero-9 v2`** | `training/models/twoscale_orb3_d3_hetero9_v2.edelta` | `C, H, Si, Ge, N, O, F, S, Cl` (`9`) | `intra` `r_cut=4.2 Å, D=252, H=48` + `inter_pair` `r_cut=6.5 Å, K=12` (`131,445` params, **`278.2 KB`** `.edelta`) | **`orb-v3-conservative-inf-omat`** (`Apache-2.0`, trained on `CC-BY-4.0` OMat24) + analytical **PBE-D3(BJ)** (`AlchemiDFTD3` / `nvalchemiops`) minus `eutactic` `UFF` | `AutoDelta` for heteroatomic assemblies; `--delta-potential bundled-dft` |

### Teacher License Hygiene
Before distilling a new teacher into weights published under `MIT OR Apache-2.0`:
- **Permissive OSS teachers:** `orb-v3-conservative-inf-omat` (`Apache-2.0` / `CC-BY-4.0` OMat24), `MACE-MP-0` (`MIT`), analytical `PBE-D3(BJ)` (`AlchemiDFTD3`), or self-generated DFT labels (`CC-BY-4.0`/`MIT`).
- **Avoid for permissive redistribution:** Checkpoints carrying non-commercial Academic Software Licenses (e.g., `MACE-OMAT-0`, `MACE-OFF23`, `MACE-MH-1`) or custom restrictive licenses (e.g., Meta `UMA` FAIR license) must not be distilled into `MIT OR Apache-2.0` bundled weights.
- **Why 9 elements (not 12) for the bundled pack:** Cartesian ACE scales quadratically ($D = S b_0 + \frac{S(S+1)}{2}(b_1 + b_2)$). Nine elements (`C, H, Si, Ge, N, O, F, S, Cl`) cover 100% of built-in presets and recipes at `D = 252 <= MAX_DESC (384)` (`278.2 KB`). Larger `12+`-element packs (`+P, Al, B`) or heavy reactive specialists (`> 500 KB`) should introduce learned species-channel compression or ship externally via GitHub Releases with a SHA-256 checksum rather than embedding in crates.

---

## 4. Reproducing the 9-Element `ORB-v3 + PBE-D3(BJ)` `v2` Pack (CUDA)

### Prerequisites
- NVIDIA GPU with CUDA (verified on RTX 5090, `32 GB` VRAM, ~`8–9 min` end-to-end).
- Python 3.12 virtual environment at `training/.venv` with `torch` (CUDA), `scipy`, `numpy`, `ase`, `orb-models >= 0.7`, and `nvalchemiops` (for `AlchemiDFTD3`).
- Rust toolchain (`1.96+`). Note: generated datasets live under `training/data_dft/` (gitignored; keep bulky JSON datasets out of git).

### Step 1 — Export DRC-Clean `v2` Templates (Rust)
Builds 83 `0`-DRC-error templates spanning all 9 elements: 20 single-part bulk/CNT/slab crystals, 7 two-part sliding slabs, 3 curved strained-shell bearing slices (`bearing_slice_cnosh`, `bearing_slice_sif`, `bearing_slice_ch`), 3 strictly held-out unseen test assemblies (`heldout_cyl_cnt`, `heldout_hetero_bearing`, `heldout_cl_cnt`), plus 50 closed-shell radial dimer sweeps (45 element pairs + 5 non-H-bonding functional probes):

```bash
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  export-v2-templates training/data_dft/templates_9elem_v2
```

### Step 2 — Label Frames with `orb-v3-conservative-inf-omat + PBE-D3(BJ)` (CUDA)
Runs teacher BFGS relaxation (`eq_teacher`), 300 K and 600 K Langevin MD, symmetric elastic-strain/curvature probes (preventing MLIP stiffness softening), 20-step sliding PMFs, 2D slip + thermal contact grids, and short-range `wall_push` compression sweeps with exact isolated `A`/`B` energies and forces (`~2–5 min` on RTX 5090; `--resume` skips already-labeled templates):

```bash
training/.venv/bin/python training/label_orb3_d3.py \
  --templates training/data_dft/templates_9elem_v2 \
  --out training/data_dft/teacher_frames_9elem_v2 \
  --device cuda --precision float32-high --resume
```

### Step 3 — Attach Exact Rust `UFF` & Wolf/DSF Baselines
Re-infers per-part covalent bonds on teacher-relaxed `eq_teacher` (avoiding fixed-topology `160 eV/Å` spikes on reconstructed surfaces) and evaluates `eutactic-phys`'s exact `f64` UFF forces/energies plus isolated far-shifted `A`/`B` baselines and Gasteiger Wolf/DSF diagnostics (`~0.6 s` for `433,171` atom environments):

```bash
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  attach-uff \
  training/data_dft/templates_9elem_v2 \
  training/data_dft/teacher_frames_9elem_v2 \
  training/data_dft/dataset_9elem_v2
```

### Step 4 — Train `twoscale_orb3_d3_hetero9_v2.edelta` (CUDA)
First verify the analytical adjoint gradients against finite differences, then run Stage A (physically-constrained convex `inter_pair`), Stage B (intra-part covalent ACE-MLP, `H=48`, `450` epochs, cosine LR, Huber loss, `2×` curvature upweighting, UFF `|F| > 25 eV/Å` singularity masking), and automatic Stage C gating (`~6 min` on RTX 5090):

```bash
training/.venv/bin/python training/train_two_scale_cuda.py --self-test

training/.venv/bin/python training/train_two_scale_cuda.py \
  --data training/data_dft/dataset_9elem_v2 \
  --out training/models/twoscale_orb3_d3_hetero9_v2.edelta \
  --intra-hidden 48 --intra-epochs 450 \
  --batch-size 24 --lr 4e-3 --workers 16 \
  --no-inter-manybody --version-tag v2
```

*(Omit `--no-inter-manybody` to also benchmark Stage C `inter_manybody`; `train_two_scale_cuda.py` automatically rejects Stage C unless it improves both validation force and energy on non-singular frames. Pass `--include-dimers` only if you explicitly want to experiment with gas-phase dimer sweeps—see Section 6 below.)*

---

## 5. Reproducing the `C/H` `AIREBO` Pack (LAMMPS + Apple Silicon MLX)

For pure hydrocarbon (`C, H`) diamondoids and CNTs, `neural_delta_lab` generates `300–600 K` live `LAMMPS` `CH.airebo` MD trajectories, elastic strains, and isolated two-part sliding PMFs (`~99k` environments in `~8 s`), and `train_two_scale_delta.py` trains the `40.4 KB` pack in `< 2 min` on Apple Silicon MLX:

```bash
# 1. Generate paired UFF + live LAMMPS CH.airebo dataset
#    (override EUTACTIC_LAMMPS_BIN / EUTACTIC_AIREBO_PATH if not on Homebrew macOS)
cargo run --release -p eutactic-cad --example neural_delta_lab -- \
  generate training/data/airebo_ch

# 2. Train Stage A (inter_pair) + Stage B (intra ACE-MLP) on MLX
python3 training/train_two_scale_delta.py \
  --data training/data/airebo_ch \
  --out training/models/twoscale_airebo_ch_v1.json \
  --hidden 48 --epochs 320 --batch-size 16 --lr 5e-3

# 3. Verify pure-Rust f64 accuracy & PMF parity
cargo run --release -p eutactic-cad --example neural_delta_lab -- \
  eval-two-scale training/data/airebo_ch training/models/twoscale_airebo_ch_v1.json
```

---

## 6. Key Physics Lessons & Design Decisions (`v1 → v2`)

Training `v1` and auditing it against real `11k`-atom 3D bearings exposed five subtle failure modes that are now solved structurally in `train_two_scale_cuda.py`:

1. **Thin-slab long-range tail amplification (`10.5 Å` → `6.5 Å`):**
   Training slabs are ~`3.6 Å` thick, so `6.5–10.5 Å` pairs are sparse during training. In `v1`, `r_cut = 10.5 Å` allowed `-0.1 to -0.5 meV` tail biases that multiplied across hundreds of thousands of bulk-to-bulk pairs in a `20 Å`-thick `11,138`-atom 3D bearing into **`-44.7 eV`** total energy drift and **`87 meV`** fake rotational corrugation (and forced `AtomicContactEngine` off its fast surface+1-hop path). Matching `inter_pair` `r_cut = 6.5 Å` identically to `LJ_CUTOFF_ANGSTROM` / `ATOMIC_CONTACT_CUTOFF_A` eliminates bulk tail blowup and keeps `AtomicContactEngine` fast.
2. **Nyquist RBF sawtooth elimination (`24` overcomplete knots → `12` well-conditioned knots + `D¹`/`D²` smoothness):**
   Packing 24 Gaussians into `[1.80, 6.20] Å` (`σ / Δr = 1.58`) produced an ill-conditioned Gram matrix whose weights alternated `+40 / -25 / +28 / -15 meV`, injecting artificial force ripples into incommensurate superlubric bearings. Switching to **12 knots on `[1.80, 6.20] Å` (`Δr = 0.40 Å`, `σ = 0.45 Å`)** with `D¹` (removing `D²`'s linear extrapolation nullspace) and `D²` curvature smoothness matched to `A^T A` (`reg = (500, 5000, 25000)`) produces smooth, oscillation-free pair curves.
3. **Single-well intermolecular convexity (augmented-Lagrangian `L-BFGS-B`):**
   Unconstrained linear ridge fits over 45 species pairs from slab geometries suffer severe collinearity (`v1` produced `C–H: -32.9 meV @ 2.64 Å`, `O–C: -44.4 meV @ 4.25 Å`, and `SleeveBearing 1.5 Å` wall `-6.97 eV`). Stage A now projects the ridge solution onto exact intermolecular physics across all 45 pairs:
   - **Crisp Pauli repulsive wall:** $U_{\text{tot}}(r) \ge 0.80\, U_{\text{UFF}}(r)$ for $r \le 0.90\, r_\sigma$ and $\mathrm{d}U_{\text{tot}}/\mathrm{d}r \le 0$ for $r \le 0.92\, r_\sigma$ (prevents radial wall softening/bouncing in unconstrained 6-DOF bearings).
   - **Polarizability-scaled D3(BJ) vdW well floor:** $U_{\text{tot}}(r) \ge -\min(18.5,\; 1.5\,\varepsilon_{\text{UFF}} + 0.5)\text{ meV}$ (prevents low-polarizability pairs like `C–O`, `F–F`, `H–F` from collapsing into `-18.5 meV` sticky wells).
   - **Strict monotonic London $1/r^6$ tail:** $U_{\text{tot}}(r) \le 0$, $\mathrm{d}U_{\text{tot}}/\mathrm{d}r \ge 0$, and $U_{\text{tot}}(r) \ge \max(-18.5\text{ meV},\; 1.8\, U_{\text{UFF}}(r) - 0.6\text{ meV}\,(r_\sigma / r)^6)$ for $r \ge 1.16\, r_\sigma$ (forbids collinear `+30 meV` / `-18 meV` compensating humps).
4. **UFF `1/r¹²` singularity filtering & gas-phase OMat24 OOD offsets:**
   At deep atomic overlap (`r < 2.2 Å`), UFF's `1/r¹²` LJ wall spikes to `+10–28 eV` while DFT sits at `+0.5–2.4 eV`, so extreme overlap frames (`|F_uff| > 25 eV/Å` in Stage B, `|ΔF_int| > 0.80 eV/Å` in Stages A/C) are masked rather than allowed to distort smooth equilibrium weights. Similarly, tiny isolated 6–10 atom gas-phase dimers (`H₂O`, `CCl₄`, `CH₄`) exhibit `15–100 meV` out-of-distribution offsets under `orb-v3-conservative-inf-omat` (which was trained on solid-state OMat24 crystals), so `v2` trains exclusively on `100–250`-atom solid-state slabs, crystals, CNTs, and curved bearing slices (`--include-dimers` remains opt-in for experiments).
5. **Direct `UFF + Δ` vs. Wolf/DSF subtraction:**
   Controlled ablation comparing direct `UFF + Δ` against Gasteiger Wolf/DSF-subtracted `inter_pair` showed direct `UFF + Δ` matching or beating Wolf-subtracted accuracy on held-out `heldout_hetero_bearing` and `heldout_cyl_cnt` while preserving **exact Hamiltonian parity** across `AtomicContactEngine`, full-atom CPU FIRE/PMF, and `delta_compute.wgsl` without modifying WGSL shaders (`UffWolf` remains selectable as an explicit contact mode and fallback for `P, Al, B`).

---

## 7. Mandatory Verification & Falsification Gates

Every newly trained weight pack **must** pass all six gates before being bundled or promoted:

```bash
# 1. Pure-Rust f64 accuracy & PMF evaluation on all 30 benchmark templates (incl. 3 unseen test sets)
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  eval-two-scale training/data_dft/dataset_9elem \
  training/models/twoscale_orb3_d3_hetero9_v2.edelta

# 2. All-9-element repulsive-wall & vdW well-depth guards + .edelta round-trip + live GPU WGSL parity
cargo test -p eutactic-phys --features gpu -- \
  auto_delta_pair_tables_preserve_physical_repulsive_walls_and_vdw_wells \
  pair_force_table_matches_central_differences_below_1e6_across_all_species \
  edelta_binary_roundtrip_and_bundled_dft_hetero_load \
  gpu_heteroatomic_9_species_delta_matches_cpu_f64_oracle --nocapture

# 3. Pure-C/H SleeveBearing 1.5 Å radial repulsive-wall falsification + heteroatomic-bearing PMF / 1-DOF / Free 6-DOF
cargo test -p eutactic-cad -- \
  orb3_v2_passes_sleeve_bearing_repulsive_wall_falsification \
  heteroatomic_bearing --nocapture

# 4. Feature-gate hygiene (--no-default-features), clippy, wasm32, and all 14 presets
cargo test -p eutactic-phys --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
cargo check --target wasm32-unknown-unknown -p eutactic-app
cargo run --release -p eutactic-cad --bin eutactic -- audit-presets
```

### Verified `v2` Scorecard (`twoscale_orb3_d3_hetero9_v2.edelta`)
- **Pack size & speed:** `278.2 KB` `.edelta` (`131,445` params), **`16.84 µs/atom`** (`59 atoms/ms`) single-threaded pure-Rust `f64`.
- **Live RTX 5090 Vulkan WGSL 9-species parity:** `max |ΔF| = 4.544e-6 eV/Å`, `|ΔE_tot| = 1.706e-6 eV`.
- **Physical falsification:** `0` well/wall violations across all 45 pairs; `SleeveBearing` `1.5 Å` radial wall = **`+2.731 eV`** (vs. `UFF +2.030 eV`, `AIREBO +1.687 eV`, `v1 -6.97 eV`); `sleeve-bearing` PMF = `9.9 meV` (`0.38 kT @ 300 K`).
- **Superlubric `heteroatomic-bearing`:** `4.43 meV` full-atom PMF / `4.40 meV` `AtomicContact` (**`0.76%`** parity, `101×` lower than `v1`'s `448.72 meV`), passing 1-DOF (`1×` & `0.5×`) and unconstrained Free 6-DOF spin.
- **Unseen held-out force/PMF accuracy (`UFF → v2` vs. `ORB-v3 + PBE-D3(BJ)`):**
  - `heldout_cyl_cnt`: median `|ΔF|` `1,086 → 170 meV/Å` (`6.4×`), PMF RMSE `12.45 → 10.59 meV`.
  - `heldout_cl_cnt`: median `|ΔF|` `1,079 → 269 meV/Å` (`4.0×`), PMF RMSE `15.47 → 9.22 meV`.
  - `heldout_hetero_bearing`: median `|ΔF|` `1,261 → 539 meV/Å` (`2.3×`), PMF RMSE `25.61 → 15.10 meV`.

---

## 8. Using Custom Weight Packs

Any `.edelta` or `.json` pack produced by `train_two_scale_cuda.py` or `train_two_scale_delta.py` (schema v1, `D <= 384`, `S * b1 <= 48`) drops directly into `eutactic` without recompiling:

- **CLI:** `--delta-potential /path/to/my_pack.edelta` (works across `relax`, `md`, `pmf`, `stiffness`, `calibrate-steric`, and `machine`).
- **Workbench UI:** Select **Load Weights…** in the Inspector **Force model** picker or drag-and-drop a `.edelta` / `.json` file directly onto the 3D viewport.
- **Convert JSON → compact `.edelta`:**
  ```bash
  training/.venv/bin/python training/train_two_scale_cuda.py \
    --pack-json path/to/weights.json --out path/to/weights.edelta
  ```

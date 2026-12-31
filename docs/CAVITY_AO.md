# Learned Multi-Bounce Cavity Ambient Occlusion (WGSL) — Architecture & Training Guide

`eutactic` embeds a compact (`2.58 KB` `ECAO0001` mixed `f16`/`f32`, `1,089` parameters), WebGPU-native **Learned Multi-Bounce Cavity Ambient Occlusion** pipeline directly inside `eutactic-app` (`crates/eutactic-app/src/cavity_ao.rs`, `cavity_ao_grid.wgsl`, and `impostors.wgsl`), requiring **zero Python, PyTorch, MLX, or CUDA dependencies at runtime** and **zero optional WebGPU extensions** (`unsafe_code = "forbid"`, `wasm32`-clean, `<= 3` storage buffers per compute pass).

Unlike the legacy static CPU `5.6 Å` cavity-AO bake (`<= 150k` atoms, frozen during playback and disabled completely above `150k` atoms), Live GPU Neural Cavity AO updates a live `64³` multi-scale 3D atom-occupancy volume directly on the GPU (`< 0.5 ms`) and evaluates a `2.58 KB` directional neural shader per fragment—delivering **live moving contact shadows** across `Simulate`, `Sculpt`, `300 K MD`, `Factory`, active cutaway planes, and `177k–1M+` atom assemblies at `60–120 fps` with zero CPU re-bake stall.

---

## 1. How to Turn It Off (Full Opt-Out Control)

Every neural model in `eutactic` can be turned completely off by the user across every surface:

| Surface | How to Disable or Switch | Behavior When Off / Classic |
| :--- | :--- | :--- |
| **Preferences (`⌘,`)** | Under `VIEWPORT & GIZMOS`, set **Cavity shading (AO)** to **Classic CPU** or **Off** | Persisted across sessions in `preferences.json` / browser `localStorage` |
| **Menu Bar (`View`)** | `View → Cavity Shading (AO) → Classic Static CPU AO` or `Off (Unoccluded)` | Immediate live switch in the 3D viewport |
| **Command Palette (`⌘K`)** | Run **Cycle Cavity Shading Mode (Live GPU Neural / Classic CPU / Off)** | Instant 1-keypress A/B comparison |
| **Headless CLI (`eutactic-app`)** | Pass `--no-cavity-ao` (Classic CPU) or `--cavity-ao off` (`--cavity-ao-weights <path.ecao>` for custom packs) | Applies cleanly to `--interactive` and `--studio` headless stills & videos |
| **Rust API** | Set `ViewportSettings { cavity_ao: CavityAoMode::ClassicCpu, .. }` or `CavityAoMode::Off` | Dispatches directly to static CPU AO or unoccluded `ao = 1.0` |
| **Cargo Build** | `--no-default-features` (omit `bundled-cavity-ao`) | Excludes the embedded `.ecao` bytes from the binary and defaults to `ClassicCpu` |

---

## 2. Why Live GPU Multi-Scale Neural Cavity AO?

The legacy CPU bake (`compute_baked_cavity_ao_and_interior` in `renderer.rs`) had four structural ceilings:
1. **Frozen during motion:** Recomputing a CPU spatial hash every frame drops frame rate, so baked AO stayed glued to rest coordinates—moving gear teeth, sliding pistons, descending Factory tooltips, and deforming Sculpt patches never cast live contact shadows onto each other.
2. **Edit stalls:** Every `Draw`, `Box`, `Relax`, or topology edit re-ran the `5.6 Å` CPU neighbor loop.
3. **Hard `150,000`-atom cutoff:** Above `150k` atoms (such as the full-scale `177k` Stewart Workstation), CPU AO shut off entirely (`ao = 1.0`), flattening large machines.
4. **Short-sighted isotropic heuristic:** Looking only `5.6 Å` away (~3 atoms) produced a single per-atom scalar with poor correlation (`r = 0.105`, MAE `0.293`) against real multi-bounce cavity illumination inside `15–30 Å` bores and overhangs.

`eutactic` resolves all four in two pure-WebGPU stages:

### Stage 1 — Live `64³` Multi-Scale 3D Occupancy Volume (`cavity_ao_grid.wgsl`)
Whenever atom buffers, live `part_transforms`, active cutaway planes, or working-fluid positions change (and skipped automatically during pure camera orbits), five lightweight Core WebGPU compute passes rebuild a single `64³` `Rgba8Unorm` 3D texture (`1.0 MB` VRAM, universally hardware-trilinear-filterable with zero extensions):
1. **`cs_clear_grid`:** Zeroes the `64³` `atomic<u32>` fixed-point grid (`1.0 MB`).
2. **`cs_splat_atoms`:** Reads live `atoms` + `part_transforms` directly on the GPU, respects active cutaway planes (`cut_housing_only` & `cut_exempt` identically to `vs_atom`), and trilinearly splats physical fractional sphere volume $m = \frac{4}{3}\pi r^3 / h^3$ so packing density stays scale-invariant from `2 nm` seeds (`h = 0.85 Å`) to `25 nm` workstations (`h ≈ 4.6 Å`).
3. **`cs_blur_x`, `cs_blur_y`, `cs_blur_z`:** Converts raw occupancy via smooth saturation $d_0 = 1 - e^{-1.6\,\text{occ}}$ and runs separable 1D Gaussian filters packing **4 spatial scales** directly into `RGBA`:
   - **`R` (`σ = 0` extra blur):** fine contact creases (`~2–3 Å`).
   - **`G` (`σ = 1.5` voxels, 7-tap):** gear-tooth valleys and small pockets (`~5–7 Å`).
   - **`B` (`σ = 3.2` voxels, 13-tap):** bearing bores and flange corners (`~12–16 Å`).
   - **`A` (`σ = 6.0` voxels, 13-tap stride-2):** whole-machine cavities and platform overhangs (`~24–35 Å`).
   - The outer 1-voxel border shell is explicitly zeroed so hardware `ClampToEdge` always returns exact `0.0` (open space) outside the bounding cube.

### Stage 2 — Compact Directional Neural Shader (`impostors.wgsl`)
For each visible atom (and covalent bond) fragment at world hit $(\mathbf{p}_w, \hat{\mathbf{n}}_w)$ with atom center $\mathbf{c}_w$ and radius $r$, `eval_neural_cavity_ao` performs **4 hardware trilinear `textureSampleLevel` taps** (zero extra storage buffers):
- `v0 = sample(c_w)` → `(R₀, G₀, B₀, A₀)` (local center packing)
- `v1 = sample(p_w + n_w · max(1.15 r, 0.85 h))` → `(R₁, G₁, B₁, A₁)` (near directional crevice)
- `v2 = sample(p_w + n_w · max(2.40 r, 2.20 h))` → `(R₂, G₂, B₂, A₂)` (mid directional bore/pocket)
- `v3 = sample(p_w + n_w · max(5.00 r, 5.20 h))` → `(G₃, B₃, A₃)` (far directional overhang)
- `s_rh = clamp(r / h, 0, 2.5) · 0.4` (purely dimensionless radius-to-voxel ratio distinguishing `Space-Filling`, `Ball & Stick`, and `Covalent Lattice`)

These **16 strictly dimensionless, $O(3)$-invariant features** feed a **`16 → 32 → 16 → 1` `LeakyReLU(0.1)` MLP** (`1,089` parameters) packed into a single `4,400`-byte uniform buffer (`@group(1) @binding(4)`), outputting multi-bounce sky visibility $\text{ao} \in [0.10, 1.0]$ via sigmoid.

---

## 3. Compact `ECAO0001` Binary Format (`.ecao`)

`CavityAoWeights::{from_file, from_ecao_bytes, to_ecao_bytes}` implements a zero-dependency binary container (`8`-byte `ECAO0001` magic + `u32` little-endian JSON header length + JSON metadata header + little-endian IEEE-754 `f16` weight matrices + `f32` biases):
- **Bundled pack:** `training/models/cavity_ao_v1.ecao` — **`2,638` bytes (`2.58 KB`)** raw (`1,089` params, `MIT OR Apache-2.0`, `< 2e-3` `f16` quantization delta vs. `f32`).
- **Strictly neutral-albedo ground truth:** Trained against exact 3-bounce diffuse hemispherical sky visibility (`128` golden-ratio stratified rays/point, uniform ceramic albedo `ρ = 0.52`), ensuring **zero CPK element color bleeding** across `Elements`, `Strain`, `Clearance`, and `DFM` lenses.

---

## 4. Reproducing `cavity_ao_v1.ecao` (Self-Supervised, Apple Silicon MLX)

Zero external datasets or checkpoints are needed — ground truth is ray-traced directly from `eutactic`'s own built-in presets (`~6 s` dataset generation + `~17 s` Apple Silicon MLX training on M4):

```bash
# 1. Generate 78,000 train (15 scenes) + 16,000 strictly held-out val (4 unseen scenes) exact 3-bounce RT samples (~6 s)
cargo run --release -p eutactic-app --example cavity_ao_lab -- \
  generate training/data_cavity_ao

# 2. Train on Apple Silicon MLX with f16 QAT and export 2.58 KB ECAO0001 pack (~17 s on M4)
python3 training/train_cavity_ao.py \
  --data training/data_cavity_ao/dataset.bin \
  --out training/models/cavity_ao_v1.ecao \
  --epochs 180 --batch-size 512 --lr 6e-3

# 3. Benchmark head-to-head vs. legacy static CPU AO on strictly unseen presets
cargo run --release -p eutactic-app --example cavity_ao_lab -- \
  benchmark training/models/cavity_ao_v1.ecao
```

---

## 5. Key Engineering Lesson Discovered During Training

- **Scale-feature leakage (`log2(h)` → dimensionless invariance):** Including absolute voxel size `log2(h)` in feature slot 14 let the 1,089-parameter MLP memorize each training preset's bounding box as an implicit preset ID—peaking at epoch 1 (`val MAE = 0.105`) and degrading to `0.152` by epoch 20 on larger unseen assemblies (`planetary-reducer` `h = 3.5 Å`, `stewart-arm` `h = 4.5 Å`). Replacing `log2(h)` with the far mid-scale density tap `v3.y` (making all 16 features **100% dimensionless**) and adding `2.0–2.2×` coarse-grid scale augmentation during training eliminated overfitting completely, dropping strictly held-out unseen MAE from `0.152 → 0.078` (`r = 0.924`).

---

## 6. Verified Scorecard & Live GPU Parity Gates

### Strictly Held-Out Unseen Preset Benchmark (`cavity_ao_lab benchmark`, `16,000` unseen points vs. exact 3-bounce RT)

| Strictly Held-Out Preset | Classic CPU AO (`5.6 Å`) | **Neural GPU AO (`2.58 KB`)** | MAE Reduction |
| :--- | :---: | :---: | ---: |
| `planetary-reducer` (`23k`, vdW) | `0.268` (`r = 0.207`) | **`0.078` (`r = 0.927`)** | **`3.45×`** |
| `planetary-reducer` (cutaway Z) | `0.229` (`r = 0.248`) | **`0.074` (`r = 0.927`)** | **`3.09×`** |
| `stewart-arm` (`32k` hexapod) | `0.272` (`r = 0.196`) | **`0.089` (`r = 0.918`)** | **`3.05×`** |
| `involute-gear` (`Ball & Stick`) | `0.403` (`r = 0.466`) | **`0.071` (`r = 0.927`)** | **`5.67×`** |
| **Overall (`16,000` unseen samples)** | **`0.2931` (`r = 0.105`)** | **`0.0781` (`r = 0.924`)** | **`3.75×` lower MAE** |

*(Above `150k` atoms—e.g. the `177k` full-scale Stewart Workstation—Classic CPU AO shuts off completely to `1.0` while Live GPU Neural Cavity AO runs interactively at full speed.)*

### Live Hardware Verification & Test Commands
- **Live Apple M4 Metal `64³` multi-scale volume GPU↔CPU parity:** **`max_diff = 0/255`** across all `1,048,576` `RGBA8` texel channels (`gpu_cavity_ao_volume_matches_cpu_reference_on_real_device`).
- **Strict Core WebGPU `naga` validation:** Both `cavity_ao_grid.wgsl` and `impostors.wgsl` validate with `Capabilities::empty()`.

```bash
# 1. Strict Core WebGPU naga validation, ECAO0001 codec, bundled sanity & live GPU 64^3 parity
cargo test -p eutactic-app --lib -- cavity_ao wgsl_impostor_shader --nocapture

# 2. Opt-out Cargo feature hygiene (--no-default-features excludes embedded .ecao bytes)
cargo test -p eutactic-app --no-default-features --lib cavity_ao

# 3. Copy hygiene, workspace clippy, and browser WebGPU wasm32 check
cargo test -p eutactic-app --test copy_hygiene
cargo clippy --workspace --all-targets -- -D warnings
cargo check --target wasm32-unknown-unknown -p eutactic-app
```

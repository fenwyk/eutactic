# Real-Time WGSL Studio Path-Tracer Denoiser — Architecture & Training Guide

`eutactic` embeds a compact (`79.7 KB` `.edenoise`), WebGPU-native neural path-tracer denoiser directly inside `eutactic-app` (`unsafe_code = "forbid"`, `wasm32`-clean, zero Python/PyTorch/CUDA runtime dependencies, zero WebGPU `shader-f16` extension required).

This guide documents the demodulated log-irradiance formulation, analytical G-buffer extraction, compact 3-scale U-Net architecture, `EDNS0001` binary weight format, self-supervised multi-preset dataset generation and `f16` quantization-aware training, PyTorch↔WGSL GPU parity verification, live interactive path-traced viewport architecture, and explicit opt-out controls. *(For fast real-time `60–120 fps` impostor crevice and moving contact shadows, see **[`CAVITY_AO.md`](CAVITY_AO.md)**.)*

---

## 1. Why a Demodulated G-Buffer-Guided WGSL U-Net?

Unbiased multi-bounce Monte Carlo path tracing (`pathtracer.wgsl`) renders soft area-light shadows, dielectric clearcoat inter-reflections, and optical-bench contact shadows cleanly at `48–64 spp` (`~0.65–1.0 s` at `1600×1000` on Apple M4), which kept GI restricted to offline `F9` stills and made multi-frame turntables slow.

Denoising raw linear RGB directly fails on atomistic CAD scenes for two structural reasons:
1. **High-contrast CPK element jumps:** Adjacent atoms jump from dark graphite carbon (`albedo ≈ 0.05` linear) to white hydrogen (`0.83`), crimson oxygen, cobalt nitrogen, emerald fluorine, and gold sulfur. Filtering radiance directly blurs element colors together into muddy halos.
2. **Dark vs. light optical-bench dynamic range:** On Lattice Dark, the optical-bench contact shadow lives at linear radiance `0.002–0.008` (which ACES Filmic + sRGB lifts to clearly visible `0.04–0.11`), whereas specular highlights sit at `1.0–4.0`. Training in raw linear HDR ignores dark bench shadow grain by `1000×`.

`eutactic` resolves both by combining **analytical primary G-buffers** (emitted at zero extra ray-tracing cost on primary sphere/bond/floor hits in `pathtracer.wgsl`), **demodulated log-irradiance residual prediction**, **exact sky bypass**, and **sRGB perceptual+gradient supervision**:

$$\mathbf{a}_{\text{denom}} = \max\!\bigl(\mathbf{a},\; \mathrm{mix}(10^{-4},\; 0.04,\; m_{\text{surf}})\bigr)$$

$$\mathbf{z}_{\text{in}} = \ln\!\left(1 + \frac{\max(\mathbf{L}_{\text{noisy}},\, 0)}{\mathbf{a}_{\text{denom}}}\right), \qquad \mathbf{z}_{\text{out}} = \mathrm{clamp}\!\bigl(\mathbf{z}_{\text{in}} + \Delta\mathbf{z}_{\text{NN}},\, 0,\, 6\bigr)$$

$$\mathbf{L}_{\text{denoised}} = \begin{cases} \mathbf{L}_{\text{noisy}} & \text{if } m_{\text{surf}} \le 10^{-4} \text{ and } d_{\text{rel}} \le 10^{-4} \text{ (pure sky)} \\ \mathbf{a}_{\text{denom}} \cdot \bigl(\exp(\mathbf{z}_{\text{out}}) - 1\bigr) & \text{otherwise} \end{cases}$$

Key physical properties:
- **Exact floor shadow invariance across dark and light themes:** On the optical bench floor, `pathtracer.wgsl` records `albedo = bg_sky` (the exact unshadowed backdrop radiance), so $\mathbf{L}_{\text{noisy}} / \mathbf{a}_{\text{denom}}$ is literally the dimensionless contact-shadow factor $\in [0.26, 1.0]$ on both Lattice Dark and Lattice Light.
- **Zero CPK color bleeding:** Dividing out primary linear albedo lets the U-Net smooth multi-bounce irradiance and soft penumbras across heterogeneous elements while reconstructing razor-sharp per-atom CPK boundaries.
- **Exact pure-sky bypass:** Background sky pixels (`eval_studio_sky(rd, true)`) carry zero Monte Carlo noise and bypass the network bit-for-bit.
- **Noise-level conditioning (`1 / sqrt(spp)`):** Passing $1 / \sqrt{\text{spp}}$ as channel 15 allows a single `79.7 KB` checkpoint to denoise `1, 2, 4, 8, 16, 32 spp` smoothly and converge to an exact identity (`67.57 dB`, SSIM `1.0000`) at `512 spp`.

---

## 2. Model Architecture & `EDNS0001` Binary Pack

### 16-Channel Per-Pixel Input (`cs_extract_features`)
All 16 channels are derived per pixel from the accumulated path-tracer buffers (`accum`, `gbuf_albedo`, `gbuf_normal`):
- `0..3`: $\ln(1 + \max(\mathbf{L}_{\text{noisy}}, 0))$ (compressed linear HDR)
- `3..6`: $\mathbf{z}_{\text{in}} = \ln(1 + \max(\mathbf{L}_{\text{noisy}}, 0) / \mathbf{a}_{\text{denom}})$ (demodulated log-irradiance)
- `6..9`: $\mathrm{sRGB}(\mathrm{clamp}(\mathbf{a}, 0, 1))$ (exact noise-free primary albedo)
- `9..12`: Camera-space primary surface normal $(n_x, n_y, n_z) \in [-1, 1]^3$ (invariant to 360° camera orbit)
- `12`: $\ln(1 + t / d_{\text{cam}})$ (scale-invariant relative depth, identical from 1 nm seeds to 25 nm machines)
- `13`: Atom/bond primary hit fraction $m_{\text{surf}} \in [0, 1]$
- `14`: Optical-bench floor hit fraction $m_{\text{floor}} = \mathrm{clamp}(\|\mathbf{n}_{\text{cam}}\| - m_{\text{surf}}, 0, 1)$
- `15`: $1 / \sqrt{\max(\text{spp}, 1)}$

### 3-Scale Compact U-Net (`C0 = 16, C1 = 24, C2 = 32`)
All channel widths are multiples of 4 for `vec4` vectorized `f16` dot products via core WGSL `pack2x16float` / `unpack2x16float` (zero `shader-f16` WebGPU extension required; every compute pass uses `<= 7` storage buffers, fitting inside WebGPU's default 8-buffer limit):

| Stage | Resolution | Layer | Channels | Kernel / Dilation | Params |
| :--- | :--- | :--- | :--- | :--- | ---: |
| Encoder 0 | `1×` (`w, h`) | `enc0a`, `enc0b` | `16 → 16 → 16` | `3×3`, dil `1` | `4,640` |
| Downsample 1 | `1/2×` (`⌈w/2⌉, ⌈h/2⌉`) | `cs_downsample2x` | `16` | `2×2` clamp-to-edge box | `0` |
| Encoder 1 | `1/2×` | `enc1a`, `enc1b` | `16 → 24 → 24` | `3×3`, dil `1` | `8,688` |
| Downsample 2 | `1/4×` (`⌈w1/2⌉, ⌈h1/2⌉`) | `cs_downsample2x` | `24` | `2×2` clamp-to-edge box | `0` |
| Bottleneck | `1/4×` | `bot2a`, `bot2b` | `24 → 32 → 32` | `3×3`, dil `1`, then dil `2` | `16,192` |
| Decoder 1 | `1/2×` | `up1_fuse` + `dec1` | `(32+24) → 24 → 24` | bilinear + `1×1`, then `3×3` | `6,576` |
| Decoder 0 | `1×` | `up0_fuse` + `dec0` | `(24+16) → 16 → 16` | bilinear + `1×1`, then `3×3` | `2,976` |
| Output Head | `1×` | `head` (`cs_head_tonemap`) | `16 → 3` | `1×1` linear + ACES Filmic | `51` |
| **Total** | | **11 conv layers** | | **Effective RF ≈ `56×56` px** | **`39,123`** |

- Activation: `LeakyReLU(0.1)` with clamp-to-edge (`replicate`) convolution borders and exact PyTorch `align_corners=False` bilinear upsampling for arbitrary even or odd viewport dimensions.
- **Container (`EDNS0001`):** `8`-byte magic (`EDNS0001`) + `u32` JSON metadata header length + UTF-8 JSON header (architecture, SPDX `MIT OR Apache-2.0` license, layer offsets, training provenance) + packed little-endian `f16` conv weights (`[out_c, ky, kx, in_c]`) + `f32` biases.
- **Bundled pack:** `training/models/pathtrace_denoiser_v1.edenoise` — **`81,585` bytes (`79.7 KB`)** raw (`~55 KB` gzipped), self-supervised exclusively from `eutactic`'s own WGSL path tracer (`MIT OR Apache-2.0`, zero external checkpoints or assets).

---

## 3. Reproducing Training (RTX 5090 / CUDA)

### Step 1 — Generate Self-Supervised Multi-Preset Dataset (GPU)
Renders `154` diverse training scenes (`512×320`) across 11 presets and `24` strictly held-out test scenes (`800×500`) across 3 unseen presets (`planetary-reducer`, `stewart-arm`, `involute-gear`), covering Lattice Dark & Light, Space-Filling / Ball & Stick / Covalent Lattice, cross-section cutaways, macro-to-wide camera framing, floor on/off, and diagnostic lenses. Each view records 5 statistically disjoint low-spp chunks (`1, 1, 2, 4, 8 spp` combined on-the-fly for exact `1–16 spp` inputs) plus an independent `512 spp` reference (`54.3 s` on RTX 5090):

```bash
cargo run --release -p eutactic-app --example denoise_dataset_lab -- \
  --out training/data_denoise \
  --train-size 512 320 --val-size 800 500 \
  --train-views 14 --val-views 8 --ref-spp 512
```

### Step 2 — Train & Export `.edenoise` with `f16` QAT (CUDA)
Trains for `250` epochs (`30,000` steps of `24 × 256×256` crops with horizontal-flip normal augmentation, AdamW cosine LR `3e-3 → 2e-5`, sRGB L1 + `0.25·(1 − SSIM)` + `0.35·∇L1` + `0.15·log-HDR L1`, and straight-through `f16` weight+activation QAT for the final 22% of epochs; `12m32s` on RTX 5090) and exports both `.edenoise` and an odd-dimension (`131×87`) PyTorch↔WGSL parity fixture:

```bash
training/.venv/bin/python training/train_pathtrace_denoiser_cuda.py \
  --data training/data_denoise \
  --out training/models/pathtrace_denoiser_v1.edenoise \
  --parity-fixture training/data_denoise/parity_fixture_v1.bin \
  --epochs 250 --steps-per-epoch 120 --batch-size 24 --crop-size 256 --lr 3e-3
```

---

## 4. Verified Scorecard & Parity Gates

### Strictly Held-Out Generalization (`3` Unseen Presets × `8` Views = `24` Scenes @ `800×500`, `f16` QAT)

| Input `spp` | Raw PSNR → Denoised PSNR | Gain | Raw SSIM → Denoised SSIM | Raw L1 → Denoised L1 | Effective Equivalent |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`2 spp`** | `27.30 → 33.42 dB` | **`+6.12 dB`** | `0.9326 → 0.9844` | `0.0128 → 0.0057` | Near raw `8 spp` (`34.20 dB`), exceeds `8 spp` SSIM (`0.9774`) |
| **`4 spp`** | `30.94 → 35.90 dB` | **`+4.96 dB`** | `0.9607 → 0.9906` | `0.0086 → 0.0044` | Exceeds raw `16 spp` SSIM (`0.9875`) |
| **`8 spp`** | `34.20 → 37.86 dB` | **`+3.66 dB`** | `0.9774 → 0.9937` | `0.0060 → 0.0035` | Exceeds raw `16 spp` PSNR (`37.43 dB`) |
| **`16 spp`** | `37.43 → 39.82 dB` | **`+2.40 dB`** | `0.9875 → 0.9958` | `0.0042 → 0.0029` | `~64 spp` raw equivalent |
| **`512 spp` (id)** | `100.00 → 67.57 dB` | — | `1.0000 → 1.0000` | `0.0000 → 0.0001` | Near-exact identity |

### Live RTX 5090 Vulkan WGSL Parity & `1600×1000` Throughput
- **PyTorch `f16` ↔ live RTX 5090 Vulkan WGSL parity (`131×87` odd dimensions, `4 spp`):** **`max_diff = 1/255`**, **`mean_diff = 0.0057/255`** (`99.4%` of RGBA8 channels bit-identical).
- **Full-resolution `1600×1000` (`4 spp` vs. `64 spp` raw reference, `0.00%` highlight clipping):**
  - `heteroatomic-bearing` cutaway (`11,138` atoms): **`34.57 → 39.18 dB` (`+4.61 dB`)**, L1 `0.00446 → 0.00238`, **`30.9 ms`** total (`24.4 ms` raw → **`6.5 ms`** denoiser pass).
  - Strictly held-out `planetary-reducer` (`23,867` atoms): **`35.11 → 39.47 dB` (`+4.36 dB`)**, **`28.9 ms`** end-to-end (`21.1 ms` raw → **`7.8 ms`** denoiser pass).
  - Strictly held-out light Ball & Stick `stewart-arm` (`32,798` atoms): **`34.2 ms`** end-to-end.

### Mandatory Verification Commands
```bash
# 1. Strict WebGPU naga validation, EDNS0001 codec, live PyTorch<->WGSL parity, sky bypass & live texture stream
cargo test -p eutactic-app --lib pathtracer -- --nocapture

# 2. Opt-out build hygiene (--no-default-features excludes embedded weights completely)
cargo test -p eutactic-app --no-default-features --lib pathtracer

# 3. Headless UI layout, clippy, and browser WebGPU wasm32 check
cargo test -p eutactic-app --features headless --lib track3_studio_shadows_and_capture_modal_lay_out_cleanly
cargo clippy --workspace --all-targets -- -D warnings
cargo check --target wasm32-unknown-unknown -p eutactic-app
```

---

## 5. Live Interactive Path-Traced Viewport & Explicit Opt-Out Controls

When **Path Trace** is toggled on in the top-right viewport overlay chip (or `View → Live Path-Traced Viewport (WGSL GI)` / `⌘K`):
- While orbiting, scrolling, dragging, or running live simulations/MD/Factory animations, `eutactic` renders at full `60–120 fps` using analytical impostors.
- After `~90 ms` of stillness, `StudioPathTracer::step_live_to_texture` traces `4 spp`, runs the 14-pass WGSL denoiser, and copies sRGB `RGBA8` pixels directly into the `foreign_viewport` texture (`copy_buffer_to_texture`, zero CPU readback), progressively refining up to `16 spp` (`64 spp` when denoiser is off) before dropping back to `0%` idle GPU.

### Turning the Neural Denoiser Completely Off (Opt-Out Everywhere)
Every surface allows switching to raw unbiased Monte Carlo output with zero neural post-processing:
- **Workbench UI:** Toggle **Neural WGSL denoiser (opt-out for raw Monte Carlo)** in **Studio Still & Video Capture (`F9`)**, **Preferences (`⌘,`) → Neural Models → Viewport & Rendering**, **`View → Neural Path-Trace Denoiser`**, or **`⌘K` → `Toggle Neural Path-Trace Denoiser`**.
- **Headless CLI (`eutactic-app`):** Pass `--no-denoise` for raw Monte Carlo (or `--denoise` / `--denoiser-weights <path.edenoise>` for custom packs).
- **Rust API:** Set `PathTraceConfig { denoiser: DenoiserMode::Off, .. }` or `ViewportSettings { pathtrace_denoiser: DenoiserMode::Off, .. }`.
- **Cargo Feature:** Build with `cargo build -p eutactic-app --no-default-features` to omit the embedded `79.7 KB` `.edenoise` weight pack from the binary entirely.

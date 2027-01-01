# `training/` — Neural Δ-Solver Training & Local MLIP Server

This directory holds the reproducible Python training scripts, bundled weight packs, and local GPU MLIP HTTP server for `eutactic` (`MIT OR Apache-2.0`).

For the full mathematical architecture, teacher license hygiene, `v1 → v2` physics design decisions, and verification gates, see **[`docs/NEURAL_SOLVERS.md`](../docs/NEURAL_SOLVERS.md)**, **[`docs/REACTIVE_MECHANOSYNTH.md`](../docs/REACTIVE_MECHANOSYNTH.md)**, **[`docs/CHEMICAL_YIELD.md`](../docs/CHEMICAL_YIELD.md)**, **[`docs/FIRE_WARMSTART.md`](../docs/FIRE_WARMSTART.md)**, **[`docs/POLAR_CHARGES.md`](../docs/POLAR_CHARGES.md)**, **[`docs/DENOISER.md`](../docs/DENOISER.md)**, **[`docs/CAVITY_AO.md`](../docs/CAVITY_AO.md)**, and **[`docs/MLIP_ADAPTER.md`](../docs/MLIP_ADAPTER.md)**.

## Contents

| Path | Role |
| :--- | :--- |
| `models/twoscale_airebo_ch_v1.json` | Bundled `C/H` `AIREBO − UFF` two-scale Δ-potential (`40.4 KB f32`, `0.01 meV` sliding PMF RMSE) |
| `models/twoscale_orb3_d3_hetero9_v2.edelta` | Bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) `ORB-v3 + PBE-D3(BJ) − UFF` `v2` pack (`278.2 KB` mixed `f16`/`f32`, `r_cut = 6.5 Å` single-well `inter_pair`, `4.54e-6 eV/Å` WGSL parity) |
| `models/reactive_mechanosynth_chge_v1.ereact` | Bundled offline `{C, H, Ge}` topology-free `ZBL + 1-hop ACE-MLP` reactive mechanosynthesis specialist (`171.31 KB` mixed `f16`/`f32` `EREACT01`, `83,538` params, `59.8 meV/Å` unseen val MAE, `1.31 ms/eval` pure Rust, live offline & `wasm32` `DCB6Ge`/`GeH₃`/`H-Abs` & M12 Factory; see [`docs/REACTIVE_MECHANOSYNTH.md`](../docs/REACTIVE_MECHANOSYNTH.md)) |
| `train_reactive_mechanosynth_cuda.py` | CUDA `f16` QAT + DAgger trainer & `EREACT01` packer for `ReactiveAcePotential` (paired with `crates/eutactic-cad/examples/reactive_mechanosynth_lab.rs`) |
| `models/chemical_yield_v1.eyield` | Bundled advisory $O(3)$-invariant Chemical Yield & Side-Reaction Risk DFM/CAM predictor (`33.05 KB` mixed `f16`/`f32` `EYIELD01`, `16,262` params, `MIT OR Apache-2.0`, `76.9%` unseen val Acc / `0.886` `AUROC(ok)` / `6.69 nN` `r = 0.948` force MAE, `6.8–10.2 µs/site`, `0.00e0` $O(3)$ parity; see [`docs/CHEMICAL_YIELD.md`](../docs/CHEMICAL_YIELD.md)) |
| `train_chemical_yield_cuda.py` | CUDA `f16` QAT multi-task trainer & `EYIELD01` packer with validation temperature scaling (paired with `crates/eutactic-cad/examples/yield_dataset_lab.rs`) |
| `models/pathtrace_denoiser_v1.edenoise` | Bundled WebGPU Core 3-scale U-Net path-tracer denoiser (`79.7 KB` `f16` `EDNS0001`, `39,123` params, `35.90 dB` / SSIM `0.9906` at `4 spp` on strictly held-out scenes, `1/255` PyTorch↔WGSL parity; see [`docs/DENOISER.md`](../docs/DENOISER.md)) |
| `train_pathtrace_denoiser_cuda.py` | CUDA QAT trainer & `EDNS0001` packer for the compact WebGPU studio path-tracer denoiser (paired with `crates/eutactic-app/examples/denoise_dataset_lab.rs`) |
| `models/cavity_ao_v1.ecao` | Bundled WebGPU Core multi-bounce cavity AO MLP (`2.58 KB` `f16` `ECAO0001`, `1,089` params, `3.75×` lower MAE / `r = 0.924` on unseen presets vs. classic CPU AO, `0/255` Metal GPU parity; see [`docs/CAVITY_AO.md`](../docs/CAVITY_AO.md)) |
| `train_cavity_ao.py` | Apple Silicon MLX `f16` QAT trainer & `ECAO0001` packer for Live GPU Multi-Bounce Cavity AO (paired with `crates/eutactic-app/examples/cavity_ao_lab.rs`) |
| `models/fire_warmstart_v1.efire` | Bundled $O(3)$-equivariant SPD Hessian-Laplacian neural FIRE warm-starter & preconditioner (`13.55 KB` mixed `f16`/`f32`, `6,342` params, `MIT OR Apache-2.0`, toggleable off across UI/CLI/API) |
| `train_fire_warmstart.py` | Apple Silicon MLX super-graph trainer for `FireWarmStartModel` (paired with `crates/eutactic-cad/examples/fire_warmstart_lab.rs`) |
| `models/polar_charges_v1.epolr` | Bundled $O(3)$-invariant PBE/def2-SVP DFT neural partial-charge predictor (`15.02 KB` mixed `f16`/`f32`, `7,241` params, `MIT OR Apache-2.0`, `2.86×` lower unseen vdW-ESP RMSE & `3.48×` lower dipole MAE vs. Gasteiger; see [`docs/POLAR_CHARGES.md`](../docs/POLAR_CHARGES.md)) |
| `generate_polar_dft_dataset.py` | Parallel ab-initio PySCF `RKS-DF PBE/def2-SVP` ground-truth dataset generator (`233` 12-element clusters: exact vdW-ESP, dipoles, Hirshfeld, & HRESP charges) |
| `train_polar_charges.py` | Apple Silicon MLX `f16` QAT trainer & `EPOLR001` packer for `PolarChargeModel` (paired with `crates/eutactic-phys/examples/polar_charges_lab.rs`) |
| `label_orb3_d3.py` | CUDA teacher labeler (`orb-v3-conservative-inf-omat` Apache-2.0 + `AlchemiDFTD3` PBE-D3(BJ)) generating 300/600 K MD, elastic curvature probes, sliding PMFs, `wall_push` sweeps, and dimer sweeps |
| `train_two_scale_cuda.py` | CUDA trainer for multi-element `TwoScaleDeltaPotential` packs: physically-constrained single-well Stage-A `inter_pair` (`L-BFGS-B`), exact two-stage adjoint Stage-B `intra` ACE-MLP, Stage-C gating, and `EDELTA01` binary packer |
| `train_two_scale_delta.py` | Apple Silicon MLX trainer for the `C/H` `AIREBO` two-scale pack (paired with `crates/eutactic-cad/examples/neural_delta_lab.rs`) |
| `train_delta_ace.py` | Early single-scale MLX ACE-MLP prototype (kept for reference; superseded by two-scale `train_two_scale_*.py`) |
| `serve_mlip.py` | Ready-to-run localhost HTTP/1.1 `ORB-v3 + PBE-D3(BJ)` server for M5b/M10/M12 reactive sub-box simulations |
| `requirements.txt` | Reproducible Python dependency pins for CUDA trainers, MLX trainers, ORB-v3 labeling, and localhost MLIP serving |

## Quick Start: Retrain the 9-Element `v2` Pack (CUDA)

```bash
# 1. Export 83 DRC-clean v2 templates
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  export-v2-templates training/data_dft/templates_9elem_v2

# 2. Label with orb-v3-conservative-inf-omat + PBE-D3(BJ) on CUDA
training/.venv/bin/python training/label_orb3_d3.py \
  --templates training/data_dft/templates_9elem_v2 \
  --out training/data_dft/teacher_frames_9elem_v2 --resume

# 3. Attach exact Rust UFF + Wolf/DSF baselines
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  attach-uff \
  training/data_dft/templates_9elem_v2 \
  training/data_dft/teacher_frames_9elem_v2 \
  training/data_dft/dataset_9elem_v2

# 4. Self-test gradients & train v2 .edelta pack
training/.venv/bin/python training/train_two_scale_cuda.py --self-test
training/.venv/bin/python training/train_two_scale_cuda.py \
  --data training/data_dft/dataset_9elem_v2 \
  --out training/models/twoscale_orb3_d3_hetero9_v2.edelta \
  --intra-hidden 48 --intra-epochs 450 --batch-size 24 --lr 4e-3 \
  --no-inter-manybody --version-tag v2

# 5. Evaluate in pure Rust f64 & run physical/WGSL verification gates
cargo run --release -p eutactic-cad --example dft_delta_lab -- \
  eval-two-scale training/data_dft/dataset_9elem \
  training/models/twoscale_orb3_d3_hetero9_v2.edelta
```

Generated datasets under `training/data/`, `training/data_dft/`, `training/data_denoise/`, and `training/data_yield/` are gitignored and never committed.

## Quick Start: Retrain the WGSL Path-Tracer Denoiser (CUDA)

```bash
# 1. Render 154 train (512x320) + 24 strictly held-out (800x500) multi-spp scenes on GPU
cargo run --release -p eutactic-app --example denoise_dataset_lab -- \
  --out training/data_denoise --ref-spp 512

# 2. Train 3-scale f16 QAT U-Net denoiser & export .edenoise + parity fixture
training/.venv/bin/python training/train_pathtrace_denoiser_cuda.py \
  --data training/data_denoise \
  --out training/models/pathtrace_denoiser_v1.edenoise \
  --parity-fixture training/data_denoise/parity_fixture_v1.bin

# 3. Verify live WGSL PyTorch parity, sky bypass & opt-out builds
cargo test -p eutactic-app --lib pathtracer -- --nocapture
cargo test -p eutactic-app --no-default-features --lib pathtracer
```

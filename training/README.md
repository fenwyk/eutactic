# `training/` — Neural Δ-Solver Training & Local MLIP Server

This directory holds the reproducible Python training scripts, bundled weight packs, and local GPU MLIP HTTP server for `eutactic` (`MIT OR Apache-2.0`).

For the full mathematical architecture, teacher license hygiene, `v1 → v2` physics design decisions, and verification gates, see **[`docs/NEURAL_SOLVERS.md`](../docs/NEURAL_SOLVERS.md)**, **[`docs/FIRE_WARMSTART.md`](../docs/FIRE_WARMSTART.md)**, and **[`docs/MLIP_ADAPTER.md`](../docs/MLIP_ADAPTER.md)**.

## Contents

| Path | Role |
| :--- | :--- |
| `models/twoscale_airebo_ch_v1.json` | Bundled `C/H` `AIREBO − UFF` two-scale Δ-potential (`40.4 KB f32`, `0.01 meV` sliding PMF RMSE) |
| `models/twoscale_orb3_d3_hetero9_v2.edelta` | Bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) `ORB-v3 + PBE-D3(BJ) − UFF` `v2` pack (`278.2 KB` mixed `f16`/`f32`, `r_cut = 6.5 Å` single-well `inter_pair`, `4.54e-6 eV/Å` WGSL parity) |
| `models/fire_warmstart_v1.efire` | Bundled $O(3)$-equivariant SPD Hessian-Laplacian neural FIRE warm-starter & preconditioner (`13.55 KB` mixed `f16`/`f32`, `6,342` params, `MIT OR Apache-2.0`, toggleable off across UI/CLI/API) |
| `train_fire_warmstart.py` | Apple Silicon MLX super-graph trainer for `FireWarmStartModel` (paired with `crates/eutactic-cad/examples/fire_warmstart_lab.rs`) |
| `label_orb3_d3.py` | CUDA teacher labeler (`orb-v3-conservative-inf-omat` Apache-2.0 + `AlchemiDFTD3` PBE-D3(BJ)) generating 300/600 K MD, elastic curvature probes, sliding PMFs, `wall_push` sweeps, and dimer sweeps |
| `train_two_scale_cuda.py` | CUDA trainer for multi-element `TwoScaleDeltaPotential` packs: physically-constrained single-well Stage-A `inter_pair` (`L-BFGS-B`), exact two-stage adjoint Stage-B `intra` ACE-MLP, Stage-C gating, and `EDELTA01` binary packer |
| `train_two_scale_delta.py` | Apple Silicon MLX trainer for the `C/H` `AIREBO` two-scale pack (paired with `crates/eutactic-cad/examples/neural_delta_lab.rs`) |
| `train_delta_ace.py` | Early single-scale MLX ACE-MLP prototype (kept for reference; superseded by two-scale `train_two_scale_*.py`) |
| `serve_mlip.py` | Ready-to-run localhost HTTP/1.1 `ORB-v3 + PBE-D3(BJ)` server for M5b/M10/M12 reactive sub-box simulations |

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

Generated datasets under `training/data/` and `training/data_dft/` are gitignored and never committed.

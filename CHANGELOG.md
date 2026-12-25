# Changelog

All notable changes to `eutactic` will be documented in this file.

## [Unreleased]

### Added
- **M1 4-Crate Rust Workspace** (`edition = "2024"`, `unsafe_code = "forbid"`, `[profile.release] lto = "thin"`):
  - **`eutactic-core`**: 64-byte cache-line-locked `Atom` IR (`smallvec/union`), `CrystalFrame` vs. `RigidTransform`, cubic diamond / silicon / 3C-SiC / lonsdaleite / arbitrary unit-cell motifs, exact chiral `(n, m)` carbon nanotube generator, analytic half-space/SDF `VolumeExpr` crystal clipping with unbounded rejection and `BuildBudget` circuit breaker, diamond `(100) 2×1` dimer reconstruction, virtual-carbon concave-corner clash resolution + symmetric spherical-projection passivant canting, kinematic mates (`Fixed`, `Revolute`, `Prismatic`, `Helical`), and 10-rule Atomic DRC with inter-part clearance maps.
  - **`eutactic-phys`**: Runnable LAMMPS `atoms.data` + `in.lmp` exporter (`AIREBO`, `AIREBO-M`, `Tersoff`, respecting `AtomFlags::FROZEN`), LAMMPS thermo log parser, and Extended XYZ exporter.
  - **`eutactic-cad`**: Parametric presets (`sleeve-bearing`, `telescoping-strut`, `concave-channel`, `million-atom`) and silent headless CLI (`eutactic`).
  - **`eutactic-app`**: Studio-styled `lumina-ui` + zero-copy shared-device `wgpu 31` analytical ray-sphere/cylinder impostor workbench (`120 fps` on 10k-atom sleeve bearing, `naga`-validated WGSL, native + `wasm32-unknown-unknown` WebGPU), cancel-safe background worker, clickable Atomic DRC drawer, `dialog_shell` Export to LAMMPS modal, and headless `ViewTree::compute_layout` tests.
- **M2 Live Force-Field Solver, WGSL Compute Kernel, and Kinematic PMF Workbench**:
  - **`eutactic-phys`**: Automated UFF/MM3-class covalent typing (`C, H, Si, Ge, N, O, F, S, P, Al, B`) with zero-scatter CSR bond/angle/1-2/1-3 exclusion topology and `AtomFlags::FROZEN` pinning; exact `f64` CPU reference force evaluator & FIRE minimizer (verified against central finite differences to `< 1e-5 eV/Å`); constrained kinematic PMF sweep engine; and shared-device `wgpu 31` WGSL compute solver (`fire_compute.wgsl` + `GpuFireSolver`, packed into 7 storage buffers for default WebGPU compatibility, `naga`-validated and verified against the `f64` CPU oracle on Apple Metal to `< 1e-5 eV/Å`).
  - **`eutactic-cad` CLI**: Added `eutactic relax` (FIRE energy minimization with optional `.xyz` output) and `eutactic pmf` (full-range kinematic sliding/rotational energy-barrier sweeps with `meV` / `kT @ 300 K` reporting).
  - **`eutactic-app`**: Added **Strain Energy (`eV/atom`)** and **Residual Force (`eV/Å`)** perceptual heatmap lenses, toolbar **Relax (FIRE)** action (`F` shortcut) with completion toasts, Inspector **Energetics** & per-atom strain/force readouts, and a tabbed bottom analysis drawer (**Atomic DRC** | **Kinematic PMF**) with an interactive click-to-jump energy-barrier chart.
- **M3 Parametric Nanomechanics Library & Closed-Loop `steric` PDK Bridge**:
  - **`eutactic-core`**: Fixed concave-corner virtual-carbon bridge stitching in `passivate_part` so adjacent inserted bridge carbons form continuous covalent diamond fillets along inner corners prior to H/F passivation.
  - **`eutactic-cad`**: Added 4 DRC-clean parametric standard parts (`pdk0-interlock`, `pdk1-rotary`, `flexure-hinge`, `involute-gear`), concentric CNT clearance auto-selector (`select_concentric_cnt_pair`), and headless CLI `eutactic calibrate-steric` + `eutactic inspect-trajectory` subcommands.
  - **`eutactic-phys`**: Added `steric_bridge` (`calibrate_steric_cell`, `fit_steric_pmf`, drop-in `steric-sim` `CalibratedMaterial` JSON + `pmf_force.csv`, verified closed-loop against `steric-sim` `PDK-0` NOR gate & `PDK-1` Merkle rotary shift register) and `trajectory` (`LAMMPS text dump` + multi-frame `Extended XYZ` importer, recorded FIRE relaxation frames, centroid-aligned RMSD, and per-atom thermal RMS jitter).
  - **`eutactic-app`**: Wired all 4 M3 standard parts into the Preset picker & Inspector, added the **Trajectory** bottom drawer tab (Play/Pause, frame scrubber, clickable RMSD evolution chart, native file loader), and added one-click **steric PDK JSON…** export inside the Export modal.

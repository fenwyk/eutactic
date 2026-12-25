# Changelog

All notable changes to `eutactic` will be documented in this file.

## [Unreleased]

### Added
- **M1 4-Crate Rust Workspace** (`edition = "2024"`, `unsafe_code = "forbid"`, `[profile.release] lto = "thin"`):
  - **`eutactic-core`**: 64-byte cache-line-locked `Atom` IR (`smallvec/union`), `CrystalFrame` vs. `RigidTransform`, cubic diamond / silicon / 3C-SiC / lonsdaleite / arbitrary unit-cell motifs, exact chiral `(n, m)` carbon nanotube generator, analytic half-space/SDF `VolumeExpr` crystal clipping with unbounded rejection and `BuildBudget` circuit breaker, diamond `(100) 2×1` dimer reconstruction, virtual-carbon concave-corner clash resolution + symmetric spherical-projection passivant canting, kinematic mates (`Fixed`, `Revolute`, `Prismatic`, `Helical`), and 10-rule Atomic DRC with inter-part clearance maps.
  - **`eutactic-phys`**: Runnable LAMMPS `atoms.data` + `in.lmp` exporter (`AIREBO`, `AIREBO-M`, `Tersoff`, respecting `AtomFlags::FROZEN`), LAMMPS thermo log parser, and Extended XYZ exporter.
  - **`eutactic-cad`**: Parametric presets (`sleeve-bearing`, `telescoping-strut`, `concave-channel`, `million-atom`) and silent headless CLI (`eutactic`).
  - **`eutactic-app`**: Studio-styled `lumina-ui` + zero-copy shared-device `wgpu 31` analytical ray-sphere/cylinder impostor workbench (`120 fps` on 10k-atom sleeve bearing, `naga`-validated WGSL, native + `wasm32-unknown-unknown` WebGPU), cancel-safe background worker, clickable Atomic DRC drawer, `dialog_shell` Export to LAMMPS modal, and headless `ViewTree::compute_layout` tests.

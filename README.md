# eutactic

Code-first atomic CAD, live GPU energy minimizer, Atomic DRC engine, and kinematic assembly workbench for diamondoid nanomechanics and atomically precise manufacturing (APM).

`eutactic` is the physical atomistic layer underneath [`steric`](https://github.com/fenwyk/steric) (Mechanical SPICE & reversible mechanical EDA):

- **`eutactic`** authors, passivates, relaxes, and verifies `10³–4×10⁶` atom physical mechanisms (sleeve bearings, telescoping struts, flexure joints, planetary gears, 6-DOF manipulator arms, and physical `PDK-0`/`PDK-1` standard cells).
- **`steric`** ingests fitted cell stiffness, PMF, mass, and phonon-drag parameters to synthesize and simulate `10⁴–10⁶` rod mechanical circuits and reversible CPUs.

## Planned Workspace Architecture

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`):

- **`eutactic-core`** — Pure-Rust headless crystallographic & molecular IR (`64`-byte cache-line-locked `Atom`), cubic diamond / lonsdaleite / silicon / sapphire / chiral CNT `(n, m)` generators, analytic half-space / SDF crystal clipping (no polygon-mesh BSP CSG), virtual-carbon concave-clash-safe passivation and `(100) 2×1` dimer reconstruction, kinematic mate definitions, and **Atomic DRC**.
- **`eutactic-phys`** — Shared-device WGSL compute solver (UFF/MM3-class fixed-topology bonded + cell-list Lennard-Jones steric forces + FIRE minimizer & damped Langevin MD), plus round-trip exporters/importers for **LAMMPS**, **OpenMM**, **EXTXYZ/CIF** (MLIPs), and **`steric-calibrate`** PDK JSON.
- **`eutactic-cad`** — Code-first parametric assembly kernel and reusable standard-part library (sleeve bearings, CNT telescoping struts, flexure joints, gears, `PDK-0`/`PDK-1` cells, 6-DOF Stewart platform) with deterministic rebuilds and headless CLI.
- **`eutactic-app`** — Interactive 3D CAD workbench built on `lumina-ui` + `wgpu 31` (`foreign_viewport`, zero CPU readback) using analytical ray-impostor sphere/cylinder rendering (`1M–5M` atoms at 60 fps), diagnostic lenses (strain heatmap, vdW clearance, DRC highlights), and live joint scrubbing.

## Quick Start

```bash
# Run all unit, naga WGSL, and headless layout tests
cargo test --workspace --features eutactic-app/headless

# Build and audit the built-in presets headlessly
cargo run --release -p eutactic-cad --bin eutactic -- list-presets
cargo run --release -p eutactic-cad --bin eutactic -- build --preset sleeve-bearing
cargo run --release -p eutactic-cad --bin eutactic -- export-lammps --preset sleeve-bearing --out ./lammps_deck

# Launch the interactive 3D atomic CAD workbench
cargo run --release -p eutactic-app

# Verify browser WebGPU / wasm32 compilation
cargo check --target wasm32-unknown-unknown --workspace
```

## Documentation

- [M1 Specification](docs/M1_SPEC.md) — Outside-in workflows, `Atom` memory layout, analytic crystal clipping, virtual-carbon passivation, Atomic DRC, impostor viewport, and M1 stopping-rule verification gates.
- [UI Design System & UX Guide](docs/UI_DESIGN_SYSTEM.md) — Studio Light/Dark visual language, `lumina-ui` / `lumina-builder` layout and reactivity invariants, plain-language copy gate, `wasm32` rules, and headless + MCP verification gates.
- [Roadmap (M1–M5)](docs/ROADMAP.md) — Phased execution plan from M1 through live WGSL minimization, `steric` PDK calibration bridge, a full 20–30 nm 6-DOF mechanical arm, and reactive MLIP tool-tip verification.
- [Prior-Art Audit & Pitfalls to Avoid](docs/PRIOR_ART_AUDIT.md) — Technical audit of `atomCAD`, `NanoEngineer-1`, `SAMSON`, and DNA-origami CAD, including concrete architectural landmines extracted from real issue trackers.
- [Repository Conventions (`AGENTS.md`)](AGENTS.md) — Engineering invariants, lint policy, and workflow rules.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.

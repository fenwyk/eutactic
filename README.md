![eutactic — Code-first atomic CAD, live GPU physics & Atomic DRC](docs/assets/banner.png)

# eutactic

Code-first atomic CAD, live GPU energy minimizer, Atomic DRC engine, and kinematic assembly workbench for diamondoid nanomechanics and atomically precise manufacturing (APM).

`eutactic` is the physical atomistic layer underneath [`steric`](https://github.com/fenwyk/steric) (Mechanical SPICE & reversible mechanical EDA):

- **`eutactic`** authors, passivates, relaxes, and verifies `10³–4×10⁶` atom physical mechanisms (sleeve bearings, telescoping struts, flexure joints, planetary gears, 6-DOF manipulator arms, and physical `PDK-0`/`PDK-1` standard cells).
- **`steric`** ingests fitted cell stiffness, PMF, mass, and phonon-drag parameters to synthesize and simulate `10⁴–10⁶` rod mechanical circuits and reversible CPUs.

![eutactic Lattice Dark workbench showing a cutaway 10,801-atom Heteroatomic Strained-Shell Bearing](docs/assets/workbench.png)

## Workspace Architecture

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`):

- **`eutactic-core`** — Pure-Rust headless crystallographic & molecular IR (`64`-byte cache-line-locked `Atom`), cubic diamond / lonsdaleite / silicon / 3C-SiC / chiral CNT `(n, m)` generators, analytic half-space / SDF crystal clipping (no polygon-mesh BSP CSG), virtual-carbon concave-clash-safe passivation and `(100) 2×1` dimer reconstruction, kinematic mate definitions, **open structure importers** (`.xyz`/`.extxyz`, `.pdb`, NanoEngineer-1 `.mmp`, LAMMPS `.data`), **3D geometric calipers & direct atomic editing** (`import`, `edit`), **Atomic DRC**, **Atomic DFM** (5-axis mechanosynthetic tooltip reachability & layer-by-layer steric occlusion), and **multiscale sub-box carving + dynamic per-frame bond inference**.
- **`eutactic-phys`** — Automated UFF/MM3-class covalent force-field typing (`C, H, Si, Ge, N, O, F, S, P, Al, B`), exact `f64` CPU FIRE minimizer, **BAOAB 300 K Langevin / NVE molecular dynamics** (`dynamics`), **general numerical `6×6` Cartesian stiffness/compliance & 300 K thermal jitter probe** (`stiffness`), and kinematic PMF sweep engine (all supporting the bundled & pluggable conservative **two-scale neural Δ-potential** `TwoScaleDeltaPotential` — `40.4 KB` intra-part Cartesian $L=0,1,2$ ACE-MLP + inter-part dispersion residual, `9.61 µs/atom` pure-Rust `f64`, `0.01 meV` PMF curve RMSE vs. `AIREBO`), shared-device WGSL compute solver (`wgpu 31`, `fire_compute.wgsl` + zero-scatter `delta_compute.wgsl` with persistent Verlet-skin `GpuEvalSession` for multi-step GPU FIRE & 300 K MD, `<= 7` storage buffers for default WebGPU compatibility, verified to `5.7e-6 eV/Å` on Apple Metal), exact 6-DOF Stewart Platform IK, closed-loop **`steric-sim` PDK calibration** (`CalibratedMaterial` JSON + `pmf_force.csv`, UFF or UFF+Δ-NN, with optional empirical ringdown phonon-drag measurement), **LAMMPS dump / Extended XYZ trajectory & RMSD importer**, **multiscale reactive sub-box coupling** (calibrated M4 `6×6` boundary springs, live local LAMMPS `AIREBO` driver, and zero-dependency localhost MLIP HTTP/JSON adapter for MACE/ORB/UMA), and exporters for **LAMMPS** (`AIREBO` / `AIREBO-M` / `Tersoff` / **Bonded Molecular Topology** with explicit `Bonds` & `Angles`) and **Extended XYZ**.
- **`eutactic-cad`** — Code-first parametric assembly kernel, **declarative `.eutactic.toml` / `.eutactic.json` recipe compiler** (crystal, chiral CNT, and `kind = "import"` external structure parts) with parametric expressions & starter templates (`examples/recipes/`), reusable nanomechanical standard parts (`heteroatomic-bearing`, `sleeve-bearing`, `telescoping-strut`, `stewart-arm`, `reactive-subbox`, `pdk0-interlock`, `pdk1-rotary`, `flexure-hinge`, `involute-gear`, `concave-channel`, `million-atom`), and silent headless CLI (`import-info`, `init-recipe`, `validate-recipe`, `build`, `drc`, `dfm`, `relax`, `md`, `stiffness`, `pmf`, `calibrate-steric`, `stewart-report`, `reactive-subbox`, `inspect-trajectory`, `export-lammps`, `export-xyz` — accepting `--preset`, `--recipe` + `--set`, `--input <file.xyz|pdb|mmp|data>`, and `--delta-potential <weights.json|bundled>`).
- **`eutactic-app`** — Interactive 3D CAD workbench built on `lumina-ui` + `wgpu 31` (`foreign_viewport`, zero CPU readback) using analytical ray-impostor sphere/cylinder rendering (`Space-Filling (vdW)` with baked cavity Ambient Occlusion, `Ball & Stick`, `Covalent Lattice`), **shared-device GPU FIRE & live 300 K Langevin MD** (`F` / `M` shortcuts), **open structure import** (toolbar **Import…** / `--input`), **3D Distance/Angle/Dihedral calipers** (`Shift+Click` up to 4 atoms with gold viewport struts) & **Direct Atomic Editing** (element transmutation, pin/unpin frozen, delete, re-passivate, bounded Undo `Z`), **Inspector Force Model switcher** (`UFF Baseline`, bundled `Two-Scale Δ-NN (AIREBO)`, or **Load Weights…** / `--delta-potential`) and **Stiffness & Jitter (`Measure 6×6`)** probe for any part/recipe, **live-reloading declarative recipe authoring** (`--recipe` + toolbar **Recipe…** + dynamic Inspector `[params.*]` controls), selective **Slice housing only** cutaway planes, diagnostic lenses (CPK, Subassembly, Clearance, Atomic DRC, Strain Energy, Residual Force, **Atomic DFM Reach**, **Sub-Box Coupling**), interactive **Kinematic PMF** energy-barrier chart, **Trajectory** playback with **dynamic per-frame bond inference**, **Atomic DFM** drawer, and **Reactive Sub-Box** multiscale coupling drawer.

## Two-Scale Conservative Neural Δ-Solver

`eutactic` ships a pure-Rust + WebGPU **two-scale conservative neural Δ-potential** (`TwoScaleDeltaPotential`) that learns the energy and force residual on top of the classical UFF/MM3 baseline (`E_total = E_UFF + ΔE_intra + ΔE_inter`) rather than replacing covalent physics from scratch:

- **Decoupled two-scale architecture:** A strictly local intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2 Å`, `40.1 KB` in `f32`) handles covalent bonding, bending, and surface reconstruction, while a dedicated inter-part dispersion/sterics residual (`r_cut = 10.5 Å`, `288 bytes`, with optional zero-anchored many-body coupling) handles non-bonded sliding interfaces. Because the two scales never cross-talk, rigid-part translation and rotation exhibit **`0.000 meV` energy leak**.
- **Verified accuracy & performance:**
  - **`0.01 meV` PMF curve RMSE** against live LAMMPS `CH.airebo` across both sliding diamondoid slabs and unseen curved coaxial CNT interfaces.
  - **`9.61 µs/atom`** single-threaded pure-Rust `f64` evaluation (verified to `< 1e-7 eV/Å` vs. central finite differences; exact Newton's third law).
  - **Fused WGSL GPU compute** (`delta_compute.wgsl` + `fire_compute.wgsl`, zero-scatter two-pass adjoint within `<= 7` WebGPU storage buffers) verified to **`5.74e-6 eV/Å`** against the `f64` CPU oracle on Apple M4 Metal, driving multi-step GPU FIRE relaxation and 300 K BAOAB Langevin MD via a persistent Verlet-skin `GpuEvalSession`.
- **Zero-config bundled weights + drop-in extensibility:** The `40.4 KB` `C/H` AIREBO weight pack is embedded directly for desktop and `wasm32` WebGPU use (`--delta-potential bundled` or the Inspector **Force model** selector). Custom or retrained `schema_version = 1` weight packs (such as heteroatomic `MACE-OMAT` / `ORB-v3` models distilled with the scripts in [`training/`](training/)) drop straight in via `--delta-potential <weights.json>` or **Load Weights…** — automatically falling back to UFF with a plain-language alert if an assembly contains elements outside the loaded pack's species set.

## Quick Start

```bash
# Run all unit, naga WGSL, and headless layout tests
cargo test --workspace --features eutactic-app/headless

# Build, relax, sweep kinematic PMF, calibrate steric PDKs, and export headlessly
cargo run --release -p eutactic-cad --bin eutactic -- list-presets
cargo run --release -p eutactic-cad --bin eutactic -- build --preset sleeve-bearing
cargo run --release -p eutactic-cad --bin eutactic -- relax --preset sleeve-bearing --steps 150
cargo run --release -p eutactic-cad --bin eutactic -- md --preset telescoping-strut --steps 300 --temp 300 --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- stiffness --preset telescoping-strut --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- pmf --preset sleeve-bearing --samples 19 --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- calibrate-steric --cell pdk0-interlock --measure-drag --delta-potential bundled --out ./pdk0_calibrated.json
cargo run --release -p eutactic-cad --bin eutactic -- stewart-report --full-20nm
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z
cargo run --release -p eutactic-cad --bin eutactic -- init-recipe --template bearing --out ./my_bearing.eutactic.toml
cargo run --release -p eutactic-cad --bin eutactic -- validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=40.0
cargo run --release -p eutactic-cad --bin eutactic -- import-info --input ./diamondoid.mmp
cargo run --release -p eutactic-cad --bin eutactic -- drc --input ./diamondoid.mmp
cargo run --release -p eutactic-cad --bin eutactic -- reactive-subbox --scenario c2-deposition --backend lammps --out ./reactive_run
cargo run --release -p eutactic-cad --bin eutactic -- export-lammps --preset heteroatomic-bearing --potential bonded --out ./lammps_deck

# Launch the interactive 3D atomic CAD workbench (with bundled Δ-NN, live-reloading recipe, or imported structure)
cargo run --release -p eutactic-app -- --delta-potential bundled --recipe examples/recipes/sleeve_bearing.eutactic.toml
cargo run --release -p eutactic-app -- --input ./diamondoid.mmp

# Verify browser WebGPU / wasm32 compilation
cargo check --target wasm32-unknown-unknown --workspace
```

## Documentation

- [M1 Specification](docs/M1_SPEC.md) — Outside-in workflows, `Atom` memory layout, analytic crystal clipping, virtual-carbon passivation, Atomic DRC, impostor viewport, and M1 stopping-rule verification gates.
- [UI Design System & UX Guide](docs/UI_DESIGN_SYSTEM.md) — Unified **Lattice** visual identity (`Lattice Dark` / `Lattice Light` / WCAG AAA High Contrast shared with `steric`), `lumina-ui` layout and reactivity invariants, plain-language copy gate, `wasm32` rules, and headless + MCP verification gates.
- [Roadmap (M1–M5)](docs/ROADMAP.md) — Phased execution plan from M1 through live WGSL minimization, `steric` PDK calibration bridge, a full 20–30 nm 6-DOF mechanical arm, and reactive MLIP tool-tip verification.
- [Declarative Assembly Recipes](docs/RECIPES.md) — Schema v1 reference for authoring parametric `.eutactic.toml` / `.eutactic.json` assemblies with live file-watch reload and CLI `--set` sweeps.
- [Pluggable MLIP HTTP/JSON Adapter](docs/MLIP_ADAPTER.md) — Localhost JSON protocol and reference Python/ASE/MACE server for quantum-grade reactive sub-box coupling.
- [Prior-Art Audit & Pitfalls to Avoid](docs/PRIOR_ART_AUDIT.md) — Technical audit of `atomCAD`, `NanoEngineer-1`, `SAMSON`, and DNA-origami CAD, including concrete architectural landmines extracted from real issue trackers.
- [Repository Conventions (`AGENTS.md`)](AGENTS.md) — Engineering invariants, lint policy, and workflow rules.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.

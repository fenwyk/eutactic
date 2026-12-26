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
- **`eutactic-phys`** — Automated UFF/MM3-class covalent force-field typing (`C, H, Si, Ge, N, O, F, S, P, Al, B`) with **zero-allocation streaming `Bonds`, `Angles`, and `Dihedrals` iterators**, exact `f64` CPU FIRE minimizer, **BAOAB 300 K Langevin / NVE molecular dynamics** (`dynamics`), **general numerical `6×6` Cartesian stiffness/compliance & 300 K thermal jitter probe** (`stiffness`), and kinematic PMF sweep engine (all supporting the bundled & pluggable conservative **two-scale neural Δ-potential** `TwoScaleDeltaPotential`), shared-device WGSL compute solver (`wgpu 31`, `fire_compute.wgsl` + zero-scatter `delta_compute.wgsl` with persistent Verlet-skin `GpuEvalSession` for multi-step GPU FIRE & 300 K MD, `<= 7` storage buffers for default WebGPU compatibility), exact 6-DOF Stewart Platform IK, closed-loop **`steric-sim` PDK calibration** (`CalibratedMaterial` JSON + `pmf_force.csv`, UFF or UFF+Δ-NN, with optional empirical ringdown phonon-drag measurement), **LAMMPS dump / Extended XYZ trajectory & RMSD importer**, **multiscale reactive sub-box coupling** (calibrated M4 `6×6` boundary springs, live local LAMMPS `AIREBO` driver, and zero-dependency localhost MLIP HTTP/JSON adapter for MACE/ORB/UMA), and **zero-allocation multi-million-atom streaming exporters** for **LAMMPS** (`AIREBO` / `AIREBO-M` / `Tersoff` / **Bonded Molecular Topology** with explicit `Bonds`, `Angles`, and `Dihedrals`), **GROMACS** (`.gro` + `.top`), **OpenMM / NAMD** (`PSF EXT` `.psf` + `.pdb`), and **Extended XYZ**.
- **`eutactic-cad`** — Code-first parametric assembly kernel, **declarative `.eutactic.toml` / `.eutactic.json` recipe compiler** (crystal, chiral CNT, and `kind = "import"` external structure parts) with parametric expressions & starter templates (`examples/recipes/`), reusable nanomechanical standard parts (`heteroatomic-bearing`, `sleeve-bearing`, `telescoping-strut`, `stewart-arm`, `reactive-subbox`, `pdk0-interlock`, `pdk1-rotary`, `flexure-hinge`, `involute-gear`, `concave-channel`, `million-atom`), and silent headless CLI (`import-info`, `init-recipe`, `validate-recipe`, `build`, `drc`, `dfm`, `relax`, `md`, `stiffness`, `pmf`, `calibrate-steric`, `stewart-report`, `reactive-subbox`, `inspect-trajectory`, `export-lammps`, `export-gromacs`, `export-psf`, `export-xyz` — accepting `--preset`, `--recipe` + `--set`, `--input <file.xyz|pdb|mmp|data>`, `--skip-drc`, `--max-atoms`, and `--delta-potential <weights.json|bundled>`).
- **`eutactic-app`** — Interactive 3D CAD workbench built on `lumina-ui` + `wgpu 31` (`foreign_viewport`, zero CPU readback) using analytical ray-impostor sphere/cylinder rendering (`Space-Filling (vdW)` with baked cavity Ambient Occlusion, `Ball & Stick`, `Covalent Lattice`), **shared-device GPU FIRE & live 300 K Langevin MD** (`F` / `M` shortcuts), **open structure import** (toolbar **Import…** / `--input`), **3D Distance/Angle/Dihedral calipers** (`Shift+Click` up to 4 atoms with gold viewport struts) & **Direct Atomic Editing** (element transmutation, pin/unpin frozen, delete, re-passivate, bounded Undo `Z`), **Inspector Force Model switcher** (`UFF Baseline`, bundled `Two-Scale Δ-NN (AIREBO)`, or **Load Weights…** / `--delta-potential`) and **Stiffness & Jitter (`Measure 6×6`)** probe for any part/recipe, **live-reloading declarative recipe authoring** (`--recipe` + toolbar **Recipe…** + dynamic Inspector `[params.*]` controls), selective **Slice housing only** cutaway planes, diagnostic lenses (CPK, Subassembly, Clearance, Atomic DRC, Strain Energy, Residual Force, **Atomic DFM Reach**, **Sub-Box Coupling**), interactive **Kinematic PMF** energy-barrier chart, **Trajectory** playback with **dynamic per-frame bond inference**, **Atomic DFM** drawer, and **Reactive Sub-Box** multiscale coupling drawer.

## Two-Scale Conservative Neural Δ-Solver

Historically, atomic CAD has been trapped in a three-way tradeoff:

- **Classical CAD force fields (`UFF`, `MM3`)** run interactively on `10,000+` atoms, but miss covalent bond-order coupling by `700–2,600 meV/Å` and mispredict nanomechanical sliding barriers by `2–5×`.
- **Empirical reactive engines (`LAMMPS AIREBO`, `ReaxFF`)** get hydrocarbon mechanics right, but live in offline GPL batch pipelines with no interactive CAD feedback or browser WebGPU path.
- **Foundation ML interatomic potentials (`MACE`, `ORB`, `UMA`)** reach DFT accuracy, but require multi-GB Python/PyTorch/CUDA runtimes, suffer neighbor-count explosion in dense diamond (`3.57 g/cm³`), and drown out `meV`-scale sliding barriers — even a "world-class" `0.5 meV/atom` covalent error across a 10,000-atom bearing creates `5,000 meV` of total energy noise, swamping a `14 meV` bearing barrier.

`eutactic` breaks this tradeoff with a pure-Rust + WebGPU **two-scale conservative neural Δ-potential** (`TwoScaleDeltaPotential`, `E_total = E_UFF + ΔE_intra + ΔE_inter`, exact analytical `F = −∇E`) that fits in **`40.4 KB`** (`f32`) with **zero Python, PyTorch, or CUDA runtime dependencies**:

- **Zero covalent leakage across sliding interfaces:** A strictly local intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2 Å`, `40.1 KB`, filtered to `part_id[j] == part_id[i]`) corrects covalent bonding, bending, and surface strain, while a dedicated inter-part dispersion/sterics channel (`r_cut = 10.5 Å`, `288 bytes` + optional zero-anchored `inter_manybody`) is fitted directly to isolated interaction residuals `ΔE_int`. Rigid part translation and rotation exhibit **mathematically `0.000 meV` covalent noise**.
- **In-viewport & browser WebGPU neural physics at `10,000+` atoms:** Compiled directly into a zero-scatter two-pass **WGSL compute shader** (`delta_compute.wgsl` + `fire_compute.wgsl`, `<= 7` WebGPU storage buffers) backed by a persistent Verlet-skin `GpuEvalSession`. Runs live FIRE relaxation, `6×6` stiffness/jitter probing, kinematic PMF sweeps, and **240 steps of 300 K Langevin MD on a 10,244-atom sleeve bearing in ~6.4 s on Apple M4 Metal** — and compiles cleanly to `wasm32` WebGPU.
- **Bundled `C/H` `AIREBO` + 8-Element DFT-Class Heteroatomic Chemistry (`C, H, Si, Ge, N, O, F, S`):** Both the `40.4 KB` `C/H` `AIREBO` pack (`--delta-potential bundled`) and a **`213.5 KB` compact `.edelta` mixed-`f16`/`f32` 8-element DFT-class pack** distilled from conservative **`orb-v3-conservative-inf-omat` + analytical PBE-D3(BJ)** (`Apache-2.0` teacher / `CC-BY-4.0` OMat24, `--delta-potential bundled-dft`, `15.30 µs/atom` single-threaded CPU, `4.61e-6 eV/Å` RTX 5090 WGSL parity) work zero-config on desktop and browser WebGPU behind opt-out Cargo features (`bundled-airebo`, `bundled-dft-hetero`). Custom `.edelta` or `.json` packs trained via [`training/`](training/) drop straight into `--delta-potential <file>` or **Load Weights…** with automatic per-element fallback safety.

| Benchmark (vs. live LAMMPS `CH.airebo` / `ORB-v3 + PBE-D3(BJ)`) | Classical `UFF` | `eutactic` Two-Scale Δ-NN | Reference |
| --- | ---: | ---: | ---: |
| Diamondoid sliding slabs PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `20.1 meV` | **`47.7 meV`** (`0.01 meV` curve RMSE) | `47.7 meV` (`AIREBO`) |
| Unseen coaxial CNT axial PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `4.7 meV` | **`14.0 meV`** (`0.01 meV` curve RMSE) | `14.0 meV` (`AIREBO`) |
| 8-element DFT-class (`213.5 KB` `.edelta`) median `\|ΔF\|` on `sliding_slabs_ch` / `sliding_oh_sh` / `Si` / `Ge` | `1,209` / `1,218` / `507` / `969 meV/Å` | **`70` / `128` / `88` / `95 meV/Å`** (`5.8–17.3×`) | `ORB-v3 + PBE-D3(BJ)` |
| 8-element DFT-class unseen `heldout_cyl_cnt` / 7-elem `heldout_hetero_bearing` median `\|ΔF\|` | `1,086` / `1,261 meV/Å` | **`187` / `637 meV/Å`** (`5.8×` / `2.0×`) | `ORB-v3 + PBE-D3(BJ)` |
| Single-threaded CPU `f64` inference throughput (`C/H` / 8-elem DFT) | — | **`9.61` / `15.30 µs/atom`** (`104` / `65 atoms/ms`) | — |
| WGSL WebGPU compute parity vs. `f64` CPU oracle (`C/H` M4 / 8-elem RTX 5090) | — | **`5.74e-6` / `4.61e-6 eV/Å`** | — |

## Quick Start

```bash
# Run all unit, naga WGSL, and headless layout tests
cargo test --workspace --features eutactic-app/headless

# Build, relax, sweep kinematic PMF, calibrate steric PDKs, and export headlessly
cargo run --release -p eutactic-cad --bin eutactic -- list-presets
cargo run --release -p eutactic-cad --bin eutactic -- build --preset sleeve-bearing
cargo run --release -p eutactic-cad --bin eutactic -- relax --preset sleeve-bearing --steps 150
cargo run --release -p eutactic-cad --bin eutactic -- md --preset telescoping-strut --steps 300 --temp 300 --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- stiffness --preset telescoping-strut --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- pmf --preset heteroatomic-bearing --samples 19 --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- calibrate-steric --cell pdk0-interlock --measure-drag --delta-potential bundled --out ./pdk0_calibrated.json
cargo run --release -p eutactic-cad --bin eutactic -- stewart-report --full-20nm
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z
cargo run --release -p eutactic-cad --bin eutactic -- init-recipe --template bearing --out ./my_bearing.eutactic.toml
cargo run --release -p eutactic-cad --bin eutactic -- validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=40.0
cargo run --release -p eutactic-cad --bin eutactic -- import-info --input ./diamondoid.mmp
cargo run --release -p eutactic-cad --bin eutactic -- drc --input ./diamondoid.mmp
cargo run --release -p eutactic-cad --bin eutactic -- reactive-subbox --scenario c2-deposition --backend lammps --out ./reactive_run
cargo run --release -p eutactic-cad --bin eutactic -- export-lammps --preset heteroatomic-bearing --potential bonded --out ./lammps_deck
cargo run --release -p eutactic-cad --bin eutactic -- export-gromacs --preset heteroatomic-bearing --out ./gromacs_topology
cargo run --release -p eutactic-cad --bin eutactic -- export-psf --preset heteroatomic-bearing --out ./psf_topology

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

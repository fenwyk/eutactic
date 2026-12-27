![eutactic — Code-first atomic CAD, live GPU physics & Atomic DRC](docs/assets/banner.png)

# eutactic

**Interactive atomic CAD, live GPU physics, and mechanical verification for diamondoid nanomechanics and atomically precise manufacturing (APM).**

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`).

**[Try the Live WebGPU Workbench →](https://fenwyk.github.io/eutactic/)** *(zero-install Chrome / Edge / Safari 26+ WebGPU — includes 6 Guided Tour stops: [Strained-Shell Bearing](https://fenwyk.github.io/eutactic/?tour=bearing) · [6-DOF Stewart Arm](https://fenwyk.github.io/eutactic/?tour=stewart) · [Machine Co-Simulator](https://fenwyk.github.io/eutactic/?tour=simulate) · [Atomic DFM](https://fenwyk.github.io/eutactic/?tour=dfm) · [Reactive Sub-Box](https://fenwyk.github.io/eutactic/?tour=reactive) · [Live Recipe Editor](https://fenwyk.github.io/eutactic/?tour=recipe))*

![eutactic Lattice Dark workbench showing a cutaway 10,801-atom Heteroatomic Strained-Shell Bearing](docs/assets/workbench.png)

## Why `eutactic`?

Until now, designing and verifying an atomic mechanism meant bouncing between 4–5 disconnected tools: sculpting by hand in 2008-era NanoEngineer-1 (`.mmp`), writing Python conversion scripts, hand-editing LAMMPS `.input` decks, and waiting on batch MD runs just to discover a tight bearing clearance or dangling bond.

`eutactic` closes that loop in one native GPU workbench and CLI—without locking you out of your existing parts or production MD stack:

- **Open your existing library directly** — Imports NanoEngineer-1 `.mmp`, `.pdb` (including `> 99,999`-atom Hybrid-36 `CONECT`, `ENDMDL` & `altLoc`), LAMMPS `.data`, Extended `.xyz`, `.cif`, `.gro`, `.mol`/`.sdf`, and `.mol2` structures plus `.lammpstrj`, binary `.dcd`, multi-frame `.gro`, and `.xyz` trajectories across 12 elements (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`) at locked display refresh.
- **Catch mechanical bugs before running batch MD** — Instant **Atomic DRC** (dangling valences, over-coordination, vdW-scaled steric clashes, cold-weld hazards, strained bonds/angles), **Dynamic Swept-Envelope DRC** (`Check Motion Envelope` in `Design`/`Simulate` and `eutactic machine --check-envelope` across full kinematic strokes), live 3D **Physics Overlays** (Bearing Clearance Glow, Joint Drive Indicators, Reactive Event Markers), **3D Calipers** (`C` / Caliper toggle or `Shift+Click` for distances, angles, dihedrals), cutaway planes with toggleable 3D boundary frame & on-demand kinematic mate axis gizmo (`G` or auto-shown while scrubbing), and 5-axis **Atomic DFM** tooltip reachability.
- **Run live GPU relaxation, 300 K MD & `6×6` stiffness inside CAD** — Press `F` (GPU-resident FIRE relaxation), `M` (300 K BAOAB Langevin MD), or **Measure 6×6** (directional stiffness & picometer thermal jitter) powered by a bundled **8-element DFT-class neural Δ-solver** (`ORB-v3 + PBE-D3`, zero Python/PyTorch/CUDA required).
- **Edit visually, directly, or parametrically** — Start from scratch with `File → New Machine…` (`⌘N`) (5 DRC-clean nanomechanical architectures: Blank Diamond Block, Rotary Sleeve Bearing, Meshing Spur Gear Train, Compliant Flexure Stage, Telescoping CNT Actuator) or fork any preset into an editable `.eutactic.toml` recipe; insert 9 parametric primitives (including Auto-Fit `0.34 nm` CNT Sleeves, Spur Gears, Compliant Flexure Blades, and Linear Guide Rails) or external parts, edit selected-part dimensions, crystal `[hkl]` orientation, polar arrays, numeric `X/Y/Z` & `Rx/Ry/Rz` transforms, parameterized CSG cuts/unions, and a removable **CSG Feature Stack**; sculpt **Surface Chemistry & Doping** zones (fluorinated bearing raceways, valence-safe `Si`/`Ge`/`O`/`S`/`N` heteroatomic doping), **Covalently Weld** overlapping crystals via `SmoothUnion`, auto-link concentric clearances into shared `[params]` (`Link Gap`) and scale machines (`0.75×`/`1.25×`/`1.5×`) while preserving invariant `0.34 nm` atomic vdW gaps; wire customizable **Click-to-Mate** joints (`+Z/+X/+Y` axis, target gap, gear ratio, screw pitch, stroke, and one-click mate removal), and drag parts with the live **`60–120 fps` 3D Part Transform Gizmo** (`W` Move / `E` Rotate with real-time Min Inter-Part Clearance readout) — all synced bi-directionally with the embedded syntax-highlighted **Recipe Editor** (`⇧⌘R` / `⌘Enter`, 20-step Undo `Z` / Redo `Y`), alongside direct atom-level editing.
- **Stream clean production topologies, SAMSON bundles, project bundles & relaxed round-trip checks** — Save and reopen complete sessions (`File → Save Project…` `⌘S` / `Open Project…` `⇧⌘O` `.eutactic` bundles preserving recipes, edits, calipers, verified `MotifCache`, camera bookmarks, cutaways, and mode), export one-click **Engineering Review Packages** (`File → Export Engineering Package…` `⇧⌘P` or `eutactic report`), stream machine-aware **LAMMPS** decks (`AIREBO`, `AIREBO-M`, `Tersoff`, `Bonded Molecular`, `ReaxFF`, `MLIP / MACE-MP` with named per-part groups, COM/force telemetry & authored mate drive blocks), **SAMSON** handoff bundles (`.mol2` with SYBYL types + explicit bond orders + named substructures + companion Python anchor-locking script via `eutactic export-samson`), **GROMACS** (`.gro + .top`), **OpenMM / NAMD** (`PSF EXT` `.psf + .pdb`), **NanoEngineer-1 `.mmp`**, **`.pdb`**, and calibrated [`steric`](https://github.com/fenwyk/steric) PDK JSON — and verify relaxed outputs back from LAMMPS/SAMSON with `File → Compare Relaxed Structure…` (`⇧⌘L`) or `eutactic compare-relaxed` (RMSD, per-part drift, covalent bond diff & Atomic DRC delta).

> **`eutactic` + [`steric`](https://github.com/fenwyk/steric):** `eutactic` is the physical atomistic layer underneath `steric` (Mechanical SPICE & reversible mechanical EDA). It authors, verifies, and calibrates `10³–4×10⁶`-atom mechanisms and exports fitted stiffness, PMF, mass, and phonon-drag parameters into `steric-sim`.

## Quick Start

```bash
# 1. Launch the interactive 3D workbench (bundled 8-element DFT Δ-NN enabled)
cargo run --release -p eutactic-app -- --delta-potential bundled-dft

# 2. Open an existing NanoEngineer-1 .mmp, .pdb, LAMMPS .data, or .xyz file directly
cargo run --release -p eutactic-app -- --input ./my_bearing.mmp --delta-potential bundled-dft

# 3. Run Atomic DRC and stream a full-topology LAMMPS / GROMACS / OpenMM export from the CLI
cargo run --release -p eutactic-cad --bin eutactic -- drc --input ./my_bearing.mmp
cargo run --release -p eutactic-cad --bin eutactic -- export-lammps --input ./my_bearing.mmp --potential bonded --out ./lammps_deck
```

<details>
<summary><strong>Full headless CLI & verification cheatsheet</strong></summary>

```bash
# Run all unit, naga WGSL, and headless layout tests
cargo test --workspace --features eutactic-app/headless

# Verify browser WebGPU / wasm32 compilation & build the zero-install WebGPU showcase (`web/dist/`)
cargo check --target wasm32-unknown-unknown --workspace
(cd web && trunk build --release) # serve locally with: (cd web && trunk serve --release)

# Built-in presets, live physics, DFM, recipes, and streaming exports
cargo run --release -p eutactic-cad --bin eutactic -- list-presets
cargo run --release -p eutactic-cad --bin eutactic -- build --preset sleeve-bearing
cargo run --release -p eutactic-cad --bin eutactic -- import-info --input ./diamondoid.mmp
cargo run --release -p eutactic-cad --bin eutactic -- relax --preset sleeve-bearing --steps 150 --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- md --preset telescoping-strut --steps 300 --temp 300 --delta-potential bundled
cargo run --release -p eutactic-cad --bin eutactic -- stiffness --preset telescoping-strut --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- pmf --preset heteroatomic-bearing --samples 19 --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z
cargo run --release -p eutactic-cad --bin eutactic -- stewart-report --full-20nm
cargo run --release -p eutactic-cad --bin eutactic -- calibrate-steric --cell pdk0-interlock --measure-drag --delta-potential bundled --out ./pdk0_calibrated.json
cargo run --release -p eutactic-cad --bin eutactic -- init-recipe --template bearing --out ./my_bearing.eutactic.toml
cargo run --release -p eutactic-cad --bin eutactic -- validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=40.0
cargo run --release -p eutactic-cad --bin eutactic -- reactive-subbox --scenario c2-deposition --backend lammps --out ./reactive_run
cargo run --release -p eutactic-cad --bin eutactic -- mechanosynth --preset diamond-100-seed --sequence grow-dimer --out ./grown_diamond.xyz
cargo run --release -p eutactic-cad --bin eutactic -- machine --preset planetary-reducer --full-scale --steps 4000 --check-envelope
cargo run --release -p eutactic-cad --bin eutactic -- cam --target stepped-anvil --out ./anvil.eutactic-build.json
cargo run --release -p eutactic-cad --bin eutactic -- factory --plan ./anvil.eutactic-build.json --out ./grown_anvil.xyz --report ./reliability.json
cargo run --release -p eutactic-cad --bin eutactic -- report --preset heteroatomic-bearing --out ./review_package
cargo run --release -p eutactic-cad --bin eutactic -- audit-presets
cargo run --release -p eutactic-cad --bin eutactic -- project unpack --in ./my_design.eutactic --out ./my_design_dir.eutactic
cargo run --release -p eutactic-cad --bin eutactic -- drc --project ./my_design.eutactic
cargo run --release -p eutactic-cad --bin eutactic -- export-samson --preset heteroatomic-bearing --out ./samson_bundle
cargo run --release -p eutactic-cad --bin eutactic -- compare-relaxed --preset heteroatomic-bearing --relaxed ./samson_bundle/heteroatomic_bearing.mol2
cargo run --release -p eutactic-cad --bin eutactic -- export-gromacs --preset heteroatomic-bearing --out ./gromacs_topology
cargo run --release -p eutactic-cad --bin eutactic -- export-psf --preset heteroatomic-bearing --out ./psf_topology
cargo run --release -p eutactic-cad --bin eutactic -- export-mmp --preset heteroatomic-bearing --out ./bearing.mmp
cargo run --release -p eutactic-cad --bin eutactic -- export-pdb --preset heteroatomic-bearing --out ./bearing.pdb
cargo run --release -p eutactic-cad --bin eutactic -- inspect-trajectory --input ./sim.dcd

# Launch workbench with a live-reloading declarative recipe
cargo run --release -p eutactic-app -- --delta-potential bundled-dft --recipe examples/recipes/sleeve_bearing.eutactic.toml
```

</details>

## Two-Scale Conservative Neural Δ-Solver

Historically, atomic CAD has been trapped in a three-way tradeoff:

- **Classical CAD force fields (`UFF`, `MM3`)** run interactively on `10,000+` atoms, but miss covalent bond-order coupling by `700–2,600 meV/Å` and mispredict nanomechanical sliding barriers by `2–5×`.
- **Empirical reactive engines (`LAMMPS AIREBO`, `ReaxFF`)** get hydrocarbon mechanics right, but live in offline GPL batch pipelines with no interactive CAD feedback or WebGPU path.
- **Foundation ML interatomic potentials (`MACE`, `ORB`, `UMA`)** reach DFT accuracy, but require multi-GB Python/PyTorch/CUDA stacks and drown out `meV`-scale sliding barriers—even a `0.5 meV/atom` covalent error across 10,000 atoms creates `5,000 meV` of noise, swamping a `14 meV` bearing barrier.

`eutactic` breaks this tradeoff with a pure-Rust + WebGPU **two-scale conservative neural Δ-potential** (`E_total = E_UFF + ΔE_intra + ΔE_inter`, exact analytical `F = −∇E`) embedded right in the binary with **zero Python, PyTorch, or CUDA dependencies**:

- **Mathematically `0.000 meV` covalent leakage across sliding interfaces:** A strictly local intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2 Å`, filtered to `part_id[j] == part_id[i]`) corrects covalent bonding and strain, while a dedicated inter-part dispersion/sterics channel (`r_cut = 10.5 Å`) fits isolated interaction residuals `ΔE_int`.
- **In-viewport & browser WebGPU compute at `10,000+` atoms:** Compiled into zero-scatter WGSL compute shaders (`<= 7` storage buffers for default WebGPU compatibility) with persistent Verlet-skin caching—running 240 steps of 300 K Langevin MD on a 10,244-atom bearing in ~6.4 s on Apple M4 Metal.
- **Two bundled zero-config weight packs + custom drop-ins:** Ships with both a `40.4 KB` `C/H` `AIREBO` pack (`--delta-potential bundled`) and a **`213.5 KB` `.edelta` 8-element DFT-class pack** (`C, H, Si, Ge, N, O, F, S`, distilled from `orb-v3-conservative-inf-omat` + analytical PBE-D3(BJ), `--delta-potential bundled-dft`). Custom packs trained via [`training/`](training/) drop straight into `--delta-potential <file>` or **Load Weights…** with automatic per-element fallback.

| Benchmark (vs. live LAMMPS `CH.airebo` / `ORB-v3 + PBE-D3(BJ)`) | Classical `UFF` | `eutactic` Two-Scale Δ-NN | Reference |
| --- | ---: | ---: | ---: |
| Diamondoid sliding slabs PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `20.1 meV` | **`47.7 meV`** (`0.01 meV` RMSE) | `47.7 meV` (`AIREBO`) |
| Unseen coaxial CNT axial PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `4.7 meV` | **`14.0 meV`** (`0.01 meV` RMSE) | `14.0 meV` (`AIREBO`) |
| 8-elem DFT (`213.5 KB`) median `\|ΔF\|` on `sliding_slabs_ch` / `sliding_oh_sh` / `Si` / `Ge` | `1,209` / `1,218` / `507` / `969 meV/Å` | **`70` / `128` / `88` / `95 meV/Å`** (`5.8–17.3×`) | `ORB-v3 + PBE-D3(BJ)` |
| 8-elem DFT unseen `heldout_cyl_cnt` / 7-elem `heldout_hetero_bearing` median `\|ΔF\|` | `1,086` / `1,261 meV/Å` | **`187` / `637 meV/Å`** (`5.8×` / `2.0×`) | `ORB-v3 + PBE-D3(BJ)` |
| Single-threaded CPU `f64` inference throughput (`C/H` / 8-elem DFT) | — | **`9.61` / `15.30 µs/atom`** (`104` / `65 atoms/ms`) | — |
| WGSL WebGPU compute parity vs. `f64` CPU oracle (`C/H` M4 / 8-elem RTX 5090) | — | **`5.74e-6` / `4.61e-6 eV/Å`** | — |

## Workspace

| Crate | Role | Highlights |
| --- | --- | --- |
| **`eutactic-core`** | Headless crystallographic IR & verification | 64-byte `Atom` IR (`12` elements incl. `Cl`), crystal/CNT generators, analytic SDF clipping, concave-safe passivation & `(100) 2×1` reconstruction, `.mmp`/`.pdb` (Hybrid-36)/`.data`/`.xyz` importers, 3D calipers & direct editing, Atomic DRC, 5-axis Atomic DFM, reactive sub-box carving, dynamic bond inference, transactional mechanosynthetic splicing & layer-by-layer **Atomic CAM** (`cam`, symmetry-invariant 2-hop motif hashing). |
| **`eutactic-phys`** | Force fields, neural Δ-NN, MD, multibody & export | UFF/MM3 typing + `TwoScaleDeltaPotential` (`C/H` AIREBO & 8-elem ORB-v3-D3), CPU `f64` & WGSL GPU FIRE + 300 K BAOAB Langevin MD, `6×6` stiffness/jitter probe, Kinematic PMF, 6-DOF Stewart IK, coupled BAOAB multibody machine co-simulator (`First-Law < 1e-3`), `steric-sim` PDK calibration, reactive LAMMPS/MLIP coupling, live mechanosynthetic stroke driver, verified **MotifCache** & Freitas–Merkle reliability auditor, and zero-alloc streaming LAMMPS / GROMACS / `PSF EXT` / EXTXYZ exporters. |
| **`eutactic-cad`** | Parametric kernel, recipes & headless CLI | Declarative `.eutactic.toml` / `.eutactic.json` recipe compiler (incl. `[machine.joints]` / `[machine.drives]`, `--set` sweeps, `kind = "import"` parts, starter templates in `examples/recipes/`), 14 built-in nanomechanical presets (incl. `diamond-100-seed`, `111k` `planetary-reducer`, `177k` `stewart-workstation`), `1,200–1,650+`-atom additive factory targets (`diamond-rod`, `stepped-anvil`), and silent `eutactic` CLI (incl. `mechanosynth`, `machine`, `cam`, and `factory`) for CI and batch pipelines. |
| **`eutactic-app`** | Interactive 3D CAD workbench | `lumina-ui` + zero-copy `wgpu 31` analytical ray-impostor viewport (bulk-interior culling, cavity AO, selective cutaways, toggleable 3D gizmos, live physics overlays, 3D 5-axis approach cone & jitter sphere, and zero-CPU-rewrite per-part GPU `Mat4` transforms), non-destructive 4-mode Workbench Switcher (**`Design`** / **`Place`** / **`Simulate`** / **`Factory`** operating continuously on the user's active assembly with Active Assembly CAM preflight + **Open Grown Part in Design** and interactive per-joint setup + **Sync to Recipe**), native platform menu bar (`File`/`Edit`/`View`/`Physics`/`Help`), persisted **Preferences** (`⌘,`) & **Keyboard Shortcuts** directory (`⌘/` / `?`), GPU FIRE (`F`) & 300 K MD (`M`), Force Model switcher (`UFF` / `AIREBO` / `DFT 8-Elem` / custom), 3D calipers & direct editing (`⌘Z`/`Z` undo, `⇧⌘Z`/`Y` redo), embedded syntax-highlighted **Recipe Editor** (`⇧⌘R` / `⌘Enter`), zero-install WebGPU browser showcase (`web/`, 6-stop `?tour=` incl. live `Simulate`), and focused **Design** diagnostic tabs + dedicated **Build / Place**, **Machine Sim**, and **Additive Nanofactory** docks. |

## Documentation

- [M1 Specification](docs/M1_SPEC.md) — Core `Atom` layout, analytic crystal clipping, virtual-carbon passivation, Atomic DRC, and impostor architecture.
- [Declarative Assembly Recipes](docs/RECIPES.md) — Schema v1 reference for `.eutactic.toml` / `.eutactic.json` recipes, live reload, and CLI `--set` sweeps.
- [Pluggable MLIP HTTP/JSON Adapter](docs/MLIP_ADAPTER.md) — Localhost JSON protocol and reference Python/ASE/MACE server for reactive sub-box coupling.
- [UI Design System & UX Guide](docs/UI_DESIGN_SYSTEM.md) — Unified **Lattice** theme (shared with `steric`), `lumina-ui` layout invariants, and verification gates.
- [Roadmap](docs/ROADMAP.md) & [Prior-Art Audit](docs/PRIOR_ART_AUDIT.md) — Phased execution milestones and architectural lessons from `atomCAD`, `NanoEngineer-1`, and `SAMSON`.
- [Repository Conventions (`AGENTS.md`)](AGENTS.md) — Engineering invariants, lint policy, and workflow rules.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.

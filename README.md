![eutactic — Code-first atomic CAD, live GPU physics & Atomic DRC](docs/assets/banner.png)

# eutactic

**Interactive atomic CAD, live GPU physics, and mechanical verification for diamondoid nanomechanics and atomically precise manufacturing (APM).**

Pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`), compiling cleanly to native desktop, headless CLI/CI, and browser WebGPU (`wasm32-unknown-unknown`).

**[Explore the Docsite & Benchmarks →](https://fenwyk.github.io/eutactic/)** · **[Launch Live WebGPU Workbench →](https://fenwyk.github.io/eutactic/app/)** *(zero-install Chrome / Edge / Safari 26+ WebGPU — 9 Guided Tour stops: [CO₂ Cam Filter](https://fenwyk.github.io/eutactic/app/?tour=co2) · [Molecular Fluid Pump](https://fenwyk.github.io/eutactic/app/?tour=pump) · [90° Orthogonal Gears (6-DOF)](https://fenwyk.github.io/eutactic/app/?tour=gears) · [Planetary Gearbox](https://fenwyk.github.io/eutactic/app/?tour=simulate) · [Strained-Shell Bearing](https://fenwyk.github.io/eutactic/app/?tour=bearing) · [6-DOF Stewart Arm](https://fenwyk.github.io/eutactic/app/?tour=stewart) · [Atomic DFM](https://fenwyk.github.io/eutactic/app/?tour=dfm) · [Reactive Sub-Box](https://fenwyk.github.io/eutactic/app/?tour=reactive) · [Live Recipe Editor](https://fenwyk.github.io/eutactic/app/?tour=recipe))*

![eutactic Lattice Dark workbench showing a cutaway 10,801-atom Heteroatomic Strained-Shell Bearing](docs/assets/workbench.png)

## Why `eutactic`?

Until now, designing and verifying an atomic mechanism meant bouncing between 4–5 disconnected tools: sculpting by hand in 2008-era NanoEngineer-1 (`.mmp`), writing Python conversion scripts, hand-editing LAMMPS `.input` decks, and waiting on batch MD runs just to discover a tight bearing clearance or dangling bond.

`eutactic` closes that loop in one native GPU workbench and CLI—without locking you out of your existing parts or production MD stack:

- **Design real nanomachines from scratch (freehand-to-box, Simple Mode, visually, by `⌘K`, or in code)** — Toggle **`Simple (Beginner) Mode`** in Preferences (`⌘,`), `View`, or the toolbar **`Simple` / `Full`** pill for an approachable sandbox (with zero data loss when switching to Engineering Mode): start from an **Empty Freehand Canvas** or **CH₄ Freehand Seed**, build bottom-up with **`Draw (A)`** (live 3D ghost valence snapping, click any `–H` to grow atoms with auto-H capping and `< 5 ms` `Auto Relax`, drag atom→atom to form/cycle single/double/triple bonds), block out crystal volumes top-down with **`Box Fill (B)`** (interactive 3D wireframe Box / Cylinder / Sphere with 7 drag handles, `Solid Fill` / `Hollow Shell` / `Carve Cut`, live `~N atoms` HUD, `Enter` to materialize), drag 2D marquee boxes with **`Select (Q)`** (double-click whole molecules, `⌘C`/`⌘V`/`⌘D` cluster clipboard, **Split Part**), press **`⌘K`** anywhere to search 47 tools by plain-language intent (`"freehand"`, `"box fill"`, `"simple"`, `"sculpt"`, `"graft"`, `"studio"`, `"pathtrace"`, `"turntable"`, `"teflon"`, `"weld"`, `"snap"`, `"sweep"`, `"playbook"`, `"samson"`, `"drift"`), follow the live reactive **Guided Build Playbook** (`Guide` in the status bar), start with `File → New Machine…` (`⌘N`) or fork any preset into an editable `.eutactic.toml` recipe, sculpt atoms interactively with the **`Sculpt (S)` live-FIRE local-patch displacer** (`< 2 ms` per drag step on `10,000+`-atom machines) and **Nanomechanics Motif Palette** (covalent grafting of Adamantane/Diamantane cages, `DCB6Ge`/ethynyl/ortho-benzyne tooltip heads, `(5,5)` CNT stubs, rigid alkyne linkers, and fluorosilane anchors + 1-click **Settle Local** & standalone **Export Part `.mmp`/`.mol2`**), toggle opt-in **`Studio` 2048² analytical PCF cast shadows** or press **`F9`** for on-demand **progressive WGSL path-traced studio stills & royalty-free AV1 `.mp4` / lossless `.apng` 360° turntables and simulation videos** (desktop, WebGPU & headless CLI), snap any part along its exact closest-atom normal with **Live 3D Closest-Pair Clearance Beams + One-Click `Snap 0.34 nm`**, right-click any part in 3D to **Isolate / Focus / Snap / Duplicate / Freeze**, sweep parameters visually in the **Design Sweep** optimizer, sculpt selective surface chemistry with live 3D zone wireframes, weld overlapping crystals covalently, wire kinematic joints, and drag parts at `60–120 fps`—all synced bi-directionally with the **Recipe Editor** (`⇧⌘R`) and 20-step undo/redo.
- **Open your existing library directly (desktop & browser)** — Imports NanoEngineer-1 `.mmp`, `.pdb` (including `> 99,999`-atom Hybrid-36 `CONECT`, `ENDMDL` & `altLoc`), LAMMPS `.data`, Extended `.xyz`, `.cif`, `.gro`, `.mol`/`.sdf`, and `.mol2` structures plus `.lammpstrj`, binary `.dcd`, multi-frame `.gro`, and `.xyz` trajectories across 12 elements (`C, H, Si, Ge, N, O, F, S, P, Al, B, Cl`)—including full native desktop and browser file pickers plus window drag-and-drop (preserving disk paths for `.eutactic` saves and `.eutactic.toml` live reload), backed on `wasm32` by a COOP/COEP-free dedicated Web Worker and async WebGPU `GpuFireSolver` compute.
- **Catch & fix atomic mechanical bugs before batch MD** — Instant **Atomic DRC** with **one-click Auto-Fix buttons** (`Passivate` dangling bonds, `Relax` strained bonds, `Move Clear` clashes) directly on every diagnostic row, **Dynamic Swept-Envelope DRC** across full kinematic strokes, live 3D **Physics Overlays**, an in-viewport **Diagnostic Lens Legend HUD** with exact unit-aware color scales, **3D Calipers**, cutaway planes, and 5-axis **Atomic DFM** tooltip reachability.
- **Run real-time atomistic machine physics at `60 fps` — plus live GPU MD & `6×6` stiffness** — `Simulate` defaults to **`Atomic Contact`** powered by pre-tabulated **`AIREBO` / `ORB3-D3` Δ-NN** pair LUTs, Wolf/DSF polar electrostatics, and dual-shell symplectic r-RESPA (`0.019 Å` parity vs. live `LAMMPS CH.airebo`), with a floating 1-click **`Motor | Linear | Anchor | Lock C`** viewport gizmo bar (plus right-click 3D part actions and 3D motor/spindle/anchor-pin overlays across recipes, presets, and imported structures), a live bottom-left **`fs / ps / ns` simulation clock HUD** (optionally burned into `F9` stills, `.apng` clips, and `--clock-fs` headless renders), one-click promotion to unconstrained **`Free 6-DOF`** bearing dynamics, **FIRE auto-calibrated flexure compliance & Craig–Bampton covalent modal elasticity**, **explicit 6-DOF working fluids** (`Ne`, `Ar`, `H₂`, `N₂`, `O₂`, `CO₂`, `CH₄`, `H₂O`, `C₂H₂`, `C₂H₄`) that physically lift passive check-valves, and full-atom GPU FIRE (`F`) / driven 300 K MD (`M` / `Atom MD`) powered by the embedded **9-element DFT-class neural Δ-solver** (`C, H, Si, Ge, N, O, F, S, Cl` via `ORB-v3 + PBE-D3`, zero Python/PyTorch/CUDA required). See [docs/PHYSICS.md](docs/PHYSICS.md).
- **Hand off cleanly to LAMMPS & SAMSON—and verify the relaxed result back** — Stream machine-aware **LAMMPS** decks (`AIREBO`, `AIREBO-M`, `Tersoff`, `Bonded`, `ReaxFF`, `MLIP / MACE-MP` with per-part groups, telemetry & authored mate drives), first-class **SAMSON** bundles (`.mol2` with SYBYL types + bond orders + named substructures + frozen-anchor Python script), **GROMACS**, **OpenMM / NAMD**, `.mmp`/`.pdb`, and one-click **Engineering Review Packages**—then import relaxed outputs back with `File → Compare Relaxed Structure…` (`⇧⌘L`).

> **`eutactic` + [`steric`](https://github.com/fenwyk/steric):** `eutactic` is the physical atomistic layer underneath `steric` (Mechanical SPICE & reversible mechanical EDA). It authors, verifies, and calibrates `10³–4×10⁶`-atom mechanisms and exports fitted stiffness, PMF, mass, and phonon-drag parameters into `steric-sim`.

## Core Design-to-Simulation Workflows

### 1. Build a Machine from Scratch (Visual Parametric CAD)
- Open **`File → New Machine…` (`⌘N`)** to start from 6 DRC-clean architectures (*Blank Diamond Block*, *Rotary Sleeve Bearing*, *Meshing Spur Gear Train*, *Compliant Flexure Stage*, *Telescoping CNT Actuator*, *Freehand Molecule Seed*), click **Empty** / `File → New Empty Freehand Canvas`, or click **Fork** on any showcase preset to convert it into an editable `.eutactic.toml` recipe.
- **Freehand-to-Box Authoring & `Simple (Beginner)` Mode:** Toggle **`Simple` / `Full`** in the toolbar or Preferences (`⌘,`) for a calm, contextual Builder Inspector (with **Empty Canvas** onboarding + 3D origin reticle, live health/clearance pill, and pinned Undo/Relax/MD controls) that preserves all edits when switching back to Full Engineering Mode. Press **`A` (`Draw`)** to click terminal hydrogens/atoms along live analytical 3D ghost valence capsules (with `Auto H` capping, `Auto Relax`, **`Erase`** / `Option+Click` / `Backspace`, and 1-click **Quick Building Block Stamps** for Adamantane, Diamantane, Aromatic Rings, Alkyne Linkers, `(5,5)` CNT Stubs, and Fluoro Caps); press **`B` (`Box`)** to auto-frame and resize an analytical 3D wireframe Box, Cylinder, or Sphere with 7 drag handles (or `Shift+Drag`), live **Hollow Shell** inner cavity preview & wall-thickness control, and **`Enter`** to fill with passivated Diamond / Silicon / 3C-SiC / Lonsdaleite crystal (`Solid Fill`, `Hollow Shell`, or `Carve Cut`); press **`Q` (`Select`)** to drag a 2D marquee box or double-click a whole molecule for `⌘C`/`⌘V`/`⌘D` cluster copy/paste/duplicate and **Split Part**.
- Insert any of **9 parametric primitives** (*Diamond Cylinder*, *Housing Tube*, *Structural Block*, *Tapered Cone*, *Chiral CNT*, *Spur Gear*, *Auto-Fit `0.34 nm` CNT Sleeve*, *Compliant Flexure Blade*, *Linear Guide Rail*) or **Import…** external `.mmp`/`.pdb`/`.xyz`/`.mol2` parts.
- Edit exact dimensions, crystal **`Lattice Z`** orientation (`(001)`, `(110)`, `(111)`), **Polar Arrays** (`3×`/`6×` planetary symmetry), numeric **`Pos`/`Rot`** transforms, and parameterized **CSG booleans** (*Concentric Bore*, `(111)` Facet Cut, *Polar Bolt Holes*, *Collar Flange*)—every operation is tracked in the removable **CSG Feature Stack** inside compact **collapsible Inspector accordions** with plain-language hover tooltips.
- Click any part directly in the **3D viewport** to select it (even while the **`W` Move / `E` Rotate** gizmo is active; `Shift+Click` appends calipers). While `Move` or `Rotate` is active, a **live glowing 3D closest-pair clearance beam, caliper arch, and end-cap halo rings** connect the exact closest inter-part atom pair alongside a live **`Gap`** badge and one-click **`Snap 0.34 nm`** button (also in the 3D right-click part menu and `⌘K`) that deterministically translates the part along the exact closest-atom normal into `3.40 Å` vdW sliding contact.
- Press **`S`** (or click **`Sculpt`** in the viewport gizmo chip) for bottom-up **Live-FIRE Atomic Sculpting**: left-click-drag any atom in the camera view plane to pull its bounded `2`-hop covalent neighborhood with real-time `< 2 ms` local-patch FIRE relaxation (using `UFF` or the active `Two-Scale Δ-NN`), `< 50 µs` partial GPU buffer updates, live bond-stretch HUD telemetry, and atomic single-step `⌘Z` Undo. Select any surface atom or passivant to covalently graft any of **8 APM/diamondoid motifs** (*Adamantane Cage*, *Diamantane Cage*, *DCB6Ge Dimer Tooltip*, *Ethynyl Radical Tip*, *Ortho-Benzyne Carrier*, *(5,5) CNT Stub*, *Alkyne Rigid Linker*, *Fluorosilane Anchor*) with staggered clearance optimization + 1-click **Settle Local**, then **Export Part (`.mmp` / `.mol2`)** to reuse custom sculpted tooltips and junctions directly inside `.eutactic.toml` `kind = "import"` assemblies.
- Open the **`Design Sweep`** bottom drawer tab to map **Atomic DRC**, min inter-part clearance, atom count, and UFF potential energy across `3–11` samples of any `[params]` entry off-thread—rendering an interactive clickable **Clearance Trade Space** bar chart (crimson clash · amber tight · emerald optimal · cyan loose) and one-click **`Apply Optimal`**. Newcomers can toggle the floating **Guided Build Playbook** (`Help → Guided Nanomachine Build Playbook` or **`Guide`** in the status bar), which automatically ticks off live milestones as you design, coat, optimize, and verify.

| Live `Sculpt (S)` Displacer & 8-Motif APM Palette (`60 fps`) | `1600×1000 × 48 spp` WGSL Path-Traced Still (`646 ms`, `F9`) |
| :---: | :---: |
| ![Live-FIRE Sculpt (S) bend of a covalently grafted DCB6Ge tooltip tip alongside the open 8-motif Nanomechanics Motif Palette at 60 fps and 0 DRC errors](docs/assets/workflow_sculpt_motif_palette.jpg) | ![1600x1000 48-spp multi-bounce WGSL path-traced studio still of the 10,801-atom Cutaway Heteroatomic Bearing rendered in 646 ms on Apple M4 Metal](docs/assets/studio_pathtrace_bearing.jpg) |

| Live 3D Closest-Pair Clearance Caliper & One-Click `Snap 0.34 nm` (`120 fps`) | Interactive `Design Sweep` Trade-Space Optimizer & Live `Guided Build` Playbook |
| :---: | :---: |
| ![Meshing spur gears snapped from 5.69 Å to 3.40 Å along exact closest-atom normal with glowing emerald 3D caliper arch and live Gap 0.340 nm badge](docs/assets/workflow_clearance_beam_snap.png) | ![Interactive Design Sweep clearance column chart (clash/tight/optimal/clean), Apply Optimal button, and floating reactive Guided Build checklist HUD](docs/assets/workflow_design_sweep_playbook.png) |

### 2. Surface Passivation, Heteroatomic Doping, Covalent Welding & Multi-Scale Scaling
- **Surface Passivation & Doping (with Live 3D Zone Preview):** Cutting a diamond crystal leaves reactive "dangling" surface carbon bonds that would otherwise **cold-weld** adjacent moving parts together. **Passivation** caps those bonds so parts glide smoothly on a `~0.34 nm` (`3.4 Å`) van der Waals cushion. Expanding **SURFACE CHEMISTRY, WELD & SCALE** projects a **live glowing 3D wireframe boundary** around the selected part (emerald for *Inner Bore ≤ R*, amber for *Outer Rim ≥ R*, cyan plane for *Top/Bottom Caps*) that resizes instantaneously as you dial in the threshold—then apply selective coatings (**Hydrogen `H`**, Teflon-like **Fluorine `F`**, steric-stop **Chlorine `Cl`**, or **Bare Active Sites**) and valence-safe heteroatomic doping presets (**`Si` Tension Band**, **`Ge` Core**, **`O`/`S` Bridges**, **`N` Splines**) with zero dangling-bond DRC errors.
- **Covalent Part Welding (`SmoothUnion`) & Boolean `Cut (A − B)`:** Fuse overlapping diamondoid crystals into one continuous monolithic lattice with a smooth `0–8 Å` fillet radius via **Weld**, or position any box/cylinder with the 3D `Move` gizmo and click **Cut** (`⌘K` → *Boolean Cut / Subtract Part*) to carve arbitrary off-center cutaway windows, pockets, or valve notches—all removable in the **CSG Feature Stack**.
- **Parametric Clearance Linking & Invariant-Gap Scaling:** Click **Link Gap** to bind a concentric housing and rotor via shared `[params]` (`bore_radius`, `vdw_clearance`, `housing_wall`, `assembly_length`), automatically subtracting inward `H`/`F`/`Cl` passivant bond protrusion when solving the matching CNT shaft. Then scale assemblies across size classes (**`0.75×` / `1.25×` / `1.5×`**) while holding the `3.4 Å` atomic van der Waals clearance strictly invariant.

| Live 3D Zone Preview (`Inner Bore ≤ 12.5 Å`) & Accordions | Linked `1.25×` Scaling (`0.345 nm` gap, DRC clean) | Covalent `SmoothUnion` Weld (`2.0 Å` fillet) |
| :---: | :---: | :---: |
| ![Live glowing emerald 3D wireframe boundary previewing the inner bore passivation zone alongside collapsible Inspector accordions](docs/assets/workflow_zone_preview.png) | ![Fluorinated bearing raceway, Silicon outer-rim doping, and linked 1.25x scaling keeping 0.345 nm clearance](docs/assets/workflow_chemistry_scaling.png) | ![Two diamondoid primitives covalently welded via SmoothUnion into one 1,326-atom DRC-clean crystal](docs/assets/workflow_covalent_weld.png) |

### 3. Verify Physics & Hand Off to LAMMPS and SAMSON (Closed Round-Trip)
- Press **`F`** for GPU FIRE energy minimization, **`M`** for 300 K Langevin thermal MD, **`D`** to inspect **Atomic DRC** findings, or switch to **`Simulate`** to run **Check Motion Envelope** across full gear/bearing strokes—complete with interactive per-joint **Drive Waveform** switching (`Servo` / `Torque` / `Harmonic GHz`) and conservative steric **Hard Stop** travel limits persisted straight back to `[machine]` via **Sync to Recipe**.
- Open **`Export…`** (`⌘E`) to generate:
  - **Machine-Ready LAMMPS Decks:** Choose `AIREBO`, `AIREBO-M`, `Tersoff`, `Bonded Molecular`, `ReaxFF`, or `MLIP / MACE-MP` with automatic per-part named atom groups, COM/net-force telemetry, and active `fix move rotate/linear` drive templates for every authored mate.
  - **First-Class SAMSON Bundles (`eutactic export-samson`):** Streams a TRIPOS `.mol2` (SYBYL atom types, explicit bond orders, named `@<TRIPOS>SUBSTRUCTURE` parts), bond-preserving `.pdb`, and a companion Python script that locks frozen anchor atoms on load.
  - **One-Click Engineering Review Packages (`⇧⌘P`), Studio Stills & AV1 MP4 Videos (`F9`) & Project Bundles (`.eutactic`, `⌘S`):** Toggle real-time **`Studio`** 2048² analytical PCF cast shadows with zero overhead when off, press **`F9`** to render progressive multi-bounce **WGSL path-traced studio stills** (`.png`) or non-blocking deterministic 360° turntables & `Simulate` / `Trajectory` / `Factory` videos (**royalty-free AV1 `.mp4`**, DEFLATE-compressed lossless `.apng`, or PNG sequences with optional camera orbit and anti-aliased bottom-left **`fs / ps / ns` simulation clock burn-in** on desktop and browser WebGPU), or run headless offscreen CLI captures (`cargo run --release -p eutactic-app -- --render-simulation out.mp4 --studio --preset orthogonal-gears --orbit-deg 25`).
- Once LAMMPS or SAMSON finishes relaxing your machine, run **`File → Compare Relaxed Structure…` (`⇧⌘L`)** (or `eutactic compare-relaxed`) to compute overall & per-part RMSD drift, covalent bond formation/cleavage, and before→after Atomic DRC & clearance deltas—then click **`3D Drift Map`** to inspect the full-assembly **`Relaxed Drift`** 3D heatmap with its live bottom-left **Lens Legend HUD** (plus one-click **`Passivate` / `Relax` / `Move Clear`** Auto-Fix buttons in the Atomic DRC drawer), jump straight to the worst-drift atom, or apply relaxed coordinates back into your CAD session with full Undo support.

| Universal `⌘K` Command Palette (Plain-Language Intent Search) | Live 3D `Relaxed Drift` Lens Legend HUD & DRC Auto-Fix (`119 fps`) |
| :---: | :---: |
| ![Universal Cmd+K Command Palette with 30 searchable authoring, chemistry, physics, lens, and export commands](docs/assets/workflow_command_palette.png) | ![3D Relaxed Drift heatmap with quantitative Lens Legend HUD and one-click Relax Auto-Fix buttons in the Atomic DRC drawer](docs/assets/workflow_relaxed_drift_heatmap.png) |

### 4. Real-Time Atomistic Machine Simulation (`60 fps` Trust Contract)
Every simulation in **`Simulate`** and `eutactic machine` defaults to real surface-atom **`Atomic Contact`** (never hidden analytical springs) and displays an explicit **Trust Contract fidelity tier badge** (`1-DOF` → `Free 6-DOF` → `Modal` → `Fluid` → `Full-Atom GPU MD` → `LAMMPS / SAMSON Export`). See **[docs/PHYSICS.md](docs/PHYSICS.md)** for full equations and ground-truth benchmarks.

- **Phase 1 — `AIREBO` / `ORB3-D3 v2` Δ-NN / `UFF + Wolf/DSF` Pair LUTs, Analytical Stiff Operators & Off-Thread Worker:** Fused `256`-knot `r²`-indexed cubic-Hermite + Wolf/DSF lookup tables (zero `sqrt()` / zero divisions in inner pair loops, exact central-force torque identity), dual-shell symplectic r-RESPA, unconditionally stable analytical `O_servo` / `GearMesh` damping, continuous Kish $N_{\text{eff}}$ contact damping, and a dedicated native simulation worker thread (`sim_worker.rs`) with live `ms/step · steps/s` HUD telemetry (`0.38 ms/step · 2,396 steps/s` live at locked `60 fps` on `2,808`-atom `large_bearing.pdb` with `1,422` active repulsive pairs). Matches live `lmp_serial CH.airebo` within **`0.019 Å`** H–H flank contact (`0.043°` backlash) on `90°` orthogonal gears, delivers a superlubric **`4.40 meV`** PMF barrier on the redesigned 7-element strained-shell `heteroatomic-bearing` under `AutoDelta` (`ORB3-D3 Hetero-9 v2`, **`0.76%`** match to full-atom `compute_mate_pmf_with_delta`), and is guarded in CI by adversarial invariant/throughput (`physics_gates.rs`) and 4-archetype cross-tier parity (`cross_tier_parity.rs`) suites.
- **Phase 2 — Unconstrained `Free 6-DOF` Rigid-Body Dynamics:** One-click **`Free 6-DOF`** (or `--free-6dof`) drops all mathematical joint rails and integrates exact Jacobi principal-axis 6-DOF motion via 5-step **DLM** quaternion BAOAB—exposing real radial runout (`pm`), axial play (`±pm`), shaft tilt (`°`), and endcap retention (`90°` gears stay retained on `(12,12)` CNT axles by symmetric dual-sided `(111)` thrust caps at `28–39 pm` axial play and `First Law 9.3e-7` live @ `60 fps`; removing a thrust cap ejects the gear `+52.3 Å` off the shaft under axial shock).
- **Phase 3 — Auto-Calibrated Flexure Compliance & Craig–Bampton Modal Elasticity:** Automatically calibrates `CompliantFlexure` linear `k₂`, cubic `k₄`, and phonon drag via a 4-point symmetric `AIREBO` / `ORB3-D3` FIRE probe (`0.99%` error on `flexure_hinge`, `k₂ = 31.93 N/m` on `sic_flexure.eutactic.toml`) with explicit **`Calibrated (Δ-NN)`** vs. **`Hand-Typed`** badges, plus one-click **`Modal`** covalent tooth bending (`3.33e-7` NVE, `1.28e-4`–`1.69e-4` driven `1-DOF`/`6-DOF + Modal`).
- **Phase 4 — Explicit 6-DOF Working Fluid & Feedstock Molecules:** Declare `[[machine.fluid_zones]]` (`Ne`, `Ar`, `H₂`, `N₂`, `O₂`, quadrupolar `CO₂`, `CH₄`, `H₂O`, `C₂H₂`, `C₂H₄`, including multi-species gas mixtures) to simulate explicit 3/5/6-DOF gas molecules with exact Newton's 3rd Law reaction wrenches, Clausius virial pressure (`MPa`), port throughput (`mol/ns`), per-species selectivity, and `< 10 µs` live 3D GPU sphere rendering (`Ne`/`CH₄`/`CO₂`/`N₂`/`O₂` EOS parity; `examples/recipes/molecular_pump.eutactic.toml` uses a concentric `(17,17)/(12,12)` CNT piston seal and overhead 3-pillar lift-limiter cage to compress `64 Ne` to `417.3 MPa` with `0` blow-by and lift an un-driven check-valve `+2.94 Å`; `examples/recipes/co2_cam_filter.eutactic.toml` uses a monolithic-housing rotating swashplate and desmodromic C-yoke piston with zero `parent` links or phantom springs to compress `16 CO₂ + 16 H₂` to `51.3 MPa`, trapping `100%` of `CO₂` while passing purified `H₂` through 3 polar fluorinated sieve pores with `0` blow-by and `9.8e-6` First-Law residual).

| Unconstrained `Free 6-DOF + Modal` `90°` Orthogonal Gears (`60 fps`) | Explicit 6-DOF Working Fluid Pump & Passive Check-Valve (`69 fps`) |
| :---: | :---: |
| ![90 degree orthogonal diamondoid gears running unconstrained Free 6-DOF plus Craig-Bampton covalent modal elasticity under AIREBO Delta-NN](docs/assets/physics_phase3_modal_6dof.jpg) | ![Cutaway diamondoid molecular piston pump compressing 64 explicit Neon molecules to lift a passive check-valve purely by molecular impacts](docs/assets/physics_phase4_fluid_pump.jpg) |

## Quick Start

```bash
# 1. Launch the interactive 3D workbench (bundled 9-element DFT Δ-NN enabled)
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
cargo run --release -p eutactic-cad --bin eutactic -- md --preset orthogonal-gears --drive-mates --steps 3000 --damp 0 --out ./ortho_gears_md.xyz
cargo run --release -p eutactic-cad --bin eutactic -- stiffness --preset telescoping-strut --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- pmf --preset heteroatomic-bearing --samples 19 --delta-potential bundled-dft
cargo run --release -p eutactic-cad --bin eutactic -- dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z
cargo run --release -p eutactic-cad --bin eutactic -- stewart-report --full-20nm
cargo run --release -p eutactic-cad --bin eutactic -- calibrate-steric --cell pdk0-interlock --measure-drag --delta-potential bundled --out ./pdk0_calibrated.json
cargo run --release -p eutactic-cad --bin eutactic -- init-recipe --template bearing --out ./my_bearing.eutactic.toml
cargo run --release -p eutactic-cad --bin eutactic -- validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=40.0
cargo run --release -p eutactic-cad --bin eutactic -- reactive-subbox --scenario c2-deposition --backend lammps --out ./reactive_run
cargo run --release -p eutactic-cad --bin eutactic -- mechanosynth --preset diamond-100-seed --sequence grow-dimer --backend mlip --ge-tips --out ./grown_diamond.xyz
cargo run --release -p eutactic-cad --bin eutactic -- machine --preset planetary-reducer --full-scale --steps 4000 --check-envelope
cargo run --release -p eutactic-cad --bin eutactic -- machine --preset orthogonal-gears --free-6dof --modal-elastic --steps 2000
cargo run --release -p eutactic-cad --bin eutactic -- machine --recipe examples/recipes/sic_flexure.eutactic.toml --calibrate-compliance --steps 2000
cargo run --release -p eutactic-cad --bin eutactic -- machine --recipe examples/recipes/molecular_pump.eutactic.toml --steps 3000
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

# Headless GPU publication stills (WGSL path-traced / Studio PCF) & royalty-free AV1 MP4 turntable / simulation videos
cargo run --release -p eutactic-app -- --preset heteroatomic-bearing --cutaway-x 0.55 --pathtrace --width 1600 --height 1000 --spp 8 --denoise --render-still ./bearing_studio.png
cargo run --release -p eutactic-app -- --preset orthogonal-gears --pathtrace --width 1280 --height 720 --spp 8 --denoise --frames 36 --fps 24 --render-turntable ./gears_turntable.mp4
cargo run --release -p eutactic-app -- --recipe examples/recipes/co2_cam_filter.eutactic.toml --cutaway-x 0.50 --studio --width 960 --height 540 --frames 96 --fps 24 --orbit-deg 25 --render-simulation ./co2_cam_sim.mp4
```

</details>

## Two-Scale Conservative Neural Δ-Solver

Historically, atomic CAD has been trapped in a three-way tradeoff:

- **Classical CAD force fields (`UFF`, `MM3`)** run interactively on `10,000+` atoms, but miss covalent bond-order coupling by `700–2,600 meV/Å` and mispredict nanomechanical sliding barriers by `2–5×`.
- **Empirical reactive engines (`LAMMPS AIREBO`, `ReaxFF`)** get hydrocarbon mechanics right, but live in offline GPL batch pipelines with no interactive CAD feedback or WebGPU path.
- **Foundation ML interatomic potentials (`MACE`, `ORB`, `UMA`)** reach DFT accuracy, but require multi-GB Python/PyTorch/CUDA stacks and drown out `meV`-scale sliding barriers—even a `0.5 meV/atom` covalent error across 10,000 atoms creates `5,000 meV` of noise, swamping a `14 meV` bearing barrier.

`eutactic` breaks this tradeoff with a pure-Rust + WebGPU **two-scale conservative neural Δ-potential** (`E_total = E_UFF + ΔE_intra + ΔE_inter`, exact analytical `F = −∇E`) embedded right in the binary with **zero Python, PyTorch, or CUDA dependencies**:

- **Mathematically `0.000 meV` covalent leakage across sliding interfaces:** A strictly local intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2–4.2 Å`, filtered to `part_id[j] == part_id[i]`) corrects covalent bonding and strain, while a dedicated inter-part dispersion/sterics channel (`r_cut = 6.5 Å` single-well `ORB3-D3 v2` / `10.5 Å` `AIREBO C/H`) fits isolated interaction residuals `ΔE_int`. See [docs/NEURAL_SOLVERS.md](docs/NEURAL_SOLVERS.md) for the full architecture, constrained Stage-A fitting, teacher provenance, and reproducible CUDA/MLX training commands.
- **In-viewport & browser WebGPU compute at `10,000+` atoms:** Compiled into zero-scatter WGSL compute shaders (`<= 7` storage buffers for default WebGPU compatibility) with persistent Verlet-skin caching—running 240 steps of 300 K Langevin MD on a 10,244-atom bearing in ~6.4 s on Apple M4 Metal.
- **Two bundled zero-config weight packs + custom drop-ins:** Ships with both a `40.4 KB` `C/H` `AIREBO` pack (`--delta-potential bundled`) and a **`278.2 KB` `.edelta` 9-element DFT-class `v2` pack** (`C, H, Si, Ge, N, O, F, S, Cl`, distilled from `orb-v3-conservative-inf-omat` + analytical PBE-D3(BJ) with physically constrained `6.5 Å` single-well `inter_pair`, `--delta-potential bundled-dft`). Custom packs trained via [`training/`](training/) drop straight into `--delta-potential <file>` or **Load Weights…** with automatic per-element fallback.

| Benchmark (vs. live LAMMPS `CH.airebo` / `ORB-v3 + PBE-D3(BJ)`) | Classical `UFF` | `eutactic` Two-Scale Δ-NN | Reference |
| --- | ---: | ---: | ---: |
| Diamondoid sliding slabs PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `20.1 meV` | **`47.7 meV`** (`0.01 meV` RMSE) | `47.7 meV` (`AIREBO`) |
| Unseen coaxial CNT axial PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `4.7 meV` | **`14.0 meV`** (`0.01 meV` RMSE) | `14.0 meV` (`AIREBO`) |
| 9-elem DFT `v2` (`278.2 KB`) median `\|ΔF\|` on `sliding_slabs_ch` / `sliding_cl_cl` / `Si` / `Ge` | `1,209` / `1,266` / `507` / `969 meV/Å` | **`56` / `86` / `85` / `99 meV/Å`** (`6.0–21.6×`) | `ORB-v3 + PBE-D3(BJ)` |
| 9-elem DFT `v2` unseen `heldout_cyl_cnt` / `heldout_cl_cnt` / `heldout_hetero_bearing` median `\|ΔF\|` | `1,086` / `1,079` / `1,261 meV/Å` | **`170` / `269` / `539 meV/Å`** (`2.3–6.4×`) | `ORB-v3 + PBE-D3(BJ)` |
| Single-threaded CPU `f64` inference throughput (`C/H` / 9-elem DFT `v2`) | — | **`9.61` / `16.84 µs/atom`** (`104` / `59 atoms/ms`) | — |
| WGSL WebGPU compute parity vs. `f64` CPU oracle (`C/H` M4 / 9-elem `v2` RTX 5090) | — | **`5.74e-6` / `4.54e-6 eV/Å`** | — |

## Workspace

| Crate | Role | Highlights |
| --- | --- | --- |
| **`eutactic-core`** | Headless crystallographic IR & verification | 64-byte `Atom` IR (`12` elements incl. `Cl`), crystal/CNT generators, analytic SDF clipping, concave-safe passivation & `(100) 2×1` reconstruction, `.mmp`/`.pdb` (Hybrid-36)/`.data`/`.xyz` importers, 3D calipers & direct editing, Atomic DRC, 5-axis Atomic DFM, reactive sub-box carving, dynamic bond inference, transactional mechanosynthetic splicing & layer-by-layer **Atomic CAM** (`cam`, symmetry-invariant 2-hop motif hashing). |
| **`eutactic-phys`** | Force fields, neural Δ-NN, MD, multibody & export | UFF/MM3 typing + `TwoScaleDeltaPotential` (`C/H` AIREBO & 9-elem ORB-v3-D3), CPU `f64` & WGSL GPU FIRE + 300 K BAOAB Langevin MD, `6×6` stiffness/jitter probe, Kinematic PMF, 6-DOF Stewart IK, coupled BAOAB multibody machine co-simulator (`First-Law < 1e-3`), `steric-sim` PDK calibration, reactive LAMMPS/MLIP coupling, live mechanosynthetic stroke driver, verified **MotifCache** & Freitas–Merkle reliability auditor, and zero-alloc streaming LAMMPS / GROMACS / `PSF EXT` / EXTXYZ exporters. |
| **`eutactic-cad`** | Parametric kernel, recipes & headless CLI | Declarative `.eutactic.toml` / `.eutactic.json` recipe compiler (incl. `[machine.joints]` / `[machine.drives]`, `--set` sweeps, `kind = "import"` parts, starter templates in `examples/recipes/`), 14 built-in nanomechanical presets (incl. `diamond-100-seed`, `111k` `planetary-reducer`, `177k` `stewart-workstation`), `1,200–1,650+`-atom additive factory targets (`diamond-rod`, `stepped-anvil`), and silent `eutactic` CLI (incl. `mechanosynth`, `machine`, `cam`, and `factory`) for CI and batch pipelines. |
| **`eutactic-app`** | Interactive 3D CAD workbench | `lumina-ui` + zero-copy `wgpu 31` analytical ray-impostor viewport (bulk-interior culling, cavity AO, selective cutaways, cursor-anchored 3D zoom, double-click focus, forward close-up dolly & live status-bar view-span readout, toggleable 3D gizmos, live physics overlays, 3D 5-axis approach cone & jitter sphere, and zero-CPU-rewrite per-part GPU `Mat4` transforms), non-destructive 4-mode Workbench Switcher (**`Design`** / **`Place`** / **`Simulate`** / **`Factory`** operating continuously on the user's active assembly with Active Assembly CAM preflight + **Open Grown Part in Design** and interactive per-joint setup + **Sync to Recipe**), native platform menu bar (`File`/`Edit`/`View`/`Physics`/`Help`), persisted **Preferences** (`⌘,`) with **Lattice** + `lumina-ui` built-in/custom TOML & JSON themes, **Export Current Theme…**, live-preview configurable accent color (synced to 2D chrome and 3D selection halos), and 4-tier **UI Magnification** (**`Compact 100%`** / **`Default 117%`** / **`Large 133%`** / **`Extra Large 150%`**, via Preferences, `View → UI Size`, status bar `UI: 100%`, `⌘]`/`⌘[`/`⌘0`, `⌘K`, or `--ui-size`), **Keyboard Shortcuts** editor (`⌘/` / `?`, live click-to-record remapping, conflict swap, and persisted `keybindings.json` / browser `localStorage` overrides synced across menus, Command Palette, and tooltips), GPU FIRE (`F`) & 300 K MD (`M`), Force Model switcher (`UFF` / `AIREBO` / `DFT 9-Elem` / custom), 3D calipers & direct editing (`⌘Z`/`Z` undo, `⇧⌘Z`/`Y` redo), embedded syntax-highlighted **Recipe Editor** (`⇧⌘R` / `⌘Enter`), zero-install WebGPU browser showcase (`web/`, 9-stop `?tour=` incl. live `Simulate`), and focused **Design** diagnostic tabs + dedicated **Build / Place**, **Machine Sim**, and **Additive Nanofactory** docks. |

## Documentation

- [Real-Time Atomistic Physics & Trust Contract](docs/PHYSICS.md) — Phases 1–4 (`AIREBO` / `ORB3-D3` Δ-NN pair LUTs, Wolf/DSF, r-RESPA, `Free 6-DOF` DLM bearings, FIRE compliance auto-calibration, Craig–Bampton modal elasticity, explicit 6-DOF working fluids) and primary ground-truth benchmarks.
- [Two-Scale Neural Δ-Solvers & Training Guide](docs/NEURAL_SOLVERS.md) — Architecture, teacher provenance & license hygiene, `v1 → v2` single-well Pauli-wall fitting, `EDELTA01` binary format, and reproducible CUDA / MLX training & verification pipelines ([`training/README.md`](training/README.md)).
- [Real-Time WGSL Path-Tracer Denoiser Guide](docs/DENOISER.md) — Compact `79.7 KB` `f16` WebGPU U-Net denoiser in demodulated log-irradiance space, analytical G-buffer extraction, live interactive path-traced viewport (`Path Trace`), PyTorch↔WGSL parity (`1/255` max diff), and explicit opt-out controls (UI, `--no-denoise`, `DenoiserMode::Off`, `--no-default-features`).
- [Learned Multi-Bounce Cavity AO (WGSL)](docs/CAVITY_AO.md) — Compact `2.58 KB` (`1,089`-param `ECAO0001`) directional neural cavity-AO compute pipeline + live GPU `64³` multi-scale 3D density volume & 6-pole Ambient Cube lookup delivering real-time moving contact shadows across `Simulate`, `Sculpt`, `300 K MD`, cutaways, and `177k+` atom assemblies (`2.78×` lower unseen MAE, `389–484 fps` Retina M4 orbit / `241–320 fps` live `Simulate`, `0/255` Metal parity, full UI/CLI/API opt-out controls).
- [Equivariant Neural FIRE Warm-Starter & Preconditioner](docs/FIRE_WARMSTART.md) — Compact `13.55 KB` $O(3)$-equivariant SPD Hessian-Laplacian preconditioner (`EFIRE001`) accelerating relaxation, `6×6` stiffness probing, and live sculpting while exact conservative forces gate every step, with full UI/CLI/API opt-out controls.
- [M1 Specification](docs/M1_SPEC.md) — Core `Atom` layout, analytic crystal clipping, virtual-carbon passivation, Atomic DRC, and impostor architecture.
- [Declarative Assembly Recipes](docs/RECIPES.md) — Schema v1 reference for `.eutactic.toml` / `.eutactic.json` recipes (including `spoked_ring_gear`, `weld_to`, `[camera]`, `free_rigid_body`, `modal_elastic_parts`, and `[[machine.fluid_zones]]`), live reload, and CLI `--set` sweeps.
- [CLI Reference & Production Interop](docs/CLI_AND_INTEROP.md) — Complete `eutactic` CLI flags, machine-aware LAMMPS decks, SAMSON `.mol2` bundles, `compare-relaxed` CI round-trip, and `steric` PDK calibration.
- [Pluggable MLIP HTTP/JSON Adapter](docs/MLIP_ADAPTER.md) — Localhost JSON protocol and reference Python/ASE/MACE server for reactive sub-box coupling.
- [UI Design System & UX Guide](docs/UI_DESIGN_SYSTEM.md) — Unified **Lattice** theme (shared with `steric`), `lumina-ui` layout invariants, and verification gates.
- [Roadmap](docs/ROADMAP.md) & [Prior-Art Audit](docs/PRIOR_ART_AUDIT.md) — Phased execution milestones and architectural lessons from `atomCAD`, `NanoEngineer-1`, and `SAMSON`.
- [Repository Conventions (`AGENTS.md`)](AGENTS.md) — Engineering invariants, lint policy, and workflow rules.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party icon attributions and scientific provenance.

# CLI Reference, Exports & Production Interop

`eutactic` ships a silent, scriptable headless CLI (`eutactic`) built on the exact same `eutactic-core` and `eutactic-phys` crates as the interactive desktop/WebGPU workbench—so every DRC check, machine simulation, compliance calibration, and export is reproducible in CI.

---

## Universal Input Flags

Nearly every `eutactic` subcommand accepts any of four geometry sources:

| Flag | Example | Description |
| :--- | :--- | :--- |
| `--preset <name>` | `--preset orthogonal-gears` | Any of the 15 built-in nanomechanical showcase presets (`eutactic list-presets`) |
| `--recipe <file>` | `--recipe examples/recipes/molecular_pump.eutactic.toml` | Declarative `.eutactic.toml` / `.eutactic.json` recipe (supports `--set key=val` overrides) |
| `--project <path>` | `--project ./my_design.eutactic` | Schema-v1 single-file `.eutactic` archive or git-diffable `.eutactic/` directory bundle |
| `--input <file>` | `--input ./bearing.mmp` | Direct external import (`.mmp`, `.pdb`, `.data`, `.xyz`/`.extxyz`, `.cif`, `.gro`, `.mol`/`.sdf`, `.mol2`) |

---

## Core Subcommands

### Design, Verification & Presets

```bash
# List all 15 built-in presets and audit every preset for 0 static & swept DRC errors
eutactic list-presets
eutactic audit-presets

# Run Atomic DRC (exits non-zero on hard errors) and 5-axis Atomic DFM + advisory chemical yield risk
eutactic drc --recipe ./my_bearing.eutactic.toml
eutactic dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z --compliance 12nm
eutactic dfm --preset heteroatomic-bearing --tooltip dcb6ge --no-yield-risk  # geometry-only opt-out

# Run composable atom selection queries (Boolean, spatial within/beyond, bonded/molecule, DRC, strain, charge, @sets)
eutactic select --preset heteroatomic-bearing --query "element:F and within 4.5A of part:housing"
eutactic select --project ./my_design.eutactic --query "@bore_rim and clearance < 0.34nm" --indices --json

# Inspect a symmetry-expanded .cif crystal unit cell (space group, volume, expanded sites, density)
eutactic import-info --input ./hexagonal_bn.cif --json

# Compile Atomic CAM with advisory chemical yield build-order ranking (or --no-yield-rank for raster order)
eutactic cam --target stepped-anvil --compliance 12nm --out ./anvil.eutactic-build.json
eutactic cam --target stepped-anvil --no-yield-rank --out ./anvil_raster.eutactic-build.json

# Generate a starter recipe, validate parameter overrides, or run 1D/2D Bayesian design sweeps
eutactic init-recipe --template bearing --out ./my_bearing.eutactic.toml
eutactic validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=42.0
eutactic sweep --recipe examples/recipes/sleeve_bearing.eutactic.toml --param bore_radius=11.0:13.2 --param outer_radius=19.0:24.0 --pmf --jitter --out-recipe ./best_bearing.eutactic.toml
eutactic sweep --recipe examples/recipes/sic_flexure.eutactic.toml --param beam_height=4.8:8.0 --no-surrogate --json

# Inspect or pack/unpack .eutactic project bundles (single-file <-> git-diffable directory)
eutactic project info --in ./my_design.eutactic
eutactic project unpack --in ./my_design.eutactic --out ./my_design_dir.eutactic
eutactic project pack --in ./my_design_dir.eutactic --out ./my_design.eutactic
```

### Real-Time Atomistic Machine Simulation (`eutactic machine`)

Defaults to **`Atomic Contact`** with auto-selected **`AIREBO C/H`** or **`ORB3-D3 Hetero-9 v2`** Δ-NN pair LUTs:

```bash
# 90° orthogonal gears in unconstrained Free 6-DOF + Craig-Bampton covalent modal elasticity
eutactic machine --preset orthogonal-gears --free-6dof --modal-elastic --steps 2000

# Auto-calibrate SiC flexure compliance via 4-point ORB3-D3 FIRE probe (zero magic numbers)
eutactic machine --recipe examples/recipes/sic_flexure.eutactic.toml --calibrate-compliance --steps 2000

# Explicit 6-DOF working fluid pump & passive check-valve (64 Ne molecules)
eutactic machine --recipe examples/recipes/molecular_pump.eutactic.toml --steps 3000

# Full-scale 111k-atom planetary reducer with swept motion-envelope DRC
eutactic machine --preset planetary-reducer --full-scale --steps 4000 --check-envelope

# Simulate an imported multi-chain PDB bearing directly (auto-freezing the outer ring and rotating part 0)
eutactic machine --input ./large_bearing.pdb --revolute-part 0 --steps 2000
```

Key flags:
- `--physics atomic|idealized` — select real surface-atom contact (`atomic`, default) or analytical fallback (`idealized`)
- `--free-6dof` — promote all joints to unconstrained 6-DOF rigid bodies (DLM quaternion BAOAB) with live radial runout (`pm`), axial play (`±pm`), and tilt (`°`) telemetry
- `--modal-elastic` — attach Craig–Bampton covalent elastic bending modes to deformable parts
- `--calibrate-compliance` — auto-calibrate `CompliantFlexure` `k₂`, `k₄`, and phonon drag via constrained FIRE + Δ-NN
- `--delta-potential bundled|bundled-dft|<path.edelta>` — select force-field residual pack

### Full-Atomistic Relaxation, Driven MD, Stiffness & PMF

```bash
# FIRE energy minimization & 300 K Langevin thermal MD
eutactic relax --preset sleeve-bearing --steps 150 --delta-potential bundled
eutactic md --preset telescoping-strut --steps 300 --temp 300 --delta-potential bundled

# Full-atomistic driven tooth-contact MD on 90° orthogonal gears, or 1 GHz elastic-hub bearing MD
eutactic md --preset orthogonal-gears --drive-mates --steps 3000 --damp 0 --out ./ortho_md.xyz
eutactic md --project ./large_bearing.eutactic --drive-mates --period-ps 1000 --hub-fraction 0.35 --steps 2000 --delta-potential bundled-dft --out ./bearing_md.xyz

# 6×6 Cartesian stiffness tensor & kinematic PMF barrier scan
eutactic stiffness --preset telescoping-strut --delta-potential bundled-dft
eutactic pmf --preset heteroatomic-bearing --samples 19 --delta-potential bundled-dft
```

---

## LAMMPS, SAMSON & `steric` Production Interop

`eutactic` is designed to coexist cleanly with production MD engines and close the verification loop back into CAD:

### 1. Machine-Aware LAMMPS Decks (`export-lammps`)

```bash
eutactic export-lammps --preset orthogonal-gears --potential airebo --actuation-steps 20000 --out ./lammps_deck
eutactic export-lammps --project ./large_bearing.eutactic --potential bonded --actuation-steps 10000 --actuation-period 1000 --dcd --out ./bearing_lammps
eutactic export-lammps --preset heteroatomic-bearing --potential reaxff --out ./reaxff_deck
eutactic export-lammps --preset heteroatomic-bearing --potential mace --out ./mace_deck
```

- Supports `airebo`, `airebo-m`, `tersoff`, `bonded`, `reaxff` (`atom_style charge` + `fix qeq/reaxff`), and `mace` (`pair_style mace no_domain_decomposition`).
- Emits streaming `O(ranges)` named per-part LAMMPS `group` definitions, per-part COM & net-force thermo telemetry, and authored mate actuation (`fix move rotate` / `move linear`) that automatically excludes coupled follower parts into `free_mobile` so followers spin strictly from real atomic contact.

### 2. First-Class SAMSON Bundles (`export-samson`)

```bash
eutactic export-samson --preset heteroatomic-bearing --out ./samson_bundle
```

Streams a constant-RAM TRIPOS `.mol2` (exact SYBYL atom types `C.3`/`C.2`/`Si`/`F`/`H`, explicit bond orders, named `@<TRIPOS>SUBSTRUCTURE` parts), a bond-preserving `.pdb`, `manifest.json`, and a drop-in SAMSON Python setup script locking `frozen` anchor atoms (`setMobileFlag(False)`).

### 3. Closed Relaxed-Structure Round-Trip (`compare-relaxed`)

After LAMMPS or SAMSON relaxes or runs MD on your exported machine, audit the returned structure directly against your CAD baseline:

```bash
eutactic compare-relaxed --preset heteroatomic-bearing --relaxed ./relaxed_final.mol2 --json
```

Accepts `.mol2`, `.pdb`, `.xyz`, `.data`, `.gro`, `.cif`, `.mmp`, `.sdf`, or `.lammpstrj` final frames; reports overall/p95/max/per-part RMSD & COM drift, covalent bond formation/cleavage, before→after Atomic DRC & clearance deltas, and exits with code `2` on `StructuralFailure` in CI. Inside `eutactic-app`, **`File → Compare Relaxed Structure…` (`⇧⌘L`)** paints per-atom drift directly onto the 3D **`Relaxed Drift`** heatmap lens.

### 4. Engineering Review Packages & `steric` PDK Calibration

```bash
# Self-contained review bundle (REPORT.md, report.json, PDB, MMP, LAMMPS deck, perspective/top PNGs)
eutactic report --preset heteroatomic-bearing --out ./review_package

# Fit reduced-order stiffness, PMF, mass & phonon drag directly for steric-sim
eutactic calibrate-steric --cell pdk0-interlock --measure-drag --delta-potential bundled --out ./pdk0.json

# GROMACS, OpenMM / NAMD PSF EXT, NanoEngineer-1 MMP, and PDB
eutactic export-gromacs --preset heteroatomic-bearing --out ./gromacs_top
eutactic export-psf --preset heteroatomic-bearing --out ./psf_top
eutactic export-mmp --preset heteroatomic-bearing --out ./bearing.mmp
eutactic export-pdb --preset heteroatomic-bearing --out ./bearing.pdb
```

---

## Studio Stills (`F9`), 360° Turntables & Simulation Video Capture

`eutactic-app` ships three GPU rendering tiers (all pure Rust + `wgpu 31`, `unsafe_code = "forbid"`) plus non-blocking royalty-free **AV1 `.mp4`** video capture (`rav1e` pure-Rust BSD-2 on desktop, browser WebCodecs `av01` with `vp09` / compressed APNG fallback on `wasm32`, muxed by a pure-Rust fast-start ISO BMFF writer) and headless offscreen CLI capture flags:

- **`Interactive` (default):** Linear-light, ACES Filmic-tonemapped analytical ray-impostors (color-matched to the studio path tracer) with live GPU `64³` multi-scale **Learned Multi-Bounce Cavity AO** (`2.58 KB` `ECAO0001`, [`docs/CAVITY_AO.md`](CAVITY_AO.md), `60–120 fps`, live moving contact shadows during `Simulate`/`Sculpt`/`MD`/cutaways/`177k+` atoms; switch to `--no-cavity-ao` for classic static CPU AO, `--cavity-ao off` for flat unoccluded shading, or `--cavity-ao-weights <path.ecao>` for custom weights).
- **Selectable Element Color Palettes (`--palette`):** Choose between **`studio`** (*Eutactic Studio*, default), **`jmol`** (*Jmol / Classic CPK*), **`msep`** (*High-Contrast / MSEP*), **`pubchem`** (*PubChem*), and **`colorblind`** (*Colorblind-Safe Okabe-Ito*) across interactive impostors, `Studio` shadows, and WGSL path tracing (via `View → Element Palette`, `Preferences`, `⌘K`, or headless `--palette <slug>`).
- **`Studio` (real-time opt-in):** Toggle **`Studio`** in the viewport overlay chip (`View → Studio Shadows (PCF)`) for a `2048×2048` exact analytical-sphere depth shadow map with 9-tap soft PCF shadows, camera-relative 3/4 key lighting, and studio hemisphere fill at `60 fps`.
- **`Path-Traced Studio` (`F9` & Live `Path Trace` Viewport):** Progressive multi-bounce WGSL compute path tracer (`<= 7` storage buffers, native & browser WebGPU `wasm32`) using a 3D uniform spatial grid + Amanatides–Woo DDA traversal across posed atoms, bonds, live working-fluid gas molecules, and growing Factory crystals for soft area-light shadows, dielectric satin global illumination, optical-bench contact shadows, and ACES Filmic tone mapping. Includes an opt-out **`79.7 KB` WebGPU neural path-tracer denoiser** (`docs/DENOISER.md`, `35.90 dB` / SSIM `0.9906` at `4 spp`, `~29–34 ms` at `1600×1000` on RTX 5090), unlocking a **live interactive path-traced viewport** (fast impostors while orbiting → automatic denoised `4–16 spp` GI on pause, zero CPU readback) and `4–8×` faster studio stills & turntables. Disable denoising at any time via UI toggles, `--no-denoise`, `DenoiserMode::Off`, or `--no-default-features` for raw unbiased Monte Carlo output.
- **Non-Blocking Simulation, Turntable & Keyframed Camera-Rail Videos (`F9`):** Switch to **`Simulate`**, **`Factory`**, or load/record a **`Trajectory`** to enable **`Capture Simulation…`**, or use **`360° Turntable`** vs. **`Keyframed Rail`** camera motion in any mode. In **`Keyframed Rail`** mode, capture multiple 3D poses (`+ Add Keyframe` or 1-click **`From Views`** from saved Inspector Camera Views), pick **`Smooth Spline`** (centripetal Catmull–Rom in shortest-arc yaw & log-distance space), **`Ease Each`**, or **`Linear`**, toggle **`Loop`**, scrub or **`Preview`** the flythrough live at `60 fps`, and export to **MP4 Video (AV1, `.mp4`)**, **Animated PNG (`.apng`)**, or **PNG Frame Sequence** (persisted inside `.eutactic` projects and supported across desktop, browser WebGPU, and headless CLI). Choose target resolution (`Viewport`, `1280×720`, `1920×1080`, `2560×1600`), up to `600` frames at `10–60 fps`, optional smooth camera orbit (`0–360°`), and the **`Simulation clock overlay (fs / ps)`** burn-in. Progress and **Cancel** appear live in the status bar while the viewport animates.

### Headless Offscreen GPU CLI (`eutactic-app`)

Render deterministic stills (`.png`), 360° camera turntables, multi-keyframe camera rails (`--camera-rail <rail.json>`), or live multibody simulation videos (`.mp4` AV1, `.apng`, or numbered PNG folders) without opening a GUI window:

```bash
# 1600x1000 8-spp denoised WGSL path-traced studio still of a cutaway bearing (pass --no-denoise for raw Monte Carlo, or --denoiser-weights <path.edenoise>)
cargo run --release -p eutactic-app -- \
  --preset heteroatomic-bearing --cutaway-x 0.55 --pathtrace \
  --width 1600 --height 1000 --spp 8 --denoise --render-still ./bearing_studio.png

# 960x540 24 fps royalty-free AV1 MP4 simulation video of the CO₂ cam filter with live gas, clock burn-in & 25° orbit
cargo run --release -p eutactic-app -- \
  --recipe examples/recipes/co2_cam_filter.eutactic.toml \
  --cutaway-x 0.50 --studio --width 960 --height 540 \
  --frames 96 --fps 24 --substeps 30 --orbit-deg 25 \
  --render-simulation ./co2_cam_sim.mp4

# 48-frame multi-keyframe camera-rail flythrough as AV1 MP4 (or pass --camera-rail with --render-simulation)
cargo run --release -p eutactic-app -- \
  --preset heteroatomic-bearing --cutaway-x 0.55 --pathtrace \
  --width 1280 --height 720 --spp 8 --denoise --frames 48 --fps 24 \
  --camera-rail ./flythrough_rail.json --render-rail ./bearing_flythrough.mp4

# 36-frame 360° path-traced turntable directly as AV1 MP4 (reuses spatial grid across all frames)
cargo run --release -p eutactic-app -- \
  --preset orthogonal-gears --pathtrace \
  --width 1280 --height 720 --spp 32 --frames 36 --fps 24 \
  --render-turntable ./gears_turntable.mp4

# Real-time Studio PCF shadow still of a declarative recipe in Ball & Stick style (optional --palette studio|jmol|msep|pubchem|colorblind)
cargo run --release -p eutactic-app -- \
  --recipe examples/recipes/molecular_pump.eutactic.toml \
  --studio --ball-and-stick --palette colorblind --width 1920 --height 1080 --render-still ./pump_studio.png
```

### Browser (`wasm32`) Authoring I/O & Standalone Sculpted Part Reuse

- **Full Browser File I/O & Drag-and-Drop:** Drop `.mmp`, `.pdb`, `.xyz`, `.mol2`, `.data`, `.cif`, `.gro`, `.sdf`, `.eutactic.toml`, `.eutactic`, `.dcd`, `.lammpstrj`, or `.edelta` files straight onto the WebGPU viewport (or use the File / Inspector pickers). All CPU-heavy builds, DRC/DFM checks, and sweeps run off-main-thread inside a COOP/COEP-free dedicated Web Worker (`web/worker.js`), while `>= 1,500`-atom FIRE relaxation, 300 K MD, and `F9` path-traced stills run asynchronously on WebGPU.
- **Bottom-Up Sculpted Parts → Top-Down Recipes:** Use **`Sculpt (S)`** live-FIRE local dragging and the Inspector **Nanomechanics Motif Palette** (*Adamantane*, *Diamantane*, *DCB6Ge*, *Ethynyl Radical*, *Ortho-Benzyne*, *(5,5) CNT Stub*, *Alkyne Linker*, *Fluorosilane Anchor*) + **Settle Local**, then click **Export Part (`.mmp` / `.mol2`)** to save only the selected sculpted part and reference it inside any `.eutactic.toml` assembly via `kind = "import"` (or embed it with `inline_content` for zero-disk browser recipes).

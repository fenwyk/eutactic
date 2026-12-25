# `eutactic` — Architecture & M1 Specification

> **Repository:** `<workspace>/eutactic` (`fenwyk` namespace, companion to `../steric`)  
> **Goal:** Build a code-first, GPU-native atomic CAD workbench for diamondoid nanomechanics and atomically precise manufacturing (APM)—bridging parametric crystal geometry, automatic passivation & Atomic DRC, interactive GPU relaxation, LAMMPS/OpenMM/MLIP verification, and `steric` PDK cell calibration.

---

## 1. Workspace Split & Crate Boundaries

Clean 4-crate Cargo workspace (`edition = "2024"`, `unsafe_code = "forbid"`, `[profile.release] lto = "thin"`):

```text
eutactic/
├── Cargo.toml
├── clippy.toml
├── crates/
│   ├── eutactic-core/   # Crystal frames, 64B Atom IR, analytic CSG, passivation, mates, Atomic DRC
│   ├── eutactic-phys/   # WGSL FIRE minimizer & cell-list LJ (M2), LAMMPS/OpenMM/EXTXYZ/steric I/O
│   ├── eutactic-cad/    # Parametric part builders, standard-part library, headless CLI (`eutactic`)
│   └── eutactic-app/    # Interactive 3D workbench (lumina-ui 0.3 + wgpu 31 impostor foreign_viewport)
└── docs/
    ├── M1_SPEC.md
    ├── ROADMAP.md
    └── PRIOR_ART_AUDIT.md
```

- **`eutactic-core`** has **zero GPU, UI, or OS dependencies**. Compiles cleanly to native desktop, headless CI, and `wasm32-unknown-unknown`. Enforces strict geometry lints (`indexing_slicing = "deny"`, `cast_* = "warn"`).
- **`eutactic-phys`** depends only on `eutactic-core` (plus optional `wgpu` feature for M2 WGSL compute kernels). In M1 it ships the deterministic LAMMPS (`data` + `in.lmp`) and EXTXYZ exporters plus trajectory/energy parsers.
- **`eutactic-cad`** depends on `eutactic-core` and `eutactic-phys`. Owns composable parametric builders (`BearingSpec`, `StrutSpec`, `BlockSpec`) and the headless CLI binary (`eutactic`).
- **`eutactic-app`** depends on `eutactic-core`, `eutactic-phys`, `eutactic-cad`, `lumina-ui 0.3`, `lumina-engine 0.3`, `wgpu 31`, and `glam`. Renders directly to a shared-device `foreign_viewport` texture with zero CPU readback.

---

## 2. Outside-In User Workflow Gate

1. **Consumer tiers:**
   - **Rust library (`eutactic-core` / `eutactic-cad`):** Compose diamondoid/CNT subassemblies programmatically, run passivation + Atomic DRC, inspect strain/clearances, export LAMMPS/EXTXYZ decks.
   - **Headless CLI / CI (`eutactic`):** `eutactic build`, `eutactic drc`, `eutactic export-lammps`, `eutactic verify`—fully silent (zero window creation), deterministic exit codes, JSON diagnostics for CI and agent workflows.
   - **Desktop Workbench (`eutactic-app`):** Native macOS/Linux/Windows interactive 3D viewport (`1M+` atoms at 60 fps), parametric inspector, clickable Atomic DRC panel, cross-section slicing, and one-click LAMMPS export.
   - **Browser Demo (`wasm32` WebGPU):** Same `eutactic-app` targeting WebGPU for zero-install inspection of built-in bearings, struts, and `PDK` cells.
2. **Coexistence & clean boundaries:**
   - Zero global mutable state, zero static RNG, zero global tracing subscriber in library crates. Every generator takes explicit parameters and returns immutable `Assembly` snapshots + structured `DrcReport`.
   - `eutactic-app` integrates cleanly with `lumina-ui` light/dark themes, native macOS menu bar, and standard viewport pointer/key routing.
3. **Zero-config defaults + domain extensibility:**
   - Launching `eutactic-app` boots directly into a crisp, sunlit 3D view of the **M1 Reference Sleeve Bearing** (~10k atoms: H-passivated cubic-diamond housing + concentric chiral CNT shaft with `0.35 nm` radial van der Waals clearance), with live DRC badge (`0 errors`), clearance readout, and cross-section cutaway ready immediately.
   - Custom unit cells `(a, b, c, α, β, γ)`, custom covalent motifs, and custom element/passivation palettes are first-class data values—never hardcoded to diamond alone.
4. **Operational loops beyond happy-path demos:**
   - **Atomic DRC loop:** Every edit runs deterministic DRC (dangling bonds, concave H clashes, ring strain, vdW clash/interference/backlash bands, cold-weld radical proximity) and highlights failing atoms directly in 3D.
   - **Cancel-safe background worker:** Geometry evaluation and fill run off the UI thread with a hard `max_atoms` circuit breaker (default `5_000_000`) and instant cancellation when an upstream parameter changes.
   - **Ground-truth round-trip:** Export any assembly to LAMMPS, run NVE/NVT thermal stability, and assert zero bond breakage and bounded drift in CI.
5. **First-person live feel (M1 verification gate):**
   - Exercise live orbit/pan/zoom on a `1_000_000`-atom diamondoid test scene (`≥ 60 fps` on desktop GPU), atom/subassembly hover & click picking, X/Y/Z cutaway sliders, two-sided cutter volume preview, light + dark themes, and live parameter tweaking on the sleeve bearing before declaring M1 complete.

---

## 3. M1 Core Data Model (`eutactic-core`)

### 3.1 Units & Coordinate Convention

- **Length:** Ångströms (`Å`, `1 Å = 0.1 nm = 1e-10 m`) internally in `f64` for exact crystallographic math; UI displays `nm` or `Å` cleanly and exports exact `metal` (`Å`, `eV`, `ps`) or `real` (`Å`, `kcal/mol`, `fs`) LAMMPS units.
- **Angles:** Degrees in public specs/UI, radians internally.
- **Transforms:** Explicit split between:
  - `CrystalFrame` — lattice basis `(a, b, c, α, β, γ)` + exact integer Miller plane `(h, k, l)` and direction `[u, v, w]` helpers.
  - `RigidTransform` — arbitrary real-space `(translation_angstrom: DVec3, rotation: DQuat)` for independent mechanical subassemblies (rotating shafts, telescoping sleeves, articulated links).
  - *No sticky symmetry taint flags:* sub-lattice compatibility is verified directly at merge/stitch boundaries by testing exact atomic coincidence within tolerance.

### 3.2 Cache-Line-Locked `Atom` Layout (`64` bytes)

`Atom` is locked to exactly **1 CPU cache line (64 bytes)** with a compile-time size assertion:

- `pos: [f64; 3]` (`24 B`) — real-space position in `Å` (`f64` avoids lattice drift on `100+ nm` parts).
- `bonds: SmallVec<[InlineBond; 4]>` (`24 B` with `smallvec/union` feature explicitly enabled in workspace `Cargo.toml`, where `InlineBond` packs `target: u32` + `order_and_flags: u8` into `5–8 B` or `u32` target + separate bond-order nibble in `u32`). *Exact packed layout verified via `const _: () = assert!(size_of::<Atom>() == 64);` during M1 implementation.*
- `element: Element` (`u8` explicit enum: `C, H, Si, Ge, N, O, F, S, P, Al, ...`).
- `hybridization: Hybridization` (`u8` explicit enum: `Sp3, Sp2, Sp, Terminal, Unassigned`).
- `flags: AtomFlags` (`u16` bitfield: `FROZEN`, `PASSIVANT`, `RECONSTRUCTED`, `SURFACE`, `ACTIVE_SITE`).
- `part_id: u16` — stable subassembly ID (used for kinematic grouping, inter-part clearance checks, and rendering colors).
- `stable_id: u32` — deterministic ID assigned *before* passivation so toggling surface chemistry never scrambles upstream atom references.

### 3.3 Analytic Half-Space / SDF Crystal Clipping

Instead of polygon-mesh BSP CSG (which fails on near-unit crystallographic vectors), crystal volumes are represented as an **analytic CSG tree (`VolumeExpr`)** evaluated directly in `f64`:

- **Primitives:**
  - `MillerHalfSpace { plane: MillerPlane, offset_d_spacings: f64 }` — exact inequality $\mathbf{n}_{hkl} \cdot \mathbf{p} \le d$.
  - `MillerSlab`, `FacetedPolyhedron` (convex intersection of Miller half-spaces), `Box`, `Cylinder`, `Sphere`, `Cone`, `Tube`.
- **Combinators:** `Union`, `Intersect`, `Difference`, `Offset` (chamfer/shell inflation), `Transform`.
- **Safety invariant:** Every `materialize(lattice, motif, volume, budget)` call first computes a conservative finite bounding box (or rejects unbounded/semi-infinite expressions with `MaterializeError::UnboundedVolume` unless an explicit clip domain is provided) and checks `estimated_atoms <= budget.max_atoms` *before* allocating.

### 3.4 Supported M1 Lattices & Nanotube Generators

1. **Cubic Diamond** (`Fd-3m`, default `a = 3.567 Å`, C–C bond `1.544 Å`, also parameterized for `Si` `5.431 Å`, `Ge` `5.658 Å`, `3C-SiC` `4.3596 Å`).
2. **Lonsdaleite / Hexagonal Diamond** (`P6_3/mmc`, `a = 2.522 Å`, `c = 4.119 Å`).
3. **Arbitrary General Unit Cell** `(a, b, c, α, β, γ)` + user-defined fractional-coordinate covalent motif.
4. **Chiral Carbon Nanotube (`CntSpec { n, m, length_angstrom, cap: CapMode }`)** — exact rolled graphene coordinates, seamless periodic seam closure, optional H-passivated open rims or hemisphere fullerene caps (for M1 shafts and telescoping sleeves).

### 3.5 Virtual-Carbon Passivation & `(100) 2×1` Reconstruction

Surface chemistry runs as an explicit, compositional pipeline on top of the immutable base crystal (never mutating base `stable_id`s):

1. **Bond-graph inference & under-coordination scan:** Compute expected covalent valence per element/hybridization; identify all under-coordinated surface sites and exact tetrahedral/trigonal missing-bond unit vectors.
2. **Optional `(100) 2×1` diamond dimer reconstruction:** Detect adjacent `(100)` dihydride-clash rows (two dangling bonds per surface C pointing toward a neighboring C's dangling bond at ~2.52 Å spacing), pair them into `C=C` / strained `C–C` surface dimers along the chosen dimer-row orientation, and mark `AtomFlags::RECONSTRUCTED`.
3. **Virtual-carbon concave clash detection (avoiding the `#81` trap):**
   - Before placing passivant atoms, project **virtual carbon extensions** (`d = 1.544 Å`) along every remaining dangling bond vector.
   - Insert all virtual carbons into a deterministic spatial hash grid (`O(N)`).
   - Coinciding virtual carbons (`dist < 0.35 Å`) pinpoint exact **2-fold concave edge**, **3-fold concave corner**, and **4-fold single-vacancy** H-overcrowding sites *before* any H atom is placed.
   - Configurable resolution policy per region: `FillWithElement(C | O | N)` (bridges the concave pocket cleanly and emits a DRC `ConcaveBridge` advisory), `PruneHost` (carves back the single protruding host atom cleanly), or `FlagOnly`.
4. **Region-scoped passivation:** Apply element passivation (`H`, `F`, `OH`, or `Bare` for intentional active sites) per `VolumeExpr` / `FacetSelector`, placing passivants at exact equilibrium bond lengths (`C–H = 1.09 Å`, `C–F = 1.35 Å`) with `AtomFlags::PASSIVANT`.

### 3.6 Atomic DRC Engine (`DrcReport`)

Every assembly produces a deterministic, structured `DrcReport` with exact atom indices, world coordinates, severity (`Error`, `Warning`, `Advisory`), and plain-language remediation hints:

| Rule | Severity | Criterion |
| :--- | :--- | :--- |
| `DanglingValence` | Error | Non-active-site atom with unsatisfied valence after passivation |
| `OverCoordinated` | Error | Atom exceeding maximum covalent valence |
| `IntraPartStericClash` | Error | Non-bonded atom pair within same part closer than `0.70 × (r_vdw_i + r_vdw_j)` (catches missed H overcrowding) |
| `InterPartHardClash` | Error | Atom pair across distinct subassemblies closer than `0.24 nm` (`2.4 Å`) |
| `InterPartHighDrag` | Warning | Sliding-mate pair in `0.24–0.31 nm` high-repulsion band |
| `SlidingClearanceLoose` | Advisory | Sliding-mate minimum gap `> 0.45 nm` (excessive radial/axial backlash) |
| `ColdWeldHazard` | Error | Two bare radical/active-site atoms on *different* parts within `0.45 nm` |
| `BondLengthStrain` | Warning | Covalent bond stretched/compressed `> 10%` from equilibrium |
| `BondAngleStrain` | Warning | Covalent angle deviated `> 15°` from ideal hybridization |
| `SmallRingStrain` | Advisory | 3- or 4-membered covalent rings flagged unless explicitly whitelisted |

### 3.7 Kinematic Mates & Subassembly Metadata (M1 Foundation for M2)

Even before M2 adds live GPU relaxation, M1 models assemblies as a tree of named `Part`s connected by explicit `KinematicMate` descriptors:
- `Fixed`, `Revolute { axis_origin, axis_dir }`, `Prismatic { axis_dir, stroke_min, stroke_max }`, `Helical { axis_origin, axis_dir, pitch }`.
- M1 supports **geometric pose scrubbing** (e.g., rotating the sleeve-bearing shaft `0° → 360°` or translating a piston along its prismatic axis) while recomputing inter-part vdW clearance & DRC live in `< 5 ms`.

---

## 4. M1 Rendering & Workbench (`eutactic-app`)

### 4.1 Analytical Ray-Impostor `wgpu 31` Renderer

- **Zero mesh tessellation:** Upload a compact GPU storage buffer of `GpuAtom { pos_radius: [f32; 4], color_flags: u32, part_id: u32, metric: f32, _pad: u32 }` (`32 B/atom` → `1M` atoms = only `32 MB` VRAM) and `GpuBond` instances.
- **Vertex + Fragment shader:** Draw 1 camera-facing billboard quad per atom (instanced); fragment shader solves exact ray–sphere intersection in view space, writes exact `frag_depth`, computes crisp analytic normal + soft studio lighting + depth-darkened ambient occlusion / silhouette rim. Bonds render via exact ray–cylinder impostors.
- **Two-sided volume/cutter preview:** Analytic `VolumeExpr` preview proxies render both front and back faces with distinct interior coloring so the camera never goes blind inside a cutter.
- **GPU ID picking (native) & spatial-hash ray picking (WASM):** Click any atom or part to inspect element, coordinates, coordination, bonds, part ID, and attached DRC findings.
- **Viewport lenses:**
  1. `Element (CPK)`
  2. `Part / Subassembly`
  3. `Clearance Map` (inter-part nearest-neighbor distance color ramp: red `< 0.25 nm`, amber `0.25–0.32 nm`, emerald `0.32–0.40 nm`, slate `> 0.45 nm`)
  4. `DRC Highlights` (dims healthy atoms, glows violations)

### 4.2 Workbench Layout & Design System (`lumina-ui`)

All UI chrome, layout contracts, input ergonomics, plain-language copy, and headless + MCP verification rules follow [UI_DESIGN_SYSTEM.md](UI_DESIGN_SYSTEM.md) (Studio Light / Studio Dark warm-stone theme with warm amber accent, zero hardcoded hex/font-size literals, Lucide-style vector SVGs, `.monospace().tabular_nums()` on all numeric readouts, `columns([...])` for multi-column splits, `StateStore` scoped by selection, `dialog_shell` for Export/Preferences modals, `web_time::Instant` for `wasm32`, and zero non-functional M2–M5 placeholder controls):

- **Menu Bar & Studio Toolbar:** Native macOS / drawn Linux & Windows menu bar + compact toolbar with built-in preset selector (`Select::in_toolbar()`), Lens selector, X/Y/Z cutaway toggle, Reset Camera button, DRC status pill (`0 Errors · 0 Warnings`), and primary `Export to LAMMPS…` button.
- **Left Sidebar (`columns` + `split_view`):** Resizable assembly & part tree with visibility toggles and Up/Down keyboard navigation.
- **Right Inspector (`with_control_size(ControlSize::Small)`):** Live parametric `NumberInput` fields (bearing radii, CNT `(n, m)`, length, `(100) 2×1` dimer reconstruction toggle, passivation species), kinematic mate scrubber sliders, and selected-atom properties.
- **Collapsible Bottom Drawer & 24px Status Bar:** Clickable **Atomic DRC** table (plain-language findings; clicking a row frames the offending atoms in 3D), build timing stats, atom count, unit toggle (`nm` / `Å`), theme toggle (`Follow OS` / `Light` / `Dark`), and FPS readout.
- **Modular layout (`< 1,000` lines/file):** Split across `theme.rs`, `icons.rs`, `workspace.rs`, `inspector.rs`, `drc_panel.rs`, `export_dialog.rs`, `renderer.rs`, `camera.rs`, `platform_io.rs`, `worker.rs`, with `devtools = ["lumina-ui/devtools"]` and `headless = ["lumina-ui/headless"]` wired from day one.

---

## 5. M1 Built-In Presets & Stopping-Rule Verification Gates

M1 is **done** only when every gate below passes automatically (and live interactive feel is verified):

1. **Cache-Line & Lint Gate:**
   - `const _: () = assert!(size_of::<Atom>() == 64);` passes; `cargo clippy --workspace --all-targets -- -D warnings` passes with `unsafe_code = "forbid"` and zero `unwrap`/`expect`/`panic` outside tests.
   - `cargo check --target wasm32-unknown-unknown --workspace` passes with zero warnings.
2. **Passivation & Concave-Corner Gate:**
   - L-shaped and U-channel cubic-diamond test parts with `(100)`, `(110)`, and `(111)` concave edges passivate cleanly via virtual-carbon clash detection with **0 `DanglingValence`**, **0 `IntraPartStericClash`**, and deterministic base `stable_id` invariance when toggling passivation on/off.
3. **Circuit-Breaker & Unbounded-Volume Gate:**
   - Attempting to materialize an unbounded half-space returns `MaterializeError::UnboundedVolume` immediately without allocation; exceeding `budget.max_atoms` aborts cleanly in `< 10 ms`.
4. **M1 Hero Assembly — Diamondoid/CNT Sleeve Bearing (~10k atoms) Ground-Truth Gate:**
   - `eutactic build --preset sleeve-bearing` produces a ~10k-atom H-passivated cubic-diamond housing + concentric chiral CNT shaft with `0` DRC errors, `0.33–0.38 nm` radial vdW clearance across a full `360°` mate rotation, and exports a runnable LAMMPS `AIREBO` / `Tersoff+LJ` deck (`eutactic export-lammps`).
   - Running the exported deck in **LAMMPS** for **10 ps at 300 K** completes with **zero covalent bond breakage, zero shaft-housing cold welding, and continuous smooth rotation** (verified and archived as a golden CI fixture).
5. **1M-Atom Rendering & Live-Feel Gate:**
   - `eutactic-app` loads a `1_000_000`-atom diamondoid lattice benchmark at **≥ 60 fps** on desktop GPU (zero CPU texture readback), with working orbit/pan/zoom, atom picking, cutaway slicing, DRC focus jump, and silent headless CLI (`0` window flash).

# Prior-Art Audit & Architectural Lessons (`eutactic`)

> **Audit date:** 2026-12-25  
> **Purpose:** Document the existing molecular/atomic CAD landscape, verify where `eutactic` sits relative to both `../steric` and [`atomCAD/atomCAD`](https://github.com/atomCAD/atomCAD), and capture concrete engineering pitfalls from real issue trackers so `eutactic` avoids them by construction.

---

## 1. Where `eutactic` Sits vs. `steric`

| Axis | `steric` (Mechanical SPICE + EDA) | `eutactic` (Atomic CAD + Nanomechanics) |
| :--- | :--- | :--- |
| **Silicon analogy** | SPICE + Yosys + OpenROAD | TCAD + Standard-Cell Layout + SolidWorks |
| **Degrees of freedom** | `1` DOF per lumped rod/linkage (`10³–10⁶` rods) | `3` DOF per atom (`10³–4×10⁶` atoms) + bond graph |
| **Geometry kernel** | Analytic boxes/pins/cams + $C^1$ config-space SDFs | Crystal frames, analytic half-space CSG, CNTs, surface chemistry |
| **In-editor physics** | BAOAB Langevin + First-Law audit + coupled flywheel | WGSL FIRE minimization + vdW clearance audit + constrained PMF |
| **Primary outputs** | Synthesized reversible CPUs, Landauer sweeps, macro STLs | Verified LAMMPS/OpenMM/MLIP decks, mechanical arms, **`steric` PDK cells** |
| **Shared stack** | Rust, `lumina-ui`, `wgpu 31` (`foreign_viewport`), `wasm32`, WGSL | Same UI/GPU/WebGPU/Rust shell; separate repo & clean JSON PDK seam |

---

## 2. Ecosystem Snapshot

- **`NanoEngineer-1` (Nanorex, mid-2000s):** First GUI CAD built for diamondoid gears, bearings, and logic rods; proved the workflow concept, then went unmaintained and bit-rotted.
- **`SAMSON` / `Avogadro2` / `Materials Studio` / `QuantumATK`:** Strong for small molecules, drug discovery, polymers, and crystal slabs; lack kinematic multi-part assembly, sliding-clearance DRC, and interactive nanomechanical actuation.
- **DNA Origami CAD (`caDNAno`, `MagicDNA`, `oxView`):** The one nanoscale domain with mature CAD + coarse-grained physics—because wet-lab DNA synthesis exists today and funded the tooling.
- **Philip Turner's *Molecular Renderer*:** Code-first (Swift) hardware-accelerated diamondoid builder/renderer/simulator; proves programmatic diamondoid compilation + GPU simulation scales well on consumer hardware.
- **`atomCAD` (`github.com/atomCAD/atomCAD`):** The closest active open-source diamondoid CAD project (audited in detail below).

---

## 3. Deep Audit of `atomCAD/atomCAD` (Snapshot: 2026-12-25)

### Project Health & Stack
- **Org & license:** Machine Phase Systems (`MPL-2.0`), 55 stars, 14 forks.
- **Contributors:** Effectively a **1-dev + 1-power-user** project (`nadam601`: 2,587 commits = 99.3%; four minor contributors at 2–8 commits each; `mechadense` filed 161 of 168 open issues and built `demolib`).
- **Activity:** Last tagged GitHub release was `v0.3.0` (`2026-03-23`), while `main` remained actively developed through `2026-10-30` (6-crate Rust split, `atomcad-cli`, AI edit workflows, Sugiyama node-graph layout). However, both open community PRs (`#277`, `#278`) have sat untouched since March 2026.
- **Stack:** Flutter/Dart frontend + `flutter_rust_bridge 2.10` (489 FFI bindings) + Rust backend (`wgpu 23`, vendored `csgrs`) + visual functional node-network language (`.cnnd`).

### Why `eutactic` Is a Separate Project (Not Upstream PRs)
1. **Different core mission:** `atomCAD` is a static lattice-constrained crystal compiler (no kinematic mates, sliding-bearing tolerances, multi-body actuation, MD trajectory loops, or `steric` PDK calibration; only 2 placeholder `Simulation` issues).
2. **Stack incompatibility:** Contributing requires adopting Flutter + FRB + CPU-readback `wgpu 23` + a visual programming language, whereas `eutactic` builds directly on zero-copy `lumina-ui` + `wgpu 31` (`foreign_viewport`) + WGSL compute + `wasm32`.
3. **Solo-owner governance:** Single-author company repo with stalled external PRs is not a viable host for a divergent physics-in-the-loop architecture.

---

## 4. Six Concrete Pitfalls Extracted from `atomCAD`'s Issue Tracker

Every design rule below traces directly to real failure modes recorded in `atomCAD`'s 168 open issues and `rust/Cargo.toml`:

| # | `atomCAD` Evidence | Root Failure Mode | `eutactic` Mitigation by Construction |
| :--- | :--- | :--- | :--- |
| **1** | `#81`, `#205`, `#346` | Naive H-passivation causes 2/3/4-way H steric clashes at concave corners; toggling passivation mutates downstream atom IDs; monolithic `materialize` node blocks region-specific surface chemistry. | **Virtual-carbon extension + spatial-hash clash detection** before placing passivants (excluding `(100)` dimer rows); immutable base `stable_id`s; compositional, region-scoped passivation passes. |
| **2** | `#85`, `#132`, `#185`, `#342` | Deleting an upstream cutter plane produces a semi-infinite volume; synchronous `atom_fill` freezes the app and loses unsaved edits; single-sided backface rendering blinds the camera inside cutters. | **Cancellable background worker** + explicit `UnboundedVolume` rejection + hard `max_atoms` circuit breaker; **two-sided cutter preview** with distinct interior tint & bounding-sphere clip. |
| **3** | `#107`, `#149`, `#163`, `#175`, `#186`, `#339`, `#377` | Visual node graphs require re-inventing closures, zones, records, parameter threading, and Sugiyama wire-routing (absorbing months of UI work) while power users still ask for Rhai scripting (`#107`), text projections (`#175`), and direct 3D editing (`#163`/`#167`). | **Code-first parametric Rust/recipe builders** + direct 3D gizmos, live parameter sliders, and clickable DRC markers. Zero visual wire-spaghetti language. |
| **4** | `#373`, `#393`, `#400` | Tracking broken crystal symmetry via sticky taint flags rejects valid multi-step edits that pass through an intermediate off-lattice state before landing back on-lattice. | **No sticky taint flags.** Verify sub-lattice coincidence geometrically at stitch boundaries; explicitly separate `CrystalFrame` transforms from real-space `RigidTransform` subassemblies. |
| **5** | `rust/Cargo.toml`, `#153`, `#118` | Polygon-mesh BSP CSG (`csgrs`) breaks on near-unit crystal vectors (`1e-8 → 1e-6` fork); Flutter forces GPU→CPU→GPU texture copy (`#153`) & flashes a black CLI window (`#118`); crate split without `lto = "thin"` regressed 1.07M-atom perf by **2.1×**; losing `smallvec/union` bloated `Atom` from **64 B → 72 B**. | **Analytic half-space / SDF crystal clipping** (no mesh BSP); zero-copy `lumina-ui` + `wgpu 31` `foreign_viewport` + truly headless CLI; `lto = "thin"` in root `[profile.release]`; compile-time `assert!(size_of::<Atom>() == 64)` with explicit `smallvec/union`. |
| **6** | `#432`, `#172`, `#171`, `#159`, `#133`, `#139` | Live minimization, strain visualization, frozen-atom tags, RMSD/trajectory analysis, and golden `.mol`/geometry regression tests were deferred until late. | `AtomFlags::FROZEN`, Atomic DRC, and golden LAMMPS verification in **M1**; live WGSL FIRE minimization + strain heatmap + PMF scrubbing in **M2**. |

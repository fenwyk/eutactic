# `eutactic` — Phased Roadmap (M1–M12 & Physics Parity)

> **Vision:** Close the physical-to-circuit vertical stack for atomically precise manufacturing (APM): author and verify `10³–4×10⁶`-atom nanomechanical assemblies on a home workstation at interactive `60 fps` with quantitative atomistic parity against `LAMMPS` / `ORB-v3` / `SAMSON`, feed calibrated physical cell parameters up into `../steric` for chip-scale reversible mechanical computing, and design fully verified 6-DOF nanomechanical manipulators and molecular machines.

---

## Execution Graph

```text
M1 (Crystal Kernel + Virtual-Carbon Passivation + Atomic DRC + 1M-Atom Impostor Viewport)
  └─► M2 (Live WGSL FIRE Minimizer + UFF/MM3 Typing + Interactive Kinematic Mates & PMF)
        ├─► M3 (Parametric Nanomechanics Library + Closed-Loop `steric` PDK-0/PDK-1 Bridge)
        └─► M4 (Generalized 6-DOF 20–30 nm Mechanical Arm Showcase: ~150k–300k Atoms)
              └─► M5 (Atomic DFM 5-Axis Accessibility + Multiscale Reactive Sub-Box Coupling)
                    └─► M6–M12 (Declarative Recipes, Two-Scale Δ-NN GPU Solver, 300 K MD,
                                6×6 Stiffness, Additive Nanofactory CAM, Visual CAD & Round-Trip)
                          └─► Physics Parity Phases 1–4 (Δ-NN Pair LUTs + Wolf/DSF + r-RESPA,
                                Unconstrained 6-DOF DLM Bearings, Auto-Calibrated Compliance &
                                Craig–Bampton Modal Elasticity, Explicit 6-DOF Working Fluids)
```

---

## M1 — Crystal Kernel, Passivation, Atomic DRC & Impostor Viewport *(Complete)*

See [M1_SPEC.md](M1_SPEC.md) for the complete specification.

- **Core:** 64-byte cache-line-locked `Atom`, cubic diamond / lonsdaleite / general unit-cell / chiral CNT `(n, m)` generators, analytic half-space / SDF crystal clipping, `(100) 2×1` dimer reconstruction, virtual-carbon concave-clash passivation, region-scoped surface chemistry, and deterministic `DrcReport`.
- **Execution safety:** Cancellable background worker + hard `max_atoms` circuit breaker + explicit `UnboundedVolume` rejection.
- **Workbench & CLI:** `lumina-ui` + `wgpu 31` zero-copy analytical ray-impostor renderer (`≥ 60 fps` at `1M` atoms), CPK/Part/Clearance/DRC lenses, silent headless CLI, LAMMPS & EXTXYZ export.
- **Gate:** ~10k-atom diamondoid/CNT sleeve bearing passes `0`-error DRC and survives a 10 ps 300 K LAMMPS run with zero bond breakage or seizure.

---

## M2 — Live WGSL GPU Minimizer & Interactive Kinematic Mates *(Complete)*

**Problem solved:** Geometry + static vdW clearance alone cannot catch subtle lattice strain, bond-angle buckling, or sliding energy-corrugation traps. M2 puts real physics directly inside the CAD loop on the same `wgpu 31` device as the renderer (zero CPU↔GPU copy).

1. **Automated Covalent Force-Field Typing (`eutactic-phys`):**
   - Deterministic valence/hybridization typing for the nanomechanics palette (`C, H, Si, Ge, N, O, F`) targeting UFF/MM3-class fixed-topology bonded potentials (harmonic/quartic stretch, harmonic/cosine bend, periodic torsion, out-of-plane inversion) + non-bonded Lennard-Jones 12-6 / Buckingham steric contacts.
   - Explicit `AtomFlags::FROZEN` support so anchors, actuator collars, and boundary slabs stay pinned during relaxation.
2. **WGSL Compute Solver (`eutactic-phys/gpu`):**
   - Uniform spatial-grid cell list built in WGSL + zero-scatter force gather for bonded terms and non-bonded LJ pairs.
   - **FIRE (Fast Inertial Relaxation Engine)** minimizer and damped Langevin MD running in WGSL compute shaders, writing directly into the renderer's `GpuAtom` storage buffer.
   - Exact CPU `f64` reference oracle in CI (`f32` WGSL forces & relaxed energies verified against CPU `f64` within bounded tolerance).
   - **Target scale:** Interactive live relaxation on `100k–500k` atoms on a desktop RTX-class GPU (`10k–50k` atoms on integrated/WebGPU).
3. **Live Strain Heatmap & Kinematic PMF Scrubbing (`eutactic-app`):**
   - New viewport lens: **Per-Atom Strain Energy (`eV/atom`)** and **Residual Force Magnitude (`eV/Å`)**.
   - Scrub any `Revolute` / `Prismatic` / `Helical` mate while running live constrained FIRE relaxation at each step to plot the real **potential of mean force (PMF) / sliding corrugation barrier** directly in the workbench.
4. **Verification Gate (M2):**
   - Rotating the M1 sleeve bearing `0° → 360°` or sliding a nested multi-wall CNT telescoping sleeve live in `eutactic-app` reproduces a LAMMPS fixed-topology reference PMF curve within `< 5%` RMS error.
   - Per-atom strain heatmap visibly flags intentional bond-angle defects and strained 3/4-member rings.

---

## M3 — Parametric Nanomechanics Library & Closed-Loop `steric` PDK Bridge *(Complete)*

**Problem solved:** Turns `eutactic` from a bearing/block workbench into a reusable nanomechanical standard-part catalog that physically grounds `../steric`'s reduced-order PDKs.

1. **Parametric Standard-Part Library (`eutactic-cad`):**
   - Concentric diamondoid/CNT sleeve bearings (auto-selecting nearest valid chiral `(n, m)` pair for a requested radial clearance `0.32–0.38 nm`).
   - Multi-stage telescoping CNT/diamondoid linear actuators with mechanical hard stops.
   - Compliant flexure / universal joints (diamondoid spring hinges and CNT pin joints).
   - Involute-quantized planetary gear & rack-and-pinion templates (diamondoid + strained-ring tooth profiles validated via M2 FIRE relaxation).
   - **Physical `steric` Standard Cells:**
     - `PDK-0` diamondoid sliding rod + beveled steric lock knob (~10k–20k atoms).
     - `PDK-1` Merkle 4-bar rotary linkage / flexure pivot (~15k–30k atoms).
2. **Automated `steric-calibrate` Pipeline (`eutactic-phys`):**
   - One-command CLI (`eutactic calibrate-steric --cell pdk0-interlock --out calibrated.json`): generates a 2D sliding/rotary sweep deck, invokes LAMMPS (`AIREBO` / `Tersoff+LJ`) or M2 GPU solver, fits compact $C^1$ steric stiffness, bevel radius, effective mass, and phonon-drag coefficients, and emits `steric-calibrate`-compatible JSON with full provenance metadata.
   - Round-trip trajectory importer (`LAMMPS dump` / `DCD` / `EXTXYZ`) with timeline playback, RMS thermal-jitter envelopes, and RMSD structural diffing.
3. **Verification Gate (M3):**
   - Physical `PDK-0` rod+knob cell and `PDK-1` rotary cell pass zero-error Atomic DRC, complete LAMMPS PMF & phonon-drag calibration, and drive a verified `steric-sim` reversible Fredkin gate / `rev_alu4` simulation with zero regression.

---

## M4 — Generalized 6-DOF Mechanical Arm Showcase (~150k–300k Atoms) *(Complete)*

**Problem solved:** Demonstrates full-assembly nanomechanical engineering at a scale practical on a home workstation—a complete 6-DOF positional manipulator rather than isolated single-component demos.

1. **Architecture — 20–30 nm Diamondoid/CNT Stewart Platform (Hexapod):**
   - Six telescoping diamondoid/CNT linear actuator struts linking a stiff diamondoid base ring to an end-effector platform through 12 compliant universal/ball-flexure joints, plus a standardized interchangeable tool-tip mount.
   - Why Stewart platform over a serial elbow arm: dramatically higher stiffness-to-atom-count ratio, lower tip thermal RMS jitter ($\sqrt{k_B T / k}$), and symmetric load distribution across all 6 actuators.
2. **Multi-Stage Simulation Workflow (Home GPU Tractable):**
   - Assemble and passivate the full ~150k–300k atom hexapod in `eutactic-cad` (`0` DRC errors).
   - Relax the full assembly interactively with M2 WGSL FIRE (`< 10 s` on desktop GPU).
   - Export a **fixed-topology bonded + LJ** deck (`OpenMM` / `LAMMPS GPU mixed-precision`, $\Delta t = 1\text{–}2\text{ fs}$) driving the 6 actuator collars through a **10–20 nm pick-and-place trajectory at 1–5 m/s** (`2–10 ns` simulated time — runnable in hours on a single desktop GPU).
   - Import the full trajectory back into `eutactic-app` to animate the sweep and quantify:
     - End-effector **3D RMS thermal positional jitter** (target `< 0.05 nm` at 300 K)
     - 6×6 end-effector **stiffness / compliance tensor**
     - Per-strut **bearing friction, stick-slip, and thermal rise**
3. **Verification Gate (M4):**
   - Full ~200k-atom 6-DOF Stewart platform completes a 10 nm 3D sweep at 300 K with zero covalent bond breakage, zero bearing seizure, quantified sub-ångström tip jitter, and interactive trajectory playback in `eutactic-app`.

---

## M5 *(Stretch)* — Atomic DFM & Multiscale Reactive Sub-Box Coupling *(Complete)*

**Problem solved:** Bridges non-reactive mechanical kinematics (`eutactic` + bonded MD) with actual covalent bond-making/bond-breaking chemistry (diamond mechanosynthesis) and manufacturability checks.

1. **M5a — Atomic DFM (5-Axis Toolpath Accessibility Check) *(Complete)*:**
   - Given a target passivated structure and a library of mechanosynthetic tooltip envelopes (`DCB6Ge` dimer tip, `H-Abstraction` radical tip, `H-Donation` passivation tip), verifies whether collision-free 5-axis approach trajectories can reach every exposed surface site in **Final-State** or **Layer-by-Layer (`+Z`)** additive growth modes (`eutactic-core::dfm`, `eutactic dfm` CLI, and `Atomic DFM (Reach)` 3D lens + drawer tab).
2. **M5b — Multiscale Reactive Sub-Box Bridge *(Complete)*:**
   - Extracts a calibrated ~300–1,500 atom active sub-box (end-effector tool tip + target diamond workpiece patch) with discrete graph-convexity boundary closure, automatic severed-bond H capping, and harmonic boundary springs calibrated to the M4 arm's `6×6` Cartesian stiffness tensor (`eutactic-core::subbox`, `eutactic-phys::{reactive, mlip_client}`, `eutactic-cad::reactive_subbox`, `eutactic reactive-subbox` CLI).
   - Drives reactive bond-making/breaking live via local LAMMPS `AIREBO` or a pluggable localhost MLIP HTTP/JSON server (MACE / ORB / Meta UMA; see [MLIP_ADAPTER.md](MLIP_ADAPTER.md)), with $O(N)$ per-frame dynamic covalent bond inference highlighting newly formed bonds in emerald and stretched transition states in amber inside the Trajectory viewer.

---

## M6–M12 & Real-Time Atomistic Physics Parity (Phases 1–4) *(Complete)*

See [PHYSICS.md](PHYSICS.md) and [RECIPES.md](RECIPES.md) for the complete technical specification and verification results.

- **Two-Scale Conservative Neural Δ-Solver:** Embedded pure-Rust + WebGPU `AIREBO C/H` (`40.4 KB`) and 8-element `ORB-v3 + PBE-D3(BJ)` (`213.5 KB` `.edelta`) force models with mathematically zero covalent leakage across sliding interfaces.
- **Additive Nanofactory & Visual Parametric CAD (`M11–M12`):** Layer-by-layer Atomic CAM (`MotifCache`, Freitas–Merkle reliability), non-destructive 4-mode workbench (`Design` / `Place` / `Simulate` / `Factory`), bi-directional `.eutactic.toml` authoring, `⌘K` Command Palette, Design Sweep optimizer, and closed LAMMPS/SAMSON relaxed-structure round-trip.
- **Physics Parity Phases 1–4 (`AtomicContact` at `60 fps`):**
  - **Phase 1:** Pre-tabulated `AIREBO` / `ORB3-D3` `r²`-indexed cubic-Hermite pair LUTs + Wolf/DSF polar electrostatics + dual-shell symplectic r-RESPA (`0.019 Å` / `0.043°` vs. `lmp_serial CH.airebo`, `0.00%` vs. `ORB3-D3` PMF).
  - **Phase 2:** Unconstrained 6-DOF rigid-body dynamics (`FreeRigidBody`, 5-step DLM quaternion BAOAB, `Free 6-DOF` toggle, live runout/axial/tilt telemetry, bearing-only orthogonal gear retention + uncapped ejection proof).
  - **Phase 3:** Zero-magic-number FIRE flexure compliance auto-calibration (`0.99%` error on `flexure_hinge`, `ORB3-D3` on `sic_flexure`) and Craig–Bampton covalent modal elasticity (`3.33e-7` NVE, `1.28e-4`–`1.69e-4` driven `1-DOF`/`6-DOF + Modal`).
  - **Phase 4:** Explicit 6-DOF working-fluid & feedstock molecules (`FluidEngine`, `[[machine.fluid_zones]]`, live 3D GPU tail rendering, `1.8%`/`5.1%` `Ne`/`CH₄` EOS parity, `292 MPa` molecular piston pump physically lifting an un-driven passive check-valve `+10.45 Å` with `0.0000 Å` dry negative control).

---

## Browser Authoring Parity, Bottom-Up Sculpting & Studio Capture *(Complete)*

Closed the final interactive authoring, browser-compute, and visual presentation gaps while staying strictly focused on diamondoid/CNT nanomechanics and APM:

- **Full `wasm32` Browser File I/O, Web Worker & Async WebGPU Compute:** Unified async `<input type="file">` pickers across all 6 openers, viewport drag-and-drop routing, `inline_content` support for portable `kind = "import"` recipes, COOP/COEP-free dedicated module Web Worker (`web/worker.js`) offloading all CPU builds/checks/sweeps off the main thread, and non-blocking async WebGPU `GpuFireSolver` FIRE & 300 K MD (`60–61 fps` in Chrome/Edge/Safari).
- **Bottom-Up Interactive Sculpting (`Sculpt (S)`) & Nanomechanics Motif Palette:** Bounded-radius live-FIRE `LocalPatchDisplacer` (`< 2 ms/step` under `UFF` or `Two-Scale Δ-NN`, `< 50 µs` partial GPU atom/bond patching, single-step `⌘Z` Undo), 8-motif APM/diamondoid covalent grafting palette with automatic surface-passivant replacement & 12-orientation staggered clearance optimization + 1-click **Settle Local** (`0` Atomic DRC errors), and standalone **Export Part (`.mmp` / `.mol2`)** for reuse inside `.eutactic.toml` assemblies.
- **Publication-Grade Visual Polish & Royalty-Free Video Capture (`Studio` / `F9`):** Opt-in real-time `Studio` 2048² analytical-sphere PCF cast shadows + hemisphere fill (`0` overhead in `Interactive` default), on-demand progressive multi-bounce WGSL compute path-traced stills (`646 ms` @ `1600×1000 × 48 spp` on Apple M4 Metal, native + `wasm32`, including live gas/fluid molecules & Factory workpieces), non-blocking **royalty-free AV1 `.mp4`** (`rav1e` desktop + WebCodecs `av01`/`vp09` browser, pure-Rust fast-start ISO BMFF muxer) and DEFLATE-compressed lossless `.apng` 360° turntables & `Simulate`/`Trajectory`/`Factory` simulation videos, plus headless GPU CLI flags (`--render-still`, `--render-turntable`, `--render-simulation`).

---

## Hardware Ceilings & Explicit Non-Goals

### Realistic Home-Workstation Envelope (Desktop GPU, 16–32 GB VRAM)

| Tier | Physics Engine | $\Delta t$ | Practical Atom Limit | Typical Throughput |
| :--- | :--- | :--- | :--- | :--- |
| Interactive CAD & DRC | `eutactic-core` + `wgpu` impostors | — | `1M–5M` atoms | `60 fps` orbit; `< 1 s` DRC |
| Live In-Editor Relaxation | `eutactic-phys` WGSL FIRE (bonded + LJ) | — | `100k–500k` atoms | Interactive seconds |
| Full-Stroke Arm Dynamics | LAMMPS GPU (mixed) / OpenMM (bonded + LJ) | `1–2 fs` | `100k–4M` atoms | `2–50 ns/day` |
| Reactive Tip / Fracture | LAMMPS `ReaxFF` (Kokkos) / local MLIP | `0.25 fs` | `500–50k` atoms | `0.1–1 ns/day` |

### Explicit Non-Goals (Guardrails Against Scope Creep)

- **No full-atom wet-cell / respirocyte simulation:** A 1 µm diamondoid respirocyte + internal gas + minimal water shell is `30B–300B` atoms and requires millisecond timescales—fundamentally outside atomistic MD even on exascale machines. Multiscale coupling (atomistic subcomponents in `eutactic` + reduced-order circuits/systems in `steric` + continuum FEM/CFD) is the right engineering boundary.
- **No visual node-wiring programming language:** Parametric geometry stays in clean, diffable code/recipes paired with direct 3D manipulation and inspector sliders.
- **No in-editor ReaxFF / DFT implementation:** Keep `eutactic-phys`'s WGSL engine laser-focused on fast fixed-topology bonded + LJ mechanics; delegate reactive chemistry and quantum ground truth to LAMMPS, OpenMM, and external MLIP/DFT engines via clean round-trip formats.
- **No duplication of `steric` EDA:** Mechanical RTL compilation, reversible clocking, and chip-scale `10⁵`-rod simulation stay exclusively in `../steric`.

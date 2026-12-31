# `eutactic` — Repository & Engineering Conventions

## Mission & Boundary

`eutactic` is the **atomistic physical CAD & kinematic assembly** companion to `../steric`:
- Own `3`-DOF-per-atom crystal geometry, passivation, Atomic DRC, interactive GPU relaxation, kinematic mates, and LAMMPS/OpenMM/MLIP/`steric` bridges.
- Do **not** duplicate `steric`'s reduced-order rod-logic EDA, Verilog/Pendulum compilers, or circuit-scale BAOAB solver here; hand off calibrated cell parameters via the `steric-calibrate` JSON seam.

## Non-Negotiable Architecture Invariants

1. **No `unsafe`, no panics in libraries, no `Any` downcasting:**
   - Workspace `Cargo.toml` enforces `unsafe_code = "forbid"`, `missing_docs = "warn"` on libs, `clippy::all = "warn"`, and `unwrap_used` / `expect_used` / `panic = "deny"` (relaxed in tests via `clippy.toml`).
   - Leaf geometry/topology crate (`eutactic-core`) also enforces `indexing_slicing = "deny"` and `cast_* = "warn"`.
   - Use explicit enums and static typing for closed sets of elements, lattices, mates, force-field terms, and DRC findings.
2. **Cache-line-locked `Atom` layout:**
   - Lock core `Atom` size to **64 bytes** (1 CPU cache line) with a compile-time `const` size assertion (`const _: () = assert!(size_of::<Atom>() == 64);`). Enable `smallvec` `union` explicitly in workspace `Cargo.toml`—never rely on transitive feature unification.
3. **Thin LTO in release builds:**
   - Keep `[profile.release] lto = "thin"` at the workspace root so cross-crate hot loops (passivation, spatial hashing, impostor packing) inline cleanly (avoids the `2×` cross-crate regression measured in prior-art benchmarks).
4. **Analytic half-space / SDF crystal clipping (never polygon-mesh BSP CSG):**
   - Clip crystals directly against exact Miller-plane inequalities and analytical primitives (`halfspace`, `slab`, `cylinder`, `sphere`, `prism`, smooth-min/max). Avoid polygon-mesh BSP booleans (`csgrs`), which fail on near-unit crystallographic vectors.
5. **Non-blocking evaluation with a hard atom-budget circuit breaker:**
   - Never materialize atoms or run energy minimization synchronously on the UI thread. Every fill/relax pass runs on a cancellable background worker with an explicit `max_atoms` guard (default `5_000_000`) so accidental unbounded/semi-infinite edits never freeze the app.
6. **Zero-copy shared-device rendering (`lumina-ui` + `wgpu 31`):**
   - Render the 3D atomic viewport via `lumina-ui` `foreign_viewport` sharing the `wgpu 31` device directly—zero GPU→CPU→GPU texture readback.
   - Render atoms and bonds as **analytical ray-impostor quads** in WGSL (ray-sphere / ray-cylinder intersection + `frag_depth`), never tessellated sphere meshes.
7. **Code-first parametric authoring (no visual node-graph language):**
   - Designs are authored as clean, deterministic, git-diffable parametric Rust/DSL builders with direct 3D viewport gizmos, live parameter sliders, and clickable DRC markers. Do not invent a visual node-wiring programming language.
8. **UI design system, plain-language copy & docs parity:**
   - Follow [`docs/UI_DESIGN_SYSTEM.md`](docs/UI_DESIGN_SYSTEM.md) (which codifies `../lumina-ui` and `../lumina-builder` layout, reactivity, theme, accessibility, and `wasm32` invariants) before building or modifying any UI surface.
   - Zero hardcoded hex colors or `.font_size(...)` literals; use `Space::*`, `TextTier`, `.monospace().tabular_nums()` on numeric readouts, `columns([...])` for multi-column panes, `dialog_shell` for modals, `StateStore` / `component_state()` for persistent widget state, and Lucide-style vector SVGs in `src/icons.rs` (no emoji or Unicode fallback glyphs).
   - Never render non-functional placeholder controls or disabled stubs for future milestones.
   - Every user-visible label, tooltip, badge, and DRC finding uses plain engineering language (no raw Rust identifiers, enum names, `{e:?}` debug errors, or literal Markdown backticks).
   - Keep `eutactic-app` modules `< 1,000` lines each; include headless `ViewTree::compute_layout` tests covering populated/stressed states, and verify live surfaces via `lumina` MCP (`--features devtools`).
   - Any user-visible feature, CLI flag, DRC rule, or file-format change updates rustdoc, `CHANGELOG.md`, `README.md`, and `docs/` in the same change.

## Mechanically Real Nanomachine Design Standards

Every built-in preset, showcase recipe (`examples/recipes/*.eutactic.toml`), and tutorial assembly in `eutactic` is both an engineering reference and an educational tool for non-experts. Designs must be **mechanically real and physically honest** — never a "cool visualization" held together by hidden kinematic constraints, exaggerated visual clearances, or unverified claims.

### 1. Zero Cosmetic Geometry & Honest Sizing
- **Never distort mechanical dimensions for visibility.** Do not stretch an axle, widen an axial thrust gap, expose extra CNT rings, or omit a bearing housing just so moving parts look more dramatic in a static render. Use viewport cutaway planes (`Slice housing only`), opacity/lenses, and cross-section views to reveal internals — never compromise the real mechanism.
- **Justify every atom of thickness and height.** Do not make a bearing, flange, housing wall, or collar 40 atoms tall unless stiffness, covalent wall integrity (`>= 2–3` diamond lattice cells for rigid bulk), or journal stability (`L/D`) requires it. Conversely, never make a journal collar too thin (`L/D < 0.5` with sloppy thrust caps) if off-center tooth loads will cock it out of mesh.

### 2. Closed Physical Load Paths & Unconstrained 6-DOF Retention
Every moving part must be physically restrained in all constrained DOFs by **real atoms at equilibrium van der Waals clearance** (`~3.0–3.8 Å` C–C / `~2.2–2.8 Å` H–H or H–C), not kept in place by 1-DOF joint rails:
- **No floating parts or magic `parent` torque links.** If Part A drives Part B, their atoms must physically transmit force/torque (monolithic covalent weld, meshing teeth, physical spline/keyway, or direct cam contact) — never an empty air gap bridged only by `parent = "..."` in `[machine.joints]`.
- **No phantom springs or ignored `HardStop`s.** Remember that `HardStop` and analytical `GearMesh` joints are **disabled in `AtomicContact` mode** (`integrator.rs`). Return strokes and travel limits must come from real atoms (desmodromic two-sided cam yokes, physical atomic lift-limiter cages/stops, real covalently attached flexures, or gas pressure), not a floating wafer suspended on a `Hand-Typed` mathematical `CompliantFlexure`.
- **Rotary bearings & gears require dual-sided thrust retention:**
  - Every rotating gear, rotor, or carrier must ride on a physical CNT/diamond journal axle or inside a housing bore — never floating in space with empty center bores.
  - Both ends of a journal axle must carry **real overhanging thrust caps/collars** (`cap_radius >= bore_radius + 1.0 Å` around the full 360° perimeter, not an undersized hex cap whose flats clear the bore) seated at tight vdW thrust clearance (`~3.4–4.0 Å` C–C on *both* faces, never a `9–10 Å` runway).
  - Planetary gearboxes need both an **upper and lower carrier/retainer** plus a **central sun bearing/axle** so planets and sun gears stay planar under real tooth contact in Free 6-DOF.
- **Linear slides & interlocks require physical guide channels.** A sliding rod or cam piston must ride inside a real guide sleeve, keyed bore, or channel that physically resists lateral drift and pitch/yaw/roll in Free 6-DOF.
- **Telescoping CNT actuators:** Equal-length concentric CNTs form a Cumings–Zettl retraction spring (`~0.6–0.7 nN` constant restoring force toward `q = 0`) and will bounce and trap unless intentionally modeled as a GHz oscillator. A true low-friction linear actuator uses an inner rod longer than the outer sleeve so 100% of the sleeve remains overlapped across the operating stroke (canceling net axial vdW edge force), with drives sized above actual measured atomic resistance.

### 3. Working-Fluid Seals, Valves & Educational Honesty ("Sieves Must Actually Sieve")
- **Size seals to the actual gas species and crystal faceting.** Cubic-diamond cylinders have flat crystallographic facets and pruned-stub pockets wider than the nominal `r_bore - r_piston` circle. Always test live with the actual working fluid under peak compression pressure (`MPa`) and verify **zero rim wedging and zero blow-by** behind the piston:
  - Small monatomic `Ne` (`σ = 2.78 Å`) needs a tight `~3.2–3.6 Å` C-to-C radial seal and sufficient piston skirt length.
  - Larger `CO₂` / `N₂` (`σ ≈ 3.05–3.31 Å`) need `<= 4.0–4.2 Å` C-to-C radial seal.
- **Passive check-valves must seat cleanly and stop on real atoms.** Place check-valves at equilibrium vdW contact (`~3.4–3.8 Å` C–C) on the valve seat at `q = 0`, guide them laterally, and bound maximum lift with a real **atomic lift-limiter cage** welded to the housing so the valve never plunges negative into the bore or pogo-sticks on an underdamped phantom spring.
- **Every named function must physically work.** If a preset is called a **CO₂ Filter / Sieve**, its pore geometry and surface electrostatics must measurably separate `CO₂` from `N₂` in live simulation (verified by species-resolved selectivity assertions in tests) — not blast both gases equally through an oversized hole. If a mechanism is only a compressor or bearing, name and document it honestly as one.

### 4. Mandatory Mechanical-Realism Verification Gates
No preset or showcase recipe is done until it passes **all** of the following checks (enforced in `eutactic-cad` `report::tests` and recipe unit tests):
1. **Atomic & Swept DRC:** `0` static DRC errors, `0` swept DRC errors, `0` floating/unbonded atoms.
2. **Long-Horizon 1-DOF `AtomicContact` (`>= 200–500 ps`):** First-Law energy residual `< 1e-3` and **sustained late-window motion** (rotary drives keep spinning; reciprocating linear actuators keep stroking without damping into a trap or stall).
3. **Long-Horizon Unconstrained `Free 6-DOF` (`>= 150–250 ps`):** First-Law residual `< 1e-3`; retained rotary/gear/slider parts stay physically captured by atoms (`radial runout < 250 pm`, `axial play < 250 pm` on thrust-retained parts, `tilt < 8°`), and meshing gears maintain their exact gear ratio with **zero tooth skipping**.
4. **Fluid & Functional Invariants:** Zero blow-by behind sealed pistons, zero negative valve plunge (`q_valve >= -0.6 Å`), positive pumping throughput on pumps (with a dry negative control confirming zero spurious actuation), and verified species selectivity on molecular sieves.

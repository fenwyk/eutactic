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
